# Multi-GPU pretraining (DDP). Config: config/multi_gpu_config.yaml
# torchrun --standalone --nproc_per_node=2 multi_gpu_train.py | tee pretrain_multi_gpu.log


import os
import numpy as np
import wandb
import hydra

from torchinfo import summary
from omegaconf import DictConfig

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GraphLoader

from modules import *
from modules.utils import *


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------
def is_distributed() -> bool:
    """True when launched via torchrun (RANK / WORLD_SIZE present)."""
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def setup_distributed():
    """Initialise the process group. Returns (rank, local_rank, world_size, device)."""
    if is_distributed():
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = f"cuda:{local_rank}"
    else:
        # Single-process fallback (plain `python multi_gpu_train.py`)
        rank, local_rank, world_size = 0, 0, 1
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return rank, local_rank, world_size, device


def cleanup_distributed():
    if is_distributed() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


class Trainer():
    def __init__(self, cfg: DictConfig, rank, local_rank, world_size, device, shuffle=True):
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = device
        self.distributed = is_distributed()
        self.max_epochs = cfg.dataset.max_epochs

        # Checkpoint path is now configurable (falls back to the old default)
        ckpt_path = cfg.experiment.get("ckpt_path", "outputs/no_checkpoint_specified")
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(hydra.utils.get_original_cwd(), ckpt_path)
        self.ckpt_path = ckpt_path


        if is_main_process(self.rank) and not os.path.exists(self.ckpt_path):
            os.makedirs(self.ckpt_path)
        if self.distributed:
            dist.barrier()

        # ------------------------------------------------------------------
        # Dataset: build/cache the index on rank 0 first to avoid a race,
        # then let the other ranks load the cached index.
        # ------------------------------------------------------------------
        if self.distributed and not is_main_process(self.rank):
            dist.barrier()  # wait for rank 0 to finish building the index
        train_dataset = self.process_data(cfg)
        if self.distributed and is_main_process(self.rank):
            dist.barrier()  # release the other ranks

        if self.distributed:
            self.train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=shuffle,
                drop_last=True,
            )
            loader_shuffle = False
        else:
            self.train_sampler = None
            loader_shuffle = shuffle

        self.train_loader = GraphLoader(
            train_dataset,
            batch_size=cfg.dataset.batch_size,  # PER-GPU batch size
            shuffle=loader_shuffle,
            sampler=self.train_sampler,
            num_workers=cfg.dataset.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=cfg.dataset.num_workers > 0,
        )

        self.make_model_components(cfg)

        self.min_train_loss = 1e+3
        self.min_train_epoch = 0


    def process_data(self, cfg):
        train_dataset = OpenShapeDataset(
            root=cfg.dataset.data_dir,
            index_cache_path=cfg.dataset.get("index_cache_path", None),
            num_points=cfg.dataset.num_points
        )
        # SMOKE TEST: limit to 10 samples — comment out for full run
        # from torch.utils.data import Subset
        # train_dataset = Subset(train_dataset, list(range(10)))
        if is_main_process(self.rank):
            print(f"# of pretraining dataset: {len(train_dataset)}")
        return train_dataset



    def make_model_components(self, cfg: DictConfig):

        model = SIEVE(
            in_mv_channel = cfg.arch.in_mv_channel,
            in_s_channel = cfg.arch.in_s_channel,
            code_mv_channel = cfg.arch.code_mv_channel,
            code_s_channel = cfg.arch.code_s_channel,
            out_mv_channel = cfg.arch.out_mv_channel,
            out_s_channel = cfg.arch.out_s_channel,
            enc_hidden_mv_channel = cfg.arch.encoder.hidden_mv_channel,
            enc_hidden_s_channel = cfg.arch.encoder.hidden_s_channel,
            dec_hidden_mv_channel = cfg.arch.decoder.hidden_mv_channel,
            dec_hidden_s_channel = cfg.arch.decoder.hidden_s_channel,
            n_layers_enc = cfg.arch.encoder.n_layers_enc,
            n_layer_dec = cfg.arch.decoder.n_layers_dec,
            n_heads_enc = cfg.arch.encoder.n_attn_heads,
            n_heads_dec = cfg.arch.decoder.n_attn_heads,
         ).to(self.device)

        if is_main_process(self.rank):
            summary(model)

        # Keep an un-wrapped reference for checkpointing / attribute access.
        self.raw_model = model

        if self.distributed:
            self.model = DDP(
                model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=cfg.experiment.get("find_unused_parameters", False),
            )
            # Static graph handles BOTH unused params AND params used more than
            # once per forward (e.g. decoder.decoder.s2mvs.bias) — which
            # find_unused_parameters alone cannot. Safe because the forward
            # STRUCTURE is fixed across iterations (only mask VALUES vary).
            self.model._set_static_graph()
        else:
            self.model = model

        self.pos_loss = nn.L1Loss()

        self.optimizer = torch.optim.AdamW(
            self.raw_model.parameters(),
            lr=cfg.scheduler.max_lr,
            weight_decay=cfg.scheduler.weight_decay
        )

        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=cfg.scheduler.max_lr,
            epochs=cfg.dataset.max_epochs,
            steps_per_epoch=len(self.train_loader),  # per-rank step count
            pct_start=cfg.scheduler.pct_start,
            anneal_strategy=cfg.scheduler.anneal_strategy,
            cycle_momentum=False,
            div_factor=cfg.scheduler.div_factor,
            final_div_factor=cfg.scheduler.final_div_factor
        )


    def _reduce_mean(self, value: float) -> float:
        """Average a scalar across all ranks (for logging only)."""
        if not self.distributed:
            return value
        t = torch.tensor([value], device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return (t.item() / self.world_size)


    def train(self, cfg):
        for epoch in range(self.max_epochs):
            train_loss = 0
            total_pos_loss = 0

            # Reshuffle differently each epoch across ranks
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)

            self.model.train()

            for batch in self.train_loader:
                self.optimizer.zero_grad()

                # Move batch to device
                # GraphLoader automatically batches PyG Data objects
                batch = batch.to(self.device, non_blocking=True)

                # Forward pass + loss under bf16 autocast.
                # bf16 (not fp16) -> no GradScaler needed; GATr's sensitive ops
                # (norms/layernorms) already force fp32 internally via
                # @minimum_autocast_precision, so this is safe for equivariance.
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    pred_graph = self.model(batch)

                    pred_pos = pred_graph.pos  # [B*N, 3]
                    true_pos = batch.pos       # [B*N, 3]

                    loss_pos = self.pos_loss(pred_pos, true_pos)
                    loss = (1.0 * loss_pos)
                    
                loss = (1.0 * loss_pos)

                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    cfg.scheduler.grad_clip
                )

                self.optimizer.step()
                self.scheduler.step()
                train_loss += loss.item()
                total_pos_loss += loss_pos.item()


            train_loss /= len(self.train_loader)
            total_pos_loss /= len(self.train_loader)

            # Average the logged losses across ranks
            train_loss = self._reduce_mean(train_loss)
            total_pos_loss = self._reduce_mean(total_pos_loss)

            if is_main_process(self.rank):
                self.save_ckpt(train_loss, epoch)

            lr = self.optimizer.param_groups[0]['lr']

            if is_main_process(self.rank):
                # Build print statement conditionally
                log_msg = (f"Epoch [{epoch+1:>4}/{self.max_epochs:>4}] | "
                        f"Total: {train_loss:.6f} | "
                        f"Pos: {total_pos_loss:.4f}")
                log_msg += f" | LR: {lr:.0e}"
                print(log_msg)

                if cfg.experiment.wandb:
                    log_dict = {
                        "train_loss": train_loss,
                        "pos_loss": total_pos_loss,
                        "learning_rate": lr
                    }
                    wandb.log(log_dict)

        if is_main_process(self.rank):
            print(f"Best Train Loss: {self.min_train_loss:.6f} at epoch {self.min_train_epoch+1}")

            if cfg.experiment.wandb:
                wandb.summary["best_train_loss"] = self.min_train_loss
                wandb.summary["best_train_epoch"] = self.min_train_epoch + 1
                wandb.finish()



    def save_ckpt(self, loss, epoch):
        """Save every epoch + maintain a 'best' checkpoint. (rank 0 only)"""
        is_best = loss < self.min_train_loss
        if is_best:
            self.min_train_loss = loss
            self.min_train_epoch = epoch

        # Always checkpoint the UNWRAPPED model so the state_dict keys do not
        # carry the DDP "module." prefix.
        model = self.raw_model

        # Build the encoder + mask token state once — reused for per-epoch and best
        encoder_state = model.encoder.state_dict()
        mask_tokens_state = {}
        if hasattr(model, 'mask_token_mv'):
            mask_tokens_state['mask_token_mv'] = model.mask_token_mv.data.clone()
        if hasattr(model, 'mask_token_s'):
            mask_tokens_state['mask_token_s'] = model.mask_token_s.data.clone()

        model_config = {
            'in_mv_channel': model.in_mv_channel,
            'in_s_channel': model.in_s_channel,
            'code_mv_channel': model.code_mv_channel,
            'code_s_channel': model.code_s_channel,
            'out_mv_channel': model.out_mv_channel,
            'out_s_channel': model.out_s_channel,
            'enc_hidden_mv_channel': model.enc_hidden_mv_channel,
            'enc_hidden_s_channel': model.enc_hidden_s_channel,
            'dec_hidden_mv_channel': model.dec_hidden_mv_channel,
            'dec_hidden_s_channel': model.dec_hidden_s_channel,
            'n_layers_enc': model.n_layers_enc,
            'n_layer_dec': model.n_layer_dec,
            'n_heads_enc': model.n_heads_enc,
            'n_heads_dec': model.n_heads_dec,
        }

        autoencoder_state = {
            'encoder_state': encoder_state,
            'mask_tokens_state': mask_tokens_state,
            'model_config': model_config,
            'epoch': epoch,
            'train_loss': loss,
        }

        # 1. Per-epoch checkpoints
        torch.save(
            model.state_dict(),
            os.path.join(self.ckpt_path, f"model_state_epoch{epoch+1}.pt")
        )
        torch.save(
            encoder_state,
            os.path.join(self.ckpt_path, f"encoder_weights_epoch{epoch+1}.pt")
        )
        torch.save(
            autoencoder_state,
            os.path.join(self.ckpt_path, f"autoencoder_components_epoch{epoch+1}.pt")
        )
        print(f"  → Epoch {epoch+1} saved (loss {loss:.6f})")

        # 2. Best-so-far — overwritten each time it improves
        if is_best:
            torch.save(
                model.state_dict(),
                os.path.join(self.ckpt_path, "best_train_loss.pt")
            )
            torch.save(
                encoder_state,
                os.path.join(self.ckpt_path, "best_loss_encoder_weights.pt")
            )
            if mask_tokens_state:
                torch.save(
                    mask_tokens_state,
                    os.path.join(self.ckpt_path, "best_loss_mask_tokens.pt")
                )
            torch.save(
                autoencoder_state,
                os.path.join(self.ckpt_path, "best_loss_autoencoder_components.pt")
            )
            print(f"  → New best at epoch {epoch+1} (loss {loss:.6f})")


    def load_model(self, ckpt):
        """Load model from checkpoint"""
        self.raw_model.load_state_dict(ckpt)


@hydra.main(config_path="config", version_base="1.1", config_name="multi_gpu_config.yaml")
def main(cfg: DictConfig):
    ###### Distributed setup ######
    rank, local_rank, world_size, device = setup_distributed()

    ###### Seed fixing ######
    # Offset the seed per-rank so the per-process random masking differs,
    # while keeping model init identical (DDP broadcasts rank-0 weights anyway).
    seed = cfg.experiment.seed
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed + rank)
        torch.cuda.manual_seed_all(seed + rank)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    ###### Wandb setup (rank 0 only) ######
    if cfg.experiment.wandb and is_main_process(rank):
        os.environ['WANDB_API_KEY'] = os.environ.get('WANDB_API_KEY', cfg.experiment.wandb_api_key)
        wandb.init(
            project=cfg.experiment.wandb_project_name,
            config=dict(cfg)
        )

    ###### Start training ######
    try:
        trainer = Trainer(cfg, rank, local_rank, world_size, device)
        trainer.train(cfg)
    finally:
        cleanup_distributed()

    if cfg.experiment.wandb and is_main_process(rank):
        wandb.finish()


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# Launch (e.g. 4 GPUs on one node):
#   torchrun --standalone --nproc_per_node=4 multi_gpu_train.py
#
# Background run with logging:
#   nohup torchrun --standalone --nproc_per_node=4 multi_gpu_train.py \
#       > outputs/multi_gpu/output.log 2>&1 &
#
# Single-GPU fallback still works:  python multi_gpu_train.py
# ---------------------------------------------------------------------------
