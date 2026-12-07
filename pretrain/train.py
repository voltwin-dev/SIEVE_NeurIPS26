# SIEVE pretraining on OpenShape (single GPU). Config: config/config.yaml
#   python train.py                                   # or override config entries:
#   python train.py dataset.data_dir=path/to/OpenShape/fps4096
#   nohup python train.py > pretrain.log 2>&1 &        # run in the background
import os
import sys
import numpy as np
import wandb

from torchinfo import summary
from hydra import compose, initialize
from omegaconf import DictConfig, OmegaConf

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Data

from modules import *
from modules.utils import *


class Trainer():
    def __init__(self, cfg: DictConfig, shuffle=True):
        self.device = cfg.experiment.device
        self.max_epochs = cfg.dataset.max_epochs
        self.num_points = cfg.dataset.num_points

        self.ckpt_path = "outputs/sieve_pretrain"
        os.makedirs(self.ckpt_path, exist_ok=True)

        if cfg.experiment.wandb:
            os.environ['WANDB_API_KEY'] = os.environ.get('WANDB_API_KEY', cfg.experiment.wandb_api_key)
            wandb.init(project=cfg.experiment.wandb_project_name, config=dict(cfg))

        train_dataset = self.process_data(cfg)

        # In-RAM tensor -> __getitem__ is just indexing, so a couple of workers
        # (trivial CPU work) + pinned async DMA is enough even on a starved
        # shared node. Default 'fork' shares the big tensor copy-on-write.
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.dataset.batch_size,
            shuffle=shuffle,
            num_workers=2,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
        )

        self.make_model_components(cfg)

        self.min_train_loss = 1e+3
        self.min_train_epoch = 0



    def process_data(self, cfg):
        packed = os.path.join(cfg.dataset.data_dir, "packed.npy")
        train_dataset = InMemoryCloudDataset(packed)
        print(f"# of pretraining dataset: {len(train_dataset)}")
        return train_dataset



    def make_batch(self, clouds):
        """[B,4096,3] fp16 (CPU/pinned) -> PyG Data on GPU, subsampled to num_points.

        Fetch + per-epoch random subsample happen on the GPU; the CPU only did a
        ~2 MB index copy. Data is already normalized (done once in dataset/pack_fps.py).
        """
        c = clouds.to(self.device, non_blocking=True).float()   # [B, M, 3]
        B, M, _ = c.shape
        P = self.num_points
        if M > P:
            sub = torch.argsort(torch.rand(B, M, device=c.device), dim=1)[:, :P]
            c = torch.gather(c, 1, sub.unsqueeze(-1).expand(B, P, 3))   # [B, P, 3]
        pos = c.reshape(-1, 3)
        batch = torch.arange(c.shape[0], device=c.device).repeat_interleave(c.shape[1])
        return Data(pos=pos, batch=batch)



    def make_model_components(self, cfg: DictConfig):
        self.model = SIEVE(
            in_mv_channel=cfg.arch.in_mv_channel,
            in_s_channel=cfg.arch.in_s_channel,
            code_mv_channel=cfg.arch.code_mv_channel,
            code_s_channel=cfg.arch.code_s_channel,
            out_mv_channel=cfg.arch.out_mv_channel,
            out_s_channel=cfg.arch.out_s_channel,
            enc_hidden_mv_channel=cfg.arch.encoder.hidden_mv_channel,
            enc_hidden_s_channel=cfg.arch.encoder.hidden_s_channel,
            dec_hidden_mv_channel=cfg.arch.decoder.hidden_mv_channel,
            dec_hidden_s_channel=cfg.arch.decoder.hidden_s_channel,
            n_layers_enc=cfg.arch.encoder.n_layers_enc,
            n_layer_dec=cfg.arch.decoder.n_layers_dec,
            n_heads_enc=cfg.arch.encoder.n_attn_heads,
            n_heads_dec=cfg.arch.decoder.n_attn_heads,
        ).to(self.device)

        summary(self.model)

        self.pos_loss = nn.L1Loss()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.scheduler.max_lr,
            weight_decay=cfg.scheduler.weight_decay,
        )

        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=cfg.scheduler.max_lr,
            epochs=cfg.dataset.max_epochs,
            steps_per_epoch=len(self.train_loader),
            pct_start=cfg.scheduler.pct_start,
            anneal_strategy=cfg.scheduler.anneal_strategy,
            cycle_momentum=False,
            div_factor=cfg.scheduler.div_factor,
            final_div_factor=cfg.scheduler.final_div_factor,
        )

    def train(self, cfg):
        for epoch in range(self.max_epochs):
            train_loss = 0
            total_pos_loss = 0

            self.model.train()

            for clouds in self.train_loader:          # [B, 4096, 3] pinned fp16
                self.optimizer.zero_grad()

                data = self.make_batch(clouds)        # fetch + subsample on GPU

                # bf16 autocast (B200 tensor cores). No GradScaler for bf16;
                # GATr forces its sensitive ops to fp32 internally.
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    pred_graph = self.model(data)
                    pred_pos = pred_graph.pos         # [B*P, 3]
                    true_pos = data.pos               # [B*P, 3]
                    loss_pos = self.pos_loss(pred_pos, true_pos)
                    loss = (1.0 * loss_pos)

                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.scheduler.grad_clip)

                self.optimizer.step()
                self.scheduler.step()
                train_loss += loss.item()
                total_pos_loss += loss_pos.item()

            train_loss /= len(self.train_loader)
            total_pos_loss /= len(self.train_loader)

            self.save_ckpt(train_loss, epoch)

            lr = self.optimizer.param_groups[0]['lr']
            log_msg = (f"Epoch [{epoch+1:>4}/{self.max_epochs:>4}] | "
                       f"Total: {train_loss:.6f} | "
                       f"Pos: {total_pos_loss:.4f} | LR: {lr:.0e}")
            print(log_msg)

            if cfg.experiment.wandb:
                wandb.log({
                    "train_loss": train_loss,
                    "pos_loss": total_pos_loss,
                    "learning_rate": lr,
                })

        print(f"Best Train Loss: {self.min_train_loss:.6f} at epoch {self.min_train_epoch+1}")
        if cfg.experiment.wandb:
            wandb.summary["best_train_loss"] = self.min_train_loss
            wandb.summary["best_train_epoch"] = self.min_train_epoch + 1
            wandb.finish()

    def save_ckpt(self, loss, epoch):
        """Save every epoch + maintain a 'best' checkpoint."""
        is_best = loss < self.min_train_loss
        if is_best:
            self.min_train_loss = loss
            self.min_train_epoch = epoch

        encoder_state = self.model.encoder.state_dict()
        mask_tokens_state = {}
        if hasattr(self.model, 'mask_token_mv'):
            mask_tokens_state['mask_token_mv'] = self.model.mask_token_mv.data.clone()
        if hasattr(self.model, 'mask_token_s'):
            mask_tokens_state['mask_token_s'] = self.model.mask_token_s.data.clone()

        model_config = {
            'in_mv_channel': self.model.in_mv_channel,
            'in_s_channel': self.model.in_s_channel,
            'code_mv_channel': self.model.code_mv_channel,
            'code_s_channel': self.model.code_s_channel,
            'out_mv_channel': self.model.out_mv_channel,
            'out_s_channel': self.model.out_s_channel,
            'enc_hidden_mv_channel': self.model.enc_hidden_mv_channel,
            'enc_hidden_s_channel': self.model.enc_hidden_s_channel,
            'dec_hidden_mv_channel': self.model.dec_hidden_mv_channel,
            'dec_hidden_s_channel': self.model.dec_hidden_s_channel,
            'n_layers_enc': self.model.n_layers_enc,
            'n_layer_dec': self.model.n_layer_dec,
            'n_heads_enc': self.model.n_heads_enc,
            'n_heads_dec': self.model.n_heads_dec,
        }

        autoencoder_state = {
            'encoder_state': encoder_state,
            'mask_tokens_state': mask_tokens_state,
            'model_config': model_config,
            'epoch': epoch,
            'train_loss': loss,
        }

        # 1. Per-epoch checkpoints
        torch.save(self.model.state_dict(),
                   os.path.join(self.ckpt_path, f"model_state_epoch{epoch+1}.pt"))
        torch.save(encoder_state,
                   os.path.join(self.ckpt_path, f"encoder_weights_epoch{epoch+1}.pt"))
        print(f"  → Epoch {epoch+1} saved (loss {loss:.6f})")

        # 2. Best-so-far
        if is_best:
            torch.save(self.model.state_dict(),
                       os.path.join(self.ckpt_path, "best_train_loss.pt"))
            torch.save(encoder_state,
                       os.path.join(self.ckpt_path, "best_loss_encoder_weights.pt"))
            if mask_tokens_state:
                torch.save(mask_tokens_state,
                           os.path.join(self.ckpt_path, "best_loss_mask_tokens.pt"))
            torch.save(autoencoder_state,
                       os.path.join(self.ckpt_path, "best_loss_autoencoder_components.pt"))
            print(f"  → New best at epoch {epoch+1} (loss {loss:.6f})")

    def load_model(self, ckpt):
        """Load model from checkpoint"""
        self.model.load_state_dict(ckpt)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Determinism off -> cuDNN/SDPA auto-pick the fastest kernels for the fixed shapes
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    # TF32 tensor cores for fp32-precision matmuls (GATr's fp32-guarded geometric
    # product / join / norms). bf16 autocast is unaffected; this just speeds the
    # ops that run in fp32.
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


if __name__ == "__main__":
    # Load config/config.yaml (plus any key=value overrides from the command line).
    # The compose API keeps the working directory unchanged, so relative paths stay relative to pretrain/.
    initialize(config_path="config", version_base="1.1")
    cfg = compose(config_name="config.yaml", overrides=sys.argv[1:])

    set_seed(cfg.experiment.seed)

    trainer = Trainer(cfg, shuffle=True)   # also starts wandb if experiment.wandb is True

    print(OmegaConf.to_yaml(cfg))

    trainer.train(cfg)