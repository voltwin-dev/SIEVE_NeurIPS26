# Toy experiment, SE(3)-Transformer backbone. One script for every masking strategy:
#
#   python train.py --mask sphere      # SIEVE (spherical mask)
#   python train.py --mask noise       # ellipsoid-noise mask
#   python train.py --mask constant    # learnable constant mask token
#
# Any other key=value argument overrides config/config.yaml, e.g. dataset.data_dir=path/to/toy_dataset
import os
import argparse
import numpy as np
import wandb
import h5py

from torchinfo import summary
from hydra import compose, initialize
from omegaconf import DictConfig

import torch
import torch.nn as nn
from torch_geometric.nn import knn_graph
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GraphLoader

from modules import *
from utils import *

class Trainer():
    def __init__(self, cfg: DictConfig, mask="sphere"):
        self.device = cfg.experiment.device
        self.max_epochs = cfg.dataset.max_epochs
        self.mask = mask

        self.ckpt_path = cfg.experiment.ckpt_path

                
        if not os.path.exists(self.ckpt_path):
            os.makedirs(self.ckpt_path)
            
        if cfg.experiment.wandb:
            os.environ['WANDB_API_KEY'] = cfg.experiment.wandb_api_key
            wandb.init(project = cfg.experiment.wandb_project_name)

        
        train_graph_list, valid_graph_list = self.process_data(cfg)

        self.train_loader = GraphLoader(train_graph_list, batch_size=cfg.dataset.batch_size, shuffle=True, num_workers = 4)
        self.valid_loader = GraphLoader(valid_graph_list, batch_size=cfg.dataset.batch_size, shuffle=False, num_workers = 4)  
        
        self.make_model_components(cfg)

        self.min_train_loss = 1e+3
        self.min_val_loss = 1e+3

        self.min_train_epoch = 0
        self.min_val_epoch = 0


    def process_data(self, cfg):
        train_graph_list = []
        valid_graph_list = []

        data_dir = cfg.dataset.data_dir

        # Generate sample IDs in format 0_0, 0_1, ..., 0_119, 1_0, 1_1, ..., 1_119
        train_sample_id = [f"{i}_{j}" for i in range(2) for j in range(100)]
        valid_sample_id = [f"{i}_{j}" for i in range(2) for j in range(100, 120)]


        # Enable during testing
        # train_sample_id = train_sample_id[:10]
        # valid_sample_id = valid_sample_id[:10]


        for sample_idx in train_sample_id:
            file_name = f"mesh_{sample_idx}.h5"  # Fixed: removed 'processed/' subdirectory
            file_path = os.path.join(data_dir, file_name)

            with h5py.File(file_path, 'r') as file:

                pos = torch.tensor(file['position'][()], dtype=torch.float32)          # [N, 3]
                surface_idx = torch.tensor(file['surface_idx'][()], dtype=torch.long)  # [N,]
                sdf = torch.tensor(file['sdf'][()], dtype=torch.float32)               # [N,]

                N = pos.shape[0] # number of nodes

                edge_index = knn_graph(pos, k=50)

                x = pos # [N, 3]
                bc = sdf.unsqueeze(-1) # [N, 1]

                print(f"[train] sample_idx: {sample_idx:>2} | shape of position: {x.shape} | shape of scalar: {bc.shape}")

                train_graph_list.append(Data(x = x, 
                                             bc = bc,
                                             pos = pos,
                                             edge_index = edge_index))


        for sample_idx in valid_sample_id:
            file_name = f"mesh_{sample_idx}.h5"  # Fixed: use same directory as training data
            file_path = os.path.join(data_dir, file_name)

            with h5py.File(file_path, 'r') as file:

                pos = torch.tensor(file['position'][()], dtype=torch.float32)          # [N, 3]
                surface_idx = torch.tensor(file['surface_idx'][()], dtype=torch.long)  # [N,]
                sdf = torch.tensor(file['sdf'][()], dtype=torch.float32)               # [N,]

                N = pos.shape[0] # number of nodes

                edge_index = knn_graph(pos, k=50)

                x = pos # [N, 3]
                bc = sdf.unsqueeze(-1) # [N, 1]

                print(f"[valid] sample_idx: {sample_idx:>2} | shape of position: {x.shape} | shape of scalar: {bc.shape}")

                valid_graph_list.append(Data(x = x, 
                                             bc = bc,
                                             pos = pos,
                                             edge_index = edge_index))


        print('# of train dataset:', len(train_graph_list))
        print('# of valid dataset', len(valid_graph_list))

        self.input_dim = x.shape[1]
        self.bc_dim = bc.shape[1]

        return train_graph_list, valid_graph_list


   
    def make_model_components(self, cfg: DictConfig):

        self.model = SE3_Transformer_SIEVE(
            scalar_input_channel = cfg.arch.scalar_input_channel,
            vector_input_channel = cfg.arch.vector_input_channel,
            scalar_encoder_channel = cfg.arch.encoder.scalar_hidden_channel,
            vector_encoder_channel = cfg.arch.encoder.vector_hidden_channel,
            scalar_decoder_channel = cfg.arch.decoder.scalar_hidden_channel,
            vector_decoder_channel = cfg.arch.decoder.vector_hidden_channel,
            scalar_code_channel = cfg.arch.scalar_code_channel,
            vector_code_channel = cfg.arch.vector_code_channel,
            scalar_output_channel = cfg.arch.scalar_output_channel,
            vector_output_channel = cfg.arch.vector_output_channel,
            num_layers_enc = cfg.arch.encoder.n_layers_enc,
            num_layers_dec = cfg.arch.decoder.n_layers_dec,
            num_heads_enc = cfg.arch.encoder.n_attn_heads,
            num_heads_dec = cfg.arch.decoder.n_attn_heads,
            channels_div = cfg.arch.channels_div,
            mask = self.mask,
         ).to(self.device)

        summary(self.model)


        self.criterion = nn.L1Loss()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.scheduler.max_lr, weight_decay = cfg.scheduler.weight_decay)

        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(self.optimizer,
                                                             max_lr = cfg.scheduler.max_lr,
                                                             epochs = cfg.dataset.max_epochs,
                                                             steps_per_epoch = len(self.train_loader), 
                                                             pct_start = cfg.scheduler.pct_start,
                                                             anneal_strategy = cfg.scheduler.anneal_strategy,
                                                             cycle_momentum = False,
                                                             div_factor = cfg.scheduler.div_factor,
                                                             final_div_factor = cfg.scheduler.final_div_factor)    


    def train(self, cfg):
        for epoch in range(self.max_epochs):
            train_loss = 0
            self.model.train()
            
            for graph in self.train_loader:
                self.optimizer.zero_grad()

                graph = graph.to(self.device, non_blocking = True)
                pred_pos = self.model(graph)
                
                # Calculate the loss only on the masked nodes
                pred_pos = pred_pos.squeeze(1)
                true_pos = graph.x
                loss = self.criterion(pred_pos, true_pos)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.scheduler.grad_clip)
                
                self.optimizer.step()
                self.scheduler.step()
                train_loss += loss.item()
                
            train_loss /= len(self.train_loader)
            self.train_save_ckpt(train_loss, epoch)
            valid_loss = self.val()
            self.valid_save_ckpt(valid_loss, epoch)
            
            lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch+1:>4}/{self.max_epochs:>4}] | Train Loss: {train_loss:.6f} | Val Loss: {valid_loss:.6f} | LR: {lr:.0e}")
            # self.scheduler.step()
            
            if cfg.experiment.wandb:
                wandb.log({"train_loss": train_loss, "valid_loss": valid_loss, "learning_rate": lr})

        print(f"Best Train Loss: {self.min_train_loss:.6f} at epoch {self.min_train_epoch+1}")
        print(f"Best Valid Loss: {self.min_val_loss:.6f} at epoch {self.min_val_epoch+1}")

    @torch.no_grad()
    def val(self):
        valid_loss = 0
        self.model.eval()
        
        for graph in self.valid_loader:
            graph = graph.to(self.device, non_blocking = True)
            pred_pos = self.model(graph)
            # Calculate the loss only on the masked nodes
            pred_pos = pred_pos.squeeze(1)
            true_pos = graph.x
            loss = self.criterion(pred_pos, true_pos)
            valid_loss += loss.item()

        valid_loss /= len(self.valid_loader)
        return valid_loss


    def train_save_ckpt(self, loss, epoch):
        if loss < self.min_train_loss:
            self.min_train_loss = loss
            self.min_train_epoch = epoch
            
            # Save full model state
            torch.save(self.model.state_dict(), os.path.join(self.ckpt_path, "best_train_loss.pt"))
            
            # Save encoder weights separately for autoencoder usage
            encoder_state = self.model.encoder.state_dict()
            
            # Save mask tokens separately
            mask_tokens_state = {
                'mask_token_vector': self.model.mask_token_vector.data.clone()
            }
            
            # Save encoder and mask tokens
            torch.save(encoder_state, os.path.join(self.ckpt_path, "encoder_weights_train.pt"))
            torch.save(mask_tokens_state, os.path.join(self.ckpt_path, "mask_tokens_train.pt"))
            
            # Save a combined checkpoint for easy loading
            autoencoder_state = {
                'encoder_state': encoder_state,
                'mask_tokens_state': mask_tokens_state,
                'model_config': {
                    'vector_input_channel': self.model.vector_input_channel,
                    'scalar_input_channel': self.model.scalar_input_channel,
                    'vector_code_channel': self.model.vector_code_channel,
                    'scalar_code_channel': self.model.scalar_code_channel,
                    'vector_output_channel': self.model.vector_output_channel,
                    'scalar_output_channel': self.model.scalar_output_channel,
                    'encoder_vector_channel': self.model.vector_encoder_channel,
                    'encoder_scalar_channel': self.model.scalar_encoder_channel,
                    'decoder_vector_channel': self.model.vector_decoder_channel,
                    'decoder_scalar_channel': self.model.scalar_decoder_channel,
                    'num_layers_enc': self.model.num_layers_enc,
                    'num_layers_dec': self.model.num_layers_dec,
                    'num_heads_enc': self.model.num_heads_enc,
                    'num_heads_dec': self.model.num_heads_dec,
                    'channels_div': self.model.channels_div
                }
            }
            torch.save(autoencoder_state, os.path.join(self.ckpt_path, "autoencoder_components_train.pt"))


    def valid_save_ckpt(self, loss, epoch):
        if loss < self.min_val_loss:
            self.min_val_loss = loss
            self.min_val_epoch = epoch            
            
            # Save full model state
            torch.save(self.model.state_dict(), os.path.join(self.ckpt_path, "best_valid_loss.pt"))
            
            # Save encoder weights separately for autoencoder usage
            encoder_state = self.model.encoder.state_dict()
            
            # Save mask tokens separately
            mask_tokens_state = {
                'mask_token_vector': self.model.mask_token_vector.data.clone()
            }
            
            # Save encoder and mask tokens
            torch.save(encoder_state, os.path.join(self.ckpt_path, "encoder_weights_valid.pt"))
            torch.save(mask_tokens_state, os.path.join(self.ckpt_path, "mask_tokens_valid.pt"))
            
            # Save a combined checkpoint for easy loading
            autoencoder_state = {
                'encoder_state': encoder_state,
                'mask_tokens_state': mask_tokens_state,
                'model_config': {
                    'vector_input_channel': self.model.vector_input_channel,
                    'scalar_input_channel': self.model.scalar_input_channel,
                    'vector_code_channel': self.model.vector_code_channel,
                    'scalar_code_channel': self.model.scalar_code_channel,
                    'vector_output_channel': self.model.vector_output_channel,
                    'scalar_output_channel': self.model.scalar_output_channel,
                    'encoder_vector_channel': self.model.vector_encoder_channel,
                    'encoder_scalar_channel': self.model.scalar_encoder_channel,
                    'decoder_vector_channel': self.model.vector_decoder_channel,
                    'decoder_scalar_channel': self.model.scalar_decoder_channel,
                    'num_layers_enc': self.model.num_layers_enc,
                    'num_layers_dec': self.model.num_layers_dec,
                    'num_heads_enc': self.model.num_heads_enc,
                    'num_heads_dec': self.model.num_heads_dec,
                    'channels_div': self.model.channels_div
                }
            }
            torch.save(autoencoder_state, os.path.join(self.ckpt_path, "autoencoder_components_valid.pt"))

    def load_model(self, ckpt):
        self.model.load_state_dict(ckpt)


def main():
    parser = argparse.ArgumentParser(
        description="SIEVE toy experiment (SE(3)-Transformer backbone). Other key=value arguments override config/config.yaml.")
    parser.add_argument("--mask", choices=MASKS, default="sphere",
                        help="sphere: SIEVE's spherical mask | noise: ellipsoid-noise mask | constant: learnable mask token")
    args, overrides = parser.parse_known_args()
    unknown_flags = [a for a in overrides if a.startswith("-")]
    if unknown_flags:
        parser.error(f"unrecognized arguments: {' '.join(unknown_flags)}")

    initialize(config_path="config", version_base="1.1")
    cfg = compose(config_name="config.yaml", overrides=overrides)
    if cfg.experiment.ckpt_path is None:
        cfg.experiment.ckpt_path = os.path.join("outputs", f"se3_{args.mask}_masking")

    ###### Fix seeds ######
    seed = cfg.experiment.seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    ###### Train and evaluate (Trainer also starts wandb if experiment.wandb is True) ######
    trainer = Trainer(cfg, mask=args.mask)
    trainer.train(cfg)

if __name__  == "__main__":
    main()