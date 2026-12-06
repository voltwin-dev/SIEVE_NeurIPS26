
import torch
import numpy as np
from hydra import compose, initialize
from omegaconf import OmegaConf
from train import Trainer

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

# Load config/config.yaml
initialize(config_path="config", version_base="1.1")
cfg = compose(config_name="config.yaml")

set_seed(cfg.experiment.seed)

trainer = Trainer(cfg, shuffle=True)

print(OmegaConf.to_yaml(cfg))

trainer.train(cfg)

# Run in the background:
# nohup python pretrain_sieve.py > pretrain.log 2>&1 &