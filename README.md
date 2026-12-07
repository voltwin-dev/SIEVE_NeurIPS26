<div align="center">

# SIEVE: Overcoming Topological Obstruction in Equivariant Self-Supervised Learning

**Jongann Lee, Sun Woo Park, Yun Young Choi**

**NeurIPS 2026**

[![Project Page](https://img.shields.io/badge/Project-Page-2ea44f.svg)](https://jongann-lee.github.io/project/sieve/)
[![arXiv](https://img.shields.io/badge/arXiv-2610.21087-b31b1b.svg)](https://arxiv.org/abs/2610.21087)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://neurips.cc/Conferences/2026)

**[Project Page](https://jongann-lee.github.io/project/sieve/)** · **[Paper](https://arxiv.org/abs/2610.21087)**

</div>

This repository contains the code to reproduce the results of the SIEVE paper:

- pretraining the SIEVE encoder on OpenShape,
- the toy dataset experiment,
- the downstream experiments: RNA surface segmentation, point cloud registration and point cloud completion.

## Contents

- [Repository structure](#repository-structure)
- [Pretrained weights](#pretrained-weights)
- [Installation](#installation)
- [Pretraining SIEVE](#pretraining-sieve)
- [Toy dataset experiment](#toy-dataset-experiment)
- [Downstream experiments](#downstream-experiments)
- [License & Patent Notice](#license--patent-notice)
- [Citation](#citation)

## Repository structure

| Folder | Contents |
|---|---|
| [`pretrain/`](./pretrain) | SIEVE pretraining on OpenShape: data preparation, single-GPU and multi-GPU training |
| [`toy_dataset_experiment/`](./toy_dataset_experiment) | Toy dataset generation and the masking experiments with GATr and SE(3)-Transformer backbones |
| [`downstream/`](./downstream) | `sieve_features.py` (the frozen SIEVE encoder) and, for each downstream task, an integration example and the experiment's config |
| `requirements.txt`, `setup_venv.sh` | The Python environment for the whole repository |

**Third-party code.** Three folders are external code, not SolverX code, and are not covered by the SolverX license:

- `pretrain/gatr/` and `toy_dataset_experiment/GATr_Backbone/gatr/`: [GATr](https://github.com/Qualcomm-AI-research/geometric-algebra-transformer) v1.4.3 by Qualcomm, under BSD-3-Clause-Clear.
- `toy_dataset_experiment/SE3_Transformer_Backbone/SE3Transformer/`: NVIDIA's [SE(3)-Transformer](https://github.com/NVIDIA/DeepLearningExamples/tree/master/DGLPyTorch/DrugDiscovery/SE3Transformer), under MIT.

Each of these folders keeps its original `LICENSE` and has a `THIRD_PARTY_NOTICE.md`. `downstream/registration/sieve_dcp.py` also adapts two classes from [learning3d](https://github.com/vinits5/learning3d) (MIT, notice in the file). [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) lists every third-party component and the terms of the datasets.

The downstream experiments run inside the original codebase of each task, which you clone from its upstream repository. [Downstream experiments](#downstream-experiments) shows where SIEVE plugs in.

## Pretrained weights

The pretrained SIEVE encoder used in the paper is available on Hugging Face: **[jongannlee/SIEVE_GATr_Weights_NeurIPS26](https://huggingface.co/jongannlee/SIEVE_GATr_Weights_NeurIPS26)**. It is for non-commercial academic and research use only (see [License & Patent Notice](#license--patent-notice)). To download it into `pretrain_weights/`:

```bash
hf download jongannlee/SIEVE_GATr_Weights_NeurIPS26 pretrained_SIEVE_encoder_weight.pt --local-dir pretrain_weights
```

If the model page asks you to accept its terms, accept them there and log in with `hf auth login` before downloading.

| | |
|---|---|
| Backbone | [GATr](https://github.com/Qualcomm-AI-research/geometric-algebra-transformer): 9 blocks, 16 multivector / 64 scalar hidden channels, 4 attention heads |
| Input | Point coordinates (embedded as PGA points) and one Gaussian-noise scalar per point |
| Output | 32 invariant scalar features per point |
| Pretraining data | OpenShape (Objaverse, ShapeNet, 3D-FUTURE, ABO), 2048 points per cloud |

To compute per-point features, put `downstream/sieve_features.py` and `pretrain/gatr/` on your Python path:

```python
import torch
from sieve_features import load_sieve_encoder, compute_sieve_features

encoder = load_sieve_encoder("pretrain_weights/pretrained_SIEVE_encoder_weight.pt", device="cuda")  # frozen, eval mode
points = torch.rand(8, 2048, 3, device="cuda") * 2 - 1    # [B, N, 3], roughly unit-sphere scale
features = compute_sieve_features(encoder, points)       # [B, N, 32]
```

- **Scalar input.** As in pretraining, the scalar input is Gaussian noise (`torch.randn`). `sieve_features.py` draws it for you, so set a seed if you need repeatable features.
- **Invariance and scale.** The features are invariant to rotations and translations of each cloud. They are not scale invariant, so give the encoder clouds at roughly unit-sphere scale, as in pretraining.

## Installation

One environment, defined at the repository root, serves the whole repository. It uses Python 3.11, PyTorch 2.7.1 with CUDA 12.8, PyTorch Geometric and xformers; the paper's runs used B200 GPUs. `setup_venv.sh` uses [uv](https://github.com/astral-sh/uv) to build `.venv` in the repository root from `requirements.txt`. It deletes any existing `.venv` there first.

```bash
./setup_venv.sh
source .venv/bin/activate
```

The SE(3)-Transformer backbone of the toy experiment additionally needs [DGL](https://www.dgl.ai/pages/start.html) (pick the build for your CUDA version) and `e3nn`.

The downstream experiments use the environment of each upstream codebase. On top of it, SIEVE needs:

```bash
pip install einops opt_einsum
pip install xformers --no-deps    # a build matching your torch version; GATr imports it
```

## Pretraining SIEVE

Run all commands from `pretrain/` with the environment above activated. The data scripts are in `pretrain/dataset/`, and `config/config.yaml` holds the settings of the paper's checkpoint.

**1. Download OpenShape.** `dataset/download_openshape.py` fetches the [OpenShape training data](https://huggingface.co/datasets/OpenShape/openshape-training-data): 3D-FUTURE, ABO, ShapeNet and the 160 Objaverse shards. It extracts them into `~/Dataset`; change `DATASET_ROOT` at the top of the script to download elsewhere. If it is interrupted, run it again: it skips the shards it has already finished. Each source dataset keeps its own terms of use. In particular, register with ShapeNet and accept the 3D-FUTURE license agreement before using the data, since the mirror does not ask you to. See [Datasets](./THIRD_PARTY_NOTICES.md#datasets) in `THIRD_PARTY_NOTICES.md`.

```bash
python dataset/download_openshape.py
```

**2. Downsample every cloud to 4096 points.** This is a one-time farthest point sampling pass on the GPU. `--in-root` is the extracted folder that contains `3D-FUTURE/`, `ABO/`, `Objaverse/` and `ShapeNet/`. The script writes float16 `.npy` files and an index `fps_index.json` to `--out-root`. It can be resumed.

```bash
python dataset/precompute_fps.py \
    --in-root  ~/Dataset/objaverse-processed/merged_for_training_final \
    --out-root path/to/OpenShape/fps4096
```

**3. Pack the clouds into one array.** Each cloud is centered and scaled to the unit sphere, then written to `packed.npy` (about 21.5 GB). Training loads this file into RAM.

```bash
python dataset/pack_fps.py path/to/OpenShape/fps4096
```

**4. Train.** Set `dataset.data_dir` in `config/config.yaml` to `path/to/OpenShape/fps4096`, or pass it on the command line. Any config entry can be overridden this way.

```bash
python train.py dataset.data_dir=path/to/OpenShape/fps4096
```

- **Sampling.** Each step samples 2048 of the 4096 points of every cloud.
- **Checkpoints.** They are written to `outputs/sieve_pretrain/`. `encoder_weights_epoch{N}.pt` holds the encoder alone, and `downstream/sieve_features.py` loads it in place of the paper's weights.
- **Logging.** To log to Weights & Biases, set `experiment.wandb: True` and your API key in the config.

**Multi-GPU (optional).** `multi_gpu_train.py` trains with DDP using `config/multi_gpu_config.yaml`. It reads the FPS files from step 2 directly, so it skips step 3. Set `dataset.data_dir` to `path/to/OpenShape/fps4096` and launch with torchrun. That config sets its own per-GPU batch size and learning rate.

```bash
torchrun --standalone --nproc_per_node=2 multi_gpu_train.py
```

## Toy dataset experiment

Run from `toy_dataset_experiment/` with the same environment.

**1. Generate the dataset.** The script creates 120 rectangular boxes and 120 rectangular tubes with 2048 points each, saved as `mesh_{class}_{index}.h5`:

```bash
cd Simple_Mesh_Generation
python create_simple_dataset.py path/to/toy_dataset
```

**2. Train.** Each backbone has one `train.py`; `--mask` picks the masking strategy. Run it from the backbone's folder, passing the dataset path (any `key=value` argument overrides `config/config.yaml`):

```bash
cd GATr_Backbone                  # or SE3_Transformer_Backbone
python train.py --mask sphere dataset.data_dir=path/to/toy_dataset
```

| `--mask` | Masking |
|---|---|
| `sphere` (default) | Spherical masking (SIEVE): each point is replaced by its projection onto the unit sphere around the cloud's centroid |
| `noise` | Noise masking: random points on an ellipsoid aligned with the cloud's principal axes |
| `constant` | A learned constant mask token shared by all points |

The GATr backbone also takes `--scalar-input constant` for the scalar-input ablation: all-ones scalar input instead of Gaussian noise (use it with `--mask sphere`).

Meshes 0–99 of each class are used for training and 100–119 for validation. Checkpoints go to `outputs/<backbone>_<mask>_masking` (`..._constant_input` for the ablation) unless `experiment.ckpt_path` is set.

## Downstream experiments

In every downstream experiment, the SIEVE encoder is frozen. Its 32 per-point features are added to the input of an unchanged downstream network, and only that network is trained.

| Task | Upstream code | Network input | Example and config |
|---|---|---|---|
| Registration (ModelNet40) | [learning3d](https://github.com/vinits5/learning3d) (DCP model) + [DCP](https://github.com/WangYueFt/dcp) (training protocol) | xyz + SIEVE (35 channels) | [`downstream/registration/`](./downstream/registration) |
| Completion (PCN) | [PCN-PyTorch](https://github.com/qinglew/PCN-PyTorch) | xyz + SIEVE (35 channels) | [`downstream/completion/`](./downstream/completion) |
| RNA surface segmentation | [shape-nets](https://github.com/Inria-Asclepios/shape-nets) (DiffusionNet, DeltaNet, PointNet++) | xyz + SIEVE (35) for DiffusionNet and DeltaNet, SIEVE only (32) for PointNet++ | [`downstream/rna_segmentation/`](./downstream/rna_segmentation) |

**Common setup for every task:**

1. Clone the upstream repository and set up its environment, then add the SIEVE packages from [Installation](#installation).
2. Copy `downstream/sieve_features.py`, the task's example file and the whole `pretrain/gatr/` folder next to the upstream training script.
3. Put the encoder weights in a `pretrain_weights/` folder there: `pretrained_SIEVE_encoder_weight.pt` from [Pretrained weights](#pretrained-weights), or your own `encoder_weights_epoch{N}.pt` from pretraining.
4. Apply the changes described at the top of the example file, and set the hyperparameters from the task's `config*.yaml`.

### Point cloud registration (DCP on ModelNet40)

The model comes from learning3d's DCP classes. The training protocol comes from the original DCP code: its ModelNet40 loader, loss and metrics. Training uses 1024 points, rotations up to 45° about each axis and translations in [-0.5, 0.5].

1. Clone both repositories:
   ```bash
   git clone https://github.com/vinits5/learning3d.git
   git clone https://github.com/WangYueFt/dcp.git
   export PYTHONPATH=$PWD:$PYTHONPATH      # makes the learning3d package importable
   ```
2. Copy `downstream/sieve_features.py`, `downstream/registration/sieve_dcp.py` and `pretrain/gatr/` into `dcp/`.
3. In `dcp/main.py`, build the model with `DCP_SIEVE(DGCNN_SIEVE_INPUT(emb_dims=512), cycle=False)`. Then replace `net(src, target)` with `forward_with_sieve(...)`, exactly as shown in the docstring of `sieve_dcp.py`.
4. Train with the settings in [`downstream/registration/config.yaml`](./downstream/registration/config.yaml): 250 epochs, batch size 32, Adam with lr 1e-3 and weight decay 1e-4, and MultiStepLR at epochs 75/150/200.

### Point cloud completion (PCN)

1. Clone [PCN-PyTorch](https://github.com/qinglew/PCN-PyTorch) and prepare the PCN dataset as described in its README.
2. Copy `downstream/sieve_features.py`, `downstream/completion/sieve_pcn.py` and `pretrain/gatr/` into the PCN-PyTorch root.
3. In `train.py` and `test.py`, make two changes:
   - Wrap the model as `model = widen_first_conv(PCN(16384, 1024, 4))`.
   - Call it as `model(pcn_input(sieve, p))` instead of `model(p)`.
4. Train with the settings in [`downstream/completion/config.yaml`](./downstream/completion/config.yaml): 400 epochs, batch size 32, Adam with lr 1e-4, StepLR(50, 0.7), and PCN's coarse/dense Chamfer loss schedule.

### RNA surface segmentation

1. Clone [shape-nets](https://github.com/Inria-Asclepios/shape-nets) and install it (`pip install -e .`).
2. Get the [RNA Surface Segmentation Dataset](https://github.com/nmwsharp/RNA-Surface-Segmentation-Dataset), which has 260 classes, following the [DiffusionNet instructions](https://github.com/nmwsharp/diffusion-net/tree/master/experiments/rna_mesh_segmentation).
3. For the head you want to run, copy `downstream/sieve_features.py`, `downstream/rna_segmentation/sieve_rna.py` and `pretrain/gatr/` into that head's folder in `experiments/segmentation/`:

   | Head | Folder | Model | Input |
   |---|---|---|---|
   | DiffusionNet | `diffnet/` | `C_in=35` | `diffusionnet_input(sieve, verts)`, one full mesh at a time |
   | DeltaNet | `deltaconv/` | `in_channels=35` | `deltanet_input(sieve, batch.pos, batch_size)` |
   | PointNet++ | `pointnet/` | `in_channels=32` | `pointnet2_input(sieve, batch.pos, batch_size)` |

   DeltaNet and PointNet++ use 2048 FPS points per surface.
4. Normalize positions as given in the `preprocess` entry of the head's config, before computing SIEVE features. Then train with that config:
   - [`config_diffusionnet.yaml`](./downstream/rna_segmentation/config_diffusionnet.yaml)
   - [`config_deltanet.yaml`](./downstream/rna_segmentation/config_deltanet.yaml)
   - [`config_pointnet2.yaml`](./downstream/rna_segmentation/config_pointnet2.yaml)

## License & Patent Notice

- **Non-Commercial Research License & Third-Party Notice:** SolverX-authored code and paper checkpoints in this repository are released under the **SolverX Non-Commercial Research License** (see [LICENSE](./LICENSE)). Free academic reproduction, modification, follow-on research, and paper publication are welcome. Third-party components—such as the **Qualcomm GATr** equivariant network module used as a backbone component—retain their respective original licenses and copyrights in their directories; SolverX claims no ownership over such third-party modules.
- **Pretrained Weights & Upstream Dataset Notice:** The paper reproduction checkpoints were pretrained using the OpenShape composite dataset (incorporating ShapeNet, 3D-FUTURE, Amazon Berkeley Objects, and Objaverse). In compliance with both the **SolverX Non-Commercial Research License** and the non-commercial terms of the underlying upstream datasets (e.g., ShapeNet, 3D-FUTURE, ABO), these pretrained weights are strictly restricted to **non-commercial academic and research use only** and may NOT be used for any commercial purpose.
- **Follow-on Models (Gated Access):** Extended follow-on pretrained models (such as the 26M encoder) are managed separately from this paper reproduction release; for research access inquiries, please contact `people@solverx.ai`.
- **Commercial Use Restrictions:** Any commercial deployment, paid API/service, customer project use, or commercial distribution of models directly trained, fine-tuned, or distilled using SolverX's core training modules or weights requires a **prior written commercial agreement** with SolverX.
- **Patent Pending:** Aspects of SIEVE are the subject of a pending patent application owned by SolverX (**KR Patent Application No. 10-2026-0149531**; international/priority filings reserved). No commercial patent rights are granted by this repository.
- **Inquiries:** For academic questions or commercial licensing inquiries, please contact `people@solverx.ai`.

See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) for the full list of third-party components and their licenses.

## Citation

```bibtex
@inproceedings{lee2026sieve,
  title     = {SIEVE: Overcoming Topological Obstruction in Equivariant Self-Supervised Learning},
  author    = {Lee, Jongann and Park, Sun Woo and Choi, Yun Young},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  eprint    = {2610.21087},
  archivePrefix = {arXiv}
}
```
