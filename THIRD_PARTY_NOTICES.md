# Third-Party Notices

The root [LICENSE](./LICENSE) (SolverX Non-Commercial Research License) covers only the SolverX-authored code listed under *SolverX-authored code* below. Every component listed under *Third-party code* stays under its own original license and copyright. SolverX claims no ownership over those components. Each upstream license file sits next to the code it covers.

## SolverX-authored code

| Path | Notes |
|---|---|
| `pretrain/` (everything except `pretrain/gatr/`) | SIEVE pretraining on OpenShape |
| `toy_dataset_experiment/` (everything except `GATr_Backbone/gatr/` and `SE3_Transformer_Backbone/SE3Transformer/`), including `Simple_Mesh_Generation/` | Toy dataset generation, toy experiment and mask ablation |
| `downstream/sieve_features.py` | Frozen SIEVE encoder for downstream tasks |
| `downstream/completion/`, `downstream/rna_segmentation/` | SIEVE integration examples and experiment configs |
| `downstream/registration/config.yaml`, `forward_with_sieve` in `downstream/registration/sieve_dcp.py` | SIEVE integration example and experiment config (see the learning3d row below for the rest of `sieve_dcp.py`) |
| `README.md`, `THIRD_PARTY_NOTICES.md`, `requirements.txt`, `setup_venv.sh`, `.gitignore` | Documentation and environment setup |

## Third-party code included in this repository

These components are external code. They are not SolverX code and are not covered by the root LICENSE. Each vendored folder keeps its original `LICENSE` and has a `THIRD_PARTY_NOTICE.md` saying where it comes from; the original copyright headers at the top of each source file are kept as published.

| Path | Upstream | License | Copyright |
|---|---|---|---|
| `pretrain/gatr/`, `toy_dataset_experiment/GATr_Backbone/gatr/` | [Qualcomm-AI-research/geometric-algebra-transformer](https://github.com/Qualcomm-AI-research/geometric-algebra-transformer), v1.4.3 | BSD-3-Clause-Clear (`gatr/LICENSE`). No patent rights granted. | © 2023–2025 Qualcomm Technologies, Inc. |
| `toy_dataset_experiment/SE3_Transformer_Backbone/SE3Transformer/` | [NVIDIA DeepLearningExamples – SE3Transformer](https://github.com/NVIDIA/DeepLearningExamples/tree/master/DGLPyTorch/DrugDiscovery/SE3Transformer), release 24.03 (`se3_transformer/model/` and `se3_transformer/runtime/utils.py`, gathered into one package with relative imports) | MIT (`SE3Transformer/LICENSE`) | © 2021-2022 NVIDIA CORPORATION & AFFILIATES |
| `downstream/registration/sieve_dcp.py`: `DGCNN_SIEVE_INPUT`, `DCP_SIEVE` (adapted from learning3d's `DGCNN` and `DCP`) | [vinits5/learning3d](https://github.com/vinits5/learning3d) | MIT. The full notice is reproduced at the top of `sieve_dcp.py` (so it travels with the file) and in `downstream/registration/LICENSE_learning3d`, verbatim from upstream, including its copyright line | learning3d authors |

The downstream instructions tell you to copy `pretrain/gatr/` into other codebases. Copy the whole folder, so its `LICENSE` and `THIRD_PARTY_NOTICE.md` go with it.

DCP itself is the method of [WangYueFt/dcp](https://github.com/WangYueFt/dcp) (Wang & Solomon, ICCV 2019); learning3d's implementation is a port of it.

## Downstream codebases (not included)

The downstream experiments run inside these upstream codebases, which you clone yourself (see the README). Their code is not redistributed here and stays under its own terms:

| Task | Upstream | License (as published upstream) |
|---|---|---|
| Registration (DCP model) | [vinits5/learning3d](https://github.com/vinits5/learning3d) | MIT. Note that learning3d's `ops/quaternion.py` comes from [facebookresearch/QuaterNet](https://github.com/facebookresearch/QuaterNet) under CC BY-NC 4.0. |
| Registration (training protocol, ModelNet40 loader) | [WangYueFt/dcp](https://github.com/WangYueFt/dcp) | README states MIT; no license file published upstream |
| Completion (PCN) | [qinglew/PCN-PyTorch](https://github.com/qinglew/PCN-PyTorch) | No license file published upstream |
| RNA segmentation (DiffusionNet, DeltaNet, PointNet++) | [Inria-Asclepios/shape-nets](https://github.com/Inria-Asclepios/shape-nets), which builds on [nmwsharp/diffusion-net](https://github.com/nmwsharp/diffusion-net) (MIT) and [rubenwiersma/deltaconv](https://github.com/rubenwiersma/deltaconv) (MIT) | No license file published upstream for shape-nets itself |

## Datasets

This repository ships no dataset files. Its scripts and instructions point to the datasets below. Each one is governed by its provider's terms, not by the SolverX license. Before using a dataset, get it from its provider and accept its terms yourself. The table summarizes the terms as published by each provider in December 2026; the linked source is authoritative. This summary is not legal advice.

| Dataset | Used for | Terms, as published by the provider | Source |
|---|---|---|---|
| OpenShape training data, fetched by `pretrain/dataset/download_openshape.py` | Pretraining | A processed redistribution of the four datasets below; their terms continue to apply. | [OpenShape/openshape-training-data](https://huggingface.co/datasets/OpenShape/openshape-training-data) |
| ↳ Objaverse 1.0 (Deitke et al., CVPR 2023) | Pretraining | The dataset is under ODC-By 1.0. Each object keeps its own Creative Commons license (mostly CC BY 4.0; some CC BY-NC 4.0, CC BY-NC-SA 4.0, CC BY-SA 4.0 or CC0). | [allenai/objaverse](https://huggingface.co/datasets/allenai/objaverse) |
| ↳ ShapeNet / ShapeNetCore (Chang et al., 2015) | Pretraining | ShapeNet Terms of Use: non-commercial research and educational use only; access may be shared only with colleagues who first agree to the same terms; if you work for a for-profit entity, it is bound too. Access requires registration. | [ShapeNet Terms of Use](https://huggingface.co/spaces/ShapeNet/README/blob/main/TERMS.md) |
| ↳ 3D-FUTURE (Fu et al., IJCV 2021) | Pretraining | 3D-FUTURE Data Sets Use License Agreement (Tao Bao (China) Software Co., Ltd., 28 March 2020): scientific research only; no commercialization or external services based on the data, its derivative works or results obtained from it (§3.3.3); name the data source when publishing results or sharing derivative works (§3.3.4); anyone you give derivative works to must comply with the agreement (§3.3.5). | [Agreement text](https://terms.aliyun.com/legal-agreement/terms/suit_bu1_ali_cloud/suit_bu1_ali_cloud202004171628_60052.html) |
| ↳ ABO, Amazon Berkeley Objects (Collins et al., CVPR 2022) | Pretraining | CC BY 4.0; credit Amazon.com for the data. | [ABO](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) |
| ModelNet40 (PointNet HDF5 version, loaded by the DCP code) | Registration | Princeton ModelNet: provided for academic research only; the CAD models' copyright stays with their original authors. | [ModelNet](https://modelnet.cs.princeton.edu/download.html) |
| PCN completion data (Yuan et al., 3DV 2018) | Completion | Derived from ShapeNetCore; the PCN authors state no separate data terms, so treat it under the ShapeNet Terms of Use. | [PCN](https://github.com/wentaoyuan/pcn) |
| RNA Surface Segmentation Dataset (Poulenard et al., 3DV 2019) | RNA segmentation | MIT License, © 2019 Poulenard, Rakotosaona, Ponty, Ovsjanikov; cite the paper. | [Dataset](https://github.com/nmwsharp/RNA-Surface-Segmentation-Dataset) |
| Toy meshes | Toy experiment | Generated locally by `toy_dataset_experiment/Simple_Mesh_Generation/` (SolverX code). No third-party data. | This repository |

**OpenShape download.** `download_openshape.py` fetches the data from OpenShape's public mirror, which does not ask you to register with ShapeNet or accept the 3D-FUTURE agreement. Do both yourself before using the data.

**Pretrained weight.** The pretrained SIEVE encoder weight on [Hugging Face](https://huggingface.co/jongannlee/SIEVE_GATr_Weights_NeurIPS26) was trained on the OpenShape data above (Objaverse, ShapeNet, 3D-FUTURE and ABO). Under the SolverX license and the non-commercial terms of those datasets, it is for non-commercial academic and research use only.
