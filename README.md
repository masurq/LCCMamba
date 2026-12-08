# LCCMamba Release

## 1. Introduction

This repository provides the official LCCMamba training framework, complete
SHAS and CHS sampling source code, the full loss implementation, pretrained
checkpoints, inference code, evaluation utilities, and experiment
configurations.

## 2. Method overview

LCCMamba is a dual-stream optical/SAR semantic-segmentation model. The released architecture uses a `MambaSeg_t` backbone with stage depths `[2, 2, 8, 2]` and dimensions `[96, 192, 384, 768]`, followed by the full multi-level fusion decoder. The preserved training configurations use SHAS for the unimodal contrastive branches and CHS for the fusion contrastive branch, with a shared sampling budget of 1,024.

The training implementation exposes the projection features, all deep-supervision
heads, the two unimodal heads, and the fused prediction used by the paper loss.
SHAS and CHS are implemented as independent, parameter-free samplers and share
one supervised contrastive objective.

## 3. Repository structure

```text
LCCMamba_release/
├── README.md
├── .gitignore
├── training/
│   ├── train.py
│   ├── model.py
│   ├── dataset.py
│   ├── samplers.py
│   ├── losses.py
│   └── README.md
├── tests/
│   └── test_sampling_and_loss.py
├── configs/
│   ├── whu.yaml
│   ├── potsdam.yaml
│   └── yeseg.yaml
├── pretrained/
│   └── checkpoint_info.txt
├── inference/
│   ├── predict.py
│   ├── model.py
│   ├── requirements.txt
│   └── model_source/
├── evaluation/
│   ├── metric.py
│   ├── evaluate.py
│   └── confusion_matrix.py
├── complexity/
│   ├── count_parameters.py
│   └── calculate_flops.py
└── examples/
    ├── optical/
    ├── sar/
    └── predictions/
```

## 4. Environment

The preserved evaluation logs used Python with PyTorch `2.7.1+cu128`. The minimal pinned package list is in `inference/requirements.txt`. A CUDA-capable environment is recommended for practical inference. The selective-scan implementation can fall back to PyTorch when its optimized extension is unavailable, but that fallback is substantially slower.

## 5. Installation

Run commands from the repository root. Create an isolated environment, install a PyTorch build suitable for the local CUDA driver, and install the remaining dependencies:

```bash
python -m venv .venv
```

Activate the newly created environment on Linux/macOS:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then install the dependencies:

```text
python -m pip install -r requirements.txt
```

If the pinned PyTorch build is not compatible with the target machine, install the matching official PyTorch build first and then install the other listed packages without replacing PyTorch.

## 6. Training, SHAS, CHS, and losses

Training and validation splits use the following same-stem layout:

```text
split/
├── opt/
├── sar/
└── lbl/
```

Run the full paper objective from the repository root:

```bash
python -m training.train \
    --config configs/whu.yaml \
    --train-root path/to/train \
    --val-root path/to/val \
    --output runs/whu_seed42 \
    --backbone-checkpoint pretrained/vssm1_tiny_0230s_ckpt_epoch_264.pth \
    --seed 42
```

The backbone checkpoint option is part of the manuscript setting; omitting it
trains the two VMamba streams from random initialization.

The exact released objective is:

```text
L_seg = (CE(x1,Y) + CE(x2,Y) + CE(x3,Y)) / 3
        + CE(fused,Y)
        + (CE(branch_A,Y) + CE(branch_B,Y)) / 2

L_con = 0.5 * L_SHAS-A + 0.5 * L_SHAS-B + L_CHS
L_total = L_seg + 0.05 * L_con
```

The default sampling budget is 1,024. SHAS uses a 1:1 hard/easy target quota
and at most 100 views per eligible image/class group. CHS uses equal
positive/negative budgets, prioritizes strong samples at an 80:20 target
ratio, and uses at most 50 views per group. Both feed the same supervised
contrastive loss with temperature 0.1 and base temperature 0.07.

The `sampling.SHAS.enabled` and `sampling.CHS.enabled` switches in each YAML
configuration enable or disable their respective contrastive branches. SHAS
uses prediction disagreement to define hard pixels, so its released and
currently supported `hard_mode` is `pred`; unsupported values fail with a
clear error instead of being silently ignored.

See [`training/README.md`](training/README.md) for the complete data contract,
resume command, output files, implementation map, and sampler tests.

## 7. Inference

Download the pretrained checkpoint from the GitHub Release assets. For example, to reproduce the WHU-OPT-SAR experiment, download:`LCCMamba_WHU.pth`

and place it in:
```text
pretrained/LCCMamba_WHU.pth
```

Paired optical and SAR images with the same filename stem should be placed in:

```text
examples/optical/
examples/sar/
```

The input images should be spatially aligned and have the channel numbers specified in the corresponding YAML configuration file.

Example command:

```bash
python inference/predict.py \
    --config configs/whu.yaml \
    --checkpoint pretrained/LCCMamba_WHU.pth
```

Predictions are saved in:

```text
examples/predictions/
```

as single-channel PNG masks containing predicted class indices.

Example images are not included because the original datasets are subject to redistribution restrictions.


## 8. Evaluation

Ground-truth and prediction masks must be single-channel PNG files with identical names and class-index values.

Ground-truth labels are not included in this repository because the original datasets are subject to redistribution restrictions. Users should obtain the corresponding datasets from their authorized sources and prepare the labels according to the original dataset protocols.

After generating predictions, run:

```bash
python evaluation/evaluate.py \
    --config configs/whu.yaml \
    --predictions examples/predictions \
    --labels path/to/labels
```

The evaluator reports OA, mIoU, mF1, Kappa, per-class IoU/F1, and the confusion matrix.

For every class, the implementation verifies:

\[
IoU = \frac{F1}{2-F1}
\]

The transformation is applied at the class level and does not imply that separately averaged mIoU and mF1 satisfy the same relationship.

## 9. Complexity analysis

After downloading the checkpoint from the GitHub Release assets, place it in the `pretrained/` directory. The fixed protocol is batch size 1, FP32, and a `256 × 256` optical/SAR image pair.

Example commands:

```bash
python complexity/count_parameters.py \
    --config configs/whu.yaml \
    --checkpoint pretrained/LCCMamba_WHU.pth

python complexity/calculate_flops.py \
    --config configs/whu.yaml \
    --checkpoint pretrained/LCCMamba_WHU.pth
```

The complexity analysis follows the same evaluation protocol used in the manuscript. The FLOP calculation includes the required handling of Mamba selective scan modules. FLOPs are reported using the convention that `1 MAC = 2 FLOPs`.


## 10. Available checkpoints

Due to GitHub file size limitations, pretrained checkpoints are distributed separately through the GitHub Release assets.

The repository initially contains only checkpoint metadata:

```text
pretrained/
└── checkpoint_info.txt
```

The following files can be downloaded from the GitHub Releases page:

- `LCCMamba_WHU.pth`
- `LCCMamba_Potsdam.pth`
- `LCCMamba_YESeg.pth`
- `vssm1_tiny_0230s_ckpt_epoch_264.pth`

After downloading, place the required checkpoints in the `pretrained/` directory:

```text
pretrained/
├── LCCMamba_WHU.pth
├── LCCMamba_Potsdam.pth
├── LCCMamba_YESeg.pth
├── vssm1_tiny_0230s_ckpt_epoch_264.pth
└── checkpoint_info.txt
```

The released checkpoints are described below:

| Dataset / Purpose | File | Input channels | Classes | Description |
|---|---|---:|---:|---|
| WHU-OPT-SAR | `LCCMamba_WHU.pth` | Optical 4, SAR 1 | 8 | Fine-tuned LCCMamba checkpoint for WHU-OPT-SAR experiments |
| Potsdam | `LCCMamba_Potsdam.pth` | Optical 4, SAR 1 | 6 | Fine-tuned LCCMamba checkpoint for Potsdam experiments |
| YESeg-OPT-SAR | `LCCMamba_YESeg.pth` | Optical 3, SAR 1 | 8 | Fine-tuned LCCMamba checkpoint for YESeg-OPT-SAR experiments |
| Backbone initialization | `vssm1_tiny_0230s_ckpt_epoch_264.pth` | - | - | Pretrained VMamba-Tiny backbone checkpoint used for model initialization |

The LCCMamba checkpoints contain the complete model parameters required for inference. The VMamba-Tiny checkpoint is provided as the pretrained backbone initialization weight.

## 11. Dataset description

- **WHU-OPT-SAR**: paired four-channel optical and one-channel SAR imagery. The released configuration has eight label indices; the background class is included in OA and omitted from macro IoU/F1, matching the preserved evaluation protocol.
- **Potsdam**: paired four-channel optical and one-channel auxiliary-modality imagery with six label indices. The preserved report averages IoU/F1 over classes 1–5.
- **YESeg-OPT-SAR**: paired three-channel optical and one-channel SAR imagery with eight label indices. The preserved report averages IoU/F1 over classes 1–6.

Dataset images and labels are not redistributed. Users must obtain each dataset from its authorized source and reproduce the split described by the corresponding experiment protocol.
