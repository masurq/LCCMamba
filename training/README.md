# LCCMamba training framework

This directory contains the public training path used for the full
SHAS+CHS configuration. Sampling is separated from the contrastive objective
so the selection rule can be inspected or replaced without changing the loss
algebra.

## Data layout

Prepare the training and validation splits independently. Files are paired by
filename stem, so their extensions may differ.

```text
path/to/train/
├── opt/   # optical images
├── sar/   # SAR/auxiliary-modality images
└── lbl/   # single-channel class-index masks

path/to/val/
├── opt/
├── sar/
└── lbl/
```

PNG, JPEG, and TIFF files are supported. The channel counts and normalization
statistics come from the selected YAML configuration. Dataset files are not
redistributed by this repository.

## Full objective

The released trainer minimizes

```text
L_seg = (CE(x1,Y) + CE(x2,Y) + CE(x3,Y)) / 3
        + CE(fused,Y)
        + (CE(branch_A,Y) + CE(branch_B,Y)) / 2

L_con = 0.5 * L_SHAS-A + 0.5 * L_SHAS-B + L_CHS
L_total = L_seg + 0.05 * L_con
```

Both SHAS and CHS feed the same pixel-wise supervised contrastive objective
(`temperature=0.1`, `base_temperature=0.07`). SHAS uses a 1:1 hard/easy target
quota for each eligible image/class group. CHS uses equal positive/negative
budgets; within each budget it prioritizes strong samples at an 80:20 target
ratio. The shared total sampling budget is 1,024, with per-group caps of 100
views for SHAS and 50 for CHS.

The YAML `enabled` switches are honored independently for SHAS and CHS. The
released SHAS definition uses `hard_mode: pred`; other values are rejected so
that a configuration cannot silently select an unimplemented sampling rule.

The complete selection rules are in `samplers.py`; the shared contrastive
objective and exact loss composition are in `losses.py`.

## Training

Run from the repository root:

```bash
python -m training.train \
  --config configs/whu.yaml \
  --train-root path/to/train \
  --val-root path/to/val \
  --output runs/whu_seed42 \
  --backbone-checkpoint pretrained/vssm1_tiny_0230s_ckpt_epoch_264.pth \
  --seed 42
```

The manuscript experiments initialize both streams from the released
VMamba-Tiny checkpoint. The modality-specific patch embeddings are excluded
when loading it. Omitting `--backbone-checkpoint` intentionally trains from a
random initialization and does not reproduce the paper setting.

To resume an interrupted run:

```bash
python -m training.train \
  --config configs/whu.yaml \
  --train-root path/to/train \
  --val-root path/to/val \
  --output runs/whu_seed42 \
  --resume runs/whu_seed42/last_checkpoint.pth \
  --seed 42
```

The output directory contains:

- `best_model.pth`: tensor-only state dictionary selected by validation mIoU;
- `last_checkpoint.pth`: model, optimizer, scheduler, epoch, and best score;
- `history.jsonl`: per-epoch loss components, OA, and mIoU;
- `resolved_config.yaml`: the exact resolved experiment configuration.

## Tests

The sampler and objective tests use synthetic tensors and do not require a
dataset or GPU:

```bash
pytest -q tests/test_sampling_and_loss.py
```
