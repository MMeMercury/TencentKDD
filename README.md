# TAAC2026 OneTrans Training Code

This directory contains a compact training pipeline for the TAAC2026 sample dataset built on the OneTrans PyTorch backbone.

## Layout

```text
Training Code
├── run.sh
├── train.py
├── model.py
├── dataset.py
├── trainer.py
├── utils.py
├── ns_groups.json
└── README.md
```

`main_pytorch.py` is kept as the OneTrans backbone implementation used by `model.py`.

## Files

- `run.sh`: Bash launcher with default TAAC2026 sample training arguments.
- `train.py`: CLI argument parsing and top-level training orchestration.
- `model.py`: TAAC OneTrans classifier and pyramid schedule.
- `dataset.py`: Hugging Face/local parquet loading and tensorization.
- `trainer.py`: DataLoader creation, train/eval loop, resume, and checkpoint state assembly.
- `utils.py`: logging, metrics, AMP helpers, seed setup, checkpoint helpers.
- `ns_groups.json`: placeholder grouping config for future grouped non-sequential tokenizers.

## Run

```bash
bash run.sh
```

Quick CPU smoke test:

```bash
bash run.sh --epochs 1 --batch-size 8 --max-rows 32 --device cpu --no-amp --d-model 32 --ffn-hidden 64 --multi-num 1 --num-pyramid-layers 2
```

Direct Python entry:

```bash
python -u train.py --epochs 5 --batch-size 32 --save-checkpoint
```

The old command is still supported:

```bash
python -u scripts/run_taac2026_sample.py --epochs 5 --batch-size 32 --save-checkpoint
```

## Checkpoints

Checkpoints are saved under:

```text
outputs/taac2026_sample/
```

Names are timestamped:

```text
best_model_YYYYMMDD_HHMMSS.pt
```

Resume from a checkpoint filename under the output directory:

```bash
python -u train.py --epochs 10 --batch-size 32 --resume best_model_YYYYMMDD_HHMMSS.pt --save-checkpoint
```

Or resume from an absolute path:

```bash
python -u train.py --epochs 10 --batch-size 32 --resume /path/to/best_model_YYYYMMDD_HHMMSS.pt --save-checkpoint
```
