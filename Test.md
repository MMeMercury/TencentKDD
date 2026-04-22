# `run_taac2026_sample.py` Command Examples

## Basic training

```bash
python scripts/run_taac2026_sample.py --epochs 10 --batch-size 32
```

## Train and save a checkpoint

Saved files use timestamped names such as `best_model_20260416_120000.pt`.

```bash
python scripts/run_taac2026_sample.py --epochs 5 --batch-size 32 --save-checkpoint
```

## Choose the interaction backbone

Available values:

- `dhen`
- `dot`
- `dcn`

Examples:

```bash
python scripts/run_taac2026_sample.py --epochs 5 --batch-size 32 --interaction-backbone dhen
python scripts/run_taac2026_sample.py --epochs 5 --batch-size 32 --interaction-backbone dot
python scripts/run_taac2026_sample.py --epochs 5 --batch-size 32 --interaction-backbone dcn
```

## Tune InterFormer summarization tokens

```bash
python scripts/run_taac2026_sample.py --epochs 5 --batch-size 32 --num-cls-tokens 4 --num-pma-tokens 2 --num-recent-tokens 2
```

## Enable or disable mixed precision

CUDA enables AMP by default.

```bash
python scripts/run_taac2026_sample.py --epochs 5 --batch-size 32
python scripts/run_taac2026_sample.py --epochs 5 --batch-size 32 --amp-dtype bf16
python scripts/run_taac2026_sample.py --epochs 5 --batch-size 32 --no-amp
```

## Resume from an existing checkpoint

`--resume` accepts either:

- a checkpoint filename under `output-dir`
- or an absolute checkpoint path

Resume restores:

- model weights
- optimizer state
- GradScaler state
- finished epoch
- best validation AUC

Examples:

```bash
python scripts/run_taac2026_sample.py --epochs 10 --batch-size 32 --resume best_model_20260416_120000.pt
python scripts/run_taac2026_sample.py --epochs 10 --batch-size 32 --resume best_model_20260416_120000.pt --save-checkpoint
python scripts/run_taac2026_sample.py --epochs 10 --batch-size 32 --resume D:\Users\WESTBROOK\PycharmProjects\RecAlgo\Interformer_Pytorch\outputs\taac2026_sample\best_model_20260416_120000.pt
```

## Read a local parquet

```bash
python scripts/run_taac2026_sample.py --local-parquet D:\path\to\demo_1000.parquet --epochs 5 --batch-size 32
```

## Common tuning options

```bash
python scripts/run_taac2026_sample.py ^
  --epochs 5 ^
  --batch-size 32 ^
  --seq-len 16 ^
  --d-model 128 ^
  --num-heads 4 ^
  --num-layers 3 ^
  --num-cls-tokens 4 ^
  --num-pma-tokens 2 ^
  --num-recent-tokens 2 ^
  --interaction-backbone dhen ^
  --interaction-layers 2 ^
  --dcn-layers 2 ^
  --cross-low-rank 32 ^
  --lr 1e-3 ^
  --weight-decay 1e-4
```

## Show all options

```bash
python scripts/run_taac2026_sample.py --help
```
