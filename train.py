from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
BACKBONE_ROOT = PROJECT_ROOT.parent
for import_path in (PROJECT_ROOT, BACKBONE_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

# Import datasets before torch in this environment. Some conda builds can exit
# when torch is imported first and datasets loads native dependencies later.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import datasets  # noqa: F401
import huggingface_hub  # noqa: F401
import torch

from Training_code.dataset import build_tensors, load_train_split
from Training_code.trainer import train
from Training_code.utils import build_scaler, log, parse_device_type, resolve_amp_dtype, set_seed, should_enable_amp, take_rows


MASK_TYPE_CHOICES = ("paper_causal", "origin", "hard_mask", "bimask_soft", "bimask_hard")


def normalize_mask_type(mask_type: str) -> str:
    return mask_type.strip().lower().replace("-", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train OneTrans on TAAC2026 sample data.")
    parser.add_argument("--dataset-id", default="TAAC2026/data_sample_1000")
    parser.add_argument("--local-parquet", type=Path, default=None, help="Read a local parquet instead of Hugging Face.")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / ".cache" / "taac2026")
    parser.add_argument("--max-rows", type=int, default=None, help="Limit rows for quick checks.")
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--ns-len", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ffn-hidden", type=int, default=256)
    parser.add_argument("--multi-num", type=int, default=4)
    parser.add_argument("--num-pyramid-layers", type=int, default=6)
    parser.add_argument("--pyramid-align", type=int, default=32)
    parser.add_argument(
        "--mask_type",
        "--mask-type",
        type=normalize_mask_type,
        choices=MASK_TYPE_CHOICES,
        default="paper_causal",
    )
    parser.add_argument("--sep-token", dest="use_sep_token", action="store_true")
    parser.add_argument("--no-sep-token", dest="use_sep_token", action="store_false")
    parser.set_defaults(use_sep_token=True)
    parser.add_argument("--activation-checkpoint", dest="use_checkpoint", action="store_true")
    parser.add_argument("--no-activation-checkpoint", dest="use_checkpoint", action="store_false")
    parser.set_defaults(use_checkpoint=False)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", dest="amp", action="store_true")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=torch.cuda.is_available())
    parser.add_argument("--amp-dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "taac2026_sample")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--save-checkpoint", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device_type = parse_device_type(args.device)
    amp_dtype = resolve_amp_dtype(args.amp_dtype)
    use_amp = should_enable_amp(device_type=device_type, amp=args.amp, amp_dtype=args.amp_dtype)
    scaler = build_scaler(device_type=device_type, use_amp=use_amp, amp_dtype=amp_dtype)

    log(f"[run] output_dir={args.output_dir}")
    if args.save_checkpoint:
        log("[run] checkpoint will be saved after training finishes")
    else:
        log("[run] checkpoint saving is disabled; add --save-checkpoint to save a .pt file")

    log("[run] loading dataset")
    dataset = load_train_split(args.dataset_id, args.cache_dir, args.local_parquet)
    log("[run] building tensors")
    rows = take_rows(dataset, args.max_rows)
    non_seq_x, seq_x, labels, metadata = build_tensors(rows, args.seq_len)

    train(
        args=args,
        non_seq_x=non_seq_x,
        seq_x=seq_x,
        labels=labels,
        metadata=metadata,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
        scaler=scaler,
    )


if __name__ == "__main__":
    main()
