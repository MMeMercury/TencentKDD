from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import torch


def log(message: str) -> None:
    print(message, flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_indices(size: int, val_ratio: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(size, generator=generator)
    if size < 2:
        return indices, indices

    val_size = max(1, int(size * val_ratio))
    train_size = max(1, size - val_size)
    if train_size + val_size > size:
        val_size = size - train_size
    if val_size == 0:
        return indices, indices[:0]
    return indices[:train_size], indices[train_size:]


def take_rows(dataset: Any, max_rows: int | None) -> list[dict[str, Any]]:
    total = len(dataset) if max_rows is None else min(len(dataset), max_rows)
    return [dataset[idx] for idx in range(total)]


def json_ready_args(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in vars(args).items():
        payload[key] = str(value) if isinstance(value, Path) else value
    return payload


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=-1)
    return (predictions == labels).float().mean().item()


def binary_auc_from_scores(scores: torch.Tensor, labels: torch.Tensor) -> float:
    labels = labels.to(torch.long)
    pos_mask = labels == 1
    neg_mask = labels == 0
    pos_count = int(pos_mask.sum().item())
    neg_count = int(neg_mask.sum().item())
    if pos_count == 0 or neg_count == 0:
        return float("nan")

    order = torch.argsort(scores)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(1, scores.numel() + 1, device=scores.device, dtype=torch.float32)
    pos_ranks = ranks[pos_mask].sum()
    auc = (pos_ranks - pos_count * (pos_count + 1) / 2.0) / (pos_count * neg_count)
    return float(auc.item())


def multiclass_auc_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    num_classes = logits.size(1)
    if num_classes == 2:
        probs = torch.softmax(logits, dim=-1)[:, 1]
        return binary_auc_from_scores(probs, labels)

    probs = torch.softmax(logits, dim=-1)
    auc_values: list[float] = []
    for class_idx in range(num_classes):
        class_scores = probs[:, class_idx]
        class_labels = (labels == class_idx).to(torch.long)
        auc = binary_auc_from_scores(class_scores, class_labels)
        if not math.isnan(auc):
            auc_values.append(auc)

    if not auc_values:
        return float("nan")
    return sum(auc_values) / len(auc_values)


def parse_device_type(device: str) -> str:
    return torch.device(device).type


def resolve_amp_dtype(amp_dtype: str) -> torch.dtype:
    if amp_dtype == "fp16":
        return torch.float16
    if amp_dtype == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported amp dtype: {amp_dtype}")


def should_enable_amp(device_type: str, amp: bool, amp_dtype: str) -> bool:
    if not amp:
        return False
    if device_type != "cuda":
        return False
    if amp_dtype == "bf16" and not torch.cuda.is_bf16_supported():
        return False
    return True


def build_scaler(device_type: str, use_amp: bool, amp_dtype: torch.dtype) -> torch.amp.GradScaler:
    scaler_enabled = use_amp and device_type == "cuda" and amp_dtype == torch.float16
    return torch.amp.GradScaler(device=device_type, enabled=scaler_enabled)


def autocast_context(device_type: str, amp_dtype: torch.dtype, use_amp: bool) -> contextlib.AbstractContextManager[Any]:
    return torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp)


def build_checkpoint_name(prefix: str = "best_model") -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"


def resolve_resume_path(output_dir: Path, resume_arg: str) -> Path:
    resume_path = Path(resume_arg)
    if resume_path.is_absolute():
        return resume_path
    candidate = output_dir / resume_path
    if candidate.exists():
        return candidate
    return resume_path


def load_checkpoint_state(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: str,
) -> tuple[int, float]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])

    optimizer_state = checkpoint.get("optimizer")
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)

    scaler_state = checkpoint.get("scaler")
    if scaler_state is not None and scaler.is_enabled():
        scaler.load_state_dict(scaler_state)

    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    best_val_auc = float(checkpoint.get("best_val_auc", float("-inf")))
    return start_epoch, best_val_auc


def save_run_artifacts(
    output_dir: Path,
    metadata: dict[str, Any],
    args_payload: dict[str, Any],
    checkpoint_state: dict[str, Any] | None,
    save_checkpoint: bool,
) -> None:
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps({**metadata, "args": args_payload}, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[run] metadata saved to {metadata_path}")

    if save_checkpoint and checkpoint_state is not None:
        checkpoint_path = output_dir / build_checkpoint_name()
        torch.save(checkpoint_state, checkpoint_path)
        log(f"[run] checkpoint saved to {checkpoint_path}")
