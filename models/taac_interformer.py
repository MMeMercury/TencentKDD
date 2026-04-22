from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main_pytorch import InterFormerEncoder, NumericFieldTokenizer, SequenceMaskNet


class TAACInterFormerClassifier(nn.Module):
    def __init__(
        self,
        non_seq_dim: int,
        seq_feature_dim: int,
        num_classes: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        num_cls_tokens: int,
        num_pma_tokens: int,
        num_recent_tokens: int,
        interaction_backbone: str = "dhen",
        interaction_layers: int = 2,
        dcn_layers: int = 2,
        cross_low_rank: int = 32,
        summary_hidden: int = 256,
        interaction_hidden: int = 512,
        sequence_hidden: int = 256,
        classifier_hidden: int = 512,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.non_seq_tokenizer = NumericFieldTokenizer(num_fields=non_seq_dim, d_model=d_model)
        self.seq_tokenizer = SequenceMaskNet(
            num_sequence_fields=seq_feature_dim,
            d_model=d_model,
            hidden_dim=max(seq_feature_dim * d_model, d_model * 2),
            dropout=dropout,
        )
        self.encoder = InterFormerEncoder(
            non_seq_tokens=non_seq_dim,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            num_cls_tokens=num_cls_tokens,
            num_pma_tokens=num_pma_tokens,
            num_recent_tokens=num_recent_tokens,
            interaction_backbone=interaction_backbone,
            interaction_layers=interaction_layers,
            dcn_layers=dcn_layers,
            cross_low_rank=cross_low_rank,
            summary_hidden=summary_hidden,
            interaction_hidden=interaction_hidden,
            sequence_hidden=sequence_hidden,
            dropout=dropout,
            rope_base=rope_base,
        )
        fused_dim = (num_cls_tokens + num_cls_tokens + num_pma_tokens + num_recent_tokens) * d_model
        mid_dim = max(classifier_hidden // 2, d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, classifier_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, mid_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, num_classes),
        )

    def forward(self, non_seq_x: torch.Tensor, seq_x: torch.Tensor) -> torch.Tensor:
        non_seq_tokens = self.non_seq_tokenizer(non_seq_x)
        seq_tokens = self.seq_tokenizer(seq_x)
        _, _, non_seq_summary, seq_summary = self.encoder(non_seq_tokens=non_seq_tokens, seq_tokens=seq_tokens)
        fused = torch.cat([non_seq_summary.flatten(start_dim=1), seq_summary.flatten(start_dim=1)], dim=1)
        return self.head(fused)
