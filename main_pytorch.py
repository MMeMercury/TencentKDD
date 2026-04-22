from __future__ import annotations

import math

import torch
from torch import nn

VALID_INTERACTION_BACKBONES = {"dhen", "dot", "dcn"}


class TokenWiseMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        output_dim = input_dim if output_dim is None else output_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NumericFieldTokenizer(nn.Module):
    def __init__(self, num_fields: int, d_model: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_fields, d_model))
        self.bias = nn.Parameter(torch.zeros(num_fields, d_model))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class SequenceMaskNet(nn.Module):
    def __init__(self, num_sequence_fields: int, d_model: int, hidden_dim: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        self.num_sequence_fields = num_sequence_fields
        self.d_model = d_model
        input_dim = num_sequence_fields * d_model
        hidden_dim = max(input_dim, d_model * 2) if hidden_dim is None else hidden_dim
        self.field_weight = nn.Parameter(torch.empty(num_sequence_fields, d_model))
        self.field_bias = nn.Parameter(torch.zeros(num_sequence_fields, d_model))
        nn.init.xavier_uniform_(self.field_weight)
        self.mask_mlp = TokenWiseMLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=input_dim, dropout=dropout)
        self.lce_mlp = TokenWiseMLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        embedded = x.unsqueeze(-1) * self.field_weight.unsqueeze(0).unsqueeze(0) + self.field_bias.unsqueeze(0).unsqueeze(0)
        merged = embedded.view(batch_size, seq_len, self.num_sequence_fields * self.d_model)
        masked = merged * torch.sigmoid(self.mask_mlp(merged))
        return self.lce_mlp(masked)


class LinearCompressedEmbedding(nn.Module):
    def __init__(self, input_tokens: int, output_tokens: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_tokens, output_tokens))
        self.bias = nn.Parameter(torch.zeros(output_tokens))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        compressed = torch.matmul(x_t, self.weight) + self.bias
        return compressed.transpose(1, 2)


class SelfGating(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = d_model * 2 if hidden_dim is None else hidden_dim
        self.gate_mlp = TokenWiseMLP(input_dim=d_model, hidden_dim=hidden_dim, output_dim=d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x * self.gate_mlp(x))


class NonSequenceSummarizer(nn.Module):
    def __init__(self, input_tokens: int, output_tokens: int, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.compress = LinearCompressedEmbedding(input_tokens=input_tokens, output_tokens=output_tokens)
        self.gating = SelfGating(d_model=d_model, hidden_dim=hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gating(self.compress(x))


class PoolingMultiHeadAttention(nn.Module):
    def __init__(self, num_seed_vectors: int, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.num_seed_vectors = num_seed_vectors
        self.seed_vectors = (
            nn.Parameter(torch.randn(num_seed_vectors, d_model) * 0.02) if num_seed_vectors > 0 else None
        )
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_seed_vectors == 0:
            return x[:, :0, :]
        query = self.seed_vectors.unsqueeze(0).expand(x.size(0), -1, -1)
        pooled, _ = self.attn(query, x, x, need_weights=False)
        return pooled


class SequenceSummarizer(nn.Module):
    def __init__(
        self,
        num_cls_tokens: int,
        num_pma_tokens: int,
        num_recent_tokens: int,
        d_model: int,
        num_heads: int,
        hidden_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_cls_tokens = num_cls_tokens
        self.num_recent_tokens = num_recent_tokens
        self.pma = PoolingMultiHeadAttention(num_seed_vectors=num_pma_tokens, d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.gating = SelfGating(d_model=d_model, hidden_dim=hidden_dim, dropout=dropout)
        self.output_tokens = num_cls_tokens + num_pma_tokens + num_recent_tokens

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        cls_tokens = seq[:, : self.num_cls_tokens, :]
        behavior_tokens = seq[:, self.num_cls_tokens :, :]
        pma_source = behavior_tokens if behavior_tokens.size(1) > 0 else seq
        pma_tokens = self.pma(pma_source)
        recent_tokens = behavior_tokens[:, -self.num_recent_tokens :, :] if self.num_recent_tokens > 0 else seq[:, :0, :]
        summary = torch.cat([cls_tokens, pma_tokens, recent_tokens], dim=1)
        return self.gating(summary)


class DotProductInteraction(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(x, x.transpose(-1, -2)) / math.sqrt(x.size(-1))
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        return self.proj(torch.matmul(weights, x))


class CrossLayer(nn.Module):
    def __init__(self, num_tokens: int, d_model: int, low_rank: int, dropout: float = 0.0) -> None:
        super().__init__()
        low_rank = min(low_rank, num_tokens)
        self.token_u = nn.Linear(num_tokens, low_rank, bias=False)
        self.token_v = nn.Linear(low_rank, num_tokens, bias=True)
        self.feature_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        token_mixed = self.token_v(self.token_u(x.transpose(1, 2))).transpose(1, 2)
        feature_mixed = self.feature_proj(x)
        return x0 * feature_mixed + self.dropout(token_mixed) + x


class DCNInteraction(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        num_layers: int = 2,
        low_rank: int = 32,
        deep_hidden: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.cross_layers = nn.ModuleList(
            [CrossLayer(num_tokens=num_tokens, d_model=d_model, low_rank=low_rank, dropout=dropout) for _ in range(num_layers)]
        )
        self.deep = TokenWiseMLP(input_dim=d_model, hidden_dim=deep_hidden, output_dim=d_model, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x
        cross = x
        for layer in self.cross_layers:
            cross = layer(x0, cross)
        return self.norm(cross + self.deep(x))


class DHENLayer(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        dcn_layers: int,
        low_rank: int,
        deep_hidden: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dot_interaction = DotProductInteraction(d_model=d_model, dropout=dropout)
        self.dcn_interaction = DCNInteraction(
            num_tokens=num_tokens,
            d_model=d_model,
            num_layers=dcn_layers,
            low_rank=low_rank,
            deep_hidden=deep_hidden,
            dropout=dropout,
        )
        self.ensemble_proj = nn.Linear(d_model * 2, d_model)
        self.shortcut = TokenWiseMLP(input_dim=d_model, hidden_dim=deep_hidden, output_dim=d_model, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dot_out = self.dot_interaction(x)
        dcn_out = self.dcn_interaction(x)
        ensemble = self.ensemble_proj(torch.cat([dot_out, dcn_out], dim=-1))
        shortcut = self.shortcut(x)
        return self.norm(ensemble + shortcut)


class DHENInteraction(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        num_layers: int = 2,
        dcn_layers: int = 2,
        low_rank: int = 32,
        deep_hidden: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DHENLayer(
                    num_tokens=num_tokens,
                    d_model=d_model,
                    dcn_layers=dcn_layers,
                    low_rank=low_rank,
                    deep_hidden=deep_hidden,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class DotInteractionStack(nn.Module):
    def __init__(self, d_model: int, num_layers: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.ModuleList([DotProductInteraction(d_model=d_model, dropout=dropout) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for interaction, norm in zip(self.layers, self.norms):
            x = norm(x + interaction(x))
        return x


class DCNInteractionStack(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        num_layers: int,
        low_rank: int,
        deep_hidden: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DCNInteraction(
                    num_tokens=num_tokens,
                    d_model=d_model,
                    num_layers=1,
                    low_rank=low_rank,
                    deep_hidden=deep_hidden,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for interaction, norm in zip(self.layers, self.norms):
            x = norm(x + interaction(x))
        return x


class InteractionArch(nn.Module):
    def __init__(
        self,
        non_seq_tokens: int,
        seq_summary_tokens: int,
        d_model: int,
        backbone: str = "dhen",
        interaction_layers: int = 2,
        dcn_layers: int = 2,
        low_rank: int = 32,
        hidden_dim: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if backbone not in VALID_INTERACTION_BACKBONES:
            raise ValueError(f"Unsupported interaction backbone: {backbone}")

        total_tokens = non_seq_tokens + seq_summary_tokens
        if backbone == "dhen":
            self.interaction = DHENInteraction(
                num_tokens=total_tokens,
                d_model=d_model,
                num_layers=interaction_layers,
                dcn_layers=dcn_layers,
                low_rank=low_rank,
                deep_hidden=hidden_dim,
                dropout=dropout,
            )
        elif backbone == "dot":
            self.interaction = DotInteractionStack(d_model=d_model, num_layers=interaction_layers, dropout=dropout)
        else:
            self.interaction = DCNInteractionStack(
                num_tokens=total_tokens,
                d_model=d_model,
                num_layers=interaction_layers,
                low_rank=low_rank,
                deep_hidden=hidden_dim,
                dropout=dropout,
            )

        self.output_projector = LinearCompressedEmbedding(input_tokens=total_tokens, output_tokens=non_seq_tokens)
        self.output_mlp = TokenWiseMLP(input_dim=d_model, hidden_dim=hidden_dim, output_dim=d_model, dropout=dropout)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, non_seq: torch.Tensor, seq_summary: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([non_seq, seq_summary], dim=1)
        interacted = self.interaction(fused)
        projected = self.output_projector(interacted)
        return self.output_norm(self.output_mlp(projected))


class PersonalizedFFN(nn.Module):
    def __init__(self, num_summary_tokens: int, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.weight_generator = nn.Linear(num_summary_tokens, d_model, bias=False)
        self.bias_generator = nn.Sequential(
            nn.Linear(num_summary_tokens * d_model, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.output = TokenWiseMLP(input_dim=d_model, hidden_dim=hidden_dim, output_dim=d_model, dropout=dropout)

    def forward(self, non_seq_summary: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        summary_t = non_seq_summary.transpose(1, 2)
        dynamic_weight = self.weight_generator(summary_t)
        transformed = torch.einsum("btd,bdh->bth", seq, dynamic_weight)
        bias = self.bias_generator(non_seq_summary.flatten(start_dim=1)).unsqueeze(1)
        return self.output(transformed + bias)


class RotaryMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, rope_base: float = 10000.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for rotary attention")
        self.rope_base = rope_base
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def _build_rope_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(seq_len, device=device, dtype=dtype)
        inv_freq = 1.0 / (
            self.rope_base ** (torch.arange(0, self.head_dim, 2, device=device, dtype=dtype) / self.head_dim)
        )
        freqs = torch.outer(positions, inv_freq)
        cos = freqs.cos().unsqueeze(0).unsqueeze(0)
        sin = freqs.sin().unsqueeze(0).unsqueeze(0)
        return cos, sin

    def _apply_rotary(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x_even = x[..., ::2]
        x_odd = x[..., 1::2]
        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos
        return torch.stack([rotated_even, rotated_odd], dim=-1).flatten(start_dim=-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))
        cos, sin = self._build_rope_cache(seq_len=x.size(1), device=x.device, dtype=x.dtype)
        q = self._apply_rotary(q, cos, sin)
        k = self._apply_rotary(k, cos, sin)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().view(x.size(0), x.size(1), self.d_model)
        return self.out_proj(context)


class SequenceArch(nn.Module):
    def __init__(
        self,
        num_summary_tokens: int,
        d_model: int,
        num_heads: int,
        hidden_dim: int,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.pffn_norm = nn.LayerNorm(d_model)
        self.attn_norm = nn.LayerNorm(d_model)
        self.pffn = PersonalizedFFN(
            num_summary_tokens=num_summary_tokens,
            d_model=d_model,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.attn = RotaryMultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_base=rope_base,
        )

    def forward(self, non_seq_summary: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        seq = seq + self.pffn(non_seq_summary=non_seq_summary, seq=self.pffn_norm(seq))
        seq = seq + self.attn(self.attn_norm(seq))
        return seq


class InterFormerBlock(nn.Module):
    def __init__(
        self,
        non_seq_tokens: int,
        num_cls_tokens: int,
        num_pma_tokens: int,
        num_recent_tokens: int,
        d_model: int,
        num_heads: int,
        interaction_backbone: str = "dhen",
        interaction_layers: int = 2,
        dcn_layers: int = 2,
        cross_low_rank: int = 32,
        summary_hidden: int = 256,
        interaction_hidden: int = 512,
        sequence_hidden: int = 256,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.non_seq_summarizer = NonSequenceSummarizer(
            input_tokens=non_seq_tokens,
            output_tokens=num_cls_tokens,
            d_model=d_model,
            hidden_dim=summary_hidden,
            dropout=dropout,
        )
        self.sequence_summarizer = SequenceSummarizer(
            num_cls_tokens=num_cls_tokens,
            num_pma_tokens=num_pma_tokens,
            num_recent_tokens=num_recent_tokens,
            d_model=d_model,
            num_heads=num_heads,
            hidden_dim=summary_hidden,
            dropout=dropout,
        )
        self.interaction_arch = InteractionArch(
            non_seq_tokens=non_seq_tokens,
            seq_summary_tokens=self.sequence_summarizer.output_tokens,
            d_model=d_model,
            backbone=interaction_backbone,
            interaction_layers=interaction_layers,
            dcn_layers=dcn_layers,
            low_rank=cross_low_rank,
            hidden_dim=interaction_hidden,
            dropout=dropout,
        )
        self.sequence_arch = SequenceArch(
            num_summary_tokens=num_cls_tokens,
            d_model=d_model,
            num_heads=num_heads,
            hidden_dim=sequence_hidden,
            dropout=dropout,
            rope_base=rope_base,
        )

    def forward(self, non_seq: torch.Tensor, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        non_seq_summary = self.non_seq_summarizer(non_seq)
        seq_summary = self.sequence_summarizer(seq)
        next_non_seq = self.interaction_arch(non_seq=non_seq, seq_summary=seq_summary)
        next_seq = self.sequence_arch(non_seq_summary=non_seq_summary, seq=seq)
        return next_non_seq, next_seq


class InterFormerEncoder(nn.Module):
    def __init__(
        self,
        non_seq_tokens: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        num_cls_tokens: int = 4,
        num_pma_tokens: int = 2,
        num_recent_tokens: int = 2,
        interaction_backbone: str = "dhen",
        interaction_layers: int = 2,
        dcn_layers: int = 2,
        cross_low_rank: int = 32,
        summary_hidden: int = 256,
        interaction_hidden: int = 512,
        sequence_hidden: int = 256,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.initial_non_seq_summarizer = NonSequenceSummarizer(
            input_tokens=non_seq_tokens,
            output_tokens=num_cls_tokens,
            d_model=d_model,
            hidden_dim=summary_hidden,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [
                InterFormerBlock(
                    non_seq_tokens=non_seq_tokens,
                    num_cls_tokens=num_cls_tokens,
                    num_pma_tokens=num_pma_tokens,
                    num_recent_tokens=num_recent_tokens,
                    d_model=d_model,
                    num_heads=num_heads,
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
                for _ in range(num_layers)
            ]
        )
        self.final_non_seq_summarizer = NonSequenceSummarizer(
            input_tokens=non_seq_tokens,
            output_tokens=num_cls_tokens,
            d_model=d_model,
            hidden_dim=summary_hidden,
            dropout=dropout,
        )
        self.final_sequence_summarizer = SequenceSummarizer(
            num_cls_tokens=num_cls_tokens,
            num_pma_tokens=num_pma_tokens,
            num_recent_tokens=num_recent_tokens,
            d_model=d_model,
            num_heads=num_heads,
            hidden_dim=summary_hidden,
            dropout=dropout,
        )

    def forward(
        self,
        non_seq_tokens: torch.Tensor,
        seq_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        init_summary = self.initial_non_seq_summarizer(non_seq_tokens)
        seq_tokens = torch.cat([init_summary, seq_tokens], dim=1)
        for block in self.blocks:
            non_seq_tokens, seq_tokens = block(non_seq=non_seq_tokens, seq=seq_tokens)
        final_non_seq_summary = self.final_non_seq_summarizer(non_seq_tokens)
        final_seq_summary = self.final_sequence_summarizer(seq_tokens)
        return non_seq_tokens, seq_tokens, final_non_seq_summary, final_seq_summary


def main() -> None:
    torch.manual_seed(0)

    batch_size = 4
    non_seq_dim = 12
    seq_len = 6
    seq_feature_dim = 5
    d_model = 16

    non_seq_x = torch.randn(batch_size, non_seq_dim)
    seq_x = torch.randn(batch_size, seq_len, seq_feature_dim)

    non_seq_tokenizer = NumericFieldTokenizer(num_fields=non_seq_dim, d_model=d_model)
    seq_tokenizer = SequenceMaskNet(num_sequence_fields=seq_feature_dim, d_model=d_model, hidden_dim=64)

    non_seq_tokens = non_seq_tokenizer(non_seq_x)
    seq_tokens = seq_tokenizer(seq_x)
    print("Non-sequence feature [batch_size, non_seq_dim]:", tuple(non_seq_x.shape))
    print("Tokenized non-sequence feature [batch_size, non_seq_dim, d_model]:", tuple(non_seq_tokens.shape))
    print("Sequence feature [batch_size, seq_len, seq_feature_dim]:", tuple(seq_x.shape))
    print("MaskNet sequence tokens [batch_size, seq_len, d_model]:", tuple(seq_tokens.shape))
    print()

    encoder = InterFormerEncoder(
        non_seq_tokens=non_seq_dim,
        d_model=d_model,
        num_heads=4,
        num_layers=3,
        num_cls_tokens=4,
        num_pma_tokens=2,
        num_recent_tokens=2,
        interaction_backbone="dhen",
        interaction_layers=2,
        dcn_layers=2,
        cross_low_rank=8,
        summary_hidden=32,
        interaction_hidden=64,
        sequence_hidden=32,
    )
    non_seq_out, seq_out, non_seq_summary, seq_summary = encoder(non_seq_tokens=non_seq_tokens, seq_tokens=seq_tokens)
    print("Encoded non-sequence tokens [batch_size, non_seq_dim, d_model]:", tuple(non_seq_out.shape))
    print("Encoded sequence tokens [batch_size, num_cls_tokens + seq_len, d_model]:", tuple(seq_out.shape))
    print("Final non-sequence summary [batch_size, num_cls_tokens, d_model]:", tuple(non_seq_summary.shape))
    print("Final sequence summary [batch_size, num_cls_tokens + num_pma_tokens + num_recent_tokens, d_model]:", tuple(seq_summary.shape))


if __name__ == "__main__":
    main()
