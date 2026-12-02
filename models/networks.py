"""Network components used by ARC-MVCIL."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualMLPBlock(nn.Module):
    """Pre-normalized residual MLP block."""

    def __init__(
        self,
        dim: int,
        expansion_factor: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        expanded_dim = dim * expansion_factor
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, expanded_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expanded_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.block(features)


class ViewEncoder(nn.Module):
    """Residual MLP encoder for one vector-valued view."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        n_blocks: int = 2,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims cannot be empty")

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.input_proj = nn.Linear(self.input_dim, hidden_dims[0])
        self.input_norm = nn.LayerNorm(hidden_dims[0])
        self.res_blocks = nn.ModuleList(
            [
                ResidualMLPBlock(
                    dim=hidden_dims[0],
                    expansion_factor=2,
                    dropout=0.1,
                )
                for _ in range(int(n_blocks))
            ]
        )

        output_layers: List[nn.Module] = []
        previous_dim = hidden_dims[0]
        for hidden_dim in hidden_dims[1:]:
            output_layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(0.1),
                ]
            )
            previous_dim = hidden_dim
        output_layers.append(nn.Linear(previous_dim, self.output_dim))
        self.output_proj = nn.Sequential(*output_layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, view: torch.Tensor) -> torch.Tensor:
        features = F.gelu(self.input_norm(self.input_proj(view)))
        for block in self.res_blocks:
            features = block(features)
        return self.output_proj(features)


class AttentionReplay(nn.Module):
    """
    Fixed-overhead cross-view relational attention for replay and fusion.

    This module preserves the original public interface:
        List[(C, D)] -> (1, V)

    and supports any number of seen classes C through shared operations.
    It first models the relation among the V views *within every class* using
    shared self-attention, then aggregates class-level logits by a permutation-
    invariant mean. A bounded global prior and a probability floor prevent the
    single-view collapse observed in the earlier PSRA experiment.

    Important design choices
    ------------------------
    1. No class embedding: reordering classes cannot change the result.
    2. No flatten(C * D): class prototypes are processed through shared operations.
    3. Cross-view self-attention: this is not a plain mean-pooling MLP.
    4. Bounded logits + temperature + minimum weight: stable multi-view fusion.
    5. Class-specific principal views are selected by utility:
           compute_view_importance([c]) -> top-k.
    """

    def __init__(
        self,
        feature_dim: int,
        n_views: int,
        attention_dim: int = 32,
        n_heads: int = 4,
        dropout: float = 0.10,
        temperature: float = 1.50,
        min_weight: float = 0.05,
        relational_scale: float = 0.35,
        max_base_logit: float = 1.25,
    ):
        super().__init__()
        if attention_dim <= 0:
            raise ValueError(f"attention_dim must be positive, got {attention_dim}")
        if n_heads <= 0 or attention_dim % n_heads != 0:
            raise ValueError(
                f"attention_dim={attention_dim} must be divisible by n_heads={n_heads}"
            )
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if not (0.0 <= min_weight < 1.0 / max(int(n_views), 1)):
            raise ValueError(
                f"min_weight must satisfy 0 <= min_weight < 1/n_views; "
                f"got min_weight={min_weight}, n_views={n_views}"
            )

        self.n_views = int(n_views)
        self.feature_dim = int(feature_dim)
        self.attention_dim = int(attention_dim)
        self.temperature = float(temperature)
        self.min_weight = float(min_weight)
        self.relational_scale = float(relational_scale)
        self.max_base_logit = float(max_base_logit)

        # Shared tokenization for every class and every view.
        self.input_norm = nn.LayerNorm(self.feature_dim)
        self.input_proj = nn.Linear(self.feature_dim, self.attention_dim)
        self.view_embeddings = nn.Parameter(torch.randn(self.n_views, self.attention_dim) * 0.02)

        # Explicit relation modeling along the view axis. The class axis is the
        # batch axis, so the same operations support any number of classes.
        self.view_attention = nn.MultiheadAttention(
            embed_dim=self.attention_dim,
            num_heads=int(n_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.view_norm1 = nn.LayerNorm(self.attention_dim)
        self.view_ffn = nn.Sequential(
            nn.Linear(self.attention_dim, self.attention_dim * 2),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.attention_dim * 2, self.attention_dim),
        )
        self.view_norm2 = nn.LayerNorm(self.attention_dim)

        # A shared scalar scorer gives one utility logit per class-view token.
        self.token_scorer = nn.Sequential(
            nn.Linear(self.attention_dim, self.attention_dim),
            nn.GELU(),
            nn.Linear(self.attention_dim, 1, bias=False),
        )

        # A small bounded global prior stabilizes rankings across classes and
        # tasks. It is V-dimensional, not class-dimensional.
        self.raw_base_logits = nn.Parameter(torch.zeros(self.n_views))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        # Start close to uniform so early training cannot take a single-view
        # shortcut before encoders become meaningful.
        nn.init.zeros_(self.raw_base_logits)
        last_linear = self.token_scorer[-1]
        if isinstance(last_linear, nn.Linear):
            nn.init.normal_(last_linear.weight, mean=0.0, std=0.01)

    def _validate_input(self, class_prototypes: List[torch.Tensor]) -> int:
        if len(class_prototypes) != self.n_views:
            raise ValueError(
                f"Expected {self.n_views} view-prototype tensors, "
                f"received {len(class_prototypes)}"
            )
        if len(class_prototypes) == 0:
            raise ValueError("class_prototypes cannot be empty")

        n_classes = int(class_prototypes[0].shape[0])
        if n_classes <= 0:
            raise ValueError("At least one class prototype is required")

        for view_idx, proto in enumerate(class_prototypes):
            if proto.ndim != 2:
                raise ValueError(f"View {view_idx} prototype must be 2-D, got {tuple(proto.shape)}")
            expected = (n_classes, self.feature_dim)
            if tuple(proto.shape) != expected:
                raise ValueError(
                    f"View {view_idx} prototype shape must be {expected}, "
                    f"got {tuple(proto.shape)}"
                )
        return n_classes

    def forward(self, class_prototypes: List[torch.Tensor]) -> torch.Tensor:
        """Return one stable global view-weight vector of shape ``(1, V)``."""
        self._validate_input(class_prototypes)

        # List[(C,D)] -> (C,V,D). Class order remains only on the batch axis.
        x = torch.stack(class_prototypes, dim=1)
        x = self.input_proj(self.input_norm(x))
        x = x + self.view_embeddings.unsqueeze(0)

        attended, _ = self.view_attention(x, x, x, need_weights=False)
        x = self.view_norm1(x + attended)
        x = self.view_norm2(x + self.view_ffn(x))

        # (C,V); averaging over C is class-permutation invariant and introduces
        # no C-dependent parameters. tanh bounds the relational correction.
        class_view_logits = self.token_scorer(x).squeeze(-1)
        relational_logits = torch.tanh(class_view_logits).mean(dim=0)

        # Bound the global prior as well, preventing unbounded logit growth.
        base_logits = self.max_base_logit * torch.tanh(self.raw_base_logits)
        logits = base_logits + self.relational_scale * relational_logits
        probs = torch.softmax(logits / self.temperature, dim=-1)

        # Probability floor. For V views, each weight is at least min_weight,
        # while the vector still sums exactly to one.
        if self.min_weight > 0.0:
            remaining_mass = 1.0 - self.n_views * self.min_weight
            probs = self.min_weight + remaining_mass * probs

        return probs.unsqueeze(0)


class Classifier(nn.Module):
    """Linear classifier used during Base pretraining."""

    def __init__(self, feature_dim: int, n_classes: int) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.n_classes = int(n_classes)
        self.fc = nn.Linear(self.feature_dim, self.n_classes, bias=False)

    def forward(
        self,
        features: torch.Tensor,
        class_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = self.fc(features)
        if class_mask is not None:
            logits = logits.masked_fill(
                ~class_mask.to(
                    device=logits.device,
                    dtype=torch.bool,
                ).unsqueeze(0),
                torch.finfo(logits.dtype).min,
            )
        return logits


class MultiViewModel(nn.Module):
    """Encode, utility-weight, fuse, and classify multi-view samples."""

    def __init__(
        self,
        view_input_dims: List[int],
        hidden_dims: List[int],
        feature_dim: int,
        n_classes: int,
        attention_replay_dim: int = 32,
        attention_replay_heads: int = 4,
        attention_replay_dropout: float = 0.10,
        attention_replay_temperature: float = 1.50,
        attention_replay_min_weight: float = 0.05,
        attention_replay_relational_scale: float = 0.35,
        attention_replay_max_base_logit: float = 1.25,
    ) -> None:
        super().__init__()
        self.n_views = len(view_input_dims)
        self.feature_dim = int(feature_dim)

        self.view_encoders = nn.ModuleList(
            [ViewEncoder(input_dim, hidden_dims, self.feature_dim) for input_dim in view_input_dims]
        )
        self.attention_replay = AttentionReplay(
            feature_dim=self.feature_dim,
            n_views=self.n_views,
            attention_dim=attention_replay_dim,
            n_heads=attention_replay_heads,
            dropout=attention_replay_dropout,
            temperature=attention_replay_temperature,
            min_weight=attention_replay_min_weight,
            relational_scale=attention_replay_relational_scale,
            max_base_logit=attention_replay_max_base_logit,
        )
        self.classifier = Classifier(self.feature_dim, n_classes)

    def encode_views(
        self,
        views: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        if len(views) != self.n_views:
            raise ValueError(f"Expected {self.n_views} views, received {len(views)}")
        return [encoder(view) for encoder, view in zip(self.view_encoders, views)]

    def forward(
        self,
        views: List[torch.Tensor],
        class_mask: Optional[torch.Tensor] = None,
        class_prototypes: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded_views = self.encode_views(views)
        batch_size = encoded_views[0].size(0)

        if class_prototypes is None:
            attention_weights = torch.full(
                (batch_size, self.n_views),
                1.0 / self.n_views,
                device=encoded_views[0].device,
                dtype=encoded_views[0].dtype,
            )
        else:
            attention_weights = self.attention_replay(class_prototypes).to(encoded_views[0])
            attention_weights = attention_weights.expand(batch_size, -1)

        fused_features = torch.zeros_like(encoded_views[0])
        for view_index, features in enumerate(encoded_views):
            fused_features = (
                fused_features + attention_weights[:, view_index : view_index + 1] * features
            )

        logits = self.classifier(fused_features, class_mask)
        return logits, attention_weights
