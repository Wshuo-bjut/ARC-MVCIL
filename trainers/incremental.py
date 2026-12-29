"""Incremental training for ARC-MVCIL.

The implementation contains only the deployed path:
iCaRL-style herding, class-specific principal-view replay, ActivePair
cross-view completion, drift transport, and restricted stream training.
"""

from __future__ import annotations
import copy
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from utils.logger import logger


class ReplayDataset(Dataset):
    """Sparse replay samples grouped by their class-specific principal views."""

    def __init__(
        self,
        main_views_list: List[List[torch.Tensor]],
        labels_list: List[torch.Tensor],
        class_ids: List[int],
    ) -> None:
        self.main_views_list = main_views_list
        self.labels_list = labels_list
        self.class_ids = [int(class_id) for class_id in class_ids]
        self.sample_indices = []
        for group_index, labels in enumerate(labels_list):
            for sample_index in range(len(labels)):
                self.sample_indices.append((group_index, sample_index))

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        group_index, sample_index = self.sample_indices[index]
        return {
            "main_views": [view[sample_index] for view in self.main_views_list[group_index]],
            "label": self.labels_list[group_index][sample_index],
            "class_id": self.class_ids[group_index],
        }

    def __getitems__(self, indices: List[int]) -> Dict[int, Dict[str, Any]]:
        grouped_indices: Dict[int, List[int]] = {}
        for index in indices:
            group_index, sample_index = self.sample_indices[index]
            grouped_indices.setdefault(group_index, []).append(sample_index)
        groups = {}
        for group_index, sample_indices in grouped_indices.items():
            labels = self.labels_list[group_index]
            index_tensor = torch.tensor(sample_indices, dtype=torch.long, device=labels.device)
            groups[self.class_ids[group_index]] = {
                "main_views": [
                    view.index_select(0, index_tensor) for view in self.main_views_list[group_index]
                ],
                "labels": labels.index_select(0, index_tensor),
            }
        return groups


def replay_collate_fn(batch: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """Group a replay batch by class because principal-view layouts can differ."""
    if isinstance(batch, dict):
        return batch
    class_groups: Dict[int, Dict[str, Any]] = {}
    for sample in batch:
        class_id = int(sample["class_id"])
        group = class_groups.setdefault(
            class_id, {"main_views": [[] for _ in range(len(sample["main_views"]))], "labels": []}
        )
        for view_index, view_data in enumerate(sample["main_views"]):
            group["main_views"][view_index].append(view_data)
        group["labels"].append(sample["label"])
    for group in class_groups.values():
        group["main_views"] = [torch.stack(view_samples) for view_samples in group["main_views"]]
        group["labels"] = torch.stack(group["labels"])
    return class_groups


class ActivePairwiseResidualViewReconstructor(nn.Module):
    """
    Active-pair prototype-centered low-rank cross-view reconstructor.

    Only source-target pairs that are actually required by the selected principal
    views are parameterized.  New pairs can be added between incremental tasks
    without rebuilding or discarding previously learned pair mappings.

    For class c, source view u and target view v:
        z_hat^v = mu_c^v + mean_u B_{u,v}(phi(A_{u,v}(z^u-mu_c^u)))

    ``phi`` is GELU when ``use_gelu=True`` and identity otherwise.
    """

    def __init__(
        self,
        n_views: int,
        feature_dim: int,
        rank: int = 4,
        use_bias: bool = True,
        use_gelu: bool = True,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        self.n_views = int(n_views)
        self.feature_dim = int(feature_dim)
        self.rank = int(rank)
        self.use_gelu = bool(use_gelu)
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        self.gate = nn.ParameterDict()
        self.bias = nn.Parameter(torch.zeros(self.n_views, self.feature_dim)) if use_bias else None

    @staticmethod
    def _pair_key(src_idx: int, target_idx: int) -> str:
        return f"v{int(src_idx)}_to_v{int(target_idx)}"

    def ensure_pairs(self, pairs) -> int:
        """Create parameters for previously unseen directed view pairs."""
        if self.bias is not None:
            device = self.bias.device
            dtype = self.bias.dtype
        else:
            first_param = next(self.parameters(), None)
            device = first_param.device if first_param is not None else torch.device("cpu")
            dtype = first_param.dtype if first_param is not None else torch.float32
        added = 0
        for src_idx, target_idx in sorted(set(((int(s), int(t)) for s, t in pairs))):
            if src_idx == target_idx:
                continue
            if not (0 <= src_idx < self.n_views and 0 <= target_idx < self.n_views):
                raise ValueError(
                    f"Invalid active pair ({src_idx}, {target_idx}) for n_views={self.n_views}"
                )
            key = self._pair_key(src_idx, target_idx)
            if key in self.A:
                continue
            a = torch.empty(self.feature_dim, self.rank, device=device, dtype=dtype)
            b = torch.zeros(self.rank, self.feature_dim, device=device, dtype=dtype)
            nn.init.xavier_uniform_(a)
            self.A[key] = nn.Parameter(a)
            self.B[key] = nn.Parameter(b)
            self.gate[key] = nn.Parameter(torch.zeros((), device=device, dtype=dtype))
            added += 1
        return added

    def forward(
        self,
        main_views: List[torch.Tensor],
        main_view_indices: List[int],
        target_view_idx: int,
        class_prototypes: List[torch.Tensor] = None,
    ) -> torch.Tensor:
        if len(main_views) == 0:
            raise ValueError("main_views cannot be empty")
        if len(main_views) != len(main_view_indices):
            raise ValueError(
                f"main_views ({len(main_views)}) and main_view_indices ({len(main_view_indices)}) must have the same length"
            )
        batch_size = main_views[0].size(0)
        device = main_views[0].device
        dtype = main_views[0].dtype
        target_view_idx = int(target_view_idx)
        if class_prototypes is None:
            class_prototypes = [
                torch.zeros(self.feature_dim, device=device, dtype=dtype)
                for _ in range(self.n_views)
            ]
        else:
            class_prototypes = [p.to(device=device, dtype=dtype) for p in class_prototypes]
        target_proto = class_prototypes[target_view_idx].unsqueeze(0).expand(batch_size, -1)
        residual = torch.zeros(batch_size, self.feature_dim, device=device, dtype=dtype)
        valid_sources = 0
        for src_tensor, src_idx in zip(main_views, main_view_indices):
            src_idx = int(src_idx)
            if src_idx == target_view_idx:
                continue
            key = self._pair_key(src_idx, target_view_idx)
            if key not in self.A:
                raise KeyError(
                    f"Active pair ({src_idx}->{target_view_idx}) has not been initialized. Call ensure_pairs() before optimization or replay."
                )
            src_proto = class_prototypes[src_idx].unsqueeze(0).expand(batch_size, -1)
            centered = src_tensor - src_proto
            hidden = centered @ self.A[key]
            if self.use_gelu:
                hidden = F.gelu(hidden)
            out = hidden @ self.B[key]
            residual = residual + torch.sigmoid(self.gate[key]) * out
            valid_sources += 1
        if valid_sources > 0:
            residual = residual / valid_sources
        output = target_proto + residual
        if self.bias is not None:
            output = output + self.bias[target_view_idx].unsqueeze(0)
        return output

    def forward_many_targets(
        self,
        main_views: List[torch.Tensor],
        main_view_indices: List[int],
        target_view_indices: List[int],
        class_prototypes: List[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not main_views or len(main_views) != len(main_view_indices):
            raise ValueError("main_views and main_view_indices must be nonempty and aligned")
        if not target_view_indices:
            raise ValueError("target_view_indices cannot be empty")
        batch_size = main_views[0].size(0)
        device = main_views[0].device
        dtype = main_views[0].dtype
        target_indices = [int(index) for index in target_view_indices]
        source_indices = [int(index) for index in main_view_indices]
        if any((index in source_indices for index in target_indices)):
            raise ValueError("target views must differ from principal views")
        if class_prototypes is None:
            class_prototypes = [
                torch.zeros(self.feature_dim, device=device, dtype=dtype)
                for _ in range(self.n_views)
            ]
        else:
            class_prototypes = [
                prototype.to(device=device, dtype=dtype) for prototype in class_prototypes
            ]
        target_prototypes = (
            torch.stack([class_prototypes[index] for index in target_indices])
            .unsqueeze(1)
            .expand(-1, batch_size, -1)
        )
        residual = torch.zeros_like(target_prototypes)
        for source, source_index in zip(main_views, source_indices):
            keys = [self._pair_key(source_index, index) for index in target_indices]
            for key in keys:
                if key not in self.A:
                    raise KeyError(
                        f"Active pair {key} has not been initialized. Call ensure_pairs() before optimization or replay."
                    )
            centered = source - class_prototypes[source_index].unsqueeze(0)
            a = torch.stack([self.A[key] for key in keys])
            b = torch.stack([self.B[key] for key in keys])
            gates = torch.stack([self.gate[key] for key in keys]).view(-1, 1, 1)
            hidden = torch.bmm(centered.unsqueeze(0).expand(len(target_indices), -1, -1), a)
            if self.use_gelu:
                hidden = F.gelu(hidden)
            residual = residual + torch.sigmoid(gates) * torch.bmm(hidden, b)
        output = target_prototypes + residual / len(source_indices)
        if self.bias is not None:
            output = output + self.bias[target_indices].unsqueeze(1)
        return output


class RidgeAffineDriftMap:
    """
    Temporary per-view forward map from the previous feature space to the
    current feature space.

    It minimizes the identity-regularized affine least-squares objective

        ||X W + b - Y||_F^2 + lambda ||W - I||_F^2,

    where X and Y are paired features produced by the frozen pre-task encoder
    and the current encoder on the same current-task samples.  The map is only
    needed during the post-task update and is deliberately not registered as a
    persistent nn.Module.
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor):
        self.weight = weight.detach().cpu()
        self.bias = bias.detach().cpu()

    @classmethod
    def fit(cls, old_features: torch.Tensor, new_features: torch.Tensor, ridge: float = 0.001):
        if old_features.ndim != 2 or new_features.ndim != 2:
            raise ValueError("old_features and new_features must be 2-D")
        if old_features.shape != new_features.shape:
            raise ValueError(
                f"Paired feature shapes differ: {old_features.shape} vs {new_features.shape}"
            )
        if old_features.size(0) < 2:
            d = old_features.size(1)
            weight = torch.eye(d, dtype=torch.float64)
            bias = new_features.double().mean(0) - old_features.double().mean(0)
            return cls(weight.float(), bias.float())
        x = old_features.detach().cpu().double()
        y = new_features.detach().cpu().double()
        x_mean = x.mean(dim=0, keepdim=True)
        y_mean = y.mean(dim=0, keepdim=True)
        xc = x - x_mean
        yc = y - y_mean
        d = x.size(1)
        eye = torch.eye(d, dtype=torch.float64)
        gram = xc.T @ xc
        average_energy = float(torch.trace(gram).item() / max(d, 1))
        lam = max(float(ridge), 0.0) * max(average_energy, 1e-08)
        lhs = gram + lam * eye
        rhs = xc.T @ yc + lam * eye
        try:
            weight = torch.linalg.solve(lhs, rhs)
        except RuntimeError:
            weight = torch.linalg.pinv(lhs) @ rhs
        bias = (y_mean - x_mean @ weight).squeeze(0)
        return cls(weight.float(), bias.float())

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(device=features.device, dtype=features.dtype)
        bias = self.bias.to(device=features.device, dtype=features.dtype)
        return features @ weight + bias


class ExpandableCosineClassifier(nn.Module):
    """Single-head cosine classifier whose complete weight matrix is trainable."""

    def __init__(
        self, feature_dim: int, n_classes: int, scale: float = 10.0, learnable_scale: bool = False
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.n_classes = int(n_classes)
        self.weight = nn.Parameter(torch.empty(self.n_classes, self.feature_dim))
        nn.init.xavier_uniform_(self.weight)
        scale_tensor = torch.tensor(float(scale), dtype=torch.float32)
        if learnable_scale:
            self.log_scale = nn.Parameter(scale_tensor.log())
            self.register_buffer("fixed_scale", torch.tensor(0.0), persistent=False)
        else:
            self.log_scale = None
            self.register_buffer("fixed_scale", scale_tensor)

    @property
    def scale(self) -> torch.Tensor:
        if self.log_scale is not None:
            return self.log_scale.exp().clamp(1.0, 100.0)
        return self.fixed_scale

    def forward(
        self, features: torch.Tensor, class_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        features = F.normalize(features, p=2, dim=1, eps=1e-08)
        weight = F.normalize(self.weight, p=2, dim=1, eps=1e-08)
        logits = self.scale.to(features.dtype) * F.linear(features, weight)
        if class_mask is not None:
            logits = logits.masked_fill(
                ~class_mask.to(device=logits.device, dtype=torch.bool).unsqueeze(0),
                torch.finfo(logits.dtype).min,
            )
        return logits

    @torch.no_grad()
    def expand(self, n_new_classes: int) -> Tuple[int, int]:
        n_new_classes = int(n_new_classes)
        if n_new_classes <= 0:
            return (self.n_classes, self.n_classes)
        old_n = self.n_classes
        new_n = old_n + n_new_classes
        new_weight = torch.empty(
            new_n, self.feature_dim, device=self.weight.device, dtype=self.weight.dtype
        )
        new_weight[:old_n].copy_(self.weight.data)
        nn.init.xavier_uniform_(new_weight[old_n:])
        self.weight = nn.Parameter(new_weight, requires_grad=True)
        self.n_classes = new_n
        return (old_n, new_n)


class IncrementalTrainer:
    def __init__(
        self,
        model: nn.Module,
        device: str = "cuda",
        *,
        top_k_views: int = 2,
        reconstructor_epochs: int = 50,
        reconstructor_lr: float = 1e-3,
        reconstructor_rank: int = 4,
        reconstructor_loss_normalize: bool = True,
        reconstructor_norm_loss_weight: float = 0.05,
        reconstructor_use_gelu: bool = True,
        memory_samples_per_class: float = 0.2,
        memory_samples_per_class_map: Optional[Dict[int, int]] = None,
        replay_loss_weight: float = 2.0,
        reconstructor_balance_new_old: bool = True,
        old_recon_group_weight: float = 1.0,
        old_recon_sampling_ratio: float = 1.0,
        use_drift_transport: bool = True,
        drift_ridge: float = 1e-3,
        drift_target_weight: float = 1.0,
        drift_aux_cls_weight: float = 0.1,
        drift_aux_proto_weight: float = 0.05,
        drift_monitor_interval: int = 10,
        train_reconstructor_after_last_task: bool = True,
        total_incremental_tasks: Optional[int] = None,
        pin_data_on_gpu: bool = False,
        optimizer_name: str = "sgd",
        momentum: float = 0.9,
        incremental_weight_decay: float = 5e-4,
        nesterov: bool = True,
        cosine_classifier_scale: float = 10.0,
        learnable_classifier_scale: bool = False,
        stream_scope: str = "batch",
        replay_batch_size_multiplier: float = 1.0,
        joint_reconstructor_training: bool = True,
        reconstructor_joint_lr_multiplier: float = 0.2,
        current_global_ce_weight: float = 0.25,
        global_ce_warmup_epochs: int = 5,
        gradient_clip_norm: float = 5.0,
    ) -> None:
        self.model = model.to(device)
        self.device = device

        self.top_k_views = int(top_k_views)
        self.reconstructor_epochs = int(reconstructor_epochs)
        self.reconstructor_lr = float(reconstructor_lr)
        self.reconstructor_rank = int(reconstructor_rank)
        if self.reconstructor_rank <= 0:
            raise ValueError("reconstructor_rank must be positive")
        self.reconstructor_loss_normalize = bool(reconstructor_loss_normalize)
        self.reconstructor_norm_loss_weight = float(reconstructor_norm_loss_weight)
        self.reconstructor_use_gelu = bool(reconstructor_use_gelu)

        self.memory_samples_per_class = float(memory_samples_per_class)
        raw_quota_map = memory_samples_per_class_map or {}
        self.memory_samples_per_class_map = {
            int(class_id): int(count)
            for class_id, count in raw_quota_map.items()
        }
        invalid_quotas = {
            class_id: count
            for class_id, count in self.memory_samples_per_class_map.items()
            if count <= 0
        }
        if invalid_quotas:
            raise ValueError(
                "memory_samples_per_class_map values must be positive integers: "
                f"{invalid_quotas}"
            )

        self.replay_loss_weight = float(replay_loss_weight)
        self.reconstructor_balance_new_old = bool(reconstructor_balance_new_old)
        self.old_recon_group_weight = float(old_recon_group_weight)
        self.old_recon_sampling_ratio = max(float(old_recon_sampling_ratio), 0.0)

        self.use_drift_transport = bool(use_drift_transport)
        self.drift_ridge = max(float(drift_ridge), 0.0)
        self.drift_target_weight = float(drift_target_weight)
        self.drift_aux_cls_weight = float(drift_aux_cls_weight)
        self.drift_aux_proto_weight = float(drift_aux_proto_weight)
        self.drift_monitor_interval = max(int(drift_monitor_interval), 1)
        self.train_reconstructor_after_last_task = bool(
            train_reconstructor_after_last_task
        )
        self.total_incremental_tasks = (
            int(total_incremental_tasks)
            if total_incremental_tasks is not None
            else None
        )
        self.pin_data_on_gpu = bool(pin_data_on_gpu)

        self.optimizer_name = str(optimizer_name).strip().lower()
        if self.optimizer_name not in {"sgd", "adamw"}:
            raise ValueError("optimizer_name must be 'sgd' or 'adamw'")
        self.momentum = float(momentum)
        self.incremental_weight_decay = float(incremental_weight_decay)
        self.nesterov = bool(nesterov)
        self.cosine_classifier_scale = float(cosine_classifier_scale)
        self.learnable_classifier_scale = bool(learnable_classifier_scale)

        self.stream_scope = str(stream_scope).strip().lower()
        if self.stream_scope not in {"batch", "task"}:
            raise ValueError("stream_scope must be 'batch' or 'task'")
        self.replay_batch_size_multiplier = max(
            float(replay_batch_size_multiplier), 0.25
        )
        self.joint_reconstructor_training = bool(joint_reconstructor_training)
        self.reconstructor_joint_lr_multiplier = max(
            float(reconstructor_joint_lr_multiplier), 0.0
        )
        self.current_global_ce_weight = max(float(current_global_ce_weight), 0.0)
        self.global_ce_warmup_epochs = max(int(global_ce_warmup_epochs), 0)
        self.gradient_clip_norm = max(float(gradient_clip_norm), 0.0)

        self.class_prototypes: Dict[int, List[torch.Tensor]] = {}
        self.main_views_per_class: Dict[int, List[int]] = {}
        self.memory_buffer: Dict[int, Dict[str, Any]] = {}

        self.shared_reconstructor: Optional[nn.Module] = None
        self.old_model: Optional[nn.Module] = None
        self.pre_task_class_prototypes: Optional[
            Dict[int, List[torch.Tensor]]
        ] = None
        self.previous_reconstructor: Optional[nn.Module] = None
        self.view_drift_maps: Dict[int, RidgeAffineDriftMap] = {}

    def _completion_reconstruction_losses_many(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        target_rms: Optional[torch.Tensor] = None,
        target_direction: Optional[torch.Tensor] = None,
    ):
        y_true = y_true.detach()
        difference = y_pred - y_true
        raw_mse = difference.square().mean(dim=(-2, -1))
        raw_l1 = difference.abs().mean(dim=(-2, -1))
        if not self.reconstructor_loss_normalize:
            return 0.7 * raw_mse + 0.3 * raw_l1
        if target_rms is None:
            target_rms = y_true.square().mean(dim=(-2, -1)).sqrt().clamp_min(0.0001)
        rel_mse = raw_mse / (target_rms.square() + 1e-08)
        rel_l1 = raw_l1 / (target_rms + 1e-08)
        calibrated_raw_loss = 0.7 * rel_mse + 0.3 * rel_l1
        prediction_direction = F.normalize(y_pred, p=2, dim=-1, eps=1e-08)
        if target_direction is None:
            target_direction = F.normalize(y_true, p=2, dim=-1, eps=1e-08)
        directional_difference = prediction_direction - target_direction
        directional_loss = 0.7 * directional_difference.square().mean(
            dim=(-2, -1)
        ) + 0.3 * directional_difference.abs().mean(dim=(-2, -1))
        losses = calibrated_raw_loss + self.reconstructor_norm_loss_weight * directional_loss
        return losses

    def compute_class_prototypes(self, data_loader: DataLoader, classes: List[int]) -> Dict:
        """
        Compute class prototypes as mean feature vectors.

        Args:
            data_loader: Data loader used to extract features.
            classes: Class identifiers to process.

        Returns:
            A mapping from each class identifier to its per-view prototypes.
        """
        self.model.eval()
        prototypes = {c: [[] for _ in range(self.model.n_views)] for c in classes}
        with torch.no_grad():
            for views, labels in data_loader:
                views = [v.to(self.device) for v in views]
                labels = labels.to(self.device)
                encoded_views = self.model.encode_views(views)
                present_classes = set(labels.detach().cpu().tolist())
                for c in classes:
                    if c in present_classes:
                        mask = labels == c
                        for v_idx, encoded in enumerate(encoded_views):
                            prototypes[c][v_idx].append(encoded[mask])
        for c in classes:
            for v_idx in range(self.model.n_views):
                if len(prototypes[c][v_idx]) > 0:
                    prototypes[c][v_idx] = torch.cat(prototypes[c][v_idx], dim=0).mean(dim=0)
                else:
                    prototypes[c][v_idx] = torch.zeros(self.model.feature_dim).to(self.device)
        return prototypes

    def compute_view_importance(self, classes: List[int]) -> torch.Tensor:
        """
        Compute view-utility scores with AttentionReplay.

        Args:
            classes: Class identifiers included in the computation.

        Returns:
            A global view-utility tensor with shape ``(1, n_views)``.
        """
        self.model.eval()
        class_protos = []
        for c in classes:
            if c in self.class_prototypes:
                class_protos.append(self.class_prototypes[c])
            else:
                class_protos.append(
                    [
                        torch.zeros(self.model.feature_dim).to(self.device)
                        for _ in range(self.model.n_views)
                    ]
                )
        view_prototypes = []
        for v_idx in range(self.model.n_views):
            view_proto = torch.stack([proto[v_idx] for proto in class_protos])
            view_prototypes.append(view_proto)
        with torch.no_grad():
            importance_scores = self.model.attention_replay(view_prototypes)
        return importance_scores

    def select_main_views(self, new_classes: List[int], top_k: int = 2) -> Dict:
        """
        Select class-specific principal views for newly observed classes.

        Existing selections remain unchanged. Each new class is scored
        independently and assigned its top-k views.

        Args:
            new_classes: Class identifiers introduced by the current task.
            top_k: Number of principal views selected per class.

        Returns:
            A mapping from each new class to its selected view indices.
        """
        main_views = {}
        if len(new_classes) > 0:
            logger.info(f"\nSelecting principal views for new classes (top_k={top_k}):")
            for c in new_classes:
                if c not in self.class_prototypes:
                    logger.warning(
                        f"  Warning: class {c} has no prototype; skipping principal-view selection."
                    )
                    continue
                importance_scores = self.compute_view_importance([c])
                _, top_indices = torch.topk(importance_scores.squeeze(0), top_k)
                top_views = top_indices.cpu().tolist()
                main_views[c] = top_views
                logger.info(
                    f"  Class {c}: view utility={importance_scores.squeeze(0).cpu().numpy()}, selected views={top_views}"
                )
        return main_views

    def _make_global_view_prototypes(self) -> List[torch.Tensor]:
        """
        Build the current global view-prototype list used by AttentionReplay.
        Each element has shape (n_seen_classes, feature_dim), matching the model API.
        """
        if len(self.class_prototypes) == 0:
            return None
        class_ids = sorted(self.class_prototypes.keys())
        view_prototypes = []
        for v_idx in range(self.model.n_views):
            protos_v = [self.class_prototypes[c][v_idx].to(self.device) for c in class_ids]
            view_prototypes.append(torch.stack(protos_v, dim=0))
        return view_prototypes

    @torch.no_grad()
    def _current_utility_view_weights(
        self, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Return the global utility weights used by the current fusion/NCM path."""
        if len(self.class_prototypes) == 0 or not hasattr(self.model, "attention_replay"):
            return torch.ones(self.model.n_views, device=device, dtype=dtype) / self.model.n_views
        global_view_prototypes = self._make_global_view_prototypes()
        if global_view_prototypes is None:
            return torch.ones(self.model.n_views, device=device, dtype=dtype) / self.model.n_views
        prototypes = [proto.to(device=self.device) for proto in global_view_prototypes]
        attention_module = self.model.attention_replay
        was_training = attention_module.training
        attention_module.eval()
        try:
            weights = attention_module(prototypes).squeeze(0)
        finally:
            if was_training:
                attention_module.train()
        weights = weights.to(device=device, dtype=dtype)
        return weights / weights.sum().clamp_min(1e-12)

    @torch.no_grad()
    def _select_herding_indices(
        self, encoded_features: List[torch.Tensor], n_samples_to_keep: int
    ) -> torch.Tensor:
        """Greedy iCaRL-style herding in the utility-fused latent space.

        Each view is first fused with the global AttentionReplay utility weights.
        Fused sample features are L2-normalized, then exemplars are greedily chosen
        so that their running mean approximates the full-class mean. Selection is
        without replacement and deterministic for a fixed model/data order.
        """
        if len(encoded_features) != self.model.n_views:
            raise ValueError(
                f"Expected {self.model.n_views} encoded views, got {len(encoded_features)}"
            )
        total_samples = encoded_features[0].size(0)
        if total_samples == 0:
            raise ValueError("Cannot run herding on an empty class")
        n_select = min(max(int(n_samples_to_keep), 1), total_samples)
        device = encoded_features[0].device
        dtype = encoded_features[0].dtype
        view_weights = self._current_utility_view_weights(device, dtype)
        fused = torch.zeros_like(encoded_features[0])
        for view_idx, features in enumerate(encoded_features):
            if features.size(0) != total_samples:
                raise ValueError("All encoded views must contain the same samples")
            fused = fused + view_weights[view_idx] * features
        normalized = F.normalize(fused, p=2, dim=1, eps=1e-12)
        full_mean = normalized.mean(dim=0)
        selected = []
        selected_sum = torch.zeros_like(full_mean)
        available = torch.ones(total_samples, dtype=torch.bool, device=device)
        for k in range(1, n_select + 1):
            candidate_means = (selected_sum.unsqueeze(0) + normalized) / float(k)
            errors = torch.sum((candidate_means - full_mean.unsqueeze(0)) ** 2, dim=1)
            errors = errors.masked_fill(~available, float("inf"))
            chosen = int(torch.argmin(errors).item())
            selected.append(chosen)
            selected_sum = selected_sum + normalized[chosen]
            available[chosen] = False
        indices = torch.tensor(selected, dtype=torch.long, device=device)
        return indices

    def store_to_memory_buffer(
        self, data_loader: DataLoader, classes: List[int], *, log_progress: bool = True
    ) -> None:
        """Store class-specific principal views selected by iCaRL-style herding."""
        if log_progress:
            logger.info("\nStoring classes in replay memory: %s", classes)
        collected: Dict[int, Dict[str, Any]] = {}
        for class_id in classes:
            if class_id not in self.main_views_per_class:
                logger.warning("Class %s has no principal-view selection; skipped", class_id)
                continue
            principal_indices = self.main_views_per_class[class_id]
            collected[class_id] = {
                "main_views": [[] for _ in principal_indices],
                "encoded_features": [[] for _ in range(self.model.n_views)],
                "labels": [],
                "main_view_indices": principal_indices,
            }
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                for views, labels in data_loader:
                    views_device = [view.to(self.device) for view in views]
                    labels_device = labels.to(self.device)
                    labels_cpu = labels.detach().cpu()
                    encoded_views = self.model.encode_views(views_device)
                    for class_id in torch.unique(labels_cpu).tolist():
                        if class_id not in collected:
                            continue
                        class_mask = labels_device == class_id
                        class_data = collected[class_id]
                        for local_index, view_index in enumerate(class_data["main_view_indices"]):
                            raw = views_device[view_index][class_mask]
                            class_data["main_views"][local_index].append(
                                raw if self.pin_data_on_gpu else raw.cpu()
                            )
                        for view_index, encoded in enumerate(encoded_views):
                            features = encoded[class_mask]
                            class_data["encoded_features"][view_index].append(
                                features if self.pin_data_on_gpu else features.cpu()
                            )
                        selected_labels = labels_device[class_mask]
                        class_data["labels"].append(
                            selected_labels if self.pin_data_on_gpu else selected_labels.cpu()
                        )
        finally:
            self.model.train(was_training)
        for class_id in classes:
            if class_id not in collected or not collected[class_id]["labels"]:
                continue
            class_data = collected[class_id]
            main_views = [torch.cat(chunks, dim=0) for chunks in class_data["main_views"]]
            encoded_features = [
                torch.cat(chunks, dim=0) for chunks in class_data["encoded_features"]
            ]
            labels = torch.cat(class_data["labels"], dim=0)
            total_samples = int(labels.size(0))
            if class_id in self.memory_samples_per_class_map:
                keep_count = self.memory_samples_per_class_map[class_id]
            elif self.memory_samples_per_class <= 1.0:
                keep_count = int(total_samples * self.memory_samples_per_class)
            else:
                keep_count = int(self.memory_samples_per_class)
            keep_count = min(max(keep_count, 1), total_samples)
            if keep_count < total_samples:
                indices = self._select_herding_indices(encoded_features, keep_count)
                main_views = [view[indices] for view in main_views]
                encoded_features = [features[indices] for features in encoded_features]
                labels = labels[indices]
            self.memory_buffer[class_id] = {
                "main_views": main_views,
                "encoded_features": encoded_features,
                "labels": labels,
                "main_view_indices": class_data["main_view_indices"],
            }
            if log_progress:
                logger.info("Updated replay memory for class %s.", class_id)

    def _build_shared_reconstructor(self) -> nn.Module:
        reconstructor = ActivePairwiseResidualViewReconstructor(
            n_views=self.model.n_views,
            feature_dim=self.model.feature_dim,
            rank=self.reconstructor_rank,
            use_bias=True,
            use_gelu=self.reconstructor_use_gelu,
        ).to(self.device)
        logger.info(
            "Initialized the ActivePair reconstructor with rank=%d and gelu=%s.",
            self.reconstructor_rank,
            self.reconstructor_use_gelu,
        )
        return reconstructor

    def _clear_transient_encoded_features(self, classes: List[int] = None, *, log_progress: bool = True):
        """
        Delete full-view encoded feature cache after reconstructor training.
        These features are temporary completion targets, not long-term replay memory.
        """
        if classes is None:
            classes = list(self.memory_buffer.keys())
        removed = 0
        for c in classes:
            if c in self.memory_buffer and "encoded_features" in self.memory_buffer[c]:
                del self.memory_buffer[c]["encoded_features"]
                removed += 1
        if log_progress and removed > 0:
            logger.info("Cleared transient encoded-feature caches.")

    def _logits_from_completed_features(self, full_views: List[torch.Tensor]) -> torch.Tensor:
        batch_size = full_views[0].size(0)
        device = full_views[0].device

        global_view_prototypes = self._make_global_view_prototypes()
        if global_view_prototypes is not None and hasattr(self.model, "attention_replay"):
            with torch.no_grad():
                attention_weights = self.model.attention_replay(global_view_prototypes)
                attention_weights = attention_weights.to(device).expand(batch_size, -1)
        else:
            attention_weights = torch.ones(batch_size, self.model.n_views, device=device) / self.model.n_views

        fused_features = torch.zeros_like(full_views[0])
        for v_idx, features in enumerate(full_views):
            fused_features = fused_features + attention_weights[:, v_idx:v_idx + 1] * features

        logits = self.model.classifier(fused_features)
        return logits

    def _clone_prototypes_for_classes(self, classes: List[int]) -> Dict[int, List[torch.Tensor]]:
        cloned = {}
        for class_id in classes:
            if class_id not in self.class_prototypes:
                continue
            cloned[class_id] = [
                proto.detach().clone().to(self.device) for proto in self.class_prototypes[class_id]
            ]
        return cloned

    def _snapshot_pre_task_completion_state(self, old_classes: List[int]):
        """Freeze the previous feature/prototype/completion state for one task."""
        if not old_classes or not self.use_drift_transport:
            self.pre_task_class_prototypes = None
            self.previous_reconstructor = None
            self.view_drift_maps = {}
            return
        self.pre_task_class_prototypes = self._clone_prototypes_for_classes(old_classes)
        if self.shared_reconstructor is not None:
            self.previous_reconstructor = copy.deepcopy(self.shared_reconstructor).to(self.device)
            self.previous_reconstructor.eval()
            for parameter in self.previous_reconstructor.parameters():
                parameter.requires_grad = False
        else:
            self.previous_reconstructor = None
        self.view_drift_maps = {}
        logger.info(
            f"Captured the pre-task state for {len(self.pre_task_class_prototypes)} old classes; previous_reconstructor={('yes' if self.previous_reconstructor is not None else 'no')}"
        )

    def _fit_view_drift_maps(self, train_loader: DataLoader):
        """
        Fit one affine old->current feature map per view on paired current-task data.
        This is the multi-view analogue of Learnable Drift Compensation (LDC).
        """
        if not self.use_drift_transport or self.old_model is None:
            self.view_drift_maps = {}
            return
        logger.info("\nFitting per-view forward drift maps (old encoder -> current encoder)...")
        old_by_view = [[] for _ in range(self.model.n_views)]
        new_by_view = [[] for _ in range(self.model.n_views)]
        old_training = self.old_model.training
        new_training = self.model.training
        self.old_model.eval()
        self.model.eval()
        with torch.no_grad():
            for views, _ in train_loader:
                views = [view.to(self.device) for view in views]
                old_features = self.old_model.encode_views(views)
                new_features = self.model.encode_views(views)
                for view_idx in range(self.model.n_views):
                    old_by_view[view_idx].append(old_features[view_idx].detach().cpu())
                    new_by_view[view_idx].append(new_features[view_idx].detach().cpu())
        if old_training:
            self.old_model.train()
        if new_training:
            self.model.train()
        maps = {}
        for view_idx in range(self.model.n_views):
            x = torch.cat(old_by_view[view_idx], dim=0)
            y = torch.cat(new_by_view[view_idx], dim=0)
            drift_map = RidgeAffineDriftMap.fit(x, y, ridge=self.drift_ridge)
            maps[view_idx] = drift_map
            logger.info(f"  view {view_idx}: samples={x.size(0)}")
        self.view_drift_maps = maps

    def _transport_feature(self, view_idx: int, feature: torch.Tensor) -> torch.Tensor:
        drift_map = self.view_drift_maps.get(int(view_idx))
        if drift_map is None:
            return feature
        return drift_map.transform(feature)

    def _encode_buffer_main_views(self, class_id: int, model: nn.Module) -> List[torch.Tensor]:
        buffer_data = self.memory_buffer[class_id]
        main_view_indices = buffer_data["main_view_indices"]
        encoded_main = []
        model.eval()
        with torch.no_grad():
            for local_idx, view_idx in enumerate(main_view_indices):
                raw_view = buffer_data["main_views"][local_idx].to(self.device)
                encoded_main.append(model.view_encoders[view_idx](raw_view))
        return encoded_main

    def _clear_drift_transport_state(self):
        self.old_model = None
        self.previous_reconstructor = None
        self.pre_task_class_prototypes = None
        self.view_drift_maps = {}

    def _prepare_completion_training_pack(self, class_id: int) -> Optional[Dict[str, Any]]:
        """Prepare fixed current-space inputs and real/transported missing-view targets."""
        buffer_data = self.memory_buffer[class_id]
        main_view_indices = buffer_data["main_view_indices"]
        minor_view_indices = [v for v in range(self.model.n_views) if v not in main_view_indices]
        if len(minor_view_indices) == 0:
            return None
        class_prototypes = [
            self.class_prototypes[class_id][v].to(self.device) for v in range(self.model.n_views)
        ]
        if "encoded_features" in buffer_data:
            all_encoded_features = [
                feat.to(self.device) for feat in buffer_data["encoded_features"]
            ]
            return {
                "class_id": class_id,
                "main_view_indices": main_view_indices,
                "minor_view_indices": minor_view_indices,
                "all_encoded_features": all_encoded_features,
                "class_prototypes": class_prototypes,
                "n_samples": all_encoded_features[0].size(0),
                "target_source": "real-full-features",
            }
        current_encoded_main = self._encode_buffer_main_views(class_id, self.model)
        all_encoded_features = [None] * self.model.n_views
        for local_idx, view_idx in enumerate(main_view_indices):
            all_encoded_features[view_idx] = current_encoded_main[local_idx]
        transported_targets = {}
        old_prototypes = None
        if self.pre_task_class_prototypes is not None:
            old_prototypes = self.pre_task_class_prototypes.get(class_id)
        if (
            self.use_drift_transport
            and self.old_model is not None
            and self.previous_reconstructor is not None
            and (old_prototypes is not None)
        ):
            old_encoded_main = self._encode_buffer_main_views(class_id, self.old_model)
            with torch.no_grad():
                for target_view_idx in minor_view_indices:
                    previous_target = self.previous_reconstructor(
                        old_encoded_main, main_view_indices, target_view_idx, old_prototypes
                    )
                    transported_targets[target_view_idx] = self._transport_feature(
                        target_view_idx, previous_target
                    ).detach()
        else:
            logger.warning(
                f"Class {class_id}: previous reconstruction or drift state is unavailable; using transported prototypes as fallback targets."
            )
            n_samples = current_encoded_main[0].size(0)
            for target_view_idx in minor_view_indices:
                if old_prototypes is not None:
                    target_proto = self._transport_feature(
                        target_view_idx, old_prototypes[target_view_idx].unsqueeze(0)
                    ).squeeze(0)
                else:
                    target_proto = class_prototypes[target_view_idx]
                transported_targets[target_view_idx] = (
                    target_proto.unsqueeze(0).expand(n_samples, -1).detach()
                )
        return {
            "class_id": class_id,
            "main_view_indices": main_view_indices,
            "minor_view_indices": minor_view_indices,
            "all_encoded_features": all_encoded_features,
            "transported_targets": transported_targets,
            "class_prototypes": class_prototypes,
            "n_samples": current_encoded_main[0].size(0),
            "target_source": "drift-transported-teacher",
        }

    def _required_active_pairs_from_packs(self, packs: List[Dict]):
        """Collect only directed source->missing pairs that replay can actually call."""
        required = set()
        for pack in packs:
            for src_idx in pack["main_view_indices"]:
                for target_idx in pack["minor_view_indices"]:
                    if int(src_idx) != int(target_idx):
                        required.add((int(src_idx), int(target_idx)))
        return sorted(required)

    def _sample_pack_indices(self, pack: Dict, max_batch_size: int = 1024):
        n_samples = int(pack["n_samples"])
        if n_samples <= 0:
            return None
        order = torch.randperm(n_samples, device=self.device)
        return order[: min(n_samples, int(max_batch_size))]

    def _compute_reconstructor_pack_loss(
        self, pack: Dict[str, Any], batch_indices: torch.Tensor
    ) -> torch.Tensor:
        """Compute real-target or drift-transported target completion loss."""
        all_encoded_features = pack["all_encoded_features"]
        main_view_indices = pack["main_view_indices"]
        minor_view_indices = pack["minor_view_indices"]
        class_prototypes = pack.get("class_prototypes")
        target_source = pack.get("target_source", "real-full-features")
        class_id = int(pack["class_id"])
        batch_main_views = [
            all_encoded_features[v_idx].index_select(0, batch_indices)
            for v_idx in main_view_indices
        ]
        if not minor_view_indices:
            return torch.zeros((), device=self.device)
        predictions = self.shared_reconstructor.forward_many_targets(
            batch_main_views, main_view_indices, minor_view_indices, class_prototypes
        )
        targets = pack["completion_targets"].index_select(1, batch_indices)
        target_rms = None
        target_directions = pack["completion_target_directions"].index_select(1, batch_indices)
        if batch_indices.numel() == int(pack["n_samples"]):
            target_rms = pack["completion_target_rms"]
        direct_terms = self._completion_reconstruction_losses_many(
            predictions, targets, target_rms=target_rms, target_direction=target_directions
        )
        direct_loss = direct_terms.mean()
        if target_source == "real-full-features":
            return direct_loss
        cls_loss = predictions.new_zeros(())
        if self.drift_aux_cls_weight > 0:
            full_views = [None] * self.model.n_views
            for view, features in zip(main_view_indices, batch_main_views):
                full_views[view] = features
            for view, features in zip(minor_view_indices, predictions.unbind(0)):
                full_views[view] = features
            logits = self._logits_from_completed_features(full_views)
            labels = batch_indices.new_full((batch_indices.numel(),), class_id, dtype=torch.long)
            cls_loss = F.cross_entropy(logits, labels)
        proto_loss = torch.zeros((), device=self.device)
        if self.drift_aux_proto_weight > 0 and class_prototypes is not None:
            proto_targets = pack["completion_proto_targets"].expand_as(predictions)
            proto_terms = self._completion_reconstruction_losses_many(
                predictions,
                proto_targets,
                target_rms=pack.get("completion_proto_rms"),
                target_direction=pack.get("completion_proto_directions"),
            )
            proto_loss = proto_terms.mean()
        total_loss = (
            self.drift_target_weight * direct_loss
            + self.drift_aux_cls_weight * cls_loss
            + self.drift_aux_proto_weight * proto_loss
        )
        return total_loss

    def train_view_reconstructors(self, classes: List[int], n_epochs: int = 50, lr: float = 0.001):
        """
        Train active-pair completion with real targets for new classes and
        drift-transported frozen-teacher targets for old classes.

        Old classes are visited by deterministic round-robin subsets for training.
        Checkpoint selection is performed on a fixed monitor set containing every
        available class, eliminating the random-subset selection bias of the prior code.
        """
        logger.info(
            f"\nTraining the drift-transported ActivePair reconstructor (classes={classes}, epochs={n_epochs})..."
        )
        logger.info(
            "  Strategy: new classes use real current-space targets; old classes use previous-reconstructor targets transported into current feature space; deterministic old-class rotation"
        )
        if not classes:
            logger.warning("No classes are available for reconstructor training; skipping.")
            return
        packs = []
        for class_id in sorted(classes):
            if class_id not in self.memory_buffer or class_id not in self.main_views_per_class:
                continue
            pack = self._prepare_completion_training_pack(class_id)
            if pack is None:
                continue
            packs.append(pack)
            logger.info(
                f"  Class {class_id}: principal views={pack['main_view_indices']}, missing views={pack['minor_view_indices']}, samples={pack['n_samples']}, target={pack['target_source']}"
            )
        if not packs:
            logger.warning("No reconstruction training data is available; skipping.")
            self._clear_transient_encoded_features(classes)
            self._clear_drift_transport_state()
            return
        with torch.no_grad():
            for pack in packs:
                target_views = pack["minor_view_indices"]
                if pack["target_source"] == "real-full-features":
                    targets = torch.stack(
                        [pack["all_encoded_features"][view] for view in target_views]
                    )
                else:
                    targets = torch.stack(
                        [pack["transported_targets"][view] for view in target_views]
                    )
                pack["completion_targets"] = targets.detach()
                pack["completion_target_rms"] = (
                    targets.square().mean(dim=(-2, -1)).sqrt().clamp_min(0.0001)
                )
                pack["completion_target_directions"] = F.normalize(targets, p=2, dim=-1, eps=1e-08)
                if (
                    pack["target_source"] != "real-full-features"
                    and self.drift_aux_proto_weight > 0
                ):
                    proto_targets = torch.stack(
                        [pack["class_prototypes"][view] for view in target_views]
                    ).unsqueeze(1)
                    pack["completion_proto_targets"] = proto_targets.detach()
                    pack["completion_proto_rms"] = (
                        proto_targets.square().mean(dim=(-2, -1)).sqrt().clamp_min(0.0001)
                    )
                    pack["completion_proto_directions"] = F.normalize(
                        proto_targets, p=2, dim=-1, eps=1e-08
                    )
        if self.shared_reconstructor is None:
            self.shared_reconstructor = self._build_shared_reconstructor()
        required_pairs = self._required_active_pairs_from_packs(packs)
        self.shared_reconstructor.ensure_pairs(required_pairs)
        self.shared_reconstructor.requires_grad_(True)
        logger.info("Initialized the active reconstruction pairs.")
        new_packs = sorted(
            [p for p in packs if p["target_source"] == "real-full-features"],
            key=lambda p: p["class_id"],
        )
        old_packs = sorted(
            [p for p in packs if p["target_source"] != "real-full-features"],
            key=lambda p: p["class_id"],
        )
        logger.info(
            f"  Training groups: new(real)={len(new_packs)}, old(transported)={len(old_packs)}, monitor=all classes every {self.drift_monitor_interval} epochs"
        )
        model_requires_grad = [p.requires_grad for p in self.model.parameters()]
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        optimizer = optim.AdamW(self.shared_reconstructor.parameters(), lr=lr, weight_decay=0.0001)
        best_loss = float("inf")
        best_state = None
        max_batch_size = 1024

        def fixed_monitor_objective():
            was_training = self.shared_reconstructor.training
            self.shared_reconstructor.eval()
            new_values, old_values = ([], [])
            monitor_values = []
            monitor_is_new = []
            with torch.no_grad():
                for pack in new_packs + old_packs:
                    n = min(int(pack["n_samples"]), max_batch_size)
                    indices = torch.arange(n, device=self.device)
                    loss = self._compute_reconstructor_pack_loss(pack, indices)
                    monitor_values.append(loss.detach())
                    monitor_is_new.append(pack["target_source"] == "real-full-features")
            if monitor_values:
                for value, is_new in zip(
                    torch.stack(monitor_values).cpu().tolist(), monitor_is_new
                ):
                    if is_new:
                        new_values.append(value)
                    else:
                        old_values.append(value)
            if was_training:
                self.shared_reconstructor.train()
            new_mean = sum(new_values) / len(new_values) if new_values else 0.0
            old_mean = sum(old_values) / len(old_values) if old_values else 0.0
            objective = new_mean + self.old_recon_group_weight * old_mean
            return (objective, new_mean, old_mean)

        try:
            self.model.eval()
            self.shared_reconstructor.train()
            for epoch in range(int(n_epochs)):
                epoch_new_packs = new_packs
                if old_packs:
                    if self.reconstructor_balance_new_old and new_packs:
                        n_old = max(1, int(round(len(new_packs) * self.old_recon_sampling_ratio)))
                        n_old = min(n_old, len(old_packs))
                    else:
                        n_old = len(old_packs)
                    start = epoch * n_old % len(old_packs)
                    epoch_old_packs = [
                        old_packs[(start + offset) % len(old_packs)] for offset in range(n_old)
                    ]
                else:
                    epoch_old_packs = []
                n_steps = max(len(epoch_new_packs), len(epoch_old_packs), 1)
                should_log = epoch == 0 or (epoch + 1) % 50 == 0 or epoch + 1 == int(n_epochs)
                train_new_values, train_old_values = ([], [])
                for step in range(n_steps):
                    optimizer.zero_grad(set_to_none=True)
                    step_loss = None
                    if epoch_new_packs:
                        pack = epoch_new_packs[step % len(epoch_new_packs)]
                        indices = self._sample_pack_indices(pack, max_batch_size)
                        loss = self._compute_reconstructor_pack_loss(pack, indices)
                        step_loss = loss
                        if should_log:
                            train_new_values.append(loss.detach())
                    if epoch_old_packs:
                        pack = epoch_old_packs[step % len(epoch_old_packs)]
                        indices = self._sample_pack_indices(pack, max_batch_size)
                        loss = self._compute_reconstructor_pack_loss(pack, indices)
                        weighted = self.old_recon_group_weight * loss
                        step_loss = weighted if step_loss is None else step_loss + weighted
                        if should_log:
                            train_old_values.append(loss.detach())
                    if step_loss is None:
                        continue
                    step_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.shared_reconstructor.parameters(), 1.0)
                    optimizer.step()
                should_monitor = (
                    epoch == 0
                    or (epoch + 1) % self.drift_monitor_interval == 0
                    or epoch + 1 == int(n_epochs)
                )
                monitor_msg = ""
                if should_monitor:
                    monitor, monitor_new, monitor_old = fixed_monitor_objective()
                    if monitor < best_loss:
                        best_loss = monitor
                        best_state = copy.deepcopy(self.shared_reconstructor.state_dict())
                    monitor_msg = f", fixed_monitor={monitor:.6f} (new={monitor_new:.6f}, old={monitor_old:.6f})"
                if should_log:
                    train_new = (
                        torch.stack(train_new_values).mean().item() if train_new_values else 0.0
                    )
                    train_old = (
                        torch.stack(train_old_values).mean().item() if train_old_values else 0.0
                    )
                    train_objective = train_new + self.old_recon_group_weight * train_old
                    logger.info(
                        f"      DriftTransport Epoch [{epoch + 1}/{n_epochs}] train={train_objective:.6f}, new={train_new:.6f}, old={train_old:.6f}, rotated_old={len(epoch_old_packs)}{monitor_msg}"
                    )
            if best_state is not None:
                self.shared_reconstructor.load_state_dict(best_state)
            self.shared_reconstructor.eval()
            logger.info(
                f"Drift-transported reconstructor training completed; best fixed objective={best_loss:.6f}"
            )
        finally:
            for parameter, requires_grad in zip(self.model.parameters(), model_requires_grad):
                parameter.requires_grad = requires_grad
        self._clear_transient_encoded_features(classes)
        self._clear_drift_transport_state()

    def create_replay_dataloader(self, old_classes: List[int], batch_size: int) -> DataLoader:
        """
        Create a replay data loader for previously learned classes.

        Args:
            old_classes: Previously learned class identifiers.
            batch_size: Replay batch size.

        Returns:
            A replay data loader, or ``None`` when no replay data is available.
        """
        if len(old_classes) == 0:
            return None
        main_views_list = []
        labels_list = []
        class_ids_list = []
        for c in old_classes:
            if c in self.memory_buffer:
                buffer_data = self.memory_buffer[c]
                main_views_list.append(buffer_data["main_views"])
                labels_list.append(buffer_data["labels"])
                class_ids_list.append(c)
        if len(labels_list) == 0:
            return None
        replay_dataset = ReplayDataset(main_views_list, labels_list, class_ids_list)
        replay_loader = DataLoader(
            replay_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            collate_fn=replay_collate_fn,
        )
        logger.info("Created the replay data loader for the current stage.")
        return replay_loader

    def _update_old_class_prototypes(self, old_classes: List[int]) -> Dict:
        """
        Put old prototypes in the current feature space without recursively using
        the current reconstructor output as the new prototype.

        Observed principal-view prototypes are recomputed exactly from stored raw
        views under the current encoder. Missing-view prototypes are transported
        from the frozen pre-task feature space by the learned per-view affine map.
        """
        self.model.eval()
        updated = {}
        logger.info(
            "\nUpdating old-class prototypes: observed views use current means and missing views use drift transport."
        )
        for class_id in old_classes:
            if class_id not in self.memory_buffer or class_id not in self.main_views_per_class:
                continue
            old_prototypes = None
            if self.pre_task_class_prototypes is not None:
                old_prototypes = self.pre_task_class_prototypes.get(class_id)
            if old_prototypes is None:
                logger.warning(
                    f"  Class {class_id}: no pre-task prototype is available; keeping the current prototype."
                )
                updated[class_id] = [p.detach().clone() for p in self.class_prototypes[class_id]]
                continue
            main_indices = self.memory_buffer[class_id]["main_view_indices"]
            current_main = self._encode_buffer_main_views(class_id, self.model)
            prototypes = [None] * self.model.n_views
            for local_idx, view_idx in enumerate(main_indices):
                prototypes[view_idx] = current_main[local_idx].mean(dim=0).detach()
            for view_idx in range(self.model.n_views):
                if prototypes[view_idx] is None:
                    prototypes[view_idx] = (
                        self._transport_feature(view_idx, old_prototypes[view_idx].unsqueeze(0))
                        .squeeze(0)
                        .detach()
                    )
            updated[class_id] = prototypes
        return updated

    @staticmethod
    def _collect_existing_classifier_weight(classifier: nn.Module) -> torch.Tensor:
        if isinstance(classifier, ExpandableCosineClassifier):
            return classifier.weight.detach().clone()
        fc = getattr(classifier, "fc", None)
        if fc is None or not hasattr(fc, "weight"):
            raise TypeError(f"Unsupported classifier type: {type(classifier).__name__}")
        return fc.weight.detach().clone()

    def _expand_full_classifier(self, n_new_classes: int) -> Tuple[int, int]:
        classifier = self.model.classifier
        if not isinstance(classifier, ExpandableCosineClassifier):
            old_weight = self._collect_existing_classifier_weight(classifier)
            new_classifier = ExpandableCosineClassifier(
                feature_dim=self.model.feature_dim,
                n_classes=old_weight.size(0),
                scale=self.cosine_classifier_scale,
                learnable_scale=self.learnable_classifier_scale,
            ).to(self.device)
            with torch.no_grad():
                new_classifier.weight.copy_(old_weight.to(self.device))
            self.model.classifier = new_classifier
            classifier = new_classifier
            logger.info(
                f"Converted classifier to fully trainable cosine head ({old_weight.size(0)} old classes)"
            )
        old_n, new_n = classifier.expand(n_new_classes)
        logger.info(f"Expanded the fully trainable classifier: {old_n} -> {new_n} classes")
        return (old_n, new_n)

    def _make_all_view_prototypes(self, class_ids: List[int]) -> List[torch.Tensor]:
        view_prototypes: List[torch.Tensor] = []
        for view_idx in range(self.model.n_views):
            rows = []
            for class_id in class_ids:
                if class_id in self.class_prototypes:
                    rows.append(self.class_prototypes[class_id][view_idx].to(self.device))
                else:
                    rows.append(torch.zeros(self.model.feature_dim, device=self.device))
            view_prototypes.append(torch.stack(rows, dim=0))
        return view_prototypes

    def _fuse_encoded_views(
        self, encoded_views: List[torch.Tensor], all_view_prototypes: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = self.model.attention_replay(all_view_prototypes)
        weights = weights.to(encoded_views[0]).expand(encoded_views[0].size(0), -1)
        fused = torch.zeros_like(encoded_views[0])
        for view_idx, features in enumerate(encoded_views):
            fused = fused + weights[:, view_idx : view_idx + 1] * features
        return (fused, weights)

    @torch.no_grad()
    def _initialize_new_classifier_rows(
        self, new_classes: List[int], all_view_prototypes: List[torch.Tensor]
    ) -> None:
        classifier = self.model.classifier
        if not isinstance(classifier, ExpandableCosineClassifier):
            return
        global_weights = self.model.attention_replay(all_view_prototypes).squeeze(0)
        global_weights = global_weights.to(self.device)
        for class_id in new_classes:
            if class_id not in self.class_prototypes:
                continue
            fused_proto = torch.zeros(self.model.feature_dim, device=self.device)
            for view_idx in range(self.model.n_views):
                fused_proto += global_weights[view_idx] * self.class_prototypes[class_id][
                    view_idx
                ].to(self.device)
            classifier.weight[class_id].copy_(F.normalize(fused_proto, dim=0, eps=1e-08))
        logger.info("Initialized new cosine-classifier rows from fused prototypes.")

    def _restricted_stream_loss(
        self, logits: torch.Tensor, labels: torch.Tensor, new_classes: List[int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = torch.zeros(logits.size(1), dtype=torch.bool, device=logits.device)
        if self.stream_scope == "task":
            mask[new_classes] = True
        else:
            mask[labels] = True
        if self.stream_scope == "batch" and len(new_classes) >= 2:
            task_mask = torch.zeros_like(mask)
            task_mask[new_classes] = True
            mask = torch.where(mask.sum() < 2, task_mask, mask)
        masked_logits = logits.masked_fill(~mask.unsqueeze(0), torch.finfo(logits.dtype).min)
        return F.cross_entropy(masked_logits, labels), masked_logits

    def _process_replay_batch_train(self, batch):
        """Encode and complete replay samples grouped by their principal-view sets."""
        entries = []
        layout_groups = {}
        for class_id, group_data in batch.items():
            class_id = int(class_id)
            if class_id not in self.main_views_per_class:
                continue
            original_indices = self.main_views_per_class[class_id]
            layout = tuple(original_indices)
            encoded = [
                self.model.view_encoders[view_idx](raw.to(self.device))
                for view_idx, raw in zip(original_indices, group_data["main_views"])
            ]
            entry = {
                "position": len(entries),
                "class_id": class_id,
                "data": group_data,
                "encoded": encoded,
                "count": group_data["labels"].numel(),
            }
            entries.append(entry)
            layout_groups.setdefault(layout, []).append(entry)
        if not entries:
            return (None, None)
        if self.shared_reconstructor is not None:
            self.shared_reconstructor.train(self.joint_reconstructor_training)
        all_full_views = [[None] * len(entries) for _ in range(self.model.n_views)]
        for main_indices, group_entries in layout_groups.items():
            sizes = [entry["count"] for entry in group_entries]
            encoded_main = [
                torch.cat([entry["encoded"][idx] for entry in group_entries], dim=0)
                for idx in range(len(main_indices))
            ]
            full_views = [None] * self.model.n_views
            for local_idx, view_idx in enumerate(main_indices):
                full_views[view_idx] = encoded_main[local_idx]
            missing_indices = [
                view_idx for view_idx in range(self.model.n_views) if full_views[view_idx] is None
            ]
            if missing_indices:
                if self.shared_reconstructor is None:
                    for view_idx in missing_indices:
                        full_views[view_idx] = torch.zeros_like(encoded_main[0])
                else:
                    prototypes = []
                    for view_idx in range(self.model.n_views):
                        rows = []
                        for entry in group_entries:
                            class_prototypes = self.class_prototypes.get(entry["class_id"])
                            prototype = (
                                class_prototypes[view_idx].to(encoded_main[0])
                                if class_prototypes is not None
                                else encoded_main[0].new_zeros(self.model.feature_dim)
                            )
                            rows.append(prototype.unsqueeze(0).expand(entry["count"], -1))
                        prototypes.append(torch.cat(rows, dim=0))
                    predictions = _complete_layout_targets(
                        self.shared_reconstructor,
                        encoded_main,
                        main_indices,
                        missing_indices,
                        prototypes,
                    )
                    if not self.joint_reconstructor_training:
                        predictions = predictions.detach()
                    for local_idx, view_idx in enumerate(missing_indices):
                        full_views[view_idx] = predictions[local_idx]
            for view_idx, features in enumerate(full_views):
                for entry, chunk in zip(group_entries, features.split(sizes, dim=0)):
                    all_full_views[view_idx][entry["position"]] = chunk
        return (
            [torch.cat(chunks, dim=0) for chunks in all_full_views],
            torch.cat([entry["data"]["labels"].to(self.device) for entry in entries], dim=0),
        )

    def _build_optimizer(self, lr: float) -> optim.Optimizer:
        attention_ids = {id(p) for p in self.model.attention_replay.parameters()}
        base_model_params = [
            p for p in self.model.parameters()
            if p.requires_grad and id(p) not in attention_ids
        ]
        param_groups = []
        if base_model_params:
            param_groups.append(
                {
                    "params": base_model_params,
                    "lr": float(lr),
                    "weight_decay": self.incremental_weight_decay,
                }
            )
        if (
            self.shared_reconstructor is not None
            and self.joint_reconstructor_training
        ):
            recon_params = [
                p for p in self.shared_reconstructor.parameters() if p.requires_grad
            ]
            if recon_params:
                param_groups.append(
                    {
                        "params": recon_params,
                        "lr": float(lr) * self.reconstructor_joint_lr_multiplier,
                        "weight_decay": self.incremental_weight_decay,
                    }
                )

        if self.optimizer_name == "sgd":
            return optim.SGD(
                param_groups,
                momentum=self.momentum,
                nesterov=self.nesterov and self.momentum > 0,
            )
        return optim.AdamW(param_groups)

    def train_incremental_task(
        self,
        train_loader,
        new_classes: List[int],
        old_classes: List[int],
        n_epochs: int = 100,
        lr: float = 0.01,
        save_dir: str = "./checkpoints",
        task_id: int = 1,
    ) -> Dict:
        os.makedirs(save_dir, exist_ok=True)
        logger.info("\n" + "=" * 60)
        logger.info(f"Task {task_id}")
        logger.info("=" * 60)
        self._snapshot_pre_task_completion_state(old_classes)
        if old_classes and self.use_drift_transport:
            self.old_model = copy.deepcopy(self.model).to(self.device)
            self.old_model.eval()
            for parameter in self.old_model.parameters():
                parameter.requires_grad = False
        else:
            self.old_model = None
        self._expand_full_classifier(len(new_classes))
        self.model.to(self.device)
        for parameter in self.model.parameters():
            parameter.requires_grad = True
        initial_new_prototypes = self.compute_class_prototypes(train_loader, new_classes)
        self.class_prototypes.update(initial_new_prototypes)
        initial_main_views = self.select_main_views(new_classes, top_k=self.top_k_views)
        self.main_views_per_class.update(initial_main_views)
        if self.shared_reconstructor is not None:
            required_pairs = set()
            for class_id in new_classes:
                main_indices = self.main_views_per_class.get(int(class_id), [])
                missing_indices = [v for v in range(self.model.n_views) if v not in main_indices]
                for src_idx in main_indices:
                    for target_idx in missing_indices:
                        required_pairs.add((int(src_idx), int(target_idx)))
            added_pairs = self.shared_reconstructor.ensure_pairs(required_pairs)
            self.shared_reconstructor.requires_grad_(self.joint_reconstructor_training)
            logger.info(
                f"Registered {len(required_pairs)} current-task active pairs before optimization (newly added={added_pairs})"
            )
        all_seen_classes = list(old_classes) + list(new_classes)
        all_view_prototypes = self._make_all_view_prototypes(all_seen_classes)
        self._initialize_new_classifier_rows(new_classes, all_view_prototypes)
        replay_loader = None
        if old_classes:
            replay_batch_size = max(
                1, int(round(train_loader.batch_size * self.replay_batch_size_multiplier))
            )
            replay_loader = self.create_replay_dataloader(old_classes, replay_batch_size)
        optimizer = self._build_optimizer(lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(n_epochs), 1))
        logger.info(f"Starting incremental optimization with learning rate {lr}.")
        history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_acc": [],
            "strict_stream_acc": [],
            "replay_memory_acc": [],
            "current_global_ce_loss": [],
        }
        clip_parameters = list(self.model.parameters())
        if self.shared_reconstructor is not None and self.joint_reconstructor_training:
            clip_parameters += list(self.shared_reconstructor.parameters())
        for epoch in range(int(n_epochs)):
            self.model.train()
            if self.shared_reconstructor is not None:
                self.shared_reconstructor.train(self.joint_reconstructor_training)
            if epoch > 0 and epoch % 10 == 0:
                refreshed_new = self.compute_class_prototypes(train_loader, new_classes)
                self.class_prototypes.update(refreshed_new)
                all_view_prototypes = self._make_all_view_prototypes(all_seen_classes)
            replay_iter = iter(replay_loader) if replay_loader is not None else None
            total_loss = torch.zeros((), device=self.device)
            total_current_global_ce = torch.zeros((), device=self.device)
            masked_correct = torch.zeros((), dtype=torch.long, device=self.device)
            strict_correct = torch.zeros_like(masked_correct)
            replay_correct = torch.zeros_like(masked_correct)
            total_samples = replay_total = 0
            if self.global_ce_warmup_epochs <= 0:
                bridge_factor = 1.0
            else:
                bridge_factor = min(
                    1.0, max(0.0, (epoch + 1) / float(self.global_ce_warmup_epochs))
                )
            current_bridge_weight = self.current_global_ce_weight * bridge_factor
            for views, labels in train_loader:
                views = [view.to(self.device) for view in views]
                labels = labels.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                encoded_new = self.model.encode_views(views)
                fused_new, _ = self._fuse_encoded_views(encoded_new, all_view_prototypes)
                logits_new = self.model.classifier(fused_new)
                stream_loss, masked_logits = self._restricted_stream_loss(logits_new, labels, new_classes)
                current_global_ce = F.cross_entropy(logits_new, labels)
                replay_loss = torch.zeros((), device=self.device)
                if replay_iter is not None:
                    try:
                        replay_batch = next(replay_iter)
                    except StopIteration:
                        replay_iter = iter(replay_loader)
                        replay_batch = next(replay_iter)
                    replay_views, replay_labels = self._process_replay_batch_train(replay_batch)
                    if replay_views is not None and replay_labels is not None:
                        fused_old, _ = self._fuse_encoded_views(replay_views, all_view_prototypes)
                        logits_old = self.model.classifier(fused_old)
                        replay_loss = F.cross_entropy(logits_old, replay_labels)
                        replay_correct += logits_old.detach().argmax(1).eq(replay_labels).sum()
                        replay_total += replay_labels.numel()
                loss = (
                    stream_loss
                    + self.replay_loss_weight * replay_loss
                    + current_bridge_weight * current_global_ce
                )
                loss.backward()
                if self.gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(clip_parameters, self.gradient_clip_norm)
                optimizer.step()
                total_loss += loss.detach()
                total_current_global_ce += current_global_ce.detach()
                masked_correct += masked_logits.detach().argmax(1).eq(labels).sum()
                strict_correct += logits_new.detach().argmax(1).eq(labels).sum()
                total_samples += labels.numel()
            scheduler.step()
            n_batches = max(len(train_loader), 1)
            avg_loss, avg_current_global_ce = (
                torch.stack((total_loss / n_batches, total_current_global_ce / n_batches))
                .cpu()
                .tolist()
            )
            history["train_loss"].append(avg_loss)
            history["current_global_ce_loss"].append(avg_current_global_ce)
            masked, strict, replay = torch.stack((masked_correct, strict_correct, replay_correct)).tolist()
            history["train_acc"].append(masked / max(total_samples, 1))
            history["strict_stream_acc"].append(strict / max(total_samples, 1))
            history["replay_memory_acc"].append(replay / replay_total if replay_total else float("nan"))
            logger.info(
                f"Task {task_id} Epoch [{epoch + 1}/{n_epochs}] Loss={avg_loss:.4f}, CurrentGlobalCE={avg_current_global_ce:.4f}x{current_bridge_weight:.2f}"
            )
        logger.info("\nPost-task refresh under the fully updated feature extractor")
        if old_classes and self.use_drift_transport:
            self._fit_view_drift_maps(train_loader)
        updated_new = self.compute_class_prototypes(train_loader, new_classes)
        self.class_prototypes.update(updated_new)
        if old_classes:
            updated_old = self._update_old_class_prototypes(old_classes)
            self.class_prototypes.update(updated_old)
        logger.info(
            "Keeping the task-start principal-view sets used by the joint completion objective"
        )
        is_last_task = self.total_incremental_tasks is not None and int(task_id) >= int(
            self.total_incremental_tasks
        )
        self.store_to_memory_buffer(train_loader, new_classes, log_progress=not is_last_task)
        if not is_last_task or self.train_reconstructor_after_last_task:
            self.train_view_reconstructors(
                old_classes + new_classes,
                n_epochs=self.reconstructor_epochs,
                lr=self.reconstructor_lr,
            )
        else:
            self._clear_transient_encoded_features(new_classes, log_progress=False)
            self._clear_drift_transport_state()
        save_path = os.path.join(save_dir, f"task_{task_id}_model.pth")
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "class_prototypes": self.class_prototypes,
                "main_views": self.main_views_per_class,
                "shared_reconstructor_state_dict": (
                    self.shared_reconstructor.state_dict()
                    if self.shared_reconstructor is not None
                    else None
                ),
                "training_design": "full_finetune_active_pair_completion",
            },
            save_path,
        )
        if is_last_task or self.total_incremental_tasks is None:
            logger.info(f"Task {task_id} model saved to {save_path}")
        return history


def _complete_layout_targets(
    reconstructor, encoded_main, main_indices, missing_indices, prototypes
):
    if len(missing_indices) == 1:
        target = missing_indices[0]
        residual = torch.zeros_like(prototypes[target])
        for source, source_index in zip(encoded_main, main_indices):
            key = reconstructor._pair_key(source_index, target)
            hidden = (source - prototypes[source_index]) @ reconstructor.A[key]
            if reconstructor.use_gelu:
                hidden = torch.nn.functional.gelu(hidden)
            residual = residual + torch.sigmoid(reconstructor.gate[key]) * (
                hidden @ reconstructor.B[key]
            )
        output = prototypes[target] + residual / len(main_indices)
        if reconstructor.bias is not None:
            output = output + reconstructor.bias[target].unsqueeze(0)
        return output.unsqueeze(0)
    target_prototypes = torch.stack([prototypes[index] for index in missing_indices])
    residual = torch.zeros_like(target_prototypes)
    for source, source_index in zip(encoded_main, main_indices):
        keys = [reconstructor._pair_key(source_index, target) for target in missing_indices]
        a = torch.stack([reconstructor.A[key] for key in keys])
        b = torch.stack([reconstructor.B[key] for key in keys])
        gates = torch.stack([reconstructor.gate[key] for key in keys]).view(-1, 1, 1)
        centered = source - prototypes[source_index]
        hidden = torch.bmm(centered.unsqueeze(0).expand(len(missing_indices), -1, -1), a)
        if reconstructor.use_gelu:
            hidden = torch.nn.functional.gelu(hidden)
        residual = residual + torch.sigmoid(gates) * torch.bmm(hidden, b)
    output = target_prototypes + residual / len(main_indices)
    if reconstructor.bias is not None:
        output = output + reconstructor.bias[missing_indices].unsqueeze(1)
    return output
