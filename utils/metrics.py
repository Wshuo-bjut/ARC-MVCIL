"""Evaluation utilities for class-incremental learning."""

from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def compute_accuracy(
    model: nn.Module,
    data_loader: DataLoader,
    device: str = "cuda",
    classes: Optional[List[int]] = None,
    use_class_mask: bool = True,
    class_prototypes: Optional[List[torch.Tensor]] = None,
    use_ncm: bool = True,
) -> float:
    model.eval()
    correct = total = 0
    class_mask = None
    ncm_cache = None
    for views, labels in data_loader:
        views = [view.to(device) for view in views]
        labels = labels.to(device)
        if classes is not None:
            sample_mask = torch.zeros_like(labels, dtype=torch.bool)
            for class_id in classes:
                sample_mask |= labels == class_id
            if not torch.any(sample_mask):
                continue
            views = [view[sample_mask] for view in views]
            labels = labels[sample_mask]
        if use_class_mask and classes is not None and class_mask is None:
            class_count = (
                class_prototypes[0].size(0)
                if use_ncm and class_prototypes is not None
                else int(model.classifier.n_classes)
            )
            class_mask = torch.zeros(class_count, dtype=torch.bool, device=device)
            class_mask[classes] = True

        if use_ncm and class_prototypes is not None:
            encoded_views = model.encode_views(views)
            if ncm_cache is None:
                weights = model.attention_replay(class_prototypes).squeeze(0).to(encoded_views[0])
                fused_prototypes = encoded_views[0].new_zeros(
                    (class_prototypes[0].size(0), model.feature_dim)
                )
                for index, prototypes in enumerate(class_prototypes):
                    fused_prototypes += weights[index] * prototypes.to(encoded_views[0])
                ncm_cache = weights, fused_prototypes

            weights, fused_prototypes = ncm_cache
            fused_features = torch.zeros_like(encoded_views[0])
            for index, features in enumerate(encoded_views):
                fused_features += weights[index] * features
            distances = torch.cdist(fused_features, fused_prototypes, p=2)
            if class_mask is not None:
                distances[:, ~class_mask] = float("inf")
            predicted = distances.argmin(dim=1)
        else:
            logits, _ = model(views, class_mask=class_mask, class_prototypes=class_prototypes)
            predicted = logits.argmax(dim=1)

        correct += predicted.eq(labels).sum().item()
        total += labels.numel()
    return correct / total if total else 0.0


def compute_forgetting(accuracies: Dict[str, List[float]]) -> float:
    """Average peak-to-final accuracy drop over tasks with later evaluations."""
    scores = []
    for trajectory in accuracies.values():
        if len(trajectory) > 1:
            scores.append(max(trajectory[:-1]) - trajectory[-1])
    return float(np.mean(scores)) if scores else 0.0


def compute_backward_transfer(accuracies: Dict[str, List[float]]) -> float:
    """Average final-minus-initial task accuracy, excluding the last task."""
    task_names = list(accuracies)
    scores = []
    for task_name in task_names[:-1]:
        trajectory = accuracies[task_name]
        if len(trajectory) > 1:
            scores.append(trajectory[-1] - trajectory[0])
    return float(np.mean(scores)) if scores else 0.0


class MetricsTracker:
    """Track task-wise trajectories and stage-wise overall Class-IL accuracy."""

    def __init__(self) -> None:
        self.task_accuracies: Dict[str, List[float]] = {}
        self.stage_names: List[str] = []
        self.stage_overall_accuracies: List[float] = []
        self.stage_mean_task_accuracies: List[float] = []
        self.stage_task_accuracies: List[Dict[str, float]] = []
        self.stage_task_totals: List[Dict[str, int]] = []

    def update(self, task_name: str, accuracy: float) -> None:
        self.task_accuracies.setdefault(task_name, []).append(float(accuracy))

    def update_stage(
        self,
        stage_name: str,
        task_accs: Optional[Dict[str, float]] = None,
        task_totals: Optional[Dict[str, int]] = None,
    ) -> None:
        if task_accs is None:
            task_accs = {
                task_name: trajectory[-1]
                for task_name, trajectory in self.task_accuracies.items()
                if trajectory
            }
        task_accs = {str(name): float(accuracy) for name, accuracy in task_accs.items()}
        if not task_accs:
            return
        if task_totals is None:
            task_totals = {name: 1 for name in task_accs}
        task_totals = {str(name): int(count) for name, count in task_totals.items()}
        total_samples = sum((task_totals.get(name, 0) for name in task_accs))
        if total_samples > 0:
            overall_accuracy = (
                sum((task_accs[name] * task_totals.get(name, 0) for name in task_accs))
                / total_samples
            )
        else:
            overall_accuracy = float(np.mean(list(task_accs.values())))
        self.stage_names.append(str(stage_name))
        self.stage_overall_accuracies.append(float(overall_accuracy))
        self.stage_mean_task_accuracies.append(float(np.mean(list(task_accs.values()))))
        self.stage_task_accuracies.append(task_accs)
        self.stage_task_totals.append(task_totals)

    def get_summary(self) -> Dict:
        last = self.stage_overall_accuracies[-1] if self.stage_overall_accuracies else 0.0
        average = (
            float(np.mean(self.stage_overall_accuracies)) if self.stage_overall_accuracies else 0.0
        )
        last_mean_task = (
            self.stage_mean_task_accuracies[-1] if self.stage_mean_task_accuracies else 0.0
        )
        average_mean_task = (
            float(np.mean(self.stage_mean_task_accuracies))
            if self.stage_mean_task_accuracies
            else 0.0
        )
        backward_transfer = compute_backward_transfer(self.task_accuracies)
        return {
            "Last": last,
            "Avg": average,
            "Last_MeanTask": last_mean_task,
            "Avg_MeanTask": average_mean_task,
            "forgetting": compute_forgetting(self.task_accuracies),
            "backward_transfer": backward_transfer,
            "stage_names": self.stage_names,
            "stage_overall_accuracies": self.stage_overall_accuracies,
            "stage_mean_task_accuracies": self.stage_mean_task_accuracies,
            "stage_task_accuracies": self.stage_task_accuracies,
            "stage_task_totals": self.stage_task_totals,
            "task_accuracies": self.task_accuracies,
        }
