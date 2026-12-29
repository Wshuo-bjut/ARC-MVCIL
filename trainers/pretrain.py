"""Base-task pretraining for ARC-MVCIL."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
from typing import Dict, List, Optional, Tuple, Union
from utils.logger import logger


class PreTrainer:
    """Single-stage pretrainer for encoders, classifier, and AttentionReplay."""

    def __init__(self, model: nn.Module, device: str = "cuda"):
        """
        Args:
            model: Multi-view model.
            device: Training device.
        """
        self.model = model.to(device)
        self.device = device

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        n_epochs: Optional[Union[int, Dict[str, int]]] = None,
        lr: Optional[Union[float, Dict[str, float]]] = None,
        save_dir: str = "./checkpoints",
    ) -> Dict:
        """Pretrain the base task and restore the best validation checkpoint."""
        if isinstance(n_epochs, dict):
            n_epochs = n_epochs.get("stage1", 100)
        if isinstance(lr, dict):
            lr = lr.get("stage1", 0.001)
        stage1_epochs = int(100 if n_epochs is None else n_epochs)
        stage1_lr = float(0.001 if lr is None else lr)
        os.makedirs(save_dir, exist_ok=True)
        logger.info("Starting single-stage pretraining...")
        logger.info(f"{'=' * 60}")
        logger.info("Pretraining encoders, classifier, and AttentionReplay end to end")
        logger.info(f"{'=' * 60}")
        stage1_history = self._train_stage1_end_to_end(
            train_loader, val_loader, stage1_epochs, stage1_lr, save_dir
        )
        best_stage1_path = os.path.join(save_dir, "stage1_best_model.pth")
        if val_loader is not None and os.path.exists(best_stage1_path):
            logger.info(f"Restoring the best Stage-1 checkpoint: {best_stage1_path}")
            self.load_checkpoint(best_stage1_path)
        self._save_checkpoint(os.path.join(save_dir, "complete_pretrain_model.pth"))
        logger.info("Single-stage pretraining completed.")
        return {"stage1": stage1_history}

    def _compute_class_weights(self, train_loader: DataLoader) -> torch.Tensor:
        """
        Compute class weights for imbalanced training data.

        Args:
            train_loader: Training data loader.

        Returns:
            A weight tensor with shape ``(n_classes,)``.
        """
        from collections import Counter

        logger.info("Computing class weights for imbalanced training data...")
        all_labels = []
        for _, labels in train_loader:
            all_labels.extend(labels.tolist())
        class_counts = Counter(all_labels)
        n_classes = max(class_counts.keys()) + 1
        total_samples = len(all_labels)
        class_weights = torch.zeros(n_classes)
        for class_id in range(n_classes):
            count = class_counts.get(class_id, 1)
            class_weights[class_id] = total_samples / (n_classes * count)
        class_weights = class_weights / class_weights.mean()
        logger.info(f"Class-weight summary ({n_classes} classes):")
        logger.info(f"{'Class ID':<8} {'Samples':<10} {'Weight':<10} {'Share':<10}")
        logger.info("-" * 40)
        sorted_classes = sorted(class_counts.items(), key=lambda x: x[1])
        logger.info("Classes with the fewest samples:")
        for class_id, count in sorted_classes[:5]:
            weight = class_weights[class_id]
            ratio = count / total_samples * 100
            logger.info(f"{class_id:<8} {count:<10} {weight:<10.4f} {ratio:<10.2f}%")
        logger.info("Classes with the most samples:")
        for class_id, count in sorted_classes[-5:]:
            weight = class_weights[class_id]
            ratio = count / total_samples * 100
            logger.info(f"{class_id:<8} {count:<10} {weight:<10.4f} {ratio:<10.2f}%")
        logger.info(f"Total samples: {total_samples}")
        logger.info(f"Weight range: [{class_weights.min():.4f}, {class_weights.max():.4f}]")
        logger.info(f"Imbalance ratio: {sorted_classes[-1][1] / sorted_classes[0][1]:.2f}:1")
        return class_weights

    def _train_stage1_end_to_end(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        n_epochs: int,
        lr: float,
        save_dir: str,
    ) -> Dict:
        """
        Train the encoders, classifier, and AttentionReplay end to end.
        """
        trainable_params = []
        for param in self.model.parameters():
            param.requires_grad = True
            trainable_params.append(param)
        optimizer = optim.Adam(trainable_params, lr=lr, weight_decay=0.0001)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        class_weights = self._compute_class_weights(train_loader)
        class_weights = class_weights.to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        best_val_acc = -float("inf")
        best_val_loss = float("inf")
        accuracy_tolerance = 1e-12
        for epoch in range(n_epochs):
            train_loss, train_acc = self._train_epoch_stage1(train_loader, optimizer, criterion)
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            train_summary = f"Epoch [{epoch + 1}/{n_epochs}] Train Loss: {train_loss:.4f}"
            if val_loader is not None:
                val_loss, val_acc = self._validate(val_loader, criterion)
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)
                acc_improved = val_acc > best_val_acc + accuracy_tolerance
                acc_tied_but_loss_improved = (
                    abs(val_acc - best_val_acc) <= accuracy_tolerance and val_loss < best_val_loss
                )
                if acc_improved or acc_tied_but_loss_improved:
                    reason = (
                        "higher validation accuracy"
                        if acc_improved
                        else "equal validation accuracy with lower validation loss"
                    )
                    best_val_acc = val_acc
                    best_val_loss = val_loss
                    self._save_checkpoint(os.path.join(save_dir, "stage1_best_model.pth"))
                    logger.info(
                        "Updated Stage-1 best checkpoint at epoch %d: val_acc=%.4f, val_loss=%.6f (%s)",
                        epoch + 1,
                        val_acc,
                        val_loss,
                        reason,
                    )
                logger.info(
                    f"{train_summary}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc * 100:.2f}%"
                )
            else:
                logger.info(train_summary)
            scheduler.step()
        self._save_checkpoint(os.path.join(save_dir, "stage1_final_model.pth"), log_save=False)
        return history

    def _train_epoch_stage1(
        self, train_loader: DataLoader, optimizer: optim.Optimizer, criterion: nn.Module
    ) -> Tuple[float, float]:
        """Train one Stage-1 epoch."""
        self.model.train()
        total_loss = torch.zeros((), device=self.device)
        correct = torch.zeros((), dtype=torch.long, device=self.device)
        total = 0
        for batch_idx, (views, labels) in enumerate(train_loader):
            views = [v.to(self.device) for v in views]
            labels = labels.to(self.device)
            optimizer.zero_grad()
            if batch_idx % 10 == 0:
                with torch.no_grad():
                    current_prototypes = self._compute_current_batch_prototypes(train_loader)
            else:
                current_prototypes = getattr(self, "_current_prototypes", None)
            logits, _ = self.model(views, class_prototypes=current_prototypes)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach()
            correct += logits.detach().argmax(dim=1).eq(labels).sum()
            total += labels.numel()
        return (total_loss / len(train_loader)).item(), correct.item() / total

    def _compute_current_batch_prototypes(
        self, train_loader: DataLoader, max_samples: int = 1000
    ) -> List[torch.Tensor]:
        """
        Estimate class prototypes for Stage-1 training.

        Args:
            train_loader: Training data loader.
            max_samples: Maximum number of samples used for the estimate.

        Returns:
            Per-view class prototype tensors.
        """
        self.model.eval()
        view_features = [[] for _ in range(self.model.n_views)]
        all_labels = []
        total_samples = 0
        with torch.no_grad():
            for views, labels in train_loader:
                if total_samples >= max_samples:
                    break
                views = [v.to(self.device) for v in views]
                labels = labels.to(self.device)
                encoded_views = self.model.encode_views(views)
                for i, features in enumerate(encoded_views):
                    view_features[i].append(features)
                all_labels.append(labels)
                total_samples += labels.size(0)
        if len(all_labels) == 0:
            return None
        for i in range(self.model.n_views):
            if len(view_features[i]) > 0:
                view_features[i] = torch.cat(view_features[i], dim=0)
            else:
                return None
        all_labels = torch.cat(all_labels, dim=0)
        unique_labels = torch.unique(all_labels).sort()[0]
        class_prototypes = []
        for i in range(self.model.n_views):
            features = view_features[i]
            prototypes = []
            for label in unique_labels:
                mask = all_labels == label
                if mask.sum() > 0:
                    class_features = features[mask]
                    prototype = class_features.mean(dim=0)
                    prototypes.append(prototype)
            if len(prototypes) > 0:
                prototypes = torch.stack(prototypes, dim=0)
                class_prototypes.append(prototypes)
            else:
                return None
        self._current_prototypes = class_prototypes
        self.model.train()
        return class_prototypes

    def _compute_class_prototypes(self, train_loader: DataLoader) -> List[torch.Tensor]:
        """
        Compute per-view class prototypes as mean feature vectors.

        Returns:
            Tensors with shape ``(n_classes, feature_dim)`` for each view.
        """
        self.model.eval()
        view_features = [[] for _ in range(self.model.n_views)]
        all_labels = []
        with torch.no_grad():
            for views, labels in train_loader:
                views = [v.to(self.device) for v in views]
                labels = labels.to(self.device)
                encoded_views = self.model.encode_views(views)
                for i, features in enumerate(encoded_views):
                    view_features[i].append(features)
                all_labels.append(labels)
        for i in range(self.model.n_views):
            view_features[i] = torch.cat(view_features[i], dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        unique_labels = torch.unique(all_labels).sort()[0]
        n_classes = len(unique_labels)
        class_prototypes = []
        for i in range(self.model.n_views):
            features = view_features[i]
            prototypes = []
            for label in unique_labels:
                mask = all_labels == label
                class_features = features[mask]
                prototype = class_features.mean(dim=0)
                prototypes.append(prototype)
            prototypes = torch.stack(prototypes, dim=0)
            class_prototypes.append(prototypes)
        return class_prototypes

    def _validate(self, val_loader: DataLoader, criterion: nn.Module) -> Tuple[float, float]:
        """Evaluate one validation epoch."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            class_prototypes = self._compute_class_prototypes(val_loader)
            for views, labels in val_loader:
                views = [v.to(self.device) for v in views]
                labels = labels.to(self.device)
                logits, _ = self.model(views, class_prototypes=class_prototypes)
                loss = criterion(logits, labels)
                total_loss += loss.item()
                _, predicted = logits.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)
        return (total_loss / len(val_loader), correct / total)

    def _save_checkpoint(self, path: str, *, log_save: bool = True):
        """Save a model checkpoint."""
        torch.save({"model_state_dict": self.model.state_dict()}, path)
        if log_save:
            logger.info(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        """Load a model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        logger.info(f"Checkpoint loaded from {path}")
