"""Utilities for loading vector-valued multi-view MATLAB datasets."""

from __future__ import annotations

from typing import Dict, List, Tuple

import h5py
import numpy as np
import scipy.io as sio
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


class MultiViewDataset(Dataset):
    """PyTorch dataset returning a list of views and one class label."""

    def __init__(self, views: List[np.ndarray], labels: np.ndarray) -> None:
        if not views:
            raise ValueError("views cannot be empty")
        sample_count = len(labels)
        if any(len(view) != sample_count for view in views):
            raise ValueError("All views and labels must contain the same samples")

        self.views = [torch.as_tensor(view, dtype=torch.float32) for view in views]
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.labels.size(0))

    def __getitem__(self, index: int):
        return [view[index] for view in self.views], self.labels[index]


def load_mat_data(
    mat_file: str,
    normalize: bool = True,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Load the YaleB MATLAB cell array and its class labels."""
    try:
        data = sio.loadmat(mat_file)
        is_hdf5 = False
    except NotImplementedError:
        data = h5py.File(mat_file, "r")
        is_hdf5 = True

    try:
        if is_hdf5:
            views, labels = _load_hdf5_data(data)
        else:
            views, labels = _load_legacy_mat_data(data)

        if not views:
            raise ValueError(f"No views could be parsed from {mat_file}")
        if labels is None:
            raise ValueError(f"No labels could be parsed from {mat_file}")

        labels = _normalize_labels(labels)
        views = _align_view_orientation_and_length(views, len(labels))

        if "youtubeface" in mat_file.lower():
            views, labels = _truncate_youtube_face_long_tail(
                views,
                labels,
                max_samples_per_class=2500,
            )

        if normalize:
            views = [
                StandardScaler().fit_transform(view).astype(np.float32)
                for view in views
            ]
        else:
            views = [np.asarray(view, dtype=np.float32) for view in views]

        return views, labels.astype(np.int64)
    finally:
        if is_hdf5:
            data.close()


def _normalize_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)

    if labels.dtype == object and labels.size < 10 and labels.size > 0:
        first = labels.flat[0]
        if isinstance(first, np.ndarray):
            labels = first

    labels = np.asarray(labels).squeeze()
    if labels.ndim > 1:
        labels = labels.reshape(-1)
    if labels.dtype == object:
        labels = labels.astype(float)
    labels = labels.astype(np.int64)

    minimum = int(labels.min())
    if minimum > 0:
        labels = labels - minimum
    return labels


def _align_view_orientation_and_length(
    views: List[np.ndarray],
    sample_count: int,
) -> List[np.ndarray]:
    aligned = []
    for view_index, view in enumerate(views):
        view = np.asarray(view)
        if view.ndim != 2:
            raise ValueError(
                f"View {view_index} must be 2-D, got shape {view.shape}"
            )

        if view.shape[0] != sample_count and view.shape[1] == sample_count:
            view = view.T

        if view.shape[0] < sample_count:
            raise ValueError(
                f"View {view_index} has {view.shape[0]} samples, "
                f"but labels contain {sample_count}"
            )
        if view.shape[0] > sample_count:
            view = view[:sample_count]

        aligned.append(view.astype(np.float32, copy=False))
    return aligned


def _truncate_youtube_face_long_tail(
    views: List[np.ndarray],
    labels: np.ndarray,
    max_samples_per_class: int,
) -> Tuple[List[np.ndarray], np.ndarray]:
    rng = np.random.RandomState(42)
    selected = []
    for class_id in np.unique(labels):
        indices = np.flatnonzero(labels == class_id)
        if len(indices) > max_samples_per_class:
            indices = rng.choice(
                indices,
                max_samples_per_class,
                replace=False,
            )
        selected.extend(indices.tolist())

    selected_indices = np.asarray(selected, dtype=np.int64)
    return (
        [view[selected_indices] for view in views],
        labels[selected_indices],
    )


def _load_legacy_mat_data(
    data: Dict,
) -> Tuple[List[np.ndarray], np.ndarray]:
    views: List[np.ndarray] = []
    labels = None

    packed_views = data.get("X", data.get("fea"))
    if (
        isinstance(packed_views, np.ndarray)
        and packed_views.dtype == object
    ):
        for view in packed_views.reshape(-1):
            if isinstance(view, np.ndarray):
                views.append(view.astype(np.float32))

    for key in ("Y", "y", "gt", "labels", "label", "truelabel"):
        if key in data:
            labels = np.asarray(data[key]).reshape(-1)
            break

    if not views:
        packed_data = data.get("data")
        if (
            isinstance(packed_data, np.ndarray)
            and packed_data.dtype == object
        ):
            for view in packed_data.reshape(-1):
                if isinstance(view, np.ndarray):
                    views.append(view.astype(np.float32))

    if not views:
        view_index = 1
        while any(
            f"{prefix}{view_index}" in data
            for prefix in ("view", "V", "X")
        ):
            for prefix in ("view", "V", "X"):
                key = f"{prefix}{view_index}"
                if key in data:
                    views.append(np.asarray(data[key], dtype=np.float32))
                    break
            view_index += 1

    return views, labels


def _load_hdf5_data(
    data: h5py.File,
) -> Tuple[List[np.ndarray], np.ndarray]:
    views: List[np.ndarray] = []
    labels = None

    if "X" in data:
        packed_views = data["X"]
        if packed_views.dtype == h5py.ref_dtype:
            for reference in np.asarray(packed_views).reshape(-1):
                if reference:
                    views.append(
                        np.asarray(data[reference]).T.astype(np.float32)
                    )
        elif isinstance(packed_views, h5py.Dataset):
            views.append(np.asarray(packed_views).T.astype(np.float32))

    for key in ("Y", "y", "gt", "labels", "label"):
        if key in data:
            labels = np.asarray(data[key]).reshape(-1)
            break

    if not views:
        view_index = 1
        while any(
            f"{prefix}{view_index}" in data
            for prefix in ("view", "V", "X")
        ):
            for prefix in ("view", "V", "X"):
                key = f"{prefix}{view_index}"
                if key in data:
                    view = np.asarray(data[key])
                    if view.shape[0] < view.shape[1]:
                        view = view.T
                    views.append(view.astype(np.float32))
                    break
            view_index += 1

    return views, labels


def split_data_by_class(
    views: List[np.ndarray],
    labels: np.ndarray,
    class_list: List[int],
) -> Tuple[List[np.ndarray], np.ndarray]:
    mask = np.isin(labels, class_list)
    return [view[mask] for view in views], labels[mask]


def train_val_test_split(
    views: List[np.ndarray],
    labels: np.ndarray,
    val_split: float = 0.1,
    test_split: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> Tuple[
    List[np.ndarray],
    np.ndarray,
    List[np.ndarray],
    np.ndarray,
    List[np.ndarray],
    np.ndarray,
]:
    """Split every view using the same stratified sample indices."""
    indices = np.arange(len(labels))
    stratify_labels = labels if stratify else None

    if test_split > 0:
        remaining_indices, test_indices = train_test_split(
            indices,
            test_size=test_split,
            random_state=random_state,
            stratify=stratify_labels,
        )
    else:
        remaining_indices = indices
        test_indices = np.empty(0, dtype=np.int64)

    if val_split > 0:
        relative_val_split = val_split / (1.0 - test_split)
        remaining_labels = labels[remaining_indices] if stratify else None
        train_indices, val_indices = train_test_split(
            remaining_indices,
            test_size=relative_val_split,
            random_state=random_state,
            stratify=remaining_labels,
        )
    else:
        train_indices = remaining_indices
        val_indices = np.empty(0, dtype=np.int64)

    return (
        [view[train_indices] for view in views],
        labels[train_indices],
        [view[val_indices] for view in views],
        labels[val_indices],
        [view[test_indices] for view in views],
        labels[test_indices],
    )


def create_continual_learning_tasks(
    labels: np.ndarray,
    n_base_classes: int,
    n_incremental_tasks: int,
) -> Dict[str, Dict[str, List[int]]]:
    """Split ordered class IDs into one Base task and incremental tasks."""
    all_classes = np.unique(labels)
    if n_base_classes <= 0 or n_base_classes >= len(all_classes):
        raise ValueError(
            "n_base_classes must be positive and smaller than the total "
            "number of classes"
        )
    if n_incremental_tasks <= 0:
        raise ValueError("n_incremental_tasks must be positive")

    base_classes = all_classes[:n_base_classes]
    incremental_classes = all_classes[n_base_classes:]
    class_splits = np.array_split(
        incremental_classes,
        n_incremental_tasks,
    )

    tasks: Dict[str, Dict[str, List[int]]] = {
        "base": {"classes": base_classes.tolist()}
    }
    for task_index, task_classes in enumerate(class_splits, start=1):
        tasks[f"task_{task_index}"] = {
            "classes": task_classes.tolist()
        }
    return tasks


def get_dataloader(
    views: List[np.ndarray],
    labels: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_data_on_gpu: bool = False,
    device: str = "cuda",
) -> DataLoader:
    dataset = MultiViewDataset(views, labels)

    if pin_data_on_gpu and device in {"cuda", "mps"}:
        dataset.views = [view.to(device) for view in dataset.views]
        dataset.labels = dataset.labels.to(device)
        pin_memory = False
        workers = 0
    else:
        pin_memory = torch.cuda.is_available()
        workers = int(num_workers)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
    )
