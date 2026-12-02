"""
可视化工具
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import Dict, List
import os


def plot_training_history(history: Dict, save_path: str = None):
    """
    绘制训练历史曲线

    Args:
        history: 训练历史字典，包含loss和accuracy
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss曲线
    axes[0].plot(history["train_loss"], label="Train Loss")
    if "val_loss" in history and len(history["val_loss"]) > 0:
        axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy曲线
    axes[1].plot(history["train_acc"], label="Train Acc")
    if "val_acc" in history and len(history["val_acc"]) > 0:
        axes[1].plot(history["val_acc"], label="Val Acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"训练曲线已保存到: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_accuracy_matrix(task_accuracies: Dict[str, List[float]], save_path: str = None):
    """
    绘制准确率矩阵（每个任务在不同阶段的准确率）

    Args:
        task_accuracies: {task_name: [acc_after_task1, acc_after_task2, ...]}
        save_path: 保存路径
    """
    # 准备数据
    task_names = list(task_accuracies.keys())
    n_tasks = len(task_names)

    # 创建矩阵
    acc_matrix = np.zeros((n_tasks, n_tasks))
    for i, task_name in enumerate(task_names):
        acc_list = task_accuracies[task_name]
        for j, acc in enumerate(acc_list):
            if j < n_tasks:
                acc_matrix[i, j] = acc

    # 绘制热图
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        acc_matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        xticklabels=[f"After {t}" for t in task_names],
        yticklabels=task_names,
        cbar_kws={"label": "Accuracy"},
    )

    plt.xlabel("Training Stage")
    plt.ylabel("Evaluated Task")
    plt.title("Accuracy Matrix - Continual Learning Performance")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"准确率矩阵已保存到: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_forgetting_curve(task_accuracies: Dict[str, List[float]], save_path: str = None):
    """
    绘制遗忘曲线

    Args:
        task_accuracies: {task_name: [acc_after_task1, acc_after_task2, ...]}
        save_path: 保存路径
    """
    plt.figure(figsize=(10, 6))

    for task_name, acc_list in task_accuracies.items():
        if len(acc_list) > 1:
            # 计算相对于最大准确率的变化
            max_acc = max(acc_list[:-1])
            relative_acc = [(acc - max_acc) for acc in acc_list]
            plt.plot(range(len(relative_acc)), relative_acc, marker="o", label=task_name)

    plt.axhline(y=0, color="r", linestyle="--", alpha=0.5)
    plt.xlabel("Task Stage")
    plt.ylabel("Accuracy Change from Peak")
    plt.title("Forgetting Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"遗忘曲线已保存到: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_view_importance(
    importance_scores: np.ndarray,
    class_names: List[str] = None,
    view_names: List[str] = None,
    save_path: str = None,
):
    """
    绘制视图重要性热图

    Args:
        importance_scores: 视图重要性分数，shape为 (n_classes, n_views)
        class_names: 类别名称列表
        view_names: 视图名称列表
        save_path: 保存路径
    """
    n_classes, n_views = importance_scores.shape

    if class_names is None:
        class_names = [f"Class {i}" for i in range(n_classes)]

    if view_names is None:
        view_names = [f"View {i+1}" for i in range(n_views)]

    plt.figure(figsize=(max(8, n_views * 0.5), max(6, n_classes * 0.3)))
    sns.heatmap(
        importance_scores,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        xticklabels=view_names,
        yticklabels=class_names,
        cbar_kws={"label": "Importance Score"},
    )

    plt.xlabel("View")
    plt.ylabel("Class")
    plt.title("View Importance Scores per Class")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"视图重要性热图已保存到: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_metrics_comparison(metrics_dict: Dict[str, float], save_path: str = None):
    """
    绘制指标对比柱状图

    Args:
        metrics_dict: 指标字典，如 {'Average Accuracy': 0.85, 'Forgetting': 0.05, ...}
        save_path: 保存路径
    """
    metrics = list(metrics_dict.keys())
    values = list(metrics_dict.values())

    plt.figure(figsize=(10, 6))
    bars = plt.bar(metrics, values, color=["#3498db", "#e74c3c", "#2ecc71", "#f39c12"])

    # 在柱子上添加数值
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0, height, f"{height:.4f}", ha="center", va="bottom"
        )

    plt.ylabel("Score")
    plt.title("Continual Learning Metrics Summary")
    plt.xticks(rotation=45, ha="right")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"指标对比图已保存到: {save_path}")
    else:
        plt.show()

    plt.close()


def visualize_results(
    results_dir: str,
    task_accuracies: Dict[str, List[float]],
    metrics_summary: Dict[str, float] = None,
):
    """
    生成所有可视化结果

    Args:
        results_dir: 结果保存目录
        task_accuracies: 任务准确率字典
        metrics_summary: 指标摘要
    """
    os.makedirs(results_dir, exist_ok=True)

    # 准确率矩阵
    plot_accuracy_matrix(
        task_accuracies, save_path=os.path.join(results_dir, "accuracy_matrix.png")
    )

    # 遗忘曲线
    plot_forgetting_curve(
        task_accuracies, save_path=os.path.join(results_dir, "forgetting_curve.png")
    )

    # 指标对比
    if metrics_summary:
        metrics_to_plot = {
            "Average Accuracy": metrics_summary.get("average_accuracy", 0),
            "Forgetting": metrics_summary.get("forgetting", 0),
            "Backward Transfer": metrics_summary.get("backward_transfer", 0),
        }
        plot_metrics_comparison(
            metrics_to_plot, save_path=os.path.join(results_dir, "metrics_comparison.png")
        )

    print(f"\n所有可视化结果已保存到: {results_dir}")
