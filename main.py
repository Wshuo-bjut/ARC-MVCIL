"""Train and evaluate ARC-MVCIL on YaleB."""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from models.networks import MultiViewModel
from trainers.incremental import IncrementalTrainer
from trainers.pretrain import PreTrainer
from utils.data_loader import (
    create_continual_learning_tasks,
    get_dataloader,
    load_mat_data,
    split_data_by_class,
    train_val_test_split,
)
from utils.logger import logger, setup_logger
from utils.metrics import MetricsTracker, compute_accuracy


PROJECT_ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path):
    path = Path(config_path).expanduser()
    if not path.is_file():
        path = PROJECT_ROOT / path
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle), str(path.resolve())


def project_path(value):
    path = Path(value)
    return str(path if path.is_absolute() else PROJECT_ROOT / path)


def get_device(value):
    if value in {"auto", "cuda"}:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value == "mps":
        return (
            "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
        )
    return "cpu"


def normalize_inference_head(value: str) -> str:
    head = str(value or "ncm").strip().lower()
    aliases = {
        "fc": "classifier",
        "linear": "classifier",
        "softmax": "classifier",
        "nearest_mean": "ncm",
        "nearest_class_mean": "ncm",
    }
    head = aliases.get(head, head)
    if head not in {"classifier", "ncm"}:
        raise ValueError(
            f"Unknown eval.inference_head={value!r}. "
            "Use 'classifier' or 'ncm'."
        )
    return head


def evaluate_class_il(
    model,
    data_loader,
    *,
    device,
    classes,
    class_prototypes,
    inference_head: str,
    report_auxiliary_ncm: bool = False,
):
    head = normalize_inference_head(inference_head)
    if (head == "ncm" or report_auxiliary_ncm) and class_prototypes is None:
        raise ValueError("NCM evaluation requires prototypes for every seen class.")
    primary = compute_accuracy(
        model,
        data_loader,
        device=device,
        classes=classes,
        use_class_mask=False,
        class_prototypes=class_prototypes,
        use_ncm=(head == "ncm"),
    )

    auxiliary_ncm = None
    if report_auxiliary_ncm and head != "ncm":
        auxiliary_ncm = compute_accuracy(
            model,
            data_loader,
            device=device,
            classes=classes,
            use_class_mask=False,
            class_prototypes=class_prototypes,
            use_ncm=True,
        )

    return primary, auxiliary_ncm


def main():
    parser = argparse.ArgumentParser(description="ARC-MVCIL on YaleB")
    parser.add_argument("--config", default="configs/config_YaleB.yaml")
    args = parser.parse_args()
    config, config_path = load_config(args.config)
    eval_cfg = config.setdefault("eval", {})
    inference_head = normalize_inference_head(eval_cfg.get("inference_head", "ncm"))
    report_auxiliary_ncm = bool(eval_cfg.get("report_auxiliary_ncm", True))

    dataset_name = Path(config["data"]["dataset_name"]).stem
    setup_logger(
        log_dir=project_path(config["logging"]["log_dir"]),
        dataset_name=dataset_name,
        level=config["logging"]["level"],
        console_level=config["logging"]["console_level"],
    )
    set_seed(config["train"]["seed"])
    device = get_device(config["train"]["device"])

    data_file = Path(project_path(config["data"]["data_dir"])) / config["data"]["dataset_name"]
    views, labels = load_mat_data(str(data_file), normalize=True)
    train_views, train_labels, val_views, val_labels, test_views, test_labels = (
        train_val_test_split(
            views,
            labels,
            val_split=0.1,
            test_split=0.2,
            random_state=config["train"]["seed"],
            stratify=True,
        )
    )
    logger.info(
        "Data split: train=%d, validation=%d, test=%d",
        len(train_labels),
        len(val_labels),
        len(test_labels),
    )
    tasks = create_continual_learning_tasks(
        labels,
        n_base_classes=config["data"]["n_base_classes"],
        n_incremental_tasks=config["data"]["n_incremental_tasks"],
    )
    model_options = dict(config["model"])
    default_rank = model_options.pop("reconstructor_rank", 4)
    model = MultiViewModel(
        view_input_dims=[view.shape[1] for view in views],
        n_classes=config["data"]["n_base_classes"],
        **model_options,
    )
    val_loaders = {}
    test_loaders = {}
    val_metrics = MetricsTracker()
    test_metrics = MetricsTracker()
    base_classes = tasks["base"]["classes"]
    base_train_views, base_train_labels = split_data_by_class(
        train_views, train_labels, base_classes
    )
    base_val_views, base_val_labels = split_data_by_class(val_views, val_labels, base_classes)
    base_test_views, base_test_labels = split_data_by_class(test_views, test_labels, base_classes)
    label_mapping = {label: index for index, label in enumerate(base_classes)}
    base_train_labels = np.array([label_mapping[label] for label in base_train_labels])
    base_val_labels = np.array([label_mapping[label] for label in base_val_labels])
    base_test_labels = np.array([label_mapping[label] for label in base_test_labels])

    loader_options = {
        "batch_size": config["data"]["batch_size"],
        "num_workers": config["data"]["num_workers"],
        "pin_data_on_gpu": config["train"].get("pin_data_on_gpu", False),
        "device": device,
    }
    base_train_loader = get_dataloader(
        base_train_views, base_train_labels, shuffle=True, **loader_options
    )
    if len(base_val_labels):
        val_loaders["base"] = get_dataloader(
            base_val_views, base_val_labels, shuffle=False, **loader_options
        )
    if len(base_test_labels):
        test_loaders["base"] = get_dataloader(
            base_test_views, base_test_labels, shuffle=False, **loader_options
        )

    logger.info("BASE-TASK PRETRAINING")
    pretrainer = PreTrainer(model, device=device)
    pretrain_cfg = config["pretrain"]
    pretrained = project_path(pretrain_cfg.get("pretrain_path") or "")
    if pretrain_cfg.get("load_pretrain", False) and Path(pretrained).is_file():
        pretrainer.load_checkpoint(pretrained)
    else:
        pretrain_dir = project_path(pretrain_cfg["save_dir"])
        pretrainer.train(
            train_loader=base_train_loader,
            val_loader=val_loaders.get("base"),
            n_epochs=pretrain_cfg["n_epochs"],
            lr=pretrain_cfg["lr"],
            save_dir=pretrain_dir,
        )
        pretrainer.load_checkpoint(str(Path(pretrain_dir) / "complete_pretrain_model.pth"))

    incremental_options = dict(config["incremental"])
    for key in ("n_epochs", "lr", "save_dir"):
        incremental_options.pop(key)
    train_options = dict(loader_options)
    train_options["batch_size"] = int(
        incremental_options.pop("batch_size", loader_options["batch_size"])
    )
    incremental_options["optimizer_name"] = incremental_options.pop("optimizer", "sgd")
    incremental_options["incremental_weight_decay"] = incremental_options.pop("weight_decay", 5e-4)
    incremental_options.setdefault("reconstructor_rank", default_rank)
    trainer = IncrementalTrainer(
        model,
        device=device,
        pin_data_on_gpu=loader_options["pin_data_on_gpu"],
        total_incremental_tasks=config["data"]["n_incremental_tasks"],
        **incremental_options,
    )
    trainer.class_prototypes.update(
        trainer.compute_class_prototypes(base_train_loader, base_classes)
    )
    trainer.main_views_per_class.update(
        trainer.select_main_views(base_classes, trainer.top_k_views)
    )
    trainer.store_to_memory_buffer(base_train_loader, base_classes)
    trainer.train_view_reconstructors(
        base_classes,
        n_epochs=trainer.reconstructor_epochs,
        lr=trainer.reconstructor_lr,
    )

    def evaluate_split(stage_name, loaders, metrics, prototypes):
        stage_accuracies = {}
        stage_totals = {}
        for task_name, loader in loaders.items():
            accuracy, _ = evaluate_class_il(
                model,
                loader,
                device=device,
                classes=tasks[task_name]["classes"],
                class_prototypes=prototypes,
                inference_head=inference_head,
                report_auxiliary_ncm=report_auxiliary_ncm,
            )
            metrics.update(task_name, accuracy)
            stage_accuracies[task_name] = accuracy
            stage_totals[task_name] = len(loader.dataset)
        metrics.update_stage(
            stage_name=stage_name,
            task_accs=stage_accuracies,
            task_totals=stage_totals,
        )

    def evaluate_stage(stage_name, seen_classes):
        prototypes = [
            torch.stack([trainer.class_prototypes[class_id][view] for class_id in seen_classes])
            for view in range(model.n_views)
        ]
        evaluate_split(stage_name, val_loaders, val_metrics, prototypes)
        evaluate_split(stage_name, test_loaders, test_metrics, prototypes)

    evaluate_stage("base", base_classes)
    seen_classes = base_classes.copy()
    for task_id in range(1, config["data"]["n_incremental_tasks"] + 1):
        task_name = f"task_{task_id}"
        new_classes = tasks[task_name]["classes"]
        task_views, task_labels = split_data_by_class(train_views, train_labels, new_classes)
        task_val_views, task_val_labels = split_data_by_class(val_views, val_labels, new_classes)
        task_test_views, task_test_labels = split_data_by_class(
            test_views, test_labels, new_classes
        )
        train_loader = get_dataloader(task_views, task_labels, shuffle=True, **train_options)
        if len(task_val_labels):
            val_loaders[task_name] = get_dataloader(
                task_val_views, task_val_labels, shuffle=False, **loader_options
            )
        if len(task_test_labels):
            test_loaders[task_name] = get_dataloader(
                task_test_views, task_test_labels, shuffle=False, **loader_options
            )
        trainer.train_incremental_task(
            train_loader=train_loader,
            new_classes=new_classes,
            old_classes=seen_classes,
            n_epochs=config["incremental"]["n_epochs"],
            lr=config["incremental"]["lr"],
            save_dir=project_path(config["incremental"]["save_dir"]),
            task_id=task_id,
        )
        seen_classes.extend(new_classes)
        evaluate_stage(task_name, seen_classes)

    validation = val_metrics.get_summary()
    summary = test_metrics.get_summary()
    for key in ("Last", "Avg", "Last_MeanTask", "Avg_MeanTask", "forgetting", "backward_transfer"):
        logger.info("%s: %.4f", key, summary.get(key, 0.0))
    if not eval_cfg.get("save_results", True):
        return
    results = dict(summary)
    results.update(
        {
            "evaluation_protocol": "class-il",
            "primary_inference_head": inference_head,
            "auxiliary_ncm_reported_in_log": False,
            "evaluation_split_role": "final_test",
            "protocol_description": (
                f"Class-IL over all seen classes with the {inference_head} head, "
                "without task identity or a class mask."
            ),
            "validation": validation,
            "metrics_description": (
                "Last is the final-stage overall test accuracy. "
                "Avg is the mean of stage-wise overall test accuracies."
            ),
            "data_split": "Train: 70.0%, Val: 10.0%, Test: 20.0%",
            "config_path": config_path,
            "config": config,
            "key_hyperparameters": {
                "model": config["model"],
                "incremental": config["incremental"],
                "pretrain": pretrain_cfg,
                "train": config["train"],
                "eval": {
                    "inference_head": inference_head,
                    "report_auxiliary_ncm": report_auxiliary_ncm,
                },
            },
        }
    )
    results_dir = Path(project_path(eval_cfg.get("results_dir", "./results")))
    results_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{dataset_name}_FINAL_TEST_CLASS_IL_{inference_head.upper()}_{datetime.now():%Y%m%d_%H%M%S}.json"
    results_path = results_dir / filename
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    logger.info("Saved final test results to: %s", results_path)


if __name__ == "__main__":
    main()
