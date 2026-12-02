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


def main():
    parser = argparse.ArgumentParser(description="ARC-MVCIL on YaleB")
    parser.add_argument("--config", default="configs/config_YaleB.yaml")
    args = parser.parse_args()
    config, config_path = load_config(args.config)

    dataset_name = Path(config["data"]["dataset_name"]).stem
    setup_logger(
        log_dir=project_path(config["logging"]["log_dir"]),
        dataset_name=dataset_name,
        level=config["logging"]["level"],
        console_level=config["logging"]["console_level"],
    )
    logger.info("ARC-MVCIL: classifier-based Class-IL evaluation")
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
    model = MultiViewModel(
        view_input_dims=[view.shape[1] for view in views],
        n_classes=config["data"]["n_base_classes"],
        **config["model"],
    )
    test_loaders = {}
    metrics = MetricsTracker()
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
        "device": device,
    }
    base_train_loader = get_dataloader(
        base_train_views, base_train_labels, shuffle=True, **loader_options
    )
    base_val_loader = get_dataloader(
        base_val_views, base_val_labels, shuffle=False, **loader_options
    )
    test_loaders["base"] = get_dataloader(
        base_test_views, base_test_labels, shuffle=False, **loader_options
    )

    logger.info("BASE-TASK PRETRAINING")
    pretrainer = PreTrainer(model, device=device)
    pretrain_dir = project_path(config["pretrain"]["save_dir"])
    pretrainer.train(
        train_loader=base_train_loader,
        val_loader=base_val_loader,
        n_epochs=config["pretrain"]["n_epochs"],
        lr=config["pretrain"]["lr"],
        save_dir=pretrain_dir,
    )
    pretrainer.load_checkpoint(str(Path(pretrain_dir) / "complete_pretrain_model.pth"))

    incremental_options = dict(config["incremental"])
    for key in ("n_epochs", "lr", "save_dir"):
        incremental_options.pop(key)
    incremental_options["incremental_weight_decay"] = incremental_options.pop("weight_decay")
    trainer = IncrementalTrainer(
        model,
        device=device,
        total_incremental_tasks=config["data"]["n_incremental_tasks"],
        **incremental_options,
    )
    trainer.class_prototypes.update(
        trainer.compute_class_prototypes(base_train_loader, base_classes)
    )
    trainer.main_views_per_class.update(
        trainer.select_main_views(base_classes, config["incremental"]["top_k_views"])
    )
    trainer.store_to_memory_buffer(base_train_loader, base_classes)
    trainer.train_view_reconstructors(
        base_classes,
        n_epochs=config["incremental"]["reconstructor_epochs"],
        lr=config["incremental"]["reconstructor_lr"],
    )

    def evaluate_stage(stage_name, seen_classes):
        prototypes = [
            torch.stack([trainer.class_prototypes[class_id][view] for class_id in seen_classes])
            for view in range(model.n_views)
        ]
        stage_accuracies = {}
        stage_totals = {}
        for task_name, loader in test_loaders.items():
            accuracy = compute_accuracy(
                model,
                loader,
                device=device,
                classes=tasks[task_name]["classes"],
                class_prototypes=prototypes,
            )
            metrics.update(task_name, accuracy)
            stage_accuracies[task_name] = accuracy
            stage_totals[task_name] = len(loader.dataset)
            logger.info("%s test accuracy on %s: %.4f", stage_name, task_name, accuracy)
        metrics.update_stage(
            stage_name=stage_name,
            task_accs=stage_accuracies,
            task_totals=stage_totals,
        )

    evaluate_stage("base", base_classes)
    seen_classes = base_classes.copy()
    for task_id in range(1, config["data"]["n_incremental_tasks"] + 1):
        task_name = f"task_{task_id}"
        new_classes = tasks[task_name]["classes"]
        task_views, task_labels = split_data_by_class(train_views, train_labels, new_classes)
        task_test_views, task_test_labels = split_data_by_class(
            test_views, test_labels, new_classes
        )
        train_loader = get_dataloader(task_views, task_labels, shuffle=True, **loader_options)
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

    summary = metrics.get_summary()
    for key in ("Last", "Avg", "Last_MeanTask", "Avg_MeanTask", "forgetting", "backward_transfer"):
        logger.info("%s: %.4f", key, summary.get(key, 0.0))
    results = dict(summary)
    results.update(
        {
            "evaluation_protocol": "class-il",
            "primary_inference_head": "classifier",
            "evaluation_split_role": "final_test",
            "protocol_description": "Predict over every seen class without task identity or a class mask; class prototypes guide view fusion and replay.",
            "metrics_description": "Last is the final-stage overall test accuracy; Avg is the mean of stage-wise overall test accuracies.",
            "data_split": "Train: 70.0%, Val: 10.0%, Test: 20.0%",
            "config_path": config_path,
            "config": config,
        }
    )
    results_dir = Path(project_path(config["eval"]["results_dir"]))
    results_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{dataset_name}_FINAL_TEST_CLASS_IL_CLASSIFIER_{datetime.now():%Y%m%d_%H%M%S}.json"
    results_path = results_dir / filename
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    logger.info("Saved final test results to: %s", results_path)


if __name__ == "__main__":
    main()
