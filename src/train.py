from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import Tensor, nn
from torch.nn import CrossEntropyLoss
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights
from torchvision.transforms import v2

from ImageDataset import ImageDataset
from ModelEMA import ModelEMA
from ResNet50 import ResNet50
from error_matrix import make_error_matrix, save_error_matrix

# Пути к данным и результатам

PROJECT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_DIR / "data"
IMAGES_DIR: Path = DATA_DIR / "images"
SPLIT_DIR: Path = DATA_DIR / "split"
CHECKPOINT_DIR: Path = PROJECT_DIR / "checkpoints"

# Параметры обучения

SEED: int = random.randint(0, 2 ** 32 - 1)
BATCH_SIZE: int = 64
NUM_EPOCHS: int = 20
NUM_WORKERS: int = 0 if os.name == "nt" else 4

LEARNING_RATE: float | int = 1e-4
WEIGHT_DECAY: float | int = 1e-5
EMA_DECAY: float | int = 0.99

DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Преобразование изображения со случайными аугментациями
transform_train = v2.Compose([
    v2.RandomResizedCrop(224),
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Детерменированное преобразование изображения
transform_evaluate = v2.Compose([
    v2.Resize(256),
    v2.CenterCrop(224),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def load_class_mapping() -> dict[str, int]:
    """Загрузка классов"""

    classes_path: Path = SPLIT_DIR / "classes.json"

    with classes_path.open(encoding="utf-8") as file:
        class_to_index: dict[str, int] = json.load(file)

    return class_to_index


def create_dataloaders() -> tuple[DataLoader, DataLoader, DataLoader, dict[str, int]]:
    """Загрузка датасета"""

    class_to_index: dict[str, int] = load_class_mapping()

    train_dataset: ImageDataset = ImageDataset(
        SPLIT_DIR / "train.csv",
        IMAGES_DIR,
        transform_train
    )

    val_dataset: ImageDataset = ImageDataset(
        SPLIT_DIR / "validate.csv",
        IMAGES_DIR,
        transform_evaluate
    )

    test_dataset: ImageDataset = ImageDataset(
        SPLIT_DIR / "test.csv",
        IMAGES_DIR,
        transform_evaluate
    )

    loader_options: dict[str, Any] = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": DEVICE.type == "cuda"
    }

    train_loader: DataLoader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_options
    )

    val_loader: DataLoader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_options
    )

    test_loader: DataLoader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_options
    )

    return train_loader, val_loader, test_loader, class_to_index


# Создание модели

def create_model(pretrained: bool) -> ResNet50:
    model: ResNet50 = ResNet50()

    if pretrained:
        pretrained_state_dict: dict[str, Tensor] = ResNet50_Weights.DEFAULT.get_state_dict(progress=True,
                                                                                           check_hash=True)
        model.load_state_dict(pretrained_state_dict)

    in_features: int = model.fc.in_features
    model.fc = nn.Linear(in_features, 120)

    return model.to(DEVICE)


def train_one_epoch(
        model: nn.Module,
        dataloader: DataLoader,
        criterion: nn.Module,
        optimizer: Optimizer,
        ema: ModelEMA | None = None
) -> tuple[float, float]:
    """Обучение одной эпохи"""

    model.train()

    total_loss: float | int = 0.0
    predictions: list[int] = []
    all_labels: list[int] = []

    for images, labels in dataloader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        # Обновляем EMA после шага оптимизатора.
        if ema is not None:
            ema.update(model)

        total_loss += loss.item() * images.size(0)

        batch_predictions = outputs.argmax(dim=1)

        predictions.extend(batch_predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    average_loss: float | int = total_loss / len(dataloader.dataset)  # type: ignore[bad-argument-type]
    accuracy: float | int = accuracy_score(all_labels, predictions)

    return average_loss, accuracy


@torch.no_grad()
def evaluate(
        model: nn.Module,
        dataloader: DataLoader,
        criterion: nn.Module
) -> tuple[dict[str, float | int], list[int], list[int]]:
    """Оценка модели"""

    model.eval()

    total_loss: float = 0.0
    predictions: list[int] = []
    all_labels: list[int] = []

    for images, labels in dataloader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)

        batch_predictions = outputs.argmax(dim=1)

        predictions.extend(batch_predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    metrics: dict[str, float | int] = {
        "loss": total_loss / len(dataloader.dataset),  # type: ignore[bad-argument-type]
        "accuracy": accuracy_score(all_labels, predictions),
        "precision": precision_score(
            all_labels,
            predictions,
            average="macro",
            zero_division=0
        ),
        "recall": recall_score(
            all_labels,
            predictions,
            average="macro",
            zero_division=0
        ),
        "f1": f1_score(
            all_labels,
            predictions,
            average="macro",
            zero_division=0
        )
    }

    return metrics, all_labels, predictions


def run_experiment(experiment_name: str, pretrained: bool, use_ema: bool = False) -> None:
    """Запуск эксперимента"""

    set_seed()

    experiment_dir: Path = CHECKPOINT_DIR / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, class_to_index = create_dataloaders()

    model: ResNet50 = create_model(pretrained)
    criterion: CrossEntropyLoss = nn.CrossEntropyLoss()
    optimizer: Adam = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

    ema: ModelEMA | None = ModelEMA(model, decay=EMA_DECAY) if use_ema else None

    best_val_loss: float | int = float("inf")
    history: list[dict[str, float | int]] = []

    print(f"\nЭксперимент: {experiment_name}")
    print(f"Устройство: {DEVICE}")
    print(f"Предобученные веса: {pretrained}")

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, ema)

        # Для EMA-эксперимента оцениваем усреднённые веса.
        original_weights: dict[str, Tensor] | None = None

        if ema is not None:
            original_weights = ema.apply(model)

        try:
            validate_metrics, _, _ = evaluate(model, val_loader, criterion)

            if validate_metrics["loss"] < best_val_loss:
                best_val_loss = validate_metrics["loss"]

                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "validate_metrics": validate_metrics,
                        "class_to_index": class_to_index,
                        "pretrained": pretrained,
                        "use_ema": use_ema,
                    },
                    experiment_dir / "best_model.pth"
                )

        finally:
            # Возвращаем обычные веса, чтобы продолжить обучение
            # исходной модели, а не EMA-копии.
            if ema is not None and original_weights is not None:
                ema.restore(model, original_weights)

        scheduler.step(validate_metrics["loss"])

        current_lr: float | int = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validate_loss": validate_metrics["loss"],
            "validate_accuracy": validate_metrics["accuracy"],
            "validate_precision": validate_metrics["precision"],
            "validate_recall": validate_metrics["recall"],
            "validate_f1": validate_metrics["f1"],
            "learning_rate": current_lr
        })

        print(
            f"Эпоха {epoch:02d}/{NUM_EPOCHS} | "
            f"Обучение loss: {train_loss:.4f} | "
            f"Обучение accuracy: {train_accuracy:.4f} | "
            f"Проверка loss: {validate_metrics['loss']:.4f} | "
            f"Проверка accuracy: {validate_metrics['accuracy']:.4f} | "
            f"Проверка precision: {validate_metrics['precision']:.4f} | "
            f"Проверка recall: {validate_metrics['recall']:.4f} | "
            f"Проверка f1: {validate_metrics['f1']:.4f}"
        )

    # Сохраняем историю обучения.
    pd.DataFrame(history).to_csv(experiment_dir / "history.csv", index=False)

    # Загружаем лучшую модель и оцениваем на test.
    checkpoint = torch.load(experiment_dir / "best_model.pth", map_location=DEVICE, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics, test_labels, test_predictions = evaluate(model, test_loader, criterion)

    with (experiment_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(test_metrics, file, indent=4, ensure_ascii=False)

    print("\nРезультаты на тестовой выборке:")
    print(f"loss:      {test_metrics['loss']:.4f}")
    print(f"accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"precision: {test_metrics['precision']:.4f}")
    print(f"recall:    {test_metrics['recall']:.4f}")
    print(f"f1:        {test_metrics['f1']:.4f}")

    error_matrix: np.ndarray = make_error_matrix(test_labels, test_predictions, len(class_to_index))
    class_names: list[str] = [
        class_name for class_name, _ in sorted(class_to_index.items(), key=lambda item: item[1])
    ]
    save_error_matrix(error_matrix, class_names, experiment_dir / "error_matrix.png")
