from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


def make_error_matrix(
        true_labels: Sequence[int],
        predicted_labels: Sequence[int],
        num_classes: int
) -> np.ndarray:
    """Строит матрицу ошибок в процентах по истинным классам."""

    if num_classes <= 0:
        raise ValueError("num_classes должен быть положительным числом")

    true_values: np.ndarray = np.asarray(true_labels, dtype=np.int64)
    predicted_values: np.ndarray = np.asarray(predicted_labels, dtype=np.int64)

    if true_values.ndim != 1 or predicted_values.ndim != 1:
        raise ValueError("Метки должны быть одномерными последовательностями")
    if true_values.size != predicted_values.size:
        raise ValueError("Число истинных и предсказанных меток должно совпадать")
    if np.any((true_values < 0) | (true_values >= num_classes)):
        raise ValueError("Истинные метки должны входить в диапазон классов")
    if np.any((predicted_values < 0) | (predicted_values >= num_classes)):
        raise ValueError("Предсказанные метки должны входить в диапазон классов")

    counts: np.ndarray = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(counts, (true_values, predicted_values), 1)

    row_totals: np.ndarray = counts.sum(axis=1, keepdims=True)
    return np.divide(
        counts * 100.0,
        row_totals,
        out=np.zeros_like(counts, dtype=np.float64),
        where=row_totals != 0
    )


def save_error_matrix(matrix: np.ndarray, class_names: Sequence[str], output_path: str | Path) -> None:
    """Сохраняет матрицу ошибок в PNG с красно-зелёной шкалой."""

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Матрица ошибок должна быть квадратной")
    if len(class_names) != matrix.shape[0]:
        raise ValueError("Число названий классов должно совпадать с размером матрицы")

    color_map: LinearSegmentedColormap = LinearSegmentedColormap.from_list(
        "error_matrix_red_green",
        ["red", "green"]
    )
    figure, axis = plt.subplots(figsize=(18, 16))
    image = axis.imshow(matrix, cmap=color_map, vmin=0, vmax=100, interpolation="nearest")
    figure.colorbar(image, ax=axis, label="Предсказания, %")
    axis.set(
        xlabel="Предсказанный класс",
        ylabel="Истинный класс",
        title="Матрица ошибок"
    )
    axis.set_xticks(np.arange(len(class_names)), labels=class_names, rotation=90, fontsize=5)
    axis.set_yticks(np.arange(len(class_names)), labels=class_names, fontsize=5)
    figure.tight_layout()

    output_file: Path = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=200)
    plt.close(figure)