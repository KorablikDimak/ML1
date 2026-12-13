import json
import random
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def scan_dataset(images_dir: Path) -> list[dict[str, str]]:
    """Сканирует датасет и собирает информацию об изображениях."""

    records: list[dict[str, str]] = []

    # Получаем отсортированный список классов.
    classes: list[str] = sorted(
        directory.name
        for directory in images_dir.iterdir()
        if directory.is_dir()
    )

    # Обходим изображения каждого класса.
    for class_name in classes:
        class_dir: Path = images_dir / class_name

        for image_path in sorted(class_dir.rglob("*.jpg")):
            records.append({
                "image_path": image_path.relative_to(images_dir).as_posix(),
                "class_name": class_name
            })

    return records


def split_dataset(records) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Разделяет датасет на обучающую, валидационную и тестовую выборки."""

    dataframe: pd.DataFrame = pd.DataFrame(records)

    # Создаём соответствие названий классов числовым индексам.
    classes: set[str] = set(dataframe["class_name"])

    class_to_index: dict[str, int] = {
        class_name: index
        for index, class_name in enumerate(classes)
    }

    dataframe["class_index"] = (dataframe["class_name"].map(class_to_index))
    dataframe = dataframe.drop(columns="class_name")

    # Выделяем 15% данных для тестовой выборки.
    train_validate, test = train_test_split(
        dataframe,
        test_size=0.15,
        random_state=random.randint(0, 2 ** 32 - 1),
        stratify=dataframe["class_index"]
    )

    # Из оставшихся данных выделяем 15% исходного датасета для валидационной выборки.
    train, validate = train_test_split(
        train_validate,
        test_size=0.15 / 0.85,
        random_state=random.randint(0, 2 ** 32 - 1),
        stratify=train_validate["class_index"]
    )

    return train, validate, test, class_to_index


def save_results(train: pd.DataFrame, validate: pd.DataFrame, test: pd.DataFrame,
                 class_to_index: dict[str, int], output_dir: Path) -> None:
    """Сохраняет выборки, соответствие классов и статистику."""

    output_dir.mkdir(parents=True, exist_ok=True)

    # Сохраняем каждую выборку в отдельный CSV-файл.
    train.to_csv(output_dir / "train.csv", index=False)
    validate.to_csv(output_dir / "validate.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)

    # Сохраняем соответствие названий классов индексам.
    with (output_dir / "classes.json").open("w", encoding="utf-8") as file:
        json.dump(class_to_index, file, indent=4, ensure_ascii=False)


def main():
    input_dir: Path = Path("../data/images")
    output_dir: Path = Path("../data/split")

    # Сканируем датасет.
    records: list[dict[str, str]] = scan_dataset(input_dir)

    # Разделяем данные на три выборки.
    train, validate, test, class_to_index = split_dataset(records)

    # Сохраняем результаты.
    save_results(train, validate, test, class_to_index, output_dir)


if __name__ == "__main__":
    main()
