import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def get_file_hash(file_path: Path) -> str:
    """Вычисляет SHA-256 файла по его содержимому."""

    file_hash = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            file_hash.update(chunk)

    return file_hash.hexdigest()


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
                "class_name": class_name,
                "content_hash": get_file_hash(image_path)
            })

    return records


def find_duplicates(records: list[dict[str, str]]) -> dict[str, list[str]]:
    """Возвращает группы путей к файлам с одинаковым содержимым."""

    paths_by_hash: dict[str, list[str]] = defaultdict(list)

    for record in records:
        paths_by_hash[record["content_hash"]].append(record["image_path"])

    return {
        content_hash: paths
        for content_hash, paths in paths_by_hash.items()
        if len(paths) > 1
    }


def report_dataset_duplicates(records: list[dict[str, str]]) -> None:
    """Сообщает о файлах с одинаковым содержимым в исходном датасете."""

    duplicates = find_duplicates(records)

    if not duplicates:
        print("Дубликаты изображений в исходном датасете не найдены.")
        return

    print(f"Найдено групп дубликатов изображений: {len(duplicates)}.")

    for paths in duplicates.values():
        print("  " + ", ".join(paths))


def remove_duplicates(records: list[dict[str, str]]) -> list[dict[str, str]]:
    """Оставляет по одному изображению с каждым уникальным содержимым.

    Изображения-дубликаты удаляются только из списка записей;
    сами файлы на диске не трогаются.
    """

    unique_records: list[dict[str, str]] = []
    seen_hashes: set[str] = set()

    # Записи уже отсортированы по классам и путям, поэтому
    # первым всегда остаётся детерминированный представитель группы.
    for record in records:
        if record["content_hash"] not in seen_hashes:
            seen_hashes.add(record["content_hash"])
            unique_records.append(record)

    return unique_records


def check_split_duplicates(train: pd.DataFrame, validate: pd.DataFrame, test: pd.DataFrame,
                           records: list[dict[str, str]]) -> None:
    """Проверяет повторы изображений внутри выборок и между ними."""

    hash_by_path: dict[str, str] = {
        record["image_path"]: record["content_hash"]
        for record in records
    }
    paths_by_hash: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))

    for split_name, dataframe in (("train", train), ("validate", validate), ("test", test)):
        for image_path in dataframe["image_path"]:
            paths_by_hash[hash_by_path[image_path]][split_name].append(image_path)

    duplicates = {
        content_hash: split_paths
        for content_hash, split_paths in paths_by_hash.items()
        if sum(len(paths) for paths in split_paths.values()) > 1
    }

    if not duplicates:
        print("Дубликаты изображений в выборках не найдены.")
        return

    print(f"Найдено групп дубликатов в выборках: {len(duplicates)}.")

    for split_paths in duplicates.values():
        if len(split_paths) > 1:
            print("  Дубликаты пересекают выборки:")
        else:
            print(f"  Дубликаты внутри выборки {next(iter(split_paths))}:")

        for split_name, paths in split_paths.items():
            print(f"    {split_name}: " + ", ".join(paths))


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
    columns_to_save = ["image_path", "class_index"]
    train[columns_to_save].to_csv(output_dir / "train.csv", index=False)
    validate[columns_to_save].to_csv(output_dir / "validate.csv", index=False)
    test[columns_to_save].to_csv(output_dir / "test.csv", index=False)

    # Сохраняем соответствие названий классов индексам.
    with (output_dir / "classes.json").open("w", encoding="utf-8") as file:
        json.dump(class_to_index, file, indent=4, ensure_ascii=False)


def main():
    input_dir: Path = Path("../data/images")
    output_dir: Path = Path("../data/split")

    # Сканируем датасет.
    records: list[dict[str, str]] = scan_dataset(input_dir)
    report_dataset_duplicates(records)

    # Удаляем дубликаты из выборки, оставляя файлы на диске нетронутыми.
    unique_records: list[dict[str, str]] = remove_duplicates(records)
    print(f"Удалено дубликатов изображений: {len(records) - len(unique_records)}.")
    records = unique_records

    # Разделяем данные на три выборки.
    train, validate, test, class_to_index = split_dataset(records)
    check_split_duplicates(train, validate, test, records)

    # Сохраняем результаты.
    save_results(train, validate, test, class_to_index, output_dir)


if __name__ == "__main__":
    main()
