from pathlib import Path
from typing import Callable

import pandas as pd
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.io import read_image, ImageReadMode


class ImageDataset(Dataset):
    """Dataset для загрузки изображений из CSV-файла."""

    def __init__(self, csv_path: Path, images_dir: Path, transform: Callable[[Tensor], Tensor]) -> None:
        self.images_dir: Path = images_dir
        self.transform: Callable[[Tensor], Tensor] = transform

        dataframe: pd.DataFrame = pd.read_csv(csv_path)

        self.image_paths: list[str] = (dataframe["image_path"].tolist())
        self.labels: list[int] = (dataframe["class_index"].tolist())

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        image_path: Path = self.images_dir / self.image_paths[index]

        image: Tensor = read_image(str(image_path), mode=ImageReadMode.RGB)
        image = self.transform(image)

        label: int = self.labels[index]

        return image, label
