from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms import v2

from src.ResNet50 import ResNet50

PROJECT_DIR: Path = Path(__file__).resolve().parent.parent
IMAGES_DIR: Path = PROJECT_DIR / "data" / "images"
CHECKPOINTS_DIR: Path = PROJECT_DIR / "checkpoints"
EXAMPLES_DIR: Path = PROJECT_DIR / "examples"
MAX_EXAMPLES_PER_CATEGORY: int = 10
IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform_evaluate = v2.Compose([
    v2.Resize(256),
    v2.CenterCrop(224),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def get_image_paths() -> list[Path]:
    image_paths: list[Path] = sorted(
        path
        for path in IMAGES_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    random.shuffle(image_paths)
    return image_paths


def load_model(checkpoint_path: Path) -> tuple[ResNet50, dict[str, int]]:
    checkpoint: dict = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    class_to_index: dict[str, int] = checkpoint["class_to_index"]

    model: ResNet50 = ResNet50(num_classes=len(class_to_index))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, class_to_index


def load_font(image_width: int, lines: list[str]) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    padding: int = 12
    image_for_measurement: Image.Image = Image.new("RGB", (1, 1))
    draw: ImageDraw.ImageDraw = ImageDraw.Draw(image_for_measurement)
    font_size: int = max(10, min(32, image_width // 30))

    while font_size >= 10:
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
        for font_name in ("arial.ttf", "DejaVuSans.ttf"):
            try:
                font = ImageFont.truetype(font_name, font_size)
                break
            except OSError:
                continue

        if font is None:
            font = ImageFont.load_default()

        if max(draw.textbbox((0, 0), line, font=font)[2] for line in lines) <= image_width - 2 * padding:
            return font

        font_size -= 1

    return ImageFont.load_default()


def save_example(
        image_tensor: Tensor,
        image_path: Path,
        output_dir: Path,
        actual_class: str,
        predicted_class: str,
        is_correct: bool,
        example_number: int
) -> None:
    image: Image.Image = Image.fromarray(image_tensor.permute(1, 2, 0).numpy())
    lines: list[str] = [f"Actual: {actual_class}", f"Predicted: {predicted_class}"]
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont = load_font(image.width, lines)
    draw_probe: ImageDraw.ImageDraw = ImageDraw.Draw(image)
    line_height: int = max(
        draw_probe.textbbox((0, 0), line, font=font)[3] - draw_probe.textbbox((0, 0), line, font=font)[1]
        for line in lines
    )
    padding: int = 12
    line_spacing: int = 4
    header_height: int = 2 * line_height + line_spacing + 2 * padding

    result: Image.Image = Image.new("RGB", (image.width, image.height + header_height), "white")
    result.paste(image, (0, header_height))
    draw: ImageDraw.ImageDraw = ImageDraw.Draw(result)
    color: tuple[int, int, int] = (0, 128, 0) if is_correct else (220, 0, 0)
    draw.text((padding, padding), lines[0], fill=color, font=font)
    draw.text((padding, padding + line_height + line_spacing), lines[1], fill=color, font=font)

    output_path: Path = output_dir / f"{example_number:02d}_{image_path.stem}.png"
    result.save(output_path, format="PNG")


def process_model(model_name: str, checkpoint_path: Path, image_paths: list[Path]) -> None:
    output_dir: Path = EXAMPLES_DIR / model_name
    true_dir: Path = output_dir / "true"
    false_dir: Path = output_dir / "false"
    true_dir.mkdir(parents=True, exist_ok=True)
    false_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {
        "true": len(list(true_dir.glob("*.png"))),
        "false": len(list(false_dir.glob("*.png")))
    }

    if all(count >= MAX_EXAMPLES_PER_CATEGORY for count in counts.values()):
        print(f"{model_name}: уже сохранено по {MAX_EXAMPLES_PER_CATEGORY} примеров.")
        return

    model, class_to_index = load_model(checkpoint_path)
    index_to_class: dict[int, str] = {index: name for name, index in class_to_index.items()}

    for image_path in image_paths:
        if all(count >= MAX_EXAMPLES_PER_CATEGORY for count in counts.values()):
            break

        actual_class: str = image_path.relative_to(IMAGES_DIR).parts[0]
        if actual_class not in class_to_index:
            raise ValueError(f"Класс {actual_class!r} отсутствует в чекпойнте {checkpoint_path}")

        try:
            image_tensor: Tensor = read_image(str(image_path), mode=ImageReadMode.RGB)
        except (OSError, RuntimeError) as error:
            print(f"Не удалось прочитать {image_path}: {error}")
            continue

        input_tensor: Tensor = transform_evaluate(image_tensor).unsqueeze(0).to(DEVICE)
        with torch.inference_mode():
            predicted_index: int = int(model(input_tensor).argmax(dim=1).item())

        predicted_class: str = index_to_class[predicted_index]
        is_correct: bool = predicted_index == class_to_index[actual_class]
        category: str = "true" if is_correct else "false"

        if counts[category] >= MAX_EXAMPLES_PER_CATEGORY:
            continue

        counts[category] += 1
        category_dir: Path = true_dir if is_correct else false_dir
        save_example(
            image_tensor,
            image_path,
            category_dir,
            actual_class,
            predicted_class,
            is_correct,
            counts[category]
        )

    print(f"{model_name}: true={counts['true']}, false={counts['false']}")


def main() -> None:
    if not IMAGES_DIR.is_dir():
        raise FileNotFoundError(f"Каталог с изображениями не найден: {IMAGES_DIR}")

    image_paths: list[Path] = get_image_paths()
    if not image_paths:
        raise FileNotFoundError(f"В каталоге нет изображений: {IMAGES_DIR}")

    checkpoints: list[tuple[str, Path]] = sorted(
        (directory.name, checkpoint_path)
        for directory in CHECKPOINTS_DIR.iterdir()
        if directory.is_dir()
        for checkpoint_path in [directory / "best_model.pth"]
        if checkpoint_path.is_file()
    )
    if not checkpoints:
        raise FileNotFoundError(f"В {CHECKPOINTS_DIR} не найдено моделей best_model.pth")

    print(f"Изображений: {len(image_paths)}; устройство: {DEVICE}")
    for model_name, checkpoint_path in checkpoints:
        process_model(model_name, checkpoint_path, image_paths)


if __name__ == "__main__":
    main()
