"""在复现 model_debug.py 预处理的裁剪图上比较数字模型。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

import number_train as training


def runtime_crop(image: Image.Image, pad_ratio: float = 0.18) -> Image.Image | None:
    image = image.convert("RGB")
    pixels = np.asarray(image)
    maximum = pixels.max(axis=2)
    minimum = pixels.min(axis=2)
    mask = (maximum < 125) & ((maximum - minimum) < 45)
    height, width = mask.shape
    mask[: round(height * 0.06)] = False
    mask[round(height * 0.96) :] = False
    mask[:, : round(width * 0.12)] = False
    mask[:, round(width * 0.88) :] = False
    ys, xs = np.where(mask)
    if len(xs) < 100:
        return None

    x0, x1 = int(xs.min()), int(xs.max() + 1)
    y0, y1 = int(ys.min()), int(ys.max() + 1)
    digit_height = y1 - y0
    padding = round(digit_height * pad_ratio)
    x0 -= padding
    x1 += padding
    y0 -= padding
    y1 += padding
    side = max(x1 - x0, y1 - y0)
    center_x = (x0 + x1) // 2
    center_y = (y0 + y1) // 2
    x0 = center_x - side // 2
    y0 = center_y - side // 2
    x1 = x0 + side
    y1 = y0 + side

    fill = tuple(int(value) for value in np.median(pixels[: max(1, height // 20)], axis=(0, 1)))
    crop = Image.new("RGB", (side, side), fill)
    source_x0 = max(0, x0)
    source_y0 = max(0, y0)
    source_x1 = min(width, x1)
    source_y1 = min(height, y1)
    crop.paste(
        image.crop((source_x0, source_y0, source_x1, source_y1)),
        (source_x0 - x0, source_y0 - y0),
    )
    return crop


def build_runtime_dataset(root: Path, image_size: int, samples_per_class: int | None):
    images = []
    labels = []
    names = []
    skipped = []
    for label, class_name in enumerate(training.CLASSES):
        paths = training.image_files(root / class_name)
        if samples_per_class and len(paths) > samples_per_class:
            indices = np.linspace(0, len(paths) - 1, samples_per_class, dtype=np.int64)
            paths = [paths[index] for index in indices]
        for path in paths:
            with Image.open(path) as source:
                crop = runtime_crop(source)
            if crop is None:
                skipped.append(str(path))
                continue
            crop = crop.resize((image_size, image_size), Image.Resampling.BILINEAR)
            images.append(np.asarray(crop, dtype=np.uint8).transpose(2, 0, 1))
            labels.append(label)
            names.append(str(path))
    return (
        np.stack(images),
        np.asarray(labels, dtype=np.int64),
        names,
        skipped,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--samples-per-class", type=int, default=120)
    parser.add_argument("--preview", default=None)
    args = parser.parse_args()
    root = training.find_digit_dataset(args.data_dir)
    images, labels, names, skipped = build_runtime_dataset(
        root, 96, args.samples_per_class
    )
    if args.preview:
        training.save_preview(images, labels, Path(args.preview))
    print(f"runtime crops={len(images)} skipped={len(skipped)}")
    passed = True
    for value in args.models:
        path = Path(value)
        result = training.evaluate_tflite(path, images, labels, names)
        print(
            f"{path.name}: accuracy={result['accuracy']:.6f} "
            f"correct={result['correct']}/{result['total']} "
            f"failures={len(result['failures'])}"
        )
        for failure in result["failures"][:10]:
            print(f"  {failure}")
        passed &= result["accuracy"] == 1.0
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
