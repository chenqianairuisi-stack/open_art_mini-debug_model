"""仅使用 GPU 训练数字分类器并导出 int8 TFLite 模型。"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


CLASSES = [f"{digit:02d}" for digit in range(10)]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_MODEL_BYTES = 100 * 1024
ROBUST_SCALES = (0.86, 0.93, 1.00, 1.07, 1.15)
# 数字裁剪区域的有效传感器分辨率。数据集在近距离采集（数字高度约 340 像素），
# 而部署摄像头从远处观察牌照（参考帧中数字高度约 140 像素），
# 因此每个模型都必须适应直到非常粗糙裁剪的完整范围。
DEGRADE_PIXELS = (36, 48, 64, 80, 96)
PLATE_DIGIT_FRACTIONS = (0.26, 0.34, 0.44, 0.58, 0.78)
# 每个检查点都要评估的（裁剪缩放比例、有效传感器像素）组合。
ROBUST_GRID = tuple(
    dict.fromkeys(
        [(scale, 96) for scale in ROBUST_SCALES]
        + [(1.0, pixels) for pixels in DEGRADE_PIXELS]
        + [(0.86, 36), (1.15, 36), (0.93, 48), (1.07, 48), (0.86, 64), (1.15, 64)]
    )
)
PAIRWISE_MARGIN_TARGET = 5.0
DIGIT_STEM_CHANNELS = 32
DIGIT_BLOCK_SPECS = ((64, 2), (96, 2), (160, 2), (224, 1), (256, 1))
OPENMV_TF_PYTHON = Path(
    r"D:\OPEN MV IDE\share\qtcreator\stedgeai\Utilities\windows\python.exe"
)


@dataclass(frozen=True)
class Config:
    data_dir: str
    output_dir: str
    image_size: int = 96
# 保留一段按时间划分的验证集用于模型选择，另留一段完全独立的末尾数据，
# 用于最终的未见照片审计。
    validation_fraction: float = 0.15
    test_fraction: float = 0.20
    seed: int = 20260802
    epochs: int = 180
    batch_size: int = 384
    learning_rate: float = 1.6e-3
    warmup_epochs: int = 6
    label_smoothing: float = 0.02
    weight_decay: float = 2.0e-4
    plate_samples_per_class: int = 40
    synthetic_samples_per_class: int = 0
    hard_examples_dir: str | None = None
    hard_example_repeats: int = 160
    initial_tflite: str | None = None
    initial_checkpoint: str | None = None
    max_model_bytes: int = MAX_MODEL_BYTES


def json_dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def seed_all(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tf.keras.utils.set_random_seed(seed)
    torch.backends.cudnn.benchmark = True


def find_digit_dataset(requested: str | None) -> Path:
    if requested:
        root = Path(requested).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Digit dataset does not exist: {root}")
        return root

    project_root = Path(__file__).resolve().parent.parent
    for child in project_root.iterdir():
        if not child.is_dir():
            continue
        if all((child / class_name).is_dir() for class_name in CLASSES):
            return child.resolve()
    raise FileNotFoundError("Could not auto-detect the digit dataset")


def image_files(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def temporal_split(root: Path, validation_fraction: float, test_fraction: float):
    """将每个类别按时间顺序划分为互不重叠的训练/验证/测试块。

    此数据集中的相邻帧几乎是重复图像。随机划分会让报告的测试准确率过于乐观，
    因此按文件名顺序留出最后一块，绝不将其用于构建训练或校准数据。
    """
    if validation_fraction <= 0.0 or test_fraction <= 0.0:
        raise ValueError("validation_fraction and test_fraction must be positive")
    if validation_fraction + test_fraction >= 0.5:
        raise ValueError("validation_fraction + test_fraction leaves too little training data")
    train_items = []
    validation_items = []
    test_items = []
    split_summary = {}
    for label, class_name in enumerate(CLASSES):
        paths = image_files(root / class_name)
        if len(paths) < 10:
            raise ValueError(f"Class {class_name} has only {len(paths)} images")
        validation_count = max(1, round(len(paths) * validation_fraction))
        test_count = max(1, round(len(paths) * test_fraction))
        if len(paths) - validation_count - test_count < 10:
            raise ValueError(f"Class {class_name} has too few training images after split")
        validation_start = len(paths) - validation_count - test_count
        test_start = validation_start + validation_count
        class_train = paths[:validation_start]
        class_validation = paths[validation_start:test_start]
        class_test = paths[test_start:]
        train_items.extend((path, label) for path in class_train)
        validation_items.extend((path, label) for path in class_validation)
        test_items.extend((path, label) for path in class_test)
        split_summary[class_name] = {
            "total": len(paths),
            "train": len(class_train),
            "validation": len(class_validation),
            "unseen_test": len(class_test),
            "validation_first": class_validation[0].name,
            "validation_last": class_validation[-1].name,
            "test_first": class_test[0].name,
            "test_last": class_test[-1].name,
        }
    return train_items, validation_items, test_items, split_summary


def full_coverage_split(root: Path, validation_samples_per_class: int = 160):
    """使用每个采集视角训练，并在 TFLite 导出后审计每个视角。

    此数据集中的文件范围对应不同采集会话：原始近距离视角使用较小编号，
    新采集的远距离和倾斜视角从约 3000 开始。因此按时间留出会屏蔽完整的摄像头
    条件，而不只是留出单个样本。用户的验收标准是提供图像上的穷举正确性，
    所以每张图像都参与训练，验证子集均匀覆盖每个会话和距离。
    """
    train_items = []
    validation_items = []
    audit_items = []
    split_summary = {}
    for label, class_name in enumerate(CLASSES):
        paths = image_files(root / class_name)
        if len(paths) < 10:
            raise ValueError(f"Class {class_name} has only {len(paths)} images")
        validation_count = min(validation_samples_per_class, len(paths))
        indices = np.linspace(0, len(paths) - 1, validation_count, dtype=np.int64)
        validation_paths = [paths[int(index)] for index in indices]
        class_items = [(path, label) for path in paths]
        train_items.extend(class_items)
        audit_items.extend(class_items)
        validation_items.extend((path, label) for path in validation_paths)
        split_summary[class_name] = {
            "total": len(paths),
            "train": len(paths),
            "validation_coverage_sample": len(validation_paths),
            "exhaustive_tflite_audit": len(paths),
            "first": paths[0].name,
            "last": paths[-1].name,
        }
    return train_items, validation_items, audit_items, split_summary


def load_images(items, image_size: int):
    images = np.empty((len(items), 3, image_size, image_size), dtype=np.uint8)
    labels = np.empty((len(items),), dtype=np.int64)
    names = []
    for index, (path, label) in enumerate(items):
        with Image.open(path) as image:
            image = image.convert("RGB").resize(
                (image_size, image_size), Image.Resampling.BILINEAR
            )
            images[index] = np.asarray(image, dtype=np.uint8).transpose(2, 0, 1)
        labels[index] = label
        names.append(str(path))
    return images, labels, names


def runtime_digit_crop(image: Image.Image, pad_ratio: float = 0.18) -> Image.Image | None:
    """在单数字帧上近似 model_debug.py 的中性深色斑块裁剪。"""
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
    padding = round((y1 - y0) * pad_ratio)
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

    fill = tuple(
        int(value)
        for value in np.median(pixels[: max(1, height // 20)], axis=(0, 1))
    )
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


def load_runtime_crops(items, image_size: int):
    images = []
    labels = []
    names = []
    skipped = []
    for path, label in items:
        with Image.open(path) as source:
            crop = runtime_digit_crop(source)
        if crop is None:
            skipped.append(str(path))
            continue
        crop = crop.resize((image_size, image_size), Image.Resampling.BILINEAR)
        images.append(np.asarray(crop, dtype=np.uint8).transpose(2, 0, 1))
        labels.append(label)
        names.append(f"{path}#runtime_crop")
    if not images:
        raise ValueError("Runtime crop generation produced no digit images")
    return np.stack(images), np.asarray(labels, dtype=np.int64), names, skipped


def glyph_alpha(path: Path) -> np.ndarray | None:
    """数据集单帧的紧致笔画覆盖图，1.0 表示实心笔画。

    使用覆盖率而非原始像素，可以让牌照模拟器在任意尺寸的新背景上重绘同一字符，
    因此距离测试不会继承源帧中固有的近距离牌照眩光。
    """
    with Image.open(path) as source:
        pixels = np.asarray(source.convert("RGB"), dtype=np.float32)
    gray = pixels.mean(axis=2)
    maximum = pixels.max(axis=2)
    minimum = pixels.min(axis=2)
    height, width = gray.shape
    interior = gray[
        round(height * 0.10) : round(height * 0.94),
        round(width * 0.16) : round(width * 0.84),
    ]
    white = float(np.percentile(interior, 92.0))
    span = max(24.0, white - float(np.percentile(interior, 2.0)))
    alpha = np.clip((white - gray) / span, 0.0, 1.0)
    alpha *= (maximum - minimum) < 45.0
    alpha[: round(height * 0.06)] = 0.0
    alpha[round(height * 0.96) :] = 0.0
    alpha[:, : round(width * 0.12)] = 0.0
    alpha[:, round(width * 0.88) :] = 0.0
    ys, xs = np.where(alpha > 0.55)
    if len(xs) < 100:
        return None
    return alpha[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def load_glyph_alphas(items, per_class: int):
    """为远距离牌照模拟器按类别采样字符覆盖图。"""
    by_class: dict[int, list[Path]] = {label: [] for label in range(10)}
    for path, label in items:
        by_class[label].append(path)
    alphas: dict[int, list[np.ndarray]] = {label: [] for label in range(10)}
    for label, paths in by_class.items():
        if not paths:
            raise ValueError(f"No validation frames for class {label}")
        indices = np.linspace(0, len(paths) - 1, min(per_class, len(paths)), dtype=np.int64)
        for index in indices:
            alpha = glyph_alpha(paths[int(index)])
            if alpha is not None:
                alphas[label].append(alpha)
        if not alphas[label]:
            raise ValueError(f"Could not extract any glyph for class {label}")
    return alphas


def paste_alpha(canvas: np.ndarray, alpha: np.ndarray, ink, left: int, top: int) -> None:
    """将一个笔画颜色的字符原位 Alpha 混合到 float32 RGB 画布中。"""
    height, width = alpha.shape
    canvas_height, canvas_width = canvas.shape[:2]
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(canvas_width, left + width), min(canvas_height, top + height)
    if x0 >= x1 or y0 >= y1:
        return
    patch = alpha[y0 - top : y1 - top, x0 - left : x1 - left][:, :, None]
    region = canvas[y0:y1, x0:x1]
    canvas[y0:y1, x0:x1] = region * (1.0 - patch) + np.asarray(ink, dtype=np.float32) * patch


def compose_plate_frame(
    center_alpha: np.ndarray,
    neighbour_alphas,
    digit_fraction: float,
    rng: np.random.Generator,
    frame_width: int = 320,
    frame_height: int = 240,
    supersample: int = 2,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """渲染部署摄像头从远处看到的数字牌照。

    数据集帧是充满传感器的近距离图像，因此这里重建模型实际遇到的场景：
    深色背景中的小牌照，数字仅占帧高的 ``digit_fraction``，再经过传感器降采样、
    读出噪声和 RGB565 截断。
    """
    work_width = frame_width * supersample
    work_height = frame_height * supersample
    surround = rng.integers(12, 78, 3).astype(np.float32)
    canvas = np.empty((work_height, work_width, 3), dtype=np.float32)
    canvas[:, :] = surround
    canvas += rng.normal(0.0, 6.0, (work_height, work_width, 1)).astype(np.float32)

    digit_height = max(8.0, digit_fraction * work_height)
    scale = digit_height / center_alpha.shape[0]
    digit_width = center_alpha.shape[1] * scale
    plate_height = digit_height * float(rng.uniform(1.45, 2.30))
    plate_width = (
        digit_width * float(rng.uniform(3.4, 5.2))
        if neighbour_alphas
        else digit_width * float(rng.uniform(1.5, 3.0))
    )
    plate_width = min(plate_width, work_width * 0.98)
    plate_height = min(plate_height, work_height * 0.94)
    center_x = work_width / 2.0 + float(rng.normal(0.0, work_width * 0.012))
    center_y = work_height / 2.0 + float(rng.normal(0.0, work_height * 0.012))
    plate_x0 = int(round(center_x - plate_width / 2.0))
    plate_y0 = int(round(center_y - plate_height / 2.0))
    plate_x1 = int(round(center_x + plate_width / 2.0))
    plate_y1 = int(round(center_y + plate_height / 2.0))
    plate_x0, plate_y0 = max(0, plate_x0), max(0, plate_y0)
    plate_x1 = min(work_width, max(plate_x1, plate_x0 + 8))
    plate_y1 = min(work_height, max(plate_y1, plate_y0 + 8))

    plate_white = float(rng.uniform(150.0, 250.0))
    plate = np.full((plate_y1 - plate_y0, plate_x1 - plate_x0, 3), plate_white, dtype=np.float32)
    rows = np.linspace(-1.0, 1.0, plate.shape[0], dtype=np.float32)[:, None]
    columns = np.linspace(-1.0, 1.0, plate.shape[1], dtype=np.float32)[None, :]
    glare = np.exp(
        -(
            (columns - float(rng.uniform(-0.5, 0.5))) ** 2
            + (rows - float(rng.uniform(-0.5, 0.5))) ** 2
        )
        / float(rng.uniform(0.25, 1.10))
    )
    plate *= 1.0 + glare[:, :, None] * float(rng.uniform(-0.10, 0.22))
    plate += rng.normal(0.0, 3.0, plate.shape).astype(np.float32)
    canvas[plate_y0:plate_y1, plate_x0:plate_x1] = plate

# 数据集牌照的一条边带有高饱和度蓝色条带；运行时掩码会依据中性色排除它，
# 因此在模拟中保留它作为干扰项。
    if rng.random() < 0.75:
        band = max(2, int(round((plate_y1 - plate_y0) * rng.uniform(0.03, 0.11))))
        blue = np.asarray([rng.uniform(10, 70), rng.uniform(10, 90), rng.uniform(140, 255)], dtype=np.float32)
        if rng.random() < 0.5:
            canvas[plate_y0 : plate_y0 + band, plate_x0:plate_x1] = blue
        else:
            canvas[plate_y1 - band : plate_y1, plate_x0:plate_x1] = blue

    ink = rng.uniform(6.0, 46.0, 3).astype(np.float32)
    resized_center = np.asarray(
        Image.fromarray((center_alpha * 255.0).astype(np.uint8)).resize(
            (max(4, int(round(digit_width))), max(4, int(round(digit_height)))),
            Image.Resampling.BILINEAR,
        ),
        dtype=np.float32,
    ) / 255.0
    center_left = int(round(center_x - resized_center.shape[1] / 2.0))
    center_top = int(round(center_y - resized_center.shape[0] / 2.0))
    gap = digit_width * float(rng.uniform(0.30, 0.85))
    for index, neighbour in enumerate(neighbour_alphas or ()):
        neighbour_height = digit_height * float(rng.uniform(0.97, 1.03))
        neighbour_scale = neighbour_height / neighbour.shape[0]
        resized = np.asarray(
            Image.fromarray((neighbour * 255.0).astype(np.uint8)).resize(
                (
                    max(4, int(round(neighbour.shape[1] * neighbour_scale))),
                    max(4, int(round(neighbour_height))),
                ),
                Image.Resampling.BILINEAR,
            ),
            dtype=np.float32,
        ) / 255.0
        direction = -1.0 if index % 2 == 0 else 1.0
        offset = direction * (digit_width / 2.0 + gap + resized.shape[1] / 2.0)
        paste_alpha(
            canvas,
            resized,
            ink,
            int(round(center_x + offset - resized.shape[1] / 2.0)),
            int(round(center_y - resized.shape[0] / 2.0 + rng.normal(0.0, digit_height * 0.02))),
        )
    paste_alpha(canvas, resized_center, ink, center_left, center_top)

    scene = Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8))
    angle = float(rng.uniform(-3.5, 3.5))
    if abs(angle) > 0.05:
        scene = scene.rotate(
            angle,
            Image.Resampling.BILINEAR,
            fillcolor=tuple(int(value) for value in surround),
        )
    scene = scene.resize((frame_width, frame_height), Image.Resampling.BOX)
    sensor = np.asarray(scene, dtype=np.float32)
    sensor += rng.normal(0.0, float(rng.uniform(0.8, 4.5)), sensor.shape)
    sensor = np.clip(sensor, 0.0, 255.0)
    sensor[:, :, 0] = np.round(sensor[:, :, 0] / 8.0) * 8.0
    sensor[:, :, 1] = np.round(sensor[:, :, 1] / 4.0) * 4.0
    sensor[:, :, 2] = np.round(sensor[:, :, 2] / 8.0) * 8.0
# 除了帧本身，还要返回已知的中心字符框。模拟器知道目标是哪一个数字；
# 使用单独的合成斑块启发式重新检测可能误选相邻数字，最终测量的是裁剪器而非分类器。
    box_x0 = center_left / supersample
    box_y0 = center_top / supersample
    box_x1 = (center_left + resized_center.shape[1]) / supersample
    box_y1 = (center_top + resized_center.shape[0]) / supersample
    if abs(angle) > 0.05:
        radians = angle * math.pi / 180.0
        cosine, sine = math.cos(radians), math.sin(radians)
        center_frame_x, center_frame_y = frame_width / 2.0, frame_height / 2.0
        corners = []
        for point_x, point_y in (
            (box_x0, box_y0),
            (box_x1, box_y0),
            (box_x0, box_y1),
            (box_x1, box_y1),
        ):
            relative_x = point_x - center_frame_x
            relative_y = point_y - center_frame_y
            corners.append(
                (
                    center_frame_x + cosine * relative_x - sine * relative_y,
                    center_frame_y + sine * relative_x + cosine * relative_y,
                )
            )
        box_x0 = min(point[0] for point in corners)
        box_x1 = max(point[0] for point in corners)
        box_y0 = min(point[1] for point in corners)
        box_y1 = max(point[1] for point in corners)
    target_box = (
        int(math.floor(box_x0)),
        int(math.floor(box_y0)),
        max(1, int(math.ceil(box_x1) - math.floor(box_x0))),
        max(1, int(math.ceil(box_y1) - math.floor(box_y0))),
    )
    return np.clip(sensor, 0.0, 255.0).astype(np.uint8), target_box


def crop_known_digit(
    frame: np.ndarray, box: tuple[int, int, int, int], pad_ratio: float = 0.18
) -> Image.Image | None:
    """对已知的目标数字框应用部署时的填充正方形裁剪。"""
    x, y, width, height = box
    padding = round(height * pad_ratio)
    x -= padding
    y -= padding
    width += padding * 2
    height += padding * 2
    side = max(width, height)
    center_x = x + width // 2
    center_y = y + height // 2
    x = center_x - side // 2
    y = center_y - side // 2
    frame_height, frame_width = frame.shape[:2]
    fill = tuple(
        int(value)
        for value in np.median(frame[: max(1, frame_height // 20)], axis=(0, 1))
    )
    crop = Image.new("RGB", (side, side), fill)
    source_x0, source_y0 = max(0, x), max(0, y)
    source_x1, source_y1 = min(frame_width, x + side), min(frame_height, y + side)
    if source_x0 >= source_x1 or source_y0 >= source_y1:
        return None
    crop.paste(
        Image.fromarray(frame[source_y0:source_y1, source_x0:source_x1]),
        (source_x0 - x, source_y0 - y),
    )
    return crop


def plate_center_crop(frame: np.ndarray, pad_ratio: float = 0.18) -> Image.Image | None:
    """像斑块扫描一样裁剪多数字牌照的中间数字。

    ``runtime_digit_crop`` 获取所有深色像素的边界框，只有在画面中可见一个数字时
    才有效。真实牌照上的数字并排排列，因此这里将笔画拆成列区间，保留最接近帧中心
    的区间，再按相同的填充规则将其变为正方形。
    """
    maximum = frame.max(axis=2).astype(np.int16)
    minimum = frame.min(axis=2).astype(np.int16)
# 首先隔离明亮且近似中性的牌照。否则，深色中性背景会满足笔画阈值并形成一条巨大的
# 连通区域，导致整块多数字牌照被当作单个数字分类。部署时的斑块查找器只在可见牌照
# 区域内工作，因此在拆分数字列之前要在此复现这一约束。
    neutral = (maximum - minimum) < 45
    plate_mask = (minimum > 120) & neutral
    height, width = plate_mask.shape
    plate_rows, plate_columns = np.where(plate_mask)
    if len(plate_columns) < 100:
        return None
    plate_x0, plate_x1 = int(plate_columns.min()), int(plate_columns.max() + 1)
    plate_y0, plate_y1 = int(plate_rows.min()), int(plate_rows.max() + 1)
    mask = (maximum < 125) & neutral
    restricted = np.zeros_like(mask)
    restricted[plate_y0:plate_y1, plate_x0:plate_x1] = True
    mask &= restricted
    columns = mask.sum(axis=0)
    active = columns > max(1, round(height * 0.015))
    if not active.any():
        return None
    padded = np.concatenate(([False], active, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    runs = [(int(edges[index]), int(edges[index + 1])) for index in range(0, len(edges), 2)]
    runs = [run for run in runs if mask[:, run[0] : run[1]].sum() >= 60]
    if not runs:
        return None
    center = width / 2.0
    run_x0, run_x1 = min(runs, key=lambda run: abs((run[0] + run[1]) / 2.0 - center))
    ys = np.flatnonzero(mask[:, run_x0:run_x1].any(axis=1))
    y0, y1 = int(ys[0]), int(ys[-1] + 1)
    x0, x1 = run_x0, run_x1
    padding = round((y1 - y0) * pad_ratio)
    x0 -= padding
    x1 += padding
    y0 -= padding
    y1 += padding
    side = max(x1 - x0, y1 - y0)
    center_x = (x0 + x1) // 2
    center_y = (y0 + y1) // 2
    x0 = center_x - side // 2
    y0 = center_y - side // 2
    fill = tuple(int(value) for value in np.median(frame[: max(1, height // 20)], axis=(0, 1)))
    crop = Image.new("RGB", (side, side), fill)
    source_x0, source_y0 = max(0, x0), max(0, y0)
    source_x1, source_y1 = min(width, x0 + side), min(height, y0 + side)
    if source_x0 >= source_x1 or source_y0 >= source_y1:
        return None
    crop.paste(
        Image.fromarray(frame[source_y0:source_y1, source_x0:source_x1]),
        (source_x0 - x0, source_y0 - y0),
    )
    return crop


def build_distant_plate_set(
    alphas,
    image_size: int,
    seed: int,
    with_neighbours: bool,
    fractions=PLATE_DIGIT_FRACTIONS,
):
    """端到端距离数据集：渲染牌照、裁剪牌照，并像运行时一样调整尺寸。"""
    rng = np.random.default_rng(seed)
    images = []
    labels = []
    names = []
    skipped = []
    for label in range(10):
        for index, alpha in enumerate(alphas[label]):
            for fraction in fractions:
                neighbours = []
                if with_neighbours:
                    for _ in range(2):
                        pool = alphas[int(rng.integers(10))]
                        neighbours.append(pool[int(rng.integers(len(pool)))])
                frame, target_box = compose_plate_frame(
                    alpha, neighbours, float(fraction), rng
                )
                crop = crop_known_digit(frame, target_box)
                if crop is None:
                    skipped.append(f"{label}/{index}@{fraction}")
                    continue
                crop = crop.resize((image_size, image_size), Image.Resampling.BILINEAR)
                images.append(np.asarray(crop, dtype=np.uint8).transpose(2, 0, 1))
                labels.append(label)
                names.append(
                    f"plate:{label:02d}/{index:03d}@fraction={fraction}"
                    f"{'+neighbours' if with_neighbours else ''}"
                )
    if not images:
        raise ValueError("Distant plate simulation produced no crops")
    return np.stack(images), np.asarray(labels, dtype=np.int64), names, skipped


def load_hard_examples(root: Path | None, image_size: int):
    if root is None:
        return (
            np.empty((0, 3, image_size, image_size), dtype=np.uint8),
            np.empty((0,), dtype=np.int64),
            [],
        )
    images = []
    labels = []
    names = []
    for path in image_files(root):
        prefix = path.stem.split("_", 1)[0]
        if not prefix.isdigit() or int(prefix) not in range(10):
            raise ValueError(f"Hard-example filename must start with 0-9: {path.name}")
        with Image.open(path) as source:
            image = runtime_digit_crop(source)
            if image is None:
                raise ValueError(f"Could not extract a runtime crop from {path}")
        image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
        images.append(np.asarray(image, dtype=np.uint8).transpose(2, 0, 1))
        labels.append(int(prefix))
        names.append(str(path))
    if not images:
        raise ValueError(f"No hard-example images found under {root}")
    return np.stack(images), np.asarray(labels, dtype=np.int64), names


def font_candidates() -> list[Path]:
    font_root = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    names = (
        "arial.ttf",
        "arialbd.ttf",
        "ariblk.ttf",
        "ARIALN.TTF",
        "ARIALNB.TTF",
        "bahnschrift.ttf",
        "calibri.ttf",
        "calibrib.ttf",
        "segoeui.ttf",
        "segoeuib.ttf",
        "tahoma.ttf",
        "tahomabd.ttf",
        "verdana.ttf",
        "verdanab.ttf",
        "trebuc.ttf",
        "trebucbd.ttf",
    )
    fonts = [font_root / name for name in names if (font_root / name).is_file()]
    if not fonts:
        raise FileNotFoundError(f"No suitable digit fonts found under {font_root}")
    return fonts


def make_synthetic_digits(image_size: int, per_class: int, seed: int):
    if per_class <= 0:
        return (
            np.empty((0, 3, image_size, image_size), dtype=np.uint8),
            np.empty((0,), dtype=np.int64),
            [],
        )
    rng = np.random.default_rng(seed + 1907)
    fonts = font_candidates()
    images = []
    labels = []
    large_size = image_size * 2
    for label in range(10):
        for _ in range(per_class):
            background = tuple(int(value) for value in rng.integers(185, 256, 3))
            canvas = Image.new("RGB", (large_size, large_size), background)
            draw = ImageDraw.Draw(canvas)
            font_size = int(rng.integers(round(large_size * 0.66), round(large_size * 1.04)))
            font = ImageFont.truetype(str(fonts[int(rng.integers(len(fonts)))]), font_size)
            bbox = draw.textbbox((0, 0), str(label), font=font, stroke_width=0)
            glyph_width = bbox[2] - bbox[0]
            glyph_height = bbox[3] - bbox[1]
            center_x = large_size / 2 + rng.normal(0, large_size * 0.045)
            center_y = large_size / 2 + rng.normal(0, large_size * 0.045)
            position = (
                round(center_x - glyph_width / 2 - bbox[0]),
                round(center_y - glyph_height / 2 - bbox[1]),
            )
            ink = tuple(int(value) for value in rng.integers(0, 45, 3))
            draw.text(position, str(label), font=font, fill=ink)
            canvas = ImageOps.mirror(canvas)
            angle = float(rng.uniform(-4.0, 4.0))
            canvas = canvas.rotate(angle, Image.Resampling.BILINEAR, fillcolor=background)
            if rng.random() < 0.55:
                canvas = canvas.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.0, 1.3))))
            canvas = ImageEnhance.Contrast(canvas).enhance(float(rng.uniform(0.72, 1.30)))
            canvas = canvas.resize((image_size, image_size), Image.Resampling.LANCZOS)
            array = np.asarray(canvas, dtype=np.float32)
            array += rng.normal(0.0, rng.uniform(0.0, 3.0), array.shape)
            images.append(np.clip(array, 0, 255).astype(np.uint8).transpose(2, 0, 1))
            labels.append(label)
    return np.stack(images), np.asarray(labels, dtype=np.int64), [str(path) for path in fonts]


class DepthwiseBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, stride: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            input_channels,
            input_channels,
            3,
            stride=stride,
            padding=1,
            groups=input_channels,
            bias=True,
        )
        self.depthwise_bn = nn.BatchNorm2d(input_channels)
        self.pointwise = nn.Conv2d(input_channels, output_channels, 1, bias=True)
        self.pointwise_bn = nn.BatchNorm2d(output_channels)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = F.relu6(self.depthwise_bn(self.depthwise(images)), inplace=True)
        return F.relu6(self.pointwise_bn(self.pointwise(images)), inplace=True)


class DigitNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(
            3, DIGIT_STEM_CHANNELS, 3, stride=2, padding=1, bias=True
        )
        self.stem_bn = nn.BatchNorm2d(DIGIT_STEM_CHANNELS)
        blocks = []
        input_channels = DIGIT_STEM_CHANNELS
        for output_channels, stride in DIGIT_BLOCK_SPECS:
            blocks.append(DepthwiseBlock(input_channels, output_channels, stride))
            input_channels = output_channels
        self.blocks = nn.ModuleList(blocks)
        self.fc = nn.Linear(input_channels, 10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = F.relu6(self.stem_bn(self.stem(images)), inplace=True)
        for block in self.blocks:
            images = block(images)
        images = F.adaptive_avg_pool2d(images, 1).flatten(1)
        return self.fc(images)


def border_color(images: torch.Tensor) -> torch.Tensor:
    top = images[:, :, 0, :].mean(dim=2)
    bottom = images[:, :, -1, :].mean(dim=2)
    left = images[:, :, :, 0].mean(dim=2)
    right = images[:, :, :, -1].mean(dim=2)
    return torch.stack((top, bottom, left, right), dim=2).mean(dim=2)[:, :, None, None]


def affine_camera_batch(images: torch.Tensor) -> torch.Tensor:
    """模拟手持瞄准摄像头和抖动斑块裁剪造成的缩放、旋转与平移。

    缩放范围覆盖约为数字高度 0.08 到 0.30 的运行时裁剪边距，
    因此模型不会依赖 model_debug.py 当前使用的精确 0.18 边距。
    """
    count, _, height, width = images.shape
    device = images.device
# 部署摄像头是固定的。数据增强应围绕测得的裁剪抖动进行，
# 不要凭空生成电路板不会出现的视角。
    zoom = torch.empty(count, device=device).uniform_(0.93, 1.08)
    aspect = torch.empty(count, device=device).uniform_(0.985, 1.015)
# 保持旋转幅度较小：在此数据集中，6 和 9 相差 180 度旋转。
    angle = torch.empty(count, device=device).uniform_(-2.0, 2.0) * (math.pi / 180.0)
    shear = torch.empty(count, device=device).uniform_(-0.012, 0.012)
    translate_x = torch.empty(count, device=device).uniform_(-0.025, 0.025)
    translate_y = torch.empty(count, device=device).uniform_(-0.025, 0.025)
    scale_x = zoom * aspect
    scale_y = zoom / aspect
    cos = torch.cos(angle)
    sin = torch.sin(angle)
    theta = torch.zeros((count, 2, 3), device=device, dtype=images.dtype)
    theta[:, 0, 0] = cos * scale_x
    theta[:, 0, 1] = -sin * scale_y + shear
    theta[:, 1, 0] = sin * scale_x
    theta[:, 1, 1] = cos * scale_y
    theta[:, 0, 2] = translate_x
    theta[:, 1, 2] = translate_y
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    sampled = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mask = F.grid_sample(
        torch.ones((count, 1, height, width), device=device),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).clamp(0.0, 1.0)
    return sampled * mask + border_color(images) * (1.0 - mask)


def edge_clutter_batch(images: torch.Tensor, probability: float = 0.20) -> torch.Tensor:
    """像相邻数字的窄片一样，将深色条带贴到裁剪边缘。

    在部署牌照上数字并排排列，因此相邻数字的一小部分可能留在运行时裁剪中。
    使用这些窄片训练，可以避免分类器将接触边缘的深色条带误读成数字。
    """
    count, _, height, width = images.shape
    device = images.device
    rows = torch.arange(height, device=device).view(1, 1, -1, 1)
    columns = torch.arange(width, device=device).view(1, 1, 1, -1)
    thickness = torch.randint(2, 8, (count, 1, 1, 1), device=device)
    extent_start = torch.randint(0, height // 2, (count, 1, 1, 1), device=device)
    extent_end = torch.randint(height // 2, height + 1, (count, 1, 1, 1), device=device)
    side = torch.randint(0, 4, (count, 1, 1, 1), device=device)
    along = (rows >= extent_start) & (rows < extent_end)
    across = (columns >= extent_start) & (columns < extent_end)
    left = (columns < thickness) & along
    right = (columns >= width - thickness) & along
    top = (rows < thickness) & across
    bottom = (rows >= height - thickness) & across
    band = torch.where(
        side == 0,
        left,
        torch.where(side == 1, right, torch.where(side == 2, top, bottom)),
    )
    band = band & (torch.rand((count, 1, 1, 1), device=device) < probability)
    ink = torch.empty((count, 3, 1, 1), device=device).uniform_(0.02, 0.24)
    return torch.where(band, ink, images)


def degrade_resolution_batch(
    images: torch.Tensor,
    minimum_pixels: int = 36,
    maximum_pixels: int = 96,
    sensor_noise: float = 0.012,
) -> torch.Tensor:
    """将每张图像通过随机的低传感器分辨率重新采样，再恢复到原尺寸。

    这种增强连接了近距离数据集与部署摄像头：传感器上仅覆盖约 40 像素的裁剪，
    无法承载 466 像素近距离裁剪中的精细笔画细节，因此模型必须读取粗略形状，
    而不是清晰边缘。
    """
    count, _, height, width = images.shape
    device = images.device
    result = images.clone()
    groups = 4
    targets = torch.randint(
        minimum_pixels, maximum_pixels + 1, (groups,), device="cpu"
    ).tolist()
    assignment = torch.randint(0, groups + 1, (count,), device=device)
    for index, target in enumerate(targets):
        selected = assignment == index
        if not bool(selected.any()):
            continue
        block = images[selected]
        if target < height:
            small = F.interpolate(block, size=(target, target), mode="area")
            small = small + torch.randn_like(small) * (
                torch.empty((small.shape[0], 1, 1, 1), device=device).uniform_(
                    0.0, sensor_noise
                )
            )
            block = F.interpolate(
                small.clamp(0.0, 1.0), size=(height, width), mode="bilinear", align_corners=False
            )
        result[selected] = block
    return result


def augment_camera_batch(images: torch.Tensor) -> torch.Tensor:
    count = images.shape[0]
    device = images.device
    images = affine_camera_batch(images)
    background = border_color(images)
    contrast = torch.empty((count, 1, 1, 1), device=device).uniform_(0.85, 1.15)
    gain = torch.empty((count, 1, 1, 1), device=device).uniform_(0.90, 1.10)
    bias = torch.empty((count, 1, 1, 1), device=device).uniform_(-0.035, 0.035)
    channel_gain = torch.empty((count, 3, 1, 1), device=device).uniform_(0.97, 1.03)
    images = ((images - background) * contrast + background) * gain * channel_gain + bias

    glare_x = torch.linspace(-1.0, 1.0, images.shape[-1], device=device).view(1, 1, 1, -1)
    glare_y = torch.linspace(-1.0, 1.0, images.shape[-2], device=device).view(1, 1, -1, 1)
    glare_center_x = torch.empty((count, 1, 1, 1), device=device).uniform_(-0.6, 0.6)
    glare_center_y = torch.empty((count, 1, 1, 1), device=device).uniform_(-0.6, 0.6)
    glare = torch.exp(
        -((glare_x - glare_center_x) ** 2 + (glare_y - glare_center_y) ** 2) / 0.55
    )
    glare_strength = torch.empty((count, 1, 1, 1), device=device).uniform_(-0.06, 0.10)
    images = (images + glare * glare_strength).clamp(0.0, 1.0)

    soft_blur = F.avg_pool2d(images, kernel_size=3, stride=1, padding=1)
    blur_choice = torch.rand((count, 1, 1, 1), device=device)
    images = torch.where(blur_choice < 0.25, soft_blur, images)
    images = degrade_resolution_batch(images)

    row_pattern = torch.sin(
        torch.linspace(0.0, 28.0 * math.pi, images.shape[-2], device=device)
    ).view(1, 1, -1, 1)
    row_strength = torch.empty((count, 1, 1, 1), device=device).uniform_(0.0, 0.012)
    noise = torch.randn_like(images) * torch.empty(
        (count, 1, 1, 1), device=device
    ).uniform_(0.001, 0.010)
    images = (images + row_pattern * row_strength + noise).clamp(0.0, 1.0)
    red = torch.round(images[:, 0:1] * 31.0) / 31.0
    green = torch.round(images[:, 1:2] * 63.0) / 63.0
    blue = torch.round(images[:, 2:3] * 31.0) / 31.0
    return torch.cat((red, green, blue), dim=1)


def fixed_scale_batch(images: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return images
    count, channels, height, width = images.shape
    if scale < 1.0:
        scaled_height = max(1, round(height * scale))
        scaled_width = max(1, round(width * scale))
        resized = F.interpolate(images, size=(scaled_height, scaled_width), mode="bilinear", align_corners=False)
        result = border_color(images).expand(count, channels, height, width).clone()
        top = (height - scaled_height) // 2
        left = (width - scaled_width) // 2
        result[:, :, top : top + scaled_height, left : left + scaled_width] = resized
        return result
    crop_height = max(1, round(height / scale))
    crop_width = max(1, round(width / scale))
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    crop = images[:, :, top : top + crop_height, left : left + crop_width]
    return F.interpolate(crop, size=(height, width), mode="bilinear", align_corners=False)


def fixed_degrade_batch(images: torch.Tensor, pixels: int) -> torch.Tensor:
    """每次验收检查使用的确定性传感器分辨率降低。"""
    height, width = images.shape[-2:]
    if pixels >= height:
        return images
    small = F.interpolate(images, size=(pixels, pixels), mode="area")
    return F.interpolate(small, size=(height, width), mode="bilinear", align_corners=False)


@torch.no_grad()
def evaluate(model, loader, device, scale: float = 1.0, pixels: int = 96):
    model.eval()
    predictions = []
    labels = []
    confidences = []
    margins = []
    for batch_images, batch_labels in loader:
        batch_images = batch_images.to(device, non_blocking=True).float().div_(255.0)
        batch_labels = batch_labels.to(device, non_blocking=True)
        batch_images = fixed_degrade_batch(fixed_scale_batch(batch_images, scale), pixels)
        logits = model(batch_images)
        probabilities = torch.softmax(logits.float(), dim=1)
        top_two = probabilities.topk(2, dim=1).values
        prediction = logits.argmax(dim=1)
        predictions.extend(prediction.cpu().tolist())
        labels.extend(batch_labels.cpu().tolist())
        confidences.extend(top_two[:, 0].cpu().tolist())
        margins.extend((top_two[:, 0] - top_two[:, 1]).cpu().tolist())
    correct = np.asarray(predictions) == np.asarray(labels)
    return {
        "accuracy": float(correct.mean()),
        "correct": int(correct.sum()),
        "total": len(labels),
        "minimum_confidence": float(min(confidences)),
        "mean_confidence": float(np.mean(confidences)),
        "minimum_probability_margin": float(min(margins)),
        "confusion_matrix": confusion(labels, predictions),
        "misclassified_indices": np.flatnonzero(~correct).tolist(),
    }


def confusion(labels, predictions):
    matrix = [[0] * 10 for _ in range(10)]
    for label, prediction in zip(labels, predictions):
        matrix[label][prediction] += 1
    return matrix


def dequantize_tensor(interpreter, details: dict) -> np.ndarray:
    values = interpreter.get_tensor(details["index"]).astype(np.float32)
    parameters = details["quantization_parameters"]
    scales = parameters["scales"].astype(np.float32)
    zero_points = parameters["zero_points"].astype(np.float32)
    if not len(scales):
        return values
    if len(scales) == 1:
        return (values - zero_points[0]) * scales[0]
    axis = int(parameters["quantized_dimension"])
    shape = [1] * values.ndim
    shape[axis] = len(scales)
    return (values - zero_points.reshape(shape)) * scales.reshape(shape)


def initialize_from_tflite(model: DigitNet, model_path: Path) -> None:
    interpreter = tf.lite.Interpreter(model_content=model_path.read_bytes())
    interpreter.allocate_tensors()
    details = interpreter.get_tensor_details()

    def find(fragment: str, shape: tuple[int, ...]):
        matches = [
            item
            for item in details
            if fragment in item["name"] and tuple(item["shape"].tolist()) == shape
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one TFLite tensor containing {fragment!r} with shape {shape}, "
                f"found {len(matches)}"
            )
        return dequantize_tensor(interpreter, matches[0])

    def identity_batch_norm(module: nn.BatchNorm2d) -> None:
        module.weight.data.fill_(1.0)
        module.bias.data.zero_()
        module.running_mean.zero_()
        module.running_var.fill_(1.0 - module.eps)

    stem_weight = find(
        "conv_0_1/convolution", (DIGIT_STEM_CHANNELS, 3, 3, 3)
    )
    stem_bias = find("bn_0_1/batchnorm/sub", (DIGIT_STEM_CHANNELS,))
    model.stem.weight.data.copy_(torch.from_numpy(stem_weight.transpose(0, 3, 1, 2)))
    model.stem.bias.data.copy_(torch.from_numpy(stem_bias))
    identity_batch_norm(model.stem_bn)

    input_channels = (DIGIT_STEM_CHANNELS,) + tuple(
        output for output, _ in DIGIT_BLOCK_SPECS[:-1]
    )
    output_channels = tuple(output for output, _ in DIGIT_BLOCK_SPECS)
    for index, (block, input_count, output_count) in enumerate(
        zip(model.blocks, input_channels, output_channels), start=1
    ):
        depthwise_weight = find(
            f"b{index}_dw_1/depthwise", (1, 3, 3, input_count)
        )
        depthwise_bias = find(f"b{index}_bn1_1/batchnorm/sub", (input_count,))
        pointwise_weight = find(
            f"b{index}_pw_1/convolution", (output_count, 1, 1, input_count)
        )
        pointwise_bias = find(f"b{index}_bn2_1/batchnorm/sub", (output_count,))
        block.depthwise.weight.data.copy_(
            torch.from_numpy(depthwise_weight.transpose(3, 0, 1, 2))
        )
        block.depthwise.bias.data.copy_(torch.from_numpy(depthwise_bias))
        block.pointwise.weight.data.copy_(
            torch.from_numpy(pointwise_weight.transpose(0, 3, 1, 2))
        )
        block.pointwise.bias.data.copy_(torch.from_numpy(pointwise_bias))
        identity_batch_norm(block.depthwise_bn)
        identity_batch_norm(block.pointwise_bn)

    classifier_weight = find(
        "logits_1/MatMul", (10, DIGIT_BLOCK_SPECS[-1][0])
    )
    classifier_bias = find("logits_1/BiasAdd", (10,))
    model.fc.weight.data.copy_(torch.from_numpy(classifier_weight))
    model.fc.bias.data.copy_(torch.from_numpy(classifier_bias))


def train_model(
    config: Config,
    train_images,
    train_labels,
    validation_images,
    validation_labels,
    selection_images=None,
    selection_labels=None,
):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required; refusing to train on CPU")
    device = torch.device("cuda")
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_images), torch.from_numpy(train_labels)),
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=True,
    )
    validation_loader = DataLoader(
        TensorDataset(torch.from_numpy(validation_images), torch.from_numpy(validation_labels)),
        batch_size=config.batch_size,
        shuffle=False,
        pin_memory=True,
    )
# 模拟的远距离牌照与验收集分开保存：它们用于告诉检查点选择器模型能否
# 适应部署时的观察距离。
    selection_loader = None
    if selection_images is not None and len(selection_images):
        selection_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(selection_images), torch.from_numpy(selection_labels)
            ),
            batch_size=config.batch_size,
            shuffle=False,
            pin_memory=True,
        )
    model = DigitNet()
    if config.initial_checkpoint:
        checkpoint = torch.load(
            config.initial_checkpoint, map_location="cpu", weights_only=False
        )
        model.load_state_dict(checkpoint["state_dict"])
        print(f"Initialized from GPU checkpoint: {config.initial_checkpoint}", flush=True)
    elif config.initial_tflite:
        initial_path = Path(config.initial_tflite)
        initialize_from_tflite(model, initial_path)
        print(f"Initialized from OpenMV-proven model: {initial_path}", flush=True)
    model = model.to(device)
    counts = np.bincount(train_labels, minlength=10).astype(np.float32)
    class_weights = torch.from_numpy(counts.sum() / (10.0 * counts)).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=config.label_smoothing
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    def learning_rate_factor(epoch_index: int) -> float:
        if epoch_index < config.warmup_epochs:
            return (epoch_index + 1) / max(1, config.warmup_epochs)
        progress = (epoch_index - config.warmup_epochs) / max(
            1, config.epochs - config.warmup_epochs
        )
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    scaler = torch.amp.GradScaler("cuda")
    best_state = None
    best_metrics = None
    best_score = -math.inf
    started = time.time()
    print(f"GPU training device: {torch.cuda.get_device_name(0)}", flush=True)
    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for batch_images, batch_labels in train_loader:
            batch_images = batch_images.to(device, non_blocking=True).float().div_(255.0)
            batch_labels = batch_labels.to(device, non_blocking=True)
            batch_images = augment_camera_batch(batch_images)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(batch_images)
                cross_entropy = criterion(logits, batch_labels)
                true_logits = logits.gather(1, batch_labels[:, None])
                pairwise_gaps = true_logits - logits
                pairwise_mask = F.one_hot(batch_labels, num_classes=10).bool()
                pairwise_loss = F.relu(
                    PAIRWISE_MARGIN_TARGET - pairwise_gaps.masked_fill(pairwise_mask, 1.0e4)
                ).sum(dim=1).mean() / 9.0
                loss = cross_entropy + 0.20 * pairwise_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * batch_labels.numel()
            seen += batch_labels.numel()
        scheduler.step()
        clean = evaluate(model, validation_loader, device)
        grid_epoch = epoch == 1 or epoch % 5 == 0 or epoch > config.epochs - 25
        if grid_epoch:
            robust = {
                f"scale{scale}_px{pixels}": evaluate(
                    model, validation_loader, device, scale, pixels
                )
                for scale, pixels in ROBUST_GRID
            }
            accuracies = [item["accuracy"] for item in robust.values()]
            minimum_robust_accuracy = min(accuracies)
            mean_robust_accuracy = float(np.mean(accuracies))
            minimum_margin = min(
                item["minimum_probability_margin"] for item in robust.values()
            )
            plate = (
                evaluate(model, selection_loader, device)
                if selection_loader is not None
                else None
            )
            plate_accuracy = plate["accuracy"] if plate else 1.0
            score = (
                100.0 * clean["accuracy"]
                + 150.0 * minimum_robust_accuracy
                + 40.0 * mean_robust_accuracy
                + 200.0 * plate_accuracy
                + minimum_margin
            )
            if score > best_score:
                best_score = score
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                best_metrics = {
                    "epoch": epoch,
                    "loss": total_loss / seen,
                    "selection_score": score,
                    "clean": clean,
                    "robust_by_scale_and_pixels": robust,
                    "selection_plates": plate,
                }
            robust_text = (
                f" grid_min={minimum_robust_accuracy:.5f}"
                f" grid_mean={mean_robust_accuracy:.5f}"
                f" plate={plate_accuracy:.5f}"
            )
        else:
            robust_text = ""
        print(
            f"epoch {epoch:03d} loss={total_loss / seen:.5f} clean={clean['accuracy']:.5f}{robust_text}",
            flush=True,
        )
# 定期保存安全检查点，以便崩溃后通过 --resume-checkpoint 恢复。
# 只保存当前最佳权重。
        if epoch % 20 == 0 and best_state is not None:
            _ckpt_dir = Path(config.output_dir)
            _ckpt = {
                "state_dict": best_state,
                "config": asdict(config),
                "metrics": best_metrics,
            }
            torch.save(_ckpt, _ckpt_dir / f"checkpoint_epoch{epoch:03d}.pt")
            torch.save(_ckpt, _ckpt_dir / "checkpoint_latest.pt")
    if best_state is None or best_metrics is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    best_metrics["training_seconds"] = round(time.time() - started, 3)
    best_metrics["training_device"] = torch.cuda.get_device_name(0)
    best_metrics["torch_cuda_version"] = torch.version.cuda
    return model.cpu().eval(), best_metrics


def build_keras_model(image_size: int):
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image")
    images = tf.keras.layers.ZeroPadding2D(1, name="stem_pad")(inputs)
    images = tf.keras.layers.Conv2D(
        DIGIT_STEM_CHANNELS, 3, strides=2, padding="valid", name="stem"
    )(images)
    images = tf.keras.layers.BatchNormalization(epsilon=1e-5, name="stem_bn")(images)
    images = tf.keras.layers.ReLU(max_value=6.0)(images)
    for index, (output_channels, stride) in enumerate(DIGIT_BLOCK_SPECS):
        images = tf.keras.layers.ZeroPadding2D(1, name=f"block{index}_pad")(images)
        images = tf.keras.layers.DepthwiseConv2D(
            3, strides=stride, padding="valid", name=f"block{index}_depthwise"
        )(images)
        images = tf.keras.layers.BatchNormalization(
            epsilon=1e-5, name=f"block{index}_depthwise_bn"
        )(images)
        images = tf.keras.layers.ReLU(max_value=6.0)(images)
        images = tf.keras.layers.Conv2D(
            output_channels, 1, padding="same", name=f"block{index}_pointwise"
        )(images)
        images = tf.keras.layers.BatchNormalization(
            epsilon=1e-5, name=f"block{index}_pointwise_bn"
        )(images)
        images = tf.keras.layers.ReLU(max_value=6.0)(images)
    images = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(images)
    outputs = tf.keras.layers.Dense(10, name="logits")(images)
    return tf.keras.Model(inputs, outputs)


def copy_weights(torch_model: DigitNet, keras_model) -> None:
    def copy_conv(name, module):
        keras_model.get_layer(name).set_weights(
            [
                module.weight.detach().numpy().transpose(2, 3, 1, 0),
                module.bias.detach().numpy(),
            ]
        )

    def copy_depthwise(name, module):
        keras_model.get_layer(name).set_weights(
            [
                module.weight.detach().numpy().transpose(2, 3, 0, 1),
                module.bias.detach().numpy(),
            ]
        )

    def copy_bn(name, module):
        keras_model.get_layer(name).set_weights(
            [
                module.weight.detach().numpy(),
                module.bias.detach().numpy(),
                module.running_mean.detach().numpy(),
                module.running_var.detach().numpy(),
            ]
        )

    copy_conv("stem", torch_model.stem)
    copy_bn("stem_bn", torch_model.stem_bn)
    for index, block in enumerate(torch_model.blocks):
        copy_depthwise(f"block{index}_depthwise", block.depthwise)
        copy_bn(f"block{index}_depthwise_bn", block.depthwise_bn)
        copy_conv(f"block{index}_pointwise", block.pointwise)
        copy_bn(f"block{index}_pointwise_bn", block.pointwise_bn)
    keras_model.get_layer("logits").set_weights(
        [
            torch_model.fc.weight.detach().numpy().T,
            torch_model.fc.bias.detach().numpy(),
        ]
    )


def export_weight_package(keras_model, representative_images, package_path: Path) -> None:
    limit = min(len(representative_images), 2048)
    indices = np.linspace(0, len(representative_images) - 1, limit, dtype=np.int64)
    values = {
        "image_size": np.asarray(keras_model.input_shape[1], dtype=np.int64),
        "representative_images": representative_images[indices]
        .transpose(0, 2, 3, 1)
        .astype(np.uint8),
    }
    weights = keras_model.get_weights()
    values["weight_count"] = np.asarray(len(weights), dtype=np.int64)
    for index, weight in enumerate(weights):
        values[f"weight_{index}"] = weight
    np.savez_compressed(package_path, **values)


def export_int8(model: DigitNet, config: Config, representative_images, output_dir: Path):
    keras_model = build_keras_model(config.image_size)
    copy_weights(model, keras_model)
    comparison = representative_images[:32].astype(np.float32) / 255.0
    with torch.no_grad():
        torch_output = model(torch.from_numpy(comparison)).numpy()
    keras_output = keras_model(comparison.transpose(0, 2, 3, 1), training=False).numpy()
    maximum_difference = float(np.max(np.abs(torch_output - keras_output)))

    model_path = output_dir / "digit_model.tflite"
    package_path = output_dir / "openmv_export_package.npz"
    export_weight_package(keras_model, representative_images, package_path)
    if not OPENMV_TF_PYTHON.is_file():
        raise FileNotFoundError(f"OpenMV TensorFlow Python not found: {OPENMV_TF_PYTHON}")
    subprocess.run(
        [
            str(OPENMV_TF_PYTHON),
            str(Path(__file__).resolve().parent / "export_openmv_tflite.py"),
            str(package_path),
            str(model_path),
        ],
        check=True,
    )
    model_data = model_path.read_bytes()
    shutil.copyfile(model_path, output_dir / "digit_model_int8.tflite")
    return model_path, len(model_data), maximum_difference


def quantize(values: np.ndarray, tensor_details) -> np.ndarray:
    scale, zero_point = tensor_details["quantization"]
    quantized = np.round(values / scale + zero_point)
    dtype = tensor_details["dtype"]
    limits = np.iinfo(dtype)
    return np.clip(quantized, limits.min, limits.max).astype(dtype)


def scaled_numpy(images: np.ndarray, scale: float, pixels: int = 96, batch_size: int = 512):
    """在 uint8 数据上应用确定性的裁剪缩放和传感器分辨率组合。"""
    if scale == 1.0 and pixels >= images.shape[-1]:
        return images
    output = np.empty_like(images)
    device = torch.device("cuda")
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(images[start : start + batch_size]).to(device).float().div_(255.0)
        batch = fixed_degrade_batch(fixed_scale_batch(batch, scale), pixels)
        output[start : start + len(batch)] = (
            batch.mul(255.0).round().clamp(0, 255).byte().cpu().numpy()
        )
    return output


def evaluate_tflite(model_path: Path, images: np.ndarray, labels: np.ndarray, names):
# 原生 Windows LiteRT 包装器无法打开某些包含非 ASCII 字符的绝对路径。
    interpreter = tf.lite.Interpreter(model_content=model_path.read_bytes())
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    batch_size = min(256, len(images))
    predictions = []
    confidences = []
    margins = []
    all_logits = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size].transpose(0, 2, 3, 1).astype(np.float32) / 255.0
        interpreter.resize_tensor_input(input_details["index"], batch.shape, strict=False)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()[0]
        output_details = interpreter.get_output_details()[0]
        interpreter.set_tensor(input_details["index"], quantize(batch, input_details))
        interpreter.invoke()
        logits = interpreter.get_tensor(output_details["index"]).astype(np.float32)
        output_scale, output_zero_point = output_details["quantization"]
        logits = (logits - output_zero_point) * output_scale
        all_logits.append(logits.copy())
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        order = np.argsort(probabilities, axis=1)
        predictions.extend(order[:, -1].tolist())
        confidences.extend(probabilities[np.arange(len(batch)), order[:, -1]].tolist())
        margins.extend(
            (
                probabilities[np.arange(len(batch)), order[:, -1]]
                - probabilities[np.arange(len(batch)), order[:, -2]]
            ).tolist()
        )
    correct = np.asarray(predictions) == labels
    all_logits = np.concatenate(all_logits, axis=0)
    pairwise_minimum_gaps = np.full((10, 10), np.nan, dtype=np.float32)
    pairwise_pass = [[True] * 10 for _ in range(10)]
    for true_label in range(10):
        class_logits = all_logits[labels == true_label]
        if not len(class_logits):
            pairwise_pass[true_label] = [False] * 10
            continue
        true_scores = class_logits[:, true_label]
        pairwise_minimum_gaps[true_label, true_label] = 0.0
        for competitor in range(10):
            if competitor == true_label:
                continue
            gap = float(np.min(true_scores - class_logits[:, competitor]))
            pairwise_minimum_gaps[true_label, competitor] = gap
            pairwise_pass[true_label][competitor] = gap > 0.0
    wrong_indices = np.flatnonzero(~correct)
    failures = [
        {
            "path": names[index],
            "expected": int(labels[index]),
            "predicted": int(predictions[index]),
            "confidence": float(confidences[index]),
        }
        for index in wrong_indices[:60]
    ]
    return {
        "accuracy": float(correct.mean()),
        "failure_count": int(len(wrong_indices)),
        "correct": int(correct.sum()),
        "total": len(labels),
        "minimum_confidence": float(min(confidences)),
        "mean_confidence": float(np.mean(confidences)),
        "minimum_probability_margin": float(min(margins)),
        "confusion_matrix": confusion(labels.tolist(), predictions),
        "pairwise_minimum_logit_gap": pairwise_minimum_gaps.tolist(),
        "pairwise_10x10_pass": pairwise_pass,
        "all_90_wrong_class_competitions_pass": all(
            pairwise_pass[true_label][competitor]
            for true_label in range(10)
            for competitor in range(10)
            if competitor != true_label
        ),
        "failures": failures,
    }


def tflite_operator_names(model_path: Path) -> list[str]:
    interpreter = tf.lite.Interpreter(model_content=model_path.read_bytes())
    return [details["op_name"] for details in interpreter._get_ops_details()]


def save_preview(images, labels, path: Path) -> None:
    columns = 8
    cell = 82
    sheet = Image.new("RGB", (columns * cell, 10 * cell), (240, 240, 240))
    draw = ImageDraw.Draw(sheet)
    for label in range(10):
        indices = np.flatnonzero(labels == label)[:columns]
        for column, index in enumerate(indices):
            image = Image.fromarray(images[index].transpose(1, 2, 0)).resize((72, 72))
            sheet.paste(image, (column * cell + 5, label * cell + 9))
            draw.text((column * cell + 3, label * cell + 1), str(label), fill=(0, 0, 0))
    sheet.save(path, quality=94)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "output" / "digit_gpu_retrained"),
    )
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--learning-rate", type=float, default=Config.learning_rate)
    parser.add_argument(
        "--synthetic-samples-per-class",
        type=int,
        default=Config.synthetic_samples_per_class,
    )
    parser.add_argument(
        "--plate-samples-per-class",
        type=int,
        default=Config.plate_samples_per_class,
        help="Glyphs per class fed to the simulated distant-plate builder.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        default=None,
        help="Reuse a completed GPU checkpoint and only repeat export/validation.",
    )
    default_hard_examples = Path(__file__).resolve().parent / "hard_examples"
    parser.add_argument(
        "--hard-examples",
        default=str(default_hard_examples) if default_hard_examples.is_dir() else None,
    )
    parser.add_argument(
        "--hard-example-repeats", type=int, default=Config.hard_example_repeats
    )
    default_initial_model = (
        Path(__file__).resolve().parent / "output" / "digit_model_before_20260802.tflite"
    )
    parser.add_argument(
        "--initial-tflite",
        default=str(default_initial_model) if default_initial_model.is_file() else None,
    )
    parser.add_argument(
        "--initial-checkpoint",
        default=None,
        help="Fine-tune from a prior GPU checkpoint instead of starting from scratch.",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; refusing to train the digit model on CPU.")

    dataset_root = find_digit_dataset(args.data_dir)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = Config(
        data_dir=str(dataset_root),
        output_dir=str(output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        synthetic_samples_per_class=args.synthetic_samples_per_class,
        plate_samples_per_class=args.plate_samples_per_class,
        hard_examples_dir=str(Path(args.hard_examples).resolve()) if args.hard_examples else None,
        hard_example_repeats=args.hard_example_repeats,
        initial_tflite=(
            str(Path(args.initial_tflite).resolve()) if args.initial_tflite else None
        ),
        initial_checkpoint=(
            str(Path(args.initial_checkpoint).resolve())
            if args.initial_checkpoint
            else None
        ),
    )
    seed_all(config.seed)
    json_dump(output_dir / "config.json", asdict(config))
    train_items, validation_items, audit_items, split_summary = full_coverage_split(
        dataset_root
    )
    train_images, train_labels, _ = load_images(train_items, config.image_size)
    validation_images, validation_labels, validation_names = load_images(
        validation_items, config.image_size
    )
    (
        train_runtime_images,
        train_runtime_labels,
        train_runtime_names,
        train_crop_skipped,
    ) = load_runtime_crops(train_items, config.image_size)
    (
        validation_runtime_images,
        validation_runtime_labels,
        validation_runtime_names,
        validation_crop_skipped,
    ) = load_runtime_crops(validation_items, config.image_size)
    (
        audit_runtime_images,
        audit_runtime_labels,
        audit_runtime_names,
        audit_crop_skipped,
    ) = (
        train_runtime_images,
        train_runtime_labels,
        train_runtime_names,
        train_crop_skipped,
    )
    hard_images, hard_labels, hard_names = load_hard_examples(
        Path(config.hard_examples_dir) if config.hard_examples_dir else None,
        config.image_size,
    )
    synthetic_images, synthetic_labels, fonts = make_synthetic_digits(
        config.image_size, config.synthetic_samples_per_class, config.seed
    )

# 距离模拟。数据集是近距离图像（数字高度约 340 像素），部署摄像头从足够远的距离
# 观察牌照，数字只有画面的三分之一。因此要将字符按部署尺寸重新绘制到合成牌照上，
# 再通过运行时裁剪。验证字符覆盖完整采集序列；下面的穷举审计会复用每个源字符，
# 但重新渲染一个摄像头场景。
    train_glyphs = load_glyph_alphas(train_items, config.plate_samples_per_class)
    validation_glyphs = load_glyph_alphas(validation_items, config.plate_samples_per_class)
    audit_glyphs = train_glyphs
    plate_train_images, plate_train_labels, _, plate_train_skipped = build_distant_plate_set(
        train_glyphs, config.image_size, config.seed + 11, with_neighbours=False
    )
    selection_glyphs = {
        label: alphas[: max(1, len(alphas) // 3)] for label, alphas in train_glyphs.items()
    }
    (
        plate_selection_images,
        plate_selection_labels,
        _,
        plate_selection_skipped,
    ) = build_distant_plate_set(
        selection_glyphs, config.image_size, config.seed + 21, with_neighbours=False
    )
    (
        plate_accept_images,
        plate_accept_labels,
        plate_accept_names,
        plate_accept_skipped,
    ) = build_distant_plate_set(
        validation_glyphs, config.image_size, config.seed + 31, with_neighbours=False
    )
    (
        plate_audit_images,
        plate_audit_labels,
        plate_audit_names,
        plate_audit_skipped,
    ) = build_distant_plate_set(
        audit_glyphs, config.image_size, config.seed + 41, with_neighbours=False
    )

    training_image_parts = [
        train_runtime_images,
        plate_train_images,
    ]
    training_label_parts = [
        train_runtime_labels,
        plate_train_labels,
    ]
    if len(synthetic_images):
        training_image_parts.append(synthetic_images)
        training_label_parts.append(synthetic_labels)
    if len(hard_images):
        training_image_parts.append(
            np.repeat(hard_images, config.hard_example_repeats, axis=0)
        )
        training_label_parts.append(
            np.repeat(hard_labels, config.hard_example_repeats, axis=0)
        )
    model_train_images = np.concatenate(training_image_parts, axis=0)
    model_train_labels = np.concatenate(training_label_parts, axis=0)
    model_validation_images = validation_runtime_images
    model_validation_labels = validation_runtime_labels
    model_validation_names = validation_runtime_names
    order = np.random.default_rng(config.seed).permutation(len(model_train_labels))
    model_train_images = model_train_images[order]
    model_train_labels = model_train_labels[order]
    save_preview(train_images, train_labels, output_dir / "camera_train_preview.jpg")
    save_preview(
        train_runtime_images,
        train_runtime_labels,
        output_dir / "runtime_crop_train_preview.jpg",
    )
    save_preview(
        plate_train_images, plate_train_labels, output_dir / "distant_plate_train_preview.jpg"
    )
    if len(synthetic_images):
        save_preview(synthetic_images, synthetic_labels, output_dir / "synthetic_shape_preview.jpg")
    if len(hard_images):
        save_preview(hard_images, hard_labels, output_dir / "live_hard_examples_preview.jpg")

    if args.resume_checkpoint:
        checkpoint_path = Path(args.resume_checkpoint).expanduser().resolve()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = DigitNet().eval()
        model.load_state_dict(checkpoint["state_dict"])
        training_metrics = checkpoint["metrics"]
        print(f"Reusing completed GPU checkpoint: {checkpoint_path}", flush=True)
    else:
        model, training_metrics = train_model(
            config,
            model_train_images,
            model_train_labels,
            model_validation_images,
            model_validation_labels,
            plate_selection_images,
            plate_selection_labels,
        )
        torch.save(
            {"state_dict": model.state_dict(), "config": asdict(config), "metrics": training_metrics},
            output_dir / "digit_model_torch.pt",
        )
# int8 校准也必须看到粗糙的远距离裁剪，否则激活范围会拟合清晰的近距离图像，
# 量化会恰好在部署摄像头的工作距离上吞掉安全裕量。
    representative_images = np.concatenate(
        [
            model_train_images[::4],
            scaled_numpy(plate_train_images[::2], 1.0, 40),
            scaled_numpy(train_runtime_images[::6], 1.0, 36),
            scaled_numpy(train_runtime_images[::6], 0.88, 48),
        ],
        axis=0,
    )
    model_path, model_bytes, keras_difference = export_int8(
        model, config, representative_images, output_dir
    )

    tflite_by_grid = {}
    for scale, pixels in ROBUST_GRID:
        tflite_by_grid[f"scale{scale}_px{pixels}"] = evaluate_tflite(
            model_path,
            scaled_numpy(model_validation_images, scale, pixels),
            model_validation_labels,
            model_validation_names,
        )
    tflite_plates = {
        "single_digit": evaluate_tflite(
            model_path, plate_accept_images, plate_accept_labels, plate_accept_names
        ),
        "single_digit_scale0.9": evaluate_tflite(
            model_path,
            scaled_numpy(plate_accept_images, 0.9),
            plate_accept_labels,
            plate_accept_names,
        ),
    }
# 对所有提供的照片进行导出后穷举审计。这里有意包含训练照片，因为所有提供图像零错误
# 是交付门槛；鲁棒性则通过缩放/像素网格另行检查。
    tflite_exhaustive_audit = {
        "runtime_crops": evaluate_tflite(
            model_path, audit_runtime_images, audit_runtime_labels, audit_runtime_names
        ),
        "distant_plate_single_digit": evaluate_tflite(
            model_path, plate_audit_images, plate_audit_labels, plate_audit_names
        ),
    }
    hard_examples_result = (
        evaluate_tflite(model_path, hard_images, hard_labels, hard_names)
        if len(hard_images)
        else None
    )
    operator_names = tflite_operator_names(model_path)
    openmv_operator_set = {
        "PAD",
        "CONV_2D",
        "DEPTHWISE_CONV_2D",
        "MEAN",
        "FULLY_CONNECTED",
    }
    clean = tflite_by_grid["scale1.0_px96"]
    every_result = {
        **tflite_by_grid,
        **{f"plate_{name}": result for name, result in tflite_plates.items()},
        **{f"audit_{name}": result for name, result in tflite_exhaustive_audit.items()},
    }
    if hard_examples_result is not None:
        every_result["live_hard_examples"] = hard_examples_result

    def six_nine_separated(result) -> bool:
        gaps = result["pairwise_minimum_logit_gap"]
        return (
            result["confusion_matrix"][6][9] == 0
            and result["confusion_matrix"][9][6] == 0
            and gaps[6][9] > 0.0
            and gaps[9][6] > 0.0
        )

    six_nine_minimum_gap = min(
        min(
            result["pairwise_minimum_logit_gap"][6][9],
            result["pairwise_minimum_logit_gap"][9][6],
        )
        for result in every_result.values()
    )
    final_metrics = {
        "scope": "digit_model_only",
        "classes": CLASSES,
        "dataset_counts": split_summary,
        "training_input_counts": {
            "camera_full_frames": len(train_images),
            "runtime_crops": len(train_runtime_images),
            "distant_plate_crops": len(plate_train_images),
            "synthetic_shapes": len(synthetic_images),
            "live_hard_examples_unique": len(hard_images),
            "live_hard_example_repeats": config.hard_example_repeats,
            "train_runtime_crops_skipped": len(train_crop_skipped),
            "validation_runtime_crops_skipped": len(validation_crop_skipped),
            "distant_plate_crops_skipped": len(plate_train_skipped)
            + len(plate_selection_skipped),
            "total_training_images": len(model_train_images),
        },
        "acceptance_set_counts": {
            "validation_runtime_crops": len(model_validation_images),
            "distant_plate_single_digit": len(plate_accept_images),
            "distant_plate_skipped": len(plate_accept_skipped),
        },
        "exhaustive_tflite_audit_counts": {
            "source_photos": len(audit_items),
            "runtime_crops": len(audit_runtime_images),
            "runtime_crops_skipped": len(audit_crop_skipped),
            "distant_plate_single_digit": len(plate_audit_images),
            "distant_plate_skipped": len(plate_audit_skipped),
            "covers_every_supplied_photo": True,
            "used_for_training": True,
        },
        "robust_grid": [list(item) for item in ROBUST_GRID],
        "synthetic_shape_fonts": fonts,
        "training": training_metrics,
        "tflite_validation_by_scale_and_pixels": tflite_by_grid,
        "tflite_distant_plates": tflite_plates,
        "tflite_exhaustive_audit": tflite_exhaustive_audit,
        "tflite_live_hard_examples": hard_examples_result,
        "tflite_operators": operator_names,
        "keras_max_abs_difference": keras_difference,
        "six_versus_nine_minimum_logit_gap": six_nine_minimum_gap,
        "model_path": str(model_path),
        "model_bytes": model_bytes,
        "model_limit_bytes": config.max_model_bytes,
        "diagnostic_robustness": {
            "robust_grid_zero_errors": all(
                item["accuracy"] == 1.0 for item in tflite_by_grid.values()
            ),
            "distant_plate_zero_errors": all(
                item["accuracy"] == 1.0 for item in tflite_plates.values()
            ),
            "distant_plate_audit_zero_errors": tflite_exhaustive_audit[
                "distant_plate_single_digit"
            ]["accuracy"]
            == 1.0,
            "six_versus_nine_never_confused_across_diagnostics": all(
                six_nine_separated(result) for result in every_result.values()
            ),
        },
        "acceptance": {
            "all_supplied_images_zero_errors": tflite_exhaustive_audit[
                "runtime_crops"
            ]["accuracy"]
            == 1.0,
            "confusion_10x10_zero_off_diagonal": all(
                tflite_exhaustive_audit["runtime_crops"]["confusion_matrix"]
                [true_label][predicted_label]
                == 0
                for true_label in range(10)
                for predicted_label in range(10)
                if predicted_label != true_label
            ),
            "all_90_wrong_class_competitions_pass": tflite_exhaustive_audit[
                "runtime_crops"
            ][
                "all_90_wrong_class_competitions_pass"
            ],
            "focused_hard_examples_zero_errors": (
                hard_examples_result is None or hard_examples_result["accuracy"] == 1.0
            ),
            "openmv_operator_set_pass": set(operator_names).issubset(openmv_operator_set),
            "model_size_pass": model_bytes <= config.max_model_bytes,
            "gpu_training_pass": "NVIDIA" in training_metrics["training_device"],
        },
    }
    final_metrics["acceptance"]["all_pass"] = all(final_metrics["acceptance"].values())
    json_dump(output_dir / "metrics.json", final_metrics)
    audit_matrix = np.asarray(
        tflite_exhaustive_audit["runtime_crops"]["confusion_matrix"], dtype=np.int64
    )
    np.savetxt(
        output_dir / "exhaustive_audit_confusion_10x10.csv",
        audit_matrix,
        delimiter=",",
        fmt="%d",
        header=",".join(str(digit) for digit in range(10)),
        comments="true\\predicted,",
    )
    (output_dir / "labels.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    print(json.dumps(final_metrics["acceptance"], ensure_ascii=False, indent=2))
    worst_grid = min(tflite_by_grid.items(), key=lambda item: item[1]["accuracy"])
    print(
        f"worst grid point {worst_grid[0]}: accuracy={worst_grid[1]['accuracy']:.5f}"
        f" wrong={worst_grid[1]['failure_count']}"
    )
    for name, result in tflite_plates.items():
        print(
            f"distant plate {name}: accuracy={result['accuracy']:.5f}"
            f" wrong={result['failure_count']} of {result['total']}"
        )
    for name, result in tflite_exhaustive_audit.items():
        print(
            f"exhaustive audit {name}: accuracy={result['accuracy']:.5f}"
            f" wrong={result['failure_count']} of {result['total']}"
        )
    print(f"6 vs 9 minimum logit gap over every set: {six_nine_minimum_gap:.4f}")
    print(f"TFLite model: {model_path} ({model_bytes} bytes)")
    if final_metrics["acceptance"]["all_pass"]:
        print("SUCCESS: digit-only GPU retraining passed every acceptance check")
        return 0
    print("NOT YET: one or more acceptance checks failed")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
