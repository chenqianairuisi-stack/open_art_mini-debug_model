"""使用完整的 OpenMV ROI 图像和数字形状训练数字分类器。

源文件夹包含三个 ROI 采集会话：近距离、远距离正面和侧面视角。
完整图像是分类器输入；紧致字符裁剪仅用于合成与标签无关的新背景。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict, deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import number_train as base


IMAGE_SIZE = 96
MAX_MODEL_BYTES = 600 * 1024
SESSION_NAMES = {
    (434, 383): "near",
    (459, 380): "near",
    (586, 451): "distant_front",
    (189, 419): "side_view",
}


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def build_session_split(root: Path, holdout_fraction: float = 0.16):
    """从每个采集会话中留出一段连续的中间区块。"""
    all_items: list[tuple[Path, int]] = []
    candidate_train_paths: set[Path] = set()
    holdout_paths: set[Path] = set()
    sessions: dict[str, list[int]] = defaultdict(list)
    summary = {}

    for label, class_name in enumerate(base.CLASSES):
        paths = base.image_files(root / class_name)
        grouped: dict[tuple[int, int], list[Path]] = defaultdict(list)
        for path in paths:
            grouped[image_size(path)].append(path)

        class_summary = {}
        for size, group in grouped.items():
            group.sort()
            session = SESSION_NAMES.get(size, f"{size[0]}x{size[1]}")
            if len(group) < 8:
                training = group
                holdout = []
            else:
                count = max(1, round(len(group) * holdout_fraction))
                start = (len(group) - count) // 2
                holdout = group[start : start + count]
                training = group[:start] + group[start + count :]
            candidate_train_paths.update(training)
            holdout_paths.update(holdout)
            class_summary[session] = {
                "size": list(size),
                "total": len(group),
                "candidate_train": len(training),
                "continuous_holdout": len(holdout),
                "holdout_first": holdout[0].name if holdout else None,
                "holdout_last": holdout[-1].name if holdout else None,
            }
        summary[class_name] = class_summary
        all_items.extend((path, label) for path in paths)

    train_indices = [
        index for index, (path, _) in enumerate(all_items) if path in candidate_train_paths
    ]
    holdout_indices = [
        index for index, (path, _) in enumerate(all_items) if path in holdout_paths
    ]
    session_indices: dict[str, list[int]] = defaultdict(list)
    for index, (path, _) in enumerate(all_items):
        size = image_size(path)
        session_indices[SESSION_NAMES.get(size, f"{size[0]}x{size[1]}")].append(index)
    return all_items, train_indices, holdout_indices, session_indices, summary


def connected_components(mask: np.ndarray):
    """以像素坐标数组返回 8 连通组件。"""
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=np.bool_)
    components = []
    for start_y, start_x in np.argwhere(mask):
        if seen[start_y, start_x]:
            continue
        queue = deque([(int(start_y), int(start_x))])
        seen[start_y, start_x] = True
        ys = []
        xs = []
        while queue:
            y, x = queue.pop()
            ys.append(y)
            xs.append(x)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and mask[ny, nx]
                        and not seen[ny, nx]
                    ):
                        seen[ny, nx] = True
                        queue.append((ny, nx))
        components.append((np.asarray(ys), np.asarray(xs)))
    return components


def extract_digit_alpha(path: Path, working_long_side: int = 192) -> np.ndarray | None:
    """仅从 ROI 采集图像中提取连通的中性深色数字笔画。"""
    with Image.open(path) as source:
        source = source.convert("RGB")
        scale = working_long_side / max(source.size)
        size = (
            max(16, round(source.width * scale)),
            max(16, round(source.height * scale)),
        )
        pixels = np.asarray(source.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)

    maximum = pixels.max(axis=2)
    minimum = pixels.min(axis=2)
    gray = pixels.mean(axis=2)
    height, width = gray.shape
    raw_mask = (maximum < 92.0) & ((maximum - minimum) < 44.0)
    margin_x = max(1, round(width * 0.035))
    margin_y = max(1, round(height * 0.025))
    raw_mask[:margin_y] = False
    raw_mask[height - margin_y :] = False
    raw_mask[:, :margin_x] = False
    raw_mask[:, width - margin_x :] = False

# 在选择连通组件前连接抗锯齿造成的断裂。
    joined = np.asarray(
        Image.fromarray(raw_mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))
    ) > 0
    center_x = width / 2.0
    center_y = height / 2.0
    candidates = []
    for ys, xs in connected_components(joined):
        if len(xs) < 18:
            continue
        x0, x1 = int(xs.min()), int(xs.max() + 1)
        y0, y1 = int(ys.min()), int(ys.max() + 1)
        box_w, box_h = x1 - x0, y1 - y0
        if box_h < height * 0.055 or box_h > height * 0.99:
            continue
        if box_w < 2 or box_w > width * 0.82:
            continue
        component_x = (x0 + x1) / 2.0
        component_y = (y0 + y1) / 2.0
        distance = math.sqrt(
            ((component_x - center_x) / max(1.0, width)) ** 2
            + ((component_y - center_y) / max(1.0, height)) ** 2
        )
        if distance > 0.46:
            continue
        fill_ratio = len(xs) / max(1.0, box_w * box_h)
        if fill_ratio > 0.72:
            continue
        mean_darkness = float(gray[ys, xs].mean())
# 数字笔画通常是较高且接近中心的组件。宽大的水平牌照/背景条带
# 会受到较强的宽高比惩罚。
        aspect_penalty = 1.0 + max(0.0, box_w / max(1.0, box_h) - 0.95) * 8.0
        darkness_weight = max(0.25, (118.0 - mean_darkness) / 90.0)
        score = (
            box_h
            * math.sqrt(len(xs))
            * (1.0 - distance) ** 2
            * darkness_weight
            / aspect_penalty
        )
        candidates.append((score, x0, y0, x1, y1, ys, xs))

    if not candidates:
        return None
    _, x0, y0, x1, y1, ys, xs = max(candidates, key=lambda item: item[0])
    component = np.zeros((height, width), dtype=np.uint8)
    component[ys, xs] = 255
    component = np.asarray(
        Image.fromarray(component).filter(ImageFilter.MaxFilter(3)), dtype=np.float32
    ) / 255.0
    ink = np.clip((118.0 - gray) / 78.0, 0.0, 1.0) * component
    ink = ink[y0:y1, x0:x1]
    if ink.size == 0 or float((ink > 0.35).sum()) < 12:
        return None
    return ink.astype(np.float32)


def normalized_alpha_feature(alpha: np.ndarray, size: int = 32) -> np.ndarray:
    """在比较同类离群样本前归一化位置和缩放比例。"""
    limit = size - 4
    scale = min(limit / alpha.shape[0], limit / alpha.shape[1])
    resized = Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8)).resize(
        (
            max(1, round(alpha.shape[1] * scale)),
            max(1, round(alpha.shape[0] * scale)),
        ),
        Image.Resampling.BILINEAR,
    )
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    feature = np.asarray(canvas, dtype=np.float32).reshape(-1) / 255.0
    norm = float(np.linalg.norm(feature))
    return feature / max(norm, 1.0e-6)


def collect_alphas(items, samples_per_class: int, source_sessions=("near",)):
    grouped: dict[int, dict[tuple[int, int], list[Path]]] = {
        label: defaultdict(list) for label in range(10)
    }
    for path, label in items:
        size = image_size(path)
        session = SESSION_NAMES.get(size, f"{size[0]}x{size[1]}")
        if source_sessions is None or session in source_sessions:
            grouped[label][size].append(path)

    candidates: dict[int, list[tuple[np.ndarray, Path]]] = {
        label: [] for label in range(10)
    }
    failures = []
    for label in range(10):
        size_groups = grouped[label]
        per_group = max(1, math.ceil(samples_per_class / max(1, len(size_groups))))
        selected = []
        for paths in size_groups.values():
            paths.sort()
            indices = np.linspace(0, len(paths) - 1, min(per_group, len(paths)), dtype=np.int64)
            selected.extend(paths[int(index)] for index in indices)
        for path in selected:
            alpha = extract_digit_alpha(path)
            if alpha is None:
                failures.append(str(path))
            else:
                candidates[label].append((alpha, path))
        if not candidates[label]:
            raise RuntimeError(f"No usable digit shapes extracted for class {label}")

    values: dict[int, list[np.ndarray]] = {label: [] for label in range(10)}
    for label, items_with_paths in candidates.items():
        if len(items_with_paths) < 6:
            values[label] = [alpha for alpha, _ in items_with_paths]
            continue
        features = np.stack(
            [normalized_alpha_feature(alpha) for alpha, _ in items_with_paths]
        )
        similarities = features @ features.T
        template = np.median(features, axis=0)
        template /= max(float(np.linalg.norm(template)), 1.0e-6)
        template_scores = features @ template
        log_aspects = np.asarray(
            [math.log(alpha.shape[1] / max(1, alpha.shape[0])) for alpha, _ in items_with_paths]
        )
        densities = np.asarray(
            [float((alpha > 0.35).mean()) for alpha, _ in items_with_paths]
        )
        median_aspect = float(np.median(log_aspects))
        median_density = float(np.median(densities))
        aspect_mad = float(np.median(np.abs(log_aspects - median_aspect)))
        density_mad = float(np.median(np.abs(densities - median_density)))
        neighbour_count = min(8, len(features) - 1)
        neighbour_scores = []
        for index in range(len(features)):
            row = np.delete(similarities[index], index)
            nearest = np.partition(row, -neighbour_count)[-neighbour_count:]
            neighbour_scores.append(float(nearest.mean()))
        neighbour_cutoff = max(0.56, float(np.percentile(neighbour_scores, 15.0)))
        template_cutoff = max(0.46, float(np.percentile(template_scores, 24.0)))
        aspect_tolerance = max(0.32, 3.5 * aspect_mad)
        density_tolerance = max(0.16, 3.5 * density_mad)
        for index, ((alpha, path), neighbour_score) in enumerate(
            zip(items_with_paths, neighbour_scores)
        ):
            shape_pass = (
                neighbour_score >= neighbour_cutoff
                and float(template_scores[index]) >= template_cutoff
                and abs(float(log_aspects[index]) - median_aspect) <= aspect_tolerance
                and abs(float(densities[index]) - median_density) <= density_tolerance
            )
            if shape_pass:
                values[label].append(alpha)
            else:
                failures.append(
                    "shape_outlier "
                    f"neighbour={neighbour_score:.4f} "
                    f"template={float(template_scores[index]):.4f} "
                    f"aspect={float(log_aspects[index]):.4f} "
                    f"density={float(densities[index]):.4f}: {path}"
                )
        if not values[label]:
            raise RuntimeError(f"Shape consistency rejected every class {label} glyph")
    return values, failures


def textured_background(rng: np.random.Generator, size: int) -> Image.Image:
    base_color = rng.integers(25, 230, 3).astype(np.float32)
    low = rng.normal(0.0, 18.0, (12, 12, 3)).astype(np.float32) + base_color
    low = np.clip(low, 0.0, 255.0).astype(np.uint8)
    background = Image.fromarray(low).resize((size, size), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(background)
    for _ in range(int(rng.integers(2, 7))):
        x0 = int(rng.integers(-size // 3, size))
        y0 = int(rng.integers(-size // 3, size))
        x1 = x0 + int(rng.integers(size // 8, size))
        y1 = y0 + int(rng.integers(size // 14, size // 2 + 1))
        color = tuple(int(v) for v in rng.integers(20, 245, 3))
        draw.rectangle((x0, y0, x1, y1), fill=color)
    return background


def render_shape_canvas(alpha: np.ndarray, rng: np.random.Generator, size: int = IMAGE_SIZE):
    canvas = textured_background(rng, size)
    draw = ImageDraw.Draw(canvas)

    digit_height = int(round(size * float(rng.uniform(0.20, 0.90))))
    original_aspect = alpha.shape[1] / max(1, alpha.shape[0])
    squeeze = float(rng.uniform(0.30, 1.35))
    digit_width = max(2, int(round(digit_height * original_aspect * squeeze)))
    digit_width = min(digit_width, round(size * 0.72))
    center_x = int(round(size * float(rng.uniform(0.18, 0.82))))
    center_y = int(round(size * float(rng.uniform(0.38, 0.62))))

# 使用随机化的浅色牌照承载数字，但每个类别和每个样本都会独立采样其几何形状与纹理。
    panel_margin_x = int(rng.integers(max(2, digit_width // 5), max(4, size // 2)))
    panel_margin_y = int(rng.integers(max(2, digit_height // 10), max(4, size // 3)))
    panel_x0 = max(-size // 3, center_x - digit_width // 2 - panel_margin_x)
    panel_x1 = min(size + size // 3, center_x + digit_width // 2 + panel_margin_x)
    panel_y0 = max(-size // 3, center_y - digit_height // 2 - panel_margin_y)
    panel_y1 = min(size + size // 3, center_y + digit_height // 2 + panel_margin_y)
    light = int(rng.integers(145, 256))
    tint = rng.integers(-16, 17, 3)
    panel_color = tuple(int(np.clip(light + value, 0, 255)) for value in tint)
    slant = int(rng.integers(-size // 5, size // 5 + 1))
    draw.polygon(
        (
            (panel_x0, panel_y0),
            (panel_x1, panel_y0 + slant),
            (panel_x1, panel_y1 - slant),
            (panel_x0, panel_y1),
        ),
        fill=panel_color,
    )

    alpha_image = Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8))
    alpha_image = alpha_image.resize((digit_width, digit_height), Image.Resampling.BILINEAR)
    angle = float(rng.uniform(-7.0, 7.0))
    alpha_image = alpha_image.rotate(angle, Image.Resampling.BILINEAR, expand=True)
    left = center_x - alpha_image.width // 2
    top = center_y - alpha_image.height // 2
    ink_level = int(rng.integers(0, 58))
    ink_tint = tuple(int(np.clip(ink_level + v, 0, 80)) for v in rng.integers(-8, 9, 3))
    ink = Image.new("RGB", alpha_image.size, ink_tint)
    canvas.paste(ink, (left, top), alpha_image)

    if rng.random() < 0.35:
        canvas = canvas.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.15, 0.8))))
    pixels = np.asarray(canvas, dtype=np.float32)
    pixels += rng.normal(0.0, float(rng.uniform(0.5, 5.0)), pixels.shape)
    pixels = np.clip(pixels, 0.0, 255.0)
    pixels[:, :, 0] = np.round(pixels[:, :, 0] / 8.0) * 8.0
    pixels[:, :, 1] = np.round(pixels[:, :, 1] / 4.0) * 4.0
    pixels[:, :, 2] = np.round(pixels[:, :, 2] / 8.0) * 8.0
    return np.clip(pixels, 0, 255).astype(np.uint8).transpose(2, 0, 1)


def perspective_coefficients(destination, source):
    """返回 PIL 使用的输出到输入透视变换系数。"""
    matrix = []
    values = []
    for (x, y), (u, v) in zip(destination, source):
        matrix.append((x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y))
        matrix.append((0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y))
        values.extend((u, v))
    return tuple(np.linalg.solve(np.asarray(matrix), np.asarray(values)).tolist())


def render_oblique_canvas(
    alpha: np.ndarray,
    rng: np.random.Generator,
    direction: int,
    size: int = IMAGE_SIZE,
):
    """从平面数字牌照的任一侧渲染同一个竖直字符。"""
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")

    background = textured_background(rng, size).convert("RGBA")
    plate_light = int(rng.integers(142, 246))
    tint = rng.integers(-15, 16, 3)
    plate_color = tuple(int(np.clip(plate_light + value, 0, 255)) for value in tint)
    plane = Image.new("RGBA", (size, size), plate_color + (255,))
    plane_pixels = np.asarray(plane, dtype=np.int16).copy()
    row_wave = np.sin(np.linspace(0.0, float(rng.uniform(8.0, 22.0)) * math.pi, size))
    row_wave = np.round(row_wave[:, None, None] * float(rng.uniform(0.0, 5.0)))
    plane_pixels[:, :, :3] = np.clip(plane_pixels[:, :, :3] + row_wave, 0, 255)
    plane = Image.fromarray(plane_pixels.astype(np.uint8), "RGBA")

    digit_height = int(round(size * float(rng.uniform(0.58, 0.90))))
    original_aspect = alpha.shape[1] / max(1, alpha.shape[0])
    digit_width = max(
        2,
        int(round(digit_height * original_aspect * float(rng.uniform(0.82, 1.14)))),
    )
    digit_width = min(digit_width, round(size * 0.60))
    alpha_image = Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8))
    alpha_image = alpha_image.resize((digit_width, digit_height), Image.Resampling.BILINEAR)
    alpha_image = alpha_image.rotate(
        float(rng.uniform(-3.5, 3.5)), Image.Resampling.BILINEAR, expand=True
    )
    center_x = int(round(size * float(rng.uniform(0.40, 0.68))))
    center_y = int(round(size * float(rng.uniform(0.46, 0.56))))
    ink_level = int(rng.integers(0, 52))
    ink = Image.new("RGBA", alpha_image.size, (ink_level, ink_level, ink_level, 255))
    plane.paste(
        ink,
        (center_x - alpha_image.width // 2, center_y - alpha_image.height // 2),
        alpha_image,
    )

    near_x = float(rng.uniform(-0.24, 0.10)) * size
    far_x = float(rng.uniform(0.68, 1.08)) * size
    near_top = float(rng.uniform(-0.12, 0.08)) * size
    near_bottom = float(rng.uniform(0.92, 1.13)) * size
    far_inset_top = float(rng.uniform(0.08, 0.30)) * size
    far_inset_bottom = float(rng.uniform(0.08, 0.30)) * size
    if direction < 0:
        destination = (
            (near_x, near_top),
            (far_x, far_inset_top),
            (far_x, size - far_inset_bottom),
            (near_x, near_bottom),
        )
    else:
        destination = (
            (size - far_x, far_inset_top),
            (size - near_x, near_top),
            (size - near_x, near_bottom),
            (size - far_x, size - far_inset_bottom),
        )
    source = ((0.0, 0.0), (size - 1.0, 0.0), (size - 1.0, size - 1.0), (0.0, size - 1.0))
    coefficients = perspective_coefficients(destination, source)
    warped = plane.transform(
        (size, size),
        Image.Transform.PERSPECTIVE,
        coefficients,
        Image.Resampling.BILINEAR,
        fillcolor=(0, 0, 0, 0),
    )
    background.alpha_composite(warped)
    canvas = background.convert("RGB")
    if rng.random() < 0.45:
        canvas = canvas.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.15, 0.75))))
    pixels = np.asarray(canvas, dtype=np.float32)
    pixels += rng.normal(0.0, float(rng.uniform(0.5, 4.5)), pixels.shape)
    pixels = np.clip(pixels, 0.0, 255.0)
    pixels[:, :, 0] = np.round(pixels[:, :, 0] / 8.0) * 8.0
    pixels[:, :, 1] = np.round(pixels[:, :, 1] / 4.0) * 4.0
    pixels[:, :, 2] = np.round(pixels[:, :, 2] / 8.0) * 8.0
    return np.clip(pixels, 0, 255).astype(np.uint8).transpose(2, 0, 1)


def build_shape_set(alphas, samples_per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    images = np.empty((samples_per_class * 10, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    labels = np.empty((samples_per_class * 10,), dtype=np.int64)
    cursor = 0
    for label in range(10):
        pool = alphas[label]
        for _ in range(samples_per_class):
            alpha = pool[int(rng.integers(len(pool)))]
            images[cursor] = render_shape_canvas(alpha, rng)
            labels[cursor] = label
            cursor += 1
    order = rng.permutation(len(labels))
    return images[order], labels[order]


def build_oblique_set(alphas, samples_per_class_per_direction: int, seed: int):
    rng = np.random.default_rng(seed)
    count = samples_per_class_per_direction * 20
    images = np.empty((count, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    labels = np.empty((count,), dtype=np.int64)
    directions = np.empty((count,), dtype=np.int8)
    cursor = 0
    for label in range(10):
        pool = alphas[label]
        for direction in (-1, 1):
            for _ in range(samples_per_class_per_direction):
                alpha = pool[int(rng.integers(len(pool)))]
                images[cursor] = render_oblique_canvas(alpha, rng, direction)
                labels[cursor] = label
                directions[cursor] = direction
                cursor += 1
    order = rng.permutation(len(labels))
    return images[order], labels[order], directions[order]


def train_stage(
    model: nn.Module,
    train_images: np.ndarray,
    train_labels: np.ndarray,
    real_validation_images: np.ndarray,
    real_validation_labels: np.ndarray,
    shape_validation_images: np.ndarray,
    shape_validation_labels: np.ndarray,
    oblique_validation_images: np.ndarray,
    oblique_validation_labels: np.ndarray,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    stage_name: str,
):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    device = torch.device("cuda")
    model = model.to(device)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_images), torch.from_numpy(train_labels)),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
    )
    real_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(real_validation_images),
            torch.from_numpy(real_validation_labels),
        ),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
    )
    shape_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(shape_validation_images),
            torch.from_numpy(shape_validation_labels),
        ),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
    )
    oblique_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(oblique_validation_images),
            torch.from_numpy(oblique_validation_labels),
        ),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
    )
    counts = np.bincount(train_labels, minlength=10).astype(np.float32)
    class_weights = torch.from_numpy(counts.sum() / (10.0 * counts)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.01)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1.5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=learning_rate * 0.025
    )
    scaler = torch.amp.GradScaler("cuda")
    best_state = None
    best_metrics = None
    best_score = -math.inf
    started = time.time()

    print(f"{stage_name}: GPU={torch.cuda.get_device_name(0)} samples={len(train_labels)}")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True).float().div_(255.0)
            labels = labels.to(device, non_blocking=True)
            clean = images
            augmented = base.augment_camera_batch(images)
            clean_mask = torch.rand((len(images), 1, 1, 1), device=device) < 0.18
            images = torch.where(clean_mask, clean, augmented)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(images)
                cross_entropy = criterion(logits, labels)
                true_logits = logits.gather(1, labels[:, None])
                gaps = true_logits - logits
                own = F.one_hot(labels, num_classes=10).bool()
                margin_loss = F.relu(4.0 - gaps.masked_fill(own, 1.0e4)).sum(1).mean() / 9.0
                loss = cross_entropy + 0.15 * margin_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(labels)
            seen += len(labels)
        scheduler.step()

        check = epoch == 1 or epoch % 4 == 0 or epoch > epochs - 8
        if check:
            real = base.evaluate(model, real_loader, device)
            shape = base.evaluate(model, shape_loader, device)
            oblique = base.evaluate(model, oblique_loader, device)
            score = (
                300.0 * real["accuracy"]
                + 180.0 * shape["accuracy"]
                + 300.0 * oblique["accuracy"]
            )
            score += min(real["minimum_probability_margin"], 0.2)
            if score > best_score:
                best_score = score
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                best_metrics = {
                    "stage": stage_name,
                    "epoch": epoch,
                    "loss": total_loss / seen,
                    "real": real,
                    "random_background_shape": shape,
                    "oblique_shape": oblique,
                    "score": score,
                }
            print(
                f"{stage_name} epoch {epoch:03d} loss={total_loss / seen:.5f} "
                f"real={real['accuracy']:.5f} shape={shape['accuracy']:.5f} "
                f"oblique={oblique['accuracy']:.5f}",
                flush=True,
            )
        else:
            print(
                f"{stage_name} epoch {epoch:03d} loss={total_loss / seen:.5f}",
                flush=True,
            )
    if best_state is None:
        raise RuntimeError(f"{stage_name} did not create a checkpoint")
    model.load_state_dict(best_state)
    best_metrics["seconds"] = round(time.time() - started, 3)
    return model.cpu().eval(), best_metrics


def session_tflite_metrics(model_path, images, labels, session_indices):
    results = {}
    for name, indices in session_indices.items():
        index = np.asarray(indices, dtype=np.int64)
        names = [f"{name}/{position}" for position in range(len(index))]
        results[name] = base.evaluate_tflite(model_path, images[index], labels[index], names)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "output" / "digit_shape_roi"),
    )
    parser.add_argument("--candidate-epochs", type=int, default=100)
    parser.add_argument("--final-epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--shape-train-per-class", type=int, default=1400)
    parser.add_argument("--shape-validation-per-class", type=int, default=450)
    parser.add_argument("--shape-audit-per-class", type=int, default=700)
    parser.add_argument("--oblique-train-per-class-direction", type=int, default=1200)
    parser.add_argument("--oblique-validation-per-class-direction", type=int, default=250)
    parser.add_argument("--oblique-audit-per-class-direction", type=int, default=400)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--hard-mine-oblique-seed-offset", type=int, default=None)
    parser.add_argument("--oblique-audit-seed-offset", type=int, default=1000)
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()

    seed = 20260811
    base.seed_all(seed)
    random.seed(seed)
    root = base.find_digit_dataset(args.data_dir)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_items, train_indices, holdout_indices, session_indices, split_summary = (
        build_session_split(root)
    )
    print(
        f"complete ROI images={len(all_items)} candidate_train={len(train_indices)} "
        f"continuous_holdout={len(holdout_indices)}",
        flush=True,
    )
    all_images, all_labels, all_names = base.load_images(all_items, IMAGE_SIZE)
    candidate_items = [all_items[index] for index in train_indices]
    candidate_alphas, alpha_failures = collect_alphas(candidate_items, 90)
    print(
        "shape counts="
        + str({label: len(values) for label, values in candidate_alphas.items()})
        + f" extraction_failures={len(alpha_failures)}",
        flush=True,
    )
    shape_train_images, shape_train_labels = build_shape_set(
        candidate_alphas, args.shape_train_per_class, seed + 10
    )
    shape_validation_images, shape_validation_labels = build_shape_set(
        candidate_alphas, args.shape_validation_per_class, seed + 20
    )
    oblique_train_images, oblique_train_labels, _ = build_oblique_set(
        candidate_alphas, args.oblique_train_per_class_direction, seed + 30
    )
    oblique_validation_images, oblique_validation_labels, _ = build_oblique_set(
        candidate_alphas, args.oblique_validation_per_class_direction, seed + 40
    )
    hard_mine_images = None
    hard_mine_labels = None
    all_alphas = None
    final_alpha_failures = None
    if args.hard_mine_oblique_seed_offset is not None:
        all_alphas, final_alpha_failures = collect_alphas(all_items, 100)
        hard_mine_images, hard_mine_labels, _ = build_oblique_set(
            all_alphas,
            args.oblique_audit_per_class_direction,
            seed + args.hard_mine_oblique_seed_offset,
        )
    base.save_preview(all_images, all_labels, output_dir / "complete_roi_preview.jpg")
    base.save_preview(
        shape_train_images, shape_train_labels, output_dir / "shape_random_background_preview.jpg"
    )
    base.save_preview(
        oblique_train_images, oblique_train_labels, output_dir / "oblique_both_sides_preview.jpg"
    )
    (output_dir / "split_summary.json").write_text(
        json.dumps(split_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "alpha_failures.txt").write_text(
        "\n".join(alpha_failures), encoding="utf-8"
    )
    if args.preview_only:
        print(f"Previews written under {output_dir}")
        return 0

    train_index = np.asarray(train_indices, dtype=np.int64)
    holdout_index = np.asarray(holdout_indices, dtype=np.int64)
    candidate_train_images = np.concatenate(
        (all_images[train_index], shape_train_images, oblique_train_images), axis=0
    )
    candidate_train_labels = np.concatenate(
        (all_labels[train_index], shape_train_labels, oblique_train_labels), axis=0
    )
    order = np.random.default_rng(seed).permutation(len(candidate_train_labels))
    candidate_train_images = candidate_train_images[order]
    candidate_train_labels = candidate_train_labels[order]

    model = base.DigitNet()
    if args.resume_checkpoint:
        checkpoint = torch.load(
            Path(args.resume_checkpoint).resolve(), map_location="cpu", weights_only=False
        )
        model.load_state_dict(checkpoint["state_dict"])
        candidate_metrics = dict(checkpoint.get("metrics", {}))
        candidate_metrics["resumed_from"] = str(Path(args.resume_checkpoint).resolve())
    else:
        model, candidate_metrics = train_stage(
            model,
            candidate_train_images,
            candidate_train_labels,
            all_images[holdout_index],
            all_labels[holdout_index],
            shape_validation_images,
            shape_validation_labels,
            oblique_validation_images,
            oblique_validation_labels,
            args.candidate_epochs,
            1.2e-3,
            args.batch_size,
            "candidate",
        )
    torch.save(
        {"state_dict": model.state_dict(), "metrics": candidate_metrics},
        output_dir / "candidate_shape_checkpoint.pt",
    )

# 最终低学习率拟合包含所有提供的 ROI，同时保留等量的背景随机化形状样本。
    final_train_images = np.concatenate(
        (all_images, shape_train_images, oblique_train_images), axis=0
    )
    final_train_labels = np.concatenate(
        (all_labels, shape_train_labels, oblique_train_labels), axis=0
    )
    if hard_mine_images is not None:
        final_train_images = np.concatenate((final_train_images, hard_mine_images), axis=0)
        final_train_labels = np.concatenate((final_train_labels, hard_mine_labels), axis=0)
    order = np.random.default_rng(seed + 1).permutation(len(final_train_labels))
    final_train_images = final_train_images[order]
    final_train_labels = final_train_labels[order]
    model, final_metrics = train_stage(
        model,
        final_train_images,
        final_train_labels,
        all_images,
        all_labels,
        shape_validation_images,
        shape_validation_labels,
        oblique_validation_images,
        oblique_validation_labels,
        args.final_epochs,
        3.5e-4,
        args.batch_size,
        "final",
    )
    torch.save(
        {"state_dict": model.state_dict(), "metrics": final_metrics},
        output_dir / "final_shape_checkpoint.pt",
    )

    representative_parts = [
        all_images[::5],
        shape_train_images[::4],
        oblique_train_images[::6],
    ]
    if hard_mine_images is not None:
        representative_parts.append(hard_mine_images[::4])
    representative = np.concatenate(representative_parts, axis=0)
    export_config = base.Config(
        data_dir=str(root),
        output_dir=str(output_dir),
        image_size=IMAGE_SIZE,
        max_model_bytes=MAX_MODEL_BYTES,
    )
    model_path, model_bytes, keras_difference = base.export_int8(
        model, export_config, representative, output_dir
    )

    all_result = base.evaluate_tflite(model_path, all_images, all_labels, all_names)
    holdout_names = [all_names[index] for index in holdout_indices]
    holdout_result = base.evaluate_tflite(
        model_path,
        all_images[holdout_index],
        all_labels[holdout_index],
        holdout_names,
    )
    by_session = session_tflite_metrics(model_path, all_images, all_labels, session_indices)

    if all_alphas is None:
        all_alphas, final_alpha_failures = collect_alphas(all_items, 100)
    shape_audit_images, shape_audit_labels = build_shape_set(
        all_alphas, args.shape_audit_per_class, seed + 900
    )
    shape_audit_names = [f"random_background/{index}" for index in range(len(shape_audit_labels))]
    shape_audit = base.evaluate_tflite(
        model_path, shape_audit_images, shape_audit_labels, shape_audit_names
    )
    oblique_audit_images, oblique_audit_labels, oblique_audit_directions = build_oblique_set(
        all_alphas,
        args.oblique_audit_per_class_direction,
        seed + args.oblique_audit_seed_offset,
    )
    oblique_audit_names = [
        f"oblique_{'left' if direction < 0 else 'right'}/{index}"
        for index, direction in enumerate(oblique_audit_directions)
    ]
    oblique_audit = base.evaluate_tflite(
        model_path, oblique_audit_images, oblique_audit_labels, oblique_audit_names
    )
    oblique_by_direction = {}
    for direction, name in ((-1, "left"), (1, "right")):
        indices = np.flatnonzero(oblique_audit_directions == direction)
        oblique_by_direction[name] = base.evaluate_tflite(
            model_path,
            oblique_audit_images[indices],
            oblique_audit_labels[indices],
            [oblique_audit_names[int(index)] for index in indices],
        )
    operators = base.tflite_operator_names(model_path)
    openmv_operators = {
        "PAD",
        "CONV_2D",
        "DEPTHWISE_CONV_2D",
        "MEAN",
        "FULLY_CONNECTED",
    }
    report = {
        "scope": "digit_model_only_complete_roi_shape_training",
        "gpu": torch.cuda.get_device_name(0),
        "hard_mine_oblique_seed_offset": args.hard_mine_oblique_seed_offset,
        "oblique_audit_seed_offset": args.oblique_audit_seed_offset,
        "split": split_summary,
        "candidate": candidate_metrics,
        "final": final_metrics,
        "tflite_all_supplied_roi_images": all_result,
        "tflite_continuous_session_holdout_after_final_fit": holdout_result,
        "tflite_by_roi_session": by_session,
        "tflite_unseen_random_background_shape_audit": shape_audit,
        "tflite_unseen_oblique_both_sides_audit": oblique_audit,
        "tflite_unseen_oblique_by_direction": oblique_by_direction,
        "shape_extraction_failures": final_alpha_failures,
        "model_bytes": model_bytes,
        "model_limit_bytes": MAX_MODEL_BYTES,
        "keras_max_abs_difference": keras_difference,
        "operators": operators,
        "acceptance": {
            "candidate_continuous_holdout_at_least_99_percent": candidate_metrics[
                "real"
            ]["accuracy"]
            >= 0.99,
            "all_supplied_roi_images_zero_errors": all_result["accuracy"] == 1.0,
            "each_roi_session_zero_errors": all(
                result["accuracy"] == 1.0 for result in by_session.values()
            ),
            "random_background_shape_accuracy_at_least_99_percent": shape_audit[
                "accuracy"
            ]
            >= 0.99,
            "oblique_both_sides_zero_errors": oblique_audit["accuracy"] == 1.0,
            "each_oblique_direction_zero_errors": all(
                result["accuracy"] == 1.0 for result in oblique_by_direction.values()
            ),
            "model_size_pass": model_bytes < MAX_MODEL_BYTES,
            "openmv_operator_set_pass": set(operators).issubset(openmv_operators),
            "gpu_training_pass": "NVIDIA" in torch.cuda.get_device_name(0),
        },
    }
    report["acceptance"]["all_pass"] = all(report["acceptance"].values())
    (output_dir / "shape_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["acceptance"], ensure_ascii=False, indent=2))
    print(
        f"all ROI: {all_result['correct']}/{all_result['total']} "
        f"shape audit: {shape_audit['correct']}/{shape_audit['total']} "
        f"oblique audit: {oblique_audit['correct']}/{oblique_audit['total']} "
        f"model={model_bytes} bytes"
    )
    for name, result in by_session.items():
        print(f"session {name}: {result['correct']}/{result['total']}")
    for name, result in oblique_by_direction.items():
        print(f"oblique {name}: {result['correct']}/{result['total']}")
    return 0 if report["acceptance"]["all_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
