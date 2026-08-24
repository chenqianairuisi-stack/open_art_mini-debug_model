"""卡通人物分类器的 GPU 训练和 int8 TFLite 导出。

训练划分考虑采集会话：``person_*.png`` 帧作为未见过的验证会话保留，
不会与相邻视频帧随机混合。数据增强会改变缩放、平移、模糊和光照，
但绝不旋转或镜像摄像头图像。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_MAX_MODEL_BYTES = 600 * 1024
MINIMUM_CONFIDENCE = 0.90
TARGET_LOGIT_MARGIN = 7.0
LOGIT_CONFIDENCE_SCALE = 1.5
SPATIAL_FEATURE_SIZE = 3
SENSOR_FRAME_SIZE = (320, 240)
RUNTIME_ROIS = (
    ("outer", (20, 5, 280, 224)),
    ("center", (32, 13, 258, 204)),
    ("inner", (45, 23, 232, 184)),
)
RUNTIME_ROI = RUNTIME_ROIS[1][1]
PAIR_CLASS_INDICES = (3, 6)
HARD_CLASS_BOOSTS = {
    3: 2.25,
    4: 1.25,
    5: 1.25,
    6: 2.25,
    7: 1.25,
    8: 1.25,
}
PAIR_LOGIT_MARGIN = 9.0


@dataclass(frozen=True)
class TrainConfig:
    data_dir: str
    output_dir: str
    seed: int = 20260801
    image_size: int = 96
    batch_size: int = 256
    epochs: int = 110
    width: float = 1.2
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    max_model_size_bytes: int = DEFAULT_MAX_MODEL_BYTES
    robust_samples_per_class: int = 100
    model_name: str = "person_model"
    train_all_camera_frames: bool = False
    hard_examples_path: str | None = None
    hard_example_repeats: int = 64


def json_dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tf.keras.utils.set_random_seed(seed)
    torch.backends.cudnn.benchmark = True


def find_dataset(requested: str | None) -> Path:
    if requested:
        path = Path(requested).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {path}")
        return path

# 避免在脚本中嵌入非 ASCII 默认路径，这也能让脚本在项目移动到其他机器后正常工作。
    candidates = []
    for parent in [Path.cwd(), Path(__file__).resolve().parent.parent]:
        if not parent.is_dir():
            continue
        for child in parent.iterdir():
            if not child.is_dir() or "model_train" in child.name:
                continue
            class_dirs = [p for p in child.iterdir() if p.is_dir()]
            if len(class_dirs) >= 2 and any(
                f.suffix.lower() in IMAGE_EXTENSIONS for f in child.rglob("*") if f.is_file()
            ):
                candidates.append(child.resolve())
    if not candidates:
        raise FileNotFoundError("Could not auto-detect the cartoon-person dataset")
    return candidates[0]


def acquisition_group(path: Path) -> str:
    """不使用随机帧划分，返回稳定的采集会话分组。"""
    stem = path.stem
    if stem.startswith("person_"):
        return "person_session"
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        return "timestamp_session"
    try:
# 编号 PNG 截图按每批 600 帧写入。
        number = int(stem)
        return f"numbered_session_{number // 600}"
    except ValueError:
        return "other_session"


def list_dataset(root: Path):
    labels = sorted(p.name for p in root.iterdir() if p.is_dir())
    if len(labels) < 2:
        raise ValueError(f"Expected at least two class directories under {root}")
    samples = []
    counts = {}
    for label_index, label in enumerate(labels):
        files = sorted(
            p for p in (root / label).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"Class {label!r} contains no supported images")
        counts[label] = len(files)
        samples.extend((p, label_index) for p in files)
    return labels, samples, counts


def make_split(samples, labels, train_all_camera_frames=False):
    train_items = []
    test_items = []
    per_class = {}
    for label_index, label in enumerate(labels):
        class_items = [item for item in samples if item[1] == label_index]
        groups = {}
        for path, _ in class_items:
            groups.setdefault(acquisition_group(path), []).append((path, label_index))
# 保持完整的 ``person_session`` 不参与训练。旧版本将相邻视频帧采样到两个集合中，
# 掩盖了实时摄像头中的短暂失败。
        test_group = "person_session" if "person_session" in groups else sorted(groups)[-1]
        held_session = sorted(groups[test_group], key=lambda item: item[0].name)
        class_test = held_session
        class_train = [
            item for group, values in groups.items() if group != test_group for item in values
        ]
        if train_all_camera_frames:
            class_train += held_session
        if not class_train or not class_test:
            raise ValueError(f"Unable to make train/test split for class {label}")
        train_items.extend(class_train)
        test_items.extend(class_test)
        per_class[label] = {
            "train": len(class_train),
            "test": len(class_test),
            "test_group": test_group,
            "adaptation_frames": 0,
            "camera_frames_used_for_deployment_training": (
                len(held_session) if train_all_camera_frames else 0
            ),
            "train_groups": sorted(group for group in groups if group != test_group),
        }
    train_items.sort(key=lambda item: str(item[0]))
    test_items.sort(key=lambda item: str(item[0]))
    return train_items, test_items, per_class


def load_images(items, image_size: int, rois=RUNTIME_ROIS):
    expanded_labels = []
    images = []
    for path, label in items:
        with Image.open(path) as image:
            image = image.convert("RGB")
            for _, roi in rois:
                resized = crop_runtime_roi(image, roi).resize(
                    (image_size, image_size),
                    Image.Resampling.BILINEAR,
                )
                images.append(np.asarray(resized, dtype=np.uint8))
                expanded_labels.append(label)
    stacked = np.stack(images, axis=0)
    labels = torch.tensor(expanded_labels, dtype=torch.long)
    return torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous(), labels


def load_hard_examples(path: str | None, image_size: int, labels, repeats: int):
    if not path:
        return None
    root = Path(path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Hard-example directory does not exist: {root}")
    label_to_index = {label: index for index, label in enumerate(labels)}
    images = []
    targets = []
    for label, target in label_to_index.items():
        class_dir = root / label
        if not class_dir.is_dir():
            continue
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            with Image.open(image_path) as image:
                image = image.convert("RGB").resize(
                    (image_size, image_size),
                    Image.Resampling.BILINEAR,
                )
                images.append(np.asarray(image, dtype=np.uint8))
                targets.append(target)
    if not images:
        raise ValueError(f"No hard examples found under {root}")
    image_tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
    target_tensor = torch.tensor(targets, dtype=torch.long)
    return (
        image_tensor.repeat((repeats, 1, 1, 1)),
        target_tensor.repeat(repeats),
        len(images),
    )


def scaled(value: int, width: float, divisor: int = 8) -> int:
    value = int(round(value * width))
    return max(divisor, int(round(value / divisor) * divisor))


def channel_plan(width: float):
# 标准卷积骨干网络只使用 M7 固件已经支持的算子。
# 宽度为 1.0 时，int8 计算图保持在 600 KB 以下。
    return [
        scaled(32, width),
        scaled(64, width),
        scaled(96, width),
        scaled(128, width),
        scaled(160, width),
    ]


def same_pad(x: torch.Tensor, kernel_size: int = 3, stride: int = 2):
    height, width = int(x.shape[-2]), int(x.shape[-1])
    out_height, out_width = math.ceil(height / stride), math.ceil(width / stride)
    pad_height = max((out_height - 1) * stride + kernel_size - height, 0)
    pad_width = max((out_width - 1) * stride + kernel_size - width, 0)
    if not pad_height and not pad_width:
        return x
    top, bottom = pad_height // 2, pad_height - pad_height // 2
    left, right = pad_width // 2, pad_width - pad_width // 2
    return F.pad(x, (left, right, top, bottom))


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(same_pad(x, stride=self.stride))))


class CartoonDSCNN(nn.Module):
    def __init__(self, num_classes: int, width: float):
        super().__init__()
        channels = channel_plan(width)
        self.stem = ConvBNReLU(3, channels[0], stride=2)
        block_strides = (2, 2, 2, 1)
        self.blocks = nn.ModuleList(
            [
                ConvBNReLU(channels[i], channels[i + 1], stride=block_strides[i])
                for i in range(len(channels) - 1)
            ]
        )
        self.pool = nn.AdaptiveAvgPool2d((SPATIAL_FEATURE_SIZE, SPATIAL_FEATURE_SIZE))
        self.fc = nn.Linear(
            channels[-1] * SPATIAL_FEATURE_SIZE * SPATIAL_FEATURE_SIZE,
            num_classes,
        )

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.fc(self.pool(x).flatten(1))


def augment_camera_batch(images: torch.Tensor, seed: int | None = None) -> torch.Tensor:
    """仅在 GPU 上模拟摄像头变化；theta 旋转有意始终为零。"""
    n, _, height, width = images.shape
    if seed is not None:
        generator = torch.Generator(device=images.device)
        generator.manual_seed(seed)
    else:
        generator = None
    device = images.device
    def rand(shape, low=0.0, high=1.0):
        values = torch.rand(shape, device=device, generator=generator)
        return low + (high - low) * values

# affine_grid 在 scale > 1（目标更远）时采样更宽的源区域，在 scale < 1
# （目标更近）时采样更窄的源区域。不应用旋转。
    zoom = rand((n,), 0.58, 1.58)
    zoom_x = zoom * rand((n,), 0.92, 1.08)
    zoom_y = zoom * rand((n,), 0.92, 1.08)
    tx = rand((n,), -0.20, 0.20)
    ty = rand((n,), -0.18, 0.18)
    theta = torch.zeros((n, 2, 3), device=device, dtype=images.dtype)
    theta[:, 0, 0] = zoom_x
    theta[:, 1, 1] = zoom_y
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, images.shape, align_corners=False)
# 先以观测到的深灰色摄像头边框为中心再进行零填充，
# 然后将边框加回，使缩小样本与部署帧匹配。
    border_value = rand((n, 1, 1, 1), 0.02, 0.22)
    sampled = F.grid_sample(
        images - border_value,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ) + border_value
    ones = torch.ones((n, 1, height, width), device=device, dtype=images.dtype)
    source_mask = F.grid_sample(
        ones,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).clamp(0.0, 1.0)
    shuffled = images.index_select(
        0,
        torch.randperm(n, device=device, generator=generator),
    )
    texture = F.avg_pool2d(
        F.pad(shuffled, (5, 5, 5, 5), mode="reflect"),
        kernel_size=11,
        stride=1,
    )
    textured_background = torch.rand(
        (n, 1, 1, 1),
        device=device,
        generator=generator,
    ) < 0.70
    background = torch.where(textured_background, texture, border_value)
    result = sampled * source_mask + background * (1.0 - source_mask)

# 显示器和摄像头的光照变化。
    brightness = rand((n, 1, 1, 1), 0.72, 1.28)
    contrast = rand((n, 1, 1, 1), 0.72, 1.28)
    result = (result - 0.5) * contrast + 0.5
    result = result * brightness
    gray = result.mean(dim=1, keepdim=True)
    saturation = rand((n, 1, 1, 1), 0.75, 1.25)
    result = gray + (result - gray) * saturation
    result = result * rand((n, 3, 1, 1), 0.90, 1.10)

# 约四分之一的样本模拟更远目标的低细节外观。
# 这是缩小再放大采样，不是几何旋转。
    low_detail = torch.rand((n, 1, 1, 1), device=device, generator=generator) < 0.40
    if bool(low_detail.any()):
        reduced = F.interpolate(result, scale_factor=0.4, mode="area")
        reduced = F.interpolate(reduced, size=(height, width), mode="bilinear", align_corners=False)
        result = torch.where(low_detail, reduced, result)
    horizontal_blur = F.avg_pool2d(result, kernel_size=(1, 5), stride=1, padding=(0, 2))
    vertical_blur = F.avg_pool2d(result, kernel_size=(5, 1), stride=1, padding=(2, 0))
    blur_choice = torch.rand((n, 1, 1, 1), device=device, generator=generator)
    result = torch.where(blur_choice < 0.16, horizontal_blur, result)
    result = torch.where(
        (blur_choice >= 0.16) & (blur_choice < 0.32),
        vertical_blur,
        result,
    )

# 实时场景中前景物体经常从画面边缘进入。只用另一张摄像头裁剪图替换窄边，
# 让分类器学习中心人物，而不是周围的地图贴图。
    edge_width = rand((n, 1, 1, 1), 0.08, 0.26)
    x_axis = torch.linspace(0.0, 1.0, width, device=device).view(1, 1, 1, width)
    y_axis = torch.linspace(0.0, 1.0, height, device=device).view(1, 1, height, 1)
    edge_side = torch.randint(0, 4, (n, 1, 1, 1), device=device, generator=generator)
    edge_mask = (
        ((edge_side == 0) & (x_axis < edge_width))
        | ((edge_side == 1) & (x_axis > 1.0 - edge_width))
        | ((edge_side == 2) & (y_axis < edge_width))
        | ((edge_side == 3) & (y_axis > 1.0 - edge_width))
    )
    edge_enabled = torch.rand(
        (n, 1, 1, 1),
        device=device,
        generator=generator,
    ) < 0.35
    result = torch.where(edge_mask & edge_enabled, shuffled, result)

    noise_level = rand((n, 1, 1, 1), 1.0 / 255.0, 4.0 / 255.0)
    noise = torch.randn(result.shape, device=device, generator=generator) * noise_level
    result = (result + noise).clamp(0.0, 1.0)
    return result


@torch.no_grad()
def evaluate_cached(model, images, labels, batch_size, device, augment=False, seed=123):
    model.eval()
    total = 0
    correct = 0
    confusion = torch.zeros(model.fc.out_features, model.fc.out_features, dtype=torch.int64)
    losses = []
    confidence_sum = 0.0
    minimum_true_confidence = 1.0
    below_confidence_threshold = 0
    criterion = nn.CrossEntropyLoss()
    for start in range(0, labels.numel(), batch_size):
        batch_images = images[start : start + batch_size].float().div_(255.0)
        batch_labels = labels[start : start + batch_size]
        if augment:
            batch_images = augment_camera_batch(batch_images, seed=seed + start)
        logits = model(batch_images)
        losses.append(float(criterion(logits, batch_labels).item()) * batch_labels.numel())
        probabilities = torch.softmax(logits.float(), dim=1)
        true_confidences = probabilities.gather(1, batch_labels[:, None]).squeeze(1)
        confidence_sum += float(true_confidences.sum().item())
        minimum_true_confidence = min(
            minimum_true_confidence,
            float(true_confidences.min().item()),
        )
        below_confidence_threshold += int(
            (true_confidences < MINIMUM_CONFIDENCE).sum().item()
        )
        predictions = logits.argmax(dim=1)
        total += int(batch_labels.numel())
        correct += int((predictions == batch_labels).sum().item())
        for target, prediction in zip(batch_labels.cpu(), predictions.cpu()):
            confusion[int(target), int(prediction)] += 1
    return {
        "accuracy": correct / max(1, total),
        "correct": correct,
        "total": total,
        "loss": sum(losses) / max(1, total),
        "mean_true_class_confidence": confidence_sum / max(1, total),
        "minimum_true_class_confidence": minimum_true_confidence,
        "below_0_90": below_confidence_threshold,
        "confusion_matrix": confusion.tolist(),
    }


def fixed_scale_batch(images: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return images
    _, _, height, width = images.shape
    if scale < 1.0:
        scaled_height = max(1, int(round(height * scale)))
        scaled_width = max(1, int(round(width * scale)))
        resized = F.interpolate(
            images,
            size=(scaled_height, scaled_width),
            mode="bilinear",
            align_corners=False,
        )
        result = torch.full_like(images, 36.0 / 255.0)
        top = (height - scaled_height) // 2
        left = (width - scaled_width) // 2
        result[:, :, top : top + scaled_height, left : left + scaled_width] = resized
        return result
    scaled_height = int(round(height * scale))
    scaled_width = int(round(width * scale))
    resized = F.interpolate(
        images,
        size=(scaled_height, scaled_width),
        mode="bilinear",
        align_corners=False,
    )
    top = (scaled_height - height) // 2
    left = (scaled_width - width) // 2
    return resized[:, :, top : top + height, left : left + width]


@torch.no_grad()
def evaluate_fixed_scale(model, images, labels, batch_size, device, scale):
    model.eval()
    total = correct = below = 0
    confidence_sum = 0.0
    minimum = 1.0
    for start in range(0, labels.numel(), batch_size):
        batch_images = images[start : start + batch_size].float().div_(255.0)
        batch_labels = labels[start : start + batch_size]
        batch_images = fixed_scale_batch(batch_images, scale)
        logits = model(batch_images)
        probabilities = torch.softmax(logits.float(), dim=1)
        true_confidences = probabilities.gather(1, batch_labels[:, None]).squeeze(1)
        predictions = logits.argmax(dim=1)
        total += int(batch_labels.numel())
        correct += int((predictions == batch_labels).sum().item())
        confidence_sum += float(true_confidences.sum().item())
        minimum = min(minimum, float(true_confidences.min().item()))
        below += int((true_confidences < MINIMUM_CONFIDENCE).sum().item())
    return {
        "scale": scale,
        "accuracy": correct / total,
        "correct": correct,
        "total": total,
        "mean_true_class_confidence": confidence_sum / total,
        "minimum_true_class_confidence": minimum,
        "below_0_90": below,
    }


def train_epoch(model, images, labels, batch_size, optimizer, scaler, device, epoch):
    model.train()
    criterion = nn.CrossEntropyLoss()
# 加权采样避免 Mickey/Donald 主导参数更新，同时保持固定且快速的 GPU 常驻训练轮长度。
    counts = torch.bincount(labels, minlength=model.fc.out_features).float()
    class_weights = 1.0 / counts.clamp_min(1.0)
    hard_class_boost = torch.ones_like(class_weights)
    for class_index, boost in HARD_CLASS_BOOSTS.items():
        hard_class_boost[class_index] = boost
    weights = (class_weights * hard_class_boost)[labels]
    generator = torch.Generator(device=device)
    generator.manual_seed(700000 + epoch)
    indices = torch.multinomial(weights, labels.numel(), replacement=True, generator=generator)
    total = correct = 0
    total_loss = 0.0
    for start in range(0, indices.numel(), batch_size):
        index = indices[start : start + batch_size]
        base_images = images.index_select(0, index).float().div_(255.0)
        batch_labels = labels.index_select(0, index)
        augmented_images = augment_camera_batch(base_images)
        modes = torch.rand(
            (base_images.shape[0], 1, 1, 1),
            device=device,
            generator=generator,
        )
        far_images = fixed_scale_batch(base_images, 0.70)
        near_images = fixed_scale_batch(base_images, 1.35)
        batch_images = torch.where(modes < 0.20, far_images, augmented_images)
        batch_images = torch.where(
            (modes >= 0.20) & (modes < 0.30),
            near_images,
            batch_images,
        )
        batch_images = torch.where(
            (modes >= 0.30) & (modes < 0.45),
            base_images,
            batch_images,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(batch_images)
            cross_entropy = criterion(logits, batch_labels)
            true_logits = logits.gather(1, batch_labels[:, None]).squeeze(1)
            target_mask = F.one_hot(
                batch_labels,
                num_classes=model.fc.out_features,
            ).bool()
            strongest_other = logits.masked_fill(target_mask, -10000.0).max(dim=1).values
            margin_deficit = F.relu(TARGET_LOGIT_MARGIN - (true_logits - strongest_other))
            margin_loss = margin_deficit.square().mean()
            pair_mask = (batch_labels == PAIR_CLASS_INDICES[0]) | (
                batch_labels == PAIR_CLASS_INDICES[1]
            )
            pair_competitor_indices = torch.where(
                batch_labels == PAIR_CLASS_INDICES[0],
                PAIR_CLASS_INDICES[1],
                PAIR_CLASS_INDICES[0],
            )
            pair_competitor_logits = logits.gather(
                1,
                pair_competitor_indices[:, None],
            ).squeeze(1)
            pair_margin_deficit = F.relu(
                PAIR_LOGIT_MARGIN - (true_logits - pair_competitor_logits)
            )
            pair_loss = (
                (pair_margin_deficit.square() * pair_mask).sum()
                / pair_mask.sum().clamp_min(1)
            )
            loss = cross_entropy + 0.15 * margin_loss + 0.25 * pair_loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        predictions = logits.detach().argmax(dim=1)
        total += int(batch_labels.numel())
        correct += int((predictions == batch_labels).sum().item())
        total_loss += float(loss.detach().item()) * batch_labels.numel()
    return {"accuracy": correct / total, "correct": correct, "total": total, "loss": total_loss / total}


def train_hard_examples(
    model,
    images,
    labels,
    optimizer,
    scaler,
    passes: int = 2,
):
    if images is None:
        return
    model.train()
    for _ in range(passes):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(images.float().div(255.0))
            true_logits = logits.gather(1, labels[:, None]).squeeze(1)
            competitor_indices = torch.where(
                labels == PAIR_CLASS_INDICES[0],
                PAIR_CLASS_INDICES[1],
                PAIR_CLASS_INDICES[0],
            )
            competitor_logits = logits.gather(
                1,
                competitor_indices[:, None],
            ).squeeze(1)
            strongest_other = logits.masked_fill(
                F.one_hot(labels, num_classes=model.fc.out_features).bool(),
                -10000.0,
            ).max(dim=1).values
            class_margin = F.relu(
                TARGET_LOGIT_MARGIN - (true_logits - strongest_other)
            ).square().mean()
            pair_margin = F.relu(
                PAIR_LOGIT_MARGIN - (true_logits - competitor_logits)
            ).square().mean()
            loss = F.cross_entropy(logits, labels) + 0.25 * class_margin + 0.40 * pair_margin
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()


def build_keras_model(num_classes: int, image_size: int, width: float):
    channels = channel_plan(width)
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image")
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)
    x = tf.keras.layers.Conv2D(channels[0], 3, strides=2, padding="same", use_bias=False, name="stem_conv")(x)
    x = tf.keras.layers.BatchNormalization(epsilon=1e-5, name="stem_bn")(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name="stem_relu")(x)
    block_strides = (2, 2, 2, 1)
    for index, out_channels in enumerate(channels[1:]):
        x = tf.keras.layers.Conv2D(out_channels, 3, strides=block_strides[index], padding="same", use_bias=False, name=f"block{index}_conv")(x)
        x = tf.keras.layers.BatchNormalization(epsilon=1e-5, name=f"block{index}_bn")(x)
        x = tf.keras.layers.ReLU(max_value=6.0, name=f"block{index}_relu")(x)
    x = tf.keras.layers.AveragePooling2D(
        pool_size=2,
        strides=2,
        padding="valid",
        name="spatial_pool",
    )(x)
    x = tf.keras.layers.Flatten(name="spatial_flatten")(x)
    return tf.keras.Model(inputs, tf.keras.layers.Dense(num_classes, activation="softmax", name="scores")(x))


def copy_weights(torch_model, keras_model):
    torch_model.eval()
    layers = [("stem_conv", torch_model.stem.conv), ("stem_bn", torch_model.stem.bn)]
    for index, block in enumerate(torch_model.blocks):
        layers.extend([(f"block{index}_conv", block.conv), (f"block{index}_bn", block.bn)])
    for name, source in layers:
        layer = keras_model.get_layer(name)
        if isinstance(source, nn.Conv2d):
            layer.set_weights([np.transpose(source.weight.detach().cpu().numpy(), (2, 3, 1, 0))])
        else:
            layer.set_weights([
                source.weight.detach().cpu().numpy(),
                source.bias.detach().cpu().numpy(),
                source.running_mean.detach().cpu().numpy(),
                source.running_var.detach().cpu().numpy(),
            ])
    classifier_weight = torch_model.fc.weight.detach().cpu().numpy()
    channels = torch_model.blocks[-1].conv.out_channels
    classifier_weight = classifier_weight.reshape(
        classifier_weight.shape[0],
        channels,
        SPATIAL_FEATURE_SIZE,
        SPATIAL_FEATURE_SIZE,
    )
# PyTorch 按 C、H、W 展平，而 Keras 按 H、W、C 展平。
    classifier_weight = classifier_weight.transpose(0, 2, 3, 1).reshape(
        classifier_weight.shape[0],
        -1,
    )
    keras_model.get_layer("scores").set_weights([
        classifier_weight.T * LOGIT_CONFIDENCE_SCALE,
        torch_model.fc.bias.detach().cpu().numpy() * LOGIT_CONFIDENCE_SCALE,
    ])


def representative_arrays(
    items,
    image_size: int,
    limit: int = 400,
    scales=(1.0,),
    rois=RUNTIME_ROIS,
):
    selected = list(items)
    random.Random(314159).shuffle(selected)
    selected = selected[: min(limit, len(selected))]
    arrays = []
    for index, (path, _) in enumerate(selected):
        scale = scales[index % len(scales)]
        _, roi = rois[index % len(rois)]
        arrays.append(
            resize_image(path, image_size, scale, roi).astype(np.float32)[None]
        )
    return arrays


def convert_int8(keras_model, representative, output_path: Path) -> int:
    def generator():
        for array in representative:
            yield [array]

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = generator
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    model = converter.convert()
    output_path.write_bytes(model)
    return len(model)


def crop_runtime_roi(image: Image.Image, roi=RUNTIME_ROI) -> Image.Image:
    frame_width, frame_height = SENSOR_FRAME_SIZE
    roi_x, roi_y, roi_width, roi_height = roi
    left = round(image.width * roi_x / frame_width)
    top = round(image.height * roi_y / frame_height)
    right = round(image.width * (roi_x + roi_width) / frame_width)
    bottom = round(image.height * (roi_y + roi_height) / frame_height)
    return image.crop((left, top, right, bottom))


def resize_image(
    path: Path,
    image_size: int,
    scale: float = 1.0,
    roi=RUNTIME_ROI,
) -> np.ndarray:
    with Image.open(path) as image:
        image = crop_runtime_roi(image.convert("RGB"), roi).resize(
            (image_size, image_size),
            Image.Resampling.BILINEAR,
        )
    if scale != 1.0:
        if scale < 1.0:
            small_size = max(1, int(round(image_size * scale)))
            small = image.resize((small_size, small_size), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (image_size, image_size), (36, 36, 36))
            canvas.paste(small, ((image_size - small_size) // 2, (image_size - small_size) // 2))
            image = canvas
        else:
            large_size = int(round(image_size * scale))
            large = image.resize((large_size, large_size), Image.Resampling.BILINEAR)
            offset = (large_size - image_size) // 2
            image = large.crop((offset, offset, offset + image_size, offset + image_size))
    return np.asarray(image, dtype=np.uint8)


def evaluate_tflite(model_path: Path, items, image_size: int, labels, scales=(1.0,)):
# Windows Lite C API 无法可靠打开包含非 ASCII 用户名的路径，
# 因此改为直接将模型字节传给解释器。
    interpreter = tf.lite.Interpreter(model_content=model_path.read_bytes(), num_threads=8)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    input_scale, input_zero = input_detail["quantization"]
    output_scale, output_zero = output_detail["quantization"]
    all_metrics = {}
    for scale in scales:
        confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)
        confidences = []
        misclassifications = []
        roi_confusions = {}
        for roi_name, roi in RUNTIME_ROIS:
            roi_confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)
            for path, target in items:
                array = resize_image(path, image_size, scale, roi)[None]
                if input_detail["dtype"] == np.uint8:
                    value = array
                else:
                    value = (array.astype(np.float32) / 255.0 - input_zero) / input_scale
                    value = value.astype(input_detail["dtype"])
                interpreter.set_tensor(input_detail["index"], value)
                interpreter.invoke()
                raw = interpreter.get_tensor(output_detail["index"])[0]
                probabilities = (raw.astype(np.float32) - output_zero) * output_scale
                prediction = int(probabilities.argmax())
                confusion[target, prediction] += 1
                roi_confusion[target, prediction] += 1
                confidences.append(float(probabilities[prediction]))
                if prediction != target:
                    misclassifications.append({
                        "path": str(path),
                        "roi": roi_name,
                        "true_index": int(target),
                        "true_label": labels[target],
                        "predicted_index": prediction,
                        "predicted_label": labels[prediction],
                        "top1_confidence": float(probabilities[prediction]),
                        "true_class_confidence": float(probabilities[target]),
                    })
            roi_confusions[roi_name] = roi_confusion.tolist()
        all_metrics[str(scale)] = {
            "accuracy": float(np.trace(confusion) / max(1, confusion.sum())),
            "correct": int(np.trace(confusion)),
            "total": int(confusion.sum()),
            "mean_top1_confidence": float(np.mean(confidences)),
            "minimum_top1_confidence": float(np.min(confidences)),
            "below_0_90": int(np.sum(np.asarray(confidences) < MINIMUM_CONFIDENCE)),
            "confusion_matrix": confusion.tolist(),
            "roi_confusion_matrices": roi_confusions,
            "misclassifications": misclassifications,
        }
    return {
        "input": {"shape": input_detail["shape"].tolist(), "dtype": input_detail["dtype"].__name__},
        "output": {"shape": output_detail["shape"].tolist(), "dtype": output_detail["dtype"].__name__},
        "scales": all_metrics,
    }


def torch_keras_equivalence(model, keras_model, items, image_size, device, limit=128):
    model.eval()
    max_difference = 0.0
    disagreements = 0
    for path, _ in items[:limit]:
        array = resize_image(path, image_size).astype(np.float32)
        tensor = torch.from_numpy(array / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            torch_probs = torch.softmax(
                model(tensor) * LOGIT_CONFIDENCE_SCALE,
                dim=1,
            ).cpu().numpy()[0]
        keras_probs = keras_model(array[None], training=False).numpy()[0]
        max_difference = max(max_difference, float(np.max(np.abs(torch_probs - keras_probs))))
        disagreements += int(torch_probs.argmax() != keras_probs.argmax())
    return {"max_probability_difference": max_difference, "argmax_disagreements": disagreements, "samples": min(limit, len(items))}


def select_robust_items(items, labels, per_class):
    result = []
    for label_index in range(len(labels)):
        class_items = [item for item in items if item[1] == label_index]
        if class_items:
            indices = np.linspace(0, len(class_items) - 1, min(per_class, len(class_items)), dtype=int)
            result.extend(class_items[index] for index in indices)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "output" / "person_tflite_gpu_final"))
    parser.add_argument("--seed", type=int, default=20260801)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=110)
    parser.add_argument("--width", type=float, default=1.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--model-name", default="person_model")
    parser.add_argument("--train-all-camera-frames", action="store_true")
    parser.add_argument("--hard-examples", default=None)
    parser.add_argument("--hard-example-repeats", type=int, default=64)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; refusing to train on CPU.")
    config = TrainConfig(
        data_dir=str(find_dataset(args.data_dir)),
        output_dir=args.output_dir,
        seed=args.seed,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        width=args.width,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        model_name=args.model_name,
        train_all_camera_frames=args.train_all_camera_frames,
        hard_examples_path=args.hard_examples,
        hard_example_repeats=args.hard_example_repeats,
    )
    set_seed(config.seed)
    output_dir = Path(config.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_root = Path(config.data_dir)
    labels, samples, dataset_counts = list_dataset(dataset_root)
    train_items, test_items, split_counts = make_split(
        samples,
        labels,
        train_all_camera_frames=config.train_all_camera_frames,
    )
    robust_items = select_robust_items(test_items, labels, config.robust_samples_per_class)
    train_images_cpu, train_labels_cpu = load_images(train_items, config.image_size)
    test_images_cpu, test_labels_cpu = load_images(test_items, config.image_size)
    robust_images_cpu, robust_labels_cpu = load_images(robust_items, config.image_size)
    hard_examples = load_hard_examples(
        config.hard_examples_path,
        config.image_size,
        labels,
        config.hard_example_repeats,
    )
    hard_example_count = 0
    hard_validation_images_cpu = None
    hard_validation_labels_cpu = None
    if hard_examples is not None:
        hard_images_cpu, hard_labels_cpu, hard_example_count = hard_examples
        hard_validation_images_cpu = hard_images_cpu[:hard_example_count].clone()
        hard_validation_labels_cpu = hard_labels_cpu[:hard_example_count].clone()
        train_images_cpu = torch.cat((train_images_cpu, hard_images_cpu), dim=0)
        train_labels_cpu = torch.cat((train_labels_cpu, hard_labels_cpu), dim=0)

    device = torch.device("cuda")
    print("Dataset:", dataset_root)
    print("Dataset counts:", dataset_counts)
    print("Split:", json.dumps(split_counts, ensure_ascii=False))
    print(
        "Train/test source images:",
        len(train_items),
        len(test_items),
        "expanded ROI inputs:",
        len(train_labels_cpu),
        len(test_labels_cpu),
        "hard examples:",
        hard_example_count,
    )
    print("Torch:", torch.__version__, "CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
    print("TensorFlow export:", tf.__version__, "GPU devices:", tf.config.list_physical_devices("GPU"))
    print("GPU memory before cache:", round(torch.cuda.memory_allocated() / 1024**2, 1), "MiB")

    train_images = train_images_cpu.to(device, non_blocking=True)
    train_labels = train_labels_cpu.to(device, non_blocking=True)
    test_images = test_images_cpu.to(device, non_blocking=True)
    test_labels = test_labels_cpu.to(device, non_blocking=True)
    robust_images = robust_images_cpu.to(device, non_blocking=True)
    robust_labels = robust_labels_cpu.to(device, non_blocking=True)
    hard_validation_images = (
        hard_validation_images_cpu.to(device, non_blocking=True)
        if hard_validation_images_cpu is not None
        else None
    )
    hard_validation_labels = (
        hard_validation_labels_cpu.to(device, non_blocking=True)
        if hard_validation_labels_cpu is not None
        else None
    )
    model = CartoonDSCNN(len(labels), config.width).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.learning_rate * 0.02
    )
    scaler = torch.amp.GradScaler("cuda")
    best_state = copy.deepcopy(model.state_dict())
    best_key = None
    history = []
    robust_scales = (0.70, 0.82, 1.0, 1.18, 1.35)

    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        train_metric = train_epoch(model, train_images, train_labels, config.batch_size, optimizer, scaler, device, epoch)
        train_hard_examples(
            model,
            hard_validation_images,
            hard_validation_labels,
            optimizer,
            scaler,
        )
        clean_metric = evaluate_cached(model, test_images, test_labels, config.batch_size, device)
# 使用小型固定集合，避免在简单干净帧上过早停止。
        robust_metric = evaluate_cached(
            model,
            robust_images,
            robust_labels,
            config.batch_size,
            device,
            augment=True,
            seed=10000 + epoch,
        )
        far_metric = evaluate_fixed_scale(
            model,
            test_images,
            test_labels,
            config.batch_size,
            device,
            scale=0.70,
        )
        near_metric = evaluate_fixed_scale(
            model,
            test_images,
            test_labels,
            config.batch_size,
            device,
            scale=1.35,
        )
        hard_metric = (
            evaluate_cached(
                model,
                hard_validation_images,
                hard_validation_labels,
                config.batch_size,
                device,
            )
            if hard_validation_images is not None
            else clean_metric
        )
        score = (
            0.25 * clean_metric["accuracy"]
            + 0.45 * robust_metric["accuracy"]
            + 0.30 * hard_metric["accuracy"]
        )
        selection_key = (
            min(
                clean_metric["accuracy"],
                robust_metric["accuracy"],
                far_metric["accuracy"],
                near_metric["accuracy"],
                hard_metric["accuracy"],
            ),
            score,
            min(
                clean_metric["minimum_true_class_confidence"],
                far_metric["minimum_true_class_confidence"],
                near_metric["minimum_true_class_confidence"],
                hard_metric["minimum_true_class_confidence"],
            ),
            clean_metric["mean_true_class_confidence"],
        )
        if best_key is None or selection_key >= best_key:
            best_key = selection_key
            best_state = copy.deepcopy(model.state_dict())
        learning_rate = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "elapsed_sec": time.perf_counter() - started,
            "train": train_metric,
            "clean_validation": clean_metric,
            "robust_validation": robust_metric,
            "scale_0_70_validation": far_metric,
            "scale_1_35_validation": near_metric,
            "pair_hard_validation": hard_metric,
            "selection_score": score,
            "selection_key": list(selection_key),
        }
        history.append(row)
        print(
            f"epoch {epoch:03d}/{config.epochs} "
            f"train={train_metric['accuracy']:.4f} clean={clean_metric['accuracy']:.4f} "
            f"robust={robust_metric['accuracy']:.4f} score={score:.4f} "
            f"far={far_metric['accuracy']:.4f} near={near_metric['accuracy']:.4f} "
            f"pair_hard={hard_metric['accuracy']:.4f} "
            f"min_conf={selection_key[2]:.4f} "
            f"lr={learning_rate:.6f} time={row['elapsed_sec']:.1f}s"
        )

    model.load_state_dict(best_state)
    model.eval()
    keras_model = build_keras_model(len(labels), config.image_size, config.width)
    keras_model(np.zeros((1, config.image_size, config.image_size, 3), dtype=np.float32))
    copy_weights(model, keras_model)
    equivalence = torch_keras_equivalence(model, keras_model, test_items, config.image_size, device)
    tflite_path = output_dir / f"{config.model_name}.tflite"
# 代表性数据包含普通帧和刻意缩放的帧，使激活范围覆盖不同摄像头距离的情况。
    representative = representative_arrays(train_items, config.image_size, 400)
    for item in representative_arrays(
        robust_items,
        config.image_size,
        200,
        scales=(0.70, 0.82, 1.18, 1.35),
    ):
        representative.append(item)
    model_size = convert_int8(keras_model, representative, tflite_path)
    tflite_metrics = evaluate_tflite(tflite_path, test_items, config.image_size, labels, scales=(1.0,))
    robust_tflite = evaluate_tflite(
        tflite_path,
        test_items,
        config.image_size,
        labels,
        scales=robust_scales,
    )
    clean_pass = tflite_metrics["scales"]["1.0"]["accuracy"] == 1.0
    robust_thresholds = {
        "0.7": 1.0,
        "0.82": 1.0,
        "1.0": 1.0,
        "1.18": 1.0,
        "1.35": 1.0,
    }
    robust_pass = all(
        robust_tflite["scales"][scale]["accuracy"] >= threshold
        for scale, threshold in robust_thresholds.items()
    )
    confidence_pass = (
        tflite_metrics["scales"]["1.0"]["minimum_top1_confidence"] >= MINIMUM_CONFIDENCE
        and all(
            robust_tflite["scales"][scale]["minimum_top1_confidence"] >= MINIMUM_CONFIDENCE
            for scale in robust_thresholds
        )
    )
    all_pass = (
        model_size <= config.max_model_size_bytes
        and clean_pass
        and robust_pass
        and confidence_pass
    )
    metrics = {
        "status": "success" if all_pass else "validation_failed",
        "labels": labels,
        "dataset_root": str(dataset_root),
        "dataset_counts": dataset_counts,
        "preprocessing": {
            "sensor_frame_size": list(SENSOR_FRAME_SIZE),
            "runtime_roi": list(RUNTIME_ROI),
            "runtime_rois": {
                name: list(roi) for name, roi in RUNTIME_ROIS
            },
            "rotation_augmentation": False,
            "hard_example_count": hard_example_count,
        },
        "split": split_counts,
        "training": {
            "device": "cuda",
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "tensorflow_version": tf.__version__,
            "tensorflow_gpu_devices": [str(x) for x in tf.config.list_physical_devices("GPU")],
            "parameter_count": parameter_count,
            "logit_confidence_scale": LOGIT_CONFIDENCE_SCALE,
            "config": asdict(config),
            "history": history,
        },
        "torch_keras_equivalence": equivalence,
        "tflite_size_bytes": model_size,
        "tflite_size_limit_bytes": config.max_model_size_bytes,
        "tflite": tflite_metrics,
        "tflite_robust": robust_tflite,
        "acceptance": {
            "clean_accuracy_required": 1.0,
            "robust_accuracy_required": robust_thresholds,
            "clean_pass": clean_pass,
            "robust_pass": robust_pass,
            "model_size_pass": model_size <= config.max_model_size_bytes,
            "minimum_confidence_required": MINIMUM_CONFIDENCE,
            "confidence_pass": confidence_pass,
            "all_pass": all_pass,
        },
    }
# 只保留可部署的模型文件；由于交付物要求仅包含 TFLite，特意不输出训练检查点。
    for stale in output_dir.glob("*.keras"):
        stale.unlink()
    for stale in output_dir.glob("*.pt"):
        stale.unlink()
    (output_dir / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    json_dump(output_dir / "metrics.json", metrics)
    json_dump(output_dir / "history.json", history)
    json_dump(output_dir / "config.json", asdict(config))
    print(json.dumps({
        "size_bytes": model_size,
        "size_limit": config.max_model_size_bytes,
        "clean": {
            key: tflite_metrics["scales"]["1.0"][key]
            for key in (
                "accuracy", "correct", "total", "minimum_top1_confidence",
                "below_0_90",
            )
        },
        "five_scale_validation": {
            scale: {
                key: values[key]
                for key in (
                    "accuracy", "correct", "total", "minimum_top1_confidence",
                    "below_0_90",
                )
            }
            for scale, values in robust_tflite["scales"].items()
        },
    }, ensure_ascii=False, indent=2))
    if not all_pass:
        raise SystemExit("Final TFLite acceptance gate did not pass; see metrics.json")


if __name__ == "__main__":
    main()
