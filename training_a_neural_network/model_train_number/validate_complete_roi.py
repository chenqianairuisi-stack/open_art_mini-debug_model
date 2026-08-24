"""在完整的 OpenMV ROI 图像上独立验证 TFLite 数字模型。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import number_train as base
import shape_number_train as shape_training


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()

    root = base.find_digit_dataset(args.data_dir)
    model_path = Path(args.model).resolve()
    items = []
    session_indices = defaultdict(list)
    class_session_indices = defaultdict(list)
    for label, class_name in enumerate(base.CLASSES):
        for path in base.image_files(root / class_name):
            index = len(items)
            items.append((path, label))
            size = shape_training.image_size(path)
            session = shape_training.SESSION_NAMES.get(
                size, f"{size[0]}x{size[1]}"
            )
            session_indices[session].append(index)
            class_session_indices[(label, session)].append(index)

    images, labels, names = base.load_images(items, shape_training.IMAGE_SIZE)
    result = base.evaluate_tflite(model_path, images, labels, names)
    print(
        f"complete ROI: accuracy={result['accuracy']:.6f} "
        f"correct={result['correct']}/{result['total']} "
        f"failures={result['failure_count']}"
    )
    passed = result["accuracy"] == 1.0
    for session, indices in sorted(session_indices.items()):
        index = np.asarray(indices, dtype=np.int64)
        session_result = base.evaluate_tflite(
            model_path,
            images[index],
            labels[index],
            [names[position] for position in index],
        )
        print(
            f"{session}: {session_result['correct']}/{session_result['total']} "
            f"failures={session_result['failure_count']}"
        )
        passed &= session_result["accuracy"] == 1.0

    for label in (0, 8):
        for session in ("near", "distant_front", "side_view"):
            indices = class_session_indices.get((label, session), [])
            if not indices:
                continue
            index = np.asarray(indices, dtype=np.int64)
            class_result = base.evaluate_tflite(
                model_path,
                images[index],
                labels[index],
                [names[position] for position in index],
            )
            print(
                f"digit {label} / {session}: "
                f"{class_result['correct']}/{class_result['total']}"
            )
            passed &= class_result["accuracy"] == 1.0

    for relative in (Path("00/3374.png"), Path("00/6176.png")):
        target = (root / relative).resolve()
        position = next(
            index for index, (path, _) in enumerate(items) if path.resolve() == target
        )
        target_result = base.evaluate_tflite(
            model_path,
            images[position : position + 1],
            labels[position : position + 1],
            [names[position]],
        )
        print(
            f"explicit {relative.as_posix()}: "
            f"{target_result['correct']}/1"
        )
        passed &= target_result["accuracy"] == 1.0
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
