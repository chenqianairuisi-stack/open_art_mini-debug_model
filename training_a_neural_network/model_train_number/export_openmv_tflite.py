"""使用 OpenMV IDE 自带的 TensorFlow 导出数字模型。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf


DIGIT_STEM_CHANNELS = 32
DIGIT_BLOCK_SPECS = ((64, 2), (96, 2), (160, 2), (224, 1), (256, 1))


def build_model(image_size: int):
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
            3,
            strides=stride,
            padding="valid",
            name=f"block{index}_depthwise",
        )(images)
        images = tf.keras.layers.BatchNormalization(
            epsilon=1e-5, name=f"block{index}_depthwise_bn"
        )(images)
        images = tf.keras.layers.ReLU(max_value=6.0)(images)
        images = tf.keras.layers.Conv2D(
            output_channels,
            1,
            padding="same",
            name=f"block{index}_pointwise",
        )(images)
        images = tf.keras.layers.BatchNormalization(
            epsilon=1e-5, name=f"block{index}_pointwise_bn"
        )(images)
        images = tf.keras.layers.ReLU(max_value=6.0)(images)
    images = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(images)
    outputs = tf.keras.layers.Dense(10, name="logits")(images)
    return tf.keras.Model(inputs, outputs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package")
    parser.add_argument("output")
    args = parser.parse_args()
    package_path = Path(args.package).resolve()
    output_path = Path(args.output).resolve()
    with np.load(package_path) as package:
        image_size = int(package["image_size"])
        representative_images = package["representative_images"]
        weight_count = int(package["weight_count"])
        weights = [package[f"weight_{index}"] for index in range(weight_count)]

    model = build_model(image_size)
    model.set_weights(weights)

    def representative_dataset():
        for image in representative_images:
            batch = image[None].astype(np.float32) / 255.0
            yield [batch]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    output_path.write_bytes(converter.convert())
    print(f"OpenMV TensorFlow {tf.__version__} exported {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
