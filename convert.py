# -*- coding: utf-8 -*-
"""把 6AY 1210-256 的 onnx 转成苹果 Core ML 格式（.mlpackage）。
在云端苹果电脑上跑（GitHub Actions 的 macOS runner）。
"""
import coremltools as ct

print("coremltools", ct.__version__)

model = ct.convert(
    "model.onnx",
    source="onnx",
    convert_to="mlprogram",
    minimum_deployment_target=ct.target.iOS16,
    inputs=[ct.TensorType(name="images", shape=(1, 3, 256, 256), dtype=float)],
    compute_precision=ct.precision.FLOAT16,
)
model.save("ios/Model.mlpackage")
print("saved ios/Model.mlpackage")
