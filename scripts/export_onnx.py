"""用 ultralytics 把 YOLOv8n 导出成 ONNX（固定 opset 和输入尺寸，保证每次导出的模型结构一致）

用法：python scripts/export_onnx.py [--weights yolov8n.pt] [--out models/yolov8n.onnx]
权重文件不存在时 ultralytics 会自动下载官方的 yolov8n.pt
"""
import argparse
import shutil
from pathlib import Path

OPSET = 18      # TensorRT 11 / ONNX Runtime 1.20 都支持
IMGSZ = 640     # 固定输入 [1, 3, 640, 640]，不开动态形状


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--out", default="models/yolov8n.onnx")
    a = ap.parse_args()

    from ultralytics import YOLO

    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(a.weights)
    # dynamic=False：形状写死；simplify=True：用 onnxslim 化简计算图；batch=1
    path = model.export(format="onnx", imgsz=IMGSZ, opset=OPSET, dynamic=False, simplify=True, batch=1)
    if Path(path).resolve() != out:
        shutil.move(path, out)
    print(f"已导出 {out}（opset {OPSET}，输入 1x3x{IMGSZ}x{IMGSZ}）")


if __name__ == "__main__":
    main()
