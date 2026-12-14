#!/usr/bin/env bash
# 准备测试图片和模型，放进 models/（这个目录不进 git）。重复运行是安全的：已经有的文件直接跳过。
#
# 环境变量（都可以不设）：
#   YOLO_VENV          装了 ultralytics 的 Python 虚拟环境，默认 ~/venvs/yolo-export
#   FALLBACK_ONNX_DIR  导出失败时从这里复制 yolov8n.onnx，默认 ~/cpp-lab/16_ort/models
set -euo pipefail
cd "$(dirname "$0")/.."

YOLO_VENV="${YOLO_VENV:-$HOME/venvs/yolo-export}"
FALLBACK_ONNX_DIR="${FALLBACK_ONNX_DIR:-$HOME/cpp-lab/16_ort/models}"
mkdir -p models

# ---------- 测试图片 ----------
if [[ -s models/bus.jpg ]]; then
    echo "[跳过] models/bus.jpg 已存在"
else
    echo "[下载] bus.jpg"
    curl -fL --retry 3 -o models/bus.jpg.part https://github.com/ultralytics/assets/releases/download/v0.0.0/bus.jpg
    mv models/bus.jpg.part models/bus.jpg
fi

# ---------- ONNX 模型 ----------
if [[ -s models/yolov8n.onnx ]]; then
    echo "[跳过] models/yolov8n.onnx 已存在"
    exit 0
fi

exported=0
if [[ -x "$YOLO_VENV/bin/python" ]]; then
    echo "[导出] 用 $YOLO_VENV 里的 ultralytics 导出 yolov8n.onnx"
    # 在 models/ 里运行：自动下载的 yolov8n.pt 也落在 models/，不会弄脏仓库根目录
    if (cd models && "$YOLO_VENV/bin/python" ../scripts/export_onnx.py --weights yolov8n.pt --out yolov8n.onnx); then
        exported=1
    else
        echo "[警告] 导出失败"
    fi
else
    echo "[警告] 没找到 $YOLO_VENV/bin/python（用 YOLO_VENV=... 指定）"
fi

if [[ $exported -eq 0 ]]; then
    if [[ -s "$FALLBACK_ONNX_DIR/yolov8n.onnx" ]]; then
        echo "[复制] $FALLBACK_ONNX_DIR/yolov8n.onnx"
        cp "$FALLBACK_ONNX_DIR/yolov8n.onnx" models/yolov8n.onnx
    else
        echo "[错误] 拿不到 yolov8n.onnx：请装好 ultralytics（见 README），或设置 FALLBACK_ONNX_DIR" >&2
        exit 1
    fi
fi
echo "完成：$(ls -l models/yolov8n.onnx)"
