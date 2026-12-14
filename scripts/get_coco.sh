#!/usr/bin/env bash
# 下载 COCO val2017（5000 张图 + 官方标注）到 datasets/coco/，用于 mAP 评估和多图吞吐测试。
# 约 1 GB，不进 git。重复运行是安全的：已经完成的步骤直接跳过。
#
# 目录按 ultralytics 的约定摆放，yolo val 可以直接用：
#   datasets/coco/annotations/instances_val2017.json   官方标注（pycocotools 用）
#   datasets/coco/images/val2017/*.jpg                  5000 张图
#   datasets/coco/labels/val2017/*.txt                  由官方标注转换出的 YOLO 格式标签（yolo val 用）
#   datasets/coco/val2017.txt                           图片列表
set -euo pipefail
cd "$(dirname "$0")/.."

D=datasets/coco
YOLO_VENV="${YOLO_VENV:-$HOME/venvs/yolo-export}"
mkdir -p "$D/images"

fetch() {   # fetch URL 目标文件：断点续传，下完再改名，避免留下半截文件被当成完整的
    [[ -s "$2" ]] && { echo "[跳过] $2 已存在"; return; }
    echo "[下载] $1"
    curl -fL --retry 10 --retry-delay 5 --retry-all-errors -C - -o "$2.part" "$1"
    mv "$2.part" "$2"
}

if [[ -s "$D/annotations/instances_val2017.json" ]]; then
    echo "[跳过] 标注已解压"
else
    fetch http://images.cocodataset.org/annotations/annotations_trainval2017.zip "$D/annotations_trainval2017.zip"
    # 用 Python 自带的 zipfile 解压（不依赖 unzip 命令）；只取 val 的检测标注
    python3 -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extract("annotations/instances_val2017.json", sys.argv[2])' \
        "$D/annotations_trainval2017.zip" "$D"
    rm -f "$D/annotations_trainval2017.zip"
fi

if [[ -d "$D/images/val2017" && $(ls "$D/images/val2017" | wc -l) -eq 5000 ]]; then
    echo "[跳过] 图片已解压（5000 张）"
else
    fetch http://images.cocodataset.org/zips/val2017.zip "$D/val2017.zip"
    python3 -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$D/val2017.zip" "$D/images"
    rm -f "$D/val2017.zip"
fi

if [[ -d "$D/labels/val2017" && -s "$D/val2017.txt" ]]; then
    echo "[跳过] YOLO 标签和图片列表已生成"
else
    "$YOLO_VENV/bin/python" tools/coco_labels.py "$D"
fi
echo "完成：$(ls "$D/images/val2017" | wc -l) 张图，$(ls "$D/labels/val2017" | wc -l) 个标签文件"
