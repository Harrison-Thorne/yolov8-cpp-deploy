#!/usr/bin/env bash
# COCO val2017（5000 张）mAP 评估：Python 基准 + C++ 各后端，全部用同一个 pycocotools 脚本打分
# 先运行 scripts/get_coco.sh 和 scripts/run_all.sh（要用到 engine）。耗时约 20 分钟（ORT CPU 和 Python 基准占大头）
# 检测结果 JSON 很大，放在 runs/coco/（不进 git）；评估输出写进 results/coco_*.txt
set -uo pipefail
cd "$(dirname "$0")/.."

YOLO_VENV="${YOLO_VENV:-$HOME/venvs/yolo-export}"
PY="$YOLO_VENV/bin/python"
ANN=datasets/coco/annotations/instances_val2017.json
IMG=datasets/coco/images/val2017
R=results
J=runs/coco
mkdir -p "$J" "$R"
FAILED=()

[[ -s "$ANN" ]] || { echo "没有 COCO 数据，先运行 scripts/get_coco.sh"; exit 1; }

run_step() {   # run_step 名字 命令...：完整输出写进 results/名字.txt
    local name="$1"; shift
    echo "========== $name =========="
    { echo "\$ $*"; echo; } > "$R/$name.txt"
    "$@" 2>&1 | tee -a "$R/$name.txt"
    local rc=${PIPESTATUS[0]}
    [[ $rc -ne 0 ]] && { echo "[退出码 $rc]" | tee -a "$R/$name.txt"; FAILED+=("$name"); }
    return $rc
}

# ---------- 1. Python 基准：ultralytics 自己的验证流程（conf 0.001、iou 0.7、multi_label） ----------
rm -rf runs/detect/val
run_step coco_python_val "$YOLO_VENV/bin/yolo" val model=models/yolov8n.onnx data=datasets/coco.yaml \
    imgsz=640 batch=1 conf=0.001 iou=0.7 save_json=True exist_ok=True plots=False
cp runs/detect/val/predictions.json "$J/python.json" 2>/dev/null || FAILED+=("python.json")

# ---------- 2. C++：生成检测结果 ----------
run_step coco_det_ort      ./build/eval_ort models/yolov8n.onnx        "$IMG" "$J/ort.json"
if [[ -x build/eval_trt ]]; then
    run_step coco_det_trt_fp32     ./build/eval_trt models/yolov8n_fp32.engine "$IMG" "$J/trt_fp32.json"
    run_step coco_det_trt_fp16     ./build/eval_trt models/yolov8n_fp16.engine "$IMG" "$J/trt_fp16.json"
    run_step coco_det_trt_fp32_gpu ./build/eval_trt models/yolov8n_fp32.engine "$IMG" "$J/trt_fp32_gpu.json" gpu
    run_step coco_det_trt_fp16_gpu ./build/eval_trt models/yolov8n_fp16.engine "$IMG" "$J/trt_fp16_gpu.json" gpu
fi

# ---------- 3. 统一用 pycocotools 打分 ----------
for name in python ort trt_fp32 trt_fp16 trt_fp32_gpu trt_fp16_gpu; do
    [[ -s "$J/$name.json" ]] && run_step "coco_map_$name" "$PY" tools/coco_eval.py "$ANN" "$J/$name.json" "$name"
done

# ---------- 4. GPU 预处理和 CPU 版逐元素对比 ----------
[[ -x build/gpu_pre_check ]] && run_step gpu_pre_check ./build/gpu_pre_check "$IMG"

sed -i "s|$HOME|~|g" "$R"/coco_*.txt "$R"/gpu_pre_check.txt 2>/dev/null
echo
echo "mAP 汇总："
grep -h "^mAP50-95" "$R"/coco_map_*.txt | paste <(ls "$R"/coco_map_*.txt | xargs -n1 basename) - 2>/dev/null
if [[ ${#FAILED[@]} -eq 0 ]]; then echo "全部完成"; else echo "这些步骤失败：${FAILED[*]}"; exit 1; fi
