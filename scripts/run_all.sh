#!/usr/bin/env bash
# 一键：构建 → Python 基准 → 跑全部程序 → 和 Python 逐框对比 → 记录环境。所有原始输出存进 results/
# 某一步失败不会中断后面的步骤；失败的步骤在 results/<名字>.txt 末尾记下退出码，最后汇总打印。
#
# 环境变量（都可以不设）：
#   YOLO_VENV   装了 ultralytics / nvidia-modelopt 的虚拟环境，默认 ~/venvs/yolo-export
#   ORT_DIR     ONNX Runtime 解压目录（传给 CMake）
#   TRT_DIR     TensorRT 解压目录；不设就跳过所有 TensorRT 步骤
#   REBUILD_ENGINE=1  已有 engine 也重新构建
set -uo pipefail
cd "$(dirname "$0")/.."

YOLO_VENV="${YOLO_VENV:-$HOME/venvs/yolo-export}"
PY="$YOLO_VENV/bin/python"
R=results
mkdir -p "$R"
FAILED=()

# run_step 名字 命令...：完整输出（stdout + stderr）写进 results/名字.txt，同时打印到终端
run_step() {
    local name="$1"; shift
    echo "========== $name =========="
    { echo "\$ $*"; echo; } > "$R/$name.txt"
    "$@" 2>&1 | tee -a "$R/$name.txt"
    local rc=${PIPESTATUS[0]}
    if [[ $rc -ne 0 ]]; then
        echo "[退出码 $rc]" | tee -a "$R/$name.txt"
        FAILED+=("$name")
    fi
    return $rc
}

# ---------- 0. 资源和构建 ----------
bash scripts/get_assets.sh || { echo "拿不到模型/图片，停止"; exit 1; }
cmake_args=(-DCMAKE_BUILD_TYPE=Release)
[[ -n "${ORT_DIR:-}" ]] && cmake_args+=(-DORT_DIR="$ORT_DIR")
cmake -S . -B build "${cmake_args[@]}" && cmake --build build -j || { echo "构建失败，停止"; exit 1; }
run_step unit_tests ctest --test-dir build --output-on-failure
HAVE_TRT=0
[[ -x build/build_engine ]] && HAVE_TRT=1

# ---------- 1. Python（ultralytics）基准 ----------
rm -rf runs/detect/predict  # 默认输出目录：runs/detect/predict
run_step python_predict "$YOLO_VENV/bin/yolo" predict model=models/yolov8n.onnx source=models/bus.jpg \
    imgsz=640 save_txt=True save_conf=True exist_ok=True
cp runs/detect/predict/labels/bus.txt "$R/python_bus.txt" 2>/dev/null || FAILED+=("python_bus.txt")

# ---------- 2. ONNX Runtime（CPU） ----------
run_step inspect ./build/inspect models/yolov8n.onnx
run_step infer   ./build/infer models/yolov8n.onnx models/bus.jpg "$R/ort_result.txt" "$R/ort_result.jpg"
run_step options ./build/options

# ---------- 3. 性能测量（CPU） ----------
for p in clocks warmup breakdown threads; do run_step "$p" "./build/$p"; done

# ---------- 4. TensorRT（GPU） ----------
if [[ $HAVE_TRT -eq 1 ]]; then
    if [[ "${REBUILD_ENGINE:-0}" == 1 || ! -s models/yolov8n_fp32.engine ]]; then
        run_step build_engine_fp32 ./build/build_engine models/yolov8n.onnx models/yolov8n_fp32.engine
    else
        echo "[跳过] models/yolov8n_fp32.engine 已存在（REBUILD_ENGINE=1 可强制重建）"
    fi
    # FP16：TensorRT 11 是强类型网络，精度由 ONNX 决定 → 用 ModelOpt AutoCast 生成 FP16 的 ONNX（输入输出保持 FP32）
    if [[ ! -s models/yolov8n_fp16.onnx ]]; then
        run_step autocast_fp16 "$PY" -m modelopt.onnx.autocast --onnx_path models/yolov8n.onnx \
            --output_path models/yolov8n_fp16.onnx --low_precision_type fp16 --keep_io_types
    fi
    if [[ -s models/yolov8n_fp16.onnx ]] && [[ "${REBUILD_ENGINE:-0}" == 1 || ! -s models/yolov8n_fp16.engine ]]; then
        run_step build_engine_fp16 ./build/build_engine models/yolov8n_fp16.onnx models/yolov8n_fp16.engine
    fi

    run_step infer_trt_fp32 ./build/infer_trt models/yolov8n_fp32.engine models/bus.jpg "$R/trt_fp32_result.txt"
    if [[ -s models/yolov8n_fp16.engine ]]; then
        run_step infer_trt_fp16 ./build/infer_trt models/yolov8n_fp16.engine models/bus.jpg "$R/trt_fp16_result.txt"
        run_step infer_trt_fp16_gpupre ./build/infer_trt models/yolov8n_fp16.engine models/bus.jpg "$R/trt_fp16_gpupre_result.txt" gpu
        run_step timing_trt ./build/timing_trt models/yolov8n_fp32.engine models/yolov8n_fp16.engine
        # 稳定性：再完整跑 5 次，只留两行汇总（FP32/FP16 加速比、GPU 预处理四种组合），各自带着测量期间的 GPU 频率
        run_step timing_trt_repeat bash -c 'for i in 1 2 3 4 5; do echo "## 第 $i 次"; ./build/timing_trt models/yolov8n_fp32.engine models/yolov8n_fp16.engine 2>&1 | grep -E "交替测量下|P50 汇总"; done'
    else
        run_step timing_trt ./build/timing_trt models/yolov8n_fp32.engine
    fi

    # 多流并行吞吐：要用 COCO 的 500 张不同的图（scripts/get_coco.sh 下载）；没有数据就跳过
    if [[ -s models/yolov8n_fp16.engine && -d datasets/coco/images/val2017 ]]; then
        run_step pipeline_trt ./build/pipeline_trt models/yolov8n_fp16.engine datasets/coco/images/val2017 500 4
    else
        echo "[跳过] pipeline_trt：没有 FP16 engine 或 COCO 图片（先运行 scripts/get_coco.sh）"
    fi

    # trtexec 作为参照：GPU Compute Time 是 TensorRT 官方工具测的纯推理时间
    if [[ -x "$TRT_DIR/bin/trtexec" ]]; then
        run_step trtexec_fp32 "$TRT_DIR/bin/trtexec" --loadEngine=models/yolov8n_fp32.engine --warmUp=500 --duration=10
        [[ -s models/yolov8n_fp16.engine ]] && \
            run_step trtexec_fp16 "$TRT_DIR/bin/trtexec" --loadEngine=models/yolov8n_fp16.engine --warmUp=500 --duration=10
    fi
else
    echo "[跳过] 没有构建 TensorRT 部分（TRT_DIR 未设置或找不到）"
fi

# ---------- 5. 和 Python 逐框对比（bus.jpg 是 810×1080） ----------
W=810; H=1080
[[ -s "$R/ort_result.txt" ]] && run_step compare_ort python3 tools/compare.py "$R/ort_result.txt" "$R/python_bus.txt" $W $H
[[ -s "$R/trt_fp32_result.txt" ]] && run_step compare_trt_fp32 python3 tools/compare.py "$R/trt_fp32_result.txt" "$R/python_bus.txt" $W $H
[[ -s "$R/trt_fp16_result.txt" ]] && run_step compare_trt_fp16 python3 tools/compare.py "$R/trt_fp16_result.txt" "$R/python_bus.txt" $W $H
[[ -s "$R/trt_fp16_gpupre_result.txt" ]] && run_step compare_trt_fp16_gpupre python3 tools/compare.py "$R/trt_fp16_gpupre_result.txt" "$R/python_bus.txt" $W $H

# ---------- 6. 环境信息 ----------
{
    echo "## 日期";            date -Iseconds
    echo; echo "## 系统";      uname -srm; grep PRETTY_NAME /etc/os-release
    echo; echo "## CPU";       lscpu | grep -E "^(Model name|CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\))"
    echo; echo "## nvidia-smi"; nvidia-smi 2>&1
    echo; echo "## nvcc --version"; nvcc --version 2>&1
    echo; echo "## TensorRT"
    if [[ -n "${TRT_DIR:-}" && -f "$TRT_DIR/include/NvInferVersion.h" ]]; then
        grep -E "#define TRT_(MAJOR|MINOR|PATCH|BUILD)_ENTERPRISE |#define NV_TENSORRT_(MAJOR|MINOR|PATCH|BUILD) " "$TRT_DIR/include/NvInferVersion.h"
        ls "$TRT_DIR"/lib/libnvinfer.so.* | xargs -n1 basename
    else echo "未找到"; fi
    echo; echo "## ONNX Runtime（C++）"
    ort_dir="$(grep -m1 '^ORT_DIR:' build/CMakeCache.txt | cut -d= -f2)"
    ls "$ort_dir"/lib/libonnxruntime.so.* 2>/dev/null | xargs -n1 basename
    echo; echo "## OpenCV（C++）"; pkg-config --modversion opencv4 2>&1
    echo; echo "## 编译器";      g++ --version | head -1; cmake --version | head -1
    echo; echo "## Python 环境（基准 / 导出 / AutoCast）"
    "$PY" -c "import sys,ultralytics,torch,onnx,onnxruntime;print('python',sys.version.split()[0]);print('ultralytics',ultralytics.__version__);print('torch',torch.__version__);print('onnx',onnx.__version__);print('onnxruntime',onnxruntime.__version__)" 2>&1
    "$PY" -c "import modelopt;print('nvidia-modelopt',modelopt.__version__)" 2>&1 | tail -1
} > "$R/env.txt" 2>&1
# 把个人主目录换成 ~，结果文件里不留绝对路径
sed -i "s|$HOME|~|g" "$R"/*.txt
# trtexec 会打印 GPU 的硬件 UUID，公开仓库里隐去
sed -i -E 's/GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/GPU-<已隐去>/g' "$R"/*.txt

echo
if [[ ${#FAILED[@]} -eq 0 ]]; then echo "全部完成，输出在 $R/"; else echo "完成，但这些步骤失败：${FAILED[*]}"; exit 1; fi
