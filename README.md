# yolov8-cpp-deploy

用 C++ 实现 YOLOv8 推理，有两个后端：ONNX Runtime（CPU）和 TensorRT（GPU）。正确性用 Python（ultralytics）的结果逐框核对，性能用 P50 / P99 分析。

![检测结果](results/ort_result.jpg)

## 结果总览

单张 `bus.jpg`（810×1080），模型 YOLOv8n，输入 640×640，单位 ms，每格写的是 **P50 / P99**。

| 方案 | 预处理 | H2D | 推理 | D2H | 后处理 | 端到端 | 和 Python 对比（框数 / 最大坐标差） |
|---|---|---|---|---|---|---|---|
| ORT CPU（FP32） | 1.93 / 2.48 | — | 54.76 / 64.24 | — | 1.17 / 1.49 | **57.70 / 67.29** | 5 = 5 / 0.04 px |
| TRT FP32 | 1.44 / 1.73 | 0.40 / 0.47 | 2.79 / 4.72 | 0.26 / 0.33 | 1.13 / 1.35 | **6.20 / 8.28** | 5 = 5 / 0.04 px |
| TRT FP16 | 1.43 / 1.70 | 0.40 / 0.46 | 1.69 / 3.96 | 0.26 / 0.29 | 1.13 / 1.29 | **5.08 / 7.28** | 5 = 5 / 0.38 px |

- 出处：ORT 行来自 [`results/breakdown.txt`](results/breakdown.txt) ①（100 帧）；两行 TRT 来自 [`results/timing_trt.txt`](results/timing_trt.txt) ⑤，FP32 和 FP16 逐帧交替，各 300 帧；对比列来自 [`results/compare_ort.txt`](results/compare_ort.txt)、[`compare_trt_fp32.txt`](results/compare_trt_fp32.txt)、[`compare_trt_fp16.txt`](results/compare_trt_fp16.txt)。
- 预处理、后处理在 CPU 上，用 `steady_clock` 计时；H2D、推理、D2H 用 CUDA event 计时。端到端是一帧从进到出的墙钟时间，各段的 P50 不一定加得起来。
- Python 基准：`yolo predict model=yolov8n.onnx source=bus.jpg save_txt save_conf`，结果存在 [`results/python_bus.txt`](results/python_bus.txt)。对比脚本是 [`tools/compare.py`](tools/compare.py)，验收标准是坐标差小于 2 px。

**测试环境**（[`results/env.txt`](results/env.txt)）：Intel i7-12700H（20 个逻辑核）、RTX 3060 Laptop GPU（6 GB）、WSL2 Ubuntu 24.04、CUDA 13.5、TensorRT 11.5.0、ONNX Runtime 1.20.1（C++）、OpenCV 4.6.0、g++ 13.3。笔记本没有锁定 CPU 和 GPU 频率。

## 关键发现

**1. 换成 TensorRT 后，推理不再是瓶颈，瓶颈转到了 CPU 上的前后处理。**
用 ORT CPU 时，推理占端到端 P50 的 94.9%（[`breakdown.txt`](results/breakdown.txt) ①）。换成 TRT FP32 后，推理 P50 是 2.79 ms，只占端到端 6.20 ms 的 45%；CPU 上的预处理加后处理是 1.44 + 1.13 = 2.57 ms，占 41%。到了 FP16，推理只剩 1.69 ms，占 5.08 ms 的 33%，前后处理 2.56 ms 占到一半（[`timing_trt.txt`](results/timing_trt.txt) ⑤）。端到端 P50 从 ORT 的 57.70 ms 降到 TRT FP32 的 6.20 ms，快约 9.3 倍。下一步如果还要提速，应该先把预处理挪到 GPU 上。

**2. FP16 比 FP32 推理快 1.65 倍，端到端快 1.22 倍，精度损失可以忽略。**
逐帧交替测量，推理 P50 从 2.79 ms 降到 1.69 ms，端到端从 6.20 ms 降到 5.08 ms。连跑 3 次，加速比是 1.65 / 1.66 / 1.65（[`timing_trt_repeat.txt`](results/timing_trt_repeat.txt)）。和 Python 对比，FP16 的最大坐标差是 0.38 px，FP32 是 0.04 px；5 个框的分数差最大 0.00105（[`compare_trt_fp16.txt`](results/compare_trt_fp16.txt)；分数差由 [`python_bus.txt`](results/python_bus.txt) 和 [`trt_fp16_result.txt`](results/trt_fp16_result.txt) 逐行相减得到）。用 trtexec 单独测纯推理，FP32 是 2.13 ms，FP16 是 0.94 ms（[`trtexec_fp32.txt`](results/trtexec_fp32.txt)、[`trtexec_fp16.txt`](results/trtexec_fp16.txt)，GPU Compute Time 中位数），比程序里测到的快。trtexec 是背靠背连续提交任务；程序里每帧之间要等 CPU 做大约 2.6 ms 的前后处理，GPU 这段时间是空闲的。
FP16 engine 是这样做出来的：先用 ModelOpt AutoCast 把 ONNX 转成 FP16，233 个节点转了 231 个（[`autocast_fp16.txt`](results/autocast_fp16.txt)），输入输出保持 FP32，再交给 `build_engine` 构建。

**3. 锁页内存的拷贝比普通内存快：H2D 快约 20%，D2H 快约 40%。**
200 次交替测量，P50：H2D 锁页内存 0.40 ms，普通内存 0.50 ms；D2H 锁页内存 0.26 ms，普通内存 0.45 ms。折算成 H2D 带宽是 12.3 GB/s 对 9.8 GB/s。输入 4.9 MB，输出 2.8 MB（[`timing_trt.txt`](results/timing_trt.txt) ④）。

**4. 只用 CPU 时钟包住 `enqueueV3`，测到的推理时间少了 43%。**
同一批 200 次推理，每次同时记录三个量，P50 分别是：只包住 `enqueueV3` 1.63 ms，CPU 时钟加流同步 2.92 ms，CUDA event 2.87 ms（[`timing_trt.txt`](results/timing_trt.txt) ①）。`enqueueV3` 只负责把任务排进流，返回时 GPU 还没算完。另外，第 1 次调用 `enqueueV3` 花了 107.27 ms，这是懒初始化，所以一定要先预热。
还有一个没查清的现象：本程序里 `enqueueV3` 本身的 CPU 耗时是 1.63 ms，而 trtexec 报告的 Enqueue Time 中位数只有 0.033 ms。原因还没查明，可能和 WSL 的 GPU 驱动有关。

**5. ORT 线程数：4 个线程延迟最低，线程开多了反而变慢；追求吞吐时，用多个检测器、每个单线程。**
扫描 intra-op 线程数（关闭自旋，交替测量，P50）：1 线程 176.95 ms，4 线程 80.48 ms（最快），20 线程 105.37 ms，32 线程 123.57 ms（[`threads.txt`](results/threads.txt) ①）。
把 20 个逻辑核分给检测器，有两种分法。1 个检测器用 20 个线程：9.5 FPS，单帧 P50 105.0 ms。20 个检测器各用 1 个线程：45.3 FPS，单帧 P50 346.2 ms，P99 791.2 ms（同一文件 ②，每种配置跑了两遍，这里取第一遍）。后一种吞吐是前一种的 4.8 倍，但单帧延迟是 3.3 倍。所以实时单路视频要看延迟，批量离线处理要看吞吐。
注意：扫描时为了不让几个检测器互相抢核，关掉了自旋。默认配置（线程数由 ORT 决定，开着自旋）的推理 P50 是 54.76 ms（[`breakdown.txt`](results/breakdown.txt)），比扫描里最快的 80.48 ms 还快。

**6. 对比 `clock()` 和墙钟时间，能看出 ORT 线程在自旋。**
ORT 开 2 个线程，默认开着自旋。推理一次的墙钟时间是 99.3 ms，`std::clock()` 是 200.9 ms，因为两个线程同时在算，CPU 时间正好是墙钟的两倍。推理完再 sleep 100 ms：墙钟 199.9 ms，CPU 时间 296.7 ms。主线程在睡觉，CPU 时间却多出了大约 96 ms，这就是 ORT 工作线程在空转等活。关掉自旋后做同样的测试，CPU 时间是 194.0 ms，没有多出来；代价是单次推理从 99.3 ms 变成 112.1 ms（[`clocks.txt`](results/clocks.txt) ③）。

**7. 预处理合并成一次遍历后，P50 降了 27%。**
原来的写法是 `cvtColor`、`convertTo`、`split` 分步做，每一步都要把整张图遍历一遍。改成在一个循环里同时完成 BGR→RGB、÷255 和 HWC→CHW 之后，P50 从 2.07 ms 降到 1.51 ms，P99 从 2.46 ms 降到 1.77 ms，两种写法的输出完全一致，最大差为 0（[`breakdown.txt`](results/breakdown.txt) ②）。在 TRT 方案里，预处理占端到端时间的四分之一左右，这个优化是有意义的。

更多数字（预热、图优化级别、解码访存顺序、后处理随候选框数量的变化）都在 [`results/`](results/) 里。重构前后检测结果逐字节一致的证明在 [`results/refactor_check.txt`](results/refactor_check.txt)。

## 快速开始

### 依赖（括号里是本机测试用的版本）

- Linux，g++ ≥ 9（13.3），CMake ≥ 3.18（3.28.3）
- OpenCV（4.6.0）：`sudo apt install libopencv-dev`
- ONNX Runtime C++ 预编译包（1.20.1）：从 [Releases](https://github.com/microsoft/onnxruntime/releases) 下载 `onnxruntime-linux-x64-1.20.1.tgz` 并解压
- 可选，TensorRT 部分需要：CUDA Toolkit（13.5）、TensorRT tar 包（11.5.0）
- Python 虚拟环境，用来导出模型和生成基准：ultralytics（8.4.208）；做 FP16 还需要 nvidia-modelopt（0.49.0）

```bash
python3 -m venv ~/venvs/yolo-export
~/venvs/yolo-export/bin/pip install ultralytics onnx onnxslim onnxruntime "nvidia-modelopt[onnx]"
```

### 路径设置

```bash
# ONNX Runtime：CMake 默认找 ~/opt/onnxruntime-linux-x64-1.20.1，在别处就用 -DORT_DIR=... 指定
# TensorRT：从环境变量 TRT_DIR 读取；不设置就只构建 ONNX Runtime 部分
export TRT_DIR=/path/to/TensorRT-11.5.0.63
# 虚拟环境不在 ~/venvs/yolo-export 时：
export YOLO_VENV=/path/to/venv
```

### 下载资源、构建、运行

```bash
scripts/get_assets.sh        # 下载 bus.jpg；用 ultralytics 导出 yolov8n.onnx（opset 18，640×640）。可以重复运行
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release      # 需要时加 -DORT_DIR=...
cmake --build build -j
scripts/run_all.sh           # 构建 engine、跑完所有程序、和 Python 对比，原始输出写到 results/
```

也可以单独运行某个程序，都在仓库根目录下执行：

```bash
./build/infer models/yolov8n.onnx models/bus.jpg results/ort_result.txt results/ort_result.jpg
./build/build_engine models/yolov8n.onnx models/yolov8n_fp32.engine
./build/infer_trt models/yolov8n_fp32.engine models/bus.jpg results/trt_fp32_result.txt
./build/timing_trt models/yolov8n_fp32.engine models/yolov8n_fp16.engine
python3 tools/compare.py results/ort_result.txt results/python_bus.txt 810 1080
```

## 目录结构

```
include/
  det.h              Box、IoU、NMS、画框
  yolo_prepost.h     letterbox 预处理和后处理（ORT 与 TRT 共用这一份）
  ort_detector.h     ONNX Runtime 检测器：预处理 / 推理 / 后处理三段可分开调用
  trt_common.h       CUDA_CHECK、TensorRT logger，显存、锁页内存、流、事件的 RAII 封装
  trt_detector.h     TensorRT 检测器：加载 engine，H2D → enqueueV3 → D2H，CUDA event 分段计时
  bench.h            计时和统计（均值、P50、P90、P99）
apps/ort/            inspect（看模型的输入输出和元数据）、infer（跑一张图）、options（图优化级别和线程数）
apps/perf/           clocks（计时本身的坑）、warmup（预热和 P99）、breakdown（分段耗时）、threads（线程和吞吐）
apps/trt/            build_engine（ONNX → engine）、infer_trt、timing_trt（GPU 计时、锁页内存、FP16）
tools/compare.py     和 ultralytics 的结果逐框对比
scripts/             get_assets.sh、export_onnx.py、run_all.sh
results/             本机实测的原始输出，README 里的数字都出自这里
docs/pitfalls.md     踩坑记录
```

`models/`（onnx / engine / 图片）和 `build/` 不进仓库，由脚本生成。

## 设计要点

- **RAII 管理 GPU 资源**：显存（`DeviceBuffer`）、锁页内存（`PinnedBuffer`）、CUDA 流和事件都封装成类，禁止拷贝、允许移动，析构时自动释放。TensorRT 对象用 `std::unique_ptr` 管理（TRT 10 起直接 `delete`）。
- **成员声明顺序决定释放顺序**：`TrtDetector` 里按 runtime → engine → context → 流、事件、缓冲区的顺序声明，析构时倒过来，正好满足 TensorRT 要求的先释放 context、最后释放 runtime。logger 是整个进程共用的一个静态对象，比所有 TensorRT 对象都活得久。`OrtDetector` 里同样让 `Ort::Env` 声明在 `Ort::Session` 前面。
- **engine 只构建一次，之后缓存复用**：`build_engine` 把编译结果序列化到文件（FP32 用了 64.8 s，FP16 用了 125.1 s，见 [`build_engine_fp32.txt`](results/build_engine_fp32.txt)、[`build_engine_fp16.txt`](results/build_engine_fp16.txt)），`run_all.sh` 发现 engine 已经存在就跳过构建。engine 和 TensorRT 版本、GPU 型号绑定，反序列化失败时 `TrtDetector` 会报错退出，提示可能是用别的 TensorRT 版本或别的 GPU 编译的，需要重新构建。
- **ORT 和 TRT 共用前后处理**：两个检测器都调用 `yolo_prepost.h`，保证两个后端的输入完全相同，结果差异只可能来自推理本身。预处理直接写进锁页内存，省掉一次拷贝。

## 下一步计划

- [ ] INT8 量化（需要校准集），和 FP16 对比精度与速度
- [ ] 用 CUDA kernel 做预处理（letterbox、归一化、HWC→CHW 合在一个 kernel 里），把 CPU 上约 1.4 ms 的预处理挪到 GPU
- [ ] 多 CUDA 流流水线：让预处理、拷贝、推理、后处理在相邻帧之间重叠
- [ ] 应用到 PCB 缺陷检测（PKU-Market-PCB，6 类缺陷）

## 许可证

MIT
