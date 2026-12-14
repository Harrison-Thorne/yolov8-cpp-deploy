# yolov8-cpp-deploy

用 C++ 实现 YOLOv8 推理，有两个后端：ONNX Runtime（CPU）和 TensorRT（GPU，FP32 / FP16）。预处理另有一个手写的 CUDA kernel 版本，可以整段放到 GPU 上做。正确性分两层验证：单张图和 Python（ultralytics）逐框核对，COCO val2017 全部 5000 张图算 mAP。性能用 P50 / P99 分段分析，另外测了多 CUDA 流并行时的吞吐。

![检测结果](results/ort_result.jpg)

## 结果总览

### 单张图的分段耗时

`bus.jpg`（810×1080），模型 YOLOv8n，输入 640×640，单位 ms，每格写的是 **P50 / P99**。

| 方案 | 预处理（CPU） | H2D | 预处理 kernel | 推理 | D2H | 后处理 | 端到端 | 和 Python 对比（框数 / 最大坐标差） |
|---|---|---|---|---|---|---|---|---|
| ORT CPU（FP32） | 1.94 / 2.54 | — | — | 60.38 / 68.03 | — | 1.22 / 1.60 | **63.59 / 71.69** | 5 = 5 / 0.04 px |
| TRT FP32 | 1.47 / 2.12 | 0.41 / 0.53 | — | 2.91 / 7.66 | 0.26 / 0.36 | 1.16 / 1.53 | **6.50 / 11.38** | 5 = 5 / 0.04 px |
| TRT FP16 | 1.47 / 2.17 | 0.40 / 0.55 | — | 1.82 / 5.72 | 0.26 / 0.33 | 1.16 / 1.38 | **5.36 / 9.23** | 5 = 5 / 0.38 px |
| TRT FP16 + GPU 预处理 | 0.32 / 0.63 | 0.22 / 0.31 | 0.08 / 0.20 | 1.77 / 4.18 | 0.25 / 0.32 | 1.16 / 1.47 | **3.98 / 6.68** | 5 = 5 / 0.38 px |

- 出处：ORT 行来自 [`results/breakdown.txt`](results/breakdown.txt) ①（100 帧）；TRT FP32、FP16 两行来自 [`results/timing_trt.txt`](results/timing_trt.txt) ⑤，FP32 和 FP16 逐帧交替，各 300 帧；最后一行来自同一文件 ⑥，四种组合逐帧轮流，各 300 帧（同一轮里 FP16 + CPU 预处理的端到端 P50 是 5.39 ms）。对比列来自 `results/compare_*.txt`。
- GPU 预处理那一行，「预处理（CPU）」只剩把原图拷进锁页内存；H2D 拷的是 uint8 原图（2.6 MB），不是 float 张量（4.9 MB）。
- CPU 上的段用 `steady_clock` 计时，GPU 上的段（H2D、kernel、推理、D2H）用 CUDA event 计时。端到端是一帧从进到出的墙钟时间，各段的 P50 不一定加得起来。
- Python 基准：`yolo predict model=yolov8n.onnx source=bus.jpg save_txt save_conf`，结果在 [`results/python_bus.txt`](results/python_bus.txt)；对比脚本 [`tools/compare.py`](tools/compare.py)，验收标准是坐标差小于 2 px。

### COCO val2017 精度（5000 张）

| 方案 | mAP50-95 | mAP50 | mAP75 | 检测框数 |
|---|---|---|---|---|
| Python `yolo val`（基准） | 0.3734 | 0.5255 | 0.4057 | 881,742 |
| C++ ORT | 0.3733 | 0.5255 | 0.4054 | 881,824 |
| C++ TRT FP32 | 0.3734 | 0.5257 | 0.4057 | 881,625 |
| C++ TRT FP16 | 0.3731 | 0.5257 | 0.4054 | 883,252 |
| C++ TRT FP32 + GPU 预处理 | 0.3735 | 0.5257 | 0.4057 | 881,632 |
| C++ TRT FP16 + GPU 预处理 | 0.3732 | 0.5256 | 0.4056 | 883,191 |

- 出处：`results/coco_map_*.txt`。所有结果（包括 Python 基准保存的 `predictions.json`）都用同一个脚本 [`tools/coco_eval.py`](tools/coco_eval.py)（pycocotools）打分。
- C++ 这边的后处理参数和 `yolo val` 一致：conf 0.001、IoU 0.7、multi_label、每张图最多 300 个框（`PostCfg::eval()`）。对齐时要注意的几处见 [`docs/pitfalls.md`](docs/pitfalls.md) 第 15 条。
- Python 基准用的是同一个 `yolov8n.onnx`，输入固定 640×640（batch 1）。

### 多 CUDA 流并行吞吐（TRT FP16）

COCO val2017 前 500 张图（尺寸各不相同），先全部解码进内存，计时不含 JPEG 解码；每种配置跑 1000 帧，所有配置按顺序跑两轮（[`results/pipeline_trt.txt`](results/pipeline_trt.txt)）。

| 配置 | 吞吐（帧/秒），两轮 | 单帧延迟 P50（ms），两轮 |
|---|---|---|
| 1 个线程/流，CPU 预处理（同步基线） | 185.5 / 186.9 | 5.11 / 5.07 |
| 1 个线程/流，GPU 预处理 | 246.9 / 249.5 | 3.64 / 3.63 |
| 2 个线程/流，CPU 预处理 | 297.5 / 316.8 | 6.41 / 5.66 |
| **2 个线程/流，GPU 预处理** | **375.0 / 403.3** | 4.39 / 4.27 |
| 3 个线程/流，GPU 预处理 | 323.9 / 324.2 | 8.69 / 8.93 |
| 4 个线程/流，GPU 预处理 | 293.8 / 288.5 | 14.09 / 14.33 |

**测试环境**（[`results/env.txt`](results/env.txt)）：Intel i7-12700H（20 个逻辑核）、RTX 3060 Laptop GPU（6 GB）、WSL2 Ubuntu 24.04、CUDA 13.5、TensorRT 11.5.0、ONNX Runtime 1.20.1（C++）、OpenCV 4.6.0、g++ 13.3。笔记本没有锁定 CPU 和 GPU 频率，GPU 测量时会记录 SM 频率（见 [`docs/pitfalls.md`](docs/pitfalls.md) 第 13 条）。

## 关键发现

**1. 换成 TensorRT 后，推理不再是瓶颈，瓶颈转到了 CPU 上的前后处理。**
用 ORT CPU 时，推理占端到端 P50 的 95.0%（[`breakdown.txt`](results/breakdown.txt) ①）。换成 TRT FP32 后，推理 P50 是 2.91 ms，只占端到端 6.50 ms 的 45%；CPU 上的预处理加后处理是 1.47 + 1.16 = 2.63 ms，占 40%。到了 FP16，推理只剩 1.82 ms，占 5.36 ms 的 34%，前后处理占到一半左右（[`timing_trt.txt`](results/timing_trt.txt) ⑤）。端到端 P50 从 ORT 的 63.59 ms 降到 TRT FP32 的 6.50 ms，快约 9.8 倍。

**2. 预处理写成 CUDA kernel 后，FP16 端到端 P50 从 5.39 ms 降到 3.98 ms（快 1.35 倍），检测结果不变。**
一个 kernel 完成 letterbox 缩放、补边、BGR→RGB、÷255、HWC→CHW，每个线程负责输出图上的一个像素（[`src/gpu_preprocess.cu`](src/gpu_preprocess.cu)）。同一轮测量里（[`timing_trt.txt`](results/timing_trt.txt) ⑥），CPU 上只剩拷进锁页内存 0.32 ms（原来预处理 1.49 ms）；H2D 拷 uint8 原图，从 0.40 ms 降到 0.22 ms；kernel 本身 0.08 ms。FP32 端到端 P50 从 6.51 ms 降到 5.05 ms。
缩放部分照着 OpenCV `cv::resize(INTER_LINEAR)` 对 8 位图的定点算法来写，为的是和 CPU 版生成完全相同的输入。在 COCO 5000 张图上逐元素比较（[`gpu_pre_check.txt`](results/gpu_pre_check.txt)）：不需要缩放的 4097 张逐位一致；需要放大的 903 张里有 0.0052% 的元素差 1 个灰度级，从不超过 1。缩小的情况由单元测试覆盖，逐位一致。bus.jpg 上 GPU 预处理和 CPU 预处理的检测结果逐字节相同；COCO 上两者 mAP50-95 相差 0.0001。

**3. C++ 实现在 COCO 上的精度和 Python 基准一致。**
五种 C++ 配置的 mAP50-95 在 0.3731~0.3735 之间，Python 基准是 0.3734，差距都在 0.0003 以内。FP16 比 FP32 低 0.0003。

**4. 多 CUDA 流：2 个流 + GPU 预处理的吞吐是同步基线的 2.0~2.2 倍；流再多反而变慢。**
每个工作线程一个 `TrtDetector`（自己的 execution context、CUDA 流、缓冲区），所有线程共用同一个 engine（[`apps/trt/pipeline_trt.cpp`](apps/trt/pipeline_trt.cpp)）。一个线程在 CPU 上做前后处理时，另一个线程的推理在 GPU 上跑，两边的活重叠起来。2 个流 + GPU 预处理是 375.0 / 403.3 帧/秒，基线是 185.5 / 186.9 帧/秒，单帧延迟 P50 反而更低（4.39 / 4.27 ms 对 5.11 / 5.07 ms）。3 个和 4 个流时吞吐下降、延迟上升到 9~14 ms，这台机器上 2 个流最合适；更多流为什么变慢，没有深入分析。不同线程数下检出框总数完全相同，说明线程之间没有互相干扰。

**5. FP16 比 FP32 推理快 1.60 倍，端到端快 1.21 倍，精度损失可以忽略。**
逐帧交替测量，推理 P50 从 2.91 ms 降到 1.82 ms，端到端从 6.50 ms 降到 5.36 ms。再连跑 5 次，加速比是 1.56 / 1.39 / 1.61 / 1.61 / 1.61（[`timing_trt_repeat.txt`](results/timing_trt_repeat.txt)）；1.39 倍那次测量期间 GPU 降到了 1695 MHz，其他几次在 1980~2017 MHz（[`docs/pitfalls.md`](docs/pitfalls.md) 第 13 条）。和 Python 对比，FP16 的最大坐标差是 0.38 px，FP32 是 0.04 px；5 个框的分数差最大 0.00105。用 trtexec 单独测纯推理，FP32 是 2.14 ms，FP16 是 0.94 ms（[`trtexec_fp32.txt`](results/trtexec_fp32.txt)、[`trtexec_fp16.txt`](results/trtexec_fp16.txt)，GPU Compute Time 中位数），比程序里测到的快：trtexec 是背靠背连续提交任务，程序里每帧之间要等 CPU 做前后处理，GPU 这段时间是空闲的。
FP16 engine 的做法：先用 ModelOpt AutoCast 把 ONNX 转成 FP16，233 个节点转了 231 个（[`autocast_fp16.txt`](results/autocast_fp16.txt)），输入输出保持 FP32，再交给 `build_engine` 构建。

**6. 锁页内存的拷贝比普通内存快：H2D 快约 27%，D2H 快约 44%。**
200 次交替测量，P50：H2D 锁页内存 0.41 ms，普通内存 0.56 ms；D2H 锁页内存 0.27 ms，普通内存 0.48 ms。折算成 H2D 带宽是 12.1 GB/s 对 8.8 GB/s。输入 4.9 MB，输出 2.8 MB（[`timing_trt.txt`](results/timing_trt.txt) ④）。

**7. 只用 CPU 时钟包住 `enqueueV3`，测到的推理时间少了 39%。**
同一批 200 次推理，每次同时记录三个量，P50 分别是：只包住 `enqueueV3` 1.82 ms，CPU 时钟加流同步 3.06 ms，CUDA event 3.00 ms（[`timing_trt.txt`](results/timing_trt.txt) ①）。`enqueueV3` 只负责把任务排进流，返回时 GPU 还没算完。另外，第 1 次调用 `enqueueV3` 花了 113.6 ms，这是懒初始化，所以一定要先预热。
还有一个没查清的现象：本程序里 `enqueueV3` 本身的 CPU 耗时是 1.82 ms，而 trtexec 报告的 Enqueue Time 中位数只有 0.044 ms（FP32）。原因还没查明，可能和 WSL 的 GPU 驱动有关。

**8. ORT 线程数：4 个线程延迟最低，线程开多了反而变慢；追求吞吐时，用多个检测器、每个单线程。**
扫描 intra-op 线程数（关闭自旋，交替测量，P50）：1 线程 184.66 ms，4 线程 85.73 ms（最快），20 线程 108.14 ms，32 线程 127.37 ms（[`threads.txt`](results/threads.txt) ①）。
把 20 个逻辑核分给检测器，有两种分法。1 个检测器用 20 个线程：9.2 帧/秒，单帧 P50 108.1 ms。20 个检测器各用 1 个线程：39.1 帧/秒，单帧 P50 411.6 ms，P99 827.3 ms（同一文件 ②，每种配置跑了两遍，这里取第一遍）。后一种吞吐是前一种的 4.3 倍，但单帧延迟是 3.8 倍。实时单路视频要看延迟，批量离线处理要看吞吐。
注意：扫描时为了不让几个检测器互相抢核，关掉了自旋。默认配置（线程数由 ORT 决定，开着自旋）的推理 P50 是 60.38 ms（[`breakdown.txt`](results/breakdown.txt)），比扫描里最快的 85.73 ms 还快。

**9. 对比 `clock()` 和墙钟时间，能看出 ORT 线程在自旋。**
ORT 开 2 个线程，默认开着自旋。推理一次的墙钟时间是 116.5 ms，`std::clock()` 是 234.3 ms，两个线程同时在算，CPU 时间约是墙钟的两倍。推理完再 sleep 100 ms，CPU 时间是 308.3 ms，多出了大约 74 ms：主线程在睡觉，ORT 工作线程在空转等活。关掉自旋后做同样的测试，CPU 时间 202.0 ms，和只推理时的 200.3 ms 基本一样（[`clocks.txt`](results/clocks.txt) ③）。

**10. CPU 预处理合并成一次遍历后，P50 降了 31%。**
原来的写法是 `cvtColor`、`convertTo`、`split` 分步做，每一步都要把整张图遍历一遍。改成在一个循环里同时完成 BGR→RGB、÷255 和 HWC→CHW 之后，P50 从 2.26 ms 降到 1.55 ms，P99 从 7.11 ms 降到 2.31 ms，两种写法的输出完全一致，最大差为 0（[`breakdown.txt`](results/breakdown.txt) ②）。

更多数字（预热、图优化级别、解码访存顺序、后处理随候选框数量的变化）都在 [`results/`](results/) 里。重构前后检测结果逐字节一致的证明在 [`results/refactor_check.txt`](results/refactor_check.txt)。

## 快速开始

### 依赖（括号里是本机测试用的版本）

- Linux，g++ ≥ 9（13.3），CMake ≥ 3.18（3.28.3）
- OpenCV（4.6.0）：`sudo apt install libopencv-dev`
- ONNX Runtime C++ 预编译包（1.20.1）：从 [Releases](https://github.com/microsoft/onnxruntime/releases) 下载 `onnxruntime-linux-x64-1.20.1.tgz` 并解压
- 可选，TensorRT 部分需要：CUDA Toolkit（13.5）、TensorRT tar 包（11.5.0）
- Python 虚拟环境，用来导出模型、生成基准、算 mAP：ultralytics（8.4.208）、pycocotools；做 FP16 还需要 nvidia-modelopt（0.49.0）

```bash
python3 -m venv ~/venvs/yolo-export
~/venvs/yolo-export/bin/pip install ultralytics onnx onnxslim onnxruntime pycocotools "nvidia-modelopt[onnx]"
```

### 路径设置

```bash
# ONNX Runtime：CMake 默认找 ~/opt/onnxruntime-linux-x64-1.20.1，在别处就用 -DORT_DIR=... 指定
# TensorRT：从环境变量 TRT_DIR 读取；不设置就只构建 ONNX Runtime 部分（GPU 预处理、多流也一起跳过）
export TRT_DIR=/path/to/TensorRT-11.5.0.63
# 虚拟环境不在 ~/venvs/yolo-export 时：
export YOLO_VENV=/path/to/venv
```

### 下载资源、构建、运行

```bash
scripts/get_assets.sh        # 下载 bus.jpg；用 ultralytics 导出 yolov8n.onnx（opset 18，640×640）。可以重复运行
scripts/get_coco.sh          # 可选：下载 COCO val2017（图片 + 标注，约 1 GB），生成 YOLO 格式标签。多流测试和 mAP 评估要用
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release      # 需要时加 -DORT_DIR=...
cmake --build build -j
ctest --test-dir build       # 单元测试：前后处理、GPU 预处理和 CPU 版的一致性
scripts/run_all.sh           # 构建 engine、跑完所有程序、和 Python 对比，原始输出写到 results/
scripts/eval_coco.sh         # COCO mAP：Python 基准 + C++ 各后端，约 20 分钟
```

也可以单独运行某个程序，都在仓库根目录下执行：

```bash
./build/infer models/yolov8n.onnx models/bus.jpg results/ort_result.txt results/ort_result.jpg
./build/build_engine models/yolov8n.onnx models/yolov8n_fp32.engine
./build/infer_trt models/yolov8n_fp16.engine models/bus.jpg out.txt gpu      # 最后的 gpu = 预处理在 GPU 上做
./build/timing_trt models/yolov8n_fp32.engine models/yolov8n_fp16.engine
./build/pipeline_trt models/yolov8n_fp16.engine datasets/coco/images/val2017 500 4
./build/eval_trt models/yolov8n_fp16.engine datasets/coco/images/val2017 fp16.json gpu
python3 tools/compare.py results/ort_result.txt results/python_bus.txt 810 1080
```

## 目录结构

```
include/
  det.h              Box、IoU、NMS、画框
  yolo_prepost.h     letterbox 预处理和后处理（ORT 与 TRT 共用）；PostCfg 区分推理参数和 mAP 评估参数
  ort_detector.h     ONNX Runtime 检测器：预处理 / 推理 / 后处理三段可分开调用
  trt_common.h       CUDA_CHECK、TensorRT logger，显存、锁页内存、流、事件的 RAII 封装
  trt_detector.h     TrtEngine（加载一次、可共享）+ TrtDetector（每个一套 context / 流 / 缓冲区），CUDA event 分段计时
  gpu_preprocess.h   GPU 预处理 kernel 的接口
  bench.h            计时和统计（均值、P50、P90、P99）
src/gpu_preprocess.cu  GPU 预处理 kernel：letterbox + BGR→RGB + ÷255 + HWC→CHW 合在一起
apps/ort/            inspect（看模型的输入输出和元数据）、infer（跑一张图）、options（图优化级别和线程数）
apps/perf/           clocks（计时本身的坑）、warmup（预热和 P99）、breakdown（分段耗时）、threads（线程和吞吐）
apps/trt/            build_engine（ONNX → engine）、infer_trt、timing_trt（GPU 计时、锁页内存、FP16、GPU 预处理）、
                     pipeline_trt（多流并行吞吐）、gpu_pre_check（GPU / CPU 预处理逐元素比较）
apps/eval/           eval_coco.cpp：在 COCO 上跑检测，输出 COCO 格式 JSON（编出 eval_ort、eval_trt 两个程序）
tests/               单元测试（ctest）
tools/               compare.py（和 ultralytics 逐框对比）、coco_labels.py（生成标签和数据集 yaml）、coco_eval.py（pycocotools 打分）
scripts/             get_assets.sh、get_coco.sh、export_onnx.py、run_all.sh、eval_coco.sh
results/             本机实测的原始输出，README 里的数字都出自这里
docs/pitfalls.md     踩坑记录
```

`models/`（onnx / engine / 图片）、`datasets/`、`runs/` 和 `build/` 不进仓库，由脚本生成。

## 设计要点

- **RAII 管理 GPU 资源**：显存（`DeviceBuffer`）、锁页内存（`PinnedBuffer`）、CUDA 流和事件都封装成类，禁止拷贝、允许移动，析构时自动释放。TensorRT 对象用 `std::unique_ptr` 管理（TRT 10 起直接 `delete`）。
- **engine 和 context 分开**：`TrtEngine` 持有 runtime 和 engine，只读，可以用 `shared_ptr` 在多个检测器之间共享；`TrtDetector` 各自创建 execution context、CUDA 流和缓冲区。多流并行时只加载一份 engine。
- **成员声明顺序决定释放顺序**：`TrtEngine` 里 runtime 声明在 engine 前面，`TrtDetector` 里 engine 的 `shared_ptr` 声明在 context 前面，析构时倒过来，正好满足 TensorRT 要求的先释放 context、最后释放 runtime。logger 是整个进程共用的一个静态对象，比所有 TensorRT 对象都活得久。
- **engine 只构建一次，之后缓存复用**：`build_engine` 把编译结果序列化到文件（FP32 用了 64.8 s，FP16 用了 125.1 s，见 [`build_engine_fp32.txt`](results/build_engine_fp32.txt)、[`build_engine_fp16.txt`](results/build_engine_fp16.txt)），`run_all.sh` 发现 engine 已经存在就跳过构建。engine 和 TensorRT 版本、GPU 型号绑定，反序列化失败时会报错退出，提示需要重新构建。
- **ORT 和 TRT 共用前后处理**：两个检测器都调用 `yolo_prepost.h`，保证 CPU 路径上两个后端的输入完全相同，结果差异只可能来自推理本身。CPU 预处理直接写进锁页内存，省掉一次拷贝；GPU 预处理时，锁页内存里放的是原图，按需扩容。
- **每一步改动都有验证**：重构前后 bus.jpg 的检测结果逐字节比较；GPU 预处理和 CPU 版逐元素比较；最终在 COCO 上用 mAP 兜底。

## 下一步计划

- [ ] batch > 1：现在的 engine 是静态 batch 1，多流并行靠多个 context；换成动态 batch 后可以和多流方案对比
- [ ] 后处理（解码 + NMS）也放到 GPU 上，现在每帧还有约 1.2 ms 在 CPU 上
- [ ] INT8 量化（需要校准集），和 FP16 对比精度与速度
- [ ] 应用到 PCB 缺陷检测（PKU-Market-PCB，6 类缺陷）

## 许可证

MIT
