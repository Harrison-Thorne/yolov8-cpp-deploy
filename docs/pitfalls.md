# 踩坑记录

每条按 现象 → 原因 → 修法 写。有数字的都注明了出处，原始输出在 [`results/`](../results/)。

## ONNX Runtime

### 1. `GetTensorTypeAndShapeInfo()` 在临时对象上调用，拿到的是悬空视图

- **现象**：打印输出张量形状时，程序直接崩溃，或者读到一串垃圾形状。
- **原因**：
  ```cpp
  auto tinfo = session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();   // 错
  ```
  `GetTensorTypeAndShapeInfo()` 返回的是一个**不拥有数据的视图**，指向 `TypeInfo` 内部。`GetOutputTypeInfo(i)` 返回的 `TypeInfo` 是临时对象，这一行结束就析构了，`tinfo` 指向的内存随之失效。
- **修法**：先用一个具名变量把 `TypeInfo` 留住，让它活得比视图久。
  ```cpp
  Ort::TypeInfo ti = session.GetOutputTypeInfo(i);
  auto tinfo = ti.GetTensorTypeAndShapeInfo();
  ```
  见 [`apps/ort/inspect.cpp`](../apps/ort/inspect.cpp) 和 [`include/ort_detector.h`](../include/ort_detector.h)。

### 2. 坐标裁剪范围和 ultralytics 不一致，结果差了 0.92 px

- **现象**：C++ 和 Python 的 5 个框里，4 个的坐标差都在 0.04 px 以内，只有贴着图片右边缘的那个 person 差了 0.92 px（[`results/pitfall_clamp.txt`](../results/pitfall_clamp.txt)）。
- **原因**：旧版把框裁到 `[0, cols-1] × [0, rows-1]`，ultralytics 裁到 `[0, cols] × [0, rows]`。图片宽 810，Python 给出的这个框右边界在 809.92 px（由 [`results/python_bus.txt`](../results/python_bus.txt) 第一行算出），旧版把它裁到了 809，正好差 0.92 px。
- **修法**：改成裁到 `[0, src_w]` / `[0, src_h]`（[`include/yolo_prepost.h`](../include/yolo_prepost.h) 的 `postprocess`）。改完后这个框的差距从 0.92 px 降到 0.04 px 以内。教训：要和参考实现对齐，就得连边界约定一起对齐。

### 3. 预处理漏掉一步：有的错得很明显，有的几乎看不出来

用第 16 课的教学程序 `mistakes.cpp`，每次故意关掉一项预处理，和正确结果比较（[`results/mistakes_legacy.txt`](../results/mistakes_legacy.txt)）：

| 漏掉哪一步 | 检出框数 | 正确的 5 个框还剩几个 | 最差 IoU | 平均分数变化 |
|---|---|---|---|---|
| 不除以 255 | 1734 | 0 / 5 | 0.00 | — |
| 不做 BGR→RGB | 5 | 5 / 5 | 0.92 | −0.003 |
| 直接拉伸，不做 letterbox | 5 | 5 / 5 | 0.74 | +0.033 |

- **现象**：不除以 255 时结果全乱，一眼就能看出来。另外两种错误**框数完全正确**，只有框的位置和分数有轻微偏差，光看检测图根本发现不了。
- **原因**：在这张图上，通道顺序反了，模型照样能检出这几个目标，只是分数和位置有一点偏差。拉伸会改变物体的长宽比，框的形状也跟着变了。
- **修法**：用 `tools/compare.py` 和 Python 结果逐框比较，看 IoU 和坐标差，不要只看框数，也不要只看图。

### 4. 每帧都新建一个 Session

- **现象**：每帧平均 120 ms，而复用同一个 Session 只要 57 ms（[`results/mistakes_legacy.txt`](../results/mistakes_legacy.txt) ②）。
- **原因**：创建 Session 时要读文件、解析计算图、做图优化、分配内存，这些开销每帧都付了一遍。
- **修法**：Session 只在构造检测器时建一次，后面反复使用（`OrtDetector` 的成员 `session_`）。

## CUDA / TensorRT

### 5. `CUDA_CHECK` 宏里的局部变量和类成员 `e_` 撞名

- **现象**：在 `CudaEvent` 的成员函数里写 `CUDA_CHECK(cudaEventCreate(&e_))`，编译报错。
- **原因**：宏只做文本替换，不管作用域。第一版宏里的局部变量叫 `e_`，展开后变成
  ```cpp
  cudaError_t e_ = (cudaEventCreate(&e_));
  ```
  局部变量 `e_` 遮住了成员 `e_`，`&e_` 变成了 `cudaError_t*`，类型对不上。
- **修法**：宏里的局部变量改名为 `cuda_check_err_`，这种名字基本不可能和别处撞上（[`include/trt_common.h`](../include/trt_common.h)）。

### 6. `cudaEventSynchronize` 误传了包装类对象，而不是 `cudaEvent_t`

- **现象**：写成 `cudaEventSynchronize(b)`，其中 `b` 是 `CudaEvent` 对象，编译不过。
- **原因**：CUDA Runtime 是 C 接口，只接受原始句柄 `cudaEvent_t`。`CudaEvent` 是自己写的 RAII 包装类，故意没有提供隐式转换。
- **修法**：显式调用 `b.get()`（[`apps/trt/timing_trt.cpp`](../apps/trt/timing_trt.cpp) ①）。没有隐式转换的好处是，原始句柄什么时候流出了包装类，在代码里一眼就能看到。

### 7. TensorRT 11 删除了 `BuilderFlag::kFP16`，网络一律强类型

- **现象**：照着 TensorRT 10 的教程写 `config->setFlag(BuilderFlag::kFP16)`，编译报错，这个枚举已经不存在了。
- **原因**：TensorRT 11 的网络都是强类型的，每个张量用什么精度完全由 ONNX 里写的类型决定，不能再在构建时让 builder 自己挑 FP16。
- **修法**：先把 ONNX 转成 FP16，再构建 engine。这里用 ModelOpt AutoCast，并且保留 FP32 的输入输出，这样 `TrtDetector` 不用改：
  ```bash
  python -m modelopt.onnx.autocast --onnx_path models/yolov8n.onnx --output_path models/yolov8n_fp16.onnx \
      --low_precision_type fp16 --keep_io_types
  ```
  233 个节点里转了 231 个。剩下的 `/model.22/Mul_2` 和 `/model.22/Concat_3` 输出的是像素坐标，最大值 637.9，超出了 AutoCast 默认的安全范围 [−512, 512]，所以保留为 FP32（[`results/autocast_fp16.txt`](../results/autocast_fp16.txt)）。转换后，FP16 和 Python 的最大坐标差是 0.38 px（[`results/compare_trt_fp16.txt`](../results/compare_trt_fp16.txt)）。

### 8. 只用 CPU 时钟包住 `enqueueV3`，测不准

- **现象**：用 `steady_clock` 包住 `enqueueV3`，测得推理 P50 1.82 ms；CUDA event 测到的是 3.00 ms，少算了 39%。第 1 次调用测到 113.6 ms，又大得离谱（[`results/timing_trt.txt`](../results/timing_trt.txt) ①）。
- **原因**：`enqueueV3` 是异步的，只负责把任务排进 CUDA 流，返回时 GPU 很可能还没算完，所以 CPU 时钟只量到了排队这一段。第 1 次调用的 113.6 ms 是懒初始化的开销，不是推理本身。
- **修法**：要么在 enqueue 之后 `cudaStreamSynchronize` 再停表（测得 3.06 ms），要么在流里前后各插一个 CUDA event（测得 3.00 ms），量的是 GPU 上的真实时间。计时之前先预热。

### 9. FP32 和 FP16 分两段各跑 300 帧，加速比在 1.02 到 2.45 倍之间乱跳

- **现象**：先连跑 300 帧 FP32，再连跑 300 帧 FP16。同一对 engine 测了 4 次，加速比分别是 1.02、2.45、1.70、1.68 倍（[`results/fp16_sequential_runs.txt`](../results/fp16_sequential_runs.txt)）。
- **原因**：笔记本 GPU 会根据负载和温度动态升降频，WSL 下也没法锁频。前后两段测量可能正好处在不同的频率状态。
- **修法**：改成逐帧交替测量，一帧 FP32、一帧 FP16，两边受到的干扰相同。改了以后连跑 5 次，加速比是 1.56、1.39、1.61、1.61、1.61 倍（[`results/timing_trt_repeat.txt`](../results/timing_trt_repeat.txt)）。那次 1.39 倍是测量期间 GPU 降了频，交替测量也挡不住，见第 13 条。锁页内存和普通内存的对比（`timing_trt` ④）、两种预处理写法的对比（`breakdown` ②），也都是用的交替测量。

### 10. 每个检测器各建一个 TensorRT logger，结果收到一串警告

- **现象**：同一个进程里创建第二个 `TrtDetector` 时，TensorRT 打印警告：`The logger passed into createInferRuntime differs from one already registered ... the current new logger is ignored`。
- **原因**：TensorRT 11 在一个进程里只认第一个注册的 logger。
- **修法**：整个进程共用一个 logger，写成函数内的 `static` 对象（`global_logger()`，[`include/trt_common.h`](../include/trt_common.h)）。第一次调用时构造，程序退出时才析构，一定比所有 TensorRT 对象活得久。

## 计时本身

### 11. 计算结果没人用，Release 编译时整段代码被删掉

- **现象**：2 亿次取余求和，计时结果是 0.000 ms；把结果「用掉」之后，变成 255.8 ms（[`results/clocks.txt`](../results/clocks.txt) ②）。
- **原因**：编译器发现结果没人读，在 `-O3` 下把整个循环优化掉了。
- **修法**：用 `do_not_optimize()` 告诉编译器这个值被用到了。它是一条空的内联汇编，带 `"memory"` 约束，本身不产生任何指令，但优化器不敢再删这段计算（[`apps/perf/clocks.cpp`](../apps/perf/clocks.cpp)）。

### 12. 用 `std::clock()` 量多线程程序

- **现象**：ORT 开 2 个线程，推理一次的墙钟时间是 116.5 ms，`std::clock()` 却是 234.3 ms。推理完再 sleep 100 ms，`clock()` 是 308.3 ms，比只推理时多出了大约 74 ms（[`results/clocks.txt`](../results/clocks.txt) ③）。
- **原因**：`std::clock()` 统计的是整个进程所有线程加起来的 CPU 时间，不是墙钟时间。sleep 期间多出来的那部分，是 ORT 工作线程在自旋等下一个任务。关掉自旋（`session.intra_op.allow_spinning=0`）之后，这部分就没有了：推理一次 CPU 时间 200.3 ms，推理完再 sleep 100 ms 是 202.0 ms。（这几个数都只量了一次，用来看「多出来」的现象足够，不适合比较开关自旋哪个推理更快。）
- **修法**：量耗时只用 `steady_clock`。反过来，`clock()` 和墙钟时间对不上，正好可以用来发现后台还有线程在空转。

### 13. 交替测量也挡不住：GPU 在测量中途降频

- **现象**：第 9 条改成交替测量后，加速比多数时候稳定在 1.6 倍左右，但偶尔会掉到 1.3~1.4 倍。给 `timing_trt` 加上 GPU 频率记录后再连跑 5 次（[`results/timing_trt_repeat.txt`](../results/timing_trt_repeat.txt)）：4 次测量期间 SM 频率 P50 在 1980~2017 MHz，FP32 推理 P50 2.90~2.93 ms，加速比 1.56~1.61 倍；第 2 次 SM 频率 P50 只有 1695 MHz，FP32 推理变成 4.52 ms，加速比 1.39 倍。
- **原因**：笔记本 GPU 的功耗和温度管理（`env.txt` 记录的跑完时 GPU 温度 81°C）。一开始以为是 GPU 闲置后降了频，于是在计时前加了 3 秒连续推理预热；预热结束时频率确实到了 2000 MHz 以上，但测量过程中仍然会掉下来，所以不只是空闲降频。FP32 推理时间涨了约 55%，SM 频率只降了约 15%，说明还有别的因素（比如显存频率，这里没有记录）。
- **修法**：这种降频在 WSL 下没法锁频避免，能做的是让结果说得清：`timing_trt` 用 NVML（nvidia-smi 背后的库）在测量期间每 10 帧读一次 SM 频率，和结果打印在同一行；稳定性测试连跑 5 次全部列出，不挑。README 表格引用的主测量（[`results/timing_trt.txt`](../results/timing_trt.txt) ⑤）期间 SM 频率 P50 是 1987 MHz，属于正常的那一档。

## GPU 预处理与 mAP 评估

### 14. 手写的双线性缩放 kernel 和 `cv::resize` 对不上

- **现象**：按教科书写法用浮点做双线性插值，算出来的结果和 `cv::resize` 有大量元素差 1 个灰度级（写 kernel 之前先在 CPU 上模拟了几种算法，和 OpenCV 的输出逐元素比较）。GPU 预处理要和 CPU 版（`cv::resize` + 一次遍历）生成完全相同的网络输入，这种写法不行。
- **原因**：OpenCV 对 8 位图的 `INTER_LINEAR` 不是浮点算的：权重是 11 位定点整数（×2048），先横向算出整数中间值，纵向再按 SIMD 路径的方式右移、取整（`(mulhi(h0>>4, b0) + mulhi(h1>>4, b1) + 2) >> 2`）；源坐标越界时贴边、权重取 0。浮点写法的取整点和它不同。
- **修法**：kernel 照着这套定点算法重写（[`src/gpu_preprocess.cu`](../src/gpu_preprocess.cu)）。在 COCO val2017 全部 5000 张图上逐元素比较：不需要缩放的 4097 张逐位一致；需要放大的 903 张里，有 0.0052% 的元素差 1 个灰度级，从不超过 1（[`results/gpu_pre_check.txt`](../results/gpu_pre_check.txt)）。COCO 里没有需要缩小的图，缩小的情况由单元测试覆盖（1920×1080、810×1080、1001×777 三种尺寸，逐位一致，[`tests/test_gpu_preprocess.cpp`](../tests/test_gpu_preprocess.cpp)）。放大时剩下的差异来自 OpenCV 哪一步取整，没有查清；对精度的影响用 mAP 验证过：GPU 预处理和 CPU 预处理的 mAP50-95 相差 0.0001（见 README）。

### 15. 自己算的 mAP 要和 ultralytics 可比，有几处必须对齐

- **后处理参数**：`yolo val` 用的是 conf 0.001、IoU 0.7、每个预测框允许出多个类别（multi_label）、每张图最多 300 个框，和 `yolo predict` 的默认值（conf 0.25、IoU 0.45、单类别）不同。C++ 这边用 `PostCfg::eval()` 照搬这组参数（[`include/yolo_prepost.h`](../include/yolo_prepost.h)）。
- **类别编号**：模型输出 0~79，COCO 标注用的是 1~90 里挑出来的 80 个编号，写 JSON 时要映射回去（[`apps/eval/eval_coco.cpp`](../apps/eval/eval_coco.cpp) 里的 `COCO80_TO_91`）。
- **打分工具**：ultralytics 打印的 mAP50-95 是 0.368（它自己的实现），用 pycocotools 给它保存的 `predictions.json` 打分是 0.3734（[`results/coco_python_val.txt`](../results/coco_python_val.txt)、[`results/coco_map_python.txt`](../results/coco_map_python.txt)）。两种算法的插值方式不同，不能混着比。这里所有结果都用同一个脚本 [`tools/coco_eval.py`](../tools/coco_eval.py)（pycocotools）打分。
- **数据集 yaml**：ultralytics 要求 yaml 里必须有 `train` 字段，只做验证也不行，否则报 `'train' and 'val' are required in all data YAMLs`。生成 yaml 时让 `train` 指向验证集列表即可（[`tools/coco_labels.py`](../tools/coco_labels.py)）。
