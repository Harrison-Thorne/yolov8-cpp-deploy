// TensorRT 版 YOLOv8 检测器：加载 engine → 分配显存和锁页内存 → 每帧：预处理 → 拷进显存 → 推理 → 拷回 → 后处理
#pragma once
#include <chrono>
#include <cstring>
#include <string>
#include <vector>
#include "trt_common.h"
#include "yolo_prepost.h"

// 一帧里每一段花了多少毫秒：pre/post 用 CPU 时钟量，h2d/infer/d2h 用 CUDA 事件量（GPU 上的真实时间）
struct TrtTiming { double pre = 0, h2d = 0, infer = 0, d2h = 0, post = 0, total = 0; };

class TrtDetector {
public:
    // pinned=false：主机端缓冲区用普通内存（程序 3 用来对比）
    explicit TrtDetector(const std::string& engine_path, bool pinned = true) : pinned_(pinned) {
        std::vector<char> blob = read_file(engine_path);
        // createInferRuntime(日志) → IRuntime：负责「加载」已经编译好的 engine
        runtime_.reset(nvinfer1::createInferRuntime(global_logger()));   // 共用进程级 logger
        // deserializeCudaEngine(字节, 长度) → ICudaEngine：反序列化；engine 是只读的，可以给多个 context 共用
        engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
        if (!engine_) { std::fprintf(stderr, "engine 加载失败（是不是用别的 TensorRT 版本 / 别的 GPU 编译的？）\n"); std::exit(1); }
        // createExecutionContext() → IExecutionContext：一次推理的「工作现场」（中间结果的显存等）
        //   一个 context 同一时间只能跑一个推理；多线程并行推理 = 每个线程一个 context
        context_.reset(engine_->createExecutionContext());

        // 遍历所有输入输出张量（TensorRT 10 起按「名字」管理，不再用 binding 下标）
        for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
            const char* name = engine_->getIOTensorName(i);
            nvinfer1::Dims d = engine_->getTensorShape(name);
            bool is_input = engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
            if (engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
                std::fprintf(stderr, "张量 %s 不是 float32。FP16 模型请用 AutoCast 的 --keep_io_types 转换\n", name);
                std::exit(1);
            }
            size_t count = 1;
            for (int k = 0; k < d.nbDims; ++k) count *= static_cast<size_t>(d.d[k]);
            if (is_input) { in_name_ = name; in_count_ = count; size_ = static_cast<int>(d.d[2]); }   // [1,3,640,640]
            else { out_name_ = name; out_count_ = count; nc_ = static_cast<int>(d.d[1]) - 4; n_ = static_cast<int>(d.d[2]); }   // [1,84,8400]
        }
        in_dev_ = DeviceBuffer(in_count_ * sizeof(float));
        out_dev_ = DeviceBuffer(out_count_ * sizeof(float));
        if (pinned_) {
            in_pin_ = PinnedBuffer(in_count_ * sizeof(float));
            out_pin_ = PinnedBuffer(out_count_ * sizeof(float));
        } else {
            in_vec_.resize(in_count_);
            out_vec_.resize(out_count_);
        }
        // setTensorAddress(张量名, 显存地址)：告诉 context「这个张量的数据在这里」；缓冲区不变，绑一次就够
        context_->setTensorAddress(in_name_.c_str(), in_dev_.get());
        context_->setTensorAddress(out_name_.c_str(), out_dev_.get());
    }
    TrtDetector(const TrtDetector&) = delete;
    TrtDetector& operator=(const TrtDetector&) = delete;

    int input_size() const { return size_; }
    int num_classes() const { return nc_; }
    int num_preds() const { return n_; }
    cudaStream_t stream() const { return stream_.get(); }
    nvinfer1::IExecutionContext* context() const { return context_.get(); }
    void* input_device() const { return in_dev_.get(); }
    float* host_input() { return pinned_ ? in_pin_.as<float>() : in_vec_.data(); }
    float* host_output() { return pinned_ ? out_pin_.as<float>() : out_vec_.data(); }
    size_t input_bytes() const { return in_count_ * sizeof(float); }
    size_t output_bytes() const { return out_count_ * sizeof(float); }

    std::vector<Box> detect(const cv::Mat& bgr, float conf = 0.25f, float iou_thr = 0.45f, TrtTiming* tm = nullptr) {
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        auto t0 = clk::now();
        LetterboxInfo lb = preprocess(bgr, size_, host_input());    // 直接写进锁页内存，省一次拷贝
        auto t1 = clk::now();

        cudaStream_t s = stream_.get();
        ev_[0].record(s);
        // cudaMemcpyAsync(目标, 来源, 字节数, 方向, 流)：把拷贝排进流里，CPU 立刻返回，不等拷完
        //   HostToDevice：主机内存 → 显存
        CUDA_CHECK(cudaMemcpyAsync(in_dev_.get(), host_input(), input_bytes(), cudaMemcpyHostToDevice, s));
        ev_[1].record(s);
        // enqueueV3(流)：把整个网络的计算排进流里，同样立刻返回 —— 返回时 GPU 很可能还没开始算
        if (!context_->enqueueV3(s)) { std::fprintf(stderr, "enqueueV3 失败\n"); std::exit(1); }
        ev_[2].record(s);
        CUDA_CHECK(cudaMemcpyAsync(host_output(), out_dev_.get(), output_bytes(), cudaMemcpyDeviceToHost, s));
        ev_[3].record(s);
        stream_.sync();                                              // CPU 在这里等 GPU 把上面的活全干完
        auto t2 = clk::now();

        std::vector<Box> boxes = postprocess(host_output(), n_, nc_, lb, conf, iou_thr);
        auto t3 = clk::now();
        if (tm) {
            tm->pre = ms(t0, t1);
            tm->h2d = CudaEvent::ms(ev_[0], ev_[1]);
            tm->infer = CudaEvent::ms(ev_[1], ev_[2]);
            tm->d2h = CudaEvent::ms(ev_[2], ev_[3]);
            tm->post = ms(t2, t3);
            tm->total = ms(t0, t3);
        }
        return boxes;
    }

private:
    // 声明顺序 = 构造顺序；析构正好反过来（07 课）：
    //   缓冲区、事件、流 → context → engine → runtime。这正是 TensorRT 要求的释放顺序
    //   logger 是进程级的 static（见 trt_common.h 的 global_logger），比这些对象都活得久
    bool pinned_;                  // 放最前面：构造函数初始化列表里先初始化它（成员按声明顺序初始化）
    TrtPtr<nvinfer1::IRuntime> runtime_;
    TrtPtr<nvinfer1::ICudaEngine> engine_;
    TrtPtr<nvinfer1::IExecutionContext> context_;
    CudaStream stream_;
    CudaEvent ev_[4];
    DeviceBuffer in_dev_, out_dev_;
    PinnedBuffer in_pin_, out_pin_;
    std::vector<float> in_vec_, out_vec_;
    std::string in_name_, out_name_;
    size_t in_count_ = 0, out_count_ = 0;
    int size_ = 0, nc_ = 0, n_ = 0;
};
