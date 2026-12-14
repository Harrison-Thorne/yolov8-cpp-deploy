// TensorRT 版 YOLOv8 检测器：加载 engine → 分配显存和锁页内存 → 每帧：预处理 → 拷进显存 → 推理 → 拷回 → 后处理
//   TrtEngine：runtime + engine（只读，可以给多个检测器共用，省显存、省加载时间）
//   TrtDetector：一个 context + 一条 CUDA 流 + 自己的缓冲区 —— 多线程并行时每个线程一个 TrtDetector
#pragma once
#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "trt_common.h"
#include "yolo_prepost.h"
#include "gpu_preprocess.h"

// 一帧里每一段花了多少毫秒：pre/post 用 CPU 时钟量，h2d/pre_gpu/infer/d2h 用 CUDA 事件量（GPU 上的真实时间）
//   CPU 预处理：pre = letterbox + 归一化 + 换布局；h2d 拷 float 张量（4.9 MB）；pre_gpu = 0
//   GPU 预处理：pre = 把原图拷进锁页内存；h2d 拷原图（uint8）；pre_gpu = kernel 时间
struct TrtTiming { double pre = 0, h2d = 0, pre_gpu = 0, infer = 0, d2h = 0, post = 0, total = 0; };

// ---------- engine：反序列化一次，可以给多个 TrtDetector 共用 ----------
class TrtEngine {
public:
    explicit TrtEngine(const std::string& engine_path) {
        std::vector<char> blob = read_file(engine_path);
        // createInferRuntime(日志) → IRuntime：负责「加载」已经编译好的 engine
        runtime_.reset(nvinfer1::createInferRuntime(global_logger()));   // 共用进程级 logger
        // deserializeCudaEngine(字节, 长度) → ICudaEngine：反序列化；engine 是只读的，可以给多个 context 共用
        engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
        if (!engine_) { std::fprintf(stderr, "engine 加载失败（是不是用别的 TensorRT 版本 / 别的 GPU 编译的？）\n"); std::exit(1); }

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
            if (is_input) { in_name = name; in_count = count; size = static_cast<int>(d.d[2]); }   // [1,3,640,640]
            else { out_name = name; out_count = count; nc = static_cast<int>(d.d[1]) - 4; n = static_cast<int>(d.d[2]); }   // [1,84,8400]
        }
    }
    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    // createExecutionContext() → IExecutionContext：一次推理的「工作现场」（中间结果的显存等）
    //   一个 context 同一时间只能跑一个推理；并行推理 = 每个线程一个 context，共用同一个 engine
    nvinfer1::IExecutionContext* create_context() const { return engine_->createExecutionContext(); }

    std::string in_name, out_name;
    size_t in_count = 0, out_count = 0;
    int size = 0, nc = 0, n = 0;

private:
    // 声明顺序：runtime 在前 → 析构时 engine 先释放、runtime 后释放（TensorRT 要求的顺序）
    TrtPtr<nvinfer1::IRuntime> runtime_;
    TrtPtr<nvinfer1::ICudaEngine> engine_;
};

struct TrtOptions {
    bool pinned = true;           // false：主机端缓冲区用普通内存（timing_trt 用来对比）
    bool gpu_preprocess = false;  // true：预处理在 GPU 上做（gpu_preprocess.cu），只拷原图
};

class TrtDetector {
public:
    explicit TrtDetector(const std::string& engine_path, bool pinned = true)
        : TrtDetector(std::make_shared<TrtEngine>(engine_path), TrtOptions{pinned, false}) {}
    TrtDetector(const std::string& engine_path, TrtOptions opt) : TrtDetector(std::make_shared<TrtEngine>(engine_path), opt) {}
    // 共用一个已经加载好的 engine（多线程并行时用这个）
    TrtDetector(std::shared_ptr<const TrtEngine> engine, TrtOptions opt) : opt_(opt), eng_(std::move(engine)) {
        context_.reset(eng_->create_context());
        if (!context_) { std::fprintf(stderr, "createExecutionContext 失败\n"); std::exit(1); }
        in_dev_ = DeviceBuffer(eng_->in_count * sizeof(float));
        out_dev_ = DeviceBuffer(eng_->out_count * sizeof(float));
        if (opt_.pinned) {
            if (!opt_.gpu_preprocess) in_pin_ = PinnedBuffer(eng_->in_count * sizeof(float));   // GPU 预处理时用不到
            out_pin_ = PinnedBuffer(eng_->out_count * sizeof(float));
        } else {
            in_vec_.resize(eng_->in_count);
            out_vec_.resize(eng_->out_count);
        }
        // setTensorAddress(张量名, 显存地址)：告诉 context「这个张量的数据在这里」；缓冲区不变，绑一次就够
        context_->setTensorAddress(eng_->in_name.c_str(), in_dev_.get());
        context_->setTensorAddress(eng_->out_name.c_str(), out_dev_.get());
    }
    TrtDetector(const TrtDetector&) = delete;
    TrtDetector& operator=(const TrtDetector&) = delete;

    int input_size() const { return eng_->size; }
    int num_classes() const { return eng_->nc; }
    int num_preds() const { return eng_->n; }
    cudaStream_t stream() const { return stream_.get(); }
    nvinfer1::IExecutionContext* context() const { return context_.get(); }
    void* input_device() const { return in_dev_.get(); }
    float* host_input() { return opt_.pinned ? in_pin_.as<float>() : in_vec_.data(); }   // 只在 CPU 预处理时有效
    float* host_output() { return opt_.pinned ? out_pin_.as<float>() : out_vec_.data(); }
    size_t input_bytes() const { return eng_->in_count * sizeof(float); }
    size_t output_bytes() const { return eng_->out_count * sizeof(float); }

    std::vector<Box> detect(const cv::Mat& bgr, float conf = 0.25f, float iou_thr = 0.45f, TrtTiming* tm = nullptr) {
        PostCfg cfg;
        cfg.conf = conf;
        cfg.iou = iou_thr;
        return detect(bgr, cfg, tm);
    }

    std::vector<Box> detect(const cv::Mat& bgr, const PostCfg& cfg, TrtTiming* tm = nullptr) {
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        cudaStream_t s = stream_.get();
        auto t0 = clk::now();
        LetterboxInfo lb;
        const void* h2d_src;
        size_t h2d_bytes;
        void* h2d_dst;
        if (opt_.gpu_preprocess) {
            lb = letterbox_geometry(bgr.cols, bgr.rows, eng_->size);
            h2d_src = stage_raw(bgr);                                // 原图拷进锁页内存（或直接用原图内存）
            h2d_bytes = (size_t)bgr.cols * 3 * bgr.rows;
            h2d_dst = raw_device(h2d_bytes);
        } else {
            lb = preprocess(bgr, eng_->size, host_input());          // 直接写进锁页内存，省一次拷贝
            h2d_src = host_input();
            h2d_bytes = input_bytes();
            h2d_dst = in_dev_.get();
        }
        auto t1 = clk::now();

        ev_[0].record(s);
        // cudaMemcpyAsync(目标, 来源, 字节数, 方向, 流)：把拷贝排进流里，CPU 立刻返回，不等拷完
        CUDA_CHECK(cudaMemcpyAsync(h2d_dst, h2d_src, h2d_bytes, cudaMemcpyHostToDevice, s));
        ev_[1].record(s);
        if (opt_.gpu_preprocess)   // kernel 直接写进网络的输入张量
            gpu_letterbox_preprocess(static_cast<const uint8_t*>(h2d_dst), bgr.cols * 3, lb, eng_->size,
                                     static_cast<float*>(in_dev_.get()), s);
        ev_[2].record(s);
        // enqueueV3(流)：把整个网络的计算排进流里，同样立刻返回 —— 返回时 GPU 很可能还没开始算
        if (!context_->enqueueV3(s)) { std::fprintf(stderr, "enqueueV3 失败\n"); std::exit(1); }
        ev_[3].record(s);
        CUDA_CHECK(cudaMemcpyAsync(host_output(), out_dev_.get(), output_bytes(), cudaMemcpyDeviceToHost, s));
        ev_[4].record(s);
        stream_.sync();                                              // CPU 在这里等 GPU 把上面的活全干完
        auto t2 = clk::now();

        std::vector<Box> boxes = postprocess(host_output(), eng_->n, eng_->nc, lb, cfg);
        auto t3 = clk::now();
        if (tm) {
            tm->pre = ms(t0, t1);
            tm->h2d = CudaEvent::ms(ev_[0], ev_[1]);
            tm->pre_gpu = CudaEvent::ms(ev_[1], ev_[2]);
            tm->infer = CudaEvent::ms(ev_[2], ev_[3]);
            tm->d2h = CudaEvent::ms(ev_[3], ev_[4]);
            tm->post = ms(t2, t3);
            tm->total = ms(t0, t3);
        }
        return boxes;
    }

private:
    // GPU 预处理：原图要先到锁页内存里，cudaMemcpyAsync 才是真正异步的（普通内存会退化成同步拷贝）
    // 缓冲区按需变大、不缩小：图片尺寸变化时不用每帧重新分配
    const void* stage_raw(const cv::Mat& bgr) {
        size_t bytes = (size_t)bgr.cols * 3 * bgr.rows;
        if (!opt_.pinned) {
            if (bgr.isContinuous()) return bgr.data;
            raw_vec_.resize(bytes);
            for (int y = 0; y < bgr.rows; ++y) std::memcpy(&raw_vec_[(size_t)y * bgr.cols * 3], bgr.ptr(y), bgr.cols * 3);
            return raw_vec_.data();
        }
        if (raw_pin_.bytes() < bytes) raw_pin_ = PinnedBuffer(bytes);
        uint8_t* p = raw_pin_.as<uint8_t>();
        if (bgr.isContinuous()) std::memcpy(p, bgr.data, bytes);
        else for (int y = 0; y < bgr.rows; ++y) std::memcpy(p + (size_t)y * bgr.cols * 3, bgr.ptr(y), bgr.cols * 3);
        return p;
    }
    void* raw_device(size_t bytes) {
        if (raw_dev_.bytes() < bytes) raw_dev_ = DeviceBuffer(bytes);
        return raw_dev_.get();
    }

    // 声明顺序 = 构造顺序；析构正好反过来：
    //   缓冲区、事件、流 → context → engine（eng_ 是最后一个持有者时）。这正是 TensorRT 要求的释放顺序
    //   logger 是进程级的 static（见 trt_common.h 的 global_logger），比这些对象都活得久
    TrtOptions opt_;
    std::shared_ptr<const TrtEngine> eng_;
    TrtPtr<nvinfer1::IExecutionContext> context_;
    CudaStream stream_;
    CudaEvent ev_[5];
    DeviceBuffer in_dev_, out_dev_, raw_dev_;
    PinnedBuffer in_pin_, out_pin_, raw_pin_;
    std::vector<float> in_vec_, out_vec_;
    std::vector<uint8_t> raw_vec_;
};
