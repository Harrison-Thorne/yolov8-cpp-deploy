// ONNX Runtime 版 YOLOv8 检测器（CPU）：把 detect 拆成 预处理 / 推理 / 后处理 三个独立的公有函数
//   ① 方便分段计时  ② 流水线里三段可以放到不同线程
//   预处理和后处理不在这里实现，统一调用 yolo_prepost.h（和 TensorRT 版共用同一份代码）
#pragma once
#include <array>
#include <chrono>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <onnxruntime_cxx_api.h>
#include "yolo_prepost.h"   // LetterboxInfo、preprocess、postprocess（以及 det.h 的 Box、iou、nms）

// 三段耗时（毫秒）
struct Timing { double pre = 0, infer = 0, post = 0; };

class OrtDetector {
public:
    // threads：ORT 单个算子内部用几个线程（0 = ORT 自己决定，通常是物理核数）
    // spin：ORT 的工作线程干完活后要不要「自旋」一会儿等下一个任务（默认要；clocks 程序会看它的代价）
    // opt_level：加载时的图优化级别（options 程序会比较）
    explicit OrtDetector(const std::string& model_path, int threads = 0, bool spin = true,
                         GraphOptimizationLevel opt_level = GraphOptimizationLevel::ORT_ENABLE_ALL)
        : env_(ORT_LOGGING_LEVEL_WARNING, "yolo"), session_(nullptr) {
        Ort::SessionOptions so;
        // SetIntraOpNumThreads(n)：单个算子（比如一次卷积）内部并行用几个线程
        if (threads > 0) so.SetIntraOpNumThreads(threads);
        // AddConfigEntry(键, 值)：设置没有专门函数的选项；allow_spinning=0 → 线程没活就立刻睡
        if (!spin) so.AddConfigEntry("session.intra_op.allow_spinning", "0");
        // SetGraphOptimizationLevel(级别)：加载时对计算图做多少优化（合并算子、常量折叠……）
        so.SetGraphOptimizationLevel(opt_level);
        // 先用 nullptr 占位，再移动赋值一个真的 Session 进来
        session_ = Ort::Session(env_, model_path.c_str(), so);

        Ort::AllocatorWithDefaultOptions alloc;
        // 名字拷进 std::string 保存，之后 Run 每次都要用（AllocatedStringPtr 出了这行就释放了）
        in_name_ = session_.GetInputNameAllocated(0, alloc).get();
        out_name_ = session_.GetOutputNameAllocated(0, alloc).get();
        Ort::TypeInfo in_ti = session_.GetInputTypeInfo(0);      // 先留住 TypeInfo，再取形状（见 docs/pitfalls.md）
        Ort::TypeInfo out_ti = session_.GetOutputTypeInfo(0);
        std::vector<int64_t> in_shape = in_ti.GetTensorTypeAndShapeInfo().GetShape();
        std::vector<int64_t> out_shape = out_ti.GetTensorTypeAndShapeInfo().GetShape();
        size_ = static_cast<int>(in_shape[2]);                   // [1, 3, 640, 640] → 640
        nc_ = static_cast<int>(out_shape[1]) - 4;                // [1, 84, 8400] → 80 类
        n_ = static_cast<int>(out_shape[2]);                     //               → 8400 个预测

        // 类别名从模型元数据里读："{0: 'person', 1: 'bicycle', ...}"，按顺序取出引号里的内容
        Ort::ModelMetadata md = session_.GetModelMetadata();
        Ort::AllocatedStringPtr v = md.LookupCustomMetadataMapAllocated("names", alloc);
        if (v) {
            std::string s = v.get();
            for (size_t a = s.find('\''); a != std::string::npos; a = s.find('\'', a + 1)) {
                size_t b = s.find('\'', a + 1);
                names_.push_back(s.substr(a + 1, b - a - 1));
                a = b;
            }
        }
    }

    // 拷贝没有意义（Session 很重），禁止；移动可以
    OrtDetector(const OrtDetector&) = delete;
    OrtDetector& operator=(const OrtDetector&) = delete;
    OrtDetector(OrtDetector&&) = default;
    OrtDetector& operator=(OrtDetector&&) = default;

    int input_size() const { return size_; }
    int num_classes() const { return nc_; }
    int num_preds() const { return n_; }
    size_t blob_size() const { return 3ull * size_ * size_; }
    const std::string& name(int cls) const {
        static const std::string q = "?";
        return cls >= 0 && cls < (int)names_.size() ? names_[cls] : q;
    }

    // ---------- 第 1 段：预处理。blob 由调用方提供（流水线里每帧一个缓冲区）；const：不改检测器状态 ----------
    LetterboxInfo preprocess(const cv::Mat& bgr, std::vector<float>& blob) const {
        blob.resize(blob_size());
        return ::preprocess(bgr, size_, blob.data());
    }

    // ---------- 第 2 段：推理。返回的 Ort::Value 拥有输出内存；调用方拿着它，指针才有效 ----------
    // Session::Run 本身是线程安全的（多个线程可以同时对同一个 Session 调 Run），这个函数也没有改任何成员
    Ort::Value infer(std::vector<float>& blob) const {
        // MemoryInfo::CreateCpu(分配器类型, 内存类型)：告诉 ORT「下面这块数据在 CPU 普通内存里」
        Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::array<int64_t, 4> shape{1, 3, size_, size_};
        // Value::CreateTensor<float>(内存信息, 数据指针, 元素个数, 形状数组, 形状维数)
        //   注意：不拷贝！只是把 blob 这块内存「包」成张量 → blob 必须活到 Run 结束
        Ort::Value input = Ort::Value::CreateTensor<float>(mi, blob.data(), blob.size(), shape.data(), shape.size());
        const char* in_names[] = {in_name_.c_str()};
        const char* out_names[] = {out_name_.c_str()};
        // Run(运行选项, 输入名数组, 输入张量数组, 输入个数, 输出名数组, 输出个数) → vector<Ort::Value>
        std::vector<Ort::Value> outs = session_.Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);
        return std::move(outs[0]);              // Ort::Value 只能移动
    }

    // ---------- 第 3 段：后处理 ----------
    std::vector<Box> postprocess(const float* out, const LetterboxInfo& lb, const PostCfg& cfg) const {
        return ::postprocess(out, n_, nc_, lb, cfg);
    }
    std::vector<Box> postprocess(const float* out, const LetterboxInfo& lb, float conf = 0.25f, float iou_thr = 0.45f) const {
        return ::postprocess(out, n_, nc_, lb, conf, iou_thr);
    }

    // 三段串起来；blob_ 是成员 → 这个函数不是线程安全的（两个线程同时调会抢同一个缓冲区）
    // tm 不为空时，顺便记下三段各花多少毫秒
    std::vector<Box> detect(const cv::Mat& bgr, float conf = 0.25f, float iou_thr = 0.45f, Timing* tm = nullptr) {
        PostCfg cfg;
        cfg.conf = conf;
        cfg.iou = iou_thr;
        return detect(bgr, cfg, tm);
    }
    std::vector<Box> detect(const cv::Mat& bgr, const PostCfg& cfg, Timing* tm = nullptr) {
        using clk = std::chrono::steady_clock;
        auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        auto t0 = clk::now();
        LetterboxInfo lb = preprocess(bgr, blob_);
        auto t1 = clk::now();
        Ort::Value out = infer(blob_);
        auto t2 = clk::now();
        std::vector<Box> boxes = postprocess(out.GetTensorData<float>(), lb, cfg);
        auto t3 = clk::now();
        if (tm) *tm = {ms(t0, t1), ms(t1, t2), ms(t2, t3)};
        return boxes;
    }

private:
    // 成员按声明顺序构造、逆序析构：env_ 必须写在 session_ 前面，保证 Session 先析构
    Ort::Env env_;
    mutable Ort::Session session_;  // Run 不是 const 成员函数，但它不改变检测器的逻辑状态 → mutable
    std::string in_name_, out_name_;
    int size_ = 0, nc_ = 0, n_ = 0;
    std::vector<std::string> names_;
    std::vector<float> blob_;       // detect() 用的输入缓冲区：每次复用，不重复分配
};
