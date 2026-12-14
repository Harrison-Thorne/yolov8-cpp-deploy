// GPU 上怎么计时 —— 先故意用错（只量到「排队」），再用 CUDA 事件；然后拆解每一段、对比锁页内存、FP32 vs FP16、CPU vs GPU 预处理
// 用法：./build/timing_trt FP32的engine [FP16的engine]
#include <cstdio>
#include <opencv2/imgcodecs.hpp>
#include "bench.h"          // 第 17 课的 Clock、ms_since、stats、print_stats
#include <memory>
#include <nvml.h>
#include "trt_detector.h"

// 读 GPU 当前的 SM 频率（MHz），用 NVML（nvidia-smi 背后的库）；读不到返回 0
unsigned sm_clock_mhz() {
    static bool ok = nvmlInit_v2() == NVML_SUCCESS;
    static nvmlDevice_t dev{};
    static bool got = ok && nvmlDeviceGetHandleByIndex_v2(0, &dev) == NVML_SUCCESS;
    unsigned mhz = 0;
    if (got) nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &mhz);
    return mhz;
}

// 笔记本 GPU 闲下来几百毫秒就会降频；直接开始计时，前面几百帧会落在低频上（见 docs/pitfalls.md）
// → 正式测量前先连续推理 sec 秒，把频率拉起来，并打印预热前后的 SM 频率
template <class Det>
void warm_gpu(Det& det, const cv::Mat& img, double sec) {
    unsigned before = sm_clock_mhz();
    auto t0 = Clock::now();
    while (ms_since(t0) < sec * 1000) det.detect(img, 0.25f, 0.45f);
    std::printf("  （先连续推理 %.0f 秒预热 GPU：SM 频率 %u → %u MHz）\n", sec, before, sm_clock_mhz());
}

// 跑 n 帧，收集每一段的耗时
struct Series {
    std::vector<double> pre, h2d, pre_gpu, infer, d2h, post, total;
    void add(const TrtTiming& t) {
        pre.push_back(t.pre); h2d.push_back(t.h2d); pre_gpu.push_back(t.pre_gpu); infer.push_back(t.infer);
        d2h.push_back(t.d2h); post.push_back(t.post); total.push_back(t.total);
    }
};
Series run(TrtDetector& det, const cv::Mat& img, int n) {
    Series s;
    TrtTiming tm;
    for (int k = 0; k < n; ++k) {
        det.detect(img, 0.25f, 0.45f, &tm);
        s.add(tm);
    }
    return s;
}
void print_series(const char* title, const Series& s) {
    bool gpu_pre = stats(s.pre_gpu).p50 > 0.01;   // CPU 预处理时这一段只是两个相邻事件，约等于 0，不打印
    std::printf("%s\n", title);
    print_stats(gpu_pre ? "预处理-拷进锁页内存（CPU）" : "预处理（CPU）", stats(s.pre));
    print_stats(gpu_pre ? "拷入 H2D 原图（GPU 事件）" : "拷入 H2D（GPU 事件）", stats(s.h2d));
    if (gpu_pre) print_stats("预处理 kernel（GPU 事件）", stats(s.pre_gpu));
    print_stats("推理（GPU 事件）", stats(s.infer));
    print_stats("拷出 D2H（GPU 事件）", stats(s.d2h));
    print_stats("后处理（CPU）", stats(s.post));
    print_stats("端到端合计", stats(s.total));
}

int main(int argc, char** argv) {
    std::string fp32 = argc > 1 ? argv[1] : "models/yolov8n_fp32.engine";
    std::string fp16 = argc > 2 ? argv[2] : "";
    cv::Mat img = cv::imread("models/bus.jpg");
    TrtDetector det(fp32);
    cudaStream_t s = det.stream();

    // ---------- ① 写错：用 CPU 时钟直接量 enqueueV3 ----------
    preprocess(img, det.input_size(), det.host_input());
    CUDA_CHECK(cudaMemcpy(det.input_device(), det.host_input(), det.input_bytes(), cudaMemcpyHostToDevice));
    std::printf("① 推理这一步，三种量法（各量 5 次，毫秒）\n   %-34s", "CPU 时钟包住 enqueueV3（写错）");
    for (int k = 0; k < 5; ++k) {
        auto t = Clock::now();
        det.context()->enqueueV3(s);           // 只是把活排进流里就返回了
        std::printf("%7.3f ", ms_since(t));
        CUDA_CHECK(cudaStreamSynchronize(s));  // 不计时，只是把这次的活清掉
    }
    std::printf("\n   %-34s", "CPU 时钟 + 同步（修好 1）");
    for (int k = 0; k < 5; ++k) {
        auto t = Clock::now();
        det.context()->enqueueV3(s);
        CUDA_CHECK(cudaStreamSynchronize(s));  // 等 GPU 真正算完再停表
        std::printf("%7.3f ", ms_since(t));
    }
    std::printf("\n   %-34s", "CUDA 事件（修好 2）");
    CudaEvent a, b;
    for (int k = 0; k < 5; ++k) {
        a.record(s);
        det.context()->enqueueV3(s);
        b.record(s);
        CUDA_CHECK(cudaEventSynchronize(b.get()));   // cudaEventSynchronize(事件)：等到这个事件「发生」了
        std::printf("%7.3f ", CudaEvent::ms(a, b));
    }
    std::printf("\n");

    // 5 次太少：连续跑 200 次，每一次同时记下三个量 —— 同一次推理，三种量法直接可比
    //   cpu_enq：CPU 时钟只包住 enqueueV3（写错的量法）
    //   cpu_sync：CPU 时钟从 enqueueV3 前一直量到 GPU 算完（修好 1）
    //   gpu_ev：两个 CUDA 事件之间 GPU 上的时间（修好 2）
    std::vector<double> cpu_enq, cpu_sync, gpu_ev;
    for (int k = 0; k < 200; ++k) {
        a.record(s);
        auto t = Clock::now();
        det.context()->enqueueV3(s);
        double enq = ms_since(t);
        b.record(s);
        CUDA_CHECK(cudaEventSynchronize(b.get()));
        cpu_sync.push_back(ms_since(t));
        cpu_enq.push_back(enq);
        gpu_ev.push_back(CudaEvent::ms(a, b));
    }
    std::printf("   连续 200 次（同一次推理同时记三个量）：\n");
    print_stats("CPU 时钟只包 enqueueV3", stats(cpu_enq));
    print_stats("CPU 时钟 + 同步", stats(cpu_sync));
    print_stats("CUDA 事件", stats(gpu_ev));
    std::printf("\n");

    // ---------- ② 预热：新建一个检测器，看前 8 帧 ----------
    {
        TrtDetector cold(fp32);
        TrtTiming tm;
        std::printf("② 新加载的 engine，前 8 帧端到端（毫秒）：");
        for (int k = 0; k < 8; ++k) { cold.detect(img, 0.25f, 0.45f, &tm); std::printf("%.2f ", tm.total); }
        std::printf("\n   其中第 1 帧推理 %.2f ms\n\n", tm.infer);
    }

    // ---------- ③ 拆解：预热 20 帧后跑 300 帧 ----------
    run(det, img, 20);
    Series s32 = run(det, img, 300);
    print_series("③ FP32 engine，锁页内存，300 帧（毫秒）", s32);

    // ---------- ④ 普通内存 vs 锁页内存：只看两次拷贝，交替测量 ----------
    TrtDetector pageable(fp32, false);
    run(pageable, img, 20);
    std::vector<double> h_pin, h_pag, d_pin, d_pag;
    for (int k = 0; k < 200; ++k) {
        Series a1 = run(det, img, 1), b1 = run(pageable, img, 1);
        h_pin.push_back(a1.h2d[0]); d_pin.push_back(a1.d2h[0]);
        h_pag.push_back(b1.h2d[0]); d_pag.push_back(b1.d2h[0]);
    }
    double in_mb = det.input_bytes() / 1e6, out_mb = det.output_bytes() / 1e6;
    std::printf("\n④ 主机内存类型对拷贝的影响（交替各 200 次；输入 %.1f MB，输出 %.1f MB）\n", in_mb, out_mb);
    print_stats("H2D 锁页内存", stats(h_pin));
    print_stats("H2D 普通内存", stats(h_pag));
    print_stats("D2H 锁页内存", stats(d_pin));
    print_stats("D2H 普通内存", stats(d_pag));
    std::printf("  按 P50 折算带宽：H2D 锁页 %.1f GB/s，普通 %.1f GB/s\n",
                in_mb / stats(h_pin).p50, in_mb / stats(h_pag).p50);

    // ---------- ⑤ FP16 engine：和 FP32 逐帧交替测量 ----------
    // 笔记本 GPU 会随负载升降频：FP32 先跑 300 帧、FP16 再跑 300 帧，两段可能处在不同的频率状态，
    // 加速比在 1.0~2.5 倍之间乱跳（见 docs/pitfalls.md）→ 改成一帧 FP32、一帧 FP16 轮流跑，两边受同样的影响
    if (!fp16.empty()) {
        TrtDetector det16(fp16);
        run(det16, img, 20);
        std::printf("\n");
        warm_gpu(det, img, 3);
        Series a32, a16;
        TrtTiming t;
        std::vector<double> clk;
        for (int k = 0; k < 300; ++k) {
            det.detect(img, 0.25f, 0.45f, &t);   a32.add(t);
            det16.detect(img, 0.25f, 0.45f, &t); a16.add(t);
            if (k % 10 == 0) clk.push_back(sm_clock_mhz());
        }
        Stats c = stats(clk);
        print_series("⑤ FP32 / FP16 逐帧交替各 300 帧 —— FP32（毫秒）", a32);
        print_series("   FP16（毫秒）", a16);
        std::printf("  交替测量下推理 P50：FP32 %.2f ms → FP16 %.2f ms（%.2f 倍）；端到端 P50：%.2f → %.2f ms（%.2f 倍）"
                    "；测量期间 SM 频率 P50 %.0f MHz（%.0f~%.0f）\n",
                    stats(a32.infer).p50, stats(a16.infer).p50, stats(a32.infer).p50 / stats(a16.infer).p50,
                    stats(a32.total).p50, stats(a16.total).p50, stats(a32.total).p50 / stats(a16.total).p50,
                    c.p50, c.min, c.max);
    }

    // ---------- ⑥ 预处理放到 GPU 上：四种组合逐帧轮流跑（FP32/FP16 × CPU/GPU 预处理） ----------
    {
        auto e32 = std::make_shared<TrtEngine>(fp32);
        std::vector<std::pair<std::string, std::unique_ptr<TrtDetector>>> cfgs;
        cfgs.emplace_back("FP32 + CPU 预处理", std::make_unique<TrtDetector>(e32, TrtOptions{true, false}));
        cfgs.emplace_back("FP32 + GPU 预处理", std::make_unique<TrtDetector>(e32, TrtOptions{true, true}));
        if (!fp16.empty()) {
            auto e16 = std::make_shared<TrtEngine>(fp16);
            cfgs.emplace_back("FP16 + CPU 预处理", std::make_unique<TrtDetector>(e16, TrtOptions{true, false}));
            cfgs.emplace_back("FP16 + GPU 预处理", std::make_unique<TrtDetector>(e16, TrtOptions{true, true}));
        }
        for (auto& c : cfgs) run(*c.second, img, 20);
        std::printf("\n⑥ 预处理放到 GPU 上（%zu 种组合逐帧轮流，各 300 帧，毫秒）\n", cfgs.size());
        warm_gpu(*cfgs[0].second, img, 3);
        std::vector<Series> res(cfgs.size());
        TrtTiming t;
        std::vector<double> clk;
        for (int k = 0; k < 300; ++k) {
            for (size_t j = 0; j < cfgs.size(); ++j) { cfgs[j].second->detect(img, 0.25f, 0.45f, &t); res[j].add(t); }
            if (k % 10 == 0) clk.push_back(sm_clock_mhz());
        }
        Stats c = stats(clk);
        for (size_t j = 0; j < cfgs.size(); ++j) print_series(("  [" + cfgs[j].first + "]").c_str(), res[j]);
        std::printf("  端到端 P50 汇总：");
        for (size_t j = 0; j < cfgs.size(); ++j) std::printf("%s%s %.2f ms", j ? "；" : "", cfgs[j].first.c_str(), stats(res[j].total).p50);
        std::printf("；测量期间 SM 频率 P50 %.0f MHz（%.0f~%.0f）\n", c.p50, c.min, c.max);
    }
}
