// 程序 2：连续跑 300 帧 —— 前几帧为什么慢（预热）；只看平均值会漏掉什么（P99）；有别的程序抢 CPU 时会怎样
#include <atomic>
#include <cstdio>
#include <thread>
#include <opencv2/imgcodecs.hpp>
#include "bench.h"
#include "ort_detector.h"

int main() {
    cv::Mat img = cv::imread("models/bus.jpg");
    auto t = Clock::now();
    OrtDetector det("models/yolov8n.onnx");
    std::printf("创建检测器 %.0f ms\n\n", ms_since(t));

    // 第 150~199 帧期间，另起一个线程一直在空转（模拟同一台机器上别的程序在抢 CPU）
    std::atomic<bool> hog_on{false}, quit{false};
    std::thread hog([&] {
        volatile double x = 0;                       // volatile：每次都真的读写，不让编译器优化掉
        while (!quit.load())
            if (hog_on.load()) for (int k = 0; k < 100000; ++k) x = x + 1;
            else std::this_thread::sleep_for(std::chrono::milliseconds(1));
    });

    const int TOTAL = 300, WARM = 10;
    std::vector<double> all;
    for (int i = 0; i < TOTAL; ++i) {
        hog_on.store(i >= 150 && i < 200);
        t = Clock::now();
        det.detect(img);
        all.push_back(ms_since(t));
    }
    quit.store(true);
    hog.join();

    std::printf("前 12 帧（毫秒）：");
    for (int i = 0; i < 12; ++i) std::printf("%.1f ", all[i]);
    std::printf("\n\n");

    std::vector<double> no_warm(all.begin() + WARM, all.end());
    std::vector<double> quiet, busy;
    for (int i = WARM; i < TOTAL; ++i) (i >= 150 && i < 200 ? busy : quiet).push_back(all[i]);

    print_stats("全部 300 帧", stats(all));
    print_stats("去掉前 10 帧（预热）", stats(no_warm));
    print_stats("其中：没人抢 CPU 的帧", stats(quiet));
    print_stats("其中：有人抢 CPU 的 50 帧", stats(busy));

    // 只算「安静」那段的 P50，看有多少帧比它慢一倍以上（掉帧的候选）
    Stats q = stats(quiet);
    int slow = 0;
    for (double x : no_warm) slow += x > 2 * q.p50;
    std::printf("\n去掉预热后，比安静时 P50 慢一倍以上的帧：%d / %zu\n", slow, no_warm.size());

    Stats s = stats(no_warm);
    cv::imwrite("results/warmup_timeline.png", plot_series(all, "per-frame latency (ms); frames 150-199: another thread hogs the CPU",
                                                {{s.mean, cv::Scalar(0, 160, 0), cv::format("mean %.1f", s.mean)},
                                                 {s.p50, cv::Scalar(200, 0, 200), cv::format("P50 %.1f", s.p50)},
                                                 {s.p99, cv::Scalar(0, 0, 220), cv::format("P99 %.1f", s.p99)}}));
    std::printf("已保存 results/warmup_timeline.png\n");
}
