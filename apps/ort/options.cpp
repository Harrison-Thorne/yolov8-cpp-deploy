// 程序 4：SessionOptions 里最常调的两项 —— 线程数、图优化级别；各自影响「加载多久」和「推理多快」
#include <cstdio>
#include <thread>
#include <algorithm>
#include <opencv2/imgcodecs.hpp>
#include "ort_detector.h"

// 预热 3 次，再跑 20 次取中位数（第 17 课会讲为什么用中位数而不是平均值）
double median_infer_ms(OrtDetector& det, const cv::Mat& img) {
    Timing tm;
    for (int k = 0; k < 3; ++k) det.detect(img, 0.25f, 0.45f, &tm);
    std::vector<double> v;
    for (int k = 0; k < 20; ++k) { det.detect(img, 0.25f, 0.45f, &tm); v.push_back(tm.infer); }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    cv::Mat img = cv::imread("models/bus.jpg");
    using clk = std::chrono::steady_clock;
    // hardware_concurrency()：这台机器有几个逻辑核（含超线程）
    std::printf("这台机器的逻辑核数：%u\n\n", std::thread::hardware_concurrency());

    struct Opt { const char* name; GraphOptimizationLevel lv; };
    Opt levels[3] = {{"ORT_DISABLE_ALL   （不优化）", GraphOptimizationLevel::ORT_DISABLE_ALL},
                     {"ORT_ENABLE_BASIC  （基础优化）", GraphOptimizationLevel::ORT_ENABLE_BASIC},
                     {"ORT_ENABLE_ALL    （全部优化）", GraphOptimizationLevel::ORT_ENABLE_ALL}};
    std::printf("① 图优化级别（线程数用默认）\n");
    for (auto& o : levels) {
        auto t = clk::now();
        OrtDetector det("models/yolov8n.onnx", 0, true, o.lv);
        double load = std::chrono::duration<double, std::milli>(clk::now() - t).count();
        std::printf("  %-32s 加载 %4.0f ms | 推理中位数 %5.1f ms\n", o.name, load, median_infer_ms(det, img));
    }

    std::printf("\n② 线程数（图优化全开）\n");
    for (int th : {1, 2, 4}) {
        OrtDetector det("models/yolov8n.onnx", th);
        std::printf("  intra_op 线程数 %d：推理中位数 %5.1f ms\n", th, median_infer_ms(det, img));
    }
}
