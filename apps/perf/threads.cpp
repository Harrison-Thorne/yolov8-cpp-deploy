// 程序 4：线程怎么分 —— ① intra_op 线程数扫一遍  ② 同样的核，「1 个检测器多线程」还是「多个检测器各 1 线程」：延迟和吞吐的取舍
#include <atomic>
#include <cstdio>
#include <thread>
#include <opencv2/imgcodecs.hpp>
#include "bench.h"
#include "ort_detector.h"

// 开 workers 个工作线程，每个线程有自己的检测器（intra 个 ORT 线程），各自连续处理 frames 帧
// 返回：总吞吐（帧/秒）和所有帧的单帧延迟统计
struct Result { double fps; Stats lat; };
Result run_config(const cv::Mat& img, int workers, int intra, int frames) {
    std::vector<OrtDetector> dets;
    for (int w = 0; w < workers; ++w) dets.emplace_back("models/yolov8n.onnx", intra, false);
    for (auto& d : dets) for (int k = 0; k < 3; ++k) d.detect(img);   // 预热
    std::vector<std::vector<double>> lat(workers);
    auto t0 = Clock::now();
    std::vector<std::thread> pool;
    for (int w = 0; w < workers; ++w)
        pool.emplace_back([&, w] {
            for (int k = 0; k < frames; ++k) {
                auto t = Clock::now();
                dets[w].detect(img);
                lat[w].push_back(ms_since(t));
            }
        });
    for (auto& th : pool) th.join();
    double sec = ms_since(t0) / 1000;
    std::vector<double> all;
    for (auto& v : lat) all.insert(all.end(), v.begin(), v.end());
    return {workers * frames / sec, stats(all)};
}

int main() {
    cv::Mat img = cv::imread("models/bus.jpg");
    unsigned cores = std::thread::hardware_concurrency();
    std::printf("逻辑核数 %u\n\n", cores);

    // ---------- ① intra_op 线程数：所有配置同时建好，每轮按顺序各跑一次（交替测量） ----------
    std::vector<int> ths;
    for (int t = 1; t <= (int)cores * 2; t *= 2) ths.push_back(t);
    if (ths.back() != (int)cores) ths.push_back((int)cores);
    std::sort(ths.begin(), ths.end());
    ths.erase(std::unique(ths.begin(), ths.end()), ths.end());
    std::vector<OrtDetector> dets;
    for (int t : ths) dets.emplace_back("models/yolov8n.onnx", t, false);   // 关掉自旋：别的检测器的线程别占着核
    for (auto& d : dets) for (int k = 0; k < 3; ++k) d.detect(img);
    std::vector<std::vector<double>> v(ths.size());
    for (int round = 0; round < 40; ++round)
        for (size_t j = 0; j < ths.size(); ++j) {
            auto t = Clock::now();
            dets[j].detect(img);
            v[j].push_back(ms_since(t));
        }
    std::printf("① intra_op 线程数（交替各跑 40 次）\n");
    for (size_t j = 0; j < ths.size(); ++j) print_stats(cv::format("%d 个线程", ths[j]).c_str(), stats(v[j]));
    dets.clear();

    // ---------- ② 同样的核，怎么分：延迟 vs 吞吐 ----------
    struct Cfg { int workers, intra; };
    std::vector<Cfg> cfgs = {{1, (int)cores}, {(int)cores, 1}, {2, (int)cores}};
    std::printf("\n② 每种配置跑两遍（顺序 A B C A B C），每个工作线程处理 30 帧\n");
    std::printf("  %-34s | 吞吐 帧/秒 | 单帧延迟 P50 | P99\n", "配置");
    for (int rep = 0; rep < 2; ++rep)
        for (auto& c : cfgs) {
            Result r = run_config(img, c.workers, c.intra, 30);
            std::printf("  %d 个检测器并行 × 每个 %d 个 ORT 线程%-6s | %9.1f  | %10.1f ms | %6.1f ms\n",
                        c.workers, c.intra, "", r.fps, r.lat.p50, r.lat.p99);
        }
}
