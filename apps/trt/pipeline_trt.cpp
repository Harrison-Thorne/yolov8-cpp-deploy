// 多流并行：K 个工作线程，每个线程一个 TrtDetector（自己的 context + CUDA 流 + 缓冲区），共用同一个 engine
// 一个线程在 CPU 上做前后处理时，别的线程的推理正在 GPU 上跑 → CPU 和 GPU 的活重叠起来，吞吐上去
//
// 测试数据：COCO val2017 里的前 N 张图（尺寸各不相同），先全部解码进内存，计时不含 JPEG 解码
// 每种配置把这 N 张图跑 2 遍；所有配置按 A B C … A B C 的顺序跑两轮，两轮都打印，看稳不稳
//
// 用法：./build/pipeline_trt FP16的engine 图片目录 [图片数，默认 500] [最多几个线程，默认 4] [block]
//   block：CPU 等 GPU 时睡眠等待（cudaDeviceScheduleBlockingSync），默认是 CUDA 自己决定（通常是自旋等待）
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include "bench.h"
#include "trt_detector.h"

struct Result { double fps; Stats lat; size_t boxes; };

// workers 个线程抢着处理 imgs（每张跑 passes 遍），返回总吞吐和每帧延迟
Result run(const std::shared_ptr<const TrtEngine>& eng, const std::vector<cv::Mat>& imgs, int workers, bool gpu_pre,
           int passes) {
    std::vector<std::unique_ptr<TrtDetector>> dets;
    for (int w = 0; w < workers; ++w) dets.push_back(std::make_unique<TrtDetector>(eng, TrtOptions{true, gpu_pre}));
    for (auto& d : dets) for (int k = 0; k < 10; ++k) d->detect(imgs[k % imgs.size()]);   // 预热

    const size_t total = imgs.size() * passes;
    std::atomic<size_t> next{0};
    std::vector<std::vector<double>> lat(workers);
    std::vector<size_t> nbox(workers, 0);
    auto t0 = Clock::now();
    std::vector<std::thread> pool;
    for (int w = 0; w < workers; ++w)
        pool.emplace_back([&, w] {
            // fetch_add：原子地「取号」，保证每一帧只被一个线程处理
            for (size_t i; (i = next.fetch_add(1)) < total;) {
                auto t = Clock::now();
                nbox[w] += dets[w]->detect(imgs[i % imgs.size()]).size();
                lat[w].push_back(ms_since(t));
            }
        });
    for (auto& th : pool) th.join();
    double sec = ms_since(t0) / 1000;
    std::vector<double> all;
    size_t boxes = 0;
    for (int w = 0; w < workers; ++w) { all.insert(all.end(), lat[w].begin(), lat[w].end()); boxes += nbox[w]; }
    return {total / sec, stats(all), boxes};
}

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("用法：%s engine 图片目录 [图片数] [最多几个线程]\n", argv[0]); return 1; }
    std::string engine = argv[1], dir = argv[2];
    size_t n_img = argc > 3 ? std::stoul(argv[3]) : 500;
    int max_workers = argc > 4 ? std::stoi(argv[4]) : 4;
    bool blocking = argc > 5 && std::string(argv[5]) == "block";
    // 必须在任何 CUDA 调用之前设置：决定 cudaStreamSynchronize 等 GPU 时是自旋（占满一个核）还是睡眠
    if (blocking) CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));

    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().extension() == ".jpg") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    if (files.size() > n_img) files.resize(n_img);
    std::vector<cv::Mat> imgs;
    for (const auto& f : files) imgs.push_back(cv::imread(f.string(), cv::IMREAD_COLOR));
    std::printf("engine %s；%zu 张不同的图（已解码进内存，计时不含解码），每种配置跑 2 遍 = %zu 帧；CPU 等 GPU 的方式：%s\n\n",
                engine.c_str(), imgs.size(), imgs.size() * 2, blocking ? "睡眠（BlockingSync）" : "默认（自旋）");

    auto eng = std::make_shared<TrtEngine>(engine);   // 一个 engine，所有线程的 context 都从它创建
    struct Cfg { int workers; bool gpu_pre; };
    std::vector<Cfg> cfgs;
    for (bool g : {false, true})
        for (int w = 1; w <= max_workers; ++w) cfgs.push_back({w, g});

    std::printf("  %-34s | 吞吐 帧/秒 | 单帧延迟 P50 | P99     | 检出框数\n", "配置");
    for (int round = 1; round <= 2; ++round) {
        std::printf("  第 %d 轮\n", round);
        for (const Cfg& c : cfgs) {
            Result r = run(eng, imgs, c.workers, c.gpu_pre, 2);
            std::printf("  %d 个线程/流 × %s 预处理%-12s | %9.1f  | %9.2f ms | %6.2f ms | %zu\n", c.workers,
                        c.gpu_pre ? "GPU" : "CPU", "", r.fps, r.lat.p50, r.lat.p99, r.boxes);
        }
    }
}
