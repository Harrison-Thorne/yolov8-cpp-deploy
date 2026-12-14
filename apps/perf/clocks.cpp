// 程序 1：计时本身的坑 —— 时钟精度和开销；被编译器优化掉的代码；clock() 量的是 CPU 时间不是墙上时间；太短的操作要重复
#include <cstdio>
#include <ctime>
#include <thread>
#include <opencv2/imgcodecs.hpp>
#include "bench.h"
#include "ort_detector.h"

// 阻止编译器把「结果没人用」的计算整个删掉：告诉编译器「这个值被读了、这块内存可能被改了」
// asm volatile("" : : "r,m"(值) : "memory")：一条空的内联汇编，没有任何指令，只是让优化器不敢动
template <typename T>
inline void do_not_optimize(const T& v) { asm volatile("" : : "r,m"(v) : "memory"); }

int main() {
    // ---------- ① 时钟能分辨多小的时间？调用一次 now() 要多久？ ----------
    // period::num / period::den：时钟一个刻度代表多少秒（理论精度）
    std::printf("① steady_clock 理论精度 = %.0f ns\n",
                1e9 * Clock::period::num / Clock::period::den);
    double min_step = 1e9;
    for (int k = 0; k < 1000; ++k) {               // 连续读两次，取两次不同读数之间的最小差
        auto a = Clock::now(), b = Clock::now();
        while (b == a) b = Clock::now();
        min_step = std::min(min_step, std::chrono::duration<double, std::nano>(b - a).count());
    }
    auto t = Clock::now();
    for (int k = 0; k < 1000000; ++k) do_not_optimize(Clock::now());
    std::printf("   实测最小可分辨间隔 ≈ %.0f ns；调用一次 now() 约 %.1f ns\n", min_step, ms_since(t) * 1e6 / 1000000);

    // ---------- ② 写错：计算结果没人用，Release 下整段被删掉 ----------
    const long N = 200000000;
    t = Clock::now();
    long s1 = 0;
    for (long i = 0; i < N; ++i) s1 += i % 7;      // s1 之后再也没用到
    double t_dead = ms_since(t);
    t = Clock::now();
    long s2 = 0;
    for (long i = 0; i < N; ++i) s2 += i % 7;
    do_not_optimize(s2);                           // 修好：告诉编译器 s2 被用了
    double t_live = ms_since(t);
    std::printf("\n② 2 亿次取余求和：结果没人用 %.3f ms；结果被使用 %.1f ms\n", t_dead, t_live);

    // ---------- ③ 写错：用 std::clock() 量多线程程序 ----------
    // std::clock()：本进程「所有线程加起来」用了多少 CPU 时间（单位：CLOCKS_PER_SEC 分之一秒）
    auto both = [](const char* name, auto&& work) {
        std::clock_t c0 = std::clock();
        auto t0 = Clock::now();
        work();
        std::printf("   %-34s steady_clock %6.1f ms | std::clock() %6.1f ms\n", name, ms_since(t0),
                    1000.0 * (std::clock() - c0) / CLOCKS_PER_SEC);
    };
    auto nap = [] { std::this_thread::sleep_for(std::chrono::milliseconds(100)); };
    cv::Mat img = cv::imread("models/bus.jpg");
    std::printf("\n③ 同一段代码，两种时钟各量一次\n");
    both("sleep 100 ms（还没建检测器）", nap);
    {
        OrtDetector det("models/yolov8n.onnx", 2);              // ORT 内部 2 个线程，默认会自旋
        for (int k = 0; k < 3; ++k) det.detect(img);             // 预热
        both("推理 1 次", [&] { det.detect(img); });
        both("推理 1 次后立刻 sleep 100 ms", [&] { det.detect(img); nap(); });
    }
    {
        OrtDetector det("models/yolov8n.onnx", 2, false);       // 关掉自旋
        for (int k = 0; k < 3; ++k) det.detect(img);
        both("关掉自旋：推理 1 次", [&] { det.detect(img); });
        both("关掉自旋：推理 1 次后 sleep 100 ms", [&] { det.detect(img); nap(); });
    }

    // ---------- ④ 太短的操作：测一次 vs 重复 1000 次取平均 ----------
    std::vector<Box> boxes;
    cv::RNG rng(1);
    for (int k = 0; k < 50; ++k) {
        float x = (float)rng.uniform(0, 600), y = (float)rng.uniform(0, 600);
        boxes.push_back({x, y, x + 40, y + 40, (float)rng.uniform(0.3, 1.0), 0});
    }
    std::printf("\n④ 对 50 个框做一次 NMS：\n   单独测 5 次：");
    for (int k = 0; k < 5; ++k) {
        t = Clock::now();
        auto r = nms(boxes, 0.45f, true);
        do_not_optimize(r);
        std::printf("%.4f ", ms_since(t));
    }
    t = Clock::now();
    for (int k = 0; k < 1000; ++k) { auto r = nms(boxes, 0.45f, true); do_not_optimize(r); }
    std::printf("ms\n   重复 1000 次取平均：%.4f ms\n", ms_since(t) / 1000);
}
