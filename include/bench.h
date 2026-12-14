// 本课公用：计时器、统计量（均值 / 标准差 / 分位数）、把一串耗时画成折线图
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

// steady_clock：单调时钟，只会往前走，不受系统改时间影响 —— 测耗时只用它
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Stats { double mean, sd, min, p50, p90, p99, max; size_t n; };

// 分位数（最近秩法）：把 n 个数从小到大排好，P 分位 = 第 ceil(P×n) 个
//   P50 = 中位数：一半的帧比它快；P99：100 帧里最慢的那 1 帧大概多慢
inline double percentile(const std::vector<double>& sorted, double p) {
    size_t k = (size_t)std::ceil(p * sorted.size());
    return sorted[std::max<size_t>(k, 1) - 1];
}

inline Stats stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    double mean = sum / v.size(), var = 0;
    for (double x : v) var += (x - mean) * (x - mean);
    return {mean, std::sqrt(var / v.size()), v.front(), percentile(v, 0.5), percentile(v, 0.9), percentile(v, 0.99), v.back(), v.size()};
}

inline void print_stats(const char* name, const Stats& s) {
    // 保留两位小数：GPU 上很多段都在 1 ms 以下，一位小数分不出差别
    std::printf("  %-26s n=%4zu  均值 %7.2f  标准差 %6.2f  最小 %7.2f  P50 %7.2f  P90 %7.2f  P99 %7.2f  最大 %7.2f\n",
                name, s.n, s.mean, s.sd, s.min, s.p50, s.p90, s.p99, s.max);
}

// 折线图：横轴第几次，纵轴毫秒；可以额外画几条水平参考线（只为看图）
struct HLine { double y; cv::Scalar color; std::string label; };
inline cv::Mat plot_series(const std::vector<double>& v, const std::string& title, const std::vector<HLine>& lines = {},
                           int W = 900, int H = 300) {
    cv::Mat img(H, W, CV_8UC3, cv::Scalar(255, 255, 255));
    const int L = 50, R = 10, T = 30, B = 30;
    double ymax = *std::max_element(v.begin(), v.end()) * 1.05;
    auto px = [&](size_t i) { return L + (int)((W - L - R) * i / std::max<size_t>(v.size() - 1, 1)); };
    auto py = [&](double y) { return H - B - (int)((H - T - B) * y / ymax); };
    cv::rectangle(img, {L, T}, {W - R, H - B}, cv::Scalar(0, 0, 0), 1);
    for (int k = 0; k <= 4; ++k) {
        double y = ymax * k / 4;
        cv::line(img, {L, py(y)}, {W - R, py(y)}, cv::Scalar(230, 230, 230), 1);
        cv::putText(img, cv::format("%.0f", y), {5, py(y) + 4}, cv::FONT_HERSHEY_SIMPLEX, 0.4, {0, 0, 0}, 1);
    }
    for (size_t i = 1; i < v.size(); ++i) cv::line(img, {px(i - 1), py(v[i - 1])}, {px(i), py(v[i])}, cv::Scalar(180, 90, 0), 1);
    int ly = T + 15;
    for (const auto& h : lines) {
        cv::line(img, {L, py(h.y)}, {W - R, py(h.y)}, h.color, 1);
        cv::putText(img, h.label, {W - 200, ly}, cv::FONT_HERSHEY_SIMPLEX, 0.45, h.color, 1);
        ly += 16;
    }
    cv::putText(img, title, {L, 20}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1);
    cv::putText(img, "iteration", {W / 2 - 30, H - 8}, cv::FONT_HERSHEY_SIMPLEX, 0.4, {0, 0, 0}, 1);
    return img;
}
