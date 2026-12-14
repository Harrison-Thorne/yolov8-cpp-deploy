// YOLOv8 的预处理和后处理：抽成独立函数，ONNX Runtime（ort_detector.h）和 TensorRT（trt_detector.h）共用这一份
#pragma once
#include <algorithm>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "det.h"   // 第 15 课：Box、iou、nms

struct LetterboxInfo {
    float sx = 1, sy = 1;
    int pad_x = 0, pad_y = 0;
    int src_w = 0, src_h = 0;
};

// 预处理：letterbox → 一次遍历做 BGR→RGB、÷255、HWC→CHW，写进 dst（3×S×S 个 float；可以是锁页内存）
inline LetterboxInfo preprocess(const cv::Mat& bgr, int S, float* dst) {
    LetterboxInfo lb;
    lb.src_w = bgr.cols;
    lb.src_h = bgr.rows;
    float r = std::min((float)S / bgr.cols, (float)S / bgr.rows);
    int nw = cvRound(bgr.cols * r), nh = cvRound(bgr.rows * r);
    cv::Mat resized, net_in;
    cv::resize(bgr, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    lb.pad_x = (S - nw) / 2;
    lb.pad_y = (S - nh) / 2;
    lb.sx = lb.sy = r;
    cv::copyMakeBorder(resized, net_in, lb.pad_y, S - nh - lb.pad_y, lb.pad_x, S - nw - lb.pad_x,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    const float k = 1.f / 255.f;
    const int plane = S * S;
    for (int y = 0; y < S; ++y) {
        const cv::Vec3b* row = net_in.ptr<cv::Vec3b>(y);
        for (int x = 0; x < S; ++x) {
            int i = y * S + x;
            dst[0 * plane + i] = row[x][2] * k;
            dst[1 * plane + i] = row[x][1] * k;
            dst[2 * plane + i] = row[x][0] * k;
        }
    }
    return lb;
}

// 后处理：输出 [1, 4+nc, N] → 置信度过滤 → 按类 NMS → 还原到原图坐标
inline std::vector<Box> postprocess(const float* out, int N, int nc, const LetterboxInfo& lb,
                                    float conf = 0.25f, float iou_thr = 0.45f) {
    std::vector<Box> cand;
    for (int i = 0; i < N; ++i) {
        float best = 0;
        int bc = 0;
        for (int c = 0; c < nc; ++c) {
            float s = out[(4 + c) * N + i];
            if (s > best) { best = s; bc = c; }
        }
        if (best <= conf) continue;
        float cx = out[0 * N + i], cy = out[1 * N + i], w = out[2 * N + i], h = out[3 * N + i];
        cand.push_back({cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, best, bc});
    }
    std::vector<Box> kept = nms(cand, iou_thr, true);
    for (Box& b : kept) {
        b.x1 = std::clamp((b.x1 - lb.pad_x) / lb.sx, 0.f, (float)lb.src_w);
        b.x2 = std::clamp((b.x2 - lb.pad_x) / lb.sx, 0.f, (float)lb.src_w);
        b.y1 = std::clamp((b.y1 - lb.pad_y) / lb.sy, 0.f, (float)lb.src_h);
        b.y2 = std::clamp((b.y2 - lb.pad_y) / lb.sy, 0.f, (float)lb.src_h);
    }
    return kept;
}
