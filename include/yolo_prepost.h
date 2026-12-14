// YOLOv8 的预处理和后处理：抽成独立函数，ONNX Runtime（ort_detector.h）和 TensorRT（trt_detector.h）共用这一份
#pragma once
#include <algorithm>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "det.h"   // 第 15 课：Box、iou、nms

struct LetterboxInfo {
    float sx = 1, sy = 1;     // x、y 方向缩放比例（letterbox 时两者相等）
    int pad_x = 0, pad_y = 0; // 左、上补了多少
    int src_w = 0, src_h = 0; // 原图尺寸（裁剪坐标用）
    int new_w = 0, new_h = 0; // 缩放后的图有多大（不含补边）
};

// letterbox 的几何参数：等比缩放到能放进 S×S，居中，左上补边取整数部分
// CPU 版 preprocess 和 GPU 版（gpu_preprocess.cu）都调用它 → 两边的缩放比例和补边一定相同
inline LetterboxInfo letterbox_geometry(int src_w, int src_h, int S) {
    LetterboxInfo lb;
    lb.src_w = src_w;
    lb.src_h = src_h;
    float r = std::min((float)S / src_w, (float)S / src_h);
    lb.new_w = cvRound(src_w * r);
    lb.new_h = cvRound(src_h * r);
    lb.pad_x = (S - lb.new_w) / 2;
    lb.pad_y = (S - lb.new_h) / 2;
    lb.sx = lb.sy = r;
    return lb;
}

// 预处理：letterbox → 一次遍历做 BGR→RGB、÷255、HWC→CHW，写进 dst（3×S×S 个 float；可以是锁页内存）
inline LetterboxInfo preprocess(const cv::Mat& bgr, int S, float* dst) {
    LetterboxInfo lb = letterbox_geometry(bgr.cols, bgr.rows, S);
    const int nw = lb.new_w, nh = lb.new_h;
    cv::Mat resized, net_in;
    cv::resize(bgr, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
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

// 后处理的参数。默认值 = 推理时的用法（和 ultralytics predict 一致）；mAP 评估用 eval() 的那一套（和 ultralytics val 一致）
struct PostCfg {
    float conf = 0.25f;        // 置信度阈值：分数 ≤ conf 的丢掉
    float iou = 0.45f;         // NMS 的 IoU 阈值：同类框重叠 > iou 的，留分高的
    bool multi_label = false;  // false：每个预测只取最高分的那一类；true：每个过阈值的类各出一个框（val 用）
    int max_nms = 30000;       // 进 NMS 之前最多留多少个候选（按分数取前若干个）
    int max_det = 300;         // NMS 之后最多留多少个框
    // ultralytics val 的设置：conf 0.001、iou 0.7、multi_label、max_det 300
    static PostCfg eval() { PostCfg c; c.conf = 0.001f; c.iou = 0.7f; c.multi_label = true; return c; }
};

// 按类 NMS 的快速版：先按分数从高到低排好，每个框只和「同一类里已经留下的框」比
// 结果和 det.h 的 nms(boxes, thr, true) 相同；候选上千个时（conf=0.001）快得多，因为不用和别的类两两比较
inline std::vector<Box> nms_by_class(std::vector<Box> boxes, float iou_thr) {
    std::stable_sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
    std::vector<Box> keep;
    std::vector<std::vector<int>> kept_of_class;     // 每一类已留下的框在 keep 里的下标
    for (const Box& b : boxes) {
        if (b.cls >= (int)kept_of_class.size()) kept_of_class.resize(b.cls + 1);
        bool suppressed = false;
        for (int k : kept_of_class[b.cls])
            if (iou(keep[k], b) > iou_thr) { suppressed = true; break; }
        if (suppressed) continue;
        kept_of_class[b.cls].push_back((int)keep.size());
        keep.push_back(b);
    }
    return keep;
}

// 后处理：输出 [1, 4+nc, N] → 置信度过滤 → 按类 NMS → 还原到原图坐标
inline std::vector<Box> postprocess(const float* out, int N, int nc, const LetterboxInfo& lb, const PostCfg& cfg) {
    std::vector<Box> cand;
    for (int i = 0; i < N; ++i) {
        float cx = out[0 * N + i], cy = out[1 * N + i], w = out[2 * N + i], h = out[3 * N + i];
        if (cfg.multi_label) {
            for (int c = 0; c < nc; ++c) {
                float s = out[(4 + c) * N + i];
                if (s > cfg.conf) cand.push_back({cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, s, c});
            }
            continue;
        }
        float best = 0;
        int bc = 0;
        for (int c = 0; c < nc; ++c) {
            float s = out[(4 + c) * N + i];
            if (s > best) { best = s; bc = c; }
        }
        if (best <= cfg.conf) continue;
        cand.push_back({cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, best, bc});
    }
    if ((int)cand.size() > cfg.max_nms) {             // 候选太多时只留分数最高的 max_nms 个
        std::partial_sort(cand.begin(), cand.begin() + cfg.max_nms, cand.end(),
                          [](const Box& a, const Box& b) { return a.score > b.score; });
        cand.resize(cfg.max_nms);
    }
    std::vector<Box> kept = nms_by_class(std::move(cand), cfg.iou);
    if ((int)kept.size() > cfg.max_det) kept.resize(cfg.max_det);   // 已经按分数排好序
    for (Box& b : kept) {   // 先减补边、再除比例，裁到 [0, 宽] × [0, 高]（和 ultralytics 一致）
        b.x1 = std::clamp((b.x1 - lb.pad_x) / lb.sx, 0.f, (float)lb.src_w);
        b.x2 = std::clamp((b.x2 - lb.pad_x) / lb.sx, 0.f, (float)lb.src_w);
        b.y1 = std::clamp((b.y1 - lb.pad_y) / lb.sy, 0.f, (float)lb.src_h);
        b.y2 = std::clamp((b.y2 - lb.pad_y) / lb.sy, 0.f, (float)lb.src_h);
    }
    return kept;
}

// 原来的接口：只给 conf 和 iou，其余用默认值
inline std::vector<Box> postprocess(const float* out, int N, int nc, const LetterboxInfo& lb,
                                    float conf = 0.25f, float iou_thr = 0.45f) {
    PostCfg cfg;
    cfg.conf = conf;
    cfg.iou = iou_thr;
    return postprocess(out, N, nc, lb, cfg);
}
