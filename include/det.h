// 本课公用：检测框、IoU、NMS、画框。程序 1 会先手写一遍 IoU，程序 2 先手写一遍 NMS，这里放的是「修好」的版本
#pragma once
#include <string>
#include <vector>
#include <algorithm>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

// PCB 数据集（北大 PKU-Market-PCB）的 6 类缺陷
const char* const CLS_NAME[6] = {"missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"};

// 一个检测框：左上角 (x1,y1)、右下角 (x2,y2)，都是浮点像素坐标；score 置信度 0~1；cls 类别编号
struct Box {
    float x1, y1, x2, y2;
    float score = 1.f;
    int cls = 0;
};

inline float area(const Box& b) { return std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1); }

// IoU = 交集面积 / 并集面积
inline float iou(const Box& a, const Box& b) {
    float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);   // 交集左上角：两个左上角里更靠右下的
    float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);   // 交集右下角：两个右下角里更靠左上的
    float iw = std::max(0.f, ix2 - ix1), ih = std::max(0.f, iy2 - iy1);   // 不相交时宽或高为负 → 夹到 0
    float inter = iw * ih;
    float uni = area(a) + area(b) - inter;
    return uni > 0 ? inter / uni : 0.f;
}

// NMS：按分数从高到低，留下一个就删掉和它重叠太多的；per_class=true 时只在同一类之间比较
inline std::vector<Box> nms(std::vector<Box> boxes, float iou_thr, bool per_class) {
    std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
    std::vector<bool> removed(boxes.size(), false);
    std::vector<Box> keep;
    for (size_t i = 0; i < boxes.size(); ++i) {
        if (removed[i]) continue;
        keep.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            if (removed[j]) continue;
            if (per_class && boxes[j].cls != boxes[i].cls) continue;
            if (iou(boxes[i], boxes[j]) > iou_thr) removed[j] = true;
        }
    }
    return keep;
}

// 画框：颜色按类别，左上角写「类别 分数」
inline void draw_box(cv::Mat& img, const Box& b, bool with_label = true, int thick = 2) {
    static const cv::Scalar color[6] = {{0, 0, 255}, {0, 160, 255}, {0, 220, 220}, {0, 200, 0}, {255, 120, 0}, {200, 0, 200}};
    cv::rectangle(img, cv::Point2f(b.x1, b.y1), cv::Point2f(b.x2, b.y2), color[b.cls % 6], thick);
    if (with_label) {
        char s[64];
        std::snprintf(s, sizeof s, "%d %.2f", b.cls, b.score);
        cv::putText(img, s, cv::Point2f(b.x1, b.y1 - 3), cv::FONT_HERSHEY_SIMPLEX, 0.4, color[b.cls % 6], 1);
    }
}
