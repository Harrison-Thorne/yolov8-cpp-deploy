// 前后处理的单元测试（只用 CPU，不需要模型和图片）：ctest --test-dir build
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
#include "yolo_prepost.h"

static int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) { std::printf("  失败 %s:%d：%s\n", __FILE__, __LINE__, #cond); ++g_fail; } \
    } while (0)

// nms_by_class 和 det.h 里的 nms(…, per_class=true) 留下的框必须是同一批（顺序只在分数完全相同时可能不同）
static void test_nms_equivalence() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(0, 600), W(5, 120), S(0, 1);
    for (int trial = 0; trial < 50; ++trial) {
        std::vector<Box> b;
        for (int i = 0; i < 50 + trial * 40; ++i) {
            float x = U(rng), y = U(rng);
            b.push_back({x, y, x + W(rng), y + W(rng), S(rng), (int)(rng() % 10)});
        }
        auto key = [](std::vector<Box> v) {
            std::vector<std::tuple<float, float, int>> k;
            for (auto& x : v) k.emplace_back(x.x1, x.y1, x.cls);
            std::sort(k.begin(), k.end());
            return k;
        };
        CHECK(key(nms(b, 0.5f, true)) == key(nms_by_class(b, 0.5f)));
    }
}

static void test_letterbox_geometry() {
    LetterboxInfo a = letterbox_geometry(810, 1080, 640);   // bus.jpg：竖图，按高缩放
    CHECK(a.new_w == 480 && a.new_h == 640 && a.pad_x == 80 && a.pad_y == 0);
    LetterboxInfo b = letterbox_geometry(640, 427, 640);    // 不缩放，上下补边 213 → 上 106、下 107
    CHECK(b.new_w == 640 && b.new_h == 427 && b.pad_x == 0 && b.pad_y == 106);
    LetterboxInfo c = letterbox_geometry(375, 500, 640);    // 放大
    CHECK(c.new_w == 480 && c.new_h == 640 && c.pad_x == 80);
}

// 手工造一个 [1, 4+nc, N] 的输出：检查解码、坐标还原、裁剪、multi_label、max_det
static void test_postprocess() {
    const int nc = 3, N = 4;
    std::vector<float> out((4 + nc) * N, 0.f);
    auto set = [&](int i, float cx, float cy, float w, float h, std::vector<float> s) {
        out[0 * N + i] = cx; out[1 * N + i] = cy; out[2 * N + i] = w; out[3 * N + i] = h;
        for (int c = 0; c < nc; ++c) out[(4 + c) * N + i] = s[c];
    };
    set(0, 320, 320, 100, 100, {0.9f, 0.6f, 0.0f});   // 两类都过阈值
    set(1, 322, 322, 100, 100, {0.8f, 0.0f, 0.0f});   // 和 0 同类、高度重叠 → 被 NMS 去掉
    set(2, 635, 100, 40, 40, {0.0f, 0.0f, 0.7f});     // 右边超出画面 → 要被裁到原图宽
    set(3, 100, 100, 10, 10, {0.1f, 0.0f, 0.0f});     // 低于 conf 0.25

    LetterboxInfo lb = letterbox_geometry(810, 1080, 640);   // pad_x 80，缩放 640/1080
    std::vector<Box> r = postprocess(out.data(), N, nc, lb);           // 默认：单标签
    CHECK(r.size() == 2);
    CHECK(r[0].cls == 0 && r[0].score == 0.9f);
    // (320 - 50 - 80) / (640 / 1080) = 320.625
    CHECK(std::abs(r[0].x1 - (270.f - 80) / (640.f / 1080)) < 1e-3f);
    CHECK(r[1].cls == 2 && r[1].x2 == 810.f);                          // 裁到 [0, 宽]，不是 宽 - 1

    PostCfg ml;
    ml.multi_label = true;
    std::vector<Box> m = postprocess(out.data(), N, nc, lb, ml);
    CHECK(m.size() == 3);                                              // 预测 0 额外出一个第 1 类的框
    ml.max_det = 2;
    CHECK(postprocess(out.data(), N, nc, lb, ml).size() == 2);
}

int main() {
    test_nms_equivalence();
    test_letterbox_geometry();
    test_postprocess();
    std::printf("test_prepost：%s\n", g_fail ? "有失败" : "全部通过");
    return g_fail ? 1 : 0;
}
