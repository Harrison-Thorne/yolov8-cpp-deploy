// 在 COCO val2017 上跑一遍检测，把结果写成 COCO 格式的 JSON，交给 tools/coco_eval.py（pycocotools）算 mAP
// 同一份源码编出两个程序：eval_ort（ONNX Runtime）和 eval_trt（TensorRT，编译时定义 EVAL_TRT）
// 后处理用 PostCfg::eval()：conf 0.001、iou 0.7、multi_label、max_det 300，和 ultralytics val 一致
//
// 用法：./build/eval_ort 模型.onnx  图片目录 输出.json [最多几张]
//       ./build/eval_trt 模型.engine 图片目录 输出.json [最多几张] [gpu]   gpu = 预处理在 GPU 上做
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include "bench.h"
#ifdef EVAL_TRT
#include "trt_detector.h"
using Detector = TrtDetector;
#else
#include "ort_detector.h"
using Detector = OrtDetector;
#endif

// 模型输出的 80 类（0~79）→ COCO 官方 category_id（1~90，中间有空号）
const int COCO80_TO_91[80] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                              22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                              46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
                              67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90};

int main(int argc, char** argv) {
    if (argc < 4) { std::printf("用法：%s 模型 图片目录 输出.json [最多几张]\n", argv[0]); return 1; }
    std::string model = argv[1], dir = argv[2], out_path = argv[3];
    size_t limit = SIZE_MAX;
    bool gpu_pre = false;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "gpu") gpu_pre = true;
        else limit = std::stoul(a);
    }

    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().extension() == ".jpg") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    if (files.size() > limit) files.resize(limit);
    if (files.empty()) { std::printf("%s 里没有 .jpg\n", dir.c_str()); return 1; }

#ifdef EVAL_TRT
    TrtOptions opt;
    opt.gpu_preprocess = gpu_pre;
    Detector det(model, opt);
    std::printf("TensorRT，预处理在 %s 上做\n", gpu_pre ? "GPU" : "CPU");
#else
    if (gpu_pre) { std::printf("ONNX Runtime 版不支持 GPU 预处理\n"); return 1; }
    Detector det(model);
#endif
    const PostCfg cfg = PostCfg::eval();
    std::FILE* f = std::fopen(out_path.c_str(), "w");
    if (!f) { std::printf("写不了 %s\n", out_path.c_str()); return 1; }
    std::fputs("[", f);

    size_t n_det = 0;
    std::vector<double> t_read, t_det;
    auto t_all = Clock::now();
    for (size_t k = 0; k < files.size(); ++k) {
        auto t0 = Clock::now();
        cv::Mat img = cv::imread(files[k].string(), cv::IMREAD_COLOR);
        t_read.push_back(ms_since(t0));
        if (img.empty()) { std::printf("读不到 %s\n", files[k].c_str()); return 1; }
        long image_id = std::stol(files[k].stem().string());     // 000000000139.jpg → 139

        t0 = Clock::now();
        std::vector<Box> boxes = det.detect(img, cfg);
        t_det.push_back(ms_since(t0));

        // COCO 格式：bbox = [左上角 x, 左上角 y, 宽, 高]，原图像素坐标
        for (const Box& b : boxes) {
            std::fprintf(f, "%s{\"image_id\":%ld,\"category_id\":%d,\"bbox\":[%.3f,%.3f,%.3f,%.3f],\"score\":%.5f}",
                         n_det++ ? "," : "", image_id, COCO80_TO_91[b.cls], b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1, b.score);
        }
        if ((k + 1) % 500 == 0) std::printf("  %zu / %zu 张\n", k + 1, files.size());
    }
    std::fputs("]\n", f);
    std::fclose(f);

    std::printf("%zu 张图，%zu 个检测结果 → %s，总耗时 %.1f s\n", files.size(), n_det, out_path.c_str(), ms_since(t_all) / 1000);
    std::printf("每张图耗时（毫秒；读图 = cv::imread 解码，检测 = 预处理 + 推理 + 后处理，conf 0.001）\n");
    print_stats("读图", stats(t_read));
    print_stats("检测", stats(t_det));
}
