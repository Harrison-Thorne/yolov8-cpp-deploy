// 完整跑一张图 —— 加载模型 → 检测 → 打印 → 画框 → 按 YOLO 格式存结果（给 tools/compare.py 和 Python 对比用）
// 用法：./build/infer [模型.onnx] [图片] [输出txt] [输出画框图]
#include <cstdio>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include "ort_detector.h"

int main(int argc, char** argv) {
    std::string model = argc > 1 ? argv[1] : "models/yolov8n.onnx";
    std::string image = argc > 2 ? argv[2] : "models/bus.jpg";
    std::string txt_path = argc > 3 ? argv[3] : "results/ort_result.txt";
    std::string jpg_path = argc > 4 ? argv[4] : "results/ort_result.jpg";

    auto t0 = std::chrono::steady_clock::now();
    OrtDetector det(model);
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("加载模型（创建 Session）：%.0f ms；输入 %d×%d，%d 类\n", load_ms, det.input_size(), det.input_size(), det.num_classes());

    // imread(路径, 读取方式)：IMREAD_COLOR = 读成 3 通道 BGR；失败时返回空 Mat（不抛异常，要自己检查）
    cv::Mat img = cv::imread(image, cv::IMREAD_COLOR);
    if (img.empty()) { std::printf("读不到图片 %s\n", image.c_str()); return 1; }
    std::printf("图片 %s：%d×%d\n\n", image.c_str(), img.cols, img.rows);

    // 第一次 + 后面 10 次，看耗时的差别（apps/perf 里细讲）
    Timing tm;
    std::vector<Box> boxes = det.detect(img, 0.25f, 0.45f, &tm);
    std::printf("第 1 次：预处理 %.1f ms，推理 %.1f ms，后处理 %.2f ms\n", tm.pre, tm.infer, tm.post);
    double sum_pre = 0, sum_inf = 0, sum_post = 0;
    for (int k = 0; k < 10; ++k) {
        det.detect(img, 0.25f, 0.45f, &tm);
        sum_pre += tm.pre; sum_inf += tm.infer; sum_post += tm.post;
    }
    std::printf("后 10 次平均：预处理 %.1f ms，推理 %.1f ms，后处理 %.2f ms\n\n", sum_pre / 10, sum_inf / 10, sum_post / 10);

    std::printf("检测到 %zu 个目标：\n", boxes.size());
    std::printf("  类别        | 分数 | x1     y1     x2     y2\n");
    std::ofstream txt(txt_path);   // YOLO 格式：类别 cx cy w h 分数（坐标按原图宽高归一化）
    for (const Box& b : boxes) {
        std::printf("  %-11s | %.2f | %6.1f %6.1f %6.1f %6.1f\n", det.name(b.cls).c_str(), b.score, b.x1, b.y1, b.x2, b.y2);
        txt << b.cls << ' ' << (b.x1 + b.x2) / 2 / img.cols << ' ' << (b.y1 + b.y2) / 2 / img.rows << ' '
            << (b.x2 - b.x1) / img.cols << ' ' << (b.y2 - b.y1) / img.rows << ' ' << b.score << '\n';
        draw_box(img, b, false, 3);
        cv::putText(img, det.name(b.cls) + cv::format(" %.2f", b.score), cv::Point2f(b.x1, b.y1 - 6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2);
    }
    cv::imwrite(jpg_path, img);
    std::printf("\n已保存 %s 和 %s\n", jpg_path.c_str(), txt_path.c_str());
}
