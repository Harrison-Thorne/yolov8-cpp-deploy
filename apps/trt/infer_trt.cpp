// 程序 2：用 TensorRT 跑一张图 —— 结果按 YOLO 格式存下来，和第 16 课 ONNX Runtime（CPU）的结果逐框对比
// 用法：./build/infer_trt engine文件 图片 输出txt [cpu|gpu]   最后一个参数选预处理在哪做，默认 cpu
#include <cstdio>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include "trt_detector.h"

const char* COCO[80] = {"person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"};

int main(int argc, char** argv) {
    std::string engine = argc > 1 ? argv[1] : "models/yolov8n_fp32.engine";
    std::string image = argc > 2 ? argv[2] : "models/bus.jpg";
    std::string txt = argc > 3 ? argv[3] : "trt_result.txt";

    auto t0 = std::chrono::steady_clock::now();
    bool gpu_pre = argc > 4 && std::string(argv[4]) == "gpu";
    TrtOptions opt;
    opt.gpu_preprocess = gpu_pre;
    TrtDetector det(engine, opt);
    std::printf("加载 engine：%.0f ms；输入 %d×%d，%d 类，%d 个预测\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                det.input_size(), det.input_size(), det.num_classes(), det.num_preds());

    cv::Mat img = cv::imread(image, cv::IMREAD_COLOR);
    if (img.empty()) { std::printf("读不到 %s\n", image.c_str()); return 1; }

    TrtTiming tm;
    std::vector<Box> boxes = det.detect(img, 0.25f, 0.45f, &tm);
    std::printf("预处理在 %s 上做\n", gpu_pre ? "GPU" : "CPU");
    std::printf("第 1 次：合计 %.2f ms（预处理 %.2f | 拷入 %.2f | GPU 预处理 %.2f | 推理 %.2f | 拷出 %.2f | 后处理 %.2f）\n",
                tm.total, tm.pre, tm.h2d, tm.pre_gpu, tm.infer, tm.d2h, tm.post);
    for (int k = 0; k < 20; ++k) det.detect(img, 0.25f, 0.45f, &tm);
    std::printf("第 21 次：合计 %.2f ms（预处理 %.2f | 拷入 %.2f | GPU 预处理 %.2f | 推理 %.2f | 拷出 %.2f | 后处理 %.2f）\n\n",
                tm.total, tm.pre, tm.h2d, tm.pre_gpu, tm.infer, tm.d2h, tm.post);

    std::ofstream out(txt);
    std::printf("检测到 %zu 个目标：\n", boxes.size());
    for (const Box& b : boxes) {
        std::printf("  %-10s %.3f  (%6.1f,%6.1f)-(%6.1f,%6.1f)\n", b.cls < 80 ? COCO[b.cls] : "?", b.score, b.x1, b.y1, b.x2, b.y2);
        out << b.cls << ' ' << (b.x1 + b.x2) / 2 / img.cols << ' ' << (b.y1 + b.y2) / 2 / img.rows << ' '
            << (b.x2 - b.x1) / img.cols << ' ' << (b.y2 - b.y1) / img.rows << ' ' << b.score << '\n';
    }
    std::printf("\n已保存 %s\n", txt.c_str());
}
