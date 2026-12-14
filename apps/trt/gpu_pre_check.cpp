// 核对 GPU 预处理 kernel：同一张图，CPU 版（cv::resize + 一次遍历）和 GPU 版生成的网络输入逐元素比较
// 差异以「像素值」为单位（×255）：0 = 完全相同，1 = 差一个灰度级
// 结论（results/gpu_pre_check.txt）：不缩放的图和 bus.jpg（缩小）逐位一致；放大的图里有少量元素差 1，
// 具体是 OpenCV 放大路径里哪一步的取整不同，还没查清（见 src/gpu_preprocess.cu 开头）。差 1 对精度的影响用 COCO mAP 验证
// 用法：./build/gpu_pre_check 图片或图片目录 [最多几张]
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include "gpu_preprocess.h"
#include "trt_common.h"

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("用法：%s 图片或目录 [最多几张]\n", argv[0]); return 1; }
    std::vector<std::filesystem::path> files;
    if (std::filesystem::is_directory(argv[1])) {
        for (const auto& e : std::filesystem::directory_iterator(argv[1]))
            if (e.path().extension() == ".jpg") files.push_back(e.path());
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(argv[1]);
    }
    size_t limit = argc > 2 ? std::stoul(argv[2]) : files.size();
    if (files.size() > limit) files.resize(limit);

    const int S = 640;
    const size_t count = 3ull * S * S;
    std::vector<float> cpu(count), gpu(count);
    DeviceBuffer dst(count * sizeof(float)), src;
    CudaStream stream;

    size_t total = 0, diff1 = 0, diff_big = 0, identical_imgs = 0;
    // 按缩放方向分组：0 不缩放（长边本来就是 S）、1 缩小、2 放大；统计每组的图数和「完全相同」的图数
    size_t grp_n[3] = {0}, grp_same[3] = {0};
    const char* grp_name[3] = {"不缩放（长边已是 640）", "缩小", "放大"};
    int worst = 0;
    std::string worst_name;
    for (const auto& path : files) {
        cv::Mat img = cv::imread(path.string(), cv::IMREAD_COLOR);
        if (img.empty()) { std::printf("读不到 %s\n", path.c_str()); return 1; }
        LetterboxInfo lb = preprocess(img, S, cpu.data());

        size_t bytes = (size_t)img.cols * 3 * img.rows;
        if (src.bytes() < bytes) src = DeviceBuffer(bytes);
        CUDA_CHECK(cudaMemcpy2D(src.get(), img.cols * 3, img.data, img.step, img.cols * 3, img.rows, cudaMemcpyHostToDevice));
        gpu_letterbox_preprocess(static_cast<const uint8_t*>(src.get()), img.cols * 3, lb, S, static_cast<float*>(dst.get()),
                                 stream.get());
        stream.sync();
        CUDA_CHECK(cudaMemcpy(gpu.data(), dst.get(), count * sizeof(float), cudaMemcpyDeviceToHost));

        size_t d_img = 0;
        for (size_t i = 0; i < count; ++i) {
            int d = std::abs((int)std::lround(cpu[i] * 255) - (int)std::lround(gpu[i] * 255));
            if (d == 0) continue;
            ++d_img;
            if (d == 1) ++diff1; else ++diff_big;
            if (d > worst) { worst = d; worst_name = path.filename().string(); }
        }
        total += count;
        identical_imgs += d_img == 0;
        int g = lb.new_w == img.cols && lb.new_h == img.rows ? 0 : lb.new_w < img.cols ? 1 : 2;
        grp_n[g]++;
        grp_same[g] += d_img == 0;
    }
    std::printf("%zu 张图，共 %zu 个输入元素（每张 3×%d×%d）\n", files.size(), total, S, S);
    std::printf("  完全相同的图：%zu / %zu\n", identical_imgs, files.size());
    for (int g = 0; g < 3; ++g)
        if (grp_n[g]) std::printf("    其中 %s：%zu 张，完全相同 %zu 张\n", grp_name[g], grp_n[g], grp_same[g]);
    std::printf("  差 1 个灰度级的元素：%zu（%.4f%%）\n", diff1, 100.0 * diff1 / total);
    std::printf("  差 ≥ 2 个灰度级的元素：%zu（%.4f%%）\n", diff_big, 100.0 * diff_big / total);
    std::printf("  最大差：%d 个灰度级%s%s\n", worst, worst ? "，出现在 " : "", worst_name.c_str());
}
