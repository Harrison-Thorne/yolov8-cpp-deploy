// GPU 预处理 kernel 的单元测试：用随机图（不需要图片文件），和 CPU 版逐元素比较
//   缩小、不缩放：必须逐位一致；放大：允许个别元素差 1 个灰度级（见 src/gpu_preprocess.cu 开头），不允许更大
#include <cstdio>
#include <vector>
#include "gpu_preprocess.h"
#include "trt_common.h"

static int g_fail = 0;

// 返回 {差 1 的元素数, 差 ≥2 的元素数}
static std::pair<size_t, size_t> compare(int w, int h, unsigned seed) {
    const int S = 640;
    cv::Mat img(h, w, CV_8UC3);
    cv::RNG rng(seed);
    rng.fill(img, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(img, img, cv::Size(5, 5), 0);   // 加点平滑，像真实图片一样有渐变，也有随机细节

    size_t count = 3ull * S * S;
    std::vector<float> cpu(count), gpu(count);
    LetterboxInfo lb = preprocess(img, S, cpu.data());
    DeviceBuffer src((size_t)w * 3 * h), dst(count * sizeof(float));
    CudaStream st;
    CUDA_CHECK(cudaMemcpy(src.get(), img.data, (size_t)w * 3 * h, cudaMemcpyHostToDevice));
    gpu_letterbox_preprocess(static_cast<const uint8_t*>(src.get()), w * 3, lb, S, static_cast<float*>(dst.get()), st.get());
    st.sync();
    CUDA_CHECK(cudaMemcpy(gpu.data(), dst.get(), count * sizeof(float), cudaMemcpyDeviceToHost));
    size_t d1 = 0, d2 = 0;
    for (size_t i = 0; i < count; ++i) {
        int d = std::abs((int)std::lround(cpu[i] * 255) - (int)std::lround(gpu[i] * 255));
        d1 += d == 1;
        d2 += d >= 2;
    }
    return {d1, d2};
}

static void expect(const char* name, int w, int h, bool exact) {
    auto [d1, d2] = compare(w, h, w * 131 + h);
    bool ok = exact ? (d1 == 0 && d2 == 0) : d2 == 0;
    std::printf("  %-28s %4dx%-4d 差 1：%6zu  差≥2：%zu  %s\n", name, w, h, d1, d2, ok ? "通过" : "失败");
    g_fail += !ok;
}

int main() {
    expect("缩小（横图）", 1920, 1080, true);
    expect("缩小（竖图，同 bus.jpg）", 810, 1080, true);
    expect("缩小（奇数尺寸）", 1001, 777, true);
    expect("不缩放", 640, 427, true);
    expect("放大", 375, 500, false);
    std::printf("test_gpu_preprocess：%s\n", g_fail ? "有失败" : "全部通过");
    return g_fail ? 1 : 0;
}
