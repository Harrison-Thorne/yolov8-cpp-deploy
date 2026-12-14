// GPU 预处理 kernel：每个线程负责输出图上的一个像素（S×S 个线程），一次算完 3 个通道
//
// 缩放部分照着 OpenCV 4.x cv::resize(INTER_LINEAR) 对 8 位图的实现来写，目的是让 GPU 和 CPU 的输入尽量一致：
//   ① 源坐标：fx = (dx + 0.5) * (src_w / new_w) - 0.5，sx = floor(fx)，越界时贴边且权重取 0
//   ② 权重用 11 位定点数：a1 = round(fx × 2048)，a0 = round((1 - fx) × 2048)
//   ③ 先横向：h = p0·a0 + p1·a1（整数）；再纵向，用 OpenCV SIMD 路径的取整方式：
//        out = ( mulhi(h0 >> 4, b0) + mulhi(h1 >> 4, b1) + 2 ) >> 2，mulhi(a, b) = (a·b) >> 16
// 和 CPU 版逐元素比较（apps/trt/gpu_pre_check.cpp，结果在 results/gpu_pre_check.txt）：
//   不需要缩放的图、缩小的图（bus.jpg）：逐位一致
//   放大的图：约万分之三的元素差 1 个灰度级（÷255 后约 0.004），从不超过 1。用 CPU 模拟同一套公式也得到同样的差异，
//   说明 kernel 忠实实现了上面的公式，差别在于 OpenCV 放大时的取整细节和这套公式不完全一样（具体是哪一步还没查清）
#include "gpu_preprocess.h"
#include "trt_common.h"

namespace {

struct Tap { int i0, i1; int w0, w1; };   // 两个相邻源像素的下标和定点权重

__device__ inline Tap linear_tap(int d, double scale, int src_len) {
    float f = (float)((d + 0.5) * scale - 0.5);   // OpenCV：先在 double 里算，再转 float
    int s = (int)floorf(f);
    f -= s;
    if (s < 0) { f = 0.f; s = 0; }
    if (s >= src_len - 1) { f = 0.f; s = src_len - 1; }
    Tap t;
    t.i0 = s;
    t.i1 = min(s + 1, src_len - 1);              // 权重为 0 时第二个点用不到，只是别越界
    t.w0 = __float2int_rn((1.f - f) * 2048.f);   // saturate_cast<short>：四舍五入到最近的整数
    t.w1 = __float2int_rn(f * 2048.f);
    return t;
}

__device__ inline int mulhi(int a, int b) { return (a * b) >> 16; }

__global__ void letterbox_kernel(const uint8_t* __restrict__ src, int src_step, int src_w, int src_h,
                                 int new_w, int new_h, int pad_x, int pad_y, double scale_x, double scale_y,
                                 int S, float* __restrict__ dst) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= S || y >= S) return;
    const int plane = S * S, i = y * S + x;
    const float k = 1.f / 255.f;

    int dx = x - pad_x, dy = y - pad_y;
    if (dx < 0 || dx >= new_w || dy < 0 || dy >= new_h) {   // 补边区域：灰色 114
        dst[0 * plane + i] = dst[1 * plane + i] = dst[2 * plane + i] = 114 * k;
        return;
    }
    Tap tx = linear_tap(dx, scale_x, src_w);
    Tap ty = linear_tap(dy, scale_y, src_h);
    const uint8_t* r0 = src + (size_t)ty.i0 * src_step;
    const uint8_t* r1 = src + (size_t)ty.i1 * src_step;
    uint8_t v[3];
    for (int c = 0; c < 3; ++c) {
        int h0 = r0[tx.i0 * 3 + c] * tx.w0 + r0[tx.i1 * 3 + c] * tx.w1;   // 横向插值（第 i0 行）
        int h1 = r1[tx.i0 * 3 + c] * tx.w0 + r1[tx.i1 * 3 + c] * tx.w1;   // 横向插值（第 i1 行）
        int o = (mulhi(h0 >> 4, ty.w0) + mulhi(h1 >> 4, ty.w1) + 2) >> 2;  // 纵向插值 + 取整
        v[c] = (uint8_t)min(max(o, 0), 255);
    }
    dst[0 * plane + i] = v[2] * k;   // R
    dst[1 * plane + i] = v[1] * k;   // G
    dst[2 * plane + i] = v[0] * k;   // B
}

}  // namespace

void gpu_letterbox_preprocess(const uint8_t* src, int src_step, const LetterboxInfo& lb, int S, float* dst,
                              cudaStream_t s) {
    // OpenCV：scale = 1 / (new / src)，在 double 里算
    double scale_x = 1.0 / ((double)lb.new_w / lb.src_w);
    double scale_y = 1.0 / ((double)lb.new_h / lb.src_h);
    dim3 block(32, 8);
    dim3 grid((S + block.x - 1) / block.x, (S + block.y - 1) / block.y);
    letterbox_kernel<<<grid, block, 0, s>>>(src, src_step, lb.src_w, lb.src_h, lb.new_w, lb.new_h, lb.pad_x, lb.pad_y,
                                            scale_x, scale_y, S, dst);
    CUDA_CHECK(cudaGetLastError());   // launch 本身的错误（参数不对等）在这里就能查到；执行中的错误要等同步时才报
}
