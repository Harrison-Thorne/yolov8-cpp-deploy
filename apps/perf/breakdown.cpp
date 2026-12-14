// 程序 3：耗时拆解 —— 三段各占多少；预处理两种写法、解码两种读法交替对比；后处理随候选框数怎么涨
#include <cstdio>
#include <cstring>
#include <opencv2/imgcodecs.hpp>
#include "bench.h"
#include "ort_detector.h"

// 预处理写法 A（第 15 课的写法）：letterbox → cvtColor → convertTo → split → 逐平面拷贝，每一步都是一次完整遍历
void preprocess_steps(const cv::Mat& bgr, int S, std::vector<float>& blob) {
    float r = std::min((float)S / bgr.cols, (float)S / bgr.rows);
    int nw = cvRound(bgr.cols * r), nh = cvRound(bgr.rows * r), px = (S - nw) / 2, py = (S - nh) / 2;
    cv::Mat resized, boxed, rgb, f32;
    cv::resize(bgr, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    cv::copyMakeBorder(resized, boxed, py, S - nh - py, px, S - nw - px, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    cv::cvtColor(boxed, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(f32, CV_32FC3, 1.0 / 255);
    std::vector<cv::Mat> planes;
    cv::split(f32, planes);
    blob.resize(3 * S * S);
    for (int c = 0; c < 3; ++c) std::memcpy(&blob[c * S * S], planes[c].data, S * S * sizeof(float));
}

// 解码写法 1：直接按 out[k*N + i] 跳着读（第 15、16 课的写法）
int decode_strided(const float* out, int N, int nc, float conf) {
    int cnt = 0;
    for (int i = 0; i < N; ++i) {
        float best = 0;
        for (int c = 0; c < nc; ++c) best = std::max(best, out[(4 + c) * N + i]);
        cnt += best > conf;
    }
    return cnt;
}
// 解码写法 2：先转置成 [N, 4+nc]（多一次拷贝），再按行连续读
int decode_transposed(const float* out, int N, int nc, float conf) {
    cv::Mat m(4 + nc, N, CV_32F, const_cast<float*>(out));
    cv::Mat t = m.t();
    int cnt = 0;
    for (int i = 0; i < N; ++i) {
        const float* row = t.ptr<float>(i);
        cnt += *std::max_element(row + 4, row + 4 + nc) > conf;
    }
    return cnt;
}

int main() {
    cv::Mat img = cv::imread("models/bus.jpg");
    OrtDetector det("models/yolov8n.onnx");
    const int S = det.input_size(), N = det.num_preds(), NC = det.num_classes();
    std::vector<float> blob;
    for (int k = 0; k < 5; ++k) det.detect(img);   // 预热

    // ---------- ① 三段各占多少 ----------
    std::vector<double> tp, ti, tq, tt;
    for (int k = 0; k < 100; ++k) {
        auto t0 = Clock::now();
        LetterboxInfo lb = det.preprocess(img, blob);
        double a = ms_since(t0);
        auto t1 = Clock::now();
        Ort::Value out = det.infer(blob);
        double b = ms_since(t1);
        auto t2 = Clock::now();
        auto boxes = det.postprocess(out.GetTensorData<float>(), lb);
        double c = ms_since(t2);
        tp.push_back(a); ti.push_back(b); tq.push_back(c); tt.push_back(a + b + c);
    }
    Stats sp = stats(tp), si = stats(ti), sq = stats(tq), st = stats(tt);
    std::printf("① 三段耗时（100 帧，毫秒）\n");
    print_stats("预处理", sp);
    print_stats("推理", si);
    print_stats("后处理", sq);
    print_stats("合计", st);
    std::printf("  按 P50 算占比：预处理 %.1f%%  推理 %.1f%%  后处理 %.1f%%\n",
                100 * sp.p50 / st.p50, 100 * si.p50 / st.p50, 100 * sq.p50 / st.p50);

    // ---------- ② 预处理：分步写法 vs 合并成一次遍历，交替测量 ----------
    std::vector<float> blob_a, blob_b;
    preprocess_steps(img, S, blob_a);
    det.preprocess(img, blob_b);
    float maxdiff = 0;
    for (size_t i = 0; i < blob_a.size(); ++i) maxdiff = std::max(maxdiff, std::abs(blob_a[i] - blob_b[i]));
    std::vector<double> va, vb;
    for (int k = 0; k < 200; ++k) {                     // A、B 轮流跑：机器忽快忽慢时两边受同样的影响
        auto t0 = Clock::now(); preprocess_steps(img, S, blob_a); va.push_back(ms_since(t0));
        t0 = Clock::now(); det.preprocess(img, blob_b); vb.push_back(ms_since(t0));
    }
    std::printf("\n② 预处理两种写法（结果最大差 %g），交替各跑 200 次\n", maxdiff);
    print_stats("A 分步：cvtColor/convertTo/split", stats(va));
    print_stats("B 一次遍历", stats(vb));

    // ---------- ③ 解码：跳着读 vs 先转置再按行读 ----------
    det.preprocess(img, blob);
    Ort::Value out = det.infer(blob);
    const float* o = out.GetTensorData<float>();
    std::vector<double> d1, d2;
    int c1 = 0, c2 = 0;
    for (int k = 0; k < 200; ++k) {
        auto t0 = Clock::now(); c1 = decode_strided(o, N, NC, 0.25f); d1.push_back(ms_since(t0));
        t0 = Clock::now(); c2 = decode_transposed(o, N, NC, 0.25f); d2.push_back(ms_since(t0));
    }
    std::printf("\n③ 解码两种读法（过阈值的候选：%d / %d），交替各跑 200 次\n", c1, c2);
    print_stats("跳着读 out[k*N+i]", stats(d1));
    print_stats("先转置再按行读", stats(d2));

    // ---------- ④ 后处理耗时随置信度阈值（候选框数）变化 ----------
    LetterboxInfo lb = det.preprocess(img, blob);
    Ort::Value out2 = det.infer(blob);
    std::printf("\n④ 后处理（解码 + NMS + 还原）随置信度阈值变化\n");
    for (float conf : {0.25f, 0.05f, 0.01f, 0.001f}) {
        int cand = decode_strided(out2.GetTensorData<float>(), N, NC, conf);
        std::vector<double> v;
        size_t kept = 0;
        for (int k = 0; k < 20; ++k) {
            auto t0 = Clock::now();
            kept = det.postprocess(out2.GetTensorData<float>(), lb, conf).size();
            v.push_back(ms_since(t0));
        }
        std::printf("  conf %-6g 候选 %5d 个 → NMS 后 %4zu 个，后处理 P50 %7.2f ms\n", conf, cand, kept, stats(v).p50);
    }
}
