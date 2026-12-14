// GPU 版预处理：一个 CUDA kernel 完成 letterbox（双线性缩放 + 补边 114）、BGR→RGB、÷255、HWC→CHW
// 输入是原图（uint8 BGR，已经在显存里），输出直接写进网络的输入张量 → CPU 上只剩一次 memcpy
// 几何参数由 yolo_prepost.h 的 letterbox_geometry 算出，和 CPU 版完全相同
#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>
#include "yolo_prepost.h"

// 把 launch 排进流 s，立刻返回（和 cudaMemcpyAsync 一样是异步的）
//   src：显存里的原图，src_step = 每行字节数；dst：3×S×S 个 float（网络输入）
void gpu_letterbox_preprocess(const uint8_t* src, int src_step, const LetterboxInfo& lb, int S, float* dst,
                              cudaStream_t s);
