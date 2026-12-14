// 程序 1：ONNX → TensorRT engine —— trtexec 背后做的事，用 C++ 自己做一遍
// 用法：./build/build_engine 模型.onnx 输出.engine
#include <chrono>
#include <cstdio>
#include <fstream>
#include <NvOnnxParser.h>   // ONNX 解析器：把 .onnx 读成 TensorRT 的网络定义
#include "trt_common.h"

const char* dtype_str(nvinfer1::DataType t) {
    switch (t) {
        case nvinfer1::DataType::kFLOAT: return "float32";
        case nvinfer1::DataType::kHALF: return "float16";
        case nvinfer1::DataType::kINT32: return "int32";
        default: return "其他";
    }
}
std::string dims_str(const nvinfer1::Dims& d) {
    std::string s = "[";
    for (int i = 0; i < d.nbDims; ++i) s += (i ? ", " : "") + std::to_string(d.d[i]);
    return s + "]";
}

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("用法：%s 模型.onnx 输出.engine\n", argv[0]); return 1; }
    const char* onnx_path = argv[1];
    const char* engine_path = argv[2];
    Logger& logger = global_logger();   // 进程级 logger：比下面所有 TensorRT 对象都活得久

    // ① 建造者（builder）：负责「编译」。createInferBuilder(日志)
    TrtPtr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    // ② 空的网络定义。createNetworkV2(标志)：0 = 默认；TensorRT 11 里网络一律是「强类型」的
    //    强类型：每个张量用什么精度，完全按 ONNX 里写的来（FP32 模型就是 FP32 引擎）
    TrtPtr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0));
    // ③ ONNX 解析器：createParser(要填的网络, 日志) → parseFromFile(路径, 日志详细程度)
    TrtPtr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser->parseFromFile(onnx_path, static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        for (int i = 0; i < parser->getNbErrors(); ++i) std::printf("解析错误：%s\n", parser->getError(i)->desc());
        return 1;
    }
    std::printf("解析 %s：%d 层，%d 个输入，%d 个输出\n", onnx_path, network->getNbLayers(), network->getNbInputs(),
                network->getNbOutputs());
    for (int i = 0; i < network->getNbInputs(); ++i) {
        nvinfer1::ITensor* t = network->getInput(i);
        std::printf("  输入 \"%s\"  %s  %s\n", t->getName(), dtype_str(t->getType()), dims_str(t->getDimensions()).c_str());
    }
    for (int i = 0; i < network->getNbOutputs(); ++i) {
        nvinfer1::ITensor* t = network->getOutput(i);
        std::printf("  输出 \"%s\"  %s  %s\n", t->getName(), dtype_str(t->getType()), dims_str(t->getDimensions()).c_str());
    }

    // ④ 编译选项。setMemoryPoolLimit(哪种内存池, 上限字节数)
    //    kWORKSPACE：编译时试各种算法、运行时算子内部临时用的显存上限；给大一点，可选的算法更多
    TrtPtr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ull << 30);   // 1 GB
    // 注意：TensorRT 10 的 config->setFlag(BuilderFlag::kFP16) 在 11 里已经删了，写了会编译报错

    // ⑤ 编译：对每一层在这块 GPU 上实测各种实现，挑最快的 → 很慢，所以只做一次，结果存成文件
    std::printf("\n开始编译（会花一些时间）……\n");
    auto t0 = std::chrono::steady_clock::now();
    // buildSerializedNetwork(网络, 选项) → IHostMemory：编译好、已经序列化成字节的引擎
    TrtPtr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!plan) { std::printf("编译失败\n"); return 1; }

    std::ofstream out(engine_path, std::ios::binary);
    out.write(static_cast<const char*>(plan->data()), plan->size());
    std::printf("编译完成：%.1f 秒，engine %.1f MB → %s\n", sec, plan->size() / 1e6, engine_path);
}
