// 程序 1：拿到一个 .onnx，第一件事 —— 打印它的输入输出叫什么、什么类型、什么形状，以及模型自带的元数据
#include <cstdio>
#include <string>
#include <vector>
#include <onnxruntime_cxx_api.h>   // ONNX Runtime 的 C++ 接口（只有头文件 + libonnxruntime.so）

std::string shape_str(const std::vector<int64_t>& s) {
    std::string out = "[";
    for (size_t i = 0; i < s.size(); ++i) out += (i ? ", " : "") + (s[i] < 0 ? std::string("?") : std::to_string(s[i]));
    return out + "]";
}

const char* type_str(ONNXTensorElementDataType t) {
    switch (t) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "float32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return "float16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return "uint8";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "int64";
        default: return "其他";
    }
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "models/yolov8n.onnx";

    // Ort::Env(日志级别, 日志标签)：整个进程一个就够；必须比所有 Session 活得久
    //   ORT_LOGGING_LEVEL_WARNING：只打印警告和错误
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "inspect");
    // Ort::SessionOptions：创建会话前的各种设置（线程数、图优化级别、用哪个硬件……），这里先全用默认
    Ort::SessionOptions opts;
    // Ort::Session(环境, 模型文件路径, 选项)：读文件、解析计算图、做图优化、分配好内存 —— 很慢，只做一次
    Ort::Session session(env, path, opts);

    // 名字是 ORT 用它的分配器分配的字符串，要用 AllocatedStringPtr 接住（离开作用域自动释放，RAII）
    Ort::AllocatorWithDefaultOptions alloc;

    std::printf("模型：%s\n\n", path);
    for (size_t i = 0; i < session.GetInputCount(); ++i) {
        // GetInputNameAllocated(第几个输入, 分配器) → AllocatedStringPtr，用 .get() 取 const char*
        Ort::AllocatedStringPtr name = session.GetInputNameAllocated(i, alloc);
        // GetInputTypeInfo(第几个) → TypeInfo；再取 TensorTypeAndShapeInfo 得到元素类型和形状
        Ort::TypeInfo ti = session.GetInputTypeInfo(i);
        auto tinfo = ti.GetTensorTypeAndShapeInfo();
        std::printf("输入 %zu：名字 \"%s\"  类型 %s  形状 %s\n", i, name.get(),
                    type_str(tinfo.GetElementType()), shape_str(tinfo.GetShape()).c_str());
    }
    for (size_t i = 0; i < session.GetOutputCount(); ++i) {
        Ort::AllocatedStringPtr name = session.GetOutputNameAllocated(i, alloc);
        // 写错（我第一次就这么写，程序直接崩了）：
        //   auto tinfo = session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
        // GetTensorTypeAndShapeInfo() 返回的是「不拥有数据的视图」，指向 TypeInfo 内部；
        // 而 GetOutputTypeInfo(i) 的返回值是临时对象，这一行结束就析构 → 视图悬空 → 读到垃圾形状
        // 修好：先用一个变量把 TypeInfo 留住，让它活得比 tinfo 久
        Ort::TypeInfo ti = session.GetOutputTypeInfo(i);
        auto tinfo = ti.GetTensorTypeAndShapeInfo();
        std::printf("输出 %zu：名字 \"%s\"  类型 %s  形状 %s\n", i, name.get(),
                    type_str(tinfo.GetElementType()), shape_str(tinfo.GetShape()).c_str());
    }

    // 元数据：导出工具写进模型里的信息。ultralytics 会写入类别名、步长、输入尺寸等
    Ort::ModelMetadata md = session.GetModelMetadata();
    std::printf("\n元数据：producer = %s, graph = %s\n", md.GetProducerNameAllocated(alloc).get(),
                md.GetGraphNameAllocated(alloc).get());
    // GetCustomMetadataMapKeysAllocated(分配器) → 所有自定义键；LookupCustomMetadataMapAllocated(键, 分配器) → 值
    std::vector<Ort::AllocatedStringPtr> keys = md.GetCustomMetadataMapKeysAllocated(alloc);
    for (auto& k : keys) {
        Ort::AllocatedStringPtr v = md.LookupCustomMetadataMapAllocated(k.get(), alloc);
        std::string val = v ? v.get() : "";
        if (val.size() > 90) val = val.substr(0, 90) + " ...";
        std::printf("  %-10s = %s\n", k.get(), val.c_str());
    }
}
