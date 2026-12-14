// 本课公用：CUDA 错误检查、TensorRT 日志、读文件，以及把 GPU 资源包成 RAII 类（显存、锁页内存、流、事件）
#pragma once
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <cuda_runtime_api.h>   // CUDA Runtime：cudaMalloc、cudaMemcpyAsync、流、事件……
#include <NvInfer.h>            // TensorRT 的核心接口

// CUDA 函数都返回错误码（cudaError_t），不抛异常 —— 每次调用都要检查，否则出错了也不知道
// do { ... } while (0)：让宏在 if/else 里用起来像一条普通语句
// 宏里的局部变量起一个不会和别人撞名的名字：宏只做文本替换，不管作用域
//   （第一版叫 e_，和 CudaEvent 的成员 e_ 撞了 —— 编译检查时报错才发现）
#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t cuda_check_err_ = (call);                                             \
        if (cuda_check_err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA 错误 %s:%d：%s\n  出错的调用：%s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(cuda_check_err_), #call);                     \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

// TensorRT 的日志：必须自己实现 ILogger::log，TensorRT 有话要说时会调用它
// 注意：logger 必须比用它创建出来的所有 TensorRT 对象活得都久（头文件里的原话）
class Logger : public nvinfer1::ILogger {
public:
    explicit Logger(Severity min = Severity::kWARNING) : min_(min) {}
    void log(Severity s, const char* msg) noexcept override {
        if (s > min_) return;   // Severity 数值越小越严重：kERROR=1 < kWARNING=2 < kINFO=3
        const char* tag = s == Severity::kINTERNAL_ERROR ? "内部错误" : s == Severity::kERROR ? "错误"
                        : s == Severity::kWARNING ? "警告" : s == Severity::kINFO ? "信息" : "详细";
        std::fprintf(stderr, "[TensorRT %s] %s\n", tag, msg);
    }
private:
    Severity min_;
};

// 整个进程共用一个 logger：TensorRT 11 只认第一个注册的 logger，之后传进来的不同 logger 会被忽略并打印警告
// 函数内的 static：第一次调用时构造，程序退出时才析构 → 一定比所有 TensorRT 对象活得久
inline Logger& global_logger() {
    static Logger logger(nvinfer1::ILogger::Severity::kWARNING);
    return logger;
}

// TensorRT 10 起，所有对象都直接用 delete 释放（老教程里的 obj->destroy() 已经删了）
// → 标准库的 unique_ptr 默认就是 delete，直接用
template <typename T>
using TrtPtr = std::unique_ptr<T>;

inline std::vector<char> read_file(const std::string& path) {
    // ios::binary：按字节原样读；ios::ate：打开后指针在末尾，tellg() 就是文件大小
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "打不开文件 %s\n", path.c_str()); std::exit(1); }
    std::vector<char> buf(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    f.read(buf.data(), buf.size());
    return buf;
}

// ---------- 显存：cudaMalloc / cudaFree 包成 RAII（08 课 unique_ptr 的思路，用在 GPU 上） ----------
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t bytes) : bytes_(bytes) {
        // cudaMalloc(&指针, 字节数)：在显存上分配；拿到的指针 CPU 不能直接解引用
        CUDA_CHECK(cudaMalloc(&ptr_, bytes));
    }
    ~DeviceBuffer() { if (ptr_) cudaFree(ptr_); }   // 析构函数里不检查、不退出：析构函数不应该失败
    DeviceBuffer(const DeviceBuffer&) = delete;      // 禁止拷贝：两个对象释放同一块显存 = 重复释放
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)), bytes_(o.bytes_) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        std::swap(ptr_, o.ptr_);                      // 换过来；自己原来的那块交给 o，由 o 析构时释放
        std::swap(bytes_, o.bytes_);
        return *this;
    }
    void* get() const { return ptr_; }
    size_t bytes() const { return bytes_; }
private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

// ---------- 锁页内存（pinned memory）：GPU 可以直接通过 DMA 读写，拷贝更快，也才能真正异步 ----------
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(size_t bytes) : bytes_(bytes) {
        // cudaMallocHost(&指针, 字节数)：分配「锁在物理内存里、不会被换出」的主机内存，CPU 可以正常读写
        CUDA_CHECK(cudaMallocHost(&ptr_, bytes));
    }
    ~PinnedBuffer() { if (ptr_) cudaFreeHost(ptr_); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)), bytes_(o.bytes_) {}
    PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
        std::swap(ptr_, o.ptr_);
        std::swap(bytes_, o.bytes_);
        return *this;
    }
    template <typename T> T* as() const { return static_cast<T*>(ptr_); }
    size_t bytes() const { return bytes_; }
private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
};

// ---------- 流（stream）：一条 GPU 任务队列。放进同一个流的操作按顺序执行，但 CPU 不用等 ----------
class CudaStream {
public:
    CudaStream() { CUDA_CHECK(cudaStreamCreate(&s_)); }
    ~CudaStream() { cudaStreamDestroy(s_); }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    cudaStream_t get() const { return s_; }
    void sync() const { CUDA_CHECK(cudaStreamSynchronize(s_)); }   // CPU 在这里等，直到流里的活全干完
private:
    cudaStream_t s_ = nullptr;
};

// ---------- 事件（event）：插在流里的「时间戳」，GPU 执行到这里时记下时间 → 用来给 GPU 上的操作计时 ----------
class CudaEvent {
public:
    CudaEvent() { CUDA_CHECK(cudaEventCreate(&e_)); }
    ~CudaEvent() { cudaEventDestroy(e_); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    // cudaEventRecord(事件, 流)：把「记时间」这个动作排进流里；GPU 做完前面的活，才轮到它
    void record(cudaStream_t s) { CUDA_CHECK(cudaEventRecord(e_, s)); }
    cudaEvent_t get() const { return e_; }
    // cudaEventElapsedTime(&毫秒, 开始事件, 结束事件)：两个事件之间 GPU 上经过的时间；两个事件都必须已经发生
    static float ms(const CudaEvent& a, const CudaEvent& b) {
        float t = 0;
        CUDA_CHECK(cudaEventElapsedTime(&t, a.e_, b.e_));
        return t;
    }
private:
    cudaEvent_t e_ = nullptr;
};
