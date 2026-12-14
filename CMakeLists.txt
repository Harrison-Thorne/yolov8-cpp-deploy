cmake_minimum_required(VERSION 3.18)
project(yolov8_cpp_deploy CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)      # 测性能只看 Release
endif()

option(YOLO_WARNINGS "打开 -Wall -Wextra" OFF)
if(YOLO_WARNINGS)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
                        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(Threads REQUIRED)

# ---------- ONNX Runtime（必需） ----------
# ONNX Runtime 是解压即用的预编译包，没有 find_package 支持，自己告诉 CMake 头文件和库在哪
#   用法：cmake -S . -B build -DORT_DIR=/path/to/onnxruntime-linux-x64-1.20.1
set(ORT_DIR "$ENV{HOME}/opt/onnxruntime-linux-x64-1.20.1" CACHE PATH "ONNX Runtime 解压目录")
if(NOT EXISTS "${ORT_DIR}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "找不到 ONNX Runtime：${ORT_DIR}（用 -DORT_DIR=... 指定）")
endif()
message(STATUS "ONNX Runtime: ${ORT_DIR}")

add_library(ort_deps INTERFACE)
target_include_directories(ort_deps INTERFACE ${CMAKE_SOURCE_DIR}/include)
# SYSTEM：第三方头文件里的警告不算到我们头上
target_include_directories(ort_deps SYSTEM INTERFACE ${ORT_DIR}/include)
target_link_libraries(ort_deps INTERFACE ${OpenCV_LIBS} ${ORT_DIR}/lib/libonnxruntime.so Threads::Threads)

foreach(name inspect infer options)
    add_executable(${name} apps/ort/${name}.cpp)
    target_link_libraries(${name} PRIVATE ort_deps)
    # RPATH：把 .so 所在目录写进可执行文件，运行时不用再设 LD_LIBRARY_PATH
    set_target_properties(${name} PROPERTIES BUILD_RPATH "${ORT_DIR}/lib")
endforeach()

foreach(name clocks warmup breakdown threads)
    add_executable(${name} apps/perf/${name}.cpp)
    target_link_libraries(${name} PRIVATE ort_deps)
    set_target_properties(${name} PROPERTIES BUILD_RPATH "${ORT_DIR}/lib")
endforeach()

# ---------- 单元测试：ctest --test-dir build ----------
enable_testing()
add_executable(test_prepost tests/test_prepost.cpp)
target_include_directories(test_prepost PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(test_prepost PRIVATE ${OpenCV_LIBS})
add_test(NAME prepost COMMAND test_prepost)

# COCO mAP 评估（ONNX Runtime 版）
add_executable(eval_ort apps/eval/eval_coco.cpp)
target_link_libraries(eval_ort PRIVATE ort_deps)
set_target_properties(eval_ort PROPERTIES BUILD_RPATH "${ORT_DIR}/lib")

# ---------- TensorRT（可选）：找到就构建 apps/trt，找不到就跳过 ----------
# TensorRT 是 tar 包解压即用，默认读环境变量 TRT_DIR
set(TRT_DIR "$ENV{TRT_DIR}" CACHE PATH "TensorRT 解压目录")
find_package(CUDAToolkit QUIET)
if(TRT_DIR)
    find_library(NVINFER nvinfer HINTS ${TRT_DIR}/lib NO_DEFAULT_PATH)
    find_library(NVONNXPARSER nvonnxparser HINTS ${TRT_DIR}/lib NO_DEFAULT_PATH)
endif()

if(CUDAToolkit_FOUND AND NVINFER AND NVONNXPARSER)
    message(STATUS "TensorRT: ${NVINFER}")
    message(STATUS "CUDA: ${CUDAToolkit_VERSION}")
    # GPU 预处理 kernel 要用 nvcc 编译。默认按本机显卡编（native），也可以 -DCMAKE_CUDA_ARCHITECTURES=86 指定
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    set(CMAKE_CUDA_COMPILER ${CUDAToolkit_NVCC_EXECUTABLE})
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    add_library(yolo_cuda STATIC src/gpu_preprocess.cu)
    target_include_directories(yolo_cuda PUBLIC ${CMAKE_SOURCE_DIR}/include)
    target_include_directories(yolo_cuda SYSTEM PUBLIC ${TRT_DIR}/include ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(yolo_cuda PUBLIC ${OpenCV_LIBS} CUDA::cudart ${NVINFER})
    foreach(name build_engine infer_trt timing_trt gpu_pre_check pipeline_trt)
        add_executable(${name} apps/trt/${name}.cpp)
        target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/include)
        target_include_directories(${name} SYSTEM PRIVATE ${TRT_DIR}/include)
        target_link_libraries(${name} PRIVATE yolo_cuda ${NVONNXPARSER})
        set_target_properties(${name} PROPERTIES BUILD_RPATH "${TRT_DIR}/lib")
    endforeach()
    # timing_trt 用 NVML 读 GPU 当前频率（笔记本 GPU 会降频，测量结果要带上当时的频率才说得清）
    target_link_libraries(timing_trt PRIVATE CUDA::nvml)
    add_executable(test_gpu_preprocess tests/test_gpu_preprocess.cpp)
    target_link_libraries(test_gpu_preprocess PRIVATE yolo_cuda)
    add_test(NAME gpu_preprocess COMMAND test_gpu_preprocess)
    # COCO mAP 评估（TensorRT 版）：和 eval_ort 同一份源码
    add_executable(eval_trt apps/eval/eval_coco.cpp)
    target_compile_definitions(eval_trt PRIVATE EVAL_TRT)
    target_include_directories(eval_trt PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_include_directories(eval_trt SYSTEM PRIVATE ${TRT_DIR}/include)
    target_link_libraries(eval_trt PRIVATE yolo_cuda)
    set_target_properties(eval_trt PROPERTIES BUILD_RPATH "${TRT_DIR}/lib")
else()
    message(STATUS "未找到 TensorRT 或 CUDA（TRT_DIR=\"${TRT_DIR}\"）→ 跳过 apps/trt，只构建 ONNX Runtime 部分")
endif()
