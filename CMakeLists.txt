cmake_minimum_required(VERSION 3.18)
project(yolov8_cpp_deploy CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)      # 测性能只看 Release
endif()

option(YOLO_WARNINGS "打开 -Wall -Wextra" OFF)
if(YOLO_WARNINGS)
    add_compile_options(-Wall -Wextra)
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
    foreach(name build_engine infer_trt timing_trt)
        add_executable(${name} apps/trt/${name}.cpp)
        target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/include)
        target_include_directories(${name} SYSTEM PRIVATE ${TRT_DIR}/include)
        target_link_libraries(${name} PRIVATE ${OpenCV_LIBS} CUDA::cudart ${NVINFER} ${NVONNXPARSER})
        set_target_properties(${name} PROPERTIES BUILD_RPATH "${TRT_DIR}/lib")
    endforeach()
else()
    message(STATUS "未找到 TensorRT 或 CUDA（TRT_DIR=\"${TRT_DIR}\"）→ 跳过 apps/trt，只构建 ONNX Runtime 部分")
endif()
