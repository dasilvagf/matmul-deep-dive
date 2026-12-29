cmake_minimum_required(VERSION 3.24)

# Target GPU: 75 = Turing (RTX 2070). Override for cloud runs, e.g. -DCMAKE_CUDA_ARCHITECTURES=90
# Must be set before project(), otherwise CMake picks the compiler's default.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA architectures to build for")
endif()

project(matmul_deep_dive LANGUAGES CXX CUDA)

add_executable(matmul_cuda
    src/cuda/main.cu
    src/cuda/kernels/alu_mul.cu
    src/cuda/kernels/tensor_mul.cu
    src/cuda/kernels/strassen_mul.cu
)

target_compile_features(matmul_cuda PRIVATE cxx_std_20 cuda_std_20)

# Headers are included relative to include/, e.g. "cuda/kernels.cuh"
target_include_directories(matmul_cuda PRIVATE include)

target_compile_options(matmul_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>        # map SASS back to source lines in Nsight Compute
    $<$<COMPILE_LANGUAGE:CUDA>:--resource-usage> # print registers, spills and shared memory per kernel
)
