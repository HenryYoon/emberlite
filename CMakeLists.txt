cmake_minimum_required(VERSION 3.22)

# Target Ampere RTX 3060 (compute capability 8.6 / sm_86)
# Must be set before project() so CMake does not default to sm_52.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

project(emberlite LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(emberlite_core STATIC
    src/gguf.cpp
    src/kernels/gemv_q4_0.cu
    src/kernels/ops.cu
    src/model.cu
)

target_include_directories(emberlite_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(emberlite_core PUBLIC CUDA::cudart)

target_compile_options(emberlite_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
)

add_executable(emberlite_bench
    src/bench_kernels.cu
)
target_link_libraries(emberlite_bench PRIVATE emberlite_core)
target_compile_options(emberlite_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
)

add_executable(emberlite_inspect
    src/inspect_gguf.cpp
)
target_link_libraries(emberlite_inspect PRIVATE emberlite_core)
target_compile_options(emberlite_inspect PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

add_executable(emberlite_test_ops
    src/test_ops.cu
)
target_link_libraries(emberlite_test_ops PRIVATE emberlite_core)
target_compile_options(emberlite_test_ops PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
)

add_executable(emberlite_run
    src/emberlite_run.cpp
)
target_link_libraries(emberlite_run PRIVATE emberlite_core)
target_compile_options(emberlite_run PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)
