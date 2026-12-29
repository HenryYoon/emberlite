#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <string>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%d)\n",             \
                         __FILE__, __LINE__, cudaGetErrorString(err__),        \
                         static_cast<int>(err__));                             \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace emberlite {

struct GpuInfo {
    std::string name;
    int major = 0;
    int minor = 0;
    int sm_count = 0;
    int l2_cache_bytes = 0;
    size_t total_vram_bytes = 0;
    int mem_clock_khz = 0;
    int mem_bus_width_bits = 0;
    double peak_bw_gbps = 0.0;
};

inline GpuInfo query_gpu_info(int device = 0) {
    GpuInfo info;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    info.name = prop.name;
    info.major = prop.major;
    info.minor = prop.minor;
    info.sm_count = prop.multiProcessorCount;
    info.l2_cache_bytes = prop.l2CacheSize;
    info.total_vram_bytes = prop.totalGlobalMem;

    // Query via cudaDeviceGetAttribute because memoryClockRate/memoryBusWidth
    // were deprecated/removed from cudaDeviceProp in newer CUDA toolkits.
    CUDA_CHECK(cudaDeviceGetAttribute(&info.mem_clock_khz,
                                      cudaDevAttrMemoryClockRate, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&info.mem_bus_width_bits,
                                      cudaDevAttrGlobalMemoryBusWidth, device));

    // DDR effective transfer rate: 2 * memoryClockHz * (busWidthBits / 8)
    info.peak_bw_gbps = 2.0 * (static_cast<double>(info.mem_clock_khz) * 1.0e3) *
                        (static_cast<double>(info.mem_bus_width_bits) / 8.0) /
                        1.0e9;
    return info;
}

}  // namespace emberlite
