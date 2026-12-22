#include <opencv2/opencv.hpp>
#include <stdio.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <npp.h>
#include <cuda_runtime.h>

// Error checks: throw std::runtime_error with file:line so main() can report and exit non-zero.
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t cudaStatus_ = (call);                                       \
        if (cudaStatus_ != cudaSuccess) {                                       \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + \
                ":" + std::to_string(__LINE__) + ": " +                         \
                cudaGetErrorString(cudaStatus_));                               \
        }                                                                       \
    } while (0)

// NPP: negative status values are errors; positive values are warnings and are ignored.
#define NPP_CHECK(call)                                                         \
    do {                                                                        \
        NppStatus nppStatus_ = (call);                                          \
        if (nppStatus_ < NPP_SUCCESS) {                                         \
            throw std::runtime_error(std::string("NPP error at ") + __FILE__ +  \
                ":" + std::to_string(__LINE__) + ": status " +                  \
                std::to_string(static_cast<int>(nppStatus_)));                  \
        }                                                                       \
    } while (0)

struct DeviceBuffer {
    Npp32f* ptr = nullptr;
    size_t pitch = 0;

    DeviceBuffer(size_t rowBytes, int rows) {
        CUDA_CHECK(cudaMallocPitch(&ptr, &pitch, rowBytes, rows));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        cudaFree(ptr);
    }
};
