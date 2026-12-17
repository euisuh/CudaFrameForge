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

// Owns one device allocation. The destructor frees it if a check above threw
// before release(), so an error mid-frame does not leak GPU memory.
struct DeviceBuffer {
    Npp32f* ptr = nullptr;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        if (ptr) cudaFree(ptr);  // destructor cannot throw; release() reports errors
    }

    // Checked free on the normal path.
    void release() {
        Npp32f* p = ptr;
        ptr = nullptr;
        CUDA_CHECK(cudaFree(p));
    }
};
