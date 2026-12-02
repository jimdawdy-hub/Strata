#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>

static bool check(cudaError_t error, const char* call) {
    if (error == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(error));
    return false;
}
#define CUDA(call) do { if (!check((call), #call)) return 1; } while (0)

__global__ void write_peer(unsigned* dst, const unsigned* src, size_t words) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += blockDim.x * gridDim.x)
        dst[i] = src[i];
}

int main() {
    constexpr int devices[2] = {2, 3};
    constexpr size_t words = 65536, bytes = words * sizeof(unsigned);
    unsigned* data[2] = {};
    std::vector<unsigned> expected(words), actual(words);
    for (size_t i = 0; i < words; ++i) expected[i] = unsigned(i * 2654435761u) ^ 0x739ba251u;
    for (int dir = 0; dir < 2; ++dir) {
        int capable = 0;
        CUDA(cudaDeviceCanAccessPeer(&capable, devices[dir], devices[1-dir]));
        std::printf("CUDA%d -> CUDA%d reported_peer_access=%d\n", devices[dir], devices[1-dir], capable);
        if (!capable) return 2;
        CUDA(cudaSetDevice(devices[dir]));
        auto enabled = cudaDeviceEnablePeerAccess(devices[1-dir], 0);
        if (enabled == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else CUDA(enabled);
        CUDA(cudaMalloc((void**)&data[dir], bytes));
    }
    bool correct = true;
    for (int dir = 0; dir < 2 && correct; ++dir) {
        const int from = dir, to = 1-dir;
        CUDA(cudaSetDevice(devices[from]));
        CUDA(cudaMemcpy(data[from], expected.data(), bytes, cudaMemcpyHostToDevice));
        CUDA(cudaSetDevice(devices[to]));
        CUDA(cudaMemset(data[to], 0, bytes));
        CUDA(cudaDeviceSynchronize());
        CUDA(cudaMemcpyPeer(data[to], devices[to], data[from], devices[from], bytes));
        CUDA(cudaMemcpy(actual.data(), data[to], bytes, cudaMemcpyDeviceToHost));
        correct = std::memcmp(expected.data(), actual.data(), bytes) == 0;
        std::printf("CUDA%d -> CUDA%d peer_copy_exact=%s (%zu bytes)\n", devices[from], devices[to], correct ? "true" : "false", bytes);
        if (!correct) break;
        CUDA(cudaMemset(data[to], 0, bytes));
        CUDA(cudaDeviceSynchronize());
        CUDA(cudaSetDevice(devices[from]));
        write_peer<<<256, 256>>>(data[to], data[from], words);
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
        CUDA(cudaSetDevice(devices[to]));
        CUDA(cudaMemcpy(actual.data(), data[to], bytes, cudaMemcpyDeviceToHost));
        correct = std::memcmp(expected.data(), actual.data(), bytes) == 0;
        std::printf("CUDA%d -> CUDA%d kernel_peer_write_exact=%s\n", devices[from], devices[to], correct ? "true" : "false");
    }
    for (int k = 0; k < 2; ++k) {
        CUDA(cudaSetDevice(devices[k]));
        CUDA(cudaFree(data[k]));
    }
    return correct ? 0 : 3;
}
