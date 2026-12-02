#include "strata/core/peer_handoff.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <algorithm>
#include <chrono>
#include <vector>

static void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}

int main(int argc, char** argv) {
    require(argc == 4, "usage: strata-peer-handoff-check WRITER READER host|peer (CUDA ordinals)");
    const int writer = std::atoi(argv[1]), reader = std::atoi(argv[2]);
    int before = -1, after = -1;
    require(cudaGetDevice(&before) == cudaSuccess, "get device");
    strata::core::PeerHandoff buffer;
    std::string reason;
    require(!buffer.open(writer, writer, 262144, reason) && buffer.data() == nullptr, "same-device fallback");
    require(!buffer.open(writer, reader, 15, reason) && buffer.data() == nullptr, "unaligned-size fallback");
    const bool opened = buffer.open(writer, reader, 262144, reason);
    require(cudaGetDevice(&after) == cudaSuccess && before == after, "current device was not restored");
    if (!opened) {
        require(buffer.data() == nullptr && !reason.empty(), "unsupported pair must explain fallback");
        std::printf("CUDA%d -> CUDA%d: host fallback: %s\n", writer, reader, reason.c_str());
        return 2;
    }
    const bool host_route = std::strcmp(argv[3], "host") == 0;
    require(host_route || std::strcmp(argv[3], "peer") == 0, "route must be host or peer");
    float *host = nullptr, *payload = buffer.data();
    if (host_route) {
        require(cudaHostAlloc((void**)&host, 262144, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess, "host payload");
        require(cudaHostGetDevicePointer((void**)&payload, host, 0) == cudaSuccess, "mapped pointer");
        std::memset(host, 0, 262144);
    }
    constexpr size_t words = 65536;
    std::vector<float> expected(words), actual(words);
    float *source = nullptr, *local = nullptr;
    cudaStream_t stream[2] = {};
    cudaGraph_t graph[2] = {};
    cudaGraphExec_t executable[2] = {};
    {
        strata::core::OnDevice on(writer);
        require(cudaMalloc((void**) &source, words * sizeof(float)) == cudaSuccess, "allocate source");
        require(cudaStreamCreate(&stream[0]) == cudaSuccess, "writer stream");
        require(cudaStreamBeginCapture(stream[0], cudaStreamCaptureModeThreadLocal) == cudaSuccess, "capture writer");
        strata::kernels::copy_from_mapped(payload, source, words, stream[0]);
        require(cudaStreamEndCapture(stream[0], &graph[0]) == cudaSuccess, "end writer capture");
        require(cudaGraphInstantiateWithFlags(&executable[0], graph[0], 0) == cudaSuccess, "instantiate writer");
    }
    {
        strata::core::OnDevice on(reader);
        require(cudaMalloc((void**) &local, words * sizeof(float)) == cudaSuccess, "allocate receiver local");
        require(cudaStreamCreate(&stream[1]) == cudaSuccess, "reader stream");
        require(cudaStreamBeginCapture(stream[1], cudaStreamCaptureModeThreadLocal) == cudaSuccess, "capture reader");
        strata::kernels::copy_from_mapped(local, payload, words, stream[1]);
        require(cudaStreamEndCapture(stream[1], &graph[1]) == cudaSuccess, "end reader capture");
        require(cudaGraphInstantiateWithFlags(&executable[1], graph[1], 0) == cudaSuccess, "instantiate reader");
        require(cudaGraphLaunch(executable[1], stream[1]) == cudaSuccess, "prime reader cache");
        require(cudaStreamSynchronize(stream[1]) == cudaSuccess, "prime sync");
    }
    for (int round = 0; round < 16; ++round) {
        for (size_t i = 0; i < words; ++i) expected[i] = float((i * 31 + round * 997) % 65521);
        {
            strata::core::OnDevice on(writer);
            require(cudaMemcpy(source, expected.data(), words * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "upload source");
            require(cudaGraphLaunch(executable[0], stream[0]) == cudaSuccess, "writer graph");
            require(cudaStreamSynchronize(stream[0]) == cudaSuccess, "writer sync");
        }
        {
            strata::core::OnDevice on(reader);
            require(cudaGraphLaunch(executable[1], stream[1]) == cudaSuccess, "reader graph");
            require(cudaStreamSynchronize(stream[1]) == cudaSuccess, "reader sync");
            require(cudaMemcpy(actual.data(), local, words * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "download receiver");
        }
        require(std::memcmp(actual.data(), expected.data(), words * sizeof(float)) == 0, "captured peer payload mismatch");
    }
    std::vector<double> timings;
    for (int batch = 0; batch < 7; ++batch) {
        const auto start = std::chrono::steady_clock::now();
        for (int repeat = 0; repeat < 200; ++repeat) {
            {
                strata::core::OnDevice on(writer);
                require(cudaGraphLaunch(executable[0], stream[0]) == cudaSuccess, "timed writer");
                require(cudaStreamSynchronize(stream[0]) == cudaSuccess, "timed writer sync");
            }
            {
                strata::core::OnDevice on(reader);
                require(cudaGraphLaunch(executable[1], stream[1]) == cudaSuccess, "timed reader");
                require(cudaStreamSynchronize(stream[1]) == cudaSuccess, "timed reader sync");
            }
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count()/200;
        if (batch > 0) timings.push_back(us);
    }
    {
        strata::core::OnDevice on(reader);
        require(cudaMemcpy(actual.data(), local, words * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "timed result");
    }
    require(std::memcmp(actual.data(), expected.data(), words * sizeof(float)) == 0, "timed payload mismatch");
    std::sort(timings.begin(),timings.end());
    std::printf("RESULT {\"writer\":%d,\"reader\":%d,\"route\":\"%s\",\"bytes\":262144,\"handoffs_per_batch\":200,\"measured_batches\":6,\"median_us\":%.6f,\"min_us\":%.6f,\"max_us\":%.6f,\"correct\":true}\n",
                writer,reader,host_route?"host":"peer",(timings[2]+timings[3])/2,timings.front(),timings.back());
    for (int side = 0; side < 2; ++side) {
        strata::core::OnDevice on(side == 0 ? writer : reader);
        require(cudaGraphExecDestroy(executable[side]) == cudaSuccess, "destroy executable");
        require(cudaGraphDestroy(graph[side]) == cudaSuccess, "destroy graph");
        require(cudaStreamDestroy(stream[side]) == cudaSuccess, "destroy stream");
        require(cudaFree(side == 0 ? source : local) == cudaSuccess, "free local buffer");
    }
    if (host != nullptr) require(cudaFreeHost(host) == cudaSuccess, "free host payload");
    require(!buffer.open(writer, reader, std::numeric_limits<size_t>::max() & ~size_t(15), reason), "oversized allocation must fall back");
    require(buffer.data() == nullptr && !reason.empty(), "allocation fallback must release the previous payload");
    require(cudaGetDevice(&after) == cudaSuccess && before == after, "allocation fallback changed the current device");
    std::printf("CUDA%d -> CUDA%d: captured receiver-VRAM hand-off passed 16 rounds of %zu words\n", writer, reader, words);
    return 0;
}
