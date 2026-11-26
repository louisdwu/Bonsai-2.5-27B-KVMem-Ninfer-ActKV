#pragma once

// Minimal no-op NVTX3 stub for CPU-only host regression builds (tests/host).
// Real CUDA/engine builds use CUDA::nvtx3 from the CUDA Toolkit.

#include <cstddef>
#include <cstdint>

#define NVTX_VERSION 3
#define NVTX_EVENT_ATTRIB_STRUCT_SIZE (static_cast<std::uint16_t>(sizeof(nvtxEventAttributes_t)))
#define NVTX_COLOR_ARGB 1
#define NVTX_PAYLOAD_TYPE_UNSIGNED_INT64 1
#define NVTX_MESSAGE_TYPE_REGISTERED 3

using nvtxDomainHandle_t = void*;
using nvtxStringHandle_t = void*;
using nvtxRangeId_t      = std::uint64_t;

struct nvtxEventAttributes_t {
    std::uint16_t version     = 0;
    std::uint16_t size        = 0;
    std::uint32_t category    = 0;
    std::int32_t colorType    = 0;
    std::uint32_t color       = 0;
    std::int32_t payloadType  = 0;
    std::int32_t reserved0    = 0;
    union {
        std::uint64_t ullValue;
    } payload{};
    std::int32_t messageType = 0;
    union {
        nvtxStringHandle_t registered;
    } message{};
};

inline nvtxDomainHandle_t nvtxDomainCreateA(const char*) noexcept { return nullptr; }
inline void nvtxDomainNameCategoryA(nvtxDomainHandle_t, std::uint32_t, const char*) noexcept {}
inline nvtxStringHandle_t nvtxDomainRegisterStringA(nvtxDomainHandle_t, const char*) noexcept {
    return nullptr;
}
inline int nvtxDomainRangePushEx(nvtxDomainHandle_t, const nvtxEventAttributes_t*) noexcept {
    return 0;
}
inline int nvtxDomainRangePop(nvtxDomainHandle_t) noexcept { return 0; }
inline nvtxRangeId_t nvtxDomainRangeStartEx(nvtxDomainHandle_t,
                                            const nvtxEventAttributes_t*) noexcept {
    return 0;
}
inline void nvtxDomainRangeEnd(nvtxDomainHandle_t, nvtxRangeId_t) noexcept {}
inline int nvtxRangePushA(const char*) noexcept { return 0; }
inline int nvtxRangePop() noexcept { return 0; }
