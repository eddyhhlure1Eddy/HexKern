#ifndef HF_HOV1_FORMAT_H
#define HF_HOV1_FORMAT_H

#include <cstdint>

namespace hf {
namespace hov1 {

constexpr uint32_t kMagic   = 0x31564F48u;
constexpr uint32_t kVersion = 1u;

struct __attribute__((packed, aligned(8))) Header {
    uint32_t magic;
    uint32_t version;
    uint32_t weight_fmt;
    uint32_t block_id;
    uint32_t mat_slot;
    uint32_t N;
    uint32_t K;
    uint32_t group_size;
    uint32_t payload_bytes;
    uint32_t scale_bytes;
    uint32_t wsum_bytes;
    uint32_t lut_bytes;
    uint32_t fold_bytes;
    uint32_t reserved[3];
};
static_assert(sizeof(Header) == 64u, "HOV1 Header must be 64 bytes");

}
}

#endif
