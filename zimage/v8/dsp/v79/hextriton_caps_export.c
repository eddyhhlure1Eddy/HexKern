#include <string.h>
#include "hextriton_gen_policy.h"

__attribute__((section(".hf_htr_meta"), aligned(8), used, visibility("default")))
const hf_htr_capabilities_t hf_htr_metadata = {
    .magic             = HTR_META_MAGIC,
    .abi_ver           = HTR_ABI_VERSION,
    .capabilities_mask = HTR_CAPABILITIES_MASK,
    .arch              = (uint64_t)HTR_TARGET_ARCH,
    .struct_size       = (uint32_t)sizeof(hf_htr_capabilities_t),
    .nhvx              = HTR_NHVX,
    .ndma              = HTR_NDMA,
    .os_reserve        = HTR_OS_RESERVE,
    .dma_chunk_kb      = HTR_DMA_CHUNK_KB,
    .op20_bm           = HTR_OP20_BM,
    .op20_bn           = HTR_OP20_BN,
    .op23_bm           = HTR_OP23_BM,
    .op23_bn           = HTR_OP23_BN,
    .bk                = HTR_OP23_BK,
    .db_a              = HTR_OP23_DB_A,
    .db_b              = HTR_OP23_DB_B,
    .mid_mode_id       = HTR_OP23_MID_MODE,
    .vmm_in_vtcm       = HTR_OP23_VMM_IN_VTCM,
    .prepack_v         = HTR_ATTN_PREPACK_V,
    .flags_packed      = HTR_META_FLAGS_PACKED,
    .tag               = HTR_BUILD_TAG,
    .config_hash       = HTR_CONFIG_HASH_STR,
    .pad               = { 0u, 0u, 0u, 0u, 0u, 0u, 0u }
};

static const htr_graph_policy_t g_htr_graph_table[] = {
    { 20u, 4128u, 3840u, 10240u, 13u, 4u, 32u, 0x06u },
    { 20u, 4128u, 3840u, 10240u, 13u, 4u, 32u, 0x02u },
    { 23u, 4128u, 10240u, 3840u, 13u, 4u, 32u, 0x02u }
};

__attribute__((visibility("default"), used, noinline))
int hf_htr_get_capabilities(hf_htr_capabilities_t *out) {
    if (!out) return -1;
    memcpy(out, &hf_htr_metadata, sizeof(hf_htr_capabilities_t));
    return 0;
}

__attribute__((visibility("default"), used, noinline))
const char *hf_htr_get_config_hash(void) {
    return hf_htr_metadata.config_hash;
}

__attribute__((visibility("default"), used, noinline))
uint32_t hf_htr_get_graph_count(void) {
    return (uint32_t)(sizeof(g_htr_graph_table) / sizeof(g_htr_graph_table[0]));
}

__attribute__((visibility("default"), used, noinline))
const htr_graph_policy_t *hf_htr_get_graph_table(void) {
    return g_htr_graph_table;
}
