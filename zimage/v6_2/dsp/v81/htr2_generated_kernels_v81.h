#ifndef HTR2_GENERATED_KERNELS_V81_H
#define HTR2_GENERATED_KERNELS_V81_H

#include "htr2_kernels_u1_u2_v81.h"
#include "htr2_kernels_u3_u4_u5_v81.h"

#ifndef HTR2_CODEGEN_META_T_DEFINED
#define HTR2_CODEGEN_META_T_DEFINED 1
typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t arch;
    uint32_t nhvx;
    uint32_t ndma;
    uint32_t os_reserve;
    uint32_t dma_chunk_kb;
    uint32_t units_mask;
    uint32_t shapes_mask;
} htr2_codegen_meta_t;
#endif

static const htr2_codegen_meta_t g_htr2_codegen_meta_v81
    __attribute__((used, section(".hf_htr2_meta"))) = {
    0x32525448u, 81u, 8u, 2u, 0u, 128u, 0x7Eu, 0x0Fu
};

static int htr2_try_dispatch(hf_env_t *env, const hf_op_desc_t *op,
                             uint32_t block_id, uint32_t *feat_used_out) {
    (void)block_id;
    if (!env || !op) return HTR2_DISPATCH_MISS;
    const uint32_t unit = htr2_decode_unit_hint(op);
    const uint32_t M    = op->m;

    if (op->op_id == HF_OP_V6X_W2_POSTNORM_FUSED &&
        ((op->flags & HF_FLAG_HTR2_PROTO_B_FUSED) != 0u ||
         unit == HTR2_UNIT_U2_PROTO_B_DUALSCALE)) {
        int rc;
        if (M == 1536u)      rc = htr2_kern_v81_u2_protob_5op_m1536(env, op);
        else if (M == 3104u) rc = htr2_kern_v81_u2_protob_5op_m3104(env, op);
        else if (M == 4128u) rc = htr2_kern_v81_u2_protob_5op_m4128(env, op);
        else                 rc = htr2_kern_v81_u2_protob_5op_general(env, op);
        if (rc != HTR2_DISPATCH_MISS) {
            if (feat_used_out) {
                *feat_used_out = HF_FEAT_HTR2_DISPATCH | HF_FEAT_HTR2_PROTO_B_5OP |
                                 HF_FEAT_HMX_INT8 | HF_FEAT_HMX_FP16 |
                                 HF_FEAT_OP20_INLINE_SPNORM_HOT;
            }
            return rc;
        }
    }

    if (unit == HTR2_UNIT_U3_VLUT4_2L_FREE128 &&
        op->weight_fmt == HF_FMT_VLUT4_TWO_LEVEL) {
        int rc = htr2_kern_v81_u3_vlut4_2l_free128(env, op);
        if (rc != HTR2_DISPATCH_MISS) {
            if (feat_used_out) {
                *feat_used_out = HF_FEAT_HTR2_DISPATCH | HF_FEAT_HTR2_VLUT4_2L_V6X |
                                 HF_FEAT_HVX_VLUT32_2LVL | HF_FEAT_HMX_INT8;
            }
            return rc;
        }
    }

    if (unit == HTR2_UNIT_U4_HMX_INT4_2X &&
        op->weight_fmt == HF_FMT_INT4_2X_HMX) {
        int rc = htr2_kern_v81_u4_int4_2x_dualrate(env, op);
        if (rc != HTR2_DISPATCH_MISS) {
            if (feat_used_out) {
                *feat_used_out = HF_FEAT_HTR2_DISPATCH | HF_FEAT_HTR2_INT4_2X_V6X |
                                 HF_FEAT_HMX_INT4_2X;
            }
            return rc;
        }
    }

    if (unit == HTR2_UNIT_U5_VTCM_FFN_CASCADE &&
        op->op_id == HF_OP_FFN_FP8_CASCADE) {
        int rc = htr2_kern_v81_u5_vtcm_ffn_cascade(env, op);
        if (rc != HTR2_DISPATCH_MISS) {
            if (feat_used_out) {
                *feat_used_out = HF_FEAT_HTR2_DISPATCH | HF_FEAT_HTR2_VTCM_FFN_CASC |
                                 HF_FEAT_HMX_FP8_IN | HF_FEAT_HMX_FP8_OUT_V81 |
                                 HF_FEAT_HVX_V81_F8_ENC;
            }
            return rc;
        }
    }

    if (unit == HTR2_UNIT_U1_HMX_I8_2BANK && hf_op_is_v6x(op->op_id)) {
        int rc;
        if (M == 1536u)      rc = htr2_kern_v81_u1_hmx_i8_2bank_m1536(env, op);
        else if (M == 3104u) rc = htr2_kern_v81_u1_hmx_i8_2bank_m3104(env, op);
        else if (M == 4128u) rc = htr2_kern_v81_u1_hmx_i8_2bank_m4128(env, op);
        else                 rc = htr2_kern_v81_u1_hmx_i8_2bank_general(env, op);
        if (rc != HTR2_DISPATCH_MISS) {
            if (feat_used_out) {
                *feat_used_out = HF_FEAT_HTR2_DISPATCH | HF_FEAT_V6X_MEGATILE |
                                 HF_FEAT_V6X_HMX_HW_BIAS | HF_FEAT_HMX_INT8;
            }
            return rc;
        }
    }

    return HTR2_DISPATCH_MISS;
}

#endif
