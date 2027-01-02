#ifndef HF_V6X_STREAM_ENTRY_H
#define HF_V6X_STREAM_ENTRY_H

static void hf_stream_after_op(const hf_op_desc_t *d, int rc) {
    const bool v6x = hf_op_is_v6x(d->op_id);
    if (!v6x) {
        mt_s_region_drop(d->va_a, d->size_a);
        mt_s_region_drop(d->va_b, d->size_b);
        mt_s_region_drop(d->va_scale3, d->size_scale3);
        mt_s_region_drop(d->va_fold, d->size_fold);
        mt_s_region_drop(d->va_fold2, d->size_fold2);
    }
    if (!v6x || d->op_id == HF_OP_V6X_QKV_FUSED) mt_s_region_drop(d->va_b3, d->size_b3);
    mt_s_region_drop(d->va_b2, d->size_b2);
    mt_s_region_drop(d->va_scale2, d->size_scale2);
    mt_s_region_drop(d->va_c, d->size_c);
    mt_s_region_drop(hf_desc_get_aux_va0(d), hf_desc_get_aux_sz0(d));
    mt_s_region_drop(hf_desc_get_aux_va1(d), hf_desc_get_aux_sz1(d));
    mt_s_region_commit(rc == 0);
}

static int hf_stream_out_dual(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (d->op_id != HF_OP_V6X_OUT_RES_FUSED || d->weight_fmt != HF_FMT_HWDEC_DUALU8_CVT2X1) return MT_V6X_RC_PASS;
    const int rc = hf_op_v6x_dispatch(env, d, st);
    if (rc != 0) return rc;
    uint32_t tile = 0u, r0, rows;
    while ((rows = mt_s_next_again(d->m, &tile, &r0)) != 0u) {
        hf_op_desc_t p = *d;
        hf_op_stats_t q;
        memset(&q, 0, sizeof(q));
        p.m = rows;
        p.va_a  += (uint64_t)r0 * d->k * 2u; p.size_a  = rows * d->k * 2u;
        p.va_b3 += (uint64_t)r0 * d->n * 2u; p.size_b3 = rows * d->n * 2u;
        p.va_c  += (uint64_t)r0 * d->n * 2u; p.size_c  = rows * d->n * 2u;
        const int r = hf_plugin_dispatch_chain(env, &p, &q);
        if (r != 0) return (r == HTR2_DISPATCH_MISS) ? -240 : r;
    }
    return 0;
}

#endif
