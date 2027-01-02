#ifndef HF_TCP_TRANSPORT_V5P2_H
#define HF_TCP_TRANSPORT_V5P2_H
#ifndef HF_TCP_TRANSPORT_V5P1_H
#  define HF_TCP_TRANSPORT_V5P1_H
#endif
#ifndef HF_TCP_TRANSPORT_V5_H
#  define HF_TCP_TRANSPORT_V5_H
#endif
#ifndef HF_TCP_TRANSPORT_V4_H
#  define HF_TCP_TRANSPORT_V4_H
#endif
#include "hf_wire_v5.h"
#include "hf_wire_fast_codec.h"
#include "hf_cluster_spec_v5p5.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>
#if defined(__ARM_NEON) || defined(__aarch64__)
#  include <arm_neon.h>
#endif
#if !defined(_WIN32)
#  include <arpa/inet.h>
#  include <fcntl.h>
#  include <net/if.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <poll.h>
#  include <signal.h>
#  include <sys/mman.h>
#  include <sys/socket.h>
#  include <sys/time.h>
#  include <sys/uio.h>
#  include <unistd.h>
#endif
#if defined(__ANDROID__) || defined(__GLIBC__)
#  include <malloc.h>
#endif

namespace hf {

class FastCodecPoolV5p3 {
public:
    static constexpr uint32_t kDefaultThreads = 0u;
    explicit FastCodecPoolV5p3(uint32_t max_threads = kDefaultThreads) { (void)max_threads; }
    ~FastCodecPoolV5p3() {}
    FastCodecPoolV5p3(const FastCodecPoolV5p3 &) = delete;
    FastCodecPoolV5p3 &operator=(const FastCodecPoolV5p3 &) = delete;
    static FastCodecPoolV5p3 &rx_pool() { std::abort(); }
    static FastCodecPoolV5p3 &tx_pool() { std::abort(); }
    uint32_t num_threads() const { return {}; }
    template <typename Fn> void parallel_run(uint32_t ntasks, Fn &&fn) { (void)ntasks; (void)fn; }
};
class WireHotBufferPool {
public:
    static constexpr int32_t kInvalidSlot = -1;
    class Lease {
public:
        Lease() = default;
        Lease(WireHotBufferPool *pool, int32_t slot, uint8_t *ptr, size_t cap) noexcept { (void)pool; (void)slot; (void)ptr; (void)cap; }
        ~Lease() {}
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        Lease(Lease &&o) noexcept { (void)o; }
        Lease &operator=(Lease &&o) noexcept { (void)o; std::abort(); }
        void release() noexcept {}
        bool valid() const noexcept { return false; }
        uint8_t *data() noexcept { return nullptr; }
        const uint8_t *data() const noexcept { return nullptr; }
        float *data_f32() noexcept { return nullptr; }
        const float *data_f32() const noexcept { return nullptr; }
        size_t capacity() const noexcept { return {}; }
        int32_t slot_index() const noexcept { return -1; }
    };
    WireHotBufferPool() {}
    ~WireHotBufferPool() {}
    WireHotBufferPool(const WireHotBufferPool &) = delete;
    WireHotBufferPool &operator=(const WireHotBufferPool &) = delete;
    static WireHotBufferPool &global() { std::abort(); }
    Lease acquire(size_t min_bytes) { (void)min_bytes; return {}; }
    uint64_t alloc_hits() const noexcept { return {}; }
    uint64_t alloc_misses() const noexcept { return {}; }
    uint32_t peak_in_use() const noexcept { return {}; }
    uint32_t active_leases() const noexcept { return {}; }
    size_t prefaulted_bytes() const noexcept { return {}; }
    uint32_t slot_count() const noexcept { return {}; }
    void reset_stats() noexcept {}
};
struct TcpPeerEndpoint {
    std::string host;
    uint16_t port = 0u;
    bool valid() const { return false; }
};
struct __attribute__((packed, aligned(8))) StepMetaWire {
    uint32_t step_idx = 0u;
    uint32_t n_txt_raw = 32u;
    uint32_t n_txt_pad = 32u;
    uint32_t n_img = 4096u;
    uint32_t n_img_pad_extra = 0u;
    uint32_t h_lat = 128u;
    uint32_t w_lat = 128u;
    uint32_t wire_enc = static_cast<uint32_t>(HF_WIRE_ENC_FP16_OUTLIER_F32);
    double sigma = 0.0;
    float t_emb[256] = {};
};
struct __attribute__((packed, aligned(8))) JobSpecWire {
    uint32_t job_id = 0u;
    uint32_t batch_size = 1u;
    uint32_t steps = 5u;
    uint32_t w_lat = 128u;
    uint32_t h_lat = 128u;
    uint32_t n_txt_raw = 32u;
    uint32_t syn_dim = 64u;
    uint32_t seed = 2036858u;
    uint16_t step0_enc = static_cast<uint16_t>(HF_WIRE_ENC_FP16_OUTLIER_F32);
    uint16_t step14_enc = static_cast<uint16_t>(HF_WIRE_ENC_CHRMS_Q8);
    uint16_t micro_strips = 8u;
    uint16_t flags = 58u;
    float delay_blk_ms = 0.0f;
    float delay_vae_ms = 0.0f;
    float delay_wire_ms = 0.0f;
    uint32_t reserved = 0u;
    uint16_t queue_batches = 1u;
    uint16_t in_flight_window = 0u;
    float delay_te_ms = 0.0f;
    float delay_embed_ms = 0.0f;
    float wire_codec_delay_ms = 0.0f;
};
static constexpr uint16_t kJobFlagSkipVae = 1u << 0;
static constexpr uint16_t kJobFlagGpuAsyncVae = 1u << 1;
static constexpr uint16_t kJobFlagPipelinedCodec = 1u << 3;
static constexpr uint16_t kJobFlagAsyncEmbedPrep = 1u << 4;
static constexpr uint16_t kJobFlagAsyncTePrefetch = 1u << 5;
static constexpr uint16_t kJobFlagResAwareDelay = 1u << 6;
static constexpr uint16_t kJobFlagNoFileDump = 1u << 8;
struct __attribute__((packed, aligned(8))) TeRespWireHdr {
    uint32_t seq_len = 0u;
    uint32_t hidden = 2560u;
    uint32_t cache_hit = 0u;
    uint32_t ok = 0u;
    double encode_ms = 0.0;
};
struct __attribute__((packed, aligned(8))) RankTelemetryWire {
    uint32_t job_id = 0u;
    uint32_t rank = 0u;
    uint32_t blocks_executed = 0u;
    uint32_t nan_count = 0u;
    uint32_t crc_errors = 0u;
    uint32_t frames_sent = 0u;
    uint32_t frames_recv = 0u;
    uint32_t effective_rail0_pct = 100u;
    uint64_t bytes_rail0 = 0u;
    uint64_t bytes_rail1 = 0u;
    uint64_t cdsp_va_bytes = 0u;
    double weights_load_ms = 0.0;
    double mesh_init_ms = 0.0;
    double dit_compute_ms = 0.0;
    double dit_wall_ms = 0.0;
    double tcp_send_ms = 0.0;
    double tcp_recv_ms = 0.0;
    double vae_wall_ms = 0.0;
    double total_req_wall_ms = 0.0;
    double wire_encode_ms = 0.0;
    double wire_decode_ms = 0.0;
    uint32_t rail1_relayed_mask = 0u;
    uint32_t hub_rank = 0u;
    double wait_rx_bubble_ms = 0.0;
    double wait_tx_bubble_ms = 0.0;
    double ring_closure_bubble_ms = 0.0;
    double ramp_up_bubble_ms = 0.0;
    double ramp_down_bubble_ms = 0.0;
    double codec_overlap_saved_ms = 0.0;
    double embed_overlap_saved_ms = 0.0;
    double te_overlap_saved_ms = 0.0;
    uint32_t chained_calls = 0u;
    uint32_t chained_blocks = 0u;
    uint32_t chained_fastrpc_calls = 0u;
    uint32_t chained_ops_dispatched = 0u;
};
struct EncodedWirePacket {
    uint16_t dst_rank = 0u;
    HfWireMsgType msg_type = HF_WIRE_MSG_ACT_STRIP;
    HfWireEncoding actual_enc = HF_WIRE_ENC_FP32_EXACT;
    uint32_t step_idx = 0u;
    uint32_t image_id = 0u;
    uint32_t block_id = 0u;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    double encode_ms = 0.0;
    bool crc_precomputed = false;
    uint32_t payload_crc32c = 0u;
    uint64_t payload_fnv1a64 = 0u;
    std::vector<uint8_t> payload;
    EncodedWirePacket() = default;
    EncodedWirePacket(EncodedWirePacket &&) noexcept = default;
    EncodedWirePacket &operator=(EncodedWirePacket &&) noexcept = default;
    EncodedWirePacket(const EncodedWirePacket &) = delete;
    EncodedWirePacket &operator=(const EncodedWirePacket &) = delete;
};
struct TcpTimingStats {
    double send_ms = 0.0;
    double recv_ms = 0.0;
    double encode_ms = 0.0;
    double decode_ms = 0.0;
    uint64_t bytes_rail0_tx = 0u;
    uint64_t bytes_rail1_tx = 0u;
    uint32_t dual_rail_active = 0u;
    uint32_t rail1_peer_mask = 0u;
    uint32_t rail1_relayed_mask = 0u;
    uint32_t world_size = 4u;
    uint32_t hub_rank = 0u;
    int32_t hub_rank2 = -1;
    uint32_t current_rail0_pct = 100u;
    uint64_t rail1_failover_count = 0u;
    uint64_t rail1_failover_bytes = 0u;
    uint64_t rail1_drops_detected = 0u;
    double eff_tx_bw_mbs = 0.0;
    uint64_t prio_frames_sent = 0u;
    uint64_t prio_frames_recv = 0u;
    uint32_t oneshot_b12x_active = 0u;
    uint32_t oneshot_hot_spin_iters = 0u;
    uint64_t oneshot_gn32_udp_rounds = 0u;
    uint64_t latent_dual_rail_frames = 0u;
    uint32_t rail0_buf_promoted_16m = 0u;
    uint32_t tri_rail_active = 0u;
    uint32_t rail2_peer_mask = 0u;
    uint64_t bytes_rail2_tx = 0u;
    uint64_t bytes_rail2_rx = 0u;
    uint64_t rail2_drops_detected = 0u;
    uint64_t rail1_reconnect_attempts = 0u;
    uint64_t rail1_reconnect_success = 0u;
    uint64_t rail2_reconnect_attempts = 0u;
    uint64_t rail2_reconnect_success = 0u;
    uint32_t ring_1hop = 0u;
    uint32_t max_cluster_nodes = kClusterMaxRanks;
    uint64_t dr2_eth0_bytes = 0u;
    uint64_t dr2_wifi_bytes = 0u;
    uint64_t dr2_band0_preempts = 0u;
    uint64_t dr2_waterfill_splits = 0u;
};
inline bool parse_peers_csv_n(const std::string &csv, uint32_t expected_ranks, std::vector<TcpPeerEndpoint> &out, bool allow_optional = false) { (void)csv; (void)expected_ranks; (void)out; (void)allow_optional; return false; }
#if !defined(_WIN32)
inline void set_exp5_steal_tune_override(int mode) { (void)mode; }
inline bool exp5_steal_tune_enabled() { return false; }
inline void set_exp5_ack_window_override(int w) { (void)w; }
inline size_t exp5_ack_window_size() { return {}; }
inline void set_exp5_latent_dual_rail_override(int mode) { (void)mode; }
inline void set_dual_rail_v2_override(int mode) { (void)mode; }
inline bool dual_rail_v2_enabled() { return false; }
inline void set_ring_1hop_override(int mode) { (void)mode; }
inline bool ring_1hop_enabled(uint16_t world_size = 4u) { (void)world_size; return false; }
class HfDualRailTcpMesh final : public HfClusterTransport {
public:
    static constexpr uint32_t kMinRanks = kClusterMinRanks;
    static constexpr uint32_t kMaxRanks = kClusterMaxRanks;
    static constexpr uint32_t kNumRanks = 4u;
    static constexpr size_t kRelaySlots = 0u;
    static inline bool latent_dual_rail_enabled() { return false; }
    HfDualRailTcpMesh() {}
    ~HfDualRailTcpMesh() override {}
    HfDualRailTcpMesh(const HfDualRailTcpMesh &) = delete;
    HfDualRailTcpMesh &operator=(const HfDualRailTcpMesh &) = delete;
    void set_codec_pools(WireCodecPool *tx_pool, WireCodecPool *rx_pool) { (void)tx_pool; (void)rx_pool; }
    void set_secondary_hub_rank(int hub_rank2) { (void)hub_rank2; }
    void set_cluster_spec(const ClusterSpec &spec) { (void)spec; }
    const ClusterSpec &cluster_spec() const { std::abort(); }
    bool init_mesh(uint16_t my_rank, const std::vector<TcpPeerEndpoint> &peers_rail0, const std::vector<TcpPeerEndpoint> &peers_rail1 = {}, uint16_t rail0_pct = 0u, uint32_t connect_timeout_ms = 90000u, uint32_t io_timeout_sec = 180u, std::string *err_out = nullptr, uint32_t rail1_probe_ms = 1500u, uint16_t hub_rank = 1u, bool force_star_hub = false, uint16_t relay_port_override = 0u, bool adaptive_split = true, int hub_rank2_override = -3, const std::vector<TcpPeerEndpoint> &peers_rail2 = {}) { (void)my_rank; (void)peers_rail0; (void)peers_rail1; (void)rail0_pct; (void)connect_timeout_ms; (void)io_timeout_sec; (void)err_out; (void)rail1_probe_ms; (void)hub_rank; (void)force_star_hub; (void)relay_port_override; (void)adaptive_split; (void)hub_rank2_override; (void)peers_rail2; return false; }
    bool init_mesh(const ClusterSpec &spec, uint16_t my_rank, const std::vector<TcpPeerEndpoint> &peers_rail0, const std::vector<TcpPeerEndpoint> &peers_rail1 = {}, uint16_t rail0_pct = 0u, uint32_t connect_timeout_ms = 90000u, uint32_t io_timeout_sec = 180u, std::string *err_out = nullptr, uint32_t rail1_probe_ms = 1500u, bool force_star_hub = false, uint16_t relay_port_override = 0u, bool adaptive_split = true) { (void)spec; (void)my_rank; (void)peers_rail0; (void)peers_rail1; (void)rail0_pct; (void)connect_timeout_ms; (void)io_timeout_sec; (void)err_out; (void)rail1_probe_ms; (void)force_star_hub; (void)relay_port_override; (void)adaptive_split; return false; }
    bool dual_rail_active() const { return false; }
    bool tri_rail_active() const { return false; }
    bool steal_enabled() const { return false; }
    bool dual_rail_v2_active() const noexcept { return false; }
    bool ring_1hop_active() const noexcept { return false; }
    uint32_t max_cluster_nodes() const noexcept { return {}; }
    uint64_t dr2_eth0_bytes() const noexcept { return {}; }
    uint64_t dr2_wifi_bytes() const noexcept { return {}; }
    uint64_t dr2_band0_preempts() const noexcept { return {}; }
    uint64_t dr2_waterfill_splits() const noexcept { return {}; }
    uint32_t rail1_peer_mask() const { return {}; }
    uint32_t rail1b_peer_mask() const { return {}; }
    uint32_t rail1_relayed_mask() const { return {}; }
    uint32_t rail2_peer_mask() const { return {}; }
    uint64_t rail1_reconnect_attempts() const { return {}; }
    uint64_t rail1_reconnect_success() const { return {}; }
    uint64_t rail2_reconnect_attempts() const { return {}; }
    uint64_t rail2_reconnect_success() const { return {}; }
    uint64_t bytes_rail2_tx() const { return {}; }
    uint64_t bytes_rail2_rx() const { return {}; }
    bool oneshot_b12x_active() const noexcept { return false; }
    uint32_t oneshot_hot_spin_iters() const noexcept { return {}; }
    uint64_t oneshot_gn32_udp_rounds() const noexcept { return {}; }
    uint64_t oneshot_gn32_tcp_fallbacks() const noexcept { return {}; }
    uint64_t latent_dual_rail_frames() const noexcept { return {}; }
    uint32_t rail0_buf_promoted_16m() const noexcept { return {}; }
    bool run_vae_gn32_round_oneshot_star(uint32_t image_id, uint32_t round_idx, uint32_t total_rounds, int my_core_rows, const float local_mv[64], float global_mr[64], bool low_cpu_overlap = false) { (void)image_id; (void)round_idx; (void)total_rounds; (void)my_core_rows; (void)local_mv; (void)global_mr; (void)low_cpu_overlap; return false; }
    void configure_lowlat_vae_sockets(int busy_poll_us = 0) { (void)busy_poll_us; }
    void arm_peer_quickack(uint16_t peer) { (void)peer; }
    void graceful_drain_peer_prio(uint16_t peer, int wait_ms = 250) { (void)peer; (void)wait_ms; }
    uint16_t world_size() const { return {}; }
    uint16_t final_rank() const { return {}; }
    uint16_t hub_rank() const { return {}; }
    int hub_rank2() const { return -1; }
    bool is_hub_rank(uint16_t r) const { (void)r; return false; }
    uint32_t nonfinite_sent() const { return {}; }
    uint64_t rail1_failover_count() const { return {}; }
    uint64_t rail1_failover_bytes() const { return {}; }
    uint64_t rail1_drops_detected() const { return {}; }
    uint64_t rail0_only_frames_sent() const { return {}; }
    uint64_t prio_frames_sent() const { return {}; }
    uint64_t prio_frames_recv() const { return {}; }
    bool async_fa0_service_active() const { return false; }
    bool last_resync_ok() const { return false; }
    uint32_t current_job_id() const { return {}; }
    void set_job_steps(uint32_t steps) { (void)steps; }
    void begin_job(uint32_t job_id) { (void)job_id; }
    void clear_job_abort() {}
    void broadcast_job_abort(uint32_t job_id, uint32_t reason_code = 1u) { (void)job_id; (void)reason_code; }
    bool resync_after_job_abort(uint32_t job_id, uint32_t timeout_ms = 4000u) { (void)job_id; (void)timeout_ms; return false; }
    uint32_t fault_inject_sever_all_rail1_raw() { return {}; }
    bool fault_inject_sever_rail2_raw(uint16_t peer) { (void)peer; return false; }
    uint16_t current_rail0_pct(uint16_t peer = 1u) const { (void)peer; return {}; }
    void abort_io() {}
    void close_all() {}
    void reset_counters() {}
    HfWireStatus send_frame(uint16_t dst_rank, HfWireMsgType msg_type, uint32_t step_idx, uint32_t image_id, uint32_t block_id, uint32_t rows, uint32_t cols, HfWireEncoding enc, const float *data_f32) override { (void)dst_rank; (void)msg_type; (void)step_idx; (void)image_id; (void)block_id; (void)rows; (void)cols; (void)enc; (void)data_f32; return HF_WIRE_ERR_IO; }
    HfWireStatus send_frame_ext(uint16_t dst_rank, HfWireMsgType msg_type, uint32_t step_idx, uint32_t image_id, uint32_t block_id, uint32_t rows, uint32_t cols, HfWireEncoding enc, const float *data_f32, uint32_t chrms_txt_rows) { (void)dst_rank; (void)msg_type; (void)step_idx; (void)image_id; (void)block_id; (void)rows; (void)cols; (void)enc; (void)data_f32; (void)chrms_txt_rows; return HF_WIRE_ERR_IO; }
    HfWireStatus send_frame_ext_bf16(uint16_t dst_rank, HfWireMsgType msg_type, uint32_t step_idx, uint32_t image_id, uint32_t block_id, uint32_t rows, uint32_t cols, HfWireEncoding enc, const uint16_t *data_bf16, uint32_t chrms_txt_rows) { (void)dst_rank; (void)msg_type; (void)step_idx; (void)image_id; (void)block_id; (void)rows; (void)cols; (void)enc; (void)data_bf16; (void)chrms_txt_rows; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_frame_bf16(uint16_t expected_src_rank, HfWireHeader &hdr_out, std::vector<uint16_t> &data_bf16_out) { (void)expected_src_rank; (void)hdr_out; (void)data_bf16_out; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_frame(uint16_t expected_src_rank, HfWireHeader &hdr_out, std::vector<float> &data_f32_out) override { (void)expected_src_rank; (void)hdr_out; (void)data_f32_out; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_latent_frame_into(uint16_t expected_src_rank, HfWireHeader &hdr_out, float *dst_f32, size_t dst_cap_elems) { (void)expected_src_rank; (void)hdr_out; (void)dst_f32; (void)dst_cap_elems; return HF_WIRE_ERR_IO; }
    HfWireStatus encode_frame_only(uint16_t dst_rank, HfWireMsgType msg_type, uint32_t step_idx, uint32_t image_id, uint32_t block_id, uint32_t rows, uint32_t cols, HfWireEncoding enc, const float *data_f32, uint32_t chrms_txt_rows, EncodedWirePacket &pkt_out) { (void)dst_rank; (void)msg_type; (void)step_idx; (void)image_id; (void)block_id; (void)rows; (void)cols; (void)enc; (void)data_f32; (void)chrms_txt_rows; (void)pkt_out; return HF_WIRE_ERR_IO; }
    HfWireStatus encode_frame_only_bf16(uint16_t dst_rank, HfWireMsgType msg_type, uint32_t step_idx, uint32_t image_id, uint32_t block_id, uint32_t rows, uint32_t cols, HfWireEncoding enc, const uint16_t *data_bf16, uint32_t chrms_txt_rows, EncodedWirePacket &pkt_out) { (void)dst_rank; (void)msg_type; (void)step_idx; (void)image_id; (void)block_id; (void)rows; (void)cols; (void)enc; (void)data_bf16; (void)chrms_txt_rows; (void)pkt_out; return HF_WIRE_ERR_IO; }
    bool pipelined_ack_enabled() const noexcept { return false; }
    bool flush_all_inflight_acks() { return false; }
    HfWireStatus send_preencoded_frame(EncodedWirePacket &&pkt) { (void)pkt; return HF_WIRE_ERR_IO; }
    HfWireStatus send_preencoded_frame(const EncodedWirePacket &pkt) { (void)pkt; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_raw_encoded_frame_pooled(uint16_t expected_src_rank, HfWireHeader &hdr_out, WireHotBufferPool::Lease &lease_out, size_t &len_out, std::vector<uint8_t> &fallback_out) { (void)expected_src_rank; (void)hdr_out; (void)lease_out; (void)len_out; (void)fallback_out; return HF_WIRE_ERR_IO; }
    HfWireStatus decode_raw_frame_to_ptr(const HfWireHeader &hdr, const uint8_t *raw_payload, size_t raw_len, float *dst_f32, size_t dst_cap_elems, double *dec_ms_out = nullptr) { (void)hdr; (void)raw_payload; (void)raw_len; (void)dst_f32; (void)dst_cap_elems; (void)dec_ms_out; return HF_WIRE_ERR_IO; }
    HfWireStatus decode_raw_frame_to_bf16_ptr(const HfWireHeader &hdr, const uint8_t *raw_payload, size_t raw_len, uint16_t *dst_bf16, size_t dst_cap_elems, double *dec_ms_out = nullptr) { (void)hdr; (void)raw_payload; (void)raw_len; (void)dst_bf16; (void)dst_cap_elems; (void)dec_ms_out; return HF_WIRE_ERR_IO; }
    HfWireStatus send_raw_frame(uint16_t dst_rank, HfWireMsgType msg_type, uint32_t step_idx, uint32_t image_id, uint32_t block_id, uint32_t rows, uint32_t cols, const void *raw_data, size_t nbytes) { (void)dst_rank; (void)msg_type; (void)step_idx; (void)image_id; (void)block_id; (void)rows; (void)cols; (void)raw_data; (void)nbytes; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_priority_raw_frame(uint16_t expected_src_rank, HfWireHeader &hdr_out, std::vector<uint8_t> &raw_out, uint32_t timeout_ms_override = 0u) { (void)expected_src_rank; (void)hdr_out; (void)raw_out; (void)timeout_ms_override; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_raw_frame_rail0_idle(uint16_t expected_src_rank, HfWireHeader &hdr_out, std::vector<uint8_t> &raw_out) { (void)expected_src_rank; (void)hdr_out; (void)raw_out; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_bulk_raw_frame_rail0(uint16_t expected_src_rank, HfWireHeader &hdr_out, std::vector<uint8_t> &raw_out, uint32_t timeout_ms_override = 0u) { (void)expected_src_rank; (void)hdr_out; (void)raw_out; (void)timeout_ms_override; return HF_WIRE_ERR_IO; }
    HfWireStatus send_raw_frame_rail0_iov2(uint16_t dst_rank, HfWireMsgType msg_type, uint32_t step_idx, uint32_t image_id, uint32_t block_id, uint32_t rows, uint32_t cols, const void *part0, size_t len0, const void *part1, size_t len1) { (void)dst_rank; (void)msg_type; (void)step_idx; (void)image_id; (void)block_id; (void)rows; (void)cols; (void)part0; (void)len0; (void)part1; (void)len1; return HF_WIRE_ERR_IO; }
    HfWireStatus send_gn32_prio_fast(uint16_t dst_rank, HfWireMsgType msg_type, uint32_t step_idx, uint32_t image_id, uint32_t block_id, const float vec64[64]) { (void)dst_rank; (void)msg_type; (void)step_idx; (void)image_id; (void)block_id; (void)vec64; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_gn32_prio_fast(uint16_t src_rank, HfWireHeader &hdr_out, float vec64_out[64], uint32_t timeout_ms_override = 0u) { (void)src_rank; (void)hdr_out; (void)vec64_out; (void)timeout_ms_override; return HF_WIRE_ERR_IO; }
    HfWireStatus send_step_meta(uint16_t dst_rank, const StepMetaWire &meta, uint32_t image_id = 0u) { (void)dst_rank; (void)meta; (void)image_id; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_step_meta(uint16_t src_rank, StepMetaWire &meta_out, uint32_t *image_id_out = nullptr) { (void)src_rank; (void)meta_out; (void)image_id_out; return HF_WIRE_ERR_IO; }
    HfWireStatus send_job_spec(uint16_t dst_rank, const JobSpecWire &job) { (void)dst_rank; (void)job; return HF_WIRE_ERR_IO; }
    HfWireStatus send_shutdown(uint16_t dst_rank) { (void)dst_rank; return HF_WIRE_ERR_IO; }
    HfWireStatus send_shutdown_ack(uint16_t dst_rank) { (void)dst_rank; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_shutdown_ack(uint16_t src_rank, uint32_t timeout_ms = 5000u) { (void)src_rank; (void)timeout_ms; return HF_WIRE_ERR_IO; }
    HfWireStatus send_te_req(uint16_t te_rank, uint32_t job_id, const std::string &prompt) { (void)te_rank; (void)job_id; (void)prompt; return HF_WIRE_ERR_IO; }
    HfWireStatus send_te_resp(uint16_t dst_rank, uint32_t job_id, const TeRespWireHdr &thdr, const std::vector<float> &cond_raw) { (void)dst_rank; (void)job_id; (void)thdr; (void)cond_raw; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_te_resp(uint16_t te_rank, TeRespWireHdr &thdr_out, std::vector<float> &cond_out) { (void)te_rank; (void)thdr_out; (void)cond_out; return HF_WIRE_ERR_IO; }
    HfWireStatus send_prewarm_req(uint16_t dst_rank, const PrewarmReqWire &req) { (void)dst_rank; (void)req; return HF_WIRE_ERR_IO; }
    HfWireStatus send_prewarm_ack(uint16_t dst_rank, const PrewarmAckWire &ack) { (void)dst_rank; (void)ack; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_prewarm_ack(uint16_t src_rank, PrewarmAckWire &ack_out, uint32_t timeout_ms = 15000u) { (void)src_rank; (void)ack_out; (void)timeout_ms; return HF_WIRE_ERR_IO; }
    bool run_dual_rail_ring_prewarm(uint32_t seq_id, uint32_t req_ring_bytes, double &rail0_ms_out, double &dual_ms_out) { (void)seq_id; (void)req_ring_bytes; (void)rail0_ms_out; (void)dual_ms_out; return false; }
    HfWireStatus recv_ctrl_msg(uint16_t src_rank, HfWireMsgType &type_out, JobSpecWire &job_out, std::string &te_prompt_out, uint32_t &msg_job_id_out, PrewarmReqWire *prewarm_req_out = nullptr) { (void)src_rank; (void)type_out; (void)job_out; (void)te_prompt_out; (void)msg_job_id_out; (void)prewarm_req_out; return HF_WIRE_ERR_IO; }
    HfWireStatus send_rank_telemetry(uint16_t dst_rank, const RankTelemetryWire &tel) { (void)dst_rank; (void)tel; return HF_WIRE_ERR_IO; }
    HfWireStatus recv_rank_telemetry(uint16_t src_rank, RankTelemetryWire &tel_out) { (void)src_rank; (void)tel_out; return HF_WIRE_ERR_IO; }
    WireStats stats() const override { return {}; }
    TcpTimingStats timing_stats() const { return {}; }
};
#endif

}
#endif
