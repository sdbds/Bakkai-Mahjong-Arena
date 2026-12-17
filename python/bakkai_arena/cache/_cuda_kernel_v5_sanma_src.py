"""CuPy CUDA C++ kernel source for fused zero-sync `CompactV5-Sanma` GPU decoding.

Provides two specialized entry points compiled in one `RawModule`:
- `decode_compact_v5_sanma_fp32_kernel`: native FP32 / int64 / uint8 output arena (`compact=False`)
- `decode_compact_v5_sanma_compact_kernel`: native FP16 / uint8 output arena (`compact=True`, zero post-cast kernels)

Supports both flat CSR `(ev_data, ev_offs)` and packed 2D `[N, stride]` `(ev_data, ev_lens, ev_stride)`
inputs directly in VRAM with:
- 64-thread collaborative SMEM zeroing & bitmask-packed `[3][27]` replay state
- Full 32-lane Warp 1 parallel `var_blob` scatter (O(1) `__popcll` count decode + 32-lane yaku scatter)
- SMEM-staged `tiles` + `count_support` with 100% coalesced `uint4` (16 B) global writeback
"""

CUDA_KERNEL_V5_SANMA_SRC = r'''
#include <cuda_fp16.h>
#if defined(__CUDACC_RTC__)
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#else
#include <stdint.h>
#endif

__device__ __constant__ uint8_t C_FACE29_TO_T27[29] = {
    0,1,2,3,4,5,6,7,8,
    9,10,11,12,13,14,15,16,17,
    18,19,20,21,22,23,24,25,26,
    4,13
};

__device__ __constant__ uint8_t C_DORA_NEXT_27[27] = {
    1,2,3,4,5,6,7,8,0,
    10,11,12,13,14,15,16,17,9,
    19,18,
    21,22,23,20,
    25,26,24
};

__device__ __constant__ uint8_t C_SUIT_BUCKET_27[27] = {
    0,0,0,0,0,0,0,0,0,
    1,1,1,1,1,1,1,1,1,
    2,2,
    3,3,3,3,3,3,3
};

__device__ __constant__ uint8_t C_SCORE_COLS[9] = {15,16,17,21,22,23,24,25,26};

__device__ __forceinline__ uint16_t load_u16_le(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ int16_t load_i16_le(const uint8_t* p) {
    return (int16_t)load_u16_le(p);
}

__device__ __forceinline__ int seat_draws_left(int live_wall, int actor_rel, int seat) {
    int next_draw = (actor_rel % 3 + 1) % 3;
    int offset = (seat % 3 + 3 - next_draw) % 3;
    return (live_wall > offset) ? ((live_wall - 1 - offset) / 3 + 1) : 0;
}

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fmaxf(lo, fminf(hi, x));
}

__device__ __forceinline__ float load_f32_le(const uint8_t* p) {
    uint32_t bits = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int near_27(int t, int d) {
    if (t >= 18) return -1;
    int suit = t / 9;
    int r = (t % 9) + d;
    return (r >= 0 && r < 9) ? (suit * 9 + r) : -1;
}

template <bool COMPACT>
struct SanmaOutTraits;

template <>
struct SanmaOutTraits<false> {
    typedef float FeatT;
    typedef float FlagT;
    typedef int64_t IdxT;

    static __device__ __forceinline__ float from_f32(float v) { return v; }
    static __device__ __forceinline__ float from_f16_bits(uint16_t bits) {
        __half h = *reinterpret_cast<const __half*>(&bits);
        return __half2float(h);
    }
    static __device__ __forceinline__ float one_feat() { return 1.0f; }
    static __device__ __forceinline__ float one_flag() { return 1.0f; }
    static __device__ __forceinline__ float zero_flag() { return 0.0f; }
};

template <>
struct SanmaOutTraits<true> {
    typedef uint16_t FeatT;
    typedef uint8_t FlagT;
    typedef uint8_t IdxT;

    static __device__ __forceinline__ uint16_t from_f32(float v) {
        return __half_as_ushort(__float2half_rn(v));
    }
    static __device__ __forceinline__ uint16_t from_f16_bits(uint16_t bits) {
        return bits;
    }
    static __device__ __forceinline__ uint16_t one_feat() { return 0x3C00u; }
    static __device__ __forceinline__ uint8_t one_flag() { return 1u; }
    static __device__ __forceinline__ uint8_t zero_flag() { return 0u; }
};

template <bool COMPACT, bool V62>
__device__ __forceinline__ void decode_compact_v5_sanma_impl(
    const uint8_t* __restrict__ headers,
    const uint8_t* __restrict__ style_priors,
    const uint8_t* __restrict__ ev_data,
    const uint32_t* __restrict__ ev_offs,
    const int32_t* __restrict__ ev_lens,
    int ev_stride,
    const uint8_t* __restrict__ var_data,
    const uint32_t* __restrict__ var_offs,
    const int32_t* __restrict__ var_lens,
    int var_stride,
    int N,
    int max_l,
    int max_k,
    int style_mode,
    int window,
    typename SanmaOutTraits<COMPACT>::FeatT* __restrict__ out_tiles,
    typename SanmaOutTraits<COMPACT>::FeatT* __restrict__ out_global_ctx,
    typename SanmaOutTraits<COMPACT>::FeatT* __restrict__ out_opp_ctx,
    typename SanmaOutTraits<COMPACT>::FeatT* __restrict__ out_events,
    typename SanmaOutTraits<COMPACT>::FlagT* __restrict__ out_event_valid,
    typename SanmaOutTraits<COMPACT>::FeatT* __restrict__ out_prefix,
    typename SanmaOutTraits<COMPACT>::FeatT* __restrict__ out_candidates,
    uint8_t* __restrict__ out_cand_valid,
    typename SanmaOutTraits<COMPACT>::FeatT* __restrict__ out_opp_hist,
    typename SanmaOutTraits<COMPACT>::IdxT* __restrict__ out_count_target,
    uint8_t* __restrict__ out_count_support,
    typename SanmaOutTraits<COMPACT>::FlagT* __restrict__ out_wait_target,
    typename SanmaOutTraits<COMPACT>::FlagT* __restrict__ out_tenpai_target,
    typename SanmaOutTraits<COMPACT>::IdxT* __restrict__ out_shanten_target,
    uint8_t* __restrict__ out_shanten_valid,
    typename SanmaOutTraits<COMPACT>::FlagT* __restrict__ out_ron_target,
    uint8_t* __restrict__ out_ron_valid,
    typename SanmaOutTraits<COMPACT>::FlagT* __restrict__ out_shape_target,
    uint8_t* __restrict__ out_shape_valid,
    typename SanmaOutTraits<COMPACT>::FlagT* __restrict__ out_base_win_target,
    uint8_t* __restrict__ out_base_win_valid,
    typename SanmaOutTraits<COMPACT>::FlagT* __restrict__ out_yaku_target,
    uint8_t* __restrict__ out_yaku_valid,
    typename SanmaOutTraits<COMPACT>::IdxT* __restrict__ out_han_target,
    uint8_t* __restrict__ out_han_valid,
    typename SanmaOutTraits<COMPACT>::IdxT* __restrict__ out_fu_target,
    uint8_t* __restrict__ out_fu_valid,
    float* __restrict__ out_inv_prob
) {
    typedef SanmaOutTraits<COMPACT> Tr;
    typedef typename Tr::FeatT FeatT;
    typedef typename Tr::FlagT FlagT;
    typedef typename Tr::IdxT IdxT;

    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint8_t* hdr = headers + (size_t)row * 208;

    // Compact shared memory replay state (~1.68 KiB) with 15 boolean [3][27] maps bit-packed into uint32_t.
    __shared__ uint8_t sh_own_cnt[27];
    __shared__ uint8_t sh_unknown[27];
    __shared__ uint8_t sh_dora_ind[27];
    __shared__ uint8_t sh_dora_cnt[27];
    __shared__ uint8_t sh_vis_melds_tbl[27];
    __shared__ uint8_t sh_river_cnt[3][27];
    __shared__ int16_t sh_ep[3][27];
    __shared__ int16_t sh_lp[3][27];
    __shared__ int16_t sh_eg[3][27];
    __shared__ int16_t sh_lg[3][27];

    __shared__ uint32_t sh_hand_cut[3];
    __shared__ uint32_t sh_draw_cut[3];
    __shared__ uint32_t sh_after_own_r[3];
    __shared__ uint32_t sh_passed_after_r[3];
    __shared__ uint32_t sh_since_last[3];
    __shared__ uint32_t sh_passed_hchg[3];
    __shared__ uint32_t sh_passed_pre_r[3];
    __shared__ uint32_t sh_before_fm[3];
    __shared__ uint32_t sh_after_fm[3];
    __shared__ uint32_t sh_after_lm[3];
    __shared__ uint32_t sh_before_fk[3];
    __shared__ uint32_t sh_after_fk[3];
    __shared__ uint32_t sh_after_lk[3];
    __shared__ uint32_t sh_post_k_hc[3];
    __shared__ uint32_t sh_kuikae_blk[3];

    __shared__ uint8_t sh_melded_total[3][27];
    __shared__ uint8_t sh_melded_kind[3][4][27];
    __shared__ uint8_t sh_called_in_meld[3][27];
    __shared__ uint8_t sh_consumed_in_meld[3][27];
    __shared__ uint8_t sh_meld_suits[3][4];
    __shared__ uint8_t sh_river_suits[3][4];
    __shared__ uint8_t sh_kita_cnt[3];
    __shared__ uint8_t sh_table_kita;
    __shared__ int8_t sh_riichi_at[3];
    __shared__ int8_t sh_riichi_tile[3];
    __shared__ int8_t sh_last_hand[3];
    __shared__ int8_t sh_last_meld_d[3];
    __shared__ uint8_t sh_unk_red[2];
    __shared__ uint8_t sh_own_r5[2];
    __shared__ uint8_t sh_ind_r5[2];
    __shared__ uint8_t sh_meld_r5[3][2];
    __shared__ uint8_t sh_river_r5[3][2];
    __shared__ uint8_t sh_river_r5_h[3][2];
    __shared__ uint8_t sh_uncl_r5[3][2];
    __shared__ uint8_t sh_rw;
    __shared__ uint8_t sh_dealer;
    __shared__ uint8_t sh_cslots[2];
    __shared__ uint8_t sh_sv[2];
    __shared__ uint8_t sh_pref_active;

    // Union staging: exact FP32 prefix [326] during replay, then coalesced uint4 tile writeback [648] = 10,368 B.
    __shared__ union {
        float pref[326];
        uint4 tile_v4[648];
    } s_stage;
    __shared__ uint8_t s_cs_buf[270];

    // Collaborative 64-thread SMEM initialization + own_hand bit-unpacking
    for (int i = tid; i < 81; i += 64) {
        int s = i / 27;
        int t = i % 27;
        sh_river_cnt[s][t] = 0;
        sh_ep[s][t] = -1;
        sh_lp[s][t] = -1;
        sh_eg[s][t] = -1;
        sh_lg[s][t] = -1;
        sh_melded_total[s][t] = 0;
        sh_called_in_meld[s][t] = 0;
        sh_consumed_in_meld[s][t] = 0;
        sh_melded_kind[s][0][t] = 0;
        sh_melded_kind[s][1][t] = 0;
        sh_melded_kind[s][2][t] = 0;
        sh_melded_kind[s][3][t] = 0;
    }
    if (tid < 27) {
        sh_dora_ind[tid] = 0;
        sh_dora_cnt[tid] = 0;
        sh_vis_melds_tbl[tid] = 0;
        int bp = tid * 3;
        int byte_idx = bp >> 3;
        int shift = bp & 7;
        uint32_t w16 = (uint32_t)hdr[16 + byte_idx]
                     | ((byte_idx + 1 < 11 ? (uint32_t)hdr[16 + byte_idx + 1] : 0u) << 8);
        sh_own_cnt[tid] = (uint8_t)((w16 >> shift) & 7u);
    }
    if (tid < 3) {
        sh_hand_cut[tid] = 0u;
        sh_draw_cut[tid] = 0u;
        sh_after_own_r[tid] = 0u;
        sh_passed_after_r[tid] = 0u;
        sh_since_last[tid] = 0u;
        sh_passed_hchg[tid] = 0u;
        sh_passed_pre_r[tid] = 0u;
        sh_before_fm[tid] = 0u;
        sh_after_fm[tid] = 0u;
        sh_after_lm[tid] = 0u;
        sh_before_fk[tid] = 0u;
        sh_after_fk[tid] = 0u;
        sh_after_lk[tid] = 0u;
        sh_post_k_hc[tid] = 0u;
        sh_kuikae_blk[tid] = 0u;
        sh_kita_cnt[tid] = 0;
        sh_riichi_at[tid] = -1;
        sh_riichi_tile[tid] = -1;
        sh_last_hand[tid] = -1;
        sh_last_meld_d[tid] = -1;
        for (int b = 0; b < 4; ++b) {
            sh_meld_suits[tid][b] = 0;
            sh_river_suits[tid][b] = 0;
        }
        for (int u = 0; u < 2; ++u) {
            sh_meld_r5[tid][u] = 0;
            sh_river_r5[tid][u] = 0;
            sh_river_r5_h[tid][u] = 0;
            sh_uncl_r5[tid][u] = 0;
        }
    }
    if (tid == 0) {
        sh_ind_r5[0] = 0;
        sh_ind_r5[1] = 0;
        sh_cslots[0] = 13;
        sh_cslots[1] = 13;
        sh_sv[0] = 0;
        sh_sv[1] = 0;
        sh_pref_active = 0;
    }
    if (!V62) {
        for (int i = tid; i < 326; i += 64) {
            s_stage.pref[i] = 0.0f;
        }
    }
    for (int i = tid; i < 270; i += 64) {
        s_cs_buf[i] = 0;
    }
    __syncthreads();

    // Thread 0 (Warp 0): replay event stream + fill global_ctx, opp_ctx, shared tile tables
    if (tid == 0) {
        uint8_t flags = hdr[0];
        uint16_t rinfo = load_u16_le(hdr + 1);
        uint8_t honba = hdr[3];
        uint8_t sticks = hdr[4];
        uint16_t pot_bonus_bits = load_u16_le(hdr + 5);
        uint8_t sflags = hdr[7];

        bool hist_inc = (flags & 1) != 0;
        sh_unk_red[0] = (flags >> 2) & 1;
        sh_unk_red[1] = (flags >> 3) & 1;
        bool dom_alt = ((flags >> 4) & 1) != 0;
        bool rule_tz = ((flags >> 5) & 1) != 0;
        uint8_t phase = (flags >> 6) & 3;

        uint8_t rw = rinfo & 3;
        uint8_t kyoku0 = (rinfo >> 2) & 3;
        uint8_t dealer = (rinfo >> 4) & 3;
        uint8_t live_wall = (rinfo >> 6) & 0x3F;
        bool under_40k = ((rinfo >> 12) & 1) != 0;
        uint8_t self_rank = (rinfo >> 13) & 3;
        bool rule_h200 = ((rinfo >> 15) & 1) != 0;
        sh_rw = rw;
        sh_dealer = dealer;

        sh_own_r5[0] = sflags & 1;
        sh_own_r5[1] = (sflags >> 1) & 1;
        uint8_t self_r = (sflags >> 2) & 3;
        bool self_open = ((sflags >> 4) & 1) != 0;
        bool rule_kr = ((sflags >> 5) & 1) != 0;
        bool is_kw = ((sflags >> 6) & 1) != 0;
        bool is_kanw = ((sflags >> 7) & 1) != 0;
        out_inv_prob[row] = load_f32_le(hdr + 12);

        float* pref = s_stage.pref;
        if (!V62 && hist_inc) {
            pref[324] = 1.0f;
            sh_pref_active = 1;
        }

        uint8_t disc_cnt[3] = {0, 0, 0};
        uint16_t global_disc = 0;
        uint8_t streak[3] = {0, 0, 0};
        uint8_t riichi_tsumo[3] = {0, 0, 0};
        uint8_t rec_buf[3][6];
        uint8_t rec_len[3] = {0, 0, 0};
        uint16_t fm_g[3] = {0,0,0}, lm_g[3] = {0,0,0}, fk_g[3] = {0,0,0}, lk_g[3] = {0,0,0};
        uint8_t dsm[3] = {0,0,0}, dsk[3] = {0,0,0};
        uint8_t has_m[3] = {0,0,0}, has_k[3] = {0,0,0}, pk_pend[3] = {0,0,0}, om_pend[3] = {0,0,0};
        int8_t pend_pon_kuikae[3] = {-1, -1, -1};
        int pend_kita_actor = -1;
        uint8_t unclaimed_rc[27];
        #pragma unroll
        for (int t = 0; t < 27; ++t) unclaimed_rc[t] = 0;
        int last_ds = -1, last_df29 = -1, last_dt = -1;
        uint8_t n_dora_ind = 0;
        uint8_t pending_k_cnt = 0;
        uint8_t meld_cnt_prefix[3] = {0, 0, 0};

        uint8_t cm_kind[3][4];
        uint8_t cm_len[3][4];
        uint8_t cm_faces[3][4][4];
        uint8_t cm_cnt[3] = {0, 0, 0};
        uint8_t open_melds[3] = {0, 0, 0};
        int pend_kan_s = -1, pend_kan_mk = -1, pend_kan_nt = 0;
        uint8_t pend_kan_tiles[4] = {0, 0, 0, 0};

        const uint8_t* ebuf;
        uint32_t elen;
        if (ev_offs != nullptr) {
            uint32_t ev_cap = (uint32_t)ev_stride;
            uint32_t e_start = ev_offs[row];
            uint32_t e_end = ev_offs[row + 1];
            if (e_start > ev_cap) e_start = ev_cap;
            if (e_end > ev_cap) e_end = ev_cap;
            ebuf = ev_data + e_start;
            elen = (e_end >= e_start) ? (e_end - e_start) : 0u;
        } else {
            ebuf = ev_data + (size_t)row * (size_t)ev_stride;
            int el = ev_lens[row];
            if (el < 0) el = 0;
            if (el > ev_stride) el = ev_stride;
            elen = (uint32_t)el;
        }

        int total_ev = 0;
        int last_turn_ev_idx = -1;
        {
            uint32_t scan = 0;
            while (scan < elen) {
                uint8_t sb0 = ebuf[scan++];
                bool is_meta_ev = false;
                if (sb0 < 0x04) {
                } else if (sb0 < 0x0C) {
                    is_meta_ev = true;
                } else if (sb0 < 0x14) {
                } else if (sb0 < 0x80) {
                    is_meta_ev = true;
                } else if (sb0 < 0xC0) {
                    if (scan >= elen) break;
                    scan++;
                } else {
                    if (scan >= elen) break;
                    uint8_t sb1 = ebuf[scan++];
                    uint32_t snt = (uint32_t)(sb1 & 0xF);
                    uint32_t rem = elen - scan;
                    scan += (snt < rem) ? snt : rem;
                }
                if (!is_meta_ev) last_turn_ev_idx = total_ev;
                total_ev++;
            }
        }
        int eff_window = (window > 0) ? window : total_ev;
        int keep_from = (total_ev > eff_window) ? (total_ev - eff_window) : 0;
        if (!V62 && keep_from > 0) sh_pref_active = 1;

        const FeatT F_ONE = Tr::one_feat();
        const FlagT FL_ONE = Tr::one_flag();
        const FlagT FL_ZERO = Tr::zero_flag();

        uint32_t e_cur = 0;
        int e_idx = 0;
        while (e_cur < elen) {
            bool in_prefix = (e_idx < keep_from);
            int out_i = e_idx - keep_from;
            FeatT* erow = nullptr;
            if (out_events != nullptr && out_event_valid != nullptr && !in_prefix && out_i >= 0 && out_i < max_l) {
                out_event_valid[(size_t)row * max_l + out_i] = FL_ONE;
                erow = out_events + ((size_t)row * max_l + out_i) * 84;
            }
            uint8_t b0 = ebuf[e_cur++];
            if (b0 < 0x04) {
                int s = b0 & 3;
                if (s < 3 && erow != nullptr) { erow[s] = F_ONE; erow[3] = F_ONE; }
            } else if (b0 < 0x08) {
                int s = b0 & 3;
                if (s < 3) {
                    if (erow != nullptr) { erow[s] = F_ONE; erow[7] = F_ONE; }
                    if (!V62 && in_prefix) {
                        int base = s * 98;
                        pref[base + 92] = 0.0f;
                        pref[base + 93] = 1.0f;
                        pref[base + 94] = 0.0f;
                    }
                }
            } else if (b0 < 0x0C) {
                int s = b0 & 3;
                if (s < 3) {
                    if (erow != nullptr) { erow[s] = F_ONE; erow[8] = F_ONE; }
                    if (!V62 && in_prefix) {
                        int base = s * 98;
                        pref[base + 92] = 0.0f;
                        pref[base + 93] = 0.0f;
                        pref[base + 94] = 1.0f;
                    }
                }
            } else if (b0 < 0x10) {
                int s = b0 & 3;
                if (s < 3) {
                    if (erow != nullptr) { erow[s] = F_ONE; erow[6] = F_ONE; erow[10 + 23] = F_ONE; }
                    sh_kita_cnt[s]++;
                    if (!has_k[s]) { has_k[s] = 1; fk_g[s] = (global_disc > 0) ? global_disc : 1; }
                    lk_g[s] = (global_disc > 0) ? global_disc : 1;
                    dsk[s] = 0;
                    sh_after_lk[s] = 0u;
                    pk_pend[s] = 1;
                    if (V62) {
                        sh_passed_hchg[s] = 0u;
                        if (rule_kr) {
                            uint32_t nbit = 1u << 23;
                            for (int o = 0; o < 3; ++o) {
                                if (o == s) continue;
                                sh_since_last[o] |= nbit;
                                sh_passed_hchg[o] |= nbit;
                                if (sh_riichi_at[o] >= 0) sh_passed_after_r[o] |= nbit;
                            }
                        }
                    } else if (in_prefix) {
                        pref[s * 98 + 91] += 0.25f;
                    }
                }
            } else if (b0 < 0x14) {
                int s = b0 & 3;
                if (s < 3 && erow != nullptr) { erow[s] = F_ONE; erow[6] = F_ONE; erow[10 + 23] = F_ONE; erow[80] = F_ONE; }
                if (phase == 2 && e_idx == last_turn_ev_idx) { pending_k_cnt = 1; pend_kita_actor = s; }
            } else if (b0 >= 0x40 && b0 < 0x80) {
                uint8_t f29 = b0 & 0x3F;
                if (f29 < 29) {
                    uint8_t t = C_FACE29_TO_T27[f29];
                    if (erow != nullptr) { erow[9] = F_ONE; erow[10 + f29] = F_ONE; }
                    if (t < 27) {
                        sh_dora_ind[t]++;
                        sh_dora_cnt[C_DORA_NEXT_27[t]]++;
                    }
                    n_dora_ind++;
                    if (f29 == 27) sh_ind_r5[0] = 1;
                    if (f29 == 28) sh_ind_r5[1] = 1;
                    if (!V62 && in_prefix) pref[294 + f29] += 0.25f;
                }
            } else if (b0 >= 0x80 && b0 < 0xC0) {
                if (e_cur >= elen) {
                    if (erow != nullptr) out_event_valid[(size_t)row * max_l + out_i] = FL_ZERO;
                    break;
                }
                uint8_t f29 = ebuf[e_cur++];
                int s = (b0 >> 3) & 3;
                int origin = (b0 >> 1) & 3;
                int rdecl = b0 & 1;
                if (s < 3 && f29 < 29) {
                    uint8_t t = C_FACE29_TO_T27[f29];
                    if (t < 27) {
                        uint32_t tbit = 1u << t;
                        if (erow != nullptr) {
                            erow[s] = F_ONE; erow[4] = F_ONE; erow[10 + f29] = F_ONE;
                            if (origin < 3) erow[39 + origin] = F_ONE;
                            if (rdecl) erow[79] = F_ONE;
                        }
                        if (pk_pend[s]) {
                            if (erow != nullptr) erow[83] = F_ONE;
                            pk_pend[s] = 0;
                            if (origin == 0) sh_post_k_hc[s] |= tbit;
                        }
                        int pt = disc_cnt[s]++;
                        global_disc++;
                        sh_river_cnt[s][t]++;
                        sh_river_suits[s][C_SUIT_BUCKET_27[t]]++;
                        unclaimed_rc[t]++;
                        last_ds = s; last_df29 = f29; last_dt = t;
                        if (rdecl && sh_riichi_at[s] < 0) {
                            sh_passed_pre_r[s] = sh_passed_hchg[s];
                        }
                        if (origin == 0) {
                            sh_hand_cut[s] |= tbit; sh_last_hand[s] = (int8_t)t; streak[s] = 0;
                            sh_passed_hchg[s] = 0u;
                        } else if (origin == 1) {
                            sh_draw_cut[s] |= tbit; streak[s]++;
                        } else {
                            streak[s] = 0;
                            sh_passed_hchg[s] = 0u;
                        }
                        if (om_pend[s]) { sh_last_meld_d[s] = (int8_t)t; om_pend[s] = 0; }
                        pend_pon_kuikae[s] = -1;
                        if (sh_ep[s][t] < 0) sh_ep[s][t] = (int16_t)pt;
                        sh_lp[s][t] = (int16_t)pt;
                        if (sh_eg[s][t] < 0) sh_eg[s][t] = (int16_t)global_disc;
                        sh_lg[s][t] = (int16_t)global_disc;
                        if (sh_riichi_at[s] < 0) {
                            if (rec_len[s] < 6) {
                                rec_buf[s][rec_len[s]++] = (origin == 1) ? 1 : 0;
                            } else {
                                for (int k = 0; k < 5; ++k) rec_buf[s][k] = rec_buf[s][k + 1];
                                rec_buf[s][5] = (origin == 1) ? 1 : 0;
                            }
                        } else {
                            sh_after_own_r[s] |= tbit;
                        }
                        if (rdecl && sh_riichi_at[s] < 0) {
                            sh_riichi_at[s] = (int8_t)pt;
                            sh_riichi_tile[s] = (int8_t)t;
                            riichi_tsumo[s] = (origin == 1) ? 1 : 0;
                        }
                        if (has_m[s]) { sh_after_fm[s] |= tbit; sh_after_lm[s] |= tbit; dsm[s]++; }
                        else { sh_before_fm[s] |= tbit; }
                        if (has_k[s]) { sh_after_fk[s] |= tbit; sh_after_lk[s] |= tbit; dsk[s]++; }
                        else { sh_before_fk[s] |= tbit; }
                        if (f29 == 27 || f29 == 28) {
                            int su = (f29 == 27) ? 0 : 1;
                            sh_river_r5[s][su] = 1; sh_uncl_r5[s][su] = 1;
                            if (origin == 0) sh_river_r5_h[s][su] = 1;
                        }
                        sh_since_last[s] = 0u;
                        bool is_unpassed_call_trigger = (phase == 2 && e_idx == last_turn_ev_idx);
                        if (!is_unpassed_call_trigger) {
                            for (int o = 0; o < 3; ++o) {
                                if (o == s) continue;
                                sh_since_last[o] |= tbit;
                                sh_passed_hchg[o] |= tbit;
                                if (sh_riichi_at[o] >= 0) sh_passed_after_r[o] |= tbit;
                            }
                        }
                        if (!V62 && in_prefix) {
                            int base = s * 98;
                            pref[base + f29] += 0.25f;
                            if (origin == 0) pref[base + 29 + f29] += 0.25f;
                            pref[base + 95] += 1.0f / 20.0f;
                        }
                    }
                }
            } else if (b0 >= 0xC0) {
                if (e_cur >= elen) {
                    if (erow != nullptr) out_event_valid[(size_t)row * max_l + out_i] = FL_ZERO;
                    break;
                }
                uint8_t b1 = ebuf[e_cur++];
                int s = (b0 >> 4) & 3;
                int is_kd = (b0 >> 3) & 1;
                int mk = b0 & 7;
                int src_raw = (b1 >> 4) & 0xF;
                int nt = b1 & 0xF;
                uint8_t mt[4] = {0, 0, 0, 0};
                uint8_t u_face[16];
                uint8_t u_cnt[16];
                int n_u = 0;
                int nl = 0;
                int has_r = 0;
                for (int i = 0; i < nt && e_cur < elen; ++i) {
                    uint8_t f29 = ebuf[e_cur++];
                    if (nl < 4) mt[nl++] = f29;
                    if (f29 < 29) {
                        if (!V62 && in_prefix && !is_kd && s < 3 && mk < 4) pref[s * 98 + 58 + f29] += 0.25f;
                        if (f29 == 27 || f29 == 28) has_r = 1;
                        if (erow != nullptr) {
                            int found = -1;
                            for (int j = 0; j < n_u; ++j) {
                                if (u_face[j] == f29) { found = j; break; }
                            }
                            if (found >= 0) u_cnt[found]++;
                            else if (n_u < 16) { u_face[n_u] = f29; u_cnt[n_u] = 1; n_u++; }
                        }
                    }
                }
                if (erow != nullptr) {
                    for (int j = 0; j < n_u; ++j) {
                        erow[45 + u_face[j]] = Tr::from_f32((float)u_cnt[j] * 0.25f);
                    }
                }
                if (s < 3 && mk < 4) {
                    if (erow != nullptr) {
                        erow[s] = F_ONE; erow[5] = F_ONE; erow[75 + mk] = F_ONE;
                        int pf = (mk == 2 && nl > 0) ? (int)mt[nl - 1] : ((mk == 0 || mk == 1) && nl > 0 ? (int)mt[0] : -1);
                        if (pf >= 0 && pf < 29) {
                            erow[10 + pf] = F_ONE;
                            if (pf == 27 || pf == 28) erow[81] = F_ONE;
                        }
                        if (src_raw < 3) { erow[42 + src_raw] = F_ONE; erow[74] = F_ONE; }
                        if (is_kd) erow[80] = F_ONE;
                        if (has_r) erow[82] = F_ONE;
                    }

                    if (!is_kd) {
                        if (!has_m[s]) { has_m[s] = 1; fm_g[s] = (global_disc > 0) ? global_disc : 1; }
                        lm_g[s] = (global_disc > 0) ? global_disc : 1;
                        dsm[s] = 0;
                        sh_after_lm[s] = 0u;
                        sh_passed_hchg[s] = 0u;
                        if ((mk == 0 || mk == 1) && last_dt >= 0 && last_dt < 27) {
                            if (unclaimed_rc[last_dt] > 0) unclaimed_rc[last_dt]--;
                            if (last_ds >= 0 && last_ds < 3) {
                                if (last_df29 == 27) sh_uncl_r5[last_ds][0] = 0;
                                if (last_df29 == 28) sh_uncl_r5[last_ds][1] = 0;
                            }
                        }
                        if (mk == 0 || mk == 1 || mk == 2) {
                            om_pend[s] = 1;
                        }
                        if (mk == 0 && nl > 0 && mt[0] < 29) {
                            pend_pon_kuikae[s] = (int8_t)C_FACE29_TO_T27[mt[0]];
                        } else {
                            pend_pon_kuikae[s] = -1;
                        }
                        if (mk == 2) {
                            if (nl > 0 && mt[nl - 1] < 29) {
                                uint8_t added_t = C_FACE29_TO_T27[mt[nl - 1]];
                                if (added_t < 27) {
                                    uint32_t abit = 1u << added_t;
                                    for (int o = 0; o < 3; ++o) {
                                        if (o == s) continue;
                                        sh_since_last[o] |= abit;
                                        sh_passed_hchg[o] |= abit;
                                        if (sh_riichi_at[o] >= 0) sh_passed_after_r[o] |= abit;
                                    }
                                }
                            }
                            if (nl >= 4 && mt[0] < 29) {
                                uint8_t bt = C_FACE29_TO_T27[mt[0]];
                                for (int mi = 0; mi < cm_cnt[s] && mi < 4; ++mi) {
                                    if (cm_kind[s][mi] == 0 && cm_len[s][mi] > 0 && cm_faces[s][mi][0] < 29
                                        && C_FACE29_TO_T27[cm_faces[s][mi][0]] == bt) {
                                        cm_kind[s][mi] = 2; cm_len[s][mi] = (uint8_t)nl;
                                        for (int j = 0; j < 4; ++j) cm_faces[s][mi][j] = mt[j];
                                        break;
                                    }
                                }
                            }
                        } else if (cm_cnt[s] < 4) {
                            int mi = cm_cnt[s]++;
                            cm_kind[s][mi] = (uint8_t)mk;
                            cm_len[s][mi] = (uint8_t)nl;
                            for (int j = 0; j < 4; ++j) cm_faces[s][mi][j] = mt[j];
                            if (mk != 3) open_melds[s]++;
                        }
                        if (!V62 && in_prefix) {
                            int base = s * 98;
                            pref[base + 87 + mk] += 0.25f;
                            pref[base + 96] += 0.25f;
                            if (mk != 2 && meld_cnt_prefix[s] < 4) meld_cnt_prefix[s]++;
                        }
                    } else if (e_idx == last_turn_ev_idx) {
                        pend_kan_s = s;
                        pend_kan_mk = mk;
                        pend_kan_nt = nl;
                        for (int j = 0; j < nl; ++j) pend_kan_tiles[j] = mt[j];
                    }
                }
            }
            e_idx++;
        }

        if (!V62 && keep_from > 0) {
            for (int s = 0; s < 3; ++s) {
                int base = s * 98;
                if (pref[base + 93] == 0.0f && pref[base + 94] == 0.0f) {
                    pref[base + 92] = 1.0f;
                }
                int csl_kf = 13 - 3 * (int)meld_cnt_prefix[s];
                if (csl_kf < 1) csl_kf = 1;
                pref[base + 97] = (float)csl_kf / 13.0f;
            }
            pref[323] = fminf((float)keep_from / 160.0f, 2.0f);
        }

        uint8_t meld_vis_dora[3] = {0, 0, 0};
        uint8_t meld_honours[3] = {0, 0, 0};
        for (int s = 0; s < 3; ++s) {
            int mc = cm_cnt[s] < 4 ? cm_cnt[s] : 4;
            for (int mi = 0; mi < mc; ++mi) {
                int mk = cm_kind[s][mi];
                int nl = cm_len[s][mi] < 4 ? cm_len[s][mi] : 4;
                if (mk >= 4) continue;
                int pf = (mk == 2 && nl > 0) ? (int)cm_faces[s][mi][nl - 1] : ((mk == 0 || mk == 1) && nl > 0 ? (int)cm_faces[s][mi][0] : -1);
                int marked = 0;
                for (int j = 0; j < nl; ++j) {
                    uint8_t f29 = cm_faces[s][mi][j];
                    if (f29 >= 29) continue;
                    uint8_t t = C_FACE29_TO_T27[f29];
                    if (t >= 27) continue;
                    sh_melded_total[s][t]++;
                    sh_melded_kind[s][mk][t]++;
                    sh_vis_melds_tbl[t]++;
                    sh_meld_suits[s][C_SUIT_BUCKET_27[t]]++;
                    if (t >= 20) meld_honours[s] = 1;
                    meld_vis_dora[s] += sh_dora_cnt[t];
                    if (f29 == 27 || f29 == 28) {
                        sh_meld_r5[s][(f29 == 27) ? 0 : 1] = 1;
                        meld_vis_dora[s]++;
                    }
                    if (!marked && f29 == pf) { sh_called_in_meld[s][t]++; marked = 1; }
                    else { sh_consumed_in_meld[s][t]++; }
                }
                if (!V62 && mi + 1 == mc && mk == 0 && pf >= 0 && pf < 29) {
                    uint8_t pt = C_FACE29_TO_T27[pf];
                    if (pt < 27) sh_kuikae_blk[s] |= (1u << pt);
                }
            }
            if (V62 && pend_pon_kuikae[s] >= 0 && pend_pon_kuikae[s] < 27) {
                sh_kuikae_blk[s] = (1u << pend_pon_kuikae[s]);
            }
        }

        int pend_ckan_seat = -1;
        if (phase == 2 && pend_kan_s >= 0 && pend_kan_s < 3 && pend_kan_nt > 0) {
            int ks = pend_kan_s;
            int pnt = pend_kan_nt < 4 ? pend_kan_nt : 4;
            if (pend_kan_mk == 2) {
                uint8_t f29 = pend_kan_tiles[pnt - 1];
                if (f29 < 29) {
                    uint8_t t = C_FACE29_TO_T27[f29];
                    if (t < 27) {
                        sh_vis_melds_tbl[t]++;
                        meld_vis_dora[ks] += sh_dora_cnt[t];
                    }
                    if (f29 == 27 || f29 == 28) {
                        sh_meld_r5[ks][(f29 == 27) ? 0 : 1] = 1;
                        meld_vis_dora[ks]++;
                    }
                }
            } else if (pend_kan_mk == 3) {
                pend_ckan_seat = ks;
                for (int j = 0; j < pnt; ++j) {
                    uint8_t f29 = pend_kan_tiles[j];
                    if (f29 >= 29) continue;
                    uint8_t t = C_FACE29_TO_T27[f29];
                    if (t < 27) {
                        sh_vis_melds_tbl[t]++;
                        meld_vis_dora[ks] += sh_dora_cnt[t];
                    }
                    if (f29 == 27 || f29 == 28) {
                        sh_meld_r5[ks][(f29 == 27) ? 0 : 1] = 1;
                        meld_vis_dora[ks]++;
                    }
                }
            }
        }

        sh_table_kita = sh_kita_cnt[0] + sh_kita_cnt[1] + sh_kita_cnt[2] + pending_k_cnt;
        for (int t = 0; t < 27; ++t) {
            int v = (int)sh_own_cnt[t] + (int)unclaimed_rc[t] + (int)sh_vis_melds_tbl[t] + (int)sh_dora_ind[t];
            if (t == 23) v += (int)sh_table_kita;
            int u = 4 - v;
            sh_unknown[t] = (uint8_t)(u < 0 ? 0 : (u > 4 ? 4 : u));
        }

        // Write global_ctx [40] (or [48] in V6.2)
        const int G_DIM = V62 ? 48 : 40;
        const int OC_DIM = V62 ? 48 : 40;
        FeatT* g = out_global_ctx + (size_t)row * G_DIM;
        if (rw < 3) g[rw] = F_ONE;
        if (kyoku0 < 3) g[3 + kyoku0] = F_ONE;
        g[6] = Tr::from_f32(((float)rw * 3.0f + (float)kyoku0) / 5.0f);
        bool is_al = (rw == 1 && kyoku0 == 2) || rw >= 2;
        bool is_s2p = (rw == 1 && kyoku0 >= 1) || rw >= 2;
        if (is_al) g[7] = F_ONE;
        if (is_s2p) g[8] = F_ONE;
        if (under_40k) g[9] = F_ONE;
        g[10] = Tr::from_f32((float)honba / 5.0f);
        g[11] = Tr::from_f32((float)sticks / 5.0f);
        g[12] = Tr::from_f16_bits(pot_bonus_bits);
        g[13] = Tr::from_f32((float)live_wall / 55.0f);
        if (live_wall <= 12) g[14] = F_ONE;
        if (live_wall <= 6) g[15] = F_ONE;
        g[16] = Tr::from_f32((float)n_dora_ind / 5.0f);
        g[17] = Tr::from_f32((float)sh_kita_cnt[0] / 4.0f);
        g[18] = Tr::from_f32((float)sh_table_kita / 4.0f);
        if (rule_tz) g[19] = F_ONE;
        if (rule_h200) g[20] = F_ONE;
        if (rule_kr) g[21] = F_ONE;
        if (dom_alt) g[22] = F_ONE;
        if (phase == 2) g[23] = F_ONE;
        if (phase == 1) g[24] = F_ONE;
        if (self_r == 2) g[25] = F_ONE;
        if (self_r == 1) g[26] = F_ONE;
        int self_sr = (sh_riichi_at[0] >= 0 && disc_cnt[0] > sh_riichi_at[0]) ? (disc_cnt[0] - sh_riichi_at[0]) : 0;
        g[27] = Tr::from_f32(fminf((float)self_sr / 20.0f, 2.0f));
        g[28] = Tr::from_f32((float)cm_cnt[0] / 4.0f);
        if (self_open) g[29] = F_ONE;
        if (dealer == 0) g[30] = F_ONE;
        g[31] = Tr::from_f16_bits(load_u16_le(hdr + 27));
        if (self_rank < 3) g[32 + self_rank] = F_ONE;
        g[35] = Tr::from_f32(fminf((float)disc_cnt[0] / 20.0f, 2.0f));
        g[36] = Tr::from_f32((float)(streak[0] < 8 ? streak[0] : 8) / 8.0f);
        g[37] = Tr::from_f32((float)(sh_meld_r5[0][0] + sh_meld_r5[0][1]) / 2.0f);
        if (is_kw) g[38] = F_ONE;
        if (is_kanw) g[39] = F_ONE;

        int32_t v62_scores[3] = {0, 0, 0};
        int v62_actor_rel = 0;
        if (V62) {
            for (int s = 0; s < 3; ++s) {
                v62_scores[s] = (int32_t)load_i16_le(hdr + 198 + s * 2) * 100;
            }
            v62_actor_rel = (int)(hdr[204] & 3u);
            int unseen_dora = (int)sh_unk_red[0] + (int)sh_unk_red[1];
            int own_hand_dora = (int)sh_own_r5[0] + (int)sh_own_r5[1];
            for (int t = 0; t < 27; ++t) {
                unseen_dora += (int)sh_unknown[t] * (int)sh_dora_cnt[t];
                own_hand_dora += (int)sh_own_cnt[t] * (int)sh_dora_cnt[t];
            }
            int own_kita_dora = (int)sh_kita_cnt[0] * (1 + (int)sh_dora_cnt[23]);
            g[40] = Tr::from_f32(fminf((float)unseen_dora / 12.0f, 2.0f));
            g[41] = Tr::from_f32((float)sh_unknown[23] / 4.0f);
            g[42] = Tr::from_f32((float)sh_dora_cnt[23] / 4.0f);
            g[43] = Tr::from_f32(fminf((float)(own_hand_dora + (int)meld_vis_dora[0] + own_kita_dora) / 12.0f, 2.0f));
            g[44] = Tr::from_f32(clampf((float)(12000 - v62_scores[0]) / 12000.0f, 0.0f, 1.5f));
            g[45] = Tr::from_f32(clampf((float)(40000 - v62_scores[0]) / 20000.0f, -2.0f, 2.5f));
            g[46] = Tr::from_f32((float)seat_draws_left((int)live_wall, v62_actor_rel, 0) / 19.0f);
            if (sh_river_cnt[1][23] > 0 || sh_river_cnt[2][23] > 0) g[47] = F_ONE;
        }

        uint8_t opp_r[2] = { (uint8_t)(hdr[8] & 3), (uint8_t)(hdr[9] & 3) };
        int all_r[3] = { self_r != 0, opp_r[0] != 0, opp_r[1] != 0 };

        for (int oi = 0; oi < 2; ++oi) {
            int s = oi + 1;
            uint8_t om = hdr[8 + oi];
            uint8_t o_rk = (om >> 2) & 3;
            uint8_t sv = (om >> 4) & 1;
            sh_sv[oi] = sv;
            out_shanten_valid[(size_t)row * 2 + oi] = sv;
            if ((om >> 5) & 1) out_tenpai_target[(size_t)row * 2 + oi] = FL_ONE;
            out_shanten_target[(size_t)row * 2 + oi] = (IdxT)hdr[10 + oi];
            FeatT* oc = out_opp_ctx + ((size_t)row * 2 + oi) * OC_DIM;
            if (opp_r[oi] < 3) oc[opp_r[oi]] = F_ONE;
            oc[3] = Tr::from_f32((float)cm_cnt[s] / 4.0f);
            oc[4] = Tr::from_f32((float)open_melds[s] / 4.0f);
            oc[5] = Tr::from_f32(fminf((float)disc_cnt[s] / 20.0f, 2.0f));
            int csl = 13 - 3 * ((int)cm_cnt[s] + (pend_ckan_seat == s ? 1 : 0));
            int csl_clamped = (csl > 1) ? csl : 1;
            sh_cslots[oi] = (uint8_t)csl_clamped;
            oc[6] = Tr::from_f32((float)csl_clamped / 13.0f);
            int sr = (sh_riichi_at[s] >= 0 && disc_cnt[s] > sh_riichi_at[s]) ? (disc_cnt[s] - sh_riichi_at[s]) : 0;
            oc[7] = Tr::from_f32(fminf((float)sr / 20.0f, 2.0f));
            oc[8] = Tr::from_f32((float)(streak[s] < 8 ? streak[s] : 8) / 8.0f);
            if (dealer == s) oc[9] = F_ONE;
            int o_cnt = 0;
            for (int o = 0; o < 3; ++o) if (o != s && all_r[o]) o_cnt++;
            oc[10] = Tr::from_f32((float)o_cnt / 2.0f);
            if (meld_honours[s]) oc[11] = F_ONE;
            if (riichi_tsumo[s]) oc[12] = F_ONE;
            if (rec_len[s] > 0) {
                int rh = 0;
                for (int k = 0; k < rec_len[s]; ++k) rh += rec_buf[s][k];
                oc[13] = Tr::from_f32((float)rh / (float)rec_len[s]);
                oc[14] = Tr::from_f32((float)rec_len[s] / 6.0f);
            }
            for (int k = 0; k < 9; ++k) {
                oc[C_SCORE_COLS[k]] = Tr::from_f16_bits(load_u16_le(hdr + 29 + (oi * 9 + k) * 2));
            }
            if (o_rk < 3) oc[18 + o_rk] = F_ONE;
            if ((om >> 6) & 1) oc[27] = F_ONE;
            oc[28] = Tr::from_f32((float)(sh_meld_r5[s][0] + sh_meld_r5[s][1]) / 2.0f);
            oc[29] = Tr::from_f32((float)(sh_river_r5[s][0] + sh_river_r5[s][1]) / 2.0f);
            oc[30] = Tr::from_f32(fminf((float)meld_vis_dora[s] / 8.0f, 2.0f));
            int k_han = (int)sh_kita_cnt[s] * (1 + (int)sh_dora_cnt[23]);
            oc[31] = Tr::from_f32((float)sh_kita_cnt[s] / 4.0f);
            oc[32] = Tr::from_f32(fminf((float)k_han / 8.0f, 2.0f));
            oc[33] = Tr::from_f32(fminf((float)(meld_vis_dora[s] + k_han) / 12.0f, 2.0f));
            oc[34] = Tr::from_f32(fminf((float)fm_g[s] / 55.0f, 2.0f));
            oc[35] = Tr::from_f32(fminf((float)lm_g[s] / 55.0f, 2.0f));
            oc[36] = Tr::from_f32(fminf((float)dsm[s] / 20.0f, 2.0f));
            oc[37] = Tr::from_f32(fminf((float)fk_g[s] / 55.0f, 2.0f));
            oc[38] = Tr::from_f32(fminf((float)lk_g[s] / 55.0f, 2.0f));
            oc[39] = Tr::from_f32(fminf((float)dsk[s] / 20.0f, 2.0f));
            if (V62) {
                int other_opp = 3 - s;
                oc[40] = Tr::from_f32(clampf((float)(12000 - v62_scores[s]) / 12000.0f, 0.0f, 1.5f));
                oc[41] = Tr::from_f32(clampf((float)(40000 - v62_scores[s]) / 20000.0f, -2.0f, 2.5f));
                if (sh_river_cnt[s][23] > 0) oc[42] = F_ONE;
                if (sh_after_own_r[s] & (1u << 23)) oc[43] = F_ONE;
                oc[44] = Tr::from_f32(fminf((float)streak[s] / 18.0f, 1.5f));
                oc[45] = Tr::from_f32((float)seat_draws_left((int)live_wall, v62_actor_rel, s) / 19.0f);
                oc[46] = Tr::from_f32(clampf((float)(v62_scores[s] - v62_scores[other_opp]) / 25000.0f, -2.0f, 2.0f));
                if (pend_kita_actor == s) oc[47] = F_ONE;
            }
        }
    }

    // Warp 1 (all 32 threads tid 32..63): parallel var_blob scatter concurrently with Thread 0!
    if (tid >= 32) {
        const int lane = tid - 32;
        const FeatT F_ONE = Tr::one_feat();
        const FlagT FL_ONE = Tr::one_flag();
        const uint8_t ron_present = (hdr[0] >> 1) & 1;

        const uint8_t* vb;
        uint32_t v_end;
        if (var_offs != nullptr) {
            uint32_t var_cap = (uint32_t)var_stride;
            uint32_t v_start = var_offs[row];
            uint32_t v_end_abs = var_offs[row + 1];
            if (v_start > var_cap) v_start = var_cap;
            if (v_end_abs > var_cap) v_end_abs = var_cap;
            vb = var_data + v_start;
            v_end = (v_end_abs >= v_start) ? (v_end_abs - v_start) : 0u;
        } else {
            vb = var_data + (size_t)row * (size_t)var_stride;
            int vl = var_lens[row];
            if (vl < 0) vl = 0;
            if (vl > var_stride) vl = var_stride;
            v_end = (uint32_t)vl;
        }

        uint32_t vp = 0;
        if (vp < v_end) {
            int w = (int)vb[vp++];
            uint32_t w_avail = (v_end - vp < (uint32_t)w) ? (v_end - vp) : (uint32_t)w;
            int w_lim = ((int)w_avail < max_k) ? (int)w_avail : max_k;
            for (int ci = lane; ci < w_lim; ci += 32) {
                uint8_t code = vb[vp + ci];
                uint8_t f29 = code & 0x3F;
                if (f29 < 29) {
                    uint8_t rdecl = (code >> 6) & 1;
                    uint8_t t27 = C_FACE29_TO_T27[f29];
                    if (t27 < 27) {
                        FeatT* c = out_candidates + ((size_t)row * max_k + ci) * 29;
                        c[t27] = F_ONE;
                        if (f29 == 27 || f29 == 28) c[27] = F_ONE;
                        if (rdecl) c[28] = F_ONE;
                        out_cand_valid[(size_t)row * max_k + ci] = 1;
                        out_ron_valid[((size_t)row * max_k + ci) * 2 + 0] = ron_present;
                        out_ron_valid[((size_t)row * max_k + ci) * 2 + 1] = ron_present;
                    }
                }
            }
            vp += w_avail;

            if (vp < v_end) {
                int nr = (int)vb[vp++];
                uint32_t nr_avail = (v_end - vp < (uint32_t)nr) ? (v_end - vp) : (uint32_t)nr;
                for (int i = lane; i < (int)nr_avail; i += 32) {
                    int flat = (int)vb[vp + i];
                    int ci = flat >> 1;
                    int oi = flat & 1;
                    if (ci >= 0 && ci < max_k) {
                        out_ron_target[((size_t)row * max_k + ci) * 2 + oi] = FL_ONE;
                    }
                }
                vp += nr_avail;

                if (v_end - vp >= 7u) {
                    const uint8_t* cm = vb + vp;
                    vp += 7u;
                    uint64_t mask54 = (uint64_t)cm[0]
                                    | ((uint64_t)cm[1] << 8)
                                    | ((uint64_t)cm[2] << 16)
                                    | ((uint64_t)cm[3] << 24)
                                    | ((uint64_t)cm[4] << 32)
                                    | ((uint64_t)cm[5] << 40)
                                    | ((uint64_t)(cm[6] & 0x3Fu) << 48);
                    int nnz = __popcll(mask54);
                    uint32_t n_cb = (uint32_t)((nnz * 2 + 7) / 8);
                    if (v_end - vp >= n_cb) {
                        const uint8_t* cbytes = vb + vp;
                        vp += n_cb;
                        IdxT* ct_r = out_count_target + (size_t)row * 54;
                        for (int flat = lane; flat < 54; flat += 32) {
                            if ((mask54 >> flat) & 1ULL) {
                                int idx_nz = __popcll(mask54 & ((1ULL << flat) - 1ULL));
                                int bp2 = idx_nz * 2;
                                int val = ((cbytes[bp2 >> 3] >> (bp2 & 7)) & 3) + 1;
                                ct_r[flat] = (IdxT)val;
                            }
                        }

                        if (vp < v_end) {
                            int nw = (int)vb[vp++];
                            uint32_t nw_avail = (v_end - vp < (uint32_t)nw) ? (v_end - vp) : (uint32_t)nw;
                            FlagT* wt_r = out_wait_target + (size_t)row * 54;
                            for (int i = lane; i < (int)nw_avail; i += 32) {
                                int flat = (int)vb[vp + i];
                                if (flat < 54) wt_r[flat] = FL_ONE;
                            }
                            vp += nw_avail;

                            if (vp < v_end) {
                                int ns = (int)vb[vp++];
                                int ns_avail = ((int)((v_end - vp) / 2u) < ns) ? (int)((v_end - vp) / 2u) : ns;
                                for (int idx = lane; idx < ns_avail * 7; idx += 32) {
                                    int k = idx / 7;
                                    int sh = idx % 7;
                                    int slot = (int)vb[vp + k * 2];
                                    uint8_t smask = vb[vp + k * 2 + 1];
                                    if (slot < 58) {
                                        size_t base = ((size_t)row * 58 + slot) * 7;
                                        if (sh == 0 && out_shape_valid != nullptr) {
                                            out_shape_valid[(size_t)row * 58 + slot] = 1;
                                        }
                                        if ((smask >> sh) & 1) out_shape_target[base + sh] = FL_ONE;
                                    }
                                }
                                vp += (uint32_t)(ns_avail * 2);

                                if (vp < v_end) {
                                    int nwin = (int)vb[vp++];
                                    int nw_rec = ((int)((v_end - vp) / 7u) < nwin) ? (int)((v_end - vp) / 7u) : nwin;
                                    for (int i = 0; i < nw_rec; ++i) {
                                        const uint8_t* rec = vb + vp + i * 7;
                                        int ws = (int)rec[0];
                                        if (ws < 116) {
                                            size_t widx = (size_t)row * 116 + ws;
                                            if (lane == 0) {
                                                out_base_win_target[widx] = FL_ONE;
                                                out_han_target[widx] = (IdxT)rec[1];
                                                if (out_han_valid != nullptr) out_han_valid[widx] = 1;
                                                uint8_t fu_code = (rec[6] >> 5) & 7;
                                                if (fu_code < 7) {
                                                    out_fu_target[widx] = (IdxT)fu_code;
                                                    out_fu_valid[widx] = 1;
                                                }
                                            }
                                            uint64_t ym = (uint64_t)rec[2]
                                                        | ((uint64_t)rec[3] << 8)
                                                        | ((uint64_t)rec[4] << 16)
                                                        | ((uint64_t)rec[5] << 24)
                                                        | ((uint64_t)(rec[6] & 0x1F) << 32);
                                            size_t ybase = widx * 35;
                                            for (int y = lane; y < 35; y += 32) {
                                                if (out_yaku_valid != nullptr) out_yaku_valid[ybase + y] = 1;
                                                if ((ym >> y) & 1ULL) out_yaku_target[ybase + y] = FL_ONE;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: Coalesced parallel flush of prefix, opp_hist, and base_win_valid (before reusing s_stage for tiles)
    if (!V62 && out_prefix != nullptr && sh_pref_active) {
        FeatT* pref_dst = out_prefix + (size_t)row * 326;
        for (int i = tid; i < 326; i += 64) {
            pref_dst[i] = Tr::from_f32(s_stage.pref[i]);
        }
    }
    if (style_mode != 2) {
        const uint8_t* hsrc = (style_mode == 1 && style_priors != nullptr)
            ? (style_priors + (size_t)row * 128) : (hdr + 70);
        FeatT val = Tr::from_f16_bits(load_u16_le(hsrc + tid * 2));
        out_opp_hist[(size_t)row * 64 + tid] = val;
    }
    if (tid < 58) {
        if (sh_sv[0]) out_base_win_valid[((size_t)row * 2 + 0) * 58 + tid] = 1;
        if (sh_sv[1]) out_base_win_valid[((size_t)row * 2 + 1) * 58 + tid] = 1;
    }
    __syncthreads();

    // Phase 3: SMEM-staged tile feature scatter + 100% coalesced uint4 (16 B) global writeback!
    auto fill_one_tile = [&](int oi, int t, FeatT* tr) {
        const FeatT F_ONE = Tr::one_feat();
        int s = oi + 1;
        int seat_wind = (s + 3 - (int)sh_dealer) % 3;
        int u = (int)sh_unknown[t];
        int u_cap = (u < (int)sh_cslots[oi]) ? u : (int)sh_cslots[oi];
        if (u_cap > 4) u_cap = 4;
        if (u_cap < 0) u_cap = 0;
        uint8_t* csup = s_cs_buf + (oi * 27 + t) * 5;
        for (int c = 0; c <= u_cap; ++c) csup[c] = 1;

        uint32_t tbit = 1u << t;
        if (t < 18) { tr[0] = F_ONE; tr[2 + (t % 9)] = F_ONE; }
        else if (t == 18) { tr[1] = F_ONE; tr[2] = F_ONE; }
        else if (t == 19) { tr[1] = F_ONE; tr[10] = F_ONE; }
        else if (t < 23) { tr[11] = F_ONE; }
        else if (t == 23) { tr[12] = F_ONE; }
        else { tr[13] = F_ONE; }
        if (t == 20 + seat_wind) tr[14] = F_ONE;
        if (t == 20 + (int)sh_rw) tr[15] = F_ONE;
        tr[16] = Tr::from_f32((float)sh_dora_cnt[t] / 4.0f);
        tr[17] = Tr::from_f32((float)u / 4.0f);
        if (u == 0) tr[18] = F_ONE;
        if (u == 1) tr[19] = F_ONE;
        const int ds[4] = {-2, -1, 1, 2};
        for (int di = 0; di < 4; ++di) {
            int nt = near_27(t, ds[di]);
            if (nt >= 0) {
                tr[20 + di] = Tr::from_f32((float)sh_unknown[nt] / 4.0f);
                if (sh_river_cnt[s][nt] > 0) tr[49 + di] = F_ONE;
            }
        }
        tr[24] = Tr::from_f32((float)sh_own_cnt[t] / 4.0f);
        int pv = 4 - u - (int)sh_own_cnt[t];
        tr[25] = Tr::from_f32((float)(pv > 0 ? pv : 0) / 4.0f);
        tr[26] = Tr::from_f32((float)sh_dora_ind[t] / 4.0f);
        tr[27] = Tr::from_f32((float)sh_river_cnt[s][t] / 4.0f);
        if (sh_hand_cut[s] & tbit) tr[28] = F_ONE;
        if (sh_draw_cut[s] & tbit) tr[29] = F_ONE;
        if (sh_ep[s][t] >= 0) {
            tr[30] = Tr::from_f32(fminf((float)(sh_ep[s][t] + 1) / 20.0f, 2.0f));
            if (sh_ep[s][t] < 5) tr[31] = F_ONE;
        }
        if (sh_lp[s][t] >= 0) tr[32] = Tr::from_f32(fminf((float)(sh_lp[s][t] + 1) / 20.0f, 2.0f));
        if (sh_eg[s][t] >= 0) tr[33] = Tr::from_f32(fminf((float)sh_eg[s][t] / 55.0f, 2.0f));
        if (sh_lg[s][t] >= 0) tr[34] = Tr::from_f32(fminf((float)sh_lg[s][t] / 55.0f, 2.0f));
        if (sh_after_own_r[s] & tbit) tr[35] = F_ONE;
        if (sh_passed_after_r[s] & tbit) tr[36] = F_ONE;
        if (sh_since_last[s] & tbit) tr[37] = F_ONE;
        if (sh_passed_hchg[s] & tbit) tr[38] = F_ONE;
        if (sh_riichi_at[s] >= 0 && (sh_passed_pre_r[s] & tbit)) tr[39] = F_ONE;
        if (sh_before_fm[s] & tbit) tr[40] = F_ONE;
        if (sh_after_fm[s] & tbit) tr[41] = F_ONE;
        if (sh_after_lm[s] & tbit) tr[42] = F_ONE;
        if (sh_after_lk[s] & tbit) tr[43] = F_ONE;
        int oth_r = (int)sh_river_cnt[0][t] + (int)sh_river_cnt[1][t] + (int)sh_river_cnt[2][t] - (int)sh_river_cnt[s][t];
        tr[44] = Tr::from_f32((float)oth_r / 4.0f);
        if (t < 18) {
            int ex = 0, hi = 0;
            int m3 = near_27(t, -3);
            if (m3 >= 0) {
                ex++;
                if (sh_river_cnt[s][m3] > 0 || (sh_passed_after_r[s] & (1u << m3))) { tr[45] = F_ONE; hi++; }
            }
            int p3 = near_27(t, 3);
            if (p3 >= 0) {
                ex++;
                if (sh_river_cnt[s][p3] > 0 || (sh_passed_after_r[s] & (1u << p3))) { tr[46] = F_ONE; hi++; }
            }
            if (ex > 0 && hi == ex) tr[47] = F_ONE;
            if (hi > 0 && hi < ex) tr[48] = F_ONE;
        }
        const int bases[3] = {53, 60, 67};
        const int ancs[3] = {sh_riichi_tile[s], sh_last_hand[s], sh_last_meld_d[s]};
        for (int k = 0; k < 3; ++k) {
            int a = ancs[k];
            if (a >= 0) {
                if (t < 18 && a < 18 && (t / 9) == (a / 9)) {
                    int diff = (t % 9) - (a % 9);
                    if (diff >= -3 && diff <= 3) tr[bases[k] + diff + 3] = F_ONE;
                } else if (t >= 18 && t == a) {
                    tr[bases[k] + 3] = F_ONE;
                }
            }
        }
        tr[74] = Tr::from_f32((float)sh_melded_total[s][t] / 4.0f);
        for (int mk = 0; mk < 4; ++mk) tr[75 + mk] = Tr::from_f32((float)sh_melded_kind[s][mk][t] / 4.0f);
        int msum = sh_meld_suits[s][0] + sh_meld_suits[s][1] + sh_meld_suits[s][2] + sh_meld_suits[s][3];
        int rsum = sh_river_suits[s][0] + sh_river_suits[s][1] + sh_river_suits[s][2] + sh_river_suits[s][3];
        uint8_t sb = C_SUIT_BUCKET_27[t];
        tr[79] = Tr::from_f32((float)sh_meld_suits[s][sb] / (float)(msum > 0 ? msum : 1));
        tr[80] = Tr::from_f32((float)sh_river_suits[s][sb] / (float)(rsum > 0 ? rsum : 1));
        tr[81] = Tr::from_f32((float)sh_vis_melds_tbl[t] / 4.0f);
        tr[82] = Tr::from_f32((float)sh_called_in_meld[s][t] / 4.0f);
        tr[83] = Tr::from_f32((float)sh_consumed_in_meld[s][t] / 4.0f);
        if (sh_kuikae_blk[s] & tbit) tr[84] = F_ONE;
        if (t == 23) {
            tr[85] = Tr::from_f32((float)sh_kita_cnt[s] / 4.0f);
            tr[86] = Tr::from_f32((float)sh_table_kita / 4.0f);
        }
        if (t == 4 || t == 13) {
            int su = (t == 4) ? 0 : 1;
            if (sh_unk_red[su]) tr[87] = F_ONE;
            if (sh_own_r5[su]) tr[88] = F_ONE;
            if (sh_meld_r5[s][su]) tr[89] = F_ONE;
            if (sh_river_r5[s][su]) tr[90] = F_ONE;
            if (sh_river_r5_h[s][su]) tr[91] = F_ONE;
            int ov = sh_ind_r5[su];
            for (int o = 0; o < 3; ++o) if (o != s && (sh_meld_r5[o][su] || sh_uncl_r5[o][su])) ov = 1;
            if (ov) tr[92] = F_ONE;
        }
        if (sh_after_fk[s] & tbit) tr[93] = F_ONE;
        if (sh_before_fk[s] & tbit) tr[94] = F_ONE;
        if (sh_post_k_hc[s] & tbit) tr[95] = F_ONE;
    };

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    if (COMPACT) {
        // FP16: all 54 * 96 * 2 B = 10,368 B = 648 uint4 fit in SMEM at once -> 54 threads in 1 pass!
        for (int i = tid; i < 648; i += 64) s_stage.tile_v4[i] = zero4;
        __syncthreads();
        if (tid < 54) {
            fill_one_tile(tid / 27, tid % 27, reinterpret_cast<FeatT*>(s_stage.tile_v4) + tid * 96);
        }
        __syncthreads();
        uint4* dst4 = reinterpret_cast<uint4*>(out_tiles + (size_t)row * 5184);
        for (int i = tid; i < 648; i += 64) dst4[i] = s_stage.tile_v4[i];
    } else {
        // FP32: stage 1 opponent at a time (27 * 96 * 4 B = 10,368 B = 648 uint4) for high SM occupancy!
        for (int oi = 0; oi < 2; ++oi) {
            for (int i = tid; i < 648; i += 64) s_stage.tile_v4[i] = zero4;
            __syncthreads();
            if (tid < 27) {
                fill_one_tile(oi, tid, reinterpret_cast<FeatT*>(s_stage.tile_v4) + tid * 96);
            }
            __syncthreads();
            uint4* dst4 = reinterpret_cast<uint4*>(out_tiles + ((size_t)row * 2 + oi) * 2592);
            for (int i = tid; i < 648; i += 64) dst4[i] = s_stage.tile_v4[i];
            if (oi == 0) __syncthreads();
        }
    }
    uint8_t* cs_dst = out_count_support + (size_t)row * 270;
    for (int i = tid; i < 270; i += 64) cs_dst[i] = s_cs_buf[i];
}

extern "C" __global__ __launch_bounds__(64) void decode_compact_v5_sanma_fp32_kernel(
    const uint8_t* __restrict__ headers,
    const uint8_t* __restrict__ style_priors,
    const uint8_t* __restrict__ ev_data,
    const uint32_t* __restrict__ ev_offs,
    const int32_t* __restrict__ ev_lens,
    int ev_stride,
    const uint8_t* __restrict__ var_data,
    const uint32_t* __restrict__ var_offs,
    const int32_t* __restrict__ var_lens,
    int var_stride,
    int N, int max_l, int max_k, int style_mode, int window,
    float* __restrict__ out_tiles,
    float* __restrict__ out_global_ctx,
    float* __restrict__ out_opp_ctx,
    float* __restrict__ out_events,
    float* __restrict__ out_event_valid,
    float* __restrict__ out_prefix,
    float* __restrict__ out_candidates,
    uint8_t* __restrict__ out_cand_valid,
    float* __restrict__ out_opp_hist,
    int64_t* __restrict__ out_count_target,
    uint8_t* __restrict__ out_count_support,
    float* __restrict__ out_wait_target,
    float* __restrict__ out_tenpai_target,
    int64_t* __restrict__ out_shanten_target,
    uint8_t* __restrict__ out_shanten_valid,
    float* __restrict__ out_ron_target,
    uint8_t* __restrict__ out_ron_valid,
    float* __restrict__ out_shape_target,
    uint8_t* __restrict__ out_shape_valid,
    float* __restrict__ out_base_win_target,
    uint8_t* __restrict__ out_base_win_valid,
    float* __restrict__ out_yaku_target,
    uint8_t* __restrict__ out_yaku_valid,
    int64_t* __restrict__ out_han_target,
    uint8_t* __restrict__ out_han_valid,
    int64_t* __restrict__ out_fu_target,
    uint8_t* __restrict__ out_fu_valid,
    float* __restrict__ out_inv_prob
) {
    decode_compact_v5_sanma_impl<false, false>(
        headers, style_priors, ev_data, ev_offs, ev_lens, ev_stride,
        var_data, var_offs, var_lens, var_stride,
        N, max_l, max_k, style_mode, window,
        out_tiles, out_global_ctx, out_opp_ctx, out_events, out_event_valid,
        out_prefix, out_candidates, out_cand_valid, out_opp_hist,
        out_count_target, out_count_support, out_wait_target, out_tenpai_target,
        out_shanten_target, out_shanten_valid, out_ron_target, out_ron_valid,
        out_shape_target, out_shape_valid, out_base_win_target, out_base_win_valid,
        out_yaku_target, out_yaku_valid, out_han_target, out_han_valid,
        out_fu_target, out_fu_valid, out_inv_prob
    );
}

extern "C" __global__ __launch_bounds__(64) void decode_compact_v5_sanma_compact_kernel(
    const uint8_t* __restrict__ headers,
    const uint8_t* __restrict__ style_priors,
    const uint8_t* __restrict__ ev_data,
    const uint32_t* __restrict__ ev_offs,
    const int32_t* __restrict__ ev_lens,
    int ev_stride,
    const uint8_t* __restrict__ var_data,
    const uint32_t* __restrict__ var_offs,
    const int32_t* __restrict__ var_lens,
    int var_stride,
    int N, int max_l, int max_k, int style_mode, int window,
    uint16_t* __restrict__ out_tiles,
    uint16_t* __restrict__ out_global_ctx,
    uint16_t* __restrict__ out_opp_ctx,
    uint16_t* __restrict__ out_events,
    uint8_t* __restrict__ out_event_valid,
    uint16_t* __restrict__ out_prefix,
    uint16_t* __restrict__ out_candidates,
    uint8_t* __restrict__ out_cand_valid,
    uint16_t* __restrict__ out_opp_hist,
    uint8_t* __restrict__ out_count_target,
    uint8_t* __restrict__ out_count_support,
    uint8_t* __restrict__ out_wait_target,
    uint8_t* __restrict__ out_tenpai_target,
    uint8_t* __restrict__ out_shanten_target,
    uint8_t* __restrict__ out_shanten_valid,
    uint8_t* __restrict__ out_ron_target,
    uint8_t* __restrict__ out_ron_valid,
    uint8_t* __restrict__ out_shape_target,
    uint8_t* __restrict__ out_shape_valid,
    uint8_t* __restrict__ out_base_win_target,
    uint8_t* __restrict__ out_base_win_valid,
    uint8_t* __restrict__ out_yaku_target,
    uint8_t* __restrict__ out_yaku_valid,
    uint8_t* __restrict__ out_han_target,
    uint8_t* __restrict__ out_han_valid,
    uint8_t* __restrict__ out_fu_target,
    uint8_t* __restrict__ out_fu_valid,
    float* __restrict__ out_inv_prob
) {
    decode_compact_v5_sanma_impl<true, false>(
        headers, style_priors, ev_data, ev_offs, ev_lens, ev_stride,
        var_data, var_offs, var_lens, var_stride,
        N, max_l, max_k, style_mode, window,
        out_tiles, out_global_ctx, out_opp_ctx, out_events, out_event_valid,
        out_prefix, out_candidates, out_cand_valid, out_opp_hist,
        out_count_target, out_count_support, out_wait_target, out_tenpai_target,
        out_shanten_target, out_shanten_valid, out_ron_target, out_ron_valid,
        out_shape_target, out_shape_valid, out_base_win_target, out_base_win_valid,
        out_yaku_target, out_yaku_valid, out_han_target, out_han_valid,
        out_fu_target, out_fu_valid, out_inv_prob
    );
}

extern "C" __global__ __launch_bounds__(64) void decode_compact_v5_sanma_v62_fp32_kernel(
    const uint8_t* __restrict__ headers,
    const uint8_t* __restrict__ style_priors,
    const uint8_t* __restrict__ ev_data,
    const uint32_t* __restrict__ ev_offs,
    const int32_t* __restrict__ ev_lens,
    int ev_stride,
    const uint8_t* __restrict__ var_data,
    const uint32_t* __restrict__ var_offs,
    const int32_t* __restrict__ var_lens,
    int var_stride,
    int N, int max_l, int max_k, int style_mode, int window,
    float* __restrict__ out_tiles,
    float* __restrict__ out_global_ctx,
    float* __restrict__ out_opp_ctx,
    float* __restrict__ out_events,
    float* __restrict__ out_event_valid,
    float* __restrict__ out_prefix,
    float* __restrict__ out_candidates,
    uint8_t* __restrict__ out_cand_valid,
    float* __restrict__ out_opp_hist,
    int64_t* __restrict__ out_count_target,
    uint8_t* __restrict__ out_count_support,
    float* __restrict__ out_wait_target,
    float* __restrict__ out_tenpai_target,
    int64_t* __restrict__ out_shanten_target,
    uint8_t* __restrict__ out_shanten_valid,
    float* __restrict__ out_ron_target,
    uint8_t* __restrict__ out_ron_valid,
    float* __restrict__ out_shape_target,
    uint8_t* __restrict__ out_shape_valid,
    float* __restrict__ out_base_win_target,
    uint8_t* __restrict__ out_base_win_valid,
    float* __restrict__ out_yaku_target,
    uint8_t* __restrict__ out_yaku_valid,
    int64_t* __restrict__ out_han_target,
    uint8_t* __restrict__ out_han_valid,
    int64_t* __restrict__ out_fu_target,
    uint8_t* __restrict__ out_fu_valid,
    float* __restrict__ out_inv_prob
) {
    decode_compact_v5_sanma_impl<false, true>(
        headers, style_priors, ev_data, ev_offs, ev_lens, ev_stride,
        var_data, var_offs, var_lens, var_stride,
        N, max_l, max_k, style_mode, window,
        out_tiles, out_global_ctx, out_opp_ctx, out_events, out_event_valid,
        out_prefix, out_candidates, out_cand_valid, out_opp_hist,
        out_count_target, out_count_support, out_wait_target, out_tenpai_target,
        out_shanten_target, out_shanten_valid, out_ron_target, out_ron_valid,
        out_shape_target, out_shape_valid, out_base_win_target, out_base_win_valid,
        out_yaku_target, out_yaku_valid, out_han_target, out_han_valid,
        out_fu_target, out_fu_valid, out_inv_prob
    );
}

extern "C" __global__ __launch_bounds__(64) void decode_compact_v5_sanma_v62_compact_kernel(
    const uint8_t* __restrict__ headers,
    const uint8_t* __restrict__ style_priors,
    const uint8_t* __restrict__ ev_data,
    const uint32_t* __restrict__ ev_offs,
    const int32_t* __restrict__ ev_lens,
    int ev_stride,
    const uint8_t* __restrict__ var_data,
    const uint32_t* __restrict__ var_offs,
    const int32_t* __restrict__ var_lens,
    int var_stride,
    int N, int max_l, int max_k, int style_mode, int window,
    uint16_t* __restrict__ out_tiles,
    uint16_t* __restrict__ out_global_ctx,
    uint16_t* __restrict__ out_opp_ctx,
    uint16_t* __restrict__ out_events,
    uint8_t* __restrict__ out_event_valid,
    uint16_t* __restrict__ out_prefix,
    uint16_t* __restrict__ out_candidates,
    uint8_t* __restrict__ out_cand_valid,
    uint16_t* __restrict__ out_opp_hist,
    uint8_t* __restrict__ out_count_target,
    uint8_t* __restrict__ out_count_support,
    uint8_t* __restrict__ out_wait_target,
    uint8_t* __restrict__ out_tenpai_target,
    uint8_t* __restrict__ out_shanten_target,
    uint8_t* __restrict__ out_shanten_valid,
    uint8_t* __restrict__ out_ron_target,
    uint8_t* __restrict__ out_ron_valid,
    uint8_t* __restrict__ out_shape_target,
    uint8_t* __restrict__ out_shape_valid,
    uint8_t* __restrict__ out_base_win_target,
    uint8_t* __restrict__ out_base_win_valid,
    uint8_t* __restrict__ out_yaku_target,
    uint8_t* __restrict__ out_yaku_valid,
    uint8_t* __restrict__ out_han_target,
    uint8_t* __restrict__ out_han_valid,
    uint8_t* __restrict__ out_fu_target,
    uint8_t* __restrict__ out_fu_valid,
    float* __restrict__ out_inv_prob
) {
    decode_compact_v5_sanma_impl<true, true>(
        headers, style_priors, ev_data, ev_offs, ev_lens, ev_stride,
        var_data, var_offs, var_lens, var_stride,
        N, max_l, max_k, style_mode, window,
        out_tiles, out_global_ctx, out_opp_ctx, out_events, out_event_valid,
        out_prefix, out_candidates, out_cand_valid, out_opp_hist,
        out_count_target, out_count_support, out_wait_target, out_tenpai_target,
        out_shanten_target, out_shanten_valid, out_ron_target, out_ron_valid,
        out_shape_target, out_shape_valid, out_base_win_target, out_base_win_valid,
        out_yaku_target, out_yaku_valid, out_han_target, out_han_valid,
        out_fu_target, out_fu_valid, out_inv_prob
    );
}
'''
