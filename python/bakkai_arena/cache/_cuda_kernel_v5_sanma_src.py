"""CuPy CUDA C++ kernel source for fused zero-sync `CompactV5-Sanma` GPU decoding."""

CUDA_KERNEL_V5_SANMA_SRC = r'''
#include <cuda_fp16.h>
#if defined(__CUDACC_RTC__)
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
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

__device__ __constant__ uint8_t C_HIST_ACTIVE_25[25] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,26,28,29
};

__device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    __half h = *reinterpret_cast<const __half*>(&bits);
    return __half2float(h);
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

extern "C" __global__ void decode_compact_v5_sanma_kernel(
    const uint8_t* __restrict__ headers,
    const uint8_t* __restrict__ style_priors,
    const uint8_t* __restrict__ ev_data,
    const uint32_t* __restrict__ ev_offs,
    const uint8_t* __restrict__ var_data,
    const uint32_t* __restrict__ var_offs,
    int N,
    int max_l,
    int max_k,
    int style_mode, // 0=live, 1=prior, 2=zero
    int window,     // tail event window (<= 0 keeps full sequence)
    float* __restrict__ out_tiles,            // [N, 2, 27, 96]
    float* __restrict__ out_global_ctx,       // [N, 40]
    float* __restrict__ out_opp_ctx,          // [N, 2, 40]
    float* __restrict__ out_events,           // [N, max_l, 84]
    float* __restrict__ out_event_valid,      // [N, max_l]
    float* __restrict__ out_prefix,           // [N, 326]
    float* __restrict__ out_candidates,       // [N, max_k, 29]
    uint8_t* __restrict__ out_cand_valid,     // [N, max_k]
    float* __restrict__ out_opp_hist,         // [N, 2, 32]
    int64_t* __restrict__ out_count_target,   // [N, 2, 27]
    uint8_t* __restrict__ out_count_support,  // [N, 2, 27, 5]
    float* __restrict__ out_wait_target,      // [N, 2, 27]
    float* __restrict__ out_tenpai_target,    // [N, 2]
    int64_t* __restrict__ out_shanten_target, // [N, 2]
    uint8_t* __restrict__ out_shanten_valid,  // [N, 2]
    float* __restrict__ out_ron_target,       // [N, max_k, 2]
    uint8_t* __restrict__ out_ron_valid,      // [N, max_k, 2]
    float* __restrict__ out_shape_target,     // [N, 2, 29, 7]
    uint8_t* __restrict__ out_shape_valid,    // [N, 2, 29, 7]
    float* __restrict__ out_base_win_target,  // [N, 2, 29, 2]
    uint8_t* __restrict__ out_base_win_valid, // [N, 2, 29, 2]
    float* __restrict__ out_yaku_target,      // [N, 2, 29, 2, 35]
    uint8_t* __restrict__ out_yaku_valid,     // [N, 2, 29, 2, 35]
    int64_t* __restrict__ out_han_target,     // [N, 2, 29, 2]
    uint8_t* __restrict__ out_han_valid,      // [N, 2, 29, 2]
    int64_t* __restrict__ out_fu_target,      // [N, 2, 29, 2]
    uint8_t* __restrict__ out_fu_valid,       // [N, 2, 29, 2]
    float* __restrict__ out_inv_prob          // [N]
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;

    // Shared memory replay tables for one Sanma row (~3.2 KiB)
    __shared__ uint8_t sh_own_cnt[27];
    __shared__ uint8_t sh_unknown[27];
    __shared__ uint8_t sh_dora_ind[27];
    __shared__ uint8_t sh_dora_cnt[27];
    __shared__ uint8_t sh_river_cnt[3][27];
    __shared__ uint8_t sh_hand_cut[3][27];
    __shared__ uint8_t sh_draw_cut[3][27];
    __shared__ int16_t sh_ep[3][27];
    __shared__ int16_t sh_lp[3][27];
    __shared__ int16_t sh_eg[3][27];
    __shared__ int16_t sh_lg[3][27];
    __shared__ uint8_t sh_after_own_r[3][27];
    __shared__ uint8_t sh_passed_after_r[3][27];
    __shared__ uint8_t sh_since_last[3][27];
    __shared__ uint8_t sh_passed_hchg[3][27];
    __shared__ uint8_t sh_passed_pre_r[3][27];
    __shared__ uint8_t sh_before_fm[3][27];
    __shared__ uint8_t sh_after_fm[3][27];
    __shared__ uint8_t sh_after_lm[3][27];
    __shared__ uint8_t sh_before_fk[3][27];
    __shared__ uint8_t sh_after_fk[3][27];
    __shared__ uint8_t sh_after_lk[3][27];
    __shared__ uint8_t sh_post_k_hc[3][27];
    __shared__ uint8_t sh_melded_total[3][27];
    __shared__ uint8_t sh_melded_kind[3][4][27];
    __shared__ uint8_t sh_vis_melds_tbl[27];
    __shared__ uint8_t sh_called_in_meld[3][27];
    __shared__ uint8_t sh_consumed_in_meld[3][27];
    __shared__ uint8_t sh_kuikae_blk[3][27];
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

    const uint8_t* hdr = headers + (size_t)row * 180;

    // Thread 0: replay events + fill global_ctx, opp_ctx, prefix, opp_hist, shared tile tables
    if (tid == 0) {
        for (int t = 0; t < 27; ++t) {
            sh_own_cnt[t] = 0; sh_dora_ind[t] = 0; sh_dora_cnt[t] = 0; sh_vis_melds_tbl[t] = 0;
            for (int s = 0; s < 3; ++s) {
                sh_river_cnt[s][t] = 0; sh_hand_cut[s][t] = 0; sh_draw_cut[s][t] = 0;
                sh_ep[s][t] = -1; sh_lp[s][t] = -1; sh_eg[s][t] = -1; sh_lg[s][t] = -1;
                sh_after_own_r[s][t] = 0; sh_passed_after_r[s][t] = 0; sh_since_last[s][t] = 0;
                sh_passed_hchg[s][t] = 0; sh_passed_pre_r[s][t] = 0;
                sh_before_fm[s][t] = 0; sh_after_fm[s][t] = 0; sh_after_lm[s][t] = 0;
                sh_before_fk[s][t] = 0; sh_after_fk[s][t] = 0; sh_after_lk[s][t] = 0;
                sh_post_k_hc[s][t] = 0; sh_melded_total[s][t] = 0;
                sh_called_in_meld[s][t] = 0; sh_consumed_in_meld[s][t] = 0; sh_kuikae_blk[s][t] = 0;
                for (int mk = 0; mk < 4; ++mk) sh_melded_kind[s][mk][t] = 0;
            }
        }
        for (int s = 0; s < 3; ++s) {
            sh_kita_cnt[s] = 0; sh_riichi_at[s] = -1; sh_riichi_tile[s] = -1;
            sh_last_hand[s] = -1; sh_last_meld_d[s] = -1;
            for (int b = 0; b < 4; ++b) { sh_meld_suits[s][b] = 0; sh_river_suits[s][b] = 0; }
            for (int u = 0; u < 2; ++u) { sh_meld_r5[s][u] = 0; sh_river_r5[s][u] = 0; sh_river_r5_h[s][u] = 0; sh_uncl_r5[s][u] = 0; }
        }
        sh_ind_r5[0] = 0; sh_ind_r5[1] = 0;
        sh_cslots[0] = 13; sh_cslots[1] = 13;

        uint8_t flags = hdr[0];
        uint16_t rinfo = (uint16_t)hdr[1] | ((uint16_t)hdr[2] << 8);
        uint8_t honba = hdr[3];
        uint8_t sticks = hdr[4];
        float pot_bonus_norm = load_f16_le(hdr + 5);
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

        // Unpack own_hand_packed (27 * 3 bits at hdr + 16)
        int bp = 0;
        for (int t = 0; t < 27; ++t) {
            uint8_t v = 0;
            for (int b = 0; b < 3; ++b) {
                if ((hdr[16 + (bp >> 3)] >> (bp & 7)) & 1) v |= (1u << b);
                bp++;
            }
            sh_own_cnt[t] = v;
        }

        // Unpack opp_hist
        if (style_mode != 2) {
            const uint8_t* hsrc = (style_mode == 1) ? (style_priors + (size_t)row * 100) : (hdr + 70);
            for (int oi = 0; oi < 2; ++oi) {
                float* oh = out_opp_hist + ((size_t)row * 2 + oi) * 32;
                for (int k = 0; k < 25; ++k) {
                    oh[C_HIST_ACTIVE_25[k]] = load_f16_le(hsrc + (oi * 25 + k) * 2);
                }
                oh[27] = oh[0];
            }
        }

        float* pref = out_prefix + (size_t)row * 326;
        if (hist_inc) pref[324] = 1.0f;

        // Replay event stream
        uint8_t disc_cnt[3] = {0, 0, 0};
        uint16_t global_disc = 0;
        uint8_t streak[3] = {0, 0, 0};
        uint8_t riichi_tsumo[3] = {0, 0, 0};
        uint8_t rec_buf[3][6];
        uint8_t rec_len[3] = {0, 0, 0};
        uint16_t fm_g[3] = {0,0,0}, lm_g[3] = {0,0,0}, fk_g[3] = {0,0,0}, lk_g[3] = {0,0,0};
        uint8_t dsm[3] = {0,0,0}, dsk[3] = {0,0,0};
        uint8_t has_m[3] = {0,0,0}, has_k[3] = {0,0,0}, pk_pend[3] = {0,0,0}, om_pend[3] = {0,0,0};
        uint8_t unclaimed_rc[27];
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

        uint32_t e_start = ev_offs[row];
        uint32_t e_end = ev_offs[row + 1];
        if (e_end < e_start) e_end = e_start;
        int total_ev = 0;
        int last_turn_ev_idx = -1;
        {
            uint32_t scan = e_start;
            while (scan < e_end) {
                uint8_t sb0 = ev_data[scan++];
                bool is_meta_ev = false;
                if (sb0 < 0x04) {
                } else if (sb0 < 0x0C) {
                    is_meta_ev = true;
                } else if (sb0 < 0x14) {
                } else if (sb0 < 0x80) {
                    is_meta_ev = true;
                } else if (sb0 < 0xC0) {
                    if (scan >= e_end) break;
                    scan++;
                } else {
                    if (scan >= e_end) break;
                    uint8_t sb1 = ev_data[scan++];
                    uint32_t snt = (uint32_t)(sb1 & 0xF);
                    uint32_t rem = e_end - scan;
                    scan += (snt < rem) ? snt : rem;
                }
                if (!is_meta_ev) last_turn_ev_idx = total_ev;
                total_ev++;
            }
        }
        int eff_window = (window > 0) ? window : total_ev;
        int keep_from = (total_ev > eff_window) ? (total_ev - eff_window) : 0;

        uint32_t e_cur = e_start;
        int e_idx = 0;
        while (e_cur < e_end) {
            bool in_prefix = (e_idx < keep_from);
            int out_i = e_idx - keep_from;
            float* erow = nullptr;
            if (!in_prefix && out_i >= 0 && out_i < max_l) {
                out_event_valid[(size_t)row * max_l + out_i] = 1.0f;
                erow = out_events + ((size_t)row * max_l + out_i) * 84;
            }
            uint8_t b0 = ev_data[e_cur++];
            if (b0 < 0x04) {
                int s = b0 & 3;
                if (s < 3 && erow != nullptr) { erow[s] = 1.0f; erow[3] = 1.0f; }
            } else if (b0 < 0x08) {
                int s = b0 & 3;
                if (s < 3) {
                    if (erow != nullptr) { erow[s] = 1.0f; erow[7] = 1.0f; }
                    if (in_prefix) {
                        int base = s * 98;
                        pref[base + 92] = 0.0f;
                        pref[base + 93] = 1.0f;
                        pref[base + 94] = 0.0f;
                    }
                }
            } else if (b0 < 0x0C) {
                int s = b0 & 3;
                if (s < 3) {
                    if (erow != nullptr) { erow[s] = 1.0f; erow[8] = 1.0f; }
                    if (in_prefix) {
                        int base = s * 98;
                        pref[base + 92] = 0.0f;
                        pref[base + 93] = 0.0f;
                        pref[base + 94] = 1.0f;
                    }
                }
            } else if (b0 < 0x10) {
                int s = b0 & 3;
                if (s < 3) {
                    if (erow != nullptr) { erow[s] = 1.0f; erow[6] = 1.0f; erow[10 + 23] = 1.0f; }
                    sh_kita_cnt[s]++;
                    if (!has_k[s]) { has_k[s] = 1; fk_g[s] = (global_disc > 0) ? global_disc : 1; }
                    lk_g[s] = (global_disc > 0) ? global_disc : 1;
                    dsk[s] = 0;
                    for (int tt = 0; tt < 27; ++tt) sh_after_lk[s][tt] = 0;
                    pk_pend[s] = 1;
                    if (in_prefix) pref[s * 98 + 91] += 0.25f;
                }
            } else if (b0 < 0x14) {
                int s = b0 & 3;
                if (s < 3 && erow != nullptr) { erow[s] = 1.0f; erow[6] = 1.0f; erow[10 + 23] = 1.0f; erow[80] = 1.0f; }
                if (phase == 2 && e_idx == last_turn_ev_idx) pending_k_cnt = 1;
            } else if (b0 >= 0x40 && b0 < 0x80) {
                uint8_t f29 = b0 & 0x3F;
                if (f29 < 29) {
                    uint8_t t = C_FACE29_TO_T27[f29];
                    if (erow != nullptr) { erow[9] = 1.0f; erow[10 + f29] = 1.0f; }
                    if (t < 27) {
                        sh_dora_ind[t]++;
                        sh_dora_cnt[C_DORA_NEXT_27[t]]++;
                    }
                    n_dora_ind++;
                    if (f29 == 27) sh_ind_r5[0] = 1;
                    if (f29 == 28) sh_ind_r5[1] = 1;
                    if (in_prefix) pref[294 + f29] += 0.25f;
                }
            } else if (b0 >= 0x80 && b0 < 0xC0) {
                if (e_cur >= e_end) {
                    if (erow != nullptr) out_event_valid[(size_t)row * max_l + out_i] = 0.0f;
                    break;
                }
                uint8_t f29 = ev_data[e_cur++];
                int s = (b0 >> 3) & 3;
                int origin = (b0 >> 1) & 3;
                int rdecl = b0 & 1;
                if (s < 3 && f29 < 29) {
                    uint8_t t = C_FACE29_TO_T27[f29];
                    if (t < 27) {
                        if (erow != nullptr) {
                            erow[s] = 1.0f; erow[4] = 1.0f; erow[10 + f29] = 1.0f;
                            if (origin < 3) erow[39 + origin] = 1.0f;
                            if (rdecl) erow[79] = 1.0f;
                        }
                        if (pk_pend[s]) {
                            if (erow != nullptr) erow[83] = 1.0f;
                            pk_pend[s] = 0;
                            if (origin == 0) sh_post_k_hc[s][t] = 1;
                        }
                        int pt = disc_cnt[s]++;
                        global_disc++;
                        sh_river_cnt[s][t]++;
                        sh_river_suits[s][C_SUIT_BUCKET_27[t]]++;
                        unclaimed_rc[t]++;
                        last_ds = s; last_df29 = f29; last_dt = t;
                        if (rdecl && sh_riichi_at[s] < 0) {
                            for (int tt = 0; tt < 27; ++tt) sh_passed_pre_r[s][tt] = sh_passed_hchg[s][tt];
                        }
                        if (origin == 0) {
                            sh_hand_cut[s][t] = 1; sh_last_hand[s] = (int8_t)t; streak[s] = 0;
                            for (int tt = 0; tt < 27; ++tt) sh_passed_hchg[s][tt] = 0;
                        } else if (origin == 1) {
                            sh_draw_cut[s][t] = 1; streak[s]++;
                        } else {
                            streak[s] = 0;
                            for (int tt = 0; tt < 27; ++tt) sh_passed_hchg[s][tt] = 0;
                        }
                        if (om_pend[s]) { sh_last_meld_d[s] = (int8_t)t; om_pend[s] = 0; }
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
                            sh_after_own_r[s][t] = 1;
                        }
                        if (rdecl && sh_riichi_at[s] < 0) {
                            sh_riichi_at[s] = (int8_t)pt;
                            sh_riichi_tile[s] = (int8_t)t;
                            riichi_tsumo[s] = (origin == 1) ? 1 : 0;
                        }
                        if (has_m[s]) { sh_after_fm[s][t] = 1; sh_after_lm[s][t] = 1; dsm[s]++; }
                        else { sh_before_fm[s][t] = 1; }
                        if (has_k[s]) { sh_after_fk[s][t] = 1; sh_after_lk[s][t] = 1; dsk[s]++; }
                        else { sh_before_fk[s][t] = 1; }
                        if (f29 == 27 || f29 == 28) {
                            int su = (f29 == 27) ? 0 : 1;
                            sh_river_r5[s][su] = 1; sh_uncl_r5[s][su] = 1;
                            if (origin == 0) sh_river_r5_h[s][su] = 1;
                        }
                        for (int tt = 0; tt < 27; ++tt) sh_since_last[s][tt] = 0;
                        bool is_unpassed_call_trigger = (phase == 2 && e_idx == last_turn_ev_idx);
                        if (!is_unpassed_call_trigger) {
                            for (int o = 0; o < 3; ++o) {
                                if (o == s) continue;
                                sh_since_last[o][t] = 1;
                                sh_passed_hchg[o][t] = 1;
                                if (sh_riichi_at[o] >= 0) sh_passed_after_r[o][t] = 1;
                            }
                        }
                        if (in_prefix) {
                            int base = s * 98;
                            pref[base + f29] += 0.25f;
                            if (origin == 0) pref[base + 29 + f29] += 0.25f;
                            pref[base + 95] += 1.0f / 20.0f;
                        }
                    }
                }
            } else if (b0 >= 0xC0) {
                if (e_cur >= e_end) {
                    if (erow != nullptr) out_event_valid[(size_t)row * max_l + out_i] = 0.0f;
                    break;
                }
                uint8_t b1 = ev_data[e_cur++];
                int s = (b0 >> 4) & 3;
                int is_kd = (b0 >> 3) & 1;
                int mk = b0 & 7;
                int src_raw = (b1 >> 4) & 0xF;
                int nt = b1 & 0xF;
                uint8_t mt[4] = {0, 0, 0, 0};
                int nl = 0;
                int has_r = 0;
                for (int i = 0; i < nt && e_cur < e_end; ++i) {
                    uint8_t f29 = ev_data[e_cur++];
                    if (nl < 4) mt[nl++] = f29;
                    if (f29 < 29) {
                        if (erow != nullptr) erow[45 + f29] += 0.25f;
                        if (in_prefix && !is_kd && s < 3 && mk < 4) pref[s * 98 + 58 + f29] += 0.25f;
                        if (f29 == 27 || f29 == 28) has_r = 1;
                    }
                }
                if (s < 3 && mk < 4) {
                    if (erow != nullptr) {
                        erow[s] = 1.0f; erow[5] = 1.0f; erow[75 + mk] = 1.0f;
                        int pf = (mk == 2 && nl > 0) ? (int)mt[nl - 1] : ((mk == 0 || mk == 1) && nl > 0 ? (int)mt[0] : -1);
                        if (pf >= 0 && pf < 29) {
                            erow[10 + pf] = 1.0f;
                            if (pf == 27 || pf == 28) erow[81] = 1.0f;
                        }
                        if (src_raw < 3) { erow[42 + src_raw] = 1.0f; erow[74] = 1.0f; }
                        if (is_kd) erow[80] = 1.0f;
                        if (has_r) erow[82] = 1.0f;
                    }

                    if (!is_kd) {
                        if (!has_m[s]) { has_m[s] = 1; fm_g[s] = (global_disc > 0) ? global_disc : 1; }
                        lm_g[s] = (global_disc > 0) ? global_disc : 1;
                        dsm[s] = 0;
                        for (int tt = 0; tt < 27; ++tt) { sh_after_lm[s][tt] = 0; sh_passed_hchg[s][tt] = 0; }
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
                        if (mk == 2) {
                            if (nl > 0 && mt[nl - 1] < 29) {
                                uint8_t added_t = C_FACE29_TO_T27[mt[nl - 1]];
                                if (added_t < 27) {
                                    for (int o = 0; o < 3; ++o) {
                                        if (o == s) continue;
                                        sh_since_last[o][added_t] = 1;
                                        sh_passed_hchg[o][added_t] = 1;
                                        if (sh_riichi_at[o] >= 0) sh_passed_after_r[o][added_t] = 1;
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
                        if (in_prefix) {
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

        if (keep_from > 0) {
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
                if (mi + 1 == mc && mk == 0 && pf >= 0 && pf < 29) {
                    uint8_t pt = C_FACE29_TO_T27[pf];
                    if (pt < 27) sh_kuikae_blk[s][pt] = 1;
                }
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

        // Write global_ctx [40]
        float* g = out_global_ctx + (size_t)row * 40;
        if (rw < 3) g[rw] = 1.0f;
        if (kyoku0 < 3) g[3 + kyoku0] = 1.0f;
        g[6] = ((float)rw * 3.0f + (float)kyoku0) / 5.0f;
        bool is_al = (rw == 1 && kyoku0 == 2) || rw >= 2;
        bool is_s2p = (rw == 1 && kyoku0 >= 1) || rw >= 2;
        g[7] = is_al ? 1.0f : 0.0f;
        g[8] = is_s2p ? 1.0f : 0.0f;
        g[9] = under_40k ? 1.0f : 0.0f;
        g[10] = (float)honba / 5.0f;
        g[11] = (float)sticks / 5.0f;
        g[12] = pot_bonus_norm;
        g[13] = (float)live_wall / 55.0f;
        g[14] = (live_wall <= 12) ? 1.0f : 0.0f;
        g[15] = (live_wall <= 6) ? 1.0f : 0.0f;
        g[16] = (float)n_dora_ind / 5.0f;
        g[17] = (float)sh_kita_cnt[0] / 4.0f;
        g[18] = (float)sh_table_kita / 4.0f;
        g[19] = rule_tz ? 1.0f : 0.0f;
        g[20] = rule_h200 ? 1.0f : 0.0f;
        g[21] = rule_kr ? 1.0f : 0.0f;
        g[22] = dom_alt ? 1.0f : 0.0f;
        g[23] = (phase == 2) ? 1.0f : 0.0f;
        g[24] = (phase == 1) ? 1.0f : 0.0f;
        g[25] = (self_r == 2) ? 1.0f : 0.0f;
        g[26] = (self_r == 1) ? 1.0f : 0.0f;
        int self_sr = (sh_riichi_at[0] >= 0 && disc_cnt[0] > sh_riichi_at[0]) ? (disc_cnt[0] - sh_riichi_at[0]) : 0;
        g[27] = fminf((float)self_sr / 20.0f, 2.0f);
        g[28] = (float)cm_cnt[0] / 4.0f;
        g[29] = self_open ? 1.0f : 0.0f;
        g[30] = (dealer == 0) ? 1.0f : 0.0f;
        g[31] = load_f16_le(hdr + 27);
        if (self_rank < 3) g[32 + self_rank] = 1.0f;
        g[35] = fminf((float)disc_cnt[0] / 20.0f, 2.0f);
        g[36] = (float)(streak[0] < 8 ? streak[0] : 8) / 8.0f;
        g[37] = (float)(sh_meld_r5[0][0] + sh_meld_r5[0][1]) / 2.0f;
        g[38] = is_kw ? 1.0f : 0.0f;
        g[39] = is_kanw ? 1.0f : 0.0f;

        uint8_t opp_r[2] = { (uint8_t)(hdr[8] & 3), (uint8_t)(hdr[9] & 3) };
        int all_r[3] = { self_r != 0, opp_r[0] != 0, opp_r[1] != 0 };

        for (int oi = 0; oi < 2; ++oi) {
            int s = oi + 1;
            uint8_t om = hdr[8 + oi];
            uint8_t o_rk = (om >> 2) & 3;
            uint8_t sv = (om >> 4) & 1;
            out_shanten_valid[(size_t)row * 2 + oi] = sv;
            if (sv) {
                uint8_t* bwv = out_base_win_valid + ((size_t)row * 2 + oi) * 58;
                for (int k = 0; k < 58; ++k) bwv[k] = 1;
            }
            out_tenpai_target[(size_t)row * 2 + oi] = (float)((om >> 5) & 1);
            out_shanten_target[(size_t)row * 2 + oi] = (int64_t)hdr[10 + oi];
            float* oc = out_opp_ctx + ((size_t)row * 2 + oi) * 40;
            if (opp_r[oi] < 3) oc[opp_r[oi]] = 1.0f;
            oc[3] = (float)cm_cnt[s] / 4.0f;
            oc[4] = (float)open_melds[s] / 4.0f;
            oc[5] = fminf((float)disc_cnt[s] / 20.0f, 2.0f);
            int csl = 13 - 3 * ((int)cm_cnt[s] + (pend_ckan_seat == s ? 1 : 0));
            int csl_clamped = (csl > 1) ? csl : 1;
            sh_cslots[oi] = (uint8_t)csl_clamped;
            oc[6] = (float)csl_clamped / 13.0f;
            int sr = (sh_riichi_at[s] >= 0 && disc_cnt[s] > sh_riichi_at[s]) ? (disc_cnt[s] - sh_riichi_at[s]) : 0;
            oc[7] = fminf((float)sr / 20.0f, 2.0f);
            oc[8] = (float)(streak[s] < 8 ? streak[s] : 8) / 8.0f;
            oc[9] = (dealer == s) ? 1.0f : 0.0f;
            int o_cnt = 0;
            for (int o = 0; o < 3; ++o) if (o != s && all_r[o]) o_cnt++;
            oc[10] = (float)o_cnt / 2.0f;
            oc[11] = (float)meld_honours[s];
            oc[12] = (float)riichi_tsumo[s];
            if (rec_len[s] > 0) {
                int rh = 0;
                for (int k = 0; k < rec_len[s]; ++k) rh += rec_buf[s][k];
                oc[13] = (float)rh / (float)rec_len[s];
                oc[14] = (float)rec_len[s] / 6.0f;
            }
            for (int k = 0; k < 9; ++k) {
                oc[C_SCORE_COLS[k]] = load_f16_le(hdr + 29 + (oi * 9 + k) * 2);
            }
            if (o_rk < 3) oc[18 + o_rk] = 1.0f;
            oc[27] = (float)((om >> 6) & 1);
            oc[28] = (float)(sh_meld_r5[s][0] + sh_meld_r5[s][1]) / 2.0f;
            oc[29] = (float)(sh_river_r5[s][0] + sh_river_r5[s][1]) / 2.0f;
            oc[30] = fminf((float)meld_vis_dora[s] / 8.0f, 2.0f);
            int k_han = (int)sh_kita_cnt[s] * (1 + (int)sh_dora_cnt[23]);
            oc[31] = (float)sh_kita_cnt[s] / 4.0f;
            oc[32] = fminf((float)k_han / 8.0f, 2.0f);
            oc[33] = fminf((float)(meld_vis_dora[s] + k_han) / 12.0f, 2.0f);
            oc[34] = fminf((float)fm_g[s] / 55.0f, 2.0f);
            oc[35] = fminf((float)lm_g[s] / 55.0f, 2.0f);
            oc[36] = fminf((float)dsm[s] / 20.0f, 2.0f);
            oc[37] = fminf((float)fk_g[s] / 55.0f, 2.0f);
            oc[38] = fminf((float)lk_g[s] / 55.0f, 2.0f);
            oc[39] = fminf((float)dsk[s] / 20.0f, 2.0f);
        }
    }

    // Thread 32 (Warp 1): decode var_blob in parallel with Thread 0
    if (tid == 32) {
        uint8_t ron_present = (headers[(size_t)row * 180] >> 1) & 1;
        uint32_t v_start = var_offs[row];
        uint32_t v_end_abs = var_offs[row + 1];
        uint32_t v_end = (v_end_abs >= v_start) ? (v_end_abs - v_start) : 0u;
        const uint8_t* vb = var_data + v_start;
        uint32_t vp = 0;
        int w = (vp < v_end) ? (int)vb[vp++] : 0;
        for (int ci = 0; ci < w && vp < v_end; ++ci) {
            uint8_t code = vb[vp++];
            if (ci < max_k) {
                uint8_t f29 = code & 0x3F;
                if (f29 < 29) {
                    uint8_t rdecl = (code >> 6) & 1;
                    uint8_t t27 = C_FACE29_TO_T27[f29];
                    if (t27 < 27) {
                        float* c = out_candidates + ((size_t)row * max_k + ci) * 29;
                        c[t27] = 1.0f;
                        if (f29 == 27 || f29 == 28) c[27] = 1.0f;
                        if (rdecl) c[28] = 1.0f;
                        out_cand_valid[(size_t)row * max_k + ci] = 1;
                        out_ron_valid[((size_t)row * max_k + ci) * 2 + 0] = ron_present;
                        out_ron_valid[((size_t)row * max_k + ci) * 2 + 1] = ron_present;
                    }
                }
            }
        }
        int nr = (vp < v_end) ? (int)vb[vp++] : 0;
        for (int i = 0; i < nr && vp < v_end; ++i) {
            int flat = (int)vb[vp++];
            int ci = flat / 2;
            int oi = flat % 2;
            if (ci >= 0 && ci < max_k && oi >= 0 && oi < 2) {
                out_ron_target[((size_t)row * max_k + ci) * 2 + oi] = 1.0f;
            }
        }
        if (v_end - vp >= 7u) {
            const uint8_t* cmask = vb + vp;
            vp += 7u;
            int nz_slots[54];
            int nnz = 0;
            for (int flat = 0; flat < 54; ++flat) {
                if ((cmask[flat >> 3] >> (flat & 7)) & 1) nz_slots[nnz++] = flat;
            }
            uint32_t n_cb = (uint32_t)((nnz * 2 + 7) / 8);
            if (v_end - vp >= n_cb) {
                const uint8_t* cbytes = vb + vp;
                vp += n_cb;
                for (int i = 0; i < nnz; ++i) {
                    int bp2 = i * 2;
                    int val = ((cbytes[bp2 >> 3] >> (bp2 & 7)) & 3) + 1;
                    int flat = nz_slots[i];
                    if (flat >= 0 && flat < 54) {
                        out_count_target[(size_t)row * 54 + flat] = (int64_t)val;
                    }
                }
            } else {
                vp = v_end;
            }
        } else {
            vp = v_end;
        }
        int nw = (vp < v_end) ? (int)vb[vp++] : 0;
        for (int i = 0; i < nw && vp < v_end; ++i) {
            int flat = (int)vb[vp++];
            if (flat >= 0 && flat < 54) out_wait_target[(size_t)row * 54 + flat] = 1.0f;
        }
        int ns = (vp < v_end) ? (int)vb[vp++] : 0;
        for (int i = 0; i < ns && (v_end - vp) >= 2u; ++i) {
            int slot = (int)vb[vp++];
            uint8_t smask = vb[vp++];
            if (slot >= 0 && slot < 58) {
                size_t base = ((size_t)row * 58 + slot) * 7;
                for (int sh = 0; sh < 7; ++sh) {
                    out_shape_valid[base + sh] = 1;
                    if ((smask >> sh) & 1) out_shape_target[base + sh] = 1.0f;
                }
            }
        }
        int nwin = (vp < v_end) ? (int)vb[vp++] : 0;
        for (int i = 0; i < nwin && (v_end - vp) >= 7u; ++i) {
            const uint8_t* rec = vb + vp;
            vp += 7u;
            int ws = (int)rec[0];
            int han = (int)rec[1];
            if (ws >= 0 && ws < 116) {
                size_t widx = (size_t)row * 116 + ws;
                out_base_win_target[widx] = 1.0f;
                out_han_target[widx] = (int64_t)han;
                out_han_valid[widx] = 1;
                uint64_t ym = (uint64_t)rec[2] | ((uint64_t)rec[3] << 8) | ((uint64_t)rec[4] << 16)
                            | ((uint64_t)rec[5] << 24) | ((uint64_t)(rec[6] & 0x1F) << 32);
                size_t ybase = widx * 35;
                for (int y = 0; y < 35; ++y) {
                    out_yaku_valid[ybase + y] = 1;
                    if ((ym >> y) & 1ULL) out_yaku_target[ybase + y] = 1.0f;
                }
                uint8_t fu_code = (rec[6] >> 5) & 7;
                if (fu_code < 7) {
                    out_fu_target[widx] = (int64_t)fu_code;
                    out_fu_valid[widx] = 1;
                }
            }
        }
    }

    __syncthreads();

    // Parallel tile feature scatter: 54 threads (oi in 0..2, t in 0..27)
    if (tid < 54) {
        int oi = tid / 27;
        int t = tid % 27;
        int s = oi + 1;
        int seat_wind = (s + 3 - (int)sh_dealer) % 3;
        int u = (int)sh_unknown[t];
        int u_cap = (u < (int)sh_cslots[oi]) ? u : (int)sh_cslots[oi];
        if (u_cap > 4) u_cap = 4;
        if (u_cap < 0) u_cap = 0;
        uint8_t* csup = out_count_support + ((size_t)row * 54 + tid) * 5;
        for (int c = 0; c <= u_cap; ++c) csup[c] = 1;

        float* tr = out_tiles + ((size_t)row * 54 + tid) * 96;
        if (t < 18) { tr[0] = 1.0f; tr[2 + (t % 9)] = 1.0f; }
        else if (t == 18) { tr[1] = 1.0f; tr[2] = 1.0f; }
        else if (t == 19) { tr[1] = 1.0f; tr[10] = 1.0f; }
        else if (t < 23) { tr[11] = 1.0f; }
        else if (t == 23) { tr[12] = 1.0f; }
        else { tr[13] = 1.0f; }
        if (t == 20 + seat_wind) tr[14] = 1.0f;
        if (t == 20 + (int)sh_rw) tr[15] = 1.0f;
        tr[16] = (float)sh_dora_cnt[t] / 4.0f;
        tr[17] = (float)u / 4.0f;
        tr[18] = (u == 0) ? 1.0f : 0.0f;
        tr[19] = (u == 1) ? 1.0f : 0.0f;
        const int ds[4] = {-2, -1, 1, 2};
        for (int di = 0; di < 4; ++di) {
            int nt = near_27(t, ds[di]);
            if (nt >= 0) {
                tr[20 + di] = (float)sh_unknown[nt] / 4.0f;
                if (sh_river_cnt[s][nt] > 0) tr[49 + di] = 1.0f;
            }
        }
        tr[24] = (float)sh_own_cnt[t] / 4.0f;
        int pv = 4 - u - (int)sh_own_cnt[t];
        tr[25] = (float)(pv > 0 ? pv : 0) / 4.0f;
        tr[26] = (float)sh_dora_ind[t] / 4.0f;
        tr[27] = (float)sh_river_cnt[s][t] / 4.0f;
        tr[28] = (float)sh_hand_cut[s][t];
        tr[29] = (float)sh_draw_cut[s][t];
        if (sh_ep[s][t] >= 0) {
            tr[30] = fminf((float)(sh_ep[s][t] + 1) / 20.0f, 2.0f);
            tr[31] = (sh_ep[s][t] < 5) ? 1.0f : 0.0f;
        }
        if (sh_lp[s][t] >= 0) tr[32] = fminf((float)(sh_lp[s][t] + 1) / 20.0f, 2.0f);
        if (sh_eg[s][t] >= 0) tr[33] = fminf((float)sh_eg[s][t] / 55.0f, 2.0f);
        if (sh_lg[s][t] >= 0) tr[34] = fminf((float)sh_lg[s][t] / 55.0f, 2.0f);
        tr[35] = (float)sh_after_own_r[s][t];
        tr[36] = (float)sh_passed_after_r[s][t];
        tr[37] = (float)sh_since_last[s][t];
        tr[38] = (float)sh_passed_hchg[s][t];
        tr[39] = (sh_riichi_at[s] >= 0 && sh_passed_pre_r[s][t]) ? 1.0f : 0.0f;
        tr[40] = (float)sh_before_fm[s][t];
        tr[41] = (float)sh_after_fm[s][t];
        tr[42] = (float)sh_after_lm[s][t];
        tr[43] = (float)sh_after_lk[s][t];
        int oth_r = 0;
        for (int o = 0; o < 3; ++o) if (o != s) oth_r += sh_river_cnt[o][t];
        tr[44] = (float)oth_r / 4.0f;
        if (t < 18) {
            int ex = 0, hi = 0;
            int m3 = near_27(t, -3);
            if (m3 >= 0) {
                ex++;
                if (sh_river_cnt[s][m3] > 0 || sh_passed_after_r[s][m3]) { tr[45] = 1.0f; hi++; }
            }
            int p3 = near_27(t, 3);
            if (p3 >= 0) {
                ex++;
                if (sh_river_cnt[s][p3] > 0 || sh_passed_after_r[s][p3]) { tr[46] = 1.0f; hi++; }
            }
            tr[47] = (ex > 0 && hi == ex) ? 1.0f : 0.0f;
            tr[48] = (hi > 0 && hi < ex) ? 1.0f : 0.0f;
        }
        const int bases[3] = {53, 60, 67};
        const int ancs[3] = {sh_riichi_tile[s], sh_last_hand[s], sh_last_meld_d[s]};
        for (int k = 0; k < 3; ++k) {
            int a = ancs[k];
            if (a >= 0) {
                if (t < 18 && a < 18 && (t / 9) == (a / 9)) {
                    int diff = (t % 9) - (a % 9);
                    if (diff >= -3 && diff <= 3) tr[bases[k] + diff + 3] = 1.0f;
                } else if (t >= 18 && t == a) {
                    tr[bases[k] + 3] = 1.0f;
                }
            }
        }
        tr[74] = (float)sh_melded_total[s][t] / 4.0f;
        for (int mk = 0; mk < 4; ++mk) tr[75 + mk] = (float)sh_melded_kind[s][mk][t] / 4.0f;
        int msum = sh_meld_suits[s][0] + sh_meld_suits[s][1] + sh_meld_suits[s][2] + sh_meld_suits[s][3];
        int rsum = sh_river_suits[s][0] + sh_river_suits[s][1] + sh_river_suits[s][2] + sh_river_suits[s][3];
        uint8_t sb = C_SUIT_BUCKET_27[t];
        tr[79] = (float)sh_meld_suits[s][sb] / (float)(msum > 0 ? msum : 1);
        tr[80] = (float)sh_river_suits[s][sb] / (float)(rsum > 0 ? rsum : 1);
        tr[81] = (float)sh_vis_melds_tbl[t] / 4.0f;
        tr[82] = (float)sh_called_in_meld[s][t] / 4.0f;
        tr[83] = (float)sh_consumed_in_meld[s][t] / 4.0f;
        tr[84] = (float)sh_kuikae_blk[s][t];
        if (t == 23) {
            tr[85] = (float)sh_kita_cnt[s] / 4.0f;
            tr[86] = (float)sh_table_kita / 4.0f;
        }
        if (t == 4 || t == 13) {
            int su = (t == 4) ? 0 : 1;
            tr[87] = (float)sh_unk_red[su];
            tr[88] = (float)sh_own_r5[su];
            tr[89] = (float)sh_meld_r5[s][su];
            tr[90] = (float)sh_river_r5[s][su];
            tr[91] = (float)sh_river_r5_h[s][su];
            int ov = sh_ind_r5[su];
            for (int o = 0; o < 3; ++o) if (o != s && (sh_meld_r5[o][su] || sh_uncl_r5[o][su])) ov = 1;
            tr[92] = (float)ov;
        }
        tr[93] = (float)sh_after_fk[s][t];
        tr[94] = (float)sh_before_fk[s][t];
        tr[95] = (float)sh_post_k_hc[s][t];
    }
}
'''
