"""CUDA C++ source for CompactV4 GPU decoding (`decode_compact_v4_kernel`)."""

CUDA_KERNEL_SRC = r"""
#include <cuda_fp16.h>

struct LutTables {
    unsigned char face_to_type[37];
    unsigned char _pad0[3];
    unsigned char dora_next[34];
    unsigned char _pad1[6];
    unsigned char near_valid[4][34];
    unsigned char near_src[4][34];
    unsigned char suji_p0_valid[34];
    unsigned char suji_p0_src[34];
    unsigned char suji_p1_valid[34];
    unsigned char suji_p1_src[34];
    unsigned char suji_existing[34];
    unsigned char _pad2[6];
    unsigned short div3[4];
    unsigned short div4[16];
    unsigned short div5[16];
    unsigned short div8[32];
    unsigned short div24[256];
    unsigned short div70[256];
    unsigned short cslots[5];
    unsigned short _pad3[3];
    unsigned short tile_id_12[34][12];
    unsigned short cand_table[128][36];
};

__device__ __forceinline__ unsigned short f32_to_f16_bits(float x) {
    return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ unsigned short read_u16_le(const unsigned char* p) {
    return (unsigned short)p[0] | ((unsigned short)p[1] << 8);
}

__device__ __forceinline__ int clamp15(int v) {
    return v < 0 ? 0 : (v < 15 ? v : 15);
}

extern "C" __global__ __launch_bounds__(128, 6) void decode_compact_v4_kernel(
    const unsigned char* __restrict__ lut_raw,
    const unsigned char* __restrict__ headers,      // [B, 214]
    const unsigned char* __restrict__ ev_bytes,     // [B, E_byte_stride]
    const int* __restrict__ ev_lens,                // [B]
    int ev_byte_stride,
    const unsigned char* __restrict__ var_bytes,    // [B, V_byte_stride]
    const int* __restrict__ var_lens,               // [B]
    int var_byte_stride,
    int max_ev_slots,                               // >= 1 (0 if events not requested)
    int max_compact_slots,                          // >= 1 (0 if predecoded not requested)
    int max_cand_slots,                             // >= 1
    // Feature outputs (pre-zeroed):
    unsigned short* __restrict__ tiles_out,         // [B, 3, 34, 92]
    unsigned short* __restrict__ global_ctx_out,    // [B, 36]
    unsigned short* __restrict__ opp_ctx_out,       // [B, 3, 36]
    unsigned short* __restrict__ opp_hist_out,      // [B, 3, 32] or nullptr
    unsigned char* __restrict__ completed_hands_out,// [B] or nullptr
    unsigned short* __restrict__ prefix_out,        // [B, 519] or nullptr
    unsigned char* __restrict__ unknown_red_out,    // [B, 3]
    unsigned short* __restrict__ events_out,        // [B, max_ev_slots, 104] or nullptr
    unsigned char* __restrict__ event_valid_out,    // [B, max_ev_slots] or nullptr
    unsigned short* __restrict__ ev_c_out,          // [B, max_compact_slots, 104] or nullptr
    unsigned short* __restrict__ ev_state_v6_out,   // [B, max_compact_slots, 22] or nullptr
    unsigned char* __restrict__ ev_v_c_out,         // [B, max_compact_slots] or nullptr
    unsigned char* __restrict__ after_draw_out,     // [B, max_compact_slots] or nullptr
    unsigned char* __restrict__ after_call_out,     // [B, max_compact_slots] or nullptr
    unsigned char* __restrict__ at_draw_out,        // [B] or nullptr
    unsigned char* __restrict__ temp_furiten_out,   // [B, 3, 34] or nullptr
    unsigned char* __restrict__ is_chankan_out,     // [B] or nullptr (Kakan only)
    unsigned char* __restrict__ is_ankan_ck_out,    // [B] or nullptr (Ankan only)
    signed char* __restrict__ chankan_face_out,     // [B] or nullptr (-1 or 0..36)
    unsigned char* __restrict__ kan_actor_opp_out,  // [B, 3] or nullptr
    unsigned char* __restrict__ is_disc_resp_out,   // [B] or nullptr (R9 Ext-3A)
    signed char* __restrict__ disc_resp_face_out,   // [B] or nullptr (-1 or 0..36)
    unsigned char* __restrict__ disc_actor_opp_out, // [B, 3] or nullptr
    unsigned char* __restrict__ interrupted_r_out,  // [B, 3] or nullptr
    unsigned char* __restrict__ unintr_first_r_out, // [B, 3] or nullptr
    // Candidate & target outputs (pre-zeroed):
    unsigned short* __restrict__ candidates_out,    // [B, max_cand_slots, 36]
    unsigned char* __restrict__ cand_valid_out,     // [B, max_cand_slots]
    unsigned char* __restrict__ ron_target_out,     // [B, max_cand_slots, 3]
    unsigned char* __restrict__ ron_valid_out,      // [B, max_cand_slots, 3]
    unsigned char* __restrict__ count_target_out,   // [B, 3, 34]
    unsigned char* __restrict__ count_support_out,  // [B, 3, 34, 5]
    unsigned char* __restrict__ wait_target_out,    // [B, 3, 34]
    unsigned char* __restrict__ tenpai_target_out,  // [B, 3]
    unsigned char* __restrict__ shanten_target_out, // [B, 3]
    unsigned char* __restrict__ shanten_valid_out,  // [B, 3]
    unsigned char* __restrict__ base_win_target_out,// [B, 3, 37, 2] or nullptr
    unsigned char* __restrict__ yaku_target_out,    // [B, 3, 37, 2, 35] or nullptr
    unsigned char* __restrict__ shape_target_out,   // [B, 3, 37, 7] or nullptr
    unsigned char* __restrict__ shape_valid_out,    // [B, 3, 37] or nullptr (R8-O4)
    unsigned char* __restrict__ han_target_out,     // [B, 3, 37, 2] or nullptr
    unsigned char* __restrict__ fu_target_out,      // [B, 3, 37, 2] or nullptr
    unsigned char* __restrict__ fu_valid_out,       // [B, 3, 37, 2] or nullptr
    int max_fu,
    unsigned int* __restrict__ fu_err_out           // [1] or nullptr (atomicMax bad fu_code > max_fu)
) {
    const LutTables* __restrict__ lut = reinterpret_cast<const LutTables*>(lut_raw);
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned char* hdr = headers + (size_t)r * 214;

    // Persistent shared memory state for row r (~2.55 KiB, read during Phase D tile scatter).
    __shared__ unsigned char s_count[4][34];
    __shared__ unsigned char s_ep[4][34];
    __shared__ unsigned char s_lp[4][34];
    __shared__ unsigned char s_eg[4][34];
    __shared__ unsigned char s_lg[4][34];
    // R5-O6: Pack all 10 per-(seat, 34-tile) boolean flags into 64-bit bitmasks (`1ULL << t`).
    __shared__ unsigned long long s_hand_cut[4];
    __shared__ unsigned long long s_draw_cut[4];
    __shared__ unsigned long long s_aor[4];
    __shared__ unsigned long long s_par[4];
    __shared__ unsigned long long s_sl[4];
    __shared__ unsigned long long s_phc[4];
    __shared__ unsigned long long s_ppr[4];
    __shared__ unsigned long long s_bfm[4];
    __shared__ unsigned long long s_afm[4];
    __shared__ unsigned long long s_alm[4];

    __shared__ unsigned char s_river_red5[4][3];
    __shared__ unsigned char s_river_red5_hand[4][3];
    __shared__ unsigned char s_unclaimed_r5[4][3];

    __shared__ short s_riichi_at[4];
    __shared__ unsigned char s_riichi_tile[4];
    __shared__ unsigned char s_last_hand[4];
    __shared__ unsigned char s_last_meld_disc[4];

    __shared__ unsigned char s_dora_ind[34];
    __shared__ unsigned char s_dora_cnt[34];
    __shared__ unsigned char s_ind_red5[3];

    __shared__ unsigned char s_vis_melds[34];
    __shared__ unsigned char s_meld_red5[4][3];
    __shared__ unsigned char s_meld_cnt[4];
    __shared__ unsigned char s_pend_ckan_seat;

    __shared__ unsigned char s_opp_m_tot[3][34];
    __shared__ unsigned char s_opp_m_kind[3][5][34];
    __shared__ unsigned char s_opp_called[3][34];
    __shared__ unsigned char s_opp_consumed[3][34];
    __shared__ unsigned char s_opp_chi_pos[3][3][34];
    __shared__ unsigned char s_opp_kuikae[3][34];

    __shared__ unsigned char s_own_hand[34];
    __shared__ unsigned char s_pub_vis[34];
    __shared__ unsigned char s_unseen[34];

    // Union replay-only scratch (~1.1 KiB, dead after Phase C) with 1-opponent coalesced writeback staging
    // (34 * 92 * 2 B = 6,256 B = 391 uint4 + 34 * 5 B = 170 B -> ~9.0 KiB total SMEM, 2.5x occupancy lift!).
    struct ReplayScratch {
        unsigned char uncl_seat[4][34];
        unsigned char vism_seat[4][34];
        unsigned char discards[4];
        unsigned char riichi_tsumo[4];
        unsigned char streak[4];
        unsigned short recent_rate_f16[4];
        unsigned short recent_fill_f16[4];
        unsigned char first_meld_g[4];
        unsigned char last_meld_g[4];
        unsigned char dslm[4];
        unsigned char plms[4];
        unsigned char dora_ind_len;
        unsigned char open_meld_cnt[4];
        unsigned char meld_vis_dora[4];
        unsigned char rv_len[4];
        unsigned char rv_face[4][48];
        unsigned char rv_claimed[4][48];
        unsigned char m_len[4];
        unsigned char m_mk[4][4];
        unsigned char m_nt[4][4];
        unsigned char m_cidx[4][4];
        unsigned char m_tiles[4][4][4];
        unsigned char r_vis_melds[34];
        unsigned char r_taken[34];
        unsigned char br_ring[4][6];
        int br_total[4];
        unsigned char tlist[16];
        unsigned char pend_kan_tlist[16];
        unsigned char extra_faces[16];
        unsigned char rem_pon[16];
        unsigned long long tf_opp[3];
        int pend_kan_s;
        int pend_kan_nt;
        int last_ev_kan_mk;
    };
    struct TileStage {
        uint4 tile_v4[391];
        unsigned char cs_buf[170];
    };
    __shared__ union {
        ReplayScratch rp;
        TileStage st;
    } s_u;

    #define s_uncl_seat s_u.rp.uncl_seat
    #define s_vism_seat s_u.rp.vism_seat
    #define s_discards s_u.rp.discards
    #define s_riichi_tsumo s_u.rp.riichi_tsumo
    #define s_streak s_u.rp.streak
    #define s_recent_rate_f16 s_u.rp.recent_rate_f16
    #define s_recent_fill_f16 s_u.rp.recent_fill_f16
    #define s_first_meld_g s_u.rp.first_meld_g
    #define s_last_meld_g s_u.rp.last_meld_g
    #define s_dslm s_u.rp.dslm
    #define s_plms s_u.rp.plms
    #define s_dora_ind_len s_u.rp.dora_ind_len
    #define s_open_meld_cnt s_u.rp.open_meld_cnt
    #define s_meld_vis_dora s_u.rp.meld_vis_dora
    #define s_rv_len s_u.rp.rv_len
    #define s_rv_face s_u.rp.rv_face
    #define s_rv_claimed s_u.rp.rv_claimed
    #define s_m_len s_u.rp.m_len
    #define s_m_mk s_u.rp.m_mk
    #define s_m_nt s_u.rp.m_nt
    #define s_m_cidx s_u.rp.m_cidx
    #define s_m_tiles s_u.rp.m_tiles
    #define s_r_vis_melds s_u.rp.r_vis_melds
    #define s_r_taken s_u.rp.r_taken
    #define s_br_ring s_u.rp.br_ring
    #define s_br_total s_u.rp.br_total
    #define s_tlist s_u.rp.tlist
    #define s_pend_kan_tlist s_u.rp.pend_kan_tlist
    #define s_extra_faces s_u.rp.extra_faces
    #define s_rem_pon s_u.rp.rem_pon
    #define s_tf_opp s_u.rp.tf_opp
    #define s_pend_kan_s s_u.rp.pend_kan_s
    #define s_pend_kan_nt s_u.rp.pend_kan_nt
    #define s_last_ev_kan_mk s_u.rp.last_ev_kan_mk

    // Zero shared arrays collaboratively
    for (int i = tid; i < 4 * 34; i += blockDim.x) {
        int s = i / 34, t = i % 34;
        s_count[s][t] = 0;
        s_ep[s][t] = 0; s_lp[s][t] = 0; s_eg[s][t] = 0; s_lg[s][t] = 0;
        s_uncl_seat[s][t] = 0;
        s_vism_seat[s][t] = 0;
    }
    for (int i = tid; i < 3 * 34; i += blockDim.x) {
        int o = i / 34, t = i % 34;
        s_opp_m_tot[o][t] = 0;
        s_opp_called[o][t] = 0;
        s_opp_consumed[o][t] = 0;
        s_opp_kuikae[o][t] = 0;
        for (int k = 0; k < 5; ++k) s_opp_m_kind[o][k][t] = 0;
        for (int rl = 0; rl < 3; ++rl) s_opp_chi_pos[o][rl][t] = 0;
    }
    if (tid < 34) {
        s_dora_ind[tid] = 0;
        s_dora_cnt[tid] = 0;
        s_vis_melds[tid] = 0;
        s_r_vis_melds[tid] = 0;
        s_r_taken[tid] = 0;
        // Unpack 3-bit own_hand_packed (offset 18, 13 bytes)
        int bit_pos = tid * 3;
        int byte_idx = bit_pos >> 3;
        int shift = bit_pos & 7;
        unsigned int w16 = (unsigned int)hdr[18 + byte_idx]
                         | ((byte_idx + 1 < 13 ? (unsigned int)hdr[18 + byte_idx + 1] : 0u) << 8);
        s_own_hand[tid] = (unsigned char)((w16 >> shift) & 7u);
    }
    if (tid < 4) {
        s_hand_cut[tid] = 0ULL; s_draw_cut[tid] = 0ULL;
        s_aor[tid] = 0ULL; s_par[tid] = 0ULL; s_sl[tid] = 0ULL; s_phc[tid] = 0ULL;
        s_ppr[tid] = 0ULL; s_bfm[tid] = 0ULL; s_afm[tid] = 0ULL; s_alm[tid] = 0ULL;
        for (int su = 0; su < 3; ++su) {
            s_river_red5[tid][su] = 0;
            s_river_red5_hand[tid][su] = 0;
            s_unclaimed_r5[tid][su] = 0;
            s_meld_red5[tid][su] = 0;
        }
        s_discards[tid] = 0;
        s_riichi_at[tid] = -1;
        s_riichi_tile[tid] = 255;
        s_riichi_tsumo[tid] = 0;
        s_last_hand[tid] = 255;
        s_last_meld_disc[tid] = 255;
        s_streak[tid] = 0;
        s_recent_rate_f16[tid] = 0;
        s_recent_fill_f16[tid] = 0;
        s_first_meld_g[tid] = 0;
        s_last_meld_g[tid] = 0;
        s_dslm[tid] = 0;
        s_plms[tid] = 0;
        s_meld_cnt[tid] = 0;
        s_open_meld_cnt[tid] = 0;
        s_meld_vis_dora[tid] = 0;
        s_rv_len[tid] = 0;
        s_m_len[tid] = 0;
        s_br_total[tid] = 0;
    }
    if (tid == 0) {
        s_dora_ind_len = 0;
        s_ind_red5[0] = 0; s_ind_red5[1] = 0; s_ind_red5[2] = 0;
        s_pend_ckan_seat = 255;
        s_pend_kan_s = -1;
        s_pend_kan_nt = 0;
        s_last_ev_kan_mk = -1;
        s_tf_opp[0] = 0ULL; s_tf_opp[1] = 0ULL; s_tf_opp[2] = 0ULL;
    }
    __syncthreads();

    // Thread 0 replays the compact event opcode stream (~80 opcodes in L1 cache)
    // while Warp 1 (threads 32..63) simultaneously decodes var_bytes (candidates + sparse labels)!
    if (tid == 0) {
        const unsigned char* ebuf = ev_bytes + (size_t)r * ev_byte_stride;
        const int elen = ev_lens[r];
        const int row_phase = (hdr[0] >> 6) & 3;
        const bool row_complete = (hdr[0] & 1) == 0;
        int pos = 0;
        int slot = 0;
        int c_slot = 0;
        int g_disc = 0;
        unsigned char c_melds[4] = {0, 0, 0, 0};
        unsigned char awaiting_post[4] = {0, 0, 0, 0};
        int br_total[4] = {0, 0, 0, 0};
        int r_disc[4] = {0, 0, 0, 0};
        short r_riichi_at[4] = {-1, -1, -1, -1};
        int r_streak[4] = {0, 0, 0, 0};
        int r_dslm[4] = {0, 0, 0, 0};
        int r_plms[4] = {0, 0, 0, 0};
        int r_dora_n = 0;

        bool prev_nd_draw = false;
        bool prev_nd_cp = false;
        int prev_nd_actor = -1;
        bool viewer_at_draw = false;

        unsigned long long tf_opp[3] = {0ULL, 0ULL, 0ULL};
        int first_meld_slot = 999999;
        int r_decl_slot[3] = {-1, -1, -1};
        bool last_ev_kan_decl = false;
        int last_ev_kan_mk = -1;
        int last_ev_kan_face = -1;
        int last_ev_kan_seat = -1;
        bool last_ev_was_disc = false;
        int last_ev_disc_face = -1;
        int last_ev_disc_seat = -1;
        int pend_kan_s = -1;
        int pend_kan_nt = 0;

        unsigned short* ev_row_ptr = (events_out != nullptr && max_ev_slots > 0)
            ? (events_out + ((size_t)r * max_ev_slots) * 104) : nullptr;
        unsigned char* ev_val_ptr = (event_valid_out != nullptr && max_ev_slots > 0)
            ? (event_valid_out + (size_t)r * max_ev_slots) : nullptr;
        unsigned short* evc_row_ptr = (ev_c_out != nullptr && max_compact_slots > 0)
            ? (ev_c_out + ((size_t)r * max_compact_slots) * 104) : nullptr;
        unsigned short* evst_row_ptr = (ev_state_v6_out != nullptr && max_compact_slots > 0)
            ? (ev_state_v6_out + ((size_t)r * max_compact_slots) * 22) : nullptr;
        unsigned char* evvc_ptr = (ev_v_c_out != nullptr && max_compact_slots > 0)
            ? (ev_v_c_out + (size_t)r * max_compact_slots) : nullptr;
        unsigned char* ad_ptr = (after_draw_out != nullptr && max_compact_slots > 0)
            ? (after_draw_out + (size_t)r * max_compact_slots) : nullptr;
        unsigned char* ac_ptr = (after_call_out != nullptr && max_compact_slots > 0)
            ? (after_call_out + (size_t)r * max_compact_slots) : nullptr;

        unsigned long long passed_active[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        bool active_riichi[4] = {false, false, false, false};
        bool ever_missing_claim = false;
        int last_disc_seat = -1;
        int last_disc_tile = 0;
        bool has_prior_any_meld[4] = {false, false, false, false};
        int dslm_any[4] = {0, 0, 0, 0};

        auto emit_ev_state = [&](int cs, int actor_s, bool is_disc, bool has_face, int tile_t, int primary_f, bool post_meld_disc) {
            if (evst_row_ptr == nullptr || cs >= max_compact_slots) return;
            unsigned short* st_dst = evst_row_ptr + (size_t)cs * 22;
            bool has_actor = (actor_s >= 0 && actor_s < 4);
            bool vis_known = has_face && row_complete && !ever_missing_claim;
            bool r_known = has_actor && row_complete;
            bool s_known = is_disc && r_known;

            if (has_actor) {
                int atn = r_disc[actor_s] < 255 ? r_disc[actor_s] : 255;
                st_dst[0] = lut->div24[atn];
            }
            if (has_face) {
                for (int ss = 0; ss < 4; ++ss) {
                    int cnt_v = s_count[ss][tile_t] < 15 ? s_count[ss][tile_t] : 15;
                    st_dst[1 + ss] = lut->div4[cnt_v];
                }
                int ind_v = s_dora_ind[tile_t] < 15 ? s_dora_ind[tile_t] : 15;
                st_dst[6] = lut->div4[ind_v];
                if (s_dora_cnt[tile_t] > 0 || primary_f >= 34) {
                    st_dst[8] = 0x3C00;
                }
            }
            if (vis_known) {
                int mv = s_r_vis_melds[tile_t] < 15 ? s_r_vis_melds[tile_t] : 15;
                st_dst[5] = lut->div4[mv];
                int vtot = (int)s_count[0][tile_t] + (int)s_count[1][tile_t]
                         + (int)s_count[2][tile_t] + (int)s_count[3][tile_t]
                         + (int)s_r_vis_melds[tile_t] + (int)s_dora_ind[tile_t]
                         - (int)s_r_taken[tile_t];
                st_dst[7] = f32_to_f16_bits((float)vtot * 0.25f);
                st_dst[13] = 0x3C00;
            }
            int other_r_cnt = 0;
            if (r_known) {
                for (int oo = 0; oo < 4; ++oo) {
                    if (oo != actor_s && active_riichi[oo]) other_r_cnt += 1;
                }
                st_dst[9] = lut->div3[other_r_cnt];
                st_dst[14] = 0x3C00;
            }
            if (s_known) {
                int safe_cnt = 0;
                for (int oo = 0; oo < 4; ++oo) {
                    if (oo != actor_s && active_riichi[oo]) {
                        if (s_count[oo][tile_t] > 0 || ((passed_active[oo] >> tile_t) & 1ULL) != 0ULL) {
                            safe_cnt += 1;
                        }
                    }
                }
                if (safe_cnt > 0) st_dst[10] = 0x3C00;
                if (other_r_cnt > 0 && safe_cnt == other_r_cnt) st_dst[11] = 0x3C00;
                if (safe_cnt < other_r_cnt) st_dst[12] = 0x3C00;
                st_dst[15] = 0x3C00;
            }
            if (row_complete) st_dst[16] = 0x3C00;
            int gd_v = g_disc < 255 ? g_disc : 255;
            st_dst[17] = lut->div70[gd_v];
            if (has_actor) {
                int cm_v = c_melds[actor_s] < 15 ? c_melds[actor_s] : 15;
                st_dst[18] = lut->div4[cm_v];
                if (cm_v > 0) st_dst[19] = 0x3C00;
                if (has_prior_any_meld[actor_s]) {
                    int ds_v = dslm_any[actor_s] < 255 ? dslm_any[actor_s] : 255;
                    st_dst[21] = lut->div24[ds_v];
                }
            }
            if (post_meld_disc) st_dst[20] = 0x3C00;
        };

        while (pos < elen) {
            unsigned char b0 = ebuf[pos];
            unsigned short* dst_raw = (ev_row_ptr != nullptr && slot < max_ev_slots)
                ? (ev_row_ptr + (size_t)slot * 104) : nullptr;

            if (b0 < 0x80) {
                if (b0 < 0x04) {
                    // Draw (1 byte): omitted from compact events!
                    if (ev_val_ptr != nullptr && slot < max_ev_slots) ev_val_ptr[slot] = 1;
                    last_ev_kan_decl = false;
                    last_ev_kan_mk = -1;
                    last_ev_kan_face = -1;
                    last_ev_kan_seat = -1;
                    last_ev_was_disc = false;
                    last_ev_disc_face = -1;
                    last_ev_disc_seat = -1;
                    pend_kan_s = -1;
                    int s = b0 & 3;
                    if (dst_raw != nullptr) {
                        dst_raw[s] = 0x3C00;
                        dst_raw[4] = 0x3C00;
                    }
                    prev_nd_draw = true;
                    prev_nd_cp = false;
                    prev_nd_actor = s;
                    if (s == 0) viewer_at_draw = true;
                    else tf_opp[s - 1] = 0ULL;
                } else if (b0 < 0x0C || b0 >= 0x40) {
                    if (ev_val_ptr != nullptr && slot < max_ev_slots) ev_val_ptr[slot] = 1;
                    unsigned short* dst_c = (evc_row_ptr != nullptr && c_slot < max_compact_slots)
                        ? (evc_row_ptr + (size_t)c_slot * 104) : nullptr;
                    if (evvc_ptr != nullptr && c_slot < max_compact_slots) evvc_ptr[c_slot] = 1;
                    if (ad_ptr != nullptr && c_slot < max_compact_slots) ad_ptr[c_slot] = 0;
                    if (ac_ptr != nullptr && c_slot < max_compact_slots) ac_ptr[c_slot] = 0;

                    if (b0 < 0x08) {
                        int s = b0 & 3;
                        emit_ev_state(c_slot, s, false, false, 0, -1, false);
                        if (dst_raw != nullptr) { dst_raw[s] = 0x3C00; dst_raw[7] = 0x3C00; }
                        if (dst_c != nullptr)   { dst_c[s] = 0x3C00;   dst_c[7] = 0x3C00; }
                        // RiichiDeclared does NOT change prev_nd_draw / prev_nd_cp / prev_nd_actor / last_ev_kan_decl!
                    } else if (b0 < 0x0C) {
                        int s = b0 & 3;
                        emit_ev_state(c_slot, s, false, false, 0, -1, false);
                        active_riichi[s] = true;
                        if (dst_raw != nullptr) { dst_raw[s] = 0x3C00; dst_raw[8] = 0x3C00; }
                        if (dst_c != nullptr)   { dst_c[s] = 0x3C00;   dst_c[8] = 0x3C00; }
                        // RiichiEstablished does NOT change prev_nd_draw / prev_nd_cp / prev_nd_actor / last_ev_kan_decl!
                    } else {
                        int f = b0 & 0x3F;
                        if (f >= 37) f = 0;
                        int t = lut->face_to_type[f];
                        emit_ev_state(c_slot, -1, false, true, t, f, false);
                        s_dora_ind[t] += 1;
                        s_dora_cnt[lut->dora_next[t]] += 1;
                        r_dora_n += 1;
                        if (f >= 34) s_ind_red5[f - 34] = 1;
                        if (dst_raw != nullptr) { dst_raw[9] = 0x3C00; dst_raw[10 + f] = 0x3C00; }
                        if (dst_c != nullptr)   { dst_c[9] = 0x3C00;   dst_c[10 + f] = 0x3C00; }
                        // Dora does NOT update prev_nd_draw / prev_nd_actor / viewer_at_draw / last_ev_kan_decl!
                    }
                    c_slot += 1;
                } else {
                    // Reserved/corrupt opcode in [0x0C, 0x3F]: stop without emitting invalid slot!
                    break;
                }
                pos += 1;
            } else if (b0 < 0xC0) {
                // Discard (2 bytes)
                if (pos + 2 > elen) break;
                if (ev_val_ptr != nullptr && slot < max_ev_slots) ev_val_ptr[slot] = 1;
                last_ev_kan_decl = false;
                last_ev_kan_mk = -1;
                last_ev_kan_face = -1;
                last_ev_kan_seat = -1;
                pend_kan_s = -1;
                int f = ebuf[pos + 1];
                if (f >= 37) f = 0;
                int s = (b0 >> 3) & 3;
                last_ev_was_disc = true;
                last_ev_disc_face = f;
                last_ev_disc_seat = s;
                int orig = (b0 >> 1) & 3;
                bool decl_r = (b0 & 1) != 0;
                int t = lut->face_to_type[f];
                bool post_md = (prev_nd_cp && prev_nd_actor == s);
                emit_ev_state(c_slot, s, true, true, t, f, post_md);

                unsigned short* dst_c = (evc_row_ptr != nullptr && c_slot < max_compact_slots)
                    ? (evc_row_ptr + (size_t)c_slot * 104) : nullptr;
                if (evvc_ptr != nullptr && c_slot < max_compact_slots) evvc_ptr[c_slot] = 1;
                if (ad_ptr != nullptr && c_slot < max_compact_slots) {
                    ad_ptr[c_slot] = (prev_nd_draw && prev_nd_actor == s) ? 1 : 0;
                }
                if (ac_ptr != nullptr && c_slot < max_compact_slots) {
                    ac_ptr[c_slot] = post_md ? 1 : 0;
                }
                prev_nd_draw = false;
                prev_nd_cp = false;
                prev_nd_actor = s;
                if (s == 0) viewer_at_draw = false;

                const unsigned long long t_bit = 1ULL << t;
                for (int oo = 0; oo < 4; ++oo) {
                    if (oo != s && active_riichi[oo]) passed_active[oo] |= t_bit;
                }
                if (decl_r) active_riichi[s] = true;
                if (has_prior_any_meld[s]) dslm_any[s] += 1;
                last_disc_seat = s;
                last_disc_tile = t;

                if (dst_raw != nullptr) {
                    dst_raw[s] = 0x3C00; dst_raw[5] = 0x3C00; dst_raw[10 + f] = 0x3C00;
                    dst_raw[47 + orig] = 0x3C00;
                    if (decl_r) dst_raw[97] = 0x3C00;
                }
                if (dst_c != nullptr) {
                    dst_c[s] = 0x3C00; dst_c[5] = 0x3C00; dst_c[10 + f] = 0x3C00;
                    dst_c[47 + orig] = 0x3C00;
                    if (decl_r) dst_c[97] = 0x3C00;
                }
                c_slot += 1;

                int p_idx = r_disc[s];
                int g_idx = g_disc;
                r_disc[s] = p_idx + 1;
                g_disc = g_idx + 1;

                int rv_i = s_rv_len[s];
                if (rv_i < 48) {
                    s_rv_face[s][rv_i] = (unsigned char)f;
                    s_rv_claimed[s][rv_i] = 0;
                    s_rv_len[s] = (unsigned char)(rv_i + 1);
                }

                s_count[s][t] += 1;
                if (s_ep[s][t] == 0) s_ep[s][t] = (unsigned char)(p_idx + 1);
                s_lp[s][t] = (unsigned char)(p_idx + 1);
                if (s_eg[s][t] == 0) s_eg[s][t] = (unsigned char)(g_idx + 1);
                s_lg[s][t] = (unsigned char)(g_idx + 1);

                if (f >= 34) {
                    int su = f - 34;
                    s_river_red5[s][su] = 1;
                    if (orig == 0) s_river_red5_hand[s][su] = 1;
                }

                if (c_melds[s] == 0) {
                    s_bfm[s] |= t_bit;
                } else {
                    s_afm[s] |= t_bit;
                    s_alm[s] |= t_bit;
                    r_dslm[s] += 1;
                    if (orig == 1) r_plms[s] += 1;
                    else r_plms[s] = 0;
                }

                if (awaiting_post[s]) {
                    s_last_meld_disc[s] = (unsigned char)t;
                    awaiting_post[s] = 0;
                }

                if (decl_r) {
                    s_ppr[s] = s_phc[s];
                }

                if (orig == 0) {
                    s_hand_cut[s] |= t_bit;
                    r_streak[s] = 0;
                    s_phc[s] = 0ULL;
                } else if (orig == 1) {
                    s_draw_cut[s] |= t_bit;
                    r_streak[s] += 1;
                } else {
                    r_streak[s] = 0;
                    s_phc[s] = 0ULL;
                }

                if (r_riichi_at[s] >= 0) {
                    s_aor[s] |= t_bit;
                }
                if (decl_r) {
                    r_riichi_at[s] = (short)p_idx;
                    s_riichi_tile[s] = (unsigned char)t;
                    s_riichi_tsumo[s] = (orig == 1) ? 1 : 0;
                    if (s > 0) r_decl_slot[s - 1] = slot;
                } else if (r_riichi_at[s] < 0) {
                    if (orig == 0) s_last_hand[s] = (unsigned char)t;
                    s_br_ring[s][br_total[s] % 6] = (orig == 1) ? 1 : 0;
                    br_total[s] += 1;
                }

                s_sl[s] = 0ULL;
                if (s > 0) tf_opp[s - 1] = 0ULL;
                bool has_later_turn_act = false;
                if (row_phase == 2) {
                    int scan_p = pos + 2;
                    while (scan_p < elen) {
                        unsigned char nb0 = ebuf[scan_p];
                        if (nb0 < 0x04 || nb0 >= 0x80) { has_later_turn_act = true; break; }
                        scan_p += 1;
                    }
                }
                if (!(row_phase == 2 && !has_later_turn_act)) {
                    for (int o = 0; o < 4; ++o) {
                        if (o != s) {
                            if (r_riichi_at[o] >= 0) s_par[o] |= t_bit;
                            s_sl[o] |= t_bit;
                            s_phc[o] |= t_bit;
                        }
                    }
                }
                if (!(row_phase == 2 && !has_later_turn_act)) {
                    for (int o = 1; o < 4; ++o) {
                        if (o != s && row_complete) tf_opp[o - 1] |= t_bit;
                    }
                }
                pos += 2;
            } else {
                // Meld (2 + nt bytes)
                if (pos + 2 > elen) break;
                unsigned char b1 = ebuf[pos + 1];
                int nt = b1 & 0x0F;
                if (pos + 2 + nt > elen) break;
                if (ev_val_ptr != nullptr && slot < max_ev_slots) ev_val_ptr[slot] = 1;
                int mk = b0 & 7;
                if (mk > 4) mk = 4;
                int src = b1 >> 4;
                int s = (b0 >> 4) & 3;
                bool is_kan_decl = ((b0 >> 3) & 1) != 0;
                if (slot < first_meld_slot) first_meld_slot = slot;
                last_ev_kan_decl = is_kan_decl;
                last_ev_was_disc = false;
                last_ev_disc_face = -1;
                last_ev_disc_seat = -1;
                const unsigned char* raw_tlist = ebuf + pos + 2;
                bool has_no_called = ((mk == 0 || mk == 1 || mk == 2) && nt > 0 && (raw_tlist[0] & 0x80) != 0);
                for (int k = 0; k < nt; ++k) {
                    unsigned char tf = (k == 0 && has_no_called) ? (raw_tlist[0] & 0x7F) : raw_tlist[k];
                    if (tf >= 37) tf = 0;
                    s_tlist[k] = tf;
                }

                unsigned short* dst_c = (evc_row_ptr != nullptr && c_slot < max_compact_slots)
                    ? (evc_row_ptr + (size_t)c_slot * 104) : nullptr;
                if (evvc_ptr != nullptr && c_slot < max_compact_slots) evvc_ptr[c_slot] = 1;
                if (ad_ptr != nullptr && c_slot < max_compact_slots) ad_ptr[c_slot] = 0;
                if (ac_ptr != nullptr && c_slot < max_compact_slots) ac_ptr[c_slot] = 0;
                prev_nd_draw = false;
                prev_nd_cp = (!is_kan_decl && (mk == 0 || mk == 1));
                prev_nd_actor = s;
                if (s == 0) viewer_at_draw = false;
                else if (!is_kan_decl) tf_opp[s - 1] = 0ULL;

                // R9-O9: Track unique meld faces in registers (`n_u <= nt <= 4`), replacing three 37-element loops.
                bool has_red = false;
                unsigned char u_face[16];
                unsigned char u_cnt[16];
                int n_u = 0;
                for (int k = 0; k < nt; ++k) {
                    unsigned char mf = s_tlist[k];
                    if (mf >= 34) has_red = true;
                    int found = -1;
                    for (int j = 0; j < n_u; ++j) {
                        if (u_face[j] == mf) { found = j; break; }
                    }
                    if (found >= 0) {
                        if (u_cnt[found] < 4) u_cnt[found] += 1;
                    } else if (n_u < 16) {
                        u_face[n_u] = mf;
                        u_cnt[n_u] = 1;
                        n_u += 1;
                    }
                }
                int pf = -1;
                if ((mk == 0 || mk == 1 || mk == 2) && nt > 0 && !has_no_called) pf = s_tlist[0];
                else if (mk == 3 && nt > 0) pf = s_tlist[nt - 1];
                bool hf_m = (pf >= 0 && pf < 37);
                int pt_m = hf_m ? (int)lut->face_to_type[pf] : 0;
                emit_ev_state(c_slot, s, false, hf_m, pt_m, pf, false);

                if (is_kan_decl) {
                    last_ev_kan_mk = mk;
                    // R7-B5: Match `public_priors_v6.py` 1..37 weighted argmax fallback on ClosedKan (prefers red-5).
                    if (pf >= 0) {
                        last_ev_kan_face = pf;
                    } else if (nt > 0) {
                        int mf_max = (int)s_tlist[0];
                        for (int k = 1; k < nt; ++k) {
                            if ((int)s_tlist[k] > mf_max) mf_max = (int)s_tlist[k];
                        }
                        last_ev_kan_face = mf_max;
                    } else {
                        last_ev_kan_face = -1;
                    }
                    last_ev_kan_seat = s;
                    if (mk == 3 || mk == 4) {
                        pend_kan_s = s;
                        pend_kan_nt = nt;
                        for (int k = 0; k < nt; ++k) s_pend_kan_tlist[k] = s_tlist[k];
                    } else {
                        pend_kan_s = -1;
                    }
                    // R6-B5(3) Option A: A passed AddedKan (kakan) Chankan declaration triggers temporary furiten
                    // on the kakan tile type for all non-acting opponents until their next turn action.
                    if (mk == 3 && hf_m && row_complete) {
                        bool has_later_turn_act = false;
                        if (row_phase == 2) {
                            int scan_p = pos + 2 + nt;
                            while (scan_p < elen) {
                                unsigned char nb0 = ebuf[scan_p];
                                if (nb0 < 0x04 || nb0 >= 0x80) { has_later_turn_act = true; break; }
                                scan_p += 1;
                            }
                        }
                        if (!(row_phase == 2 && !has_later_turn_act)) {
                            unsigned long long m_bit = 1ULL << pt_m;
                            for (int o = 1; o < 4; ++o) {
                                if (o != s) tf_opp[o - 1] |= m_bit;
                            }
                        }
                    }
                } else {
                    last_ev_kan_mk = -1;
                    last_ev_kan_face = -1;
                    last_ev_kan_seat = -1;
                    pend_kan_s = -1;
                }

                int chi_role = -1;
                if (pf >= 0 && mk == 0) {
                    int min_t = 99;
                    for (int k = 0; k < nt; ++k) {
                        int mt = lut->face_to_type[s_tlist[k]];
                        if (mt < min_t) min_t = mt;
                    }
                    int diff = (int)lut->face_to_type[pf] - min_t;
                    chi_role = diff < 0 ? 0 : (diff < 2 ? diff : 2);
                }

                for (int pass = 0; pass < 2; ++pass) {
                    unsigned short* dst = (pass == 0) ? dst_raw : dst_c;
                    if (dst == nullptr) continue;
                    dst[s] = 0x3C00;
                    dst[6] = 0x3C00;
                    dst[92 + mk] = 0x3C00;
                    if (is_kan_decl) dst[98] = 0x3C00;
                    if (src < 4) {
                        dst[50 + src] = 0x3C00;
                        dst[91] = 0x3C00;
                    }
                    for (int j = 0; j < n_u; ++j) {
                        dst[54 + u_face[j]] = lut->div4[u_cnt[j]];
                    }
                    if (pf >= 0 && pf < 37) {
                        dst[10 + pf] = 0x3C00;
                        if (pf >= 34) dst[102] = 0x3C00;
                        if (chi_role >= 0) dst[99 + chi_role] = 0x3C00;
                    }
                    if (has_red) dst[103] = 0x3C00;
                }
                c_slot += 1;

                if (!is_kan_decl) {
                    if (mk == 3) {
                        unsigned long long seen_t = 0ULL;
                        for (int k = 0; k < nt; ++k) seen_t |= (1ULL << lut->face_to_type[s_tlist[k]]);
                        while (seen_t != 0ULL) {
                            int tt = __ffsll((long long)seen_t) - 1;
                            s_r_vis_melds[tt] += 1;
                            seen_t &= (seen_t - 1ULL);
                        }
                    } else {
                        for (int j = 0; j < n_u; ++j) {
                            s_r_vis_melds[lut->face_to_type[u_face[j]]] += u_cnt[j];
                        }
                    }
                    if (mk == 0 || mk == 1 || mk == 2) {
                        bool has_called_t = false;
                        if (last_disc_seat >= 0) {
                            for (int k = 0; k < nt; ++k) {
                                if ((int)lut->face_to_type[s_tlist[k]] == last_disc_tile) {
                                    has_called_t = true;
                                    break;
                                }
                            }
                        }
                        bool is_claim = (last_disc_seat >= 0 && src < 4 && src == last_disc_seat && has_called_t);
                        if (is_claim) s_r_taken[last_disc_tile] += 1;
                        else ever_missing_claim = true;
                    }
                    has_prior_any_meld[s] = true;
                    dslm_any[s] = 0;

                    s_phc[s] = 0ULL;
                    if (mk != 3) c_melds[s] += 1;
                    unsigned char g_mark = (unsigned char)(g_disc > 0 ? g_disc : 1);
                    if (s_first_meld_g[s] == 0) s_first_meld_g[s] = g_mark;
                    s_last_meld_g[s] = g_mark;
                    s_alm[s] = 0ULL;
                    r_dslm[s] = 0;
                    r_plms[s] = 0;
                    if (mk == 0 || mk == 1) awaiting_post[s] = 1;

                    if (mk == 0 || mk == 1 || mk == 2) {
                        if (nt > 0 && src < 4) {
                            if (!has_no_called) {
                                int called = s_tlist[0];
                                for (int rv = (int)s_rv_len[src] - 1; rv >= 0; --rv) {
                                    if (s_rv_face[src][rv] == called && !s_rv_claimed[src][rv]) {
                                        s_rv_claimed[src][rv] = 1;
                                        break;
                                    }
                                }
                            } else {
                                for (int rv = (int)s_rv_len[src] - 1; rv >= 0; --rv) {
                                    if (s_rv_claimed[src][rv]) continue;
                                    unsigned char rf = s_rv_face[src][rv];
                                    bool matched = false;
                                    for (int k = 0; k < nt; ++k) {
                                        if (s_tlist[k] == rf) {
                                            matched = true;
                                            break;
                                        }
                                    }
                                    if (matched) {
                                        s_rv_claimed[src][rv] = 1;
                                        break;
                                    }
                                }
                            }
                        }
                        int mi = s_m_len[s];
                        if (mi < 4) {
                            int nt_c = nt < 4 ? nt : 4;
                            s_m_mk[s][mi] = (unsigned char)mk;
                            s_m_nt[s][mi] = (unsigned char)nt_c;
                            s_m_cidx[s][mi] = has_no_called ? 255 : 0;
                            for (int k = 0; k < nt_c; ++k) s_m_tiles[s][mi][k] = s_tlist[k];
                            s_m_len[s] = (unsigned char)(mi + 1);
                        }
                    } else if (mk == 4) {
                        int mi = s_m_len[s];
                        if (mi < 4) {
                            int nt_c = nt < 4 ? nt : 4;
                            s_m_mk[s][mi] = 4;
                            s_m_nt[s][mi] = (unsigned char)nt_c;
                            s_m_cidx[s][mi] = 255;
                            for (int k = 0; k < nt_c; ++k) s_m_tiles[s][mi][k] = s_tlist[k];
                            s_m_len[s] = (unsigned char)(mi + 1);
                        }
                    } else if (nt > 0) { // AddedKan (mk == 3)
                        int added = s_tlist[nt - 1];
                        int added_t = lut->face_to_type[added];
                        unsigned long long kbit = 1ULL << added_t;
                        for (int o = 0; o < 4; ++o) {
                            if (o != s) {
                                if (r_riichi_at[o] >= 0) s_par[o] |= kbit;
                                if (active_riichi[o]) passed_active[o] |= kbit;
                                s_sl[o] |= kbit;
                                s_phc[o] |= kbit;
                            }
                        }
                        int m_tot = s_m_len[s];
                        for (int mi = 0; mi < m_tot; ++mi) {
                            if (s_m_mk[s][mi] == 1 && s_m_nt[s][mi] > 0 && lut->face_to_type[s_m_tiles[s][mi][0]] == added_t) {
                                s_m_mk[s][mi] = 3;
                                int cur_nt = s_m_nt[s][mi];
                                if (cur_nt < 4) {
                                    s_m_tiles[s][mi][cur_nt] = (unsigned char)added;
                                    s_m_nt[s][mi] = (unsigned char)(cur_nt + 1);
                                }
                                break;
                            }
                        }
                    }
                }
                pos += 2 + nt;
            }
            slot += 1;
        }

        if (at_draw_out != nullptr) {
            at_draw_out[r] = viewer_at_draw ? 1 : 0;
        }
        if (is_chankan_out != nullptr) {
            is_chankan_out[r] = (row_phase == 2 && slot > 0 && last_ev_kan_decl && last_ev_kan_mk == 3) ? 1 : 0;
        }
        if (is_ankan_ck_out != nullptr) {
            is_ankan_ck_out[r] = (row_phase == 2 && slot > 0 && last_ev_kan_decl && last_ev_kan_mk == 4) ? 1 : 0;
        }
        if (chankan_face_out != nullptr) {
            chankan_face_out[r] = (row_phase == 2 && slot > 0 && last_ev_kan_decl)
                ? (signed char)last_ev_kan_face : (signed char)-1;
        }
        if (kan_actor_opp_out != nullptr) {
            bool is_ck_any = (row_phase == 2 && slot > 0 && last_ev_kan_decl && (last_ev_kan_mk == 3 || last_ev_kan_mk == 4));
            for (int oi = 0; oi < 3; ++oi) {
                kan_actor_opp_out[r * 3 + oi] = (is_ck_any && last_ev_kan_seat == oi + 1) ? 1 : 0;
            }
        }
        bool is_dr_row = (row_phase == 2 && slot > 0 && last_ev_was_disc);
        if (is_disc_resp_out != nullptr) {
            is_disc_resp_out[r] = is_dr_row ? 1 : 0;
        }
        if (disc_resp_face_out != nullptr) {
            disc_resp_face_out[r] = is_dr_row ? (signed char)last_ev_disc_face : (signed char)-1;
        }
        if (disc_actor_opp_out != nullptr) {
            for (int oi = 0; oi < 3; ++oi) {
                disc_actor_opp_out[r * 3 + oi] = (is_dr_row && last_ev_disc_seat == oi + 1) ? 1 : 0;
            }
        }
        for (int oi = 0; oi < 3; ++oi) s_tf_opp[oi] = tf_opp[oi];
        if (interrupted_r_out != nullptr) {
            for (int oi = 0; oi < 3; ++oi) {
                interrupted_r_out[r * 3 + oi] = (row_complete && r_decl_slot[oi] >= 0 && first_meld_slot < r_decl_slot[oi]) ? 1 : 0;
            }
        }
        if (unintr_first_r_out != nullptr) {
            for (int oi = 0; oi < 3; ++oi) {
                unintr_first_r_out[r * 3 + oi] = (row_complete && r_decl_slot[oi] >= 0 && r_decl_slot[oi] < first_meld_slot) ? 1 : 0;
            }
        }
        s_dora_ind_len = (unsigned char)(r_dora_n < 15 ? r_dora_n : 15);
        for (int s = 0; s < 4; ++s) {
            s_discards[s] = (unsigned char)r_disc[s];
            s_riichi_at[s] = r_riichi_at[s];
            s_streak[s] = (unsigned char)r_streak[s];
            s_dslm[s] = (unsigned char)r_dslm[s];
            s_plms[s] = (unsigned char)r_plms[s];
            s_br_total[s] = br_total[s];
        }
        s_pend_kan_s = pend_kan_s;
        s_pend_kan_nt = pend_kan_nt;
        s_last_ev_kan_mk = last_ev_kan_mk;
    }

    // Warp 1 (threads 32..63) collaboratively decodes var_bytes (candidates + sparse reader-v3 targets)
    // in parallel with Thread 0, eliminating serial 36-dim candidate & 35-yaku loops!
    if (tid >= 32 && tid < 64) {
        const int lane = tid - 32;
        const unsigned char* vb = var_bytes + (size_t)r * var_byte_stride;
        const int vlen = var_lens[r];
        const bool ron_present = ((hdr[0] >> 1) & 1) != 0;
        int p = 0;
        if (p < vlen) {
            int w = vb[p++];
            if (p + w <= vlen) {
                unsigned short* cand_r = (candidates_out != nullptr) ? (candidates_out + ((size_t)r * max_cand_slots) * 36) : nullptr;
                unsigned char* cv_r = (cand_valid_out != nullptr) ? (cand_valid_out + (size_t)r * max_cand_slots) : nullptr;
                unsigned char* rv_r = (ron_valid_out != nullptr) ? (ron_valid_out + ((size_t)r * max_cand_slots) * 3) : nullptr;
                int w_lim = w < max_cand_slots ? w : max_cand_slots;
                for (int ci = 0; ci < w_lim; ++ci) {
                    if (cand_r != nullptr) {
                        unsigned char code = vb[p + ci] & 0x7F;
                        for (int d = lane; d < 36; d += 32) {
                            cand_r[ci * 36 + d] = lut->cand_table[code][d];
                        }
                    }
                    if (lane == 0) {
                        if (cv_r != nullptr) cv_r[ci] = 1;
                        if (ron_present && rv_r != nullptr) {
                            rv_r[ci * 3 + 0] = 1;
                            rv_r[ci * 3 + 1] = 1;
                            rv_r[ci * 3 + 2] = 1;
                        }
                    }
                }
                p += w;

                if (p < vlen) {
                    int nr = vb[p++];
                    if (p + nr <= vlen) {
                        if (ron_target_out != nullptr) {
                            unsigned char* rt_r = ron_target_out + ((size_t)r * max_cand_slots) * 3;
                            for (int k = lane; k < nr; k += 32) {
                                unsigned char ridx = vb[p + k];
                                int ci = ridx / 3;
                                int oi = ridx % 3;
                                if (ci < max_cand_slots) rt_r[ci * 3 + oi] = 1;
                            }
                        }
                        p += nr;

                        if (p + 13 <= vlen) {
                            const unsigned char* cm = vb + p;
                            p += 13;
                            // R7-O3: 32-lane O(1) `__popcll` prefix-sum decode of `count_target_out`.
                            unsigned long long lo64 =
                                  (unsigned long long)cm[0]
                                | ((unsigned long long)cm[1] << 8)
                                | ((unsigned long long)cm[2] << 16)
                                | ((unsigned long long)cm[3] << 24)
                                | ((unsigned long long)cm[4] << 32)
                                | ((unsigned long long)cm[5] << 40)
                                | ((unsigned long long)cm[6] << 48)
                                | ((unsigned long long)cm[7] << 56);
                            unsigned long long hi64 =
                                  (unsigned long long)cm[8]
                                | ((unsigned long long)cm[9] << 8)
                                | ((unsigned long long)cm[10] << 16)
                                | ((unsigned long long)cm[11] << 24)
                                | ((unsigned long long)(cm[12] & 0x3F) << 32);
                            int nnz_lo = __popcll(lo64);
                            int nnz = nnz_lo + __popcll(hi64);
                            int val_bytes = (nnz * 2 + 7) / 8;
                            if (p + val_bytes <= vlen) {
                                const unsigned char* cvals = vb + p;
                                p += val_bytes;
                                if (count_target_out != nullptr) {
                                    unsigned char* ct_r = count_target_out + (size_t)r * 102;
                                    for (int flat = lane; flat < 102; flat += 32) {
                                        int val_idx = -1;
                                        if (flat < 64) {
                                            if (((lo64 >> flat) & 1ULL) != 0ULL) {
                                                val_idx = __popcll(lo64 & ((1ULL << flat) - 1ULL));
                                            }
                                        } else {
                                            int sh = flat - 64;
                                            if (((hi64 >> sh) & 1ULL) != 0ULL) {
                                                val_idx = nnz_lo + __popcll(hi64 & ((1ULL << sh) - 1ULL));
                                            }
                                        }
                                        if (val_idx >= 0) {
                                            unsigned char raw_b = cvals[val_idx >> 2];
                                            unsigned char cnt_m1 = (raw_b >> ((val_idx & 3) * 2)) & 3;
                                            ct_r[flat] = (unsigned char)(cnt_m1 + 1);
                                        }
                                    }
                                }

                                if (p < vlen) {
                                    int n_wait = vb[p++];
                                    if (p + n_wait <= vlen) {
                                        if (wait_target_out != nullptr) {
                                            unsigned char* wt_r = wait_target_out + (size_t)r * 102;
                                            for (int k = lane; k < n_wait; k += 32) {
                                                unsigned char widx = vb[p + k];
                                                if (widx < 102) wt_r[widx] = 1;
                                            }
                                        }
                                        p += n_wait;

                                        if (p < vlen) {
                                            int n_sh = vb[p++];
                                            if (p + 2 * n_sh <= vlen) {
                                                if (shape_target_out != nullptr) {
                                                    unsigned char* sht_r = shape_target_out + (size_t)r * (111 * 7);
                                                    for (int idx = lane; idx < n_sh * 7; idx += 32) {
                                                        int k = idx / 7;
                                                        int b = idx % 7;
                                                        int slot111 = vb[p + 2 * k];
                                                        unsigned char m7 = vb[p + 2 * k + 1];
                                                        if (slot111 < 111) {
                                                            sht_r[slot111 * 7 + b] = (m7 >> b) & 1;
                                                        }
                                                    }
                                                }
                                                if (shape_valid_out != nullptr) {
                                                    unsigned char* shv_r = shape_valid_out + (size_t)r * 111;
                                                    for (int k = lane; k < n_sh; k += 32) {
                                                        int slot111 = vb[p + 2 * k];
                                                        if (slot111 < 111) {
                                                            shv_r[slot111] = 1;
                                                        }
                                                    }
                                                }
                                                p += 2 * n_sh;

                                                if (p < vlen) {
                                                    int n_win = vb[p++];
                                                    if (p + 7 * n_win <= vlen) {
                                                        unsigned char* bwt_r = (base_win_target_out != nullptr) ? (base_win_target_out + (size_t)r * 222) : nullptr;
                                                        unsigned char* ht_r  = (han_target_out != nullptr) ? (han_target_out + (size_t)r * 222) : nullptr;
                                                        unsigned char* ft_r  = (fu_target_out != nullptr) ? (fu_target_out + (size_t)r * 222) : nullptr;
                                                        unsigned char* fv_r  = (fu_valid_out != nullptr) ? (fu_valid_out + (size_t)r * 222) : nullptr;
                                                        unsigned char* yt_r  = (yaku_target_out != nullptr) ? (yaku_target_out + (size_t)r * (222 * 35)) : nullptr;
                                                        for (int k = 0; k < n_win; ++k) {
                                                            const unsigned char* wp = vb + p + 7 * k;
                                                            int ws = wp[0];
                                                            if (ws < 222) {
                                                                if (lane == 0) {
                                                                    unsigned char hv = wp[1];
                                                                    unsigned char fu_code = wp[6] >> 5;
                                                                    if (bwt_r != nullptr) bwt_r[ws] = 1;
                                                                    if (ht_r != nullptr) ht_r[ws] = hv;
                                                                    if (fu_code <= 6) {
                                                                        if ((int)fu_code > max_fu) {
                                                                            if (fu_err_out != nullptr) atomicMax(fu_err_out, (unsigned int)fu_code);
                                                                        } else {
                                                                            if (fv_r != nullptr) fv_r[ws] = 1;
                                                                            if (ft_r != nullptr) ft_r[ws] = fu_code;
                                                                        }
                                                                    }
                                                                }
                                                                if (yt_r != nullptr) {
                                                                    unsigned long long ymask = (unsigned long long)wp[2]
                                                                        | ((unsigned long long)wp[3] << 8)
                                                                        | ((unsigned long long)wp[4] << 16)
                                                                        | ((unsigned long long)wp[5] << 24)
                                                                        | ((unsigned long long)(wp[6] & 0x1F) << 32);
                                                                    int ybase = ws * 35;
                                                                    for (int y = lane; y < 35; y += 32) {
                                                                        yt_r[ybase + y] = (unsigned char)((ymask >> y) & 1ULL);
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
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    // Parse header scalars
    const unsigned char flags = hdr[0];
    const unsigned short ri = read_u16_le(hdr + 1);
    const unsigned char honba = hdr[3];
    const unsigned char sticks = hdr[4];
    const unsigned short pot_bonus_bits = read_u16_le(hdr + 5);
    const unsigned char sf = hdr[7];
    const unsigned short self_score_bits = read_u16_le(hdr + 31);

    const int round_w = ri & 3;
    const int kyoku_m1 = (ri >> 2) & 3;
    const int dealer = (ri >> 4) & 3;
    const int live_w = (ri >> 6) & 0x7F;
    const bool under_30k = ((ri >> 13) & 1) != 0;
    const int self_rank = (ri >> 14) & 3;
    const int self_riichi = (sf >> 3) & 3;
    const bool self_is_open = ((sf >> 5) & 1) != 0;
    const int phase = (flags >> 6) & 3;
    const bool domain_ml = ((flags >> 5) & 1) != 0;

    // R7-O3: Parallelize `temp_furiten_out` across 102 threads & 4-seat post-event aggregation across `tid < 4`.
    if (tid < 102 && temp_furiten_out != nullptr) {
        int oi = tid / 34;
        int tt = tid % 34;
        temp_furiten_out[(size_t)r * 102 + tid] = (unsigned char)((s_tf_opp[oi] >> tt) & 1ULL);
    }
    if (tid < 4) {
        int s = tid;
        int br_t = s_br_total[s];
        int n_br = br_t < 6 ? br_t : 6;
        if (n_br > 0) {
            int sum_br = 0;
            int start_br = br_t - n_br;
            for (int j = 0; j < n_br; ++j) {
                sum_br += s_br_ring[s][(start_br + j) % 6];
            }
            s_recent_rate_f16[s] = f32_to_f16_bits((float)sum_br / (float)n_br);
            s_recent_fill_f16[s] = f32_to_f16_bits((float)n_br / 6.0f);
        }

        int rvl = s_rv_len[s];
        for (int rv = 0; rv < rvl; ++rv) {
            if (!s_rv_claimed[s][rv]) {
                int rf = s_rv_face[s][rv];
                s_uncl_seat[s][lut->face_to_type[rf]] += 1;
                if (rf >= 34) s_unclaimed_r5[s][rf - 34] = 1;
            }
        }

        int nm = s_m_len[s];
        s_meld_cnt[s] = (unsigned char)(nm < 4 ? nm : 4);
        int open_cnt = 0;
        int vis_dora = 0;
        for (int mi = 0; mi < nm; ++mi) {
            int mk = s_m_mk[s][mi];
            int nt = s_m_nt[s][mi];
            int c_idx = s_m_cidx[s][mi];
            if (mk != 4) open_cnt += 1;
            bool is_last = (mi + 1 == nm);
            for (int ti = 0; ti < nt; ++ti) {
                int mf = s_m_tiles[s][mi][ti];
                int mt = lut->face_to_type[mf];
                s_vism_seat[s][mt] += 1;
                vis_dora += (int)s_dora_cnt[mt];
                if (mf >= 34) {
                    s_meld_red5[s][mf - 34] = 1;
                    vis_dora += 1;
                }
                if (s > 0) {
                    int oi = s - 1;
                    s_opp_m_tot[oi][mt] += 1;
                    s_opp_m_kind[oi][mk][mt] += 1;
                    if (c_idx == ti) s_opp_called[oi][mt] += 1;
                    else s_opp_consumed[oi][mt] += 1;
                }
            }
            if (s > 0 && c_idx < nt) {
                int oi = s - 1;
                int ct = lut->face_to_type[s_m_tiles[s][mi][c_idx]];
                if (mk == 0) {
                    int min_t = 99;
                    for (int ti = 0; ti < nt; ++ti) {
                        int mt = lut->face_to_type[s_m_tiles[s][mi][ti]];
                        if (mt < min_t) min_t = mt;
                    }
                    int role = (ct - min_t) < 2 ? (ct - min_t) : 2;
                    s_opp_chi_pos[oi][role][ct] = 1;
                    if (is_last) {
                        s_opp_kuikae[oi][ct] = 1;
                        if (role == 0 && (min_t % 9) + 3 <= 8) s_opp_kuikae[oi][min_t + 3] = 1;
                        else if (role == 2 && (min_t % 9) >= 1) s_opp_kuikae[oi][min_t - 1] = 1;
                    }
                } else if (mk == 1 && is_last) {
                    s_opp_kuikae[oi][ct] = 1;
                }
            }
        }
        s_open_meld_cnt[s] = (unsigned char)(open_cnt < 4 ? open_cnt : 4);
        s_meld_vis_dora[s] = (unsigned char)vis_dora;

        // Pending Kan extra visible faces (at most one seat `s == s_pend_kan_s` enters -> zero races).
        if (phase == 2 && s == s_pend_kan_s && s_pend_kan_nt > 0) {
            int n_extra = 0;
            if (s_last_ev_kan_mk == 4) {
                s_pend_ckan_seat = (unsigned char)s;
                for (int k = 0; k < s_pend_kan_nt; ++k) s_extra_faces[n_extra++] = s_pend_kan_tlist[k];
            } else if (s_last_ev_kan_mk == 3) {
                int tgt_t = lut->face_to_type[s_pend_kan_tlist[0]];
                int pon_mi = -1;
                for (int mi = 0; mi < nm; ++mi) {
                    if (s_m_mk[s][mi] == 1 && s_m_nt[s][mi] > 0
                            && lut->face_to_type[s_m_tiles[s][mi][0]] == tgt_t) {
                        pon_mi = mi;
                        break;
                    }
                }
                if (pon_mi >= 0) {
                    int rem_n = s_m_nt[s][pon_mi];
                    for (int j = 0; j < rem_n; ++j) s_rem_pon[j] = s_m_tiles[s][pon_mi][j];
                    for (int k = 0; k < s_pend_kan_nt; ++k) {
                        unsigned char kf = s_pend_kan_tlist[k];
                        bool matched = false;
                        for (int j = 0; j < rem_n; ++j) {
                            if (s_rem_pon[j] == kf) {
                                s_rem_pon[j] = 255;
                                matched = true;
                                break;
                            }
                        }
                        if (!matched) s_extra_faces[n_extra++] = kf;
                    }
                } else {
                    s_extra_faces[n_extra++] = s_pend_kan_tlist[s_pend_kan_nt - 1];
                }
            }
            for (int k = 0; k < n_extra; ++k) {
                int ef = s_extra_faces[k];
                int et = lut->face_to_type[ef];
                s_vism_seat[s][et] += 1;
                s_meld_vis_dora[s] += s_dora_cnt[et];
                if (ef >= 34) {
                    s_meld_red5[s][ef - 34] = 1;
                    s_meld_vis_dora[s] += 1;
                }
            }
        }
    }
    __syncthreads();

    // Reduce per-seat unclaimed/visible-meld counts & compute pub_vis & unseen across 34 tile types
    if (tid < 34) {
        int uc = (int)s_uncl_seat[0][tid] + (int)s_uncl_seat[1][tid]
               + (int)s_uncl_seat[2][tid] + (int)s_uncl_seat[3][tid];
        int vm = (int)s_vism_seat[0][tid] + (int)s_vism_seat[1][tid]
               + (int)s_vism_seat[2][tid] + (int)s_vism_seat[3][tid];
        s_vis_melds[tid] = (unsigned char)vm;
        int pv = (int)s_dora_ind[tid] + uc + vm;
        int un = 4 - (int)s_own_hand[tid] - pv;
        if (un < 0) un = 0;
        if (un > 4) un = 4;
        s_pub_vis[tid] = (unsigned char)pv;
        s_unseen[tid] = (unsigned char)un;
    }

    // Write prefix[518], unknown_red, shanten_target/valid, tenpai_target, global_ctx, opp_ctx
    if (tid == 0) {
        if (prefix_out != nullptr && (flags & 1) != 0) {
            prefix_out[(size_t)r * 519 + 518] = 0x3C00;
        }
        if (unknown_red_out != nullptr) {
            unknown_red_out[r * 3 + 0] = (flags >> 2) & 1;
            unknown_red_out[r * 3 + 1] = (flags >> 3) & 1;
            unknown_red_out[r * 3 + 2] = (flags >> 4) & 1;
        }
        if (completed_hands_out != nullptr) {
            completed_hands_out[r] = hdr[87];
        }

        if (global_ctx_out != nullptr) {
            unsigned short* gctx = global_ctx_out + (size_t)r * 36;
            gctx[round_w] = 0x3C00;
            gctx[4 + kyoku_m1] = 0x3C00;
            int rw_clamped = round_w < 2 ? round_w : 2;
            gctx[8] = f32_to_f16_bits((float)(rw_clamped * 4 + kyoku_m1) / 7.0f);
            bool is_all_last = ((round_w == 1) && (kyoku_m1 == 3)) || (round_w >= 2);
            bool is_s3_plus  = ((round_w == 1) && (kyoku_m1 >= 2)) || (round_w >= 2);
            if (is_all_last) gctx[9] = 0x3C00;
            if (is_s3_plus)  gctx[10] = 0x3C00;
            gctx[11] = lut->div5[clamp15((int)honba)];
            gctx[12] = lut->div5[clamp15((int)sticks)];
            gctx[13] = pot_bonus_bits;
            gctx[14] = lut->div70[live_w];
            if (live_w <= 16) gctx[15] = 0x3C00;
            if (live_w <= 8)  gctx[16] = 0x3C00;
            gctx[17] = lut->div5[clamp15((int)s_dora_ind_len)];
            if (under_30k)    gctx[18] = 0x3C00;
            if (domain_ml)    gctx[19] = 0x3C00;
            if (phase == 2)   gctx[20] = 0x3C00;
            if (phase == 1)   gctx[21] = 0x3C00;
            int self_since_r = (s_riichi_at[0] >= 0) ? max(0, (int)s_discards[0] - (int)s_riichi_at[0]) : 0;
            if (self_riichi == 2) gctx[22] = 0x3C00;
            if (self_riichi == 1) gctx[23] = 0x3C00;
            gctx[24] = lut->div24[self_since_r];
            gctx[25] = lut->div4[s_meld_cnt[0]];
            if (self_is_open) gctx[26] = 0x3C00;
            if (dealer == 0)  gctx[27] = 0x3C00;
            gctx[28] = self_score_bits;
            gctx[29 + self_rank] = 0x3C00;
            gctx[33] = lut->div24[s_discards[0]];
            int st0 = s_streak[0] < 8 ? s_streak[0] : 8;
            gctx[34] = lut->div8[st0];
            int mr0 = (int)s_meld_red5[0][0] + (int)s_meld_red5[0][1] + (int)s_meld_red5[0][2];
            gctx[35] = lut->div3[mr0];
        }
    }

    if (tid < 63 && opp_hist_out != nullptr) {
        const int active_cols[21] = {0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 26, 28, 29};
        int oi = tid / 21;
        int k = tid % 21;
        unsigned short bits = read_u16_le(hdr + 88 + tid * 2);
        unsigned short* oh = opp_hist_out + ((size_t)r * 3 + oi) * 32;
        oh[active_cols[k]] = bits;
        if (k == 0) oh[27] = bits;
    }

    if (tid < 3) {
        int oi = tid;
        int s = oi + 1;
        unsigned char om = hdr[8 + oi];
        int opp_r = om & 3;
        int opp_rk = (om >> 2) & 3;
        if (shanten_valid_out != nullptr) shanten_valid_out[r * 3 + oi] = (om >> 4) & 1;
        if (tenpai_target_out != nullptr) tenpai_target_out[r * 3 + oi] = (om >> 5) & 1;
        if (shanten_target_out != nullptr) shanten_target_out[r * 3 + oi] = hdr[11 + oi];
        bool top_dealer = ((om >> 6) & 1) != 0;

        if (opp_ctx_out != nullptr) {
            int all_r_cnt = (self_riichi != 0 ? 1 : 0)
                          + ((hdr[8] & 3) != 0 ? 1 : 0)
                          + ((hdr[9] & 3) != 0 ? 1 : 0)
                          + ((hdr[10] & 3) != 0 ? 1 : 0);
            int other_r = all_r_cnt - (opp_r != 0 ? 1 : 0);

            unsigned short* octx = opp_ctx_out + ((size_t)r * 3 + oi) * 36;
            octx[opp_r] = 0x3C00;
            octx[3] = lut->div4[s_meld_cnt[s]];
            octx[4] = lut->div4[s_open_meld_cnt[s]];
            octx[5] = lut->div24[s_discards[s]];
            int cslot_m = (int)s_meld_cnt[s] + (s_pend_ckan_seat == s ? 1 : 0);
            if (cslot_m > 4) cslot_m = 4;
            octx[6] = lut->cslots[cslot_m];
            int opp_sr = (s_riichi_at[s] >= 0) ? max(0, (int)s_discards[s] - (int)s_riichi_at[s]) : 0;
            octx[7] = lut->div24[opp_sr];
            int sts = s_streak[s] < 8 ? s_streak[s] : 8;
            octx[8] = lut->div8[sts];
            if (dealer == s) octx[9] = 0x3C00;
            octx[10] = lut->div3[other_r];

            int h_meld_sum = 0;
            for (int ht = 27; ht < 34; ++ht) h_meld_sum += s_opp_m_tot[oi][ht];
            if (h_meld_sum > 0) octx[11] = 0x3C00;
            if (s_riichi_tsumo[s]) octx[12] = 0x3C00;
            octx[13] = s_recent_rate_f16[s];
            octx[14] = s_recent_fill_f16[s];

            // _SCORE_COLS = (15, 16, 17, 22, 23, 24, 25, 26, 27) at hdr + 33 + oi * 18
            const int score_cols[9] = {15, 16, 17, 22, 23, 24, 25, 26, 27};
            const unsigned char* sb = hdr + 33 + oi * 18;
            for (int sc = 0; sc < 9; ++sc) {
                octx[score_cols[sc]] = read_u16_le(sb + sc * 2);
            }

            octx[18 + opp_rk] = 0x3C00;
            if (top_dealer) octx[28] = 0x3C00;
            int m_r5 = (int)s_meld_red5[s][0] + (int)s_meld_red5[s][1] + (int)s_meld_red5[s][2];
            int rv_r5 = (int)s_river_red5[s][0] + (int)s_river_red5[s][1] + (int)s_river_red5[s][2];
            octx[29] = lut->div3[m_r5];
            octx[30] = lut->div3[rv_r5];
            float vd_norm = fminf((float)s_meld_vis_dora[s] / 8.0f, 2.0f);
            octx[31] = f32_to_f16_bits(vd_norm);
            octx[32] = lut->div70[s_first_meld_g[s]];
            octx[33] = lut->div70[s_last_meld_g[s]];
            octx[34] = lut->div24[s_dslm[s]];
            int plms = s_plms[s] < 8 ? s_plms[s] : 8;
            octx[35] = lut->div8[plms];
        }
    }

    // Precompute suit ratios for tiles[..., 77] and tiles[..., 78] in shared memory
    __shared__ unsigned short s_ms_ratio[3][4];
    __shared__ unsigned short s_rs_ratio[3][4];
    if (tid < 3) {
        int oi = tid;
        int s = oi + 1;
        int ms[4] = {0, 0, 0, 0};
        int rs[4] = {0, 0, 0, 0};
        for (int t = 0; t < 27; ++t) {
            ms[t / 9] += s_opp_m_tot[oi][t];
            rs[t / 9] += s_count[s][t];
        }
        for (int t = 27; t < 34; ++t) {
            ms[3] += s_opp_m_tot[oi][t];
            rs[3] += s_count[s][t];
        }
        int mt = ms[0] + ms[1] + ms[2] + ms[3];
        int rt = rs[0] + rs[1] + rs[2] + rs[3];
        for (int su = 0; su < 4; ++su) {
            s_ms_ratio[oi][su] = (mt > 0) ? f32_to_f16_bits((float)ms[su] / (float)mt) : 0;
            s_rs_ratio[oi][su] = (rt > 0) ? f32_to_f16_bits((float)rs[su] / (float)rt) : 0;
        }
    }
    __syncthreads();

    // Stage 1 opponent at a time (34 * 92 * 2 B = 6,256 B = 391 uint4) in SMEM union,
    // flushing to global memory with 100% coalesced uint4 stores!
    if (tiles_out != nullptr || count_support_out != nullptr) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (int oi = 0; oi < 3; ++oi) {
            if (tiles_out != nullptr) {
                for (int i = tid; i < 391; i += blockDim.x) {
                    s_u.st.tile_v4[i] = zero4;
                }
                __syncthreads();
            }
            if (tid < 34) {
                int t = tid;
                int s = oi + 1;
                unsigned char un = s_unseen[t];
                if (tiles_out != nullptr) {
                    unsigned short* tl = reinterpret_cast<unsigned short*>(s_u.st.tile_v4) + t * 92;

                    // 0..12: static tile identity
                    for (int c = 0; c < 12; ++c) tl[c] = lut->tile_id_12[t][c];
                    int seat_w = (s + 4 - dealer) & 3;
                    if (t == 27 + seat_w) tl[12] = 0x3C00;
                    if (t == 27 + round_w) tl[13] = 0x3C00;
                    tl[14] = lut->div4[clamp15((int)s_dora_cnt[t])];

                    tl[15] = lut->div4[clamp15((int)un)];
                    if (un == 0) tl[16] = 0x3C00;
                    if (un == 1) tl[17] = 0x3C00;
                    for (int k = 0; k < 4; ++k) {
                        if (lut->near_valid[k][t]) {
                            tl[18 + k] = lut->div4[clamp15((int)s_unseen[lut->near_src[k][t]])];
                        }
                    }
                    tl[22] = lut->div4[clamp15((int)s_own_hand[t])];
                    tl[23] = lut->div4[clamp15((int)s_pub_vis[t])];
                    tl[24] = lut->div4[clamp15((int)s_dora_ind[t])];

                    unsigned char cnt_o = s_count[s][t];
                    tl[25] = lut->div4[clamp15((int)cnt_o)];
                    const unsigned long long t_bit = 1ULL << t;
                    if ((s_hand_cut[s] & t_bit) != 0ULL) tl[26] = 0x3C00;
                    if ((s_draw_cut[s] & t_bit) != 0ULL) tl[27] = 0x3C00;
                    unsigned char ep = s_ep[s][t];
                    tl[28] = lut->div24[ep];
                    if (ep > 0 && ep <= 6) tl[29] = 0x3C00;
                    tl[30] = lut->div24[s_lp[s][t]];
                    tl[31] = lut->div70[s_eg[s][t]];
                    tl[32] = lut->div70[s_lg[s][t]];
                    if ((s_aor[s] & t_bit) != 0ULL) tl[33] = 0x3C00;
                    if ((s_par[s] & t_bit) != 0ULL) tl[34] = 0x3C00;
                    if ((s_sl[s]  & t_bit) != 0ULL) tl[35] = 0x3C00;
                    if ((s_phc[s] & t_bit) != 0ULL) tl[36] = 0x3C00;
                    if (s_riichi_at[s] >= 0 && (s_ppr[s] & t_bit) != 0ULL) tl[37] = 0x3C00;
                    if ((s_bfm[s] & t_bit) != 0ULL) tl[38] = 0x3C00;
                    if ((s_afm[s] & t_bit) != 0ULL) tl[39] = 0x3C00;
                    if ((s_alm[s] & t_bit) != 0ULL) tl[40] = 0x3C00;

                    int tot_rv = (int)s_count[0][t] + (int)s_count[1][t] + (int)s_count[2][t] + (int)s_count[3][t];
                    tl[41] = lut->div4[clamp15(tot_rv - (int)cnt_o)];

                    bool s0 = false, s1 = false;
                    if (lut->suji_p0_valid[t]) {
                        int src0 = lut->suji_p0_src[t];
                        s0 = (s_count[s][src0] > 0) || (((s_par[s] >> src0) & 1ULL) != 0ULL);
                    }
                    if (lut->suji_p1_valid[t]) {
                        int src1 = lut->suji_p1_src[t];
                        s1 = (s_count[s][src1] > 0) || (((s_par[s] >> src1) & 1ULL) != 0ULL);
                    }
                    int hits = (s0 ? 1 : 0) + (s1 ? 1 : 0);
                    int ex = lut->suji_existing[t];
                    if (s0) tl[42] = 0x3C00;
                    if (s1) tl[43] = 0x3C00;
                    if (t < 27 && hits == ex) tl[44] = 0x3C00;
                    if (hits > 0 && hits < ex) tl[45] = 0x3C00;

                    for (int k = 0; k < 4; ++k) {
                        if (lut->near_valid[k][t] && s_count[s][lut->near_src[k][t]] > 0) {
                            tl[46 + k] = 0x3C00;
                        }
                    }

                    // Offset tables 50..57 (riichi_tile), 57..64 (last_hand), 64..71 (last_meld_discard)
                    const unsigned char refs[3] = {s_riichi_tile[s], s_last_hand[s], s_last_meld_disc[s]};
                    for (int a = 0; a < 3; ++a) {
                        int ref = refs[a];
                        if (ref < 34) {
                            int cbase = 50 + a * 7;
                            if (t == ref) tl[cbase + 3] = 0x3C00;
                            else if (ref < 27 && t < 27 && (ref / 9) == (t / 9)) {
                                int diff = t - ref;
                                if (diff >= -3 && diff <= 3) tl[cbase + diff + 3] = 0x3C00;
                            }
                        }
                    }

                    tl[71] = lut->div4[clamp15((int)s_opp_m_tot[oi][t])];
                    for (int k = 0; k < 5; ++k) {
                        tl[72 + k] = lut->div4[clamp15((int)s_opp_m_kind[oi][k][t])];
                    }
                    int su_idx = (t < 27) ? (t / 9) : 3;
                    tl[77] = s_ms_ratio[oi][su_idx];
                    tl[78] = s_rs_ratio[oi][su_idx];
                    tl[79] = lut->div4[clamp15((int)s_vis_melds[t])];
                    tl[80] = lut->div4[clamp15((int)s_opp_called[oi][t])];
                    tl[81] = lut->div4[clamp15((int)s_opp_consumed[oi][t])];
                    for (int rl = 0; rl < 3; ++rl) {
                        if (s_opp_chi_pos[oi][rl][t]) tl[82 + rl] = 0x3C00;
                    }
                    if (s_opp_kuikae[oi][t]) tl[85] = 0x3C00;

                    // 86..92: explicit red-5 channels on 5m=4, 5p=13, 5s=22
                    if (t == 4 || t == 13 || t == 22) {
                        int su = t / 9;
                        if ((flags >> (2 + su)) & 1) tl[86] = 0x3C00;
                        if ((sf >> su) & 1)          tl[87] = 0x3C00;
                        if (s_meld_red5[s][su])      tl[88] = 0x3C00;
                        if (s_river_red5[s][su])     tl[89] = 0x3C00;
                        if (s_river_red5_hand[s][su]) tl[90] = 0x3C00;

                        int any_vis = 0;
                        for (int seat = 0; seat < 4; ++seat) {
                            if (s_meld_red5[seat][su] || s_unclaimed_r5[seat][su]) any_vis += 1;
                        }
                        int own_seat_vis = (s_meld_red5[s][su] || s_unclaimed_r5[s][su]) ? 1 : 0;
                        if (s_ind_red5[su] || (any_vis - own_seat_vis > 0)) tl[91] = 0x3C00;
                    }
                }

                // count_support[r, oi, t, 0..5]
                if (count_support_out != nullptr) {
                    int cslots_int = (s_pend_ckan_seat == s ? 10 : 13) - 3 * (int)s_meld_cnt[s];
                    int max_k = (int)un < cslots_int ? (int)un : cslots_int;
                    unsigned char* cs = s_u.st.cs_buf + t * 5;
                    for (int k = 0; k < 5; ++k) {
                        cs[k] = (k <= max_k) ? 1 : 0;
                    }
                }
            }
            __syncthreads();
            if (tiles_out != nullptr) {
                uint4* dst4 = reinterpret_cast<uint4*>(tiles_out + ((size_t)r * 3 + oi) * 3128);
                for (int i = tid; i < 391; i += blockDim.x) {
                    dst4[i] = s_u.st.tile_v4[i];
                }
            }
            if (count_support_out != nullptr) {
                unsigned char* cs_dst = count_support_out + ((size_t)r * 3 + oi) * 170;
                for (int i = tid; i < 170; i += blockDim.x) {
                    cs_dst[i] = s_u.st.cs_buf[i];
                }
            }
            if (oi < 2) {
                __syncthreads();
            }
        }
    }

    #undef s_uncl_seat
    #undef s_vism_seat
    #undef s_discards
    #undef s_riichi_tsumo
    #undef s_streak
    #undef s_recent_rate_f16
    #undef s_recent_fill_f16
    #undef s_first_meld_g
    #undef s_last_meld_g
    #undef s_dslm
    #undef s_plms
    #undef s_dora_ind_len
    #undef s_open_meld_cnt
    #undef s_meld_vis_dora
    #undef s_rv_len
    #undef s_rv_face
    #undef s_rv_claimed
    #undef s_m_len
    #undef s_m_mk
    #undef s_m_nt
    #undef s_m_cidx
    #undef s_m_tiles
    #undef s_r_vis_melds
    #undef s_r_taken
    #undef s_br_ring
    #undef s_br_total
    #undef s_tlist
    #undef s_pend_kan_tlist
    #undef s_extra_faces
    #undef s_rem_pon
    #undef s_tf_opp
    #undef s_pend_kan_s
    #undef s_pend_kan_nt
    #undef s_last_ev_kan_mk
}
"""
