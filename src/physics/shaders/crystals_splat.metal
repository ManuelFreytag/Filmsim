// MLX Metal kernel body for cooperative threadgroup SRAM crystal splatting.
// Compiled with crystals_common.metal as header.

threadgroup float tg_pcdf[384];
threadgroup float tg_ein_inv[128];
threadgroup ushort tg_jxy[1600];
threadgroup atomic_uint tg_d[1600];
threadgroup float tg_eff_E[484];
threadgroup float tg_min_scratch[8];

uint tid = thread_index_in_threadgroup;
uint tg_x = threads_per_threadgroup.x;
uint tg_y = threads_per_threadgroup.y;
uint tg_z = threads_per_threadgroup.z;
uint tg_size = tg_x * tg_y * tg_z;
uint lx = thread_position_in_threadgroup.x;
uint ly = thread_position_in_threadgroup.y;
uint lz = thread_position_in_threadgroup.z;

load_sram_tables(tid, tg_size, poisson_cdf, ein_inv_lut, tg_pcdf, tg_ein_inv);
DispatchParams p = load_dispatch_params(int_params, roi_params);

uint px = thread_position_in_grid.x;
uint py = thread_position_in_grid.y;
uint global_px = px + p.tile_x0;
uint global_py = py + p.tile_y0;

uint tg_px0 = threadgroup_position_in_grid.x * tg_x;
uint tg_py0 = threadgroup_position_in_grid.y * tg_y;
uint tg_px1 = min(tg_px0 + tg_x, p.W);
uint tg_py1 = min(tg_py0 + tg_y, p.H);

uint tile_gx = tg_x * p.grid_x;
uint tile_gy = tg_y * p.grid_y;
uint total_subs = tile_gx * tile_gy;
uint active_gx = (tg_px1 > tg_px0) ? ((tg_px1 - tg_px0) * p.grid_x) : 0u;
uint active_gy = (tg_py1 > tg_py0) ? ((tg_py1 - tg_py0) * p.grid_y) : 0u;

for (uint s = lz; s < p.n_samples; s += tg_z) {
    uint gy = s / p.grid_x;
    uint gx = s - gy * p.grid_x;
    float4 jitter = rand4(uint4(global_px, global_py, s, p.frame_seed ^ 0x9E3779B9u));
    uint jx_u = min(uint(jitter.x * 256.0f), 255u);
    uint jy_u = min(uint(jitter.y * 256.0f), 255u);
    uint s_idx = (ly * p.grid_y + gy) * tile_gx + (lx * p.grid_x + gx);
    tg_jxy[s_idx] = ushort((jy_u << 8u) | jx_u);
}

float sub_w = p.px_size_um / float(p.grid_x);
float sub_h = p.px_size_um / float(p.grid_y);
float inv_px = 1.0f / p.px_size_um;
float inv_sub_w = 1.0f / sub_w;
float inv_sub_h = 1.0f / sub_h;
float box_x0 = p.x0_um + float(p.tile_x0 + tg_px0) * p.px_size_um;
float box_y0 = p.y0_um + float(p.tile_y0 + tg_py0) * p.px_size_um;
float box_x1 = p.x0_um + float(p.tile_x0 + tg_px1) * p.px_size_um;
float box_y1 = p.y0_um + float(p.tile_y0 + tg_py1) * p.px_size_um;
int ex0_global = int(p.tile_x0) - p.halo_off_x;
int ey0_global = int(p.tile_y0) - p.halo_off_y;

threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint ch = 0u; ch < 3u; ++ch) {
    float sub_cdf0 = sublayer_cdf[ch * 2u];
    float sub_cdf1 = sublayer_cdf[ch * 2u + 1u];
    for (uint idx = tid; idx < total_subs; idx += tg_size) {
        atomic_store_explicit(&tg_d[idx], 0u, memory_order_relaxed);
    }

    ChannelLayer cl = load_channel_layer(
        ch, layer_params, tier_params, p.dye_mult, p.var_sub, p.px_size_um
    );

    int e_x0 = clamp(int(floor(float(tg_px0) - cl.r_max_full_px)) + p.halo_off_x, 0, p.exp_w - 1);
    int e_x1 = clamp(int(floor(float(tg_px1) + cl.r_max_full_px)) + p.halo_off_x, 0, p.exp_w - 1);
    int e_y0 = clamp(int(floor(float(tg_py0) - cl.r_max_full_px)) + p.halo_off_y, 0, p.exp_h - 1);
    int e_y1 = clamp(int(floor(float(tg_py1) + cl.r_max_full_px)) + p.halo_off_y, 0, p.exp_h - 1);
    int e_w = e_x1 - e_x0 + 1;
    int e_h = e_y1 - e_y0 + 1;
    uint e_total = uint(e_w * e_h);

#if FILM_NEGATIVE
    float local_bound = 0.0f;
#else
    float local_bound = 1e30f;
#endif
    int c_i = int(ch);
    for (uint idx = tid; idx < e_total; idx += tg_size) {
        int ey = e_y0 + int(idx / uint(e_w));
        int ex = e_x0 + int(idx % uint(e_w));
        int g_idx = ey * p.exp_w + ex;
        float eff_val = exposure[g_idx * 3 + c_i] * dev_map[g_idx] / (1.0f + inh_map[g_idx * 3 + c_i]);
        tg_eff_E[idx] = eff_val;
#if FILM_NEGATIVE
        local_bound = max(local_bound, eff_val);
#else
        local_bound = min(local_bound, eff_val);
#endif
    }
#if FILM_NEGATIVE
    float simd_b = simd_max(local_bound);
#else
    float simd_b = simd_min(local_bound);
#endif
    if (thread_index_in_simdgroup == 0u) {
        tg_min_scratch[simdgroup_index_in_threadgroup] = simd_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bound_eff_e = tg_min_scratch[0];
    for (uint sg = 1u; sg < simdgroups_per_threadgroup; ++sg) {
#if FILM_NEGATIVE
        bound_eff_e = max(bound_eff_e, tg_min_scratch[sg]);
#else
        bound_eff_e = min(bound_eff_e, tg_min_scratch[sg]);
#endif
    }

    update_channel_culling(cl, bound_eff_e, p.photon_threshold);

    if (cl.r_max_ch2 > 0.0f && active_gx > 0u && active_gy > 0u) {
        int cx_min = int(floor((box_x0 - cl.r_max_ch) / p.cell_um));
        int cx_max = int(floor((box_x1 + cl.r_max_ch) / p.cell_um));
        int cy_min = int(floor((box_y0 - cl.r_max_ch) / p.cell_um));
        int cy_max = int(floor((box_y1 + cl.r_max_ch) / p.cell_um));
        uint n_cx = uint(cx_max - cx_min + 1);
        uint n_cy = uint(cy_max - cy_min + 1);
        uint n_cells = n_cx * n_cy;
        uint cell_count_tag = 0x80000000u | (ch << 16u);

        for (uint c_idx = tid; c_idx < n_cells; c_idx += tg_size) {
            uint cy_off = c_idx / n_cx;
            uint cx_off = c_idx - cy_off * n_cx;
            int cx_i = cx_min + int(cx_off);
            int cy_i = cy_min + int(cy_off);
            float cell_x0 = float(cx_i) * p.cell_um;
            float cell_y0 = float(cy_i) * p.cell_um;
            float cell_d2 = rect_rect_dist2(
                cell_x0, cell_x0 + p.cell_um, cell_y0, cell_y0 + p.cell_um,
                box_x0, box_x1, box_y0, box_y1
            );
            if (cell_d2 > cl.r_max_ch2) {
                continue;
            }

            uint cx_u = uint(cx_i + 1048576);
            uint cy_u = uint(cy_i + 1048576);
            uint n_cryst = sample_poisson_cdf(
                ch,
                uint4(cx_u, cy_u, cell_count_tag, p.frame_seed ^ 0x6A09E667u),
                cl.k_offset,
                tg_pcdf
            );

            for (uint k = 0u; k < n_cryst; ++k) {
                CrystalCandidate cand = sample_crystal_candidate(
                    cx_u, cy_u, cell_x0, cell_y0, k, ch, p.frame_seed,
                    p.cell_um, sub_cdf0, sub_cdf1,
                    cl, cell_d2, box_x0, box_x1, box_y0, box_y1
                );
                if (!cand.hit) {
                    continue;
                }

                int ex = clamp(int(floor((cand.gx - p.x0_um) * inv_px)) - ex0_global, 0, p.exp_w - 1);
                int ey = clamp(int(floor((cand.gy - p.y0_um) * inv_px)) - ey0_global, 0, p.exp_h - 1);
                int s_ex = clamp(ex - e_x0, 0, e_w - 1);
                int s_ey = clamp(ey - e_y0, 0, e_h - 1);
                float eff_e = tg_eff_E[s_ey * e_w + s_ex];

                CrystalCloud cloud = evaluate_crystal_cloud(
                    cand, eff_e, p.dye_mult, p.var_sub, p.inv_y_step, p.photon_threshold,
                    cl, tg_ein_inv
                );
                if (cloud.active) {
                    splat_cloud_to_tile(
                        cloud, cloud.var_eff, box_x0, box_y0, sub_w, sub_h,
                        inv_sub_w, inv_sub_h, tile_gx, active_gx, active_gy, tg_jxy, tg_d
                    );
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lz == 0u && px < p.W && py < p.H) {
        float sum_T = 0.0f;
        uint py_sub0 = ly * p.grid_y;
        uint px_sub0 = lx * p.grid_x;
        for (uint gy = 0u; gy < p.grid_y; ++gy) {
            uint row_base = (py_sub0 + gy) * tile_gx + px_sub0;
            for (uint gx = 0u; gx < p.grid_x; ++gx) {
                uint raw_d = atomic_load_explicit(&tg_d[row_base + gx], memory_order_relaxed);
                float d_val = float(raw_d) * kInvFixedPointScale;
                sum_T += exp2(kNegLog2Ten * min(d_val, 8.0f));
            }
        }
        out_cmy[(py * p.W + px) * 3u + ch] = transmittance_to_od(sum_T, p.n_samples);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}
