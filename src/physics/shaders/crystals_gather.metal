// MLX Metal kernel body for exact batched crystal gather (microscope, coarse, and prime spp).
// Compiled with crystals_common.metal as header.

threadgroup float tg_pcdf[384];
threadgroup float tg_ein_inv[128];

uint tid = thread_index_in_threadgroup;
uint tg_size = threads_per_threadgroup.x * threads_per_threadgroup.y;
load_sram_tables(tid, tg_size, poisson_cdf, ein_inv_lut, tg_pcdf, tg_ein_inv);
threadgroup_barrier(mem_flags::mem_threadgroup);

DispatchParams p = load_dispatch_params(int_params, roi_params);
uint px = thread_position_in_grid.x;
uint py = thread_position_in_grid.y;
if (px >= p.W || py >= p.H) return;

uint pix_idx = py * p.W + px;
uint idx3 = pix_idx * 3u;
float3 E_rgb = float3(exposure[idx3], exposure[idx3 + 1u], exposure[idx3 + 2u]);
float dev_act = dev_map[pix_idx];
float3 inh_rgb = float3(inh_map[idx3], inh_map[idx3 + 1u], inh_map[idx3 + 2u]);

uint global_px = px + p.tile_x0;
uint global_py = py + p.tile_y0;
float4 j0 = rand4(uint4(global_px, global_py, 0x517CC1B7u, p.frame_seed ^ 0x9E3779B9u));

for (uint ch = 0u; ch < 3u; ++ch) {
    float sub_cdf0 = sublayer_cdf[ch * 2u];
    float sub_cdf1 = sublayer_cdf[ch * 2u + 1u];
    float eff_e = E_rgb[ch] * dev_act / (1.0f + inh_rgb[ch]);
    ChannelLayer cl = load_channel_layer(
        ch, layer_params, tier_params, p.dye_mult, p.var_sub, p.px_size_um
    );
    update_channel_culling(cl, eff_e, p.photon_threshold);

    if (cl.r_max_ch2 <= 0.0f) {
        out_cmy[idx3 + ch] = 0.0f;
        continue;
    }

    float sum_T = (p.px_size_um <= 2.0f && p.n_samples > 1u)
        ? gather_channel_samples<4u>(
            ch, global_px, global_py, j0, eff_e, sub_cdf0, sub_cdf1, p, cl, tg_pcdf, tg_ein_inv
        )
        : gather_channel_samples<1u>(
            ch, global_px, global_py, j0, eff_e, sub_cdf0, sub_cdf1, p, cl, tg_pcdf, tg_ein_inv
        );
    out_cmy[idx3 + ch] = transmittance_to_od(sum_T, p.n_samples);
}
