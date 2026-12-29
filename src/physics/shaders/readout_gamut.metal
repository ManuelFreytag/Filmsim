// MLX Metal kernel body for CIE Lab constant-hue gamut compression.
// Compiled with readout_gamut_common.metal as header.

uint idx = thread_position_in_grid.x;
uint n_pixels = uint(n_pixels_param[0]);
if (idx >= n_pixels) return;

uint base3 = idx * 3u;
float3 srgb_in = float3(rgb_in[base3 + 0u], rgb_in[base3 + 1u], rgb_in[base3 + 2u]);
float knee = clamp(knee_param[0], 0.5f, 0.9999f);
float3 m0 = float3(xyz_to_tgt[0], xyz_to_tgt[1], xyz_to_tgt[2]);
float3 m1 = float3(xyz_to_tgt[3], xyz_to_tgt[4], xyz_to_tgt[5]);
float3 m2 = float3(xyz_to_tgt[6], xyz_to_tgt[7], xyz_to_tgt[8]);

float3 out_rgb = gamut_map_srgb_to_target(srgb_in, m0, m1, m2, knee);
rgb_out[base3 + 0u] = out_rgb.x;
rgb_out[base3 + 1u] = out_rgb.y;
rgb_out[base3 + 2u] = out_rgb.z;
