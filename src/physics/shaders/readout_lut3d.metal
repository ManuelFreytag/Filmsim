// MLX Metal kernel body for trilinear 3D Beer-Lambert LUT interpolation.
// Compiled with readout_gamut_common.metal as header.

uint idx = thread_position_in_grid.x;
uint n_pixels = uint(lut_params[0]);
uint L = uint(lut_params[1]);
if (idx >= n_pixels) return;

uint base3 = idx * 3u;
float3 cmy = float3(cmy_in[base3 + 0u], cmy_in[base3 + 1u], cmy_in[base3 + 2u]);
float3 rgb = sample_lut3d(cmy, lut, max_density_inv, L);

rgb_out[base3 + 0u] = rgb.x;
rgb_out[base3 + 1u] = rgb.y;
rgb_out[base3 + 2u] = rgb.z;
