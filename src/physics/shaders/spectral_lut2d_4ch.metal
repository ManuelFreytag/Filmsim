// MLX Metal kernel body for 4-channel (3 RGB + 4th cyan) 2D cubic B-spline spectral LUT eval.

uint idx = thread_position_in_grid.x;
uint n_pixels = uint(lut_params[0]);
if (idx >= n_pixels) return;
uint N = uint(lut_params[1]);
uint stride_u = N + 3u;

float3 m0 = float3(rgb_to_xyz[0], rgb_to_xyz[1], rgb_to_xyz[2]);
float3 m1 = float3(rgb_to_xyz[3], rgb_to_xyz[4], rgb_to_xyz[5]);
float3 m2 = float3(rgb_to_xyz[6], rgb_to_xyz[7], rgb_to_xyz[8]);
const device float4* lut4 = reinterpret_cast<const device float4*>(lut);

uint base3 = idx * 3u;
float4 e = eval_cubic2d_actinic4(
    rgb_in[base3], rgb_in[base3 + 1u], rgb_in[base3 + 2u],
    m0, m1, m2, lut4, N, stride_u
);
device float4* out4 = reinterpret_cast<device float4*>(actinic_out);
out4[idx] = e;
