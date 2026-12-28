// MLX Metal kernel body for vectorized 3-channel 2D cubic B-spline spectral LUT evaluation.

uint idx4 = thread_position_in_grid.x;
uint n_pixels = uint(lut_params[0]);
uint N = uint(lut_params[1]);
uint n_quads = n_pixels >> 2u;
uint stride_u = N + 3u;

float3 m0 = float3(rgb_to_xyz[0], rgb_to_xyz[1], rgb_to_xyz[2]);
float3 m1 = float3(rgb_to_xyz[3], rgb_to_xyz[4], rgb_to_xyz[5]);
float3 m2 = float3(rgb_to_xyz[6], rgb_to_xyz[7], rgb_to_xyz[8]);
const device float4* lut4 = reinterpret_cast<const device float4*>(lut);

if (idx4 < n_quads) {
    device float4* out4 = reinterpret_cast<device float4*>(actinic_out);
    uint vec_base = idx4 * 3u;

    float4 v0;
    float4 v1;
    float4 v2;
    load_rgb4(rgb_in, idx4, v0, v1, v2);

    float3 e0 = eval_cubic2d_actinic(v0.x, v0.y, v0.z, m0, m1, m2, lut4, N, stride_u);
    float3 e1 = eval_cubic2d_actinic(v0.w, v1.x, v1.y, m0, m1, m2, lut4, N, stride_u);
    float3 e2 = eval_cubic2d_actinic(v1.z, v1.w, v2.x, m0, m1, m2, lut4, N, stride_u);
    float3 e3 = eval_cubic2d_actinic(v2.y, v2.z, v2.w, m0, m1, m2, lut4, N, stride_u);

    out4[vec_base + 0u] = float4(e0.x, e0.y, e0.z, e1.x);
    out4[vec_base + 1u] = float4(e1.y, e1.z, e2.x, e2.y);
    out4[vec_base + 2u] = float4(e2.z, e3.x, e3.y, e3.z);
    return;
}

if (idx4 == n_quads) {
    for (uint p = n_quads * 4u; p < n_pixels; ++p) {
        uint base3 = p * 3u;
        float3 e = eval_cubic2d_actinic(
            rgb_in[base3], rgb_in[base3 + 1u], rgb_in[base3 + 2u],
            m0, m1, m2, lut4, N, stride_u
        );
        actinic_out[base3 + 0u] = e.x;
        actinic_out[base3 + 1u] = e.y;
        actinic_out[base3 + 2u] = e.z;
    }
}
