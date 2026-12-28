// Shared Metal helpers for 2D cubic B-spline chromaticity spectral LUT evaluation.

inline float4 eval_cubic2d_actinic4(
    float r_raw,
    float g_raw,
    float b_raw,
    float3 m0,
    float3 m1,
    float3 m2,
    const device float4* lut4,
    uint N,
    uint stride_u
) {
    float3 rgb = max(float3(r_raw, g_raw, b_raw), float3(0.0f));
    float X = dot(m0, rgb);
    float Y = dot(m1, rgb);
    float Z = dot(m2, rgb);

    float b_sum = X + Y + Z;
    if (b_sum <= 1e-12f) {
        return float4(0.0f);
    }

    float inv_b = 1.0f / b_sum;
    float one_minus_x = max(1.0f - X * inv_b, 1e-12f);
    float u = clamp(one_minus_x * one_minus_x, 0.0f, 1.0f);
    float v = clamp((Y * inv_b) / one_minus_x, 0.0f, 1.0f);

    float max_idx = float(N - 1u);
    float fu = u * max_idx;
    float fv = v * max_idx;
    uint iu = min(uint(fu), N - 1u);
    uint iv = min(uint(fv), N - 1u);
    float fx = fu - float(iu);
    float fy = fv - float(iv);

    float omx = 1.0f - fx;
    float fx2 = fx * fx;
    float fx3 = fx2 * fx;
    float wx0 = (omx * omx * omx) * (1.0f / 6.0f);
    float wx1 = (3.0f * fx3 - 6.0f * fx2 + 4.0f) * (1.0f / 6.0f);
    float wx2 = (-3.0f * fx3 + 3.0f * fx2 + 3.0f * fx + 1.0f) * (1.0f / 6.0f);
    float wx3 = fx3 * (1.0f / 6.0f);

    float omy = 1.0f - fy;
    float fy2 = fy * fy;
    float fy3 = fy2 * fy;
    float wy0 = (omy * omy * omy) * (1.0f / 6.0f);
    float wy1 = (3.0f * fy3 - 6.0f * fy2 + 4.0f) * (1.0f / 6.0f);
    float wy2 = (-3.0f * fy3 + 3.0f * fy2 + 3.0f * fy + 1.0f) * (1.0f / 6.0f);
    float wy3 = fy3 * (1.0f / 6.0f);

    uint row0 = iu * stride_u + iv;
    float4 r0 = wy0 * lut4[row0] + wy1 * lut4[row0 + 1u]
              + wy2 * lut4[row0 + 2u] + wy3 * lut4[row0 + 3u];
    uint row1 = row0 + stride_u;
    float4 r1 = wy0 * lut4[row1] + wy1 * lut4[row1 + 1u]
              + wy2 * lut4[row1 + 2u] + wy3 * lut4[row1 + 3u];
    uint row2 = row1 + stride_u;
    float4 r2 = wy0 * lut4[row2] + wy1 * lut4[row2 + 1u]
              + wy2 * lut4[row2 + 2u] + wy3 * lut4[row2 + 3u];
    uint row3 = row2 + stride_u;
    float4 r3 = wy0 * lut4[row3] + wy1 * lut4[row3 + 1u]
              + wy2 * lut4[row3 + 2u] + wy3 * lut4[row3 + 3u];

    float4 val = wx0 * r0 + wx1 * r1 + wx2 * r2 + wx3 * r3;
    return max(val * b_sum, float4(0.0f));
}

inline float3 eval_cubic2d_actinic(
    float r_raw,
    float g_raw,
    float b_raw,
    float3 m0,
    float3 m1,
    float3 m2,
    const device float4* lut4,
    uint N,
    uint stride_u
) {
    return eval_cubic2d_actinic4(r_raw, g_raw, b_raw, m0, m1, m2, lut4, N, stride_u).xyz;
}

inline void load_rgb4(
    const device float* rgb_in,
    uint idx4,
    thread float4& v0,
    thread float4& v1,
    thread float4& v2
) {
    const device float4* in4 = reinterpret_cast<const device float4*>(rgb_in);
    uint vec_base = idx4 * 3u;
    v0 = in4[vec_base + 0u];
    v1 = in4[vec_base + 1u];
    v2 = in4[vec_base + 2u];
}

inline void load_rgb4(
    const constant float* rgb_in,
    uint idx4,
    thread float4& v0,
    thread float4& v1,
    thread float4& v2
) {
    uint base = idx4 * 12u;
    v0 = float4(rgb_in[base + 0u], rgb_in[base + 1u], rgb_in[base + 2u], rgb_in[base + 3u]);
    v1 = float4(rgb_in[base + 4u], rgb_in[base + 5u], rgb_in[base + 6u], rgb_in[base + 7u]);
    v2 = float4(rgb_in[base + 8u], rgb_in[base + 9u], rgb_in[base + 10u], rgb_in[base + 11u]);
}
