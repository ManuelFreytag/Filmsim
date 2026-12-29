// Shared Stage 5 Beer-Lambert 3D LUT, CIE Lab gamut compression, and sRGB TRC helpers.

constant float D65_XN = 0.95047f;
constant float D65_YN = 1.00000f;
constant float D65_ZN = 1.08883f;
constant float LAB_DELTA = 6.0f / 29.0f;
constant float LAB_DELTA3 = (6.0f / 29.0f) * (6.0f / 29.0f) * (6.0f / 29.0f);
constant float LAB_THREE_DELTA2 = 3.0f * (6.0f / 29.0f) * (6.0f / 29.0f);
constant float LAB_INV_3D2 = 1.0f / (3.0f * (6.0f / 29.0f) * (6.0f / 29.0f));
constant float LAB_FOUR_29 = 4.0f / 29.0f;

template <typename LutBuf, typename InvBuf>
inline float3 sample_lut3d(float3 cmy, LutBuf lut, InvBuf max_density_inv, uint L) {
    float scale = float(L - 1u);
    float fc = clamp(cmy.x * max_density_inv[0], 0.0f, 1.0f) * scale;
    float fm = clamp(cmy.y * max_density_inv[1], 0.0f, 1.0f) * scale;
    float fy = clamp(cmy.z * max_density_inv[2], 0.0f, 1.0f) * scale;

    uint c0 = min(uint(fc), L - 2u);
    uint m0 = min(uint(fm), L - 2u);
    uint y0 = min(uint(fy), L - 2u);
    uint c1 = c0 + 1u;
    uint m1 = m0 + 1u;
    uint y1 = y0 + 1u;

    float dc = fc - float(c0);
    float dm = fm - float(m0);
    float dy = fy - float(y0);

    uint stride_m = L * 3u;
    uint stride_c = L * stride_m;

    auto fetch = [&](uint ic, uint im, uint iy) -> float3 {
        uint off = ic * stride_c + im * stride_m + iy * 3u;
        return float3(lut[off], lut[off + 1u], lut[off + 2u]);
    };

    float3 c00 = mix(fetch(c0, m0, y0), fetch(c0, m0, y1), dy);
    float3 c01 = mix(fetch(c0, m1, y0), fetch(c0, m1, y1), dy);
    float3 c10 = mix(fetch(c1, m0, y0), fetch(c1, m0, y1), dy);
    float3 c11 = mix(fetch(c1, m1, y0), fetch(c1, m1, y1), dy);

    float3 c0x = mix(c00, c01, dm);
    float3 c1x = mix(c10, c11, dm);
    return mix(c0x, c1x, dc);
}

inline float lab_f(float t) {
    return (t > LAB_DELTA3) ? pow(t, 1.0f / 3.0f) : (LAB_INV_3D2 * t + LAB_FOUR_29);
}

inline float lab_f_inv(float f) {
    return (f > LAB_DELTA) ? (f * f * f) : (LAB_THREE_DELTA2 * (f - LAB_FOUR_29));
}

inline float3 mul_mat3_rows(float3 r0, float3 r1, float3 r2, float3 v) {
    return float3(dot(r0, v), dot(r1, v), dot(r2, v));
}

inline bool in_unit_cube(float3 c) {
    return c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f
        && c.x <= 1.0f && c.y <= 1.0f && c.z <= 1.0f;
}

inline float3 lab_chroma_to_target_rgb(
    float fy,
    float Y,
    float da,
    float db,
    float chroma,
    float3 m0,
    float3 m1,
    float3 m2
) {
    float fx = fy + (chroma * da) * (1.0f / 500.0f);
    float fz = fy - (chroma * db) * (1.0f / 200.0f);
    float3 xyz = float3(D65_XN * lab_f_inv(fx), Y, D65_ZN * lab_f_inv(fz));
    return mul_mat3_rows(m0, m1, m2, xyz);
}

inline float3 gamut_map_srgb_to_target(
    float3 srgb_in,
    float3 m0,
    float3 m1,
    float3 m2,
    float knee
) {
    float3 xyz = float3(
        0.4124564f * srgb_in.x + 0.3575761f * srgb_in.y + 0.1804375f * srgb_in.z,
        0.2126729f * srgb_in.x + 0.7151522f * srgb_in.y + 0.0721750f * srgb_in.z,
        0.0193339f * srgb_in.x + 0.1191920f * srgb_in.y + 0.9503041f * srgb_in.z
    );
    xyz = max(xyz, float3(0.0f));
    if (xyz.y <= 1e-7f) {
        return float3(0.0f);
    }
    if (xyz.y > 1.0f) {
        xyz *= (1.0f / xyz.y);
    }

    float3 rgb_tgt = mul_mat3_rows(m0, m1, m2, xyz);
    float fx = lab_f(xyz.x / D65_XN);
    float fy = lab_f(xyz.y / D65_YN);
    float fz = lab_f(xyz.z / D65_ZN);
    float a = 500.0f * (fx - fy);
    float b = 200.0f * (fy - fz);
    float C = sqrt(a * a + b * b);
    if (C < 1e-6f) {
        return clamp(rgb_tgt, float3(0.0f), float3(1.0f));
    }

    float da = a / C;
    float db = b / C;
    float lo = 0.0f;
    float hi = C;
    int iters = 12;

    if (in_unit_cube(rgb_tgt)) {
        float c_probe = C / knee;
        if (in_unit_cube(lab_chroma_to_target_rgb(fy, xyz.y, da, db, c_probe, m0, m1, m2))) {
            return rgb_tgt;
        }
        lo = C;
        hi = c_probe;
        iters = 9;
    }

    for (int it = 0; it < iters; ++it) {
        float mid = 0.5f * (lo + hi);
        if (in_unit_cube(lab_chroma_to_target_rgb(fy, xyz.y, da, db, mid, m0, m1, m2))) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    float c_max = max(lo, 1e-6f);
    float d = C / c_max;
    float t = max(d - knee, 0.0f);
    float s = max(1.0f - knee, 1e-5f);
    float d_new = knee + s * (t / (t + s));
    return clamp(
        lab_chroma_to_target_rgb(fy, xyz.y, da, db, d_new * c_max, m0, m1, m2),
        float3(0.0f),
        float3(1.0f)
    );
}

inline float linear_to_srgb_channel(float v) {
    float c = clamp(v, 0.0f, 1.0f);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * pow(c, 1.0f / 2.4f) - 0.055f);
}

inline float3 linear_to_srgb_vec(float3 c) {
    return float3(
        linear_to_srgb_channel(c.x),
        linear_to_srgb_channel(c.y),
        linear_to_srgb_channel(c.z)
    );
}

