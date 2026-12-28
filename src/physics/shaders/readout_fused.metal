// MLX Metal kernel body fusing Stage 5 3D Beer-Lambert LUT lookup, CIE Lab constant-hue
// gamut compression, and optional IEC 61966-2-1 sRGB TRC encoding in one dispatch.
// Compiled with readout_gamut_common.metal as header.

uint idx = thread_position_in_grid.x;
uint n_pixels = uint(lut_params[0]);
uint L = uint(lut_params[1]);
uint encode_srgb = uint(lut_params[2]);
if (idx >= n_pixels) return;

float scale = float(L - 1u);
uint base3 = idx * 3u;

float fc = clamp(cmy_in[base3 + 0u] * max_density_inv[0], 0.0f, 1.0f) * scale;
float fm = clamp(cmy_in[base3 + 1u] * max_density_inv[1], 0.0f, 1.0f) * scale;
float fy_lut = clamp(cmy_in[base3 + 2u] * max_density_inv[2], 0.0f, 1.0f) * scale;

uint c0 = min(uint(fc), L - 2u);
uint m0_i = min(uint(fm), L - 2u);
uint y0 = min(uint(fy_lut), L - 2u);
uint c1 = c0 + 1u;
uint m1_i = m0_i + 1u;
uint y1 = y0 + 1u;

float dc = fc - float(c0);
float dm = fm - float(m0_i);
float dy = fy_lut - float(y0);

uint stride_m = L * 3u;
uint stride_c = L * stride_m;

auto fetch = [&](uint ic, uint im, uint iy) -> float3 {
    uint off = ic * stride_c + im * stride_m + iy * 3u;
    return float3(lut[off], lut[off + 1u], lut[off + 2u]);
};

float3 c00 = mix(fetch(c0, m0_i, y0), fetch(c0, m0_i, y1), dy);
float3 c01 = mix(fetch(c0, m1_i, y0), fetch(c0, m1_i, y1), dy);
float3 c10 = mix(fetch(c1, m0_i, y0), fetch(c1, m0_i, y1), dy);
float3 c11 = mix(fetch(c1, m1_i, y0), fetch(c1, m1_i, y1), dy);

float3 c0x = mix(c00, c01, dm);
float3 c1x = mix(c10, c11, dm);
float3 srgb_in = mix(c0x, c1x, dc);

float knee = clamp(knee_param[0], 0.5f, 0.9999f);
float3 m0 = float3(xyz_to_tgt[0], xyz_to_tgt[1], xyz_to_tgt[2]);
float3 m1 = float3(xyz_to_tgt[3], xyz_to_tgt[4], xyz_to_tgt[5]);
float3 m2 = float3(xyz_to_tgt[6], xyz_to_tgt[7], xyz_to_tgt[8]);

float3 xyz = float3(
    0.4124564f * srgb_in.x + 0.3575761f * srgb_in.y + 0.1804375f * srgb_in.z,
    0.2126729f * srgb_in.x + 0.7151522f * srgb_in.y + 0.0721750f * srgb_in.z,
    0.0193339f * srgb_in.x + 0.1191920f * srgb_in.y + 0.9503041f * srgb_in.z
);
xyz = max(xyz, float3(0.0f));

float3 out_rgb;
if (xyz.y <= 1e-7f) {
    out_rgb = float3(0.0f);
} else {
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
        out_rgb = clamp(rgb_tgt, float3(0.0f), float3(1.0f));
    } else {
        float da = a / C;
        float db = b / C;
        float lo = 0.0f;
        float hi = C;
        int iters = 12;
        bool bypass = false;

        if (in_unit_cube(rgb_tgt)) {
            float c_probe = C / knee;
            if (in_unit_cube(lab_chroma_to_target_rgb(fy, xyz.y, da, db, c_probe, m0, m1, m2))) {
                out_rgb = rgb_tgt;
                bypass = true;
            } else {
                lo = C;
                hi = c_probe;
                iters = 9;
            }
        }

        if (!bypass) {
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
            out_rgb = clamp(
                lab_chroma_to_target_rgb(fy, xyz.y, da, db, d_new * c_max, m0, m1, m2),
                float3(0.0f),
                float3(1.0f)
            );
        }
    }
}

if (encode_srgb != 0u) {
    out_rgb = linear_to_srgb_vec(out_rgb);
}

rgb_out[base3 + 0u] = out_rgb.x;
rgb_out[base3 + 1u] = out_rgb.y;
rgb_out[base3 + 2u] = out_rgb.z;
