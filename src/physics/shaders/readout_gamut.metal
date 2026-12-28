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

// Convert unclipped linear D65 sRGB -> D65 CIE XYZ (IEC 61966-2-1)
float3 xyz = float3(
    0.4124564f * srgb_in.x + 0.3575761f * srgb_in.y + 0.1804375f * srgb_in.z,
    0.2126729f * srgb_in.x + 0.7151522f * srgb_in.y + 0.0721750f * srgb_in.z,
    0.0193339f * srgb_in.x + 0.1191920f * srgb_in.y + 0.9503041f * srgb_in.z
);
xyz = max(xyz, float3(0.0f));

if (xyz.y <= 1e-7f) {
    rgb_out[base3 + 0u] = 0.0f;
    rgb_out[base3 + 1u] = 0.0f;
    rgb_out[base3 + 2u] = 0.0f;
    return;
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
    float3 out_neutral = clamp(rgb_tgt, float3(0.0f), float3(1.0f));
    rgb_out[base3 + 0u] = out_neutral.x;
    rgb_out[base3 + 1u] = out_neutral.y;
    rgb_out[base3 + 2u] = out_neutral.z;
    return;
}

float da = a / C;
float db = b / C;
float lo = 0.0f;
float hi = C;
int iters = 12;

if (in_unit_cube(rgb_tgt)) {
    float c_probe = C / knee;
    if (in_unit_cube(lab_chroma_to_target_rgb(fy, xyz.y, da, db, c_probe, m0, m1, m2))) {
        rgb_out[base3 + 0u] = rgb_tgt.x;
        rgb_out[base3 + 1u] = rgb_tgt.y;
        rgb_out[base3 + 2u] = rgb_tgt.z;
        return;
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
float3 out_c = clamp(
    lab_chroma_to_target_rgb(fy, xyz.y, da, db, d_new * c_max, m0, m1, m2),
    float3(0.0f),
    float3(1.0f)
);
rgb_out[base3 + 0u] = out_c.x;
rgb_out[base3 + 1u] = out_c.y;
rgb_out[base3 + 2u] = out_c.z;

