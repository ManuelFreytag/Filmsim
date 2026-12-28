// Shared CIE Lab helpers for constant-hue gamut compression.

constant float D65_XN = 0.95047f;
constant float D65_YN = 1.00000f;
constant float D65_ZN = 1.08883f;
constant float LAB_DELTA = 6.0f / 29.0f;
constant float LAB_DELTA3 = (6.0f / 29.0f) * (6.0f / 29.0f) * (6.0f / 29.0f);
constant float LAB_THREE_DELTA2 = 3.0f * (6.0f / 29.0f) * (6.0f / 29.0f);
constant float LAB_INV_3D2 = 1.0f / (3.0f * (6.0f / 29.0f) * (6.0f / 29.0f));
constant float LAB_FOUR_29 = 4.0f / 29.0f;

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

