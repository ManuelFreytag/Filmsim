#include <metal_stdlib>
using namespace metal;

constant float kCampLn10Inv = 1.0f / 2.30258509f;

inline uint4 camp_pcg4d(uint4 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v ^= v >> 16u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    return v;
}

inline float camp_norm_inv(float u) {
    float p = clamp(u, 1e-5f, 1.0f - 1e-5f) - 0.5f;
    float r = p * p;
    return p * (((-25.44106f * r + 41.39119f) * r - 18.61500f) * r + 2.506628f) /
               ((((3.130829f * r - 21.06224f) * r + 23.08337f) * r - 8.473511f) * r + 1.0f);
}
