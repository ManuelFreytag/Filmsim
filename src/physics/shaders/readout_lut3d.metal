// MLX Metal kernel body for trilinear 3D Beer-Lambert LUT interpolation.

uint idx = thread_position_in_grid.x;
uint n_pixels = uint(lut_params[0]);
uint L = uint(lut_params[1]);
if (idx >= n_pixels) return;

float scale = float(L - 1u);
uint base3 = idx * 3u;

float fc = clamp(cmy_in[base3 + 0u] * max_density_inv[0], 0.0f, 1.0f) * scale;
float fm = clamp(cmy_in[base3 + 1u] * max_density_inv[1], 0.0f, 1.0f) * scale;
float fy = clamp(cmy_in[base3 + 2u] * max_density_inv[2], 0.0f, 1.0f) * scale;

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
float3 rgb = mix(c0x, c1x, dc);

rgb_out[base3 + 0u] = rgb.x;
rgb_out[base3 + 1u] = rgb.y;
rgb_out[base3 + 2u] = rgb.z;

