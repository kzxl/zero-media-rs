# `zero-graphics-ffi`

High-performance SIMD C-ABI export gateway (`zg_*`) producing `zero_graphics.dll` / `libzero_graphics.so` / `libzero_graphics.a`.

## Exported Kernels

- `zg_bgra32_to_gray8`: AVX2/NEON BT.601 grayscale conversion
- `zg_gaussian5x5_u8`: Separable 5x5 binomial Gaussian filter
- `zg_canny_edge_u8`: Trigonometry-free Canny edge detector
- `zg_ncc_match_u8`: Integral-image + AVX2 FMA normalized cross-correlation
- `zg_sdf_generate_u8`: AVX2 Signed Distance Field rasterizer
- `zg_morphology3x3_u8`: AVX2 3x3 morphological erosion and dilation
- `zg_lttb_decimate_f64`: Largest-Triangle-Three-Buckets waveform decimation

## Building

```powershell
cargo build --release -p zero-graphics-ffi
```
