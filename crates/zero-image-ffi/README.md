# `zero-image-ffi`

Cross-platform C-ABI FFI bridge (`zi_*`) producing `zero_image.dll` / `libzero_image.so` / `libzero_image.a` backed by `zero-image` (`formats-all`).

## Capabilities

- Panic-shielded C-ABI exports returning explicit `ZI_OK` / `ZI_ERR_*` status codes
- Zero-copy `ZiPixelBuffer` and 256-bin `ZiHistogram` exchange structs
- Natural directory scanning, thumbnail generation, and EXIF metadata extraction

## Building

```powershell
cargo build --release -p zero-image-ffi
```
