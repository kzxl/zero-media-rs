# `zero-ext-codecs` (`zext.codec.pro`)

Reference **ZEXT v1** native C-ABI codec pack (`cdylib`) providing lazy-loaded decoders for heavy and specialty image formats (`SVG`, `JXL`, `PSD`, `EXR`, `HDR`, `RAW`, `QOI`, `TGA`, `DDS`, `PNM`, `Farbfeld`).

## Building

```powershell
cargo build --profile zext-release -p zero-ext-codecs
```

Outputs `target/zext-release/zext_codec_pro.dll` (`5.39 MB` stripped LTO win-x64, vs `11.56 MB` default release), `libzext_codec_pro.so` (Linux), or `libzext_codec_pro.dylib` (macOS). Pair with `manifest.json` under `<app>/extensions/zext.codec.pro/bin/<os>-<arch>/`. See [`EXTENSION_STANDARD.md`](https://github.com/kzxl/zero-core-rs/blob/main/docs/EXTENSION_STANDARD.md).
