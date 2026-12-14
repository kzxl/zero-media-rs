# `zero-image`

Cross-platform pure-Rust multi-format image decoding, EXIF parsing, SIMD histogram/swizzle, thumbnailing, natural directory navigation, and LRU cache engine.

## Feature Gates

- `formats-core` *(recommended for slim apps)*: BMP, GIF, ICO, JPEG, PNG, TIFF, WebP
- `formats-extra`: DDS, Farbfeld, HDR, PNM, QOI, TGA
- `format-exr`, `format-svg`, `format-jxl`, `format-psd`, `format-raw`
- `formats-all` *(default)*: Enables all 36+ supported image decoders

## Usage

```toml
[dependencies]
zero-image = { git = "https://github.com/kzxl/zero-media-rs.git", tag = "v0.1.0", default-features = false, features = ["formats-core"] }
```

```rust
use std::path::Path;
use zero_image::{decode_file, is_supported_extension};

if is_supported_extension("png") {
    let decoded = decode_file(Path::new("sample.png"), true, true).expect("Decoded image");
    println!("{}x{} ({})", decoded.buffer.width, decoded.buffer.height, decoded.metadata.decoder_name);
}
```
