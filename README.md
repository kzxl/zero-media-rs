# ZeroMedia [Rust]

> **Modular pure-Rust multi-format image decoding (36+ formats), EXIF/histogram analysis, lazy `ZEXT v1` codec packs, embedded computer vision, computational photography, and SIMD C-ABI graphics kernels.**

[![Crates](https://img.shields.io/badge/Crates-7-0284c7.svg)](Cargo.toml)
[![Depends on](https://img.shields.io/badge/Core-zero-core--rs-64748b.svg)](https://github.com/kzxl/zero-core-rs)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Crates Overview

| Crate | Capabilities | Target Environments |
| :--- | :--- | :--- |
| **[`zero-image`](crates/zero-image)** | Modular multi-format decoding (`formats-core` slim subset or 36+ `formats-all` with `format-svg`/`raw`/`jxl`/`exr`/`psd`), EXIF, SIMD histogram/swizzle, thumbnails, natural sort, LRU cache | Desktop viewers & slim GUI apps |
| **[`zero-ext-codecs`](crates/zero-ext-codecs)** | Lazy-loaded `ZEXT v1` Pro Codec Pack (`cdylib`, `zext.codec.pro`) bundling SVG, JXL, RAW, EXR, PSD, HDR, and specialty decoders | Modular apps (`--profile zext-release`) |
| **[`zero-ext-wic`](crates/zero-ext-wic)** | Ultra-lightweight Windows WIC `ZEXT v1` plugin (`zext.codec.wic`) decoding `.heic`, `.heif`, `.avif`, `.jxr` via OS/Store codecs | Windows desktop hosts |
| **[`zero-image-ffi`](crates/zero-image-ffi)** | Cross-platform C-ABI bridge (`zi_*`, `zero_image.dll`) | .NET P/Invoke & C/C++ hosts |
| **[`zero-vision`](crates/zero-vision)** | Embedded vision: Otsu thresholding, Sobel edges, Connected Component Labeling / blobs, fiducial locator | Industrial sorting & inspection |
| **[`zero-photo`](crates/zero-photo)** | Computational photography, film simulations, tone curves, visual RAW filters | Desktop photography pipelines |
| **[`zero-graphics-ffi`](crates/zero-graphics-ffi)** | SIMD C-ABI Graphics, Vision, SDF, LTTB kernels (`zg_*`), plus `desktop_vision` (64-bit dHash, 32x32 XOR frame diff, parallel multi-scale 2x-pyramid AVX2 NCC + NMS, Set-of-Marks, CIELAB vectorization & tile comparison) | Native, desktop automation & .NET graphics |

---

## Installation

For slim desktop apps (core formats only: BMP, GIF, ICO, JPEG, PNG, TIFF, WebP):

```toml
[dependencies]
zero-image = { git = "https://github.com/kzxl/zero-media-rs.git", tag = "v0.1.0", default-features = false, features = ["formats-core"] }
```

For all 36+ formats, omit `default-features = false` or enable `features = ["formats-all"]`.

---

## Quick Start

### Image Decoding & Luminance Histogram (`zero-image`)

```rust
use std::path::Path;
use zero_image::{decode_file, is_supported_extension};

let path = Path::new("sample.png");
if is_supported_extension("png") {
    let decoded = decode_file(path, true, true).expect("Decoded image");
    println!(
        "{}x{} decoded in {:.2} ms ({})",
        decoded.buffer.width,
        decoded.buffer.height,
        decoded.metadata.decode_latency_ms,
        decoded.metadata.decoder_name,
    );
    if let Some(hist) = decoded.histogram {
        println!("Mean Luma: {:.1}", hist.mean_luma);
    }
}
```

### Embedded Vision Blob Extraction (`zero-vision`)

```rust
use zero_vision::{ImageBuffer, Blob, BlobAnalyzer, otsu_threshold, binarize};

let img: ImageBuffer<4096> = ImageBuffer::new(64, 64);
let th = otsu_threshold(&img);

let mut binary = ImageBuffer::new(64, 64);
binarize(&img, &mut binary, th, false);

let mut scratch = [0u16; 4096];
let mut blobs = [Blob::default(); 16];
let count = BlobAnalyzer::analyze(&binary, &mut scratch, &mut blobs);
println!("Detected {} foreground blobs", count);
```

---

## Build & Test

```powershell
cargo test --workspace

# Build lean ZEXT v1 codec plugin DLLs (Windows/Linux/macOS)
cargo build --profile zext-release -p zero-ext-codecs -p zero-ext-wic
```

---

## License

Licensed under the [MIT License](LICENSE).
