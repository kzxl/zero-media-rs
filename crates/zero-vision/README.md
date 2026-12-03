# `zero-vision`

Lightweight `#![no_std]`-capable embedded computer vision suite.

## Capabilities

- **`image`**: Const-generic zero-heap grayscale `ImageBuffer`
- **`filter`**: Automatic Otsu thresholding, binarization, Sobel edge detection, and box blur
- **`blob`**: Connected Component Labeling (CCL) and `BlobAnalyzer`
- **`pattern`**: Industrial fiducial crosshair and marker locator

## Usage

```rust
use zero_vision::{ImageBuffer, Blob, BlobAnalyzer, otsu_threshold, binarize};

let img: ImageBuffer<4096> = ImageBuffer::new(64, 64);
let th = otsu_threshold(&img);
let mut binary = ImageBuffer::new(64, 64);
binarize(&img, &mut binary, th, false);
```
