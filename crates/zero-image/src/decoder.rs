use crate::analysis::{compute_histogram_bgra, HistogramData};
use crate::exif::{extract_metadata_from_bytes, read_exif_orientation, ImageMetadata};
use crate::formats::{detect_format, ImageFormatKind};
use crate::raw_preview::decode_raw_to_rgba8;
use image::{DynamicImage, ImageFormat, ImageReader};
#[cfg(feature = "format-jxl")]
use jxl_oxide::JxlImage;
#[cfg(not(target_os = "windows"))]
use memmap2::Mmap;
#[cfg(feature = "format-psd")]
use psd::Psd;
#[cfg(feature = "format-svg")]
use resvg::tiny_skia;
#[cfg(feature = "format-svg")]
use resvg::usvg;
use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;
use std::time::Instant;

pub const MAX_IMAGE_FILE_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone)]
pub enum DecodeError {
    NeedsPlatformCodec(String),
    Io(String),
    Unsupported(String),
    DecodeFailed(String),
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::NeedsPlatformCodec(m) => write!(f, "Platform codec required: {m}"),
            DecodeError::Io(m) => write!(f, "I/O error: {m}"),
            DecodeError::Unsupported(m) => write!(f, "Unsupported format: {m}"),
            DecodeError::DecodeFailed(m) => write!(f, "Decode failed: {m}"),
        }
    }
}

impl std::error::Error for DecodeError {}

#[derive(Debug, Clone)]
pub struct PixelBuffer {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub bgra_pixels: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub buffer: PixelBuffer,
    pub metadata: ImageMetadata,
    pub histogram: Option<HistogramData>,
}

pub enum FileBytes {
    #[cfg(not(target_os = "windows"))]
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl AsRef<[u8]> for FileBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        match self {
            #[cfg(not(target_os = "windows"))]
            FileBytes::Mmap(m) => m.as_ref(),
            FileBytes::Owned(v) => v.as_slice(),
        }
    }
}

/// Cross-platform file read with 256 MB safety cap; skips Windows mmap to avoid file locks and page faults.
pub fn read_file_bytes(path: &Path) -> Result<FileBytes, DecodeError> {
    let mut file = File::open(path).map_err(|e| DecodeError::Io(e.to_string()))?;
    let meta = file.metadata().map_err(|e| DecodeError::Io(e.to_string()))?;
    let len = meta.len();
    if len > MAX_IMAGE_FILE_BYTES {
        return Err(DecodeError::DecodeFailed(format!(
            "File exceeds {} MB safety limit ({len} bytes)",
            MAX_IMAGE_FILE_BYTES / (1024 * 1024)
        )));
    }
    #[cfg(not(target_os = "windows"))]
    if len >= 64 * 1024 {
        // SAFETY: File is opened read-only; caller holds immutable slice only for synchronous decode duration.
        if let Ok(mmap) = unsafe { Mmap::map(&file) } {
            return Ok(FileBytes::Mmap(mmap));
        }
    }
    let mut data = Vec::with_capacity(len as usize);
    file.read_to_end(&mut data)
        .map_err(|e| DecodeError::Io(e.to_string()))?;
    Ok(FileBytes::Owned(data))
}

pub fn decode_file(
    path: &Path,
    auto_rotate: bool,
    include_histogram: bool,
) -> Result<DecodedImage, DecodeError> {
    let t0 = Instant::now();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default();

    let file_bytes = read_file_bytes(path)?;
    let bytes = file_bytes.as_ref();
    let kind = detect_format(bytes, ext);

    if kind == ImageFormatKind::PlatformCodec {
        return Err(DecodeError::NeedsPlatformCodec(ext.to_string()));
    }
    if kind == ImageFormatKind::Unknown {
        return Err(DecodeError::Unsupported(ext.to_string()));
    }

    let (mut w, mut h, mut bgra, skip_exif_rotate) = decode_bytes_to_bgra(bytes, kind, None)?;

    let orientation = if auto_rotate && !skip_exif_rotate {
        read_exif_orientation(bytes)
    } else {
        1
    };

    if auto_rotate && orientation > 1 && orientation <= 8 {
        let (nw, nh, rotated) = apply_orientation_bgra(w, h, &bgra, orientation);
        w = nw;
        h = nh;
        bgra = rotated;
    }

    let stride = w * 4;
    let mut metadata = extract_metadata_from_bytes(path, bytes, w, h, "Bgra32", 32);
    let simd_label = if is_simd_accelerated() { "AVX2 SIMD" } else { "SIMD" };
    metadata.decode_engine_info = match kind {
        ImageFormatKind::Jpeg => format!("ZeroRust Image · {simd_label} JPEG"),
        ImageFormatKind::Svg => "ZeroRust Image · resvg Vector".to_string(),
        ImageFormatKind::Jxl => "ZeroRust Image · jxl-oxide".to_string(),
        ImageFormatKind::CameraRaw => "ZeroRust Image · RAW Engine".to_string(),
        _ => format!("ZeroRust Image · {simd_label}"),
    };

    let histogram = if include_histogram {
        Some(compute_histogram_bgra(&bgra, w, h, stride, 500_000))
    } else {
        None
    };

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    metadata.decode_latency_ms = elapsed_ms;

    Ok(DecodedImage {
        buffer: PixelBuffer {
            width: w,
            height: h,
            stride,
            bgra_pixels: bgra,
        },
        metadata,
        histogram,
    })
}

/// Fast metadata-only extraction (reads file once, inspects header dimensions + EXIF).
pub fn extract_metadata_only(path: &Path) -> Result<ImageMetadata, DecodeError> {
    let t0 = Instant::now();
    let file_bytes = read_file_bytes(path)?;
    let bytes = file_bytes.as_ref();
    let (mut w, mut h) = (0u32, 0u32);
    if let Ok(reader) = ImageReader::new(Cursor::new(bytes)).with_guessed_format() {
        if let Ok((dw, dh)) = reader.into_dimensions() {
            w = dw;
            h = dh;
        }
    }
    let mut meta = extract_metadata_from_bytes(path, bytes, w, h, "Bgra32", 32);
    meta.decode_latency_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    Ok(meta)
}

pub(crate) fn decode_bytes_to_bgra(
    bytes: &[u8],
    kind: ImageFormatKind,
    svg_target_max_dim: Option<u32>,
) -> Result<(u32, u32, Vec<u8>, bool), DecodeError> {
    match kind {
        ImageFormatKind::Svg => {
            let (w, h, bgra) = decode_svg_to_bgra(bytes, svg_target_max_dim)?;
            Ok((w, h, bgra, true))
        }
        ImageFormatKind::Jxl => {
            let (w, h, bgra) = decode_jxl_to_bgra(bytes)?;
            Ok((w, h, bgra, false))
        }
        ImageFormatKind::Psd => {
            #[cfg(feature = "format-psd")]
            {
                let psd = Psd::from_bytes(bytes)
                    .map_err(|e| DecodeError::DecodeFailed(format!("PSD parse error: {e}")))?;
                let w = psd.width();
                let h = psd.height();
                let mut rgba = psd.rgba();
                rgba_to_bgra_in_place(&mut rgba);
                Ok((w, h, rgba, true))
            }
            #[cfg(not(feature = "format-psd"))]
            {
                Err(DecodeError::Unsupported(
                    "PSD codec disabled (enable feature `format-psd`)".to_string(),
                ))
            }
        }
        ImageFormatKind::CameraRaw => {
            let (w, h, mut rgba) = decode_raw_to_rgba8(bytes, svg_target_max_dim.is_none())
                .map_err(DecodeError::DecodeFailed)?;
            rgba_to_bgra_in_place(&mut rgba);
            Ok((w, h, rgba, false))
        }
        ImageFormatKind::Exr | ImageFormatKind::Hdr => {
            if kind == ImageFormatKind::Exr && !cfg!(feature = "format-exr") {
                return Err(DecodeError::Unsupported(
                    "OpenEXR codec disabled (enable feature `format-exr`)".to_string(),
                ));
            }
            if kind == ImageFormatKind::Hdr && !cfg!(feature = "formats-extra") {
                return Err(DecodeError::Unsupported(
                    "HDR codec disabled (enable feature `formats-extra`)".to_string(),
                ));
            }
            let fmt = if kind == ImageFormatKind::Exr {
                ImageFormat::OpenExr
            } else {
                ImageFormat::Hdr
            };
            let dyn_img = ImageReader::with_format(Cursor::new(bytes), fmt)
                .decode()
                .map_err(|e| DecodeError::DecodeFailed(e.to_string()))?;
            let (w, h, bgra) = dynamic_image_to_bgra_hdr_aware(dyn_img);
            Ok((w, h, bgra, false))
        }
        _ => {
            let fmt_opt = match kind {
                ImageFormatKind::Jpeg => Some(ImageFormat::Jpeg),
                ImageFormatKind::Png => Some(ImageFormat::Png),
                ImageFormatKind::WebP => Some(ImageFormat::WebP),
                ImageFormatKind::Gif => Some(ImageFormat::Gif),
                ImageFormatKind::Bmp => Some(ImageFormat::Bmp),
                ImageFormatKind::Ico => Some(ImageFormat::Ico),
                ImageFormatKind::Tiff => Some(ImageFormat::Tiff),
                ImageFormatKind::Tga => Some(ImageFormat::Tga),
                ImageFormatKind::Dds => Some(ImageFormat::Dds),
                ImageFormatKind::Qoi => Some(ImageFormat::Qoi),
                ImageFormatKind::Pnm => Some(ImageFormat::Pnm),
                ImageFormatKind::Farbfeld => Some(ImageFormat::Farbfeld),
                _ => None,
            };

            let dyn_img = if let Some(fmt) = fmt_opt {
                ImageReader::with_format(Cursor::new(bytes), fmt)
                    .decode()
                    .or_else(|_| {
                        ImageReader::new(Cursor::new(bytes))
                            .with_guessed_format()
                            .map_err(image::ImageError::IoError)?
                            .decode()
                    })
                    .map_err(|e| DecodeError::DecodeFailed(e.to_string()))?
            } else {
                ImageReader::new(Cursor::new(bytes))
                    .with_guessed_format()
                    .map_err(|e| DecodeError::DecodeFailed(e.to_string()))?
                    .decode()
                    .map_err(|e| DecodeError::DecodeFailed(e.to_string()))?
            };

            let (w, h, bgra) = dynamic_image_to_bgra_hdr_aware(dyn_img);
            Ok((w, h, bgra, false))
        }
    }
}

fn dynamic_image_to_bgra_hdr_aware(img: DynamicImage) -> (u32, u32, Vec<u8>) {
    match img {
        DynamicImage::ImageRgb32F(buf) => {
            let w = buf.width();
            let h = buf.height();
            let raw = buf.into_raw();
            let mut out = vec![255u8; (w as usize) * (h as usize) * 4];
            for (i, chunk) in raw.chunks_exact(3).enumerate() {
                let o = i * 4;
                out[o] = tonemap_reinhard_srgb(chunk[2]);
                out[o + 1] = tonemap_reinhard_srgb(chunk[1]);
                out[o + 2] = tonemap_reinhard_srgb(chunk[0]);
            }
            (w, h, out)
        }
        DynamicImage::ImageRgba32F(buf) => {
            let w = buf.width();
            let h = buf.height();
            let raw = buf.into_raw();
            let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
            for (i, chunk) in raw.chunks_exact(4).enumerate() {
                let o = i * 4;
                out[o] = tonemap_reinhard_srgb(chunk[2]);
                out[o + 1] = tonemap_reinhard_srgb(chunk[1]);
                out[o + 2] = tonemap_reinhard_srgb(chunk[0]);
                out[o + 3] = (chunk[3].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            (w, h, out)
        }
        other => {
            let rgba = other.to_rgba8();
            let w = rgba.width();
            let h = rgba.height();
            let mut raw = rgba.into_raw();
            rgba_to_bgra_in_place(&mut raw);
            (w, h, raw)
        }
    }
}

#[inline]
fn tonemap_reinhard_srgb(linear: f32) -> u8 {
    let v = linear.max(0.0);
    let mapped = v / (1.0 + v);
    let srgb = if mapped <= 0.0031308 {
        mapped * 12.92
    } else {
        1.055 * mapped.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0).round().clamp(0.0, 255.0) as u8
}

#[cfg(not(feature = "format-jxl"))]
fn decode_jxl_to_bgra(_bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), DecodeError> {
    Err(DecodeError::Unsupported(
        "JXL codec disabled (enable feature `format-jxl`)".to_string(),
    ))
}

#[cfg(feature = "format-jxl")]
fn decode_jxl_to_bgra(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), DecodeError> {
    let img = JxlImage::builder()
        .read(Cursor::new(bytes))
        .map_err(|e| DecodeError::DecodeFailed(format!("JXL parse error: {e}")))?;

    let render = img
        .render_frame(0)
        .map_err(|e| DecodeError::DecodeFailed(format!("JXL render error: {e}")))?;

    let fb = render.image_all_channels();
    let w = fb.width() as u32;
    let h = fb.height() as u32;
    let ch = fb.channels();
    let buf = fb.buf();
    let mut out = vec![255u8; (w as usize) * (h as usize) * 4];

    match ch {
        1 => {
            for (i, &g) in buf.iter().enumerate() {
                let u = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
                let o = i * 4;
                out[o] = u;
                out[o + 1] = u;
                out[o + 2] = u;
            }
        }
        2 => {
            for (i, px) in buf.chunks_exact(2).enumerate() {
                let u = (px[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                let a = (px[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                let o = i * 4;
                out[o] = u;
                out[o + 1] = u;
                out[o + 2] = u;
                out[o + 3] = a;
            }
        }
        3 => {
            for (i, px) in buf.chunks_exact(3).enumerate() {
                let o = i * 4;
                out[o] = (px[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                out[o + 1] = (px[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                out[o + 2] = (px[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        _ => {
            for (i, px) in buf.chunks_exact(ch).enumerate() {
                let o = i * 4;
                out[o] = (px[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                out[o + 1] = (px[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                out[o + 2] = (px[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                out[o + 3] = (px[3].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }

    Ok((w, h, out))
}

#[cfg(not(feature = "format-svg"))]
pub(crate) fn decode_svg_to_bgra(
    _bytes: &[u8],
    _target_max_dim: Option<u32>,
) -> Result<(u32, u32, Vec<u8>), DecodeError> {
    Err(DecodeError::Unsupported(
        "SVG codec disabled (enable feature `format-svg`)".to_string(),
    ))
}

#[cfg(feature = "format-svg")]
pub(crate) fn decode_svg_to_bgra(
    bytes: &[u8],
    target_max_dim: Option<u32>,
) -> Result<(u32, u32, Vec<u8>), DecodeError> {
    let opt = usvg::Options::default();
    let tree = usvg::Tree::from_data(bytes, &opt)
        .map_err(|e| DecodeError::DecodeFailed(format!("SVG parse error: {e}")))?;

    let size = tree.size();
    let base_w = size.width().max(1.0);
    let base_h = size.height().max(1.0);
    let max_side = base_w.max(base_h);

    let desired_max = match target_max_dim {
        Some(t) => t.max(16) as f32,
        None => max_side.clamp(1024.0, 4096.0),
    };
    let scale = desired_max / max_side;

    let out_w = ((base_w * scale).round() as u32).clamp(1, 4096);
    let out_h = ((base_h * scale).round() as u32).clamp(1, 4096);

    let mut pixmap = tiny_skia::Pixmap::new(out_w, out_h)
        .ok_or_else(|| DecodeError::DecodeFailed("Failed to allocate SVG pixmap".to_string()))?;

    let transform = tiny_skia::Transform::from_scale(scale, scale);
    resvg::render(&tree, transform, &mut pixmap.as_mut());

    // Convert premultiplied RGBA from tiny_skia to straight BGRA32
    let mut data = pixmap.take();
    for px in data.chunks_exact_mut(4) {
        let a = px[3];
        if a == 0 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
        } else if a < 255 {
            let af = a as f32 / 255.0;
            let r = ((px[0] as f32 / af).round()).clamp(0.0, 255.0) as u8;
            let g = ((px[1] as f32 / af).round()).clamp(0.0, 255.0) as u8;
            let b = ((px[2] as f32 / af).round()).clamp(0.0, 255.0) as u8;
            px[0] = b;
            px[1] = g;
            px[2] = r;
        } else {
            px.swap(0, 2);
        }
    }

    Ok((out_w, out_h, data))
}

/// Returns true when hardware SIMD (x86_64 AVX2/FMA or ARM64 NEON) is detected via `zero-simd`.
#[inline]
pub fn is_simd_accelerated() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return true;
        }
    }
    zero_simd::is_avx2_fma_supported() || zero_simd::is_neon_supported()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rgba_to_bgra_avx2(pixels: &mut [u8]) {
    use core::arch::x86_64::*;

    // Swap bytes 0<->2 within every 4-byte pixel across both 128-bit lanes
    let mask = _mm256_setr_epi8(
        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
        2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
    );

    let mut i = 0usize;
    let limit = pixels.len() & !31usize; // 8 pixels (32 bytes) per AVX2 iteration
    let ptr = pixels.as_mut_ptr();
    while i < limit {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let swapped = _mm256_shuffle_epi8(v, mask);
        _mm256_storeu_si256(ptr.add(i) as *mut __m256i, swapped);
        i += 32;
    }

    for px in pixels[limit..].chunks_exact_mut(4) {
        px.swap(0, 2);
    }
}

#[inline]
pub fn rgba_to_bgra_in_place(pixels: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if pixels.len() >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: runtime check confirms AVX2 support and length >= 32.
            unsafe { rgba_to_bgra_avx2(pixels) };
            return;
        }
    }
    for px in pixels.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
}

pub fn apply_orientation_bgra(
    w: u32,
    h: u32,
    src: &[u8],
    orientation: i32,
) -> (u32, u32, Vec<u8>) {
    let wu = w as usize;
    let hu = h as usize;
    if wu == 0 || hu == 0 || src.len() < wu * hu * 4 {
        return (w, h, src.to_vec());
    }

    let (nw, nh) = match orientation {
        5 | 6 | 7 | 8 => (hu, wu),
        _ => (wu, hu),
    };

    let mut dst = vec![0u8; nw * nh * 4];
    for y in 0..hu {
        for x in 0..wu {
            let (nx, ny) = match orientation {
                2 => (wu - 1 - x, y),               // Flip H
                3 => (wu - 1 - x, hu - 1 - y),      // Rotate 180
                4 => (x, hu - 1 - y),               // Flip V
                5 => (y, x),                        // Transpose
                6 => (hu - 1 - y, x),               // Rotate 90 CW
                7 => (hu - 1 - y, wu - 1 - x),      // Transverse
                8 => (y, wu - 1 - x),               // Rotate 270 CW
                _ => (x, y),
            };
            let s_idx = (y * wu + x) * 4;
            let d_idx = (ny * nw + nx) * 4;
            dst[d_idx..d_idx + 4].copy_from_slice(&src[s_idx..s_idx + 4]);
        }
    }
    (nw as u32, nh as u32, dst)
}
