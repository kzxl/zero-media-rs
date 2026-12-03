use crate::decoder::{
    apply_orientation_bgra, decode_bytes_to_bgra, decode_svg_to_bgra, read_file_bytes,
    rgba_to_bgra_in_place, DecodeError, PixelBuffer,
};
use crate::exif::read_exif_orientation;
use crate::formats::{detect_format, ImageFormatKind};
use crate::raw_preview::try_extract_embedded_jpeg;
use fast_image_resize::images::{Image as FirImage, ImageRef as FirImageRef};
use fast_image_resize::{PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::{ImageFormat, ImageReader};
use std::io::Cursor;
use std::path::Path;

const JPEG_EXIF_SCAN_LIMIT: usize = 131_072;

/// Zero-copy SIMD resize of an already-decoded [`PixelBuffer`] preserving aspect ratio within `target_size`.
pub fn resize_pixel_buffer(src: &PixelBuffer, target_size: u32) -> Result<PixelBuffer, DecodeError> {
    let target = target_size.clamp(32, 1024);
    if src.width == 0 || src.height == 0 {
        return Err(DecodeError::DecodeFailed("Zero image dimensions".to_string()));
    }
    if src.width <= target && src.height <= target {
        return Ok(src.clone());
    }
    let expected = (src.width as usize)
        .saturating_mul(src.height as usize)
        .saturating_mul(4);
    if src.stride != src.width * 4 || src.bgra_pixels.len() < expected {
        return Err(DecodeError::DecodeFailed(
            "Invalid BGRA pixel buffer layout for resize".to_string(),
        ));
    }

    let scale = target as f64 / src.width.max(src.height) as f64;
    let dst_w = ((src.width as f64 * scale).round() as u32).max(1);
    let dst_h = ((src.height as f64 * scale).round() as u32).max(1);

    let src_img = FirImageRef::new(src.width, src.height, &src.bgra_pixels[..expected], PixelType::U8x4)
        .map_err(|e| DecodeError::DecodeFailed(format!("FIR src error: {e}")))?;
    let mut dst_img = FirImage::new(dst_w, dst_h, PixelType::U8x4);

    let mut resizer = Resizer::new();
    let options = ResizeOptions::new()
        .resize_alg(ResizeAlg::Convolution(fast_image_resize::FilterType::Bilinear));
    resizer
        .resize(&src_img, &mut dst_img, Some(&options))
        .map_err(|e| DecodeError::DecodeFailed(format!("FIR resize error: {e}")))?;

    let bgra_pixels = dst_img.into_vec();
    Ok(PixelBuffer {
        width: dst_w,
        height: dst_h,
        stride: dst_w * 4,
        bgra_pixels,
    })
}

/// Decodes a fast, memory-efficient thumbnail preserving aspect ratio within `target_size`.
/// Uses SVG direct rasterization, embedded EXIF/RAW JPEG preview fast-path, and SIMD resize.
pub fn decode_thumbnail(path: &Path, target_size: u32) -> Result<PixelBuffer, DecodeError> {
    let target = target_size.clamp(32, 1024);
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

    // Fast-path 1: SVG direct rasterization at target size
    if kind == ImageFormatKind::Svg {
        let (w, h, bgra) = decode_svg_to_bgra(bytes, Some(target))?;
        return Ok(PixelBuffer {
            width: w,
            height: h,
            stride: w * 4,
            bgra_pixels: bgra,
        });
    }

    let orientation = read_exif_orientation(bytes);

    // Fast-path 2: Embedded JPEG preview (RAW full container or JPEG first-128KB EXIF header)
    if matches!(kind, ImageFormatKind::CameraRaw | ImageFormatKind::Jpeg) {
        let is_raw = kind == ImageFormatKind::CameraRaw;
        let scan_slice = if is_raw {
            bytes
        } else {
            &bytes[..bytes.len().min(JPEG_EXIF_SCAN_LIMIT)]
        };
        if let Some(emb) = try_extract_embedded_jpeg(scan_slice, false) {
            if let Ok(dyn_img) = ImageReader::with_format(Cursor::new(emb), ImageFormat::Jpeg).decode()
            {
                let rgba = dyn_img.to_rgba8();
                let w = rgba.width();
                let h = rgba.height();
                if is_raw || w.max(h) >= target / 2 {
                    let mut bgra = rgba.into_raw();
                    rgba_to_bgra_in_place(&mut bgra);
                    let resized = resize_bgra_simd(w, h, bgra, target)?;
                    if orientation > 1 && orientation <= 8 {
                        let (nw, nh, rot) = apply_orientation_bgra(
                            resized.width,
                            resized.height,
                            &resized.bgra_pixels,
                            orientation,
                        );
                        return Ok(PixelBuffer {
                            width: nw,
                            height: nh,
                            stride: nw * 4,
                            bgra_pixels: rot,
                        });
                    }
                    return Ok(resized);
                }
            }
        }
    }

    // Fast-path 3: Full decode -> SIMD resize FIRST -> orient tiny thumbnail
    let (w, h, bgra, skip_rotate) = decode_bytes_to_bgra(bytes, kind, Some(target))?;
    let resized = resize_bgra_simd(w, h, bgra, target)?;
    if !skip_rotate && orientation > 1 && orientation <= 8 {
        let (nw, nh, rot) = apply_orientation_bgra(
            resized.width,
            resized.height,
            &resized.bgra_pixels,
            orientation,
        );
        return Ok(PixelBuffer {
            width: nw,
            height: nh,
            stride: nw * 4,
            bgra_pixels: rot,
        });
    }

    Ok(resized)
}

fn resize_bgra_simd(
    src_w: u32,
    src_h: u32,
    src_bgra: Vec<u8>,
    target_max: u32,
) -> Result<PixelBuffer, DecodeError> {
    if src_w == 0 || src_h == 0 {
        return Err(DecodeError::DecodeFailed("Zero image dimensions".to_string()));
    }
    if src_w <= target_max && src_h <= target_max {
        return Ok(PixelBuffer {
            width: src_w,
            height: src_h,
            stride: src_w * 4,
            bgra_pixels: src_bgra,
        });
    }

    let scale = target_max as f64 / src_w.max(src_h) as f64;
    let dst_w = ((src_w as f64 * scale).round() as u32).max(1);
    let dst_h = ((src_h as f64 * scale).round() as u32).max(1);

    let src_img = FirImage::from_vec_u8(src_w, src_h, src_bgra, PixelType::U8x4)
        .map_err(|e| DecodeError::DecodeFailed(format!("FIR src error: {e}")))?;
    let mut dst_img = FirImage::new(dst_w, dst_h, PixelType::U8x4);

    let mut resizer = Resizer::new();
    let options = ResizeOptions::new()
        .resize_alg(ResizeAlg::Convolution(fast_image_resize::FilterType::Bilinear));
    resizer
        .resize(&src_img, &mut dst_img, Some(&options))
        .map_err(|e| DecodeError::DecodeFailed(format!("FIR resize error: {e}")))?;

    let bgra_pixels = dst_img.into_vec();
    Ok(PixelBuffer {
        width: dst_w,
        height: dst_h,
        stride: dst_w * 4,
        bgra_pixels,
    })
}
