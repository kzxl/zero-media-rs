use crate::decoder::{read_file_bytes, rgba_to_bgra_in_place, DecodeError, PixelBuffer};
use image::codecs::gif::GifDecoder;
use image::codecs::webp::WebPDecoder;
use image::AnimationDecoder;
use std::io::Cursor;
use std::path::Path;

pub const MAX_ANIMATION_FRAMES: usize = 256;
pub const MAX_ANIMATION_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct AnimationFrame {
    pub buffer: PixelBuffer,
    pub delay_ms: u32,
}

#[derive(Debug, Clone)]
pub struct AnimatedImage {
    pub width: u32,
    pub height: u32,
    pub frames: Vec<AnimationFrame>,
}

/// Decodes multi-frame GIF or animated WebP into pre-swizzled BGRA32 frames.
/// Returns `Ok(None)` for static images or single-frame files.
pub fn decode_animation(path: &Path) -> Result<Option<AnimatedImage>, DecodeError> {
    let file_bytes = read_file_bytes(path)?;
    let bytes = file_bytes.as_ref();

    let raw_frames: Vec<image::Frame> =
        if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
            let dec = GifDecoder::new(Cursor::new(bytes))
                .map_err(|e| DecodeError::DecodeFailed(e.to_string()))?;
            collect_bounded_frames(dec.into_frames())?
        } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            let dec = WebPDecoder::new(Cursor::new(bytes))
                .map_err(|e| DecodeError::DecodeFailed(e.to_string()))?;
            if !dec.has_animation() {
                return Ok(None);
            }
            collect_bounded_frames(dec.into_frames())?
        } else {
            return Ok(None);
        };

    if raw_frames.len() <= 1 {
        return Ok(None);
    }

    let first_dim = raw_frames[0].buffer().dimensions();
    let mut frames = Vec::with_capacity(raw_frames.len());
    for frame in raw_frames {
        let (numer, denom) = frame.delay().numer_denom_ms();
        let delay_ms = if denom == 0 || numer == 0 {
            100
        } else {
            (numer / denom).clamp(16, 5000)
        };
        let rgba = frame.into_buffer();
        let (width, height) = rgba.dimensions();
        let mut bgra = rgba.into_raw();
        rgba_to_bgra_in_place(&mut bgra);
        frames.push(AnimationFrame {
            buffer: PixelBuffer {
                width,
                height,
                stride: width * 4,
                bgra_pixels: bgra,
            },
            delay_ms,
        });
    }

    Ok(Some(AnimatedImage {
        width: first_dim.0,
        height: first_dim.1,
        frames,
    }))
}

fn collect_bounded_frames<'a>(
    iter: image::Frames<'a>,
) -> Result<Vec<image::Frame>, DecodeError> {
    let mut out = Vec::new();
    let mut total_bytes = 0usize;
    for next in iter {
        let frame = next.map_err(|e| DecodeError::DecodeFailed(e.to_string()))?;
        let dim = frame.buffer().dimensions();
        let bytes = (dim.0 as usize).saturating_mul(dim.1 as usize).saturating_mul(4);
        if total_bytes.saturating_add(bytes) > MAX_ANIMATION_BYTES && !out.is_empty() {
            break;
        }
        total_bytes = total_bytes.saturating_add(bytes);
        out.push(frame);
        if out.len() >= MAX_ANIMATION_FRAMES {
            break;
        }
    }
    Ok(out)
}
