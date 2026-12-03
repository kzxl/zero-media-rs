pub mod analysis;
pub mod animation;
pub mod cache;
pub mod decoder;
pub mod exif;
pub mod formats;
pub mod navigator;
pub mod raw_preview;
pub mod thumbnail;

pub use analysis::{compute_histogram_bgra, HistogramData};
pub use animation::{decode_animation, AnimatedImage, AnimationFrame};
pub use cache::ImageLruCache;
pub use decoder::{
    decode_file, extract_metadata_only, is_simd_accelerated, rgba_to_bgra_in_place, DecodeError,
    DecodedImage, PixelBuffer,
};
pub use exif::{extract_metadata_from_bytes, ImageMetadata};
pub use formats::{detect_format, is_supported_extension, ImageFormatKind, SUPPORTED_EXTENSIONS};
pub use navigator::{
    natural_cmp, scan_directory, scan_directory_fast, DirFileEntry, SortBy, SortDirection,
};
pub use thumbnail::{decode_thumbnail, resize_pixel_buffer};

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, ImageFormat, Rgba};
    use std::cmp::Ordering;
    use std::path::Path;
    use std::sync::Arc;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("zview_rust_test_{name}_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn supported_extensions_cover_36_plus_formats() {
        for ext in [
            ".jpg", "jpeg", ".png", ".webp", ".gif", ".bmp", ".ico", ".tiff", ".jxl", ".avif",
            ".heic", ".qoi", ".exr", ".hdr", ".svg", ".svgz", ".psd", ".tga", ".dds", ".pnm",
            ".ff", ".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2",
        ] {
            assert!(is_supported_extension(ext), "Expected {ext} to be supported");
        }
        assert!(!is_supported_extension(".exe"));
        assert!(!is_supported_extension(".txt"));
        assert!(!is_supported_extension(""));
    }

    #[test]
    fn natural_cmp_orders_numbers_logically() {
        assert_eq!(natural_cmp("a1.jpg", "a2.png"), Ordering::Less);
        assert_eq!(natural_cmp("a2.png", "a10.bmp"), Ordering::Less);
        assert_eq!(natural_cmp("IMG_009.cr2", "IMG_010.cr2"), Ordering::Less);
        assert_eq!(natural_cmp("Photo.JPG", "photo.jpg"), Ordering::Equal);
    }

    #[test]
    fn decode_file_returns_bgra32_and_histogram_single_pass() {
        let dir = temp_dir("decode_png");
        let path = dir.join("sample.png");
        // Pure red (255, 0, 0, 255) -> in BGRA32 should be [0, 0, 255, 255]
        let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(16, 12, Rgba([255, 0, 0, 255]));
        img.save_with_format(&path, ImageFormat::Png).unwrap();

        let decoded = decode_file(&path, true, true).unwrap();
        assert_eq!(decoded.buffer.width, 16);
        assert_eq!(decoded.buffer.height, 12);
        assert_eq!(decoded.buffer.stride, 64);
        assert_eq!(&decoded.buffer.bgra_pixels[0..4], &[0, 0, 255, 255]);
        assert_eq!(decoded.metadata.pixel_width, 16);
        assert_eq!(decoded.metadata.pixel_height, 12);
        let hist = decoded.histogram.unwrap();
        assert_eq!(hist.total_sampled_pixels, 192);
        assert_eq!(hist.red_bins[255], 192);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(feature = "format-svg", feature = "formats-extra"))]
    #[test]
    fn decode_svg_and_qoi_formats() {
        let dir = temp_dir("svg_qoi");
        let svg_path = dir.join("icon.svg");
        std::fs::write(
            &svg_path,
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="32"><rect width="64" height="32" fill="#00ff00"/></svg>"##,
        )
        .unwrap();

        let svg_decoded = decode_file(&svg_path, true, false).unwrap();
        assert!(svg_decoded.buffer.width >= 512);
        assert_eq!(svg_decoded.buffer.width, svg_decoded.buffer.height * 2);

        let qoi_path = dir.join("sample.qoi");
        let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(8, 8, Rgba([10, 20, 30, 255]));
        img.save_with_format(&qoi_path, ImageFormat::Qoi).unwrap();
        let qoi_decoded = decode_file(&qoi_path, true, false).unwrap();
        assert_eq!(qoi_decoded.buffer.width, 8);
        assert_eq!(&qoi_decoded.buffer.bgra_pixels[0..4], &[30, 20, 10, 255]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn thumbnail_resizes_preserving_aspect_ratio() {
        let dir = temp_dir("thumb");
        let path = dir.join("wide.png");
        let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(400, 200, Rgba([50, 100, 150, 255]));
        img.save_with_format(&path, ImageFormat::Png).unwrap();

        let thumb = decode_thumbnail(&path, 160).unwrap();
        assert_eq!(thumb.width, 160);
        assert_eq!(thumb.height, 80);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_directory_filters_and_sorts_naturally() {
        let dir = temp_dir("scan");
        std::fs::write(dir.join("a10.png"), b"x").unwrap();
        std::fs::write(dir.join("a2.jpg"), b"x").unwrap();
        std::fs::write(dir.join("a1.svg"), b"x").unwrap();
        std::fs::write(dir.join("ignore.txt"), b"x").unwrap();

        let entries = scan_directory(&dir, SortBy::Name, SortDirection::Ascending);
        let names: Vec<_> = entries.iter().map(|e| e.file_name.as_str()).collect();
        assert_eq!(names, vec!["a1.svg", "a2.jpg", "a10.png"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_directory_fast_matches_natural_order() {
        let dir = temp_dir("scan_fast");
        std::fs::write(dir.join("a10.png"), b"x").unwrap();
        std::fs::write(dir.join("a2.jpg"), b"x").unwrap();
        std::fs::write(dir.join("a1.svg"), b"x").unwrap();
        std::fs::write(dir.join("ignore.txt"), b"x").unwrap();

        let fast = scan_directory_fast(&dir, SortBy::Name, SortDirection::Ascending);
        let names: Vec<_> = fast
            .iter()
            .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
            .collect();
        assert_eq!(names, vec!["a1.svg", "a2.jpg", "a10.png"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lru_cache_evicts_by_memory_budget() {
        let cache = ImageLruCache::new(10, 2048);
        let make_img = |len: usize| {
            Arc::new(DecodedImage {
                buffer: PixelBuffer {
                    width: 4,
                    height: 4,
                    stride: 16,
                    bgra_pixels: vec![0u8; len],
                },
                metadata: ImageMetadata::default(),
                histogram: None,
            })
        };

        cache.put(Path::new("1.png").to_path_buf(), make_img(1500));
        cache.put(Path::new("2.png").to_path_buf(), make_img(1500));
        assert_eq!(cache.len(), 1);
        assert!(cache.get(Path::new("1.png")).is_none());
        assert!(cache.get(Path::new("2.png")).is_some());
    }

    #[test]
    fn rgba_to_bgra_avx2_matches_scalar_with_tail() {
        // 19 pixels = 76 bytes (2x32B AVX2 blocks + 12B scalar tail)
        let mut buf = Vec::with_capacity(19 * 4);
        for i in 0..19u8 {
            buf.extend_from_slice(&[i, i + 20, i + 40, 200]);
        }
        let mut expected = buf.clone();
        for px in expected.chunks_exact_mut(4) {
            px.swap(0, 2);
        }

        rgba_to_bgra_in_place(&mut buf);
        assert_eq!(buf, expected);
    }

    #[test]
    fn lru_cache_remove_evicts_entry_and_reclaims_bytes() {
        let cache = ImageLruCache::new(4, 4096);
        let img = Arc::new(DecodedImage {
            buffer: PixelBuffer {
                width: 4,
                height: 4,
                stride: 16,
                bgra_pixels: vec![9u8; 256],
            },
            metadata: ImageMetadata::default(),
            histogram: None,
        });
        let p = Path::new("evict.png");
        cache.put(p.to_path_buf(), img);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.memory_usage_bytes(), 256);

        assert!(cache.remove(p));
        assert!(!cache.remove(p));
        assert!(cache.is_empty());
        assert_eq!(cache.memory_usage_bytes(), 0);
        assert!(cache.get(p).is_none());
    }

    #[test]
    fn decode_animation_decodes_multiframe_gif_and_ignores_static_png() {
        use image::codecs::gif::GifEncoder;
        use image::{Delay, Frame};

        let dir = temp_dir("anim_gif");
        let gif_path = dir.join("anim.gif");
        {
            let file = std::fs::File::create(&gif_path).unwrap();
            let mut enc = GifEncoder::new(file);
            for c in [[255u8, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]] {
                let buf: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::from_pixel(4, 4, Rgba(c));
                let frame = Frame::from_parts(buf, 0, 0, Delay::from_numer_denom_ms(50, 1));
                enc.encode_frame(frame).unwrap();
            }
        }

        let anim = decode_animation(&gif_path).unwrap().expect("expected 3 frames");
        assert_eq!((anim.width, anim.height), (4, 4));
        assert_eq!(anim.frames.len(), 3);
        assert_eq!(anim.frames[0].delay_ms, 50);
        // Red RGB(255,0,0) -> BGRA(0,0,255,255); Blue RGB(0,0,255) -> BGRA(255,0,0,255)
        assert_eq!(&anim.frames[0].buffer.bgra_pixels[0..4], &[0, 0, 255, 255]);
        assert_eq!(&anim.frames[2].buffer.bgra_pixels[0..4], &[255, 0, 0, 255]);

        let static_png = dir.join("static.png");
        let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(4, 4, Rgba([10, 20, 30, 255]));
        img.save_with_format(&static_png, ImageFormat::Png).unwrap();
        assert!(decode_animation(&static_png).unwrap().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resize_pixel_buffer_downscales_and_clones_small_safely() {
        let big = PixelBuffer {
            width: 400,
            height: 200,
            stride: 1600,
            bgra_pixels: vec![128u8; 400 * 200 * 4],
        };
        let thumb = resize_pixel_buffer(&big, 128).unwrap();
        assert_eq!((thumb.width, thumb.height), (128, 64));
        assert_eq!(thumb.stride, 128 * 4);

        let small = PixelBuffer {
            width: 32,
            height: 24,
            stride: 128,
            bgra_pixels: vec![99u8; 32 * 24 * 4],
        };
        let kept = resize_pixel_buffer(&small, 128).unwrap();
        assert_eq!((kept.width, kept.height), (32, 24));
    }
}
