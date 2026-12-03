/// Canonical list of supported image file extensions (lowercase with leading dot).
pub const SUPPORTED_EXTENSIONS: &[&str] = &[
    // Standard Web & Raster
    ".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".dib", ".gif", ".ico", ".cur", ".tif", ".tiff",
    ".webp",
    // Next-Gen & HDR
    ".jxl", ".avif", ".heic", ".heif", ".qoi", ".exr", ".hdr", ".wdp", ".hdp", ".jxr",
    // Design, Vector, Game & Portable
    ".svg", ".svgz", ".psd", ".tga", ".dds", ".pbm", ".pgm", ".ppm", ".pam", ".pnm", ".ff",
    // Camera RAW
    ".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2", ".pef", ".srw", ".raw",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormatKind {
    Jpeg,
    Png,
    WebP,
    Gif,
    Bmp,
    Ico,
    Tiff,
    Tga,
    Dds,
    Qoi,
    Exr,
    Hdr,
    Pnm,
    Farbfeld,
    Jxl,
    Svg,
    Psd,
    CameraRaw,
    PlatformCodec, // AVIF, HEIC, HEIF, WDP, HDP, JXR
    Unknown,
}

/// Checks if an extension (with or without leading '.') is supported.
pub fn is_supported_extension(ext: &str) -> bool {
    let trimmed = ext.trim();
    if trimmed.is_empty() {
        return false;
    }
    let normalized = if trimmed.starts_with('.') {
        trimmed.to_ascii_lowercase()
    } else {
        format!(".{}", trimmed.to_ascii_lowercase())
    };
    SUPPORTED_EXTENSIONS.iter().any(|&e| e == normalized)
}

pub fn format_from_extension(ext: &str) -> ImageFormatKind {
    let clean = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    match clean.as_str() {
        "jpg" | "jpeg" | "jfif" => ImageFormatKind::Jpeg,
        "png" => ImageFormatKind::Png,
        "webp" => ImageFormatKind::WebP,
        "gif" => ImageFormatKind::Gif,
        "bmp" | "dib" => ImageFormatKind::Bmp,
        "ico" | "cur" => ImageFormatKind::Ico,
        "tif" | "tiff" => ImageFormatKind::Tiff,
        "tga" => ImageFormatKind::Tga,
        "dds" => ImageFormatKind::Dds,
        "qoi" => ImageFormatKind::Qoi,
        "exr" => ImageFormatKind::Exr,
        "hdr" => ImageFormatKind::Hdr,
        "pbm" | "pgm" | "ppm" | "pam" | "pnm" => ImageFormatKind::Pnm,
        "ff" => ImageFormatKind::Farbfeld,
        "jxl" => ImageFormatKind::Jxl,
        "svg" | "svgz" => ImageFormatKind::Svg,
        "psd" => ImageFormatKind::Psd,
        "dng" | "cr2" | "cr3" | "nef" | "arw" | "raf" | "orf" | "rw2" | "pef" | "srw" | "raw" => {
            ImageFormatKind::CameraRaw
        }
        "avif" | "heic" | "heif" | "wdp" | "hdp" | "jxr" => ImageFormatKind::PlatformCodec,
        _ => ImageFormatKind::Unknown,
    }
}

/// Sniffs magic bytes first, then falls back to extension.
pub fn detect_format(bytes: &[u8], ext: &str) -> ImageFormatKind {
    let ext_kind = format_from_extension(ext);

    if bytes.len() >= 12 {
        // PNG
        if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
            return ImageFormatKind::Png;
        }
        // JPEG
        if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            return ImageFormatKind::Jpeg;
        }
        // GIF
        if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
            return ImageFormatKind::Gif;
        }
        // WebP (RIFF....WEBP)
        if bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
            return ImageFormatKind::WebP;
        }
        // QOI
        if bytes.starts_with(b"qoif") {
            return ImageFormatKind::Qoi;
        }
        // PSD
        if bytes.starts_with(b"8BPS") {
            return ImageFormatKind::Psd;
        }
        // DDS
        if bytes.starts_with(b"DDS ") {
            return ImageFormatKind::Dds;
        }
        // OpenEXR
        if bytes.starts_with(&[0x76, 0x2F, 0x31, 0x01]) {
            return ImageFormatKind::Exr;
        }
        // Radiance HDR
        if bytes.starts_with(b"#?RADIANCE") || bytes.starts_with(b"#?RGBE") {
            return ImageFormatKind::Hdr;
        }
        // Farbfeld
        if bytes.starts_with(b"farbfeld") {
            return ImageFormatKind::Farbfeld;
        }
        // JPEG XL codestream or container
        if bytes.starts_with(&[0xFF, 0x0A])
            || bytes.starts_with(&[
                0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
            ])
        {
            return ImageFormatKind::Jxl;
        }
        // ISOBMFF (AVIF / HEIC / HEIF / CR3)
        if &bytes[4..8] == b"ftyp" {
            let brand = &bytes[8..12];
            if brand == b"crx " {
                return ImageFormatKind::CameraRaw;
            }
            if matches!(
                brand,
                b"avif" | b"avis" | b"heic" | b"heix" | b"hevc" | b"hevx" | b"mif1" | b"msf1"
            ) {
                return ImageFormatKind::PlatformCodec;
            }
        }
        // BMP
        if bytes.starts_with(b"BM") && ext_kind == ImageFormatKind::Bmp {
            return ImageFormatKind::Bmp;
        }
        // SVGZ (gzip)
        if bytes.starts_with(&[0x1F, 0x8B]) && ext_kind == ImageFormatKind::Svg {
            return ImageFormatKind::Svg;
        }
        // SVG text
        if ext_kind == ImageFormatKind::Svg || looks_like_svg(bytes) {
            return ImageFormatKind::Svg;
        }
    }

    if bytes.starts_with(b"BM") {
        return ImageFormatKind::Bmp;
    }
    if looks_like_svg(bytes) {
        return ImageFormatKind::Svg;
    }

    // Keep CameraRaw extension priority over generic TIFF header (CR2, NEF, DNG, ARW are TIFF-based)
    if ext_kind == ImageFormatKind::CameraRaw {
        return ImageFormatKind::CameraRaw;
    }
    if ext_kind == ImageFormatKind::PlatformCodec {
        return ImageFormatKind::PlatformCodec;
    }

    if bytes.len() >= 4
        && (bytes.starts_with(&[b'I', b'I', 0x2A, 0x00])
            || bytes.starts_with(&[b'M', b'M', 0x00, 0x2A]))
    {
        return ImageFormatKind::Tiff;
    }

    ext_kind
}

fn looks_like_svg(bytes: &[u8]) -> bool {
    let prefix_len = bytes.len().min(512);
    let prefix = match std::str::from_utf8(&bytes[..prefix_len]) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let trimmed = prefix.trim_start_matches('\u{feff}').trim_start();
    trimmed.starts_with("<svg")
        || (trimmed.starts_with("<?xml") && trimmed.contains("<svg"))
        || (trimmed.starts_with("<!DOCTYPE svg"))
}
