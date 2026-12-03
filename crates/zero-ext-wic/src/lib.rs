#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented
    )
)]

use core::mem::size_of;
use std::time::Instant;
use zero_ext_abi::{
    free_raw_vec, vec_into_raw_parts, zext_catch_unwind, ZextDecodedImage, ZextDescriptor,
    ZextHostApi, ZextImageCodecVTable, ZextKind, ZextPixelBuffer, ZextSlice, ZEXT_ABI_MAJOR,
    ZEXT_ABI_MINOR, ZEXT_ERR_DECODE, ZEXT_ERR_INVALID_ARG, ZEXT_ERR_UNSUPPORTED, ZEXT_MAGIC,
    ZEXT_OK,
};

static CODEC_VTABLE: ZextImageCodecVTable = ZextImageCodecVTable {
    struct_size: size_of::<ZextImageCodecVTable>() as u32,
    decode_file: wic_decode_file,
    decode_bytes: wic_decode_bytes,
    free_decoded: wic_free_decoded,
};

static DESCRIPTOR: ZextDescriptor = ZextDescriptor {
    magic: ZEXT_MAGIC,
    abi_major: ZEXT_ABI_MAJOR,
    abi_minor: ZEXT_ABI_MINOR,
    struct_size: size_of::<ZextDescriptor>() as u32,
    kind: ZextKind::ImageCodec,
    id: ZextSlice::from_str("zext.codec.wic"),
    name: ZextSlice::from_str("Windows WIC Codec (HEIC/AVIF)"),
    version: ZextSlice::from_str("0.1.0"),
    init: Some(wic_init),
    shutdown: None,
    vtable: (&CODEC_VTABLE as *const ZextImageCodecVTable).cast(),
};

/// ZEXT v1 single exported entrypoint returning the immutable plugin descriptor.
#[no_mangle]
pub extern "C" fn zext_entry() -> *const ZextDescriptor {
    &DESCRIPTOR
}

unsafe extern "C" fn wic_init(_host: *const ZextHostApi) -> i32 {
    ZEXT_OK
}

unsafe extern "C" fn wic_decode_file(
    path_utf8: ZextSlice,
    target_max_dim: u32,
    _cancel_token: u64,
    out: *mut ZextDecodedImage,
) -> i32 {
    zext_catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(out_ref) = out.as_mut() else {
            return ZEXT_ERR_INVALID_ARG;
        };
        *out_ref = ZextDecodedImage::default();

        let Some(path_str) = path_utf8.as_str() else {
            return ZEXT_ERR_INVALID_ARG;
        };
        if path_str.is_empty() {
            return ZEXT_ERR_INVALID_ARG;
        }

        let t0 = Instant::now();
        match decode_platform(path_str, target_max_dim) {
            Ok((w, h, pixels)) => {
                let stride = w.saturating_mul(4);
                let (ptr, len, cap) = vec_into_raw_parts(pixels);
                out_ref.buffer = ZextPixelBuffer {
                    width: w,
                    height: h,
                    stride,
                    pixels_ptr: ptr,
                    pixels_len: len,
                    pixels_cap: cap,
                };
                out_ref.decode_latency_ms =
                    (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
                ZEXT_OK
            }
            Err(code) => code,
        }
    }))
}

unsafe extern "C" fn wic_decode_bytes(
    _bytes: ZextSlice,
    _ext_hint: ZextSlice,
    _target_max_dim: u32,
    _cancel_token: u64,
    _out: *mut ZextDecodedImage,
) -> i32 {
    ZEXT_ERR_UNSUPPORTED
}

unsafe extern "C" fn wic_free_decoded(img: *mut ZextDecodedImage) {
    let _ = zext_catch_unwind(std::panic::AssertUnwindSafe(|| {
        if let Some(img_ref) = img.as_mut() {
            free_raw_vec(
                img_ref.buffer.pixels_ptr,
                img_ref.buffer.pixels_len,
                img_ref.buffer.pixels_cap,
            );
            free_raw_vec(
                img_ref.metadata_json_ptr,
                img_ref.metadata_json_len,
                img_ref.metadata_json_cap,
            );
            *img_ref = ZextDecodedImage::default();
        }
        ZEXT_OK
    }));
}

#[cfg(not(target_os = "windows"))]
fn decode_platform(_path: &str, _target_max_dim: u32) -> Result<(u32, u32, Vec<u8>), i32> {
    Err(ZEXT_ERR_UNSUPPORTED)
}

#[cfg(target_os = "windows")]
fn decode_platform(path: &str, target_max_dim: u32) -> Result<(u32, u32, Vec<u8>), i32> {
    use windows::core::{HSTRING, Interface};
    use windows::Win32::Foundation::{GENERIC_READ, RPC_E_CHANGED_MODE, S_FALSE, S_OK};
    use windows::Win32::Graphics::Imaging::{
        CLSID_WICImagingFactory, GUID_WICPixelFormat32bppBGRA, IWICBitmapSource,
        IWICImagingFactory, IWICPalette, WICBitmapDitherTypeNone,
        WICBitmapInterpolationModeFant, WICBitmapPaletteTypeCustom,
        WICDecodeMetadataCacheOnDemand,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_MULTITHREADED,
    };

    struct ComGuard {
        should_uninit: bool,
    }

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.should_uninit {
                unsafe { CoUninitialize() };
            }
        }
    }

    let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    let should_uninit = if hr == S_OK || hr == S_FALSE {
        true
    } else if hr == RPC_E_CHANGED_MODE {
        false
    } else {
        return Err(ZEXT_ERR_DECODE);
    };
    let _com = ComGuard { should_uninit };

    unsafe {
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                .map_err(|_| ZEXT_ERR_DECODE)?;
        let wide_path = HSTRING::from(path);
        let decoder = factory
            .CreateDecoderFromFilename(
                &wide_path,
                None,
                GENERIC_READ,
                WICDecodeMetadataCacheOnDemand,
            )
            .map_err(|_| ZEXT_ERR_DECODE)?;
        let frame = decoder.GetFrame(0).map_err(|_| ZEXT_ERR_DECODE)?;
        let (mut w, mut h) = (0u32, 0u32);
        frame.GetSize(&mut w, &mut h).map_err(|_| ZEXT_ERR_DECODE)?;
        if w == 0 || h == 0 {
            return Err(ZEXT_ERR_DECODE);
        }

        let converter = factory
            .CreateFormatConverter()
            .map_err(|_| ZEXT_ERR_DECODE)?;
        let frame_src: IWICBitmapSource = frame.cast().map_err(|_| ZEXT_ERR_DECODE)?;
        converter
            .Initialize(
                &frame_src,
                &GUID_WICPixelFormat32bppBGRA,
                WICBitmapDitherTypeNone,
                None::<&IWICPalette>,
                0.0,
                WICBitmapPaletteTypeCustom,
            )
            .map_err(|_| ZEXT_ERR_DECODE)?;

        let converter_src: IWICBitmapSource = converter.cast().map_err(|_| ZEXT_ERR_DECODE)?;
        let (out_w, out_h, source): (u32, u32, IWICBitmapSource) =
            if target_max_dim > 0 && w.max(h) > target_max_dim {
                let scale = target_max_dim as f64 / w.max(h) as f64;
                let dw = ((w as f64 * scale).round() as u32).max(1);
                let dh = ((h as f64 * scale).round() as u32).max(1);
                let scaler = factory
                    .CreateBitmapScaler()
                    .map_err(|_| ZEXT_ERR_DECODE)?;
                scaler
                    .Initialize(&converter_src, dw, dh, WICBitmapInterpolationModeFant)
                    .map_err(|_| ZEXT_ERR_DECODE)?;
                (dw, dh, scaler.cast().map_err(|_| ZEXT_ERR_DECODE)?)
            } else {
                (w, h, converter_src)
            };

        let stride = out_w.checked_mul(4).ok_or(ZEXT_ERR_DECODE)?;
        let byte_len = (stride as usize)
            .checked_mul(out_h as usize)
            .ok_or(ZEXT_ERR_DECODE)?;
        let mut pixels = vec![0u8; byte_len];
        source
            .CopyPixels(core::ptr::null(), stride, &mut pixels)
            .map_err(|_| ZEXT_ERR_DECODE)?;
        Ok((out_w, out_h, pixels))
    }
}
