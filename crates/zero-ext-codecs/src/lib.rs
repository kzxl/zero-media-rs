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
use std::path::Path;
use zero_ext_abi::{
    free_raw_vec, vec_into_raw_parts, zext_catch_unwind, ZextDecodedImage, ZextDescriptor,
    ZextHostApi, ZextImageCodecVTable, ZextKind, ZextPixelBuffer, ZextSlice, ZEXT_ABI_MAJOR,
    ZEXT_ABI_MINOR, ZEXT_ERR_DECODE, ZEXT_ERR_INVALID_ARG, ZEXT_ERR_IO, ZEXT_ERR_UNSUPPORTED,
    ZEXT_MAGIC, ZEXT_OK,
};
use zero_image::{decode_file as zi_decode_file, decode_thumbnail as zi_decode_thumbnail, DecodeError};

static CODEC_VTABLE: ZextImageCodecVTable = ZextImageCodecVTable {
    struct_size: size_of::<ZextImageCodecVTable>() as u32,
    decode_file: zext_decode_file,
    decode_bytes: zext_decode_bytes,
    free_decoded: zext_free_decoded,
};

static DESCRIPTOR: ZextDescriptor = ZextDescriptor {
    magic: ZEXT_MAGIC,
    abi_major: ZEXT_ABI_MAJOR,
    abi_minor: ZEXT_ABI_MINOR,
    struct_size: size_of::<ZextDescriptor>() as u32,
    kind: ZextKind::ImageCodec,
    id: ZextSlice::from_str("zext.codec.pro"),
    name: ZextSlice::from_str("ZeroImage Pro Codec Pack"),
    version: ZextSlice::from_str("0.1.0"),
    init: Some(zext_init),
    shutdown: None,
    vtable: (&CODEC_VTABLE as *const ZextImageCodecVTable).cast(),
};

/// ZEXT v1 single exported entrypoint returning the immutable plugin descriptor.
#[no_mangle]
pub extern "C" fn zext_entry() -> *const ZextDescriptor {
    &DESCRIPTOR
}

unsafe extern "C" fn zext_init(_host: *const ZextHostApi) -> i32 {
    ZEXT_OK
}

fn map_decode_error(err: DecodeError) -> i32 {
    match err {
        DecodeError::Io(_) => ZEXT_ERR_IO,
        DecodeError::Unsupported(_) | DecodeError::NeedsPlatformCodec(_) => ZEXT_ERR_UNSUPPORTED,
        DecodeError::DecodeFailed(_) => ZEXT_ERR_DECODE,
    }
}

unsafe extern "C" fn zext_decode_file(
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
        let path = Path::new(path_str);

        if target_max_dim > 0 {
            match zi_decode_thumbnail(path, target_max_dim) {
                Ok(buf) => {
                    let (ptr, len, cap) = vec_into_raw_parts(buf.bgra_pixels);
                    out_ref.buffer = ZextPixelBuffer {
                        width: buf.width,
                        height: buf.height,
                        stride: buf.stride,
                        pixels_ptr: ptr,
                        pixels_len: len,
                        pixels_cap: cap,
                    };
                    ZEXT_OK
                }
                Err(err) => map_decode_error(err),
            }
        } else {
            match zi_decode_file(path, true, false) {
                Ok(decoded) => {
                    let (px_ptr, px_len, px_cap) = vec_into_raw_parts(decoded.buffer.bgra_pixels);
                    let meta_bytes = serde_json::to_vec(&decoded.metadata).unwrap_or_default();
                    let (meta_ptr, meta_len, meta_cap) = vec_into_raw_parts(meta_bytes);
                    out_ref.buffer = ZextPixelBuffer {
                        width: decoded.buffer.width,
                        height: decoded.buffer.height,
                        stride: decoded.buffer.stride,
                        pixels_ptr: px_ptr,
                        pixels_len: px_len,
                        pixels_cap: px_cap,
                    };
                    out_ref.metadata_json_ptr = meta_ptr;
                    out_ref.metadata_json_len = meta_len;
                    out_ref.metadata_json_cap = meta_cap;
                    out_ref.decode_latency_ms = decoded.metadata.decode_latency_ms;
                    ZEXT_OK
                }
                Err(err) => map_decode_error(err),
            }
        }
    }))
}

unsafe extern "C" fn zext_decode_bytes(
    _bytes: ZextSlice,
    _ext_hint: ZextSlice,
    _target_max_dim: u32,
    _cancel_token: u64,
    _out: *mut ZextDecodedImage,
) -> i32 {
    ZEXT_ERR_UNSUPPORTED
}

unsafe extern "C" fn zext_free_decoded(img: *mut ZextDecodedImage) {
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
