use std::path::{Path, PathBuf};
use std::process::Command;
use zero_ext_abi::{
    current_target_key, ZextDecodedImage, ZextHostApi, ZextManifest, ZextRegistry, ZextSlice,
    ZEXT_OK,
};

fn locate_or_build_wic_plugin() -> Option<PathBuf> {
    if !cfg!(target_os = "windows") {
        return None;
    }
    let exe = std::env::current_exe().expect("current_exe");
    let target_dir = exe
        .ancestors()
        .find(|p| matches!(p.file_name().and_then(|n| n.to_str()), Some("debug" | "release")))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            exe.parent()
                .and_then(|p| p.parent())
                .expect("target debug/release dir")
                .to_path_buf()
        });
    let candidate = target_dir.join("zext_codec_wic.dll");
    if !candidate.is_file() {
        let mut cmd = Command::new(env!("CARGO"));
        cmd.args(["build", "-p", "zero-ext-wic"]);
        if target_dir.ends_with("release") {
            cmd.arg("--release");
        }
        let status = cmd.status().expect("cargo build zero-ext-wic");
        assert!(status.success(), "cargo build -p zero-ext-wic failed");
    }
    assert!(candidate.is_file(), "plugin missing at {}", candidate.display());
    Some(candidate)
}

fn write_minimal_red_png(path: &Path) {
    // 4x2 pure red (255, 0, 0, 255) uncompressed zlib PNG
    let mut png = Vec::new();
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let mut crc: u32 = 0xffff_ffff;
        for &b in tag.iter().chain(data.iter()) {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320 & (0u32.wrapping_sub(crc & 1)));
            }
        }
        out.extend_from_slice(&(!crc).to_be_bytes());
    }

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&4u32.to_be_bytes());
    ihdr.extend_from_slice(&2u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_chunk(&mut png, b"IHDR", &ihdr);

    let mut raw = Vec::new();
    for _row in 0..2 {
        raw.push(0); // filter None
        for _col in 0..4 {
            raw.extend_from_slice(&[255, 0, 0, 255]);
        }
    }
    let mut zlib = vec![0x78, 0x01, 0x01];
    let len = raw.len() as u16;
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw);
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in &raw {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    std::fs::write(path, png).expect("write test png");
}

#[test]
fn wic_plugin_loads_via_zext_decodes_bgra_and_scales_thumbnail() {
    let Some(built_lib) = locate_or_build_wic_plugin() else {
        return;
    };
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let temp_root = std::env::temp_dir().join(format!("zext_wic_e2e_{nanos}"));
    let ext_root = temp_root.join("extensions");
    let pkg_dir = ext_root.join("zext.codec.wic");

    let manifest_raw = include_str!("../manifest.json");
    let manifest: ZextManifest = ZextManifest::parse_str(manifest_raw).expect("valid manifest");
    let rel_target = manifest
        .targets
        .get(current_target_key())
        .expect("windows target declared");
    let staged_lib = pkg_dir.join(rel_target);
    std::fs::create_dir_all(staged_lib.parent().expect("bin parent")).expect("mkdir bin");
    std::fs::write(pkg_dir.join("manifest.json"), manifest_raw).expect("write manifest");
    std::fs::copy(&built_lib, &staged_lib).expect("copy built dll");

    // Save valid PNG bytes under `.avif` extension so registry routes through WIC,
    // which detects container bytes natively via WIC magic sniffing.
    let img_path = temp_root.join("sample_wic_probe.jxr");
    write_minimal_red_png(&img_path);

    let mut reg = ZextRegistry::discover(&ext_root);
    assert!(!reg.is_loaded("zext.codec.wic"));
    let loaded = reg
        .get_or_load_by_extension(".jxr", &ZextHostApi::empty())
        .expect("registered")
        .expect("load wic dll");
    let vt = loaded.as_image_codec().expect("image codec vtable");

    let path_str = img_path.to_str().expect("utf8 path");
    let mut full = ZextDecodedImage::default();
    let rc = unsafe { (vt.decode_file)(ZextSlice::from_bytes(path_str.as_bytes()), 0, 0, &mut full) };
    assert_eq!(rc, ZEXT_OK);
    assert_eq!((full.buffer.width, full.buffer.height), (4, 2));
    let px = unsafe { std::slice::from_raw_parts(full.buffer.pixels_ptr, full.buffer.pixels_len) };
    assert_eq!(&px[0..4], &[0, 0, 255, 255]); // Pure red RGBA -> BGRA [0,0,255,255]
    unsafe { (vt.free_decoded)(&mut full) };

    let mut thumb = ZextDecodedImage::default();
    let rc_t =
        unsafe { (vt.decode_file)(ZextSlice::from_bytes(path_str.as_bytes()), 2, 0, &mut thumb) };
    assert_eq!(rc_t, ZEXT_OK);
    assert_eq!((thumb.buffer.width, thumb.buffer.height), (2, 1));
    unsafe { (vt.free_decoded)(&mut thumb) };

    assert!(reg.is_loaded("zext.codec.wic"));
    drop(reg);
    let _ = std::fs::remove_dir_all(&temp_root);
}
