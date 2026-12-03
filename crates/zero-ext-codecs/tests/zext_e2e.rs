use std::path::PathBuf;
use std::process::Command;
use zero_ext_abi::{
    current_target_key, ZextDecodedImage, ZextHostApi, ZextRegistry, ZextSlice, ZEXT_OK,
};

fn locate_or_build_plugin() -> PathBuf {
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

    let file_name = if cfg!(target_os = "windows") {
        "zext_codec_pro.dll"
    } else if cfg!(target_os = "macos") {
        "libzext_codec_pro.dylib"
    } else {
        "libzext_codec_pro.so"
    };

    let candidate = target_dir.join(file_name);
    if !candidate.is_file() {
        let mut cmd = Command::new(env!("CARGO"));
        cmd.args(["build", "-p", "zero-ext-codecs"]);
        if target_dir.ends_with("release") {
            cmd.arg("--release");
        }
        let status = cmd.status().expect("cargo build zero-ext-codecs");
        assert!(status.success(), "cargo build -p zero-ext-codecs failed");
    }
    assert!(candidate.is_file(), "plugin missing at {}", candidate.display());
    candidate
}

#[test]
fn zext_pro_codec_discovers_lazy_loads_and_decodes_svg_full_and_thumb() {
    let built_lib = locate_or_build_plugin();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let temp_root = std::env::temp_dir().join(format!("zext_e2e_{nanos}"));
    let ext_root = temp_root.join("extensions");
    let pkg_dir = ext_root.join("zext.codec.pro");

    let manifest_raw = include_str!("../manifest.json");
    let parsed: zero_ext_abi::ZextManifest =
        zero_ext_abi::ZextManifest::parse_str(manifest_raw).expect("valid manifest");
    let rel_target = parsed
        .targets
        .get(current_target_key())
        .expect("current OS target declared in manifest.json");
    let staged_lib = pkg_dir.join(rel_target);
    std::fs::create_dir_all(staged_lib.parent().expect("bin parent")).expect("mkdir bin");
    std::fs::write(pkg_dir.join("manifest.json"), manifest_raw).expect("write manifest");
    std::fs::copy(&built_lib, &staged_lib).expect("copy built cdylib");

    let svg_path = temp_root.join("sample.svg");
    std::fs::write(
        &svg_path,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="32"><rect width="64" height="32" fill="#00ff00"/></svg>"##,
    )
    .expect("write sample svg");

    let mut registry = ZextRegistry::discover(&ext_root);
    assert_eq!(registry.loaded_count(), 0);
    assert!(registry.supports_extension(".svg"));
    assert!(registry.supports_extension(".CR2"));

    let host = ZextHostApi::empty();
    let loaded = registry
        .get_or_load_by_extension(".svg", &host)
        .expect("extension registered")
        .expect("lazy cdylib load");
    let vt = loaded.as_image_codec().expect("image codec vtable");

    // 1. Full decode
    let path_str = svg_path.to_str().expect("utf8 path");
    let mut full = ZextDecodedImage::default();
    let rc = unsafe { (vt.decode_file)(ZextSlice::from_bytes(path_str.as_bytes()), 0, 0, &mut full) };
    assert_eq!(rc, ZEXT_OK);
    assert!(full.buffer.width >= 512);
    assert_eq!(full.buffer.width, full.buffer.height * 2);
    let px = unsafe {
        std::slice::from_raw_parts(full.buffer.pixels_ptr, full.buffer.pixels_len)
    };
    assert_eq!(&px[0..4], &[0, 255, 0, 255]);
    assert!(full.metadata_json_len > 10);
    unsafe { (vt.free_decoded)(&mut full) };
    assert!(full.buffer.pixels_ptr.is_null());

    // 2. Thumbnail decode (128px)
    let mut thumb = ZextDecodedImage::default();
    let rc_thumb =
        unsafe { (vt.decode_file)(ZextSlice::from_bytes(path_str.as_bytes()), 128, 0, &mut thumb) };
    assert_eq!(rc_thumb, ZEXT_OK);
    assert_eq!((thumb.buffer.width, thumb.buffer.height), (128, 64));
    unsafe { (vt.free_decoded)(&mut thumb) };
    assert_eq!(registry.loaded_count(), 1);

    drop(registry);
    let _ = std::fs::remove_dir_all(&temp_root);
}
