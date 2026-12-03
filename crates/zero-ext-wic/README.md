# `zero-ext-wic` (`zext.codec.wic`)

Ultra-lightweight **ZEXT v1** Windows Imaging Component (`WIC`) codec plugin (`cdylib`) enabling `.heic`, `.heif`, `.avif`, `.jxr`, `.wdp`, and `.hdp` decoding through Windows OS/Store codecs without bundling heavy C/C++ decoders into core apps.

> **Prerequisite for HEIC/AVIF on Windows**: Install Microsoft's *HEIF Image Extensions* / *AV1 Video Extension* from the Microsoft Store if not already present on the machine.

## Building

```powershell
cargo build --profile zext-release -p zero-ext-wic
```

Outputs `target/zext-release/zext_codec_wic.dll`. Place alongside `manifest.json` inside `extensions/zext.codec.wic/bin/win-x64/`.
