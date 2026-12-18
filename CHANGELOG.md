# Changelog

All notable changes to **Portrait Focus** are documented in this file.

## [11.0.0] — 2026-12-18

### Performance & Media Pipeline
- Integrated `zune-jpeg` (`0.5.15`) for AVX2/SSE-accelerated JPEG decoding with safe `image` crate fallback (`decode_jpeg_fast`).
- Integrated `fast_image_resize` (`5.5.0`) for SIMD-accelerated thumbnails, preview downscaling, and Lanczos3 **KEEP JPEG** exports.
- Integrated `image_hasher` (`3.1.1`) for dHash + DCT pHash perceptual burst grouping across varying shutter intervals.
- Extended pure-Rust clean-room embedded preview & EXIF container extraction to Fujifilm `.RAF` and Panasonic `.RW2` alongside `.NEF`, `.NRW`, `.ARW`, `.CR2`, and `.DNG`.

### Engine, Caching & Telemetry
- Added persistent v11 session cache (`scan_cache_v11.jsonl`) keyed by path, size, `mtime`, and scan settings hash (`EVIDENCE_VERSION = 8`), with instant GUI auto-resume on folder reopen, GUI **Clear Cache & Rescan**, and CLI `--rescan`.
- Added `BlurCause` classifier (`OUT_OF_FOCUS`, `MOTION_BLUR`, `BLINK`, `GROUP_BLINK`, `LOW_CONTRAST`), compact EXIF telemetry strip, and `blur_causes` CSV column.
- Extracted modular `EyeLandmarkRefiner` trait implemented for `PfldLandmarker`.
- Enforced group portrait **"All-Eyes-Open"** protection (`GROUP_BLINK` downgrade to `REVIEW` + `< 35%` background face filtering + red alerts in **Face Strip 1:1**).

### Pro Culling UI & Interoperability
- Added Loupe smooth scroll zoom (`1x–8x`), drag pan, **Focus Peaking (`P`)**, **RGB Histogram & Highlight/Shadow Clipping (`H` / Clipping)**, bounded LRU memory caches, **Synchronized Compare (`C`)** with **Sync to Primary Eyes**, and an **About / Credits** modal.
- Upgraded XMP sidecar writer (`write_or_merge_xmp`) with `dc:subject` keywords (`PF_*`), `.xmp.bak` backups, and non-destructive metadata merging.
- Archived legacy Python v9.0 scripts into `legacy_python/`, added root `LICENSE` (MIT) and `THIRD_PARTY_LICENSES.md`, and expanded test suite to 25 tests.

---

## [10.1.0] — 2026-12-17

- Added Stage-2 embedded **PFLD-106** facial landmark refiner for accurate geometric Eye Aspect Ratio (EAR) blink detection and tight small-eye scoring.
- Tuned single-eye, face, and profile focus precision across Nikon `.NEF` portraits.

## [10.0.0] — 2026-12-15

- Full clean-room rewrite in Rust (`rust_port/`) compiling into a standalone Windows `.exe`.
- Added instant TIFF/IFD embedded JPEG preview extraction, Turbo Preview mode, Rayon-parallel 16-bit Bayer RAW demosaic, embedded YuNet (`tract-onnx`), `egui`/`eframe` Loupe/Gallery/Compare UI, Smart Burst Winner grouping, Auto-Calibrate, and local Ollama VLM integration.

## [9.0] — Legacy Python Reference

- Initial Python desktop/CLI implementation preserved in `legacy_python/`.
