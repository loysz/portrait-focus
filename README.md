# Portrait Focus v11.0 — Standalone RAW & Portrait Culling Suite

[![Latest Release](https://img.shields.io/github/v/release/loysz/portrait-focus?style=flat-square&logo=github)](https://github.com/loysz/portrait-focus/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)
[![Platform: Windows x64](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?style=flat-square&logo=windows)](https://github.com/loysz/portrait-focus/releases/latest)
[![Rust 2021](https://img.shields.io/badge/Rust-2021%20Edition-orange?style=flat-square&logo=rust)](rust_port/Cargo.toml)
[![Tests](https://img.shields.io/badge/Tests-25%20passing-brightgreen?style=flat-square)](rust_port/tests/core_tests.rs)

A fast, standalone Windows desktop & CLI RAW portrait focus culling suite written in **Rust** (`rust_port/`), compiled into a single zero-dependency executable (**`PortraitFocus_v11.exe`**, ~35 MB) with embedded ONNX AI models.

> **Download Latest Release:** Grab [**PortraitFocus_v11.exe**](https://github.com/loysz/portrait-focus/releases/latest) (plus SHA256 checksum) — no Python, CUDA, or external DLLs required. Just double-click and cull.

---

## Highlights (v11.0 Pro Suite)

- **Single Standalone `.exe`:** Everything — GUI, CLI, SIMD decoders, focus engine, and neural networks — lives inside one portable Windows binary.
- **SIMD JPEG & Image Pipeline (`zune-jpeg` + `fast_image_resize`):**
  - Hardware-dispatched AVX2/SSE JPEG preview decoding in **Turbo RAW Preview** and thumbnails (with safe `image` crate fallback on edge-case JPEGs).
  - SIMD-accelerated Gallery thumbnails and Lanczos3 **KEEP JPEG** exports (`Full` / `2560px` / `1920px`).
- **Multi-RAW Embedded Preview Extractor:** Clean-room pure-Rust parser supporting fast embedded JPEG previews and EXIF fallback across `.NEF`, `.NRW`, `.ARW`, `.CR2`, `.DNG`, `.RW2`, and Fujifilm `.RAF` — plus a custom Rayon-parallel 16-bit Bayer demosaic fallback.
- **Persistent v11 Session Cache & Auto-Resume:** Atomic `scan_cache_v11.jsonl` keyed by relative file path, file size, `mtime`, and scan settings hash. Reopening a folder in GUI instantly restores scores, boxes, burst groups, and manual decisions (`Clear Cache & Rescan` button in GUI; `--no-cache` / `--rescan` in CLI).
- **Dual-Stage Embedded AI (`tract-onnx`):**
  - **YuNet** (OpenCV Zoo, Apache-2.0) smart 1-pass + 2×2 tiled distant-face detector.
  - Modular **`EyeLandmarkRefiner`** trait with embedded **PFLD-106** (MIT) 106-point eyelid contour refinement & geometric EAR blink scoring.
- **Group Portrait "All-Eyes-Open" Guard:** Evaluates blink status across all primary subjects (filtering out distant background faces `< 35%` area); automatically holds groups with closed eyes in `REVIEW` with `GROUP_BLINK` and highlights affected faces with `! GROUP BLINK` alerts in **Face Strip 1:1**.
- **EXIF Telemetry & Blur-Cause Classifier:** Clean EXIF telemetry strip (`Shutter • f/Aperture • ISO • Focal • Camera`) in **Loupe (`L`)** and **Compare (`C`)** views, paired with actionable `BlurCause` badges (`OUT_OF_FOCUS`, `MOTION_BLUR`, `BLINK`, `GROUP_BLINK`, `LOW_CONTRAST`).
- **Perceptual Burst Grouping (`image_hasher`):** Combines gradient dHash, DCT pHash, and capture timestamps for resilient **Smart Burst Winner** (`Winner` ★ vs `Duplicate`) detection even across variable shot intervals.
- **Pro Culling UI (`egui`/`eframe`):**
  - **Loupe (`L`)** with smooth scroll-wheel zoom (`1x–8x`), drag pan, **Focus Peaking (`P`)**, **RGB Histogram & Highlight/Shadow Clipping (`H` / Clipping)**, **Face Strip 1:1**, `Space` 1:1 face zoom, and click-drag manual ROI selection.
  - **Gallery (`G`)** bounded-memory 5-column thumbnail grid and **Synchronized Compare (`C`)** with locked zoom/pan and **Sync to Primary Eyes**.
  - **Auto-Calibrate** thresholds from manual labels, **Undo/Redo (`Ctrl+Z` / `Ctrl+Y`)**, and an **About / Credits** modal.
- **Local Ollama VLM Integration (Optional):** Auto-discovers installed local vision models (`127.0.0.1:11434`, e.g. `qwen3-vl:4b-instruct-q4_K_M`) for semantic subject verification in `Smart Hybrid` and `Deep AI` modes.

---

## Supported Formats

| Format Category | Extensions | Preview & Scan Support |
|---|---|---|
| **Nikon RAW** | `.NEF`, `.NRW` | Instant embedded JPEG preview + 16-bit Bayer fallback |
| **Fujifilm RAW** | `.RAF` | Clean-room embedded JPEG preview + EXIF fallback + RAW fallback |
| **Sony / Canon / Leica / DNG** | `.ARW`, `.CR2`, `.DNG`, `.RW2`, `.CR3` | TIFF/IFD/RW2 embedded JPEG preview + 16-bit fallback |
| **Standard Raster** | `.JPG`, `.JPEG`, `.PNG`, `.TIF`, `.TIFF`, `.WEBP`, `.BMP` | `zune-jpeg` SIMD JPEG decode + EXIF orientation |

---

## Benchmark Snapshot (50 Nikon `.NEF` RAW Files)

Measured on Ryzen 9 5950X with `PortraitFocus_v11.exe scan samples --ai-mode fast --workers 8 --turbo --no-cache`:

| Metric | Result |
|---|---|
| **Total Wall Time (50 RAWs)** | **10.06s** (~**0.20 s / NEF**) |
| **Binary Footprint** | **34.91 MB** standalone `.exe` (Windows system DLLs only) |
| **Automated Test Suite** | **25 / 25** passing (`cargo test`), **0** Clippy warnings |

---

## Quick Start

### Option 1: Standalone Windows Binary (Recommended)
1. Download [**PortraitFocus_v11.exe**](https://github.com/loysz/portrait-focus/releases/latest).
2. Double-click `PortraitFocus_v11.exe` to open the desktop UI.
3. Click **Browse** to select your photo folder, then click **Start scan** (reopening an already-scanned folder auto-resumes from the v11 session cache).

### Option 2: Build From Source
```powershell
cd rust_port
cargo test
cargo build --release
```
The compiled executable is written to `rust_port/target/release/portrait_focus.exe`.

### CLI Usage
```powershell
# Headless folder scan (Turbo RAW Preview mode, 8 workers)
PortraitFocus_v11.exe scan "C:\path\to\photos" --ai-mode fast --workers 8 --turbo

# Force a clean rescan ignoring/clearing persistent v11 cache
PortraitFocus_v11.exe scan "C:\path\to\photos" --turbo --rescan

# Export KEEP photos as 2560px JPEGs with safely merged XMP sidecars
PortraitFocus_v11.exe scan "C:\path\to\photos" --ai-mode fast --turbo --export-jpeg --jpeg-max-edge 2560 --xmp --dest "C:\Export"

# RAW decode worker scaling benchmark
PortraitFocus_v11.exe benchmark "C:\path\to\photos"
```

---

## Keyboard Shortcuts (GUI)

| Key | Action |
|---|---|
| `3` / `2` / `1` / `0` | Mark **Keep** / **Review** / **Reject** / **Auto** |
| `↑` `↓` `←` `→` | Navigate photos |
| `Space` | Toggle 1:1 Face Zoom |
| `P` | Toggle **Focus Peaking** overlay |
| `H` | Toggle **RGB Histogram** & highlight/shadow clipping readouts |
| `B` | Jump to next burst group |
| `L` / `G` / `C` | Switch **Loupe** / **Gallery** / **Compare** |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo manual decision |

---

## XMP Sidecar Interoperability

When `--xmp` (or the **Write XMP sidecars** toggle) is enabled during RAW exports, Portrait Focus writes metadata compatible with **Adobe Lightroom**, **Darktable**, and **Nikon NX Studio**:

- **`xmp:Rating` & `xmp:Label`:** `5` / `Green` (Keep), `0` / `Yellow` (Review), `-1` / `Red` (Reject).
- **`dc:subject` Keywords:** `PF_KEEP`, `PF_REVIEW`, `PF_BLUR`, `PF_WINNER`, `PF_BLINK`, `PF_GROUP_BLINK`, `PF_MOTION_BLUR`.
- **Non-Destructive Merge:** Existing `.xmp` sidecars are backed up as `*.xmp.bak` first; user keywords and existing Develop settings are preserved while stale `PF_*` tags are updated atomically.

---

## Repository Layout

- `rust_port/` — Portrait Focus v11.0 Rust workspace, embedded `models/yunet.onnx` & `models/pfld_106.onnx`, and test suite ([core_tests.rs](rust_port/tests/core_tests.rs)).
- `legacy_python/` — Archived Python v9.0 reference implementation.
- [CHANGELOG.md](CHANGELOG.md) — Release history from v9.0 to v11.0.
- [LICENSE](LICENSE) & [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) — MIT License and complete dependency/model/inspiration attributions.

---

## Acknowledgements & Credits

Detailed crate versions, licenses, and model notices are listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

- **Embedded AI Models:** OpenCV Zoo **YuNet** (Apache-2.0) and **PFLD-106** (MIT).
- **Conceptual Inspirations (clean-room Rust implementations; zero GPL code copied):**
  - **Oculante** (MIT) — Smooth `egui` viewport zoom/pan & histogram ergonomics.
  - **Czkawka** (MIT) — Perceptual hashing similarity workflows (`image_hasher`).
  - **Darktable** & **RawTherapee** (GPL, concepts only) — Focus peaking, highlight/shadow clipping overlays, and XMP workflow interoperability.
