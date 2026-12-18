# Portrait Focus v11.0 — Standalone RAW & Portrait Culling Suite

A fast, standalone Windows desktop & CLI portrait focus triage suite written in **Rust** (`rust_port/`), compiling into a single zero-dependency executable (`PortraitFocus_v11.exe`).

## Highlights (v11.0 Pro Suite)

- **Single Standalone `.exe`:** Zero Python, CUDA, or external runtime DLLs required — download `PortraitFocus_v11.exe` from [Releases](../../releases) and double-click to run.
- **SIMD JPEG & Image Pipeline (`zune-jpeg` + `fast_image_resize`):**
  - Hardware-dispatched AVX2/SSE JPEG preview decoding for **Turbo RAW Preview** and thumbnails (with automatic safe fallback on edge-case JPEGs).
  - SIMD-accelerated Gallery thumbnailing and **KEEP JPEG** exports (`Full` / `2560px` / `1920px`).
- **Multi-RAW Embedded Preview Extractor:** Clean-room pure-Rust parser supporting fast embedded JPEG previews and EXIF fallback across `.NEF`, `.ARW`, `.CR2`, `.DNG`, `.NRW`, `.RW2`, and Fujifilm `.RAF` (plus Rayon-parallel 16-bit Bayer demosaic fallback).
- **Persistent Session Cache (`v11`) & Auto-Resume:** Keyed by relative file path, file size, `mtime`, and scan settings hash (`scan_cache_v11.jsonl`). Reopening a scanned folder in GUI restores scores, face boxes, burst groups, and manual labels instantaneously; includes **Clear Cache & Rescan** button and CLI `--no-cache` / `--rescan`.
- **Dual-Stage Embedded AI (`tract-onnx`):**
  - **YuNet** (OpenCV Zoo, Apache-2.0) smart 1-pass + 2×2 tiled face detection.
  - Modular **`EyeLandmarkRefiner`** trait with bundled **PFLD-106** (MIT) 106-point eyelid contour refinement & geometric EAR blink scoring.
- **Group Portrait "All-Eyes-Open" Guard:** Evaluates blink status across all primary faces (filtering out distant background faces `< 35%` area); automatically holds blurry/blinking groups in `REVIEW` with `GROUP_BLINK` and highlights offending faces with `! GROUP BLINK` banners in **Face Strip 1:1**.
- **EXIF Telemetry & Blur-Cause Classifier:** Clean EXIF telemetry strip (`Shutter • f/Aperture • ISO • Focal • Camera`) in **Loupe (`L`)** and **Compare (`C`)** views, plus actionable `BlurCause` badges (`OUT_OF_FOCUS`, `MOTION_BLUR`, `BLINK`, `GROUP_BLINK`, `LOW_CONTRAST`).
- **Smarter Perceptual Burst Grouping (`image_hasher`):** Combines gradient dHash, DCT pHash, and capture timestamps so **Smart Burst Winner** (`Winner` ★ vs `Duplicate`) stays accurate even when burst intervals vary.
- **Pro Culling UI (`egui`/`eframe`):**
  - **Loupe (`L`)** with smooth scroll-wheel zoom (`1x–8x`), drag pan, **Focus Peaking (`P`)**, **RGB Histogram & Highlight/Shadow Clipping (`H` / Clipping)**, **Face Strip 1:1**, `Space` 1:1 face zoom, and click-drag manual ROI subject selection.
  - **Gallery (`G`)** bounded-memory 5-column thumbnail grid and **Synchronized Compare (`C`)** with locked zoom/pan and **Sync to Primary Eyes**.
  - **About / Credits** modal documenting all open-source crates, models, and inspirations.
- **Full XMP Interoperability:** Writes Adobe Lightroom / Darktable / Nikon NX Studio compatible sidecars with `xmp:Rating`, `xmp:Label` (`Green` / `Yellow` / `Red`), and `dc:subject` keywords (`PF_KEEP`, `PF_REVIEW`, `PF_BLUR`, `PF_WINNER`, `PF_BLINK`, `PF_GROUP_BLINK`, `PF_MOTION_BLUR`) — backing up (`*.xmp.bak`) and safely merging existing `.xmp` sidecars without wiping user edits.
- **Local Ollama VLM Support:** Optional integration (`127.0.0.1:11434`, e.g. `qwen3-vl:4b-instruct-q4_K_M`) in `Smart Hybrid` and `Deep AI` modes.

## Quick Start

### Option 1: Download Standalone Windows Binary
1. Grab `PortraitFocus_v11.exe` from the latest **GitHub Release**.
2. Double-click `PortraitFocus_v11.exe` to launch the GUI.
3. Choose your photo folder and click **Start scan** (previously scanned folders restore automatically from the v11 session cache).

### Option 2: Build From Source (Rust)
```powershell
cd rust_port
cargo test
cargo build --release
```
The compiled binary is at `rust_port/target/release/portrait_focus.exe`.

### CLI Usage
```powershell
# Headless folder scan (Turbo RAW Preview mode, 8 workers)
PortraitFocus_v11.exe scan "C:\path\to\photos" --ai-mode fast --workers 8 --turbo

# Force a clean rescan ignoring/clearing persistent v11 cache
PortraitFocus_v11.exe scan "C:\path\to\photos" --turbo --rescan

# Export KEEP photos as 2560px JPEGs with merged XMP sidecars
PortraitFocus_v11.exe scan "C:\path\to\photos" --ai-mode fast --turbo --export-jpeg --jpeg-max-edge 2560 --xmp --dest "C:\Export"

# RAW decode worker benchmark
PortraitFocus_v11.exe benchmark "C:\path\to\photos"
```

## Keyboard Shortcuts (GUI)

| Key | Action |
|---|---|
| `3` / `2` / `1` / `0` | Mark **Keep** / **Review** / **Reject** / **Auto** |
| `↑` `↓` `←` `→` | Navigate photos |
| `Space` | Toggle 1:1 Face Zoom |
| `P` | Toggle **Focus Peaking** overlay |
| `H` | Toggle **RGB Histogram** & clipping readouts |
| `B` | Jump to next burst group |
| `L` / `G` / `C` | Switch **Loupe** / **Gallery** / **Compare** |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo manual decision |

## Repository Layout

- `rust_port/` — Portrait Focus v11.0 Rust workspace, embedded `models/yunet.onnx` & `models/pfld_106.onnx`, and integration tests (`tests/core_tests.rs`).
- `legacy_python/` — Archived Python v9.0 reference implementation (`portrait_focus.py`, `focus_engine.py`, etc.).
- `.github/workflows/release.yml` — Automated Windows CI test & release build workflow.
- `LICENSE` & `THIRD_PARTY_LICENSES.md` — MIT License and full dependency/model/inspiration attributions.

## Acknowledgements & Credits

Full crate versions, licenses, and model citations live in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

- **AI Models:** OpenCV Zoo **YuNet** (Apache-2.0) and **PFLD-106** (MIT).
- **Conceptual Inspirations (clean-room Rust implementations; zero GPL code copied):**
  - **Oculante** (MIT) — Smooth `egui` viewport zoom/pan & histogram UX.
  - **Czkawka** (MIT) — Perceptual hashing similarity workflows (`image_hasher`).
  - **Darktable** & **RawTherapee** (GPL, concepts only) — Focus peaking, highlight/shadow clipping indicators, and XMP workflow interoperability.
