# Portrait Focus v10.0 — Standalone RAW & Portrait Culling Suite

A fast, standalone Windows desktop & CLI portrait focus triage tool written in **Rust** (`rust_port/`), alongside the original **Python v9.0** reference implementation.

## Highlights (v10.0 Rust Pro Suite)

- **Single Standalone `.exe`:** Zero Python, CUDA, or runtime dependencies required — download `PortraitFocus_v10.exe` from [Releases](../../releases) and double-click to run.
- **Instant Embedded NEF Preview (~30–50 ms):** Extracts the camera-rendered JPEG preview directly from TIFF/NEF IFDs with a 20-item LRU cache and background next-photo prefetch.
- **Turbo Preview & Fast 16-bit RAW Demosaic:**
  - **Turbo Preview (default):** Evaluates focus directly from Nikon/RAW embedded 24MP JPEG previews (~**0.29s / NEF**).
  - **Full 16-bit Fast RAW:** Custom Rayon-parallel edge-directed Bayer demosaic + auto-brightness gain + sRGB LUT (~**0.53s / NEF**).
- **Embedded YuNet Face Detector (`tract-onnx`):** Smart 1-pass detection (with 2×2 tiled fallback for distant faces), synthetic eye-contour scoring, head-pose yaw guard, and analytical blink detection.
- **Unified v9 Focus Decision Engine:** Subject-first 1-to-1 evidence fusion (`KEEP` / `REVIEW` / `BLUR`), native edge-spread width profiling, and **Smart Burst Winner** (`Winner` ★ vs `Duplicate`).
- **Pro Culling UI (`egui`/`eframe`):**
  - **Loupe (`L`)** with automatic **Face Strip 1:1** panel, click-drag manual ROI subject selection, and `Space` 1:1 face zoom.
  - **Gallery (`G`)** 5-column thumbnail grid and **Compare (`C`)** side-by-side burst inspection.
  - **Auto-Calibrate** thresholds from manual session labels + **Undo/Redo (`Ctrl+Z` / `Ctrl+Y`)**.
- **Local Ollama VLM Support:** Auto-discovers installed local models (`127.0.0.1:11434`, e.g., `qwen3-vl:4b-instruct-q4_K_M` or `qwen3-vl:8b-instruct-q4_K_M`) for semantic subject resolution in `Smart Hybrid` and `Deep AI` modes.
- **Safe Non-Destructive Exports:** Original photos remain untouched; export CSV/JSON reports, KEEP-only RAW copies, **KEEP JPEGs** (Full / `2560px` / `1920px`), and XMP sidecars (`Rating` + color labels).

## Quick Start

### Option 1: Download Standalone Windows Binary
1. Grab `PortraitFocus_v10.exe` from the latest **GitHub Release**.
2. Double-click `PortraitFocus_v10.exe` to open the GUI.
3. Choose your photo folder and click **Start scan**.

### Option 2: Build From Source (Rust)
```powershell
cd rust_port
cargo test
cargo build --release
```
The compiled binary will be at `rust_port/target/release/portrait_focus.exe`.

### CLI Usage
```powershell
# Headless folder scan (Turbo mode, 8 workers)
PortraitFocus_v10.exe scan "C:\path\to\photos" --ai-mode fast --workers 8 --turbo

# Export KEEP photos as 2560px JPEGs
PortraitFocus_v10.exe scan "C:\path\to\photos" --ai-mode fast --turbo --export-jpeg --jpeg-max-edge 2560 --dest "C:\Export"

# RAW decode worker benchmark
PortraitFocus_v10.exe benchmark "C:\path\to\photos"
```

## Keyboard Shortcuts (GUI)

| Key | Action |
|---|---|
| `3` / `2` / `1` / `0` | Mark **Keep** / **Review** / **Reject** / **Auto** |
| `↑` `↓` `←` `→` | Navigate photos |
| `Space` | Toggle 1:1 Face Zoom |
| `B` | Jump to next burst group |
| `L` / `G` / `C` | Switch **Loupe** / **Gallery** / **Compare** |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo manual decision |

## Repository Layout

- `rust_port/` — Portrait Focus v10.0 Rust source, embedded `models/yunet.onnx`, and integration tests (`tests/core_tests.rs`).
- `*.py` (`portrait_focus.py`, `focus_engine.py`, `edge_metrics.py`, `local_vision.py`, `pro_features.py`, `quality_policy.py`) — Legacy Python v9.0 reference implementation.
