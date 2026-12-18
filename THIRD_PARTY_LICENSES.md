# Third-Party Licenses & Attributions — Portrait Focus v11.0

Portrait Focus is licensed under the **MIT License** (see [LICENSE](LICENSE)).
All new crates integrated in **v11.0** (`zune-jpeg`, `fast_image_resize`, `image_hasher`) use strictly permissive licenses (`MIT`, `Apache-2.0`, `Zlib`). No GPL/LGPL/AGPL source code from external photography applications has been copied into this repository.

---

## Bundled AI Models

| Model | License | Source / Attribution |
|---|---|---|
| **YuNet** (`face_detection_yunet_2023mar.onnx`) | **Apache-2.0** | OpenCV Zoo (`opencv/opencv_zoo`) |
| **PFLD-106** (`v2.onnx`, 106-point facial landmarks) | **MIT** | `zhaoyk1986/pfld_106_face_landmarks` |

---

## Rust Crates (`rust_port/Cargo.toml` & `Cargo.lock`)

| Crate | Version | License | Authors | Repository |
|---|---|---|---|---|
| `zune-jpeg` | `0.5.15` | `MIT OR Apache-2.0 OR Zlib` | caleb (`etemesicaleb@gmail.com`) | https://github.com/etemesi254/zune-image/tree/dev/crates/zune-jpeg |
| `fast_image_resize` | `5.5.0` | `MIT OR Apache-2.0` | Kirill Kuzminykh (`cykooz@gmail.com`) | https://github.com/cykooz/fast_image_resize |
| `image_hasher` | `3.1.1` | `MIT OR Apache-2.0` | Rafał Mikrut, Austin Bonander | https://github.com/qarmin/img_hash |
| `kamadak-exif` | `0.5.5` | `BSD-2-Clause` | KAMADA Ken'ichi (`kamada@nanohz.org`) | https://github.com/kamadak/exif-rs |
| `egui` / `eframe` | `0.29.1` | `MIT OR Apache-2.0` | Emil Ernerfeldt (`emil.ernerfeldt@gmail.com`) | https://github.com/emilk/egui |
| `tract-onnx` | `0.23.11` | `MIT OR Apache-2.0` | Mathieu Poumeyrol (`kali@zoy.org`) | https://github.com/sonos/tract |
| `image` | `0.25.10` | `MIT OR Apache-2.0` | The image-rs Developers | https://github.com/image-rs/image |
| `rayon` | `1.12.0` | `MIT OR Apache-2.0` | rayon-rs Contributors | https://github.com/rayon-rs/rayon |
| `serde` / `serde_json` | `1.0.230` / `1.0.157` | `MIT OR Apache-2.0` | Erick Tryzelaar, David Tolnay | https://github.com/serde-rs/serde |
| `clap` | `4.6.10` | `MIT OR Apache-2.0` | clap-rs Contributors | https://github.com/clap-rs/clap |
| `ureq` | `2.12.1` | `MIT OR Apache-2.0` | Martin Algesten, Jacob Hoffman-Andrews | https://github.com/algesten/ureq |
| `rfd` | `0.15.4` | `MIT` | Poly (`marynczak.bartlomiej@gmail.com`) | https://github.com/PolyMeilex/rfd |
| `csv` | `1.4.0` | `Unlicense/MIT` | Andrew Gallant (`jamslam@gmail.com`) | https://github.com/BurntSushi/rust-csv |
| `walkdir` | `2.5.1` | `Unlicense/MIT` | Andrew Gallant (`jamslam@gmail.com`) | https://github.com/BurntSushi/walkdir |
| `chrono` | `0.4.46` | `MIT OR Apache-2.0` | chronotope Contributors | https://github.com/chronotope/chrono |
| `thiserror` | `2.0.21` | `MIT OR Apache-2.0` | David Tolnay (`dtolnay@gmail.com`) | https://github.com/dtolnay/thiserror |
| `base64` | `0.22.1` | `MIT OR Apache-2.0` | Marshall Pierce (`marshall@mpierce.org`) | https://github.com/marshallpierce/rust-base64 |
| `rawloader` *(pre-existing v10)* | `0.37.2` | `LGPL-2.1` | Pedro Côrte-Real (`pedro@pedrocr.net`) | https://github.com/pedrocr/rawloader |
| `imagepipe` *(pre-existing v10)* | `0.5.1` | `LGPL-3.0-only` | Pedro Côrte-Real (`pedro@pedrocr.net`) | https://github.com/pedrocr/imagepipe |

---

## Conceptual Inspirations (Clean-Room Implementations)

The UX workflows and culling capabilities listed below were inspired by leading open-source photography tools and **implemented from scratch in clean-room Rust** inside Portrait Focus — **no GPL/LGPL source code was copied or adapted**:

- **Oculante** (MIT, https://github.com/woelper/oculante) — Smooth `egui` viewport zoom/pan ergonomics, bounded texture LRU handling, and compact RGB histogram / clipping inspection UX.
- **Czkawka** (MIT, https://github.com/qarmin/czkawka) — Perceptual image hashing workflow (via `image_hasher`) combined with capture metadata for resilient near-duplicate burst grouping.
- **Darktable** (GPL-3.0, *concept only*, https://www.darktable.org/) — Clean-room Focus Peaking high-gradient focal-plane highlight overlay (`P`) and interoperable `dc:subject` / `xmp:Label` sidecar tagging concepts.
- **RawTherapee** (GPL-3.0, *concept only*, https://rawtherapee.com/) — Highlight and crushed shadow clipping warning indicators (`H` / Clipping overlay) and RAW embedded preview inspection workflow concepts.
