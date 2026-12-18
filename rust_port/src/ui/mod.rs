//! Portrait Focus v10.0 — Pro Culling Desktop UI (egui/eframe).
//! Features: Instant embedded-JPEG preview + LRU cache + background prefetch,
//! automatic Face Strip 1:1 panel, Gallery grid, Side-by-Side Burst Compare,
//! click-drag ROI manual subject, Undo/Redo, Auto-Calibrate, Ollama model selector,
//! and KEEP JPEG/RAW exports.

use crate::detector::reclassify;
use crate::export::{write_results, ExportCopyMode};
use crate::image_io::{read_native, read_preview_rgb, resized_rgb, thumbnail};
use crate::learning::{auto_calibrate, photo_key, Learning};
use crate::metrics::pixel::{
    apply_clipping_overlay, apply_focus_peaking, compute_rgb_histogram, focus_overlay,
    region_measure, RgbHistogram,
};
use crate::pipeline::{
    clear_cache, compute_settings_hash, file_key, group_bursts, restore_session_from_cache,
    run_scan, save_cache, ScanCache, ScanConfig, ScanEvent,
};
use crate::types::{AiMode, Box2D, EvalMode, PhotoResult, Status, DEFAULT_HIGH, DEFAULT_LOW};
use crate::vision::{list_installed_models, MODEL as DEFAULT_VLM_MODEL};
use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, Stroke, TextureHandle, Vec2};
use image::RgbImage;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilterKind {
    All,
    Keep,
    Reject,
    Review,
    Error,
    Best,
    BurstWinner,
    BurstDuplicate,
    MissedFocus,
    Motion,
    ClosedEyes,
    Personal,
}

impl FilterKind {
    fn label(&self) -> &'static str {
        match self {
            FilterKind::All => "ALL",
            FilterKind::Keep => "KEEP",
            FilterKind::Reject => "REJECT",
            FilterKind::Review => "REVIEW",
            FilterKind::Error => "ERROR",
            FilterKind::Best => "BEST",
            FilterKind::BurstWinner => "BURST WINNER",
            FilterKind::BurstDuplicate => "BURST DUPLICATE",
            FilterKind::MissedFocus => "MISSED FOCUS",
            FilterKind::Motion => "MOTION",
            FilterKind::ClosedEyes => "CLOSED EYES",
            FilterKind::Personal => "PERSONAL",
        }
    }

    fn all() -> [FilterKind; 12] {
        [
            FilterKind::All,
            FilterKind::Keep,
            FilterKind::Reject,
            FilterKind::Review,
            FilterKind::Error,
            FilterKind::Best,
            FilterKind::BurstWinner,
            FilterKind::BurstDuplicate,
            FilterKind::MissedFocus,
            FilterKind::Motion,
            FilterKind::ClosedEyes,
            FilterKind::Personal,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewTab {
    Loupe,
    Gallery,
    Compare,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreviewMode {
    FullPhoto,
    DetailMap,
}

struct FaceCropInfo {
    label: String,
    texture: TextureHandle,
    best_eye: Option<f64>,
    blink_closed: bool,
    is_group_blink: bool,
    sharp_ok: bool,
}

struct CachedPreview {
    idx: usize,
    mode: PreviewMode,
    base_rgb: RgbImage,
    histogram: RgbHistogram,
    texture: TextureHandle,
    overlay_key: (bool, bool),
    overlay_tex: Option<TextureHandle>,
    orig_w: u32,
    orig_h: u32,
    face_crops: Vec<FaceCropInfo>,
}

struct CompareSlotTex {
    idx: usize,
    texture: TextureHandle,
    orig_w: u32,
    orig_h: u32,
}

struct RawFaceCrop {
    label: String,
    image: ColorImage,
    best_eye: Option<f64>,
    blink_closed: bool,
    is_group_blink: bool,
    sharp_ok: bool,
}

enum BgMessage {
    Setup {
        total: usize,
        device: String,
        warning: String,
    },
    AiWork {
        file: String,
    },
    Progress {
        done: usize,
        total: usize,
        result: Box<PhotoResult>,
    },
    Done {
        cache: ScanCache,
        perf: serde_json::Value,
        wall: f64,
        warning: String,
    },
    Error(String),
    PreviewReady {
        gen_id: u64,
        idx: usize,
        mode: PreviewMode,
        base_rgb: RgbImage,
        histogram: Box<RgbHistogram>,
        image: ColorImage,
        orig_w: u32,
        orig_h: u32,
        face_crops: Vec<RawFaceCrop>,
    },
    PreviewError {
        gen_id: u64,
        idx: usize,
        err: String,
    },
    GalleryThumb {
        idx: usize,
        image: ColorImage,
    },
    CompareReady {
        slot: usize,
        idx: usize,
        orig_w: u32,
        orig_h: u32,
        image: ColorImage,
    },
    RoiMeasured {
        idx: usize,
        measurement: crate::types::RegionMeasurement,
    },
    OllamaModels {
        online: bool,
        models: Vec<String>,
    },
}

pub struct PortraitFocusApp {
    folder: String,
    root: Option<PathBuf>,
    ai_mode: AiMode,
    turbo_preview: bool,
    vlm_model: String,
    ollama_models: Vec<String>,
    ollama_online: Option<bool>,
    scan_limit: Option<usize>,
    low: f64,
    high: f64,
    workers: usize,
    recursive: bool,
    reuse_cache: bool,
    adaptive: bool,
    blink_review: bool,
    blink_reject: bool,
    xmp: bool,
    jpeg_max_edge: u32,
    dark: bool,

    view_tab: ViewTab,
    results: Vec<PhotoResult>,
    cache: Option<ScanCache>,
    learning: Learning,
    selected_idx: Option<usize>,
    filter: FilterKind,
    preview_mode: PreviewMode,
    face_zoom_1to1: bool,
    loupe_zoom: f32,
    loupe_pan: Vec2,
    show_focus_peaking: bool,
    show_histogram: bool,
    show_clipping: bool,

    // Undo / Redo for manual decisions
    undo_stack: Vec<(usize, Option<Status>)>,
    redo_stack: Vec<(usize, Option<Status>)>,

    // Preview LRU cache + cancellation
    preview_gen: Arc<AtomicU64>,
    preview_lru: VecDeque<CachedPreview>,
    active_preview_idx: Option<usize>,
    preview_loading: Option<(usize, PreviewMode)>,
    preview_err: Option<String>,
    roi_drag_start: Option<Pos2>,

    // Gallery & Compare caches
    gallery_thumbs: HashMap<usize, TextureHandle>,
    gallery_requested: HashMap<usize, bool>,
    gallery_page: usize,
    compare_left: usize,
    compare_right: usize,
    compare_sync_eyes: bool,
    compare_zoom: f32,
    compare_pan: Vec2,
    compare_tex: [Option<CompareSlotTex>; 2],
    compare_pending: [Option<usize>; 2],

    busy: bool,
    progress_done: usize,
    progress_total: usize,
    status_msg: String,
    device_label: String,
    output_dir: Option<PathBuf>,
    scan_performance: Option<serde_json::Value>,

    cancel_flag: Arc<AtomicBool>,
    rx: Option<Receiver<BgMessage>>,
    aux_tx: mpsc::Sender<BgMessage>,
    aux_rx: Receiver<BgMessage>,
    show_advanced: bool,
    show_about: bool,
}

impl Default for PortraitFocusApp {
    fn default() -> Self {
        let app_data = std::env::var("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("."))
            .join("PortraitFocus");
        let (aux_tx, aux_rx) = mpsc::channel();
        let app = Self {
            folder: String::new(),
            root: None,
            ai_mode: AiMode::SmartHybrid,
            turbo_preview: true,
            vlm_model: DEFAULT_VLM_MODEL.to_string(),
            ollama_models: vec![DEFAULT_VLM_MODEL.to_string()],
            ollama_online: None,
            scan_limit: None,
            low: DEFAULT_LOW,
            high: DEFAULT_HIGH,
            workers: 8,
            recursive: true,
            reuse_cache: true,
            adaptive: true,
            blink_review: true,
            blink_reject: false,
            xmp: false,
            jpeg_max_edge: 2560,
            dark: true,

            view_tab: ViewTab::Loupe,
            results: Vec::new(),
            cache: None,
            learning: Learning::load(app_data.join("learning.json")),
            selected_idx: None,
            filter: FilterKind::All,
            preview_mode: PreviewMode::FullPhoto,
            face_zoom_1to1: false,
            loupe_zoom: 1.0,
            loupe_pan: Vec2::ZERO,
            show_focus_peaking: false,
            show_histogram: false,
            show_clipping: false,

            undo_stack: Vec::new(),
            redo_stack: Vec::new(),

            preview_gen: Arc::new(AtomicU64::new(0)),
            preview_lru: VecDeque::with_capacity(16),
            active_preview_idx: None,
            preview_loading: None,
            preview_err: None,
            roi_drag_start: None,

            gallery_thumbs: HashMap::new(),
            gallery_requested: HashMap::new(),
            gallery_page: 0,
            compare_left: 0,
            compare_right: 1,
            compare_sync_eyes: true,
            compare_zoom: 1.0,
            compare_pan: Vec2::ZERO,
            compare_tex: [None, None],
            compare_pending: [None, None],

            busy: false,
            progress_done: 0,
            progress_total: 0,
            status_msg: "Select a folder of photos or RAW files. Original files are read-only."
                .to_string(),
            device_label: String::new(),
            output_dir: None,
            scan_performance: None,

            cancel_flag: Arc::new(AtomicBool::new(false)),
            rx: None,
            aux_tx,
            aux_rx,
            show_advanced: false,
            show_about: false,
        };
        app.refresh_ollama_models();
        app
    }
}

impl PortraitFocusApp {
    pub fn run() -> eframe::Result<()> {
        let options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_inner_size([1520.0, 920.0])
                .with_min_inner_size([960.0, 640.0])
                .with_title("Portrait Focus v11.0 | Pro Culling Suite"),
            ..Default::default()
        };
        eframe::run_native(
            "Portrait Focus v11.0",
            options,
            Box::new(|_cc| Ok(Box::new(Self::default()))),
        )
    }

    fn refresh_ollama_models(&self) {
        let tx = self.aux_tx.clone();
        std::thread::spawn(move || {
            match list_installed_models() {
                Ok(models) => {
                    let _ = tx.send(BgMessage::OllamaModels {
                        online: true,
                        models,
                    });
                }
                Err(_) => {
                    let _ = tx.send(BgMessage::OllamaModels {
                        online: false,
                        models: Vec::new(),
                    });
                }
            }
        });
    }

    fn current_settings_hash(&self) -> u64 {
        compute_settings_hash(self.ai_mode, self.turbo_preview, &self.vlm_model, false)
    }

    fn try_restore_session(&mut self) {
        if self.busy || !self.reuse_cache {
            return;
        }
        let path_str = self.folder.trim().trim_matches('"');
        let root = PathBuf::from(path_str);
        if path_str.is_empty() || !root.is_dir() {
            return;
        }
        let sh = self.current_settings_hash();
        if let Some((restored, cache, total)) = restore_session_from_cache(
            &root,
            self.recursive,
            sh,
            self.low,
            self.high,
            self.adaptive,
            self.blink_review,
            self.blink_reject,
        ) {
            let count = restored.len();
            self.root = Some(root);
            self.results = restored;
            self.cache = Some(cache);
            self.selected_idx = Some(0);
            self.loupe_zoom = 1.0;
            self.loupe_pan = Vec2::ZERO;
            self.preview_lru.clear();
            self.preview_loading = None;
            self.gallery_thumbs.clear();
            self.gallery_requested.clear();
            self.gallery_page = 0;
            self.compare_tex = [None, None];
            self.compare_pending = [None, None];
            self.undo_stack.clear();
            self.redo_stack.clear();
            self.status_msg = format!(
                "Restored {count}/{total} photos instantly from v11 session cache (manual decisions preserved)."
            );
        }
    }

    fn clear_cache_and_rescan(&mut self) {
        if self.busy {
            return;
        }
        let path_str = self.folder.trim().trim_matches('"');
        let root = PathBuf::from(path_str);
        if path_str.is_empty() || !root.is_dir() {
            self.status_msg = "Choose a valid photo folder first.".to_string();
            return;
        }
        let _ = clear_cache(&root);
        self.cache = None;
        self.start_scan();
    }

    fn matches_filter(&self, r: &PhotoResult) -> bool {
        match self.filter {
            FilterKind::All => true,
            FilterKind::Keep => r.final_status() == Status::Sharp,
            FilterKind::Reject => r.final_status() == Status::Blur,
            FilterKind::Review => r.final_status() == Status::Review,
            FilterKind::Error => r.final_status() == Status::Error,
            FilterKind::Best => !r.best.is_empty(),
            FilterKind::BurstWinner => r.burst_role == "Winner",
            FilterKind::BurstDuplicate => r.burst_role == "Duplicate",
            FilterKind::MissedFocus => r
                .flags
                .iter()
                .any(|f| f.to_ascii_lowercase().contains("missed focus")),
            FilterKind::Motion => r
                .flags
                .iter()
                .any(|f| f.to_ascii_lowercase().contains("motion")),
            FilterKind::ClosedEyes => r
                .flags
                .iter()
                .any(|f| {
                    let lo = f.to_ascii_lowercase();
                    lo.contains("both eyes closed") || lo.contains("group_blink")
                }),
            FilterKind::Personal => r.learned.is_some(),
        }
    }

    fn start_scan(&mut self) {
        if self.busy {
            return;
        }
        let path_str = self.folder.trim().trim_matches('"');
        let root = PathBuf::from(path_str);
        if path_str.is_empty() || !root.is_dir() {
            self.status_msg = "Choose a valid photo folder first.".to_string();
            return;
        }
        if !(0.0 <= self.low && self.low < self.high && self.high < 1e5) {
            self.status_msg = "Use thresholds 0 <= blur < sharp.".to_string();
            return;
        }

        self.root = Some(root.clone());
        self.results.clear();
        self.selected_idx = None;
        self.loupe_zoom = 1.0;
        self.loupe_pan = Vec2::ZERO;
        self.preview_lru.clear();
        self.preview_loading = None;
        self.gallery_thumbs.clear();
        self.gallery_requested.clear();
        self.gallery_page = 0;
        self.compare_tex = [None, None];
        self.compare_pending = [None, None];
        self.undo_stack.clear();
        self.redo_stack.clear();

        self.busy = true;
        self.progress_done = 0;
        self.progress_total = 0;
        self.status_msg = "Starting v11 streaming scan…".to_string();
        self.cancel_flag.store(false, Ordering::Relaxed);

        let cfg = ScanConfig {
            root,
            recursive: self.recursive,
            gpu: false,
            low: self.low,
            high: self.high,
            workers: self.workers,
            ai_mode: self.ai_mode,
            scan_limit: self.scan_limit,
            reuse_cache: self.reuse_cache,
            adaptive: self.adaptive,
            blink_review: self.blink_review,
            blink_reject: self.blink_reject,
            learning_apply: false,
            turbo_preview: self.turbo_preview,
            vlm_model: self.vlm_model.clone(),
        };
        let cancel = Arc::clone(&self.cancel_flag);
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let mut learning = self.learning.clone();

        std::thread::spawn(move || {
            let det = crate::detector::default_detector();
            let mut cb = |ev: ScanEvent| match ev {
                ScanEvent::Setup {
                    total,
                    device,
                    warning,
                } => {
                    let _ = tx.send(BgMessage::Setup {
                        total,
                        device,
                        warning,
                    });
                }
                ScanEvent::AiWork { file } => {
                    let _ = tx.send(BgMessage::AiWork { file });
                }
                ScanEvent::Progress {
                    done,
                    total,
                    result,
                } => {
                    let _ = tx.send(BgMessage::Progress {
                        done,
                        total,
                        result,
                    });
                }
            };
            match run_scan(&cfg, det.as_ref(), &mut learning, Some(&cancel), Some(&mut cb)) {
                Ok(out) => {
                    let _ = tx.send(BgMessage::Done {
                        cache: out.cache,
                        perf: out.performance,
                        wall: out.wall_seconds,
                        warning: out.warning,
                    });
                }
                Err(e) => {
                    let _ = tx.send(BgMessage::Error(e));
                }
            }
        });
    }

    fn find_cached_preview(&self, idx: usize, mode: PreviewMode) -> Option<&CachedPreview> {
        self.preview_lru
            .iter()
            .find(|p| p.idx == idx && p.mode == mode)
    }

    fn request_preview(&mut self, idx: usize) {
        let Some(root) = self.root.clone() else {
            return;
        };
        let Some(r) = self.results.get(idx).cloned() else {
            return;
        };
        let mode = self.preview_mode;
        if self.find_cached_preview(idx, mode).is_some() {
            self.active_preview_idx = Some(idx);
            self.preview_err = None;
            return;
        }
        if self.preview_loading == Some((idx, mode)) {
            return;
        }
        self.preview_loading = Some((idx, mode));
        self.preview_err = None;
        let gen_id = self.preview_gen.fetch_add(1, Ordering::SeqCst) + 1;
        let gen_ref = Arc::clone(&self.preview_gen);
        let path = root.join(&r.file);
        let tx = self.aux_tx.clone();
        let low = self.low;
        let next_path = self.results.get(idx + 1).map(|nr| root.join(&nr.file));

        std::thread::spawn(move || {
            if gen_ref.load(Ordering::SeqCst) != gen_id {
                return;
            }
            let res: Result<(RgbImage, RgbHistogram, u32, u32, Vec<RawFaceCrop>), String> = (|| {
                let (rgb_full, ow, oh) = match mode {
                    PreviewMode::FullPhoto => {
                        let im = read_preview_rgb(&path).map_err(|e| e.to_string())?;
                        let (w, h) = (im.width(), im.height());
                        (im, w, h)
                    }
                    PreviewMode::DetailMap => {
                        let nat = read_native(&path).map_err(|e| e.to_string())?;
                        let (w, h) = (nat.width(), nat.height());
                        let ov = focus_overlay(&nat, 1000);
                        (ov, w, h)
                    }
                };
                if gen_ref.load(Ordering::SeqCst) != gen_id {
                    return Err("cancelled".to_string());
                }

                // Extract 1:1 face crops for the automatic Face Strip panel
                let mut face_crops = Vec::new();
                if mode == PreviewMode::FullPhoto {
                    let sx = rgb_full.width() as f64 / ow.max(1) as f64;
                    let sy = rgb_full.height() as f64 / oh.max(1) as f64;
                    for (fi, &b) in r.boxes.iter().take(8).enumerate() {
                        let pad_x = (b.width() as f64 * 0.15) as i32;
                        let pad_y = (b.height() as f64 * 0.15) as i32;
                        let x0 = (((b.left() - pad_x) as f64 * sx).floor() as i32)
                            .clamp(0, rgb_full.width() as i32 - 1) as u32;
                        let y0 = (((b.top() - pad_y) as f64 * sy).floor() as i32)
                            .clamp(0, rgb_full.height() as i32 - 1) as u32;
                        let x1 = (((b.right() + pad_x) as f64 * sx).ceil() as i32)
                            .clamp(x0 as i32 + 1, rgb_full.width() as i32) as u32;
                        let y1 = (((b.bottom() + pad_y) as f64 * sy).ceil() as i32)
                            .clamp(y0 as i32 + 1, rgb_full.height() as i32) as u32;
                        let crop = image::imageops::crop_imm(&rgb_full, x0, y0, x1 - x0, y1 - y0)
                            .to_image();
                        let prefix = format!("Face {} ", fi + 1);
                        let face_eyes: Vec<_> =
                            r.eyes.iter().filter(|e| e.side.starts_with(&prefix)).collect();
                        let best_eye = face_eyes
                            .iter()
                            .filter_map(|e| e.score)
                            .reduce(f64::max);
                        let blink_closed = face_eyes.len() == 2
                            && face_eyes
                                .iter()
                                .all(|e| e.blink.is_some_and(|bl| bl >= 0.85) && e.width >= 22.0);
                        let is_group_blink = r.faces >= 2 && blink_closed;
                        let sharp_ok = best_eye.is_some_and(|sc| sc >= low);
                        face_crops.push(RawFaceCrop {
                            label: format!("Face {}", fi + 1),
                            image: ColorImage::from_rgb(
                                [crop.width() as usize, crop.height() as usize],
                                crop.as_raw(),
                            ),
                            best_eye,
                            blink_closed,
                            is_group_blink,
                            sharp_ok,
                        });
                    }
                }

                let disp = if mode == PreviewMode::FullPhoto {
                    resized_rgb(&rgb_full, 1280)
                } else {
                    rgb_full
                };
                let hist = compute_rgb_histogram(&disp);
                Ok((disp, hist, ow, oh, face_crops))
            })();

            if gen_ref.load(Ordering::SeqCst) != gen_id {
                return;
            }
            match res {
                Ok((disp, hist, ow, oh, face_crops)) => {
                    let size = [disp.width() as usize, disp.height() as usize];
                    let ci = ColorImage::from_rgb(size, disp.as_raw());
                    let _ = tx.send(BgMessage::PreviewReady {
                        gen_id,
                        idx,
                        mode,
                        base_rgb: disp,
                        histogram: Box::new(hist),
                        image: ci,
                        orig_w: ow,
                        orig_h: oh,
                        face_crops,
                    });
                    // Background OS disk/JPEG warm-up for next photo
                    if let Some(np) = next_path {
                        let _ = read_preview_rgb(&np);
                    }
                }
                Err(err) if err != "cancelled" => {
                    let _ = tx.send(BgMessage::PreviewError { gen_id, idx, err });
                }
                Err(_) => {}
            }
        });
    }

    fn apply_manual_inner(&mut self, idx: usize, decision: Option<Status>, push_undo: bool) {
        let Some(root) = self.root.clone() else {
            return;
        };
        if self.busy || self.results.get(idx).is_none_or(|r| r.status == Status::Error) {
            return;
        }
        if push_undo {
            let prev = self.results[idx].manual;
            if prev == decision {
                return;
            }
            self.undo_stack.push((idx, prev));
            self.redo_stack.clear();
        }
        let sh = self.current_settings_hash();
        {
            let r = &mut self.results[idx];
            r.manual = decision;
            if let Ok(pk) = photo_key(&root, r) {
                let _ = self.learning.record(&pk, r);
            }
            if let Some(cache) = self.cache.as_mut() {
                if let Ok(key) = file_key(&root.join(&r.file), false, sh) {
                    cache.items.insert(
                        r.file.clone(),
                        crate::pipeline::CacheEntry {
                            key,
                            result: r.clone(),
                        },
                    );
                    let _ = save_cache(&root, cache);
                }
            }
        }
        group_bursts(&mut self.results);
        self.status_msg = "Manual status updated. Export to save updated CSV.".to_string();
    }

    fn apply_manual(&mut self, decision: Option<Status>) {
        if let Some(idx) = self.selected_idx {
            self.apply_manual_inner(idx, decision, true);
        }
    }

    fn undo(&mut self) {
        if self.busy {
            return;
        }
        if let Some((idx, prev)) = self.undo_stack.pop() {
            if let Some(r) = self.results.get(idx) {
                self.redo_stack.push((idx, r.manual));
            }
            self.apply_manual_inner(idx, prev, false);
            self.selected_idx = Some(idx);
            self.status_msg = "Undid last manual decision.".to_string();
        }
    }

    fn redo(&mut self) {
        if self.busy {
            return;
        }
        if let Some((idx, next)) = self.redo_stack.pop() {
            if let Some(r) = self.results.get(idx) {
                self.undo_stack.push((idx, r.manual));
            }
            self.apply_manual_inner(idx, next, false);
            self.selected_idx = Some(idx);
            self.status_msg = "Redid manual decision.".to_string();
        }
    }

    fn jump_next_burst(&mut self) {
        if self.results.is_empty() {
            return;
        }
        let start = self.selected_idx.unwrap_or(0);
        let cur_group = self.results.get(start).map(|r| r.group.as_str()).unwrap_or("");
        for offset in 1..=self.results.len() {
            let idx = (start + offset) % self.results.len();
            let r = &self.results[idx];
            if !r.group.is_empty() && r.group != cur_group {
                self.selected_idx = Some(idx);
                return;
            }
        }
    }

    fn run_auto_calibrate(&mut self) {
        if self.busy || self.results.is_empty() {
            return;
        }
        if let Some((lo, hi, n)) = auto_calibrate(&self.results) {
            self.low = lo;
            self.high = hi;
            self.apply_thresholds();
            self.status_msg = format!(
                "Auto-calibrated from {n} manual labels -> Blur below {lo:.1}, Sharp at {hi:.1}."
            );
        } else {
            self.status_msg =
                "Auto-Calibrate needs at least 2 KEEP and 2 REJECT manual labels with eye scores."
                    .to_string();
        }
    }

    fn apply_thresholds(&mut self) {
        if self.busy || self.results.is_empty() {
            return;
        }
        if !(0.0 <= self.low && self.low < self.high && self.high < 1e5) {
            self.status_msg = "Use thresholds 0 <= blur < sharp.".to_string();
            return;
        }
        for r in &mut self.results {
            r.adaptive = self.adaptive;
            r.blink_review = self.blink_review;
            r.blink_reject = self.blink_reject;
            reclassify(r, self.low, self.high);
        }
        group_bursts(&mut self.results);
        self.preview_lru.clear();
        self.status_msg = "Thresholds applied without RAW decoding. Manual overrides preserved.".to_string();
    }

    fn export_with_mode(&mut self, copy_mode: ExportCopyMode, pick_dest: bool) {
        let Some(root) = self.root.clone() else {
            return;
        };
        if self.busy || self.results.is_empty() {
            return;
        }
        if matches!(
            copy_mode,
            ExportCopyMode::KeepOnly | ExportCopyMode::KeepJpeg { .. }
        ) && !self
            .results
            .iter()
            .any(|r| r.final_status() == Status::Sharp)
        {
            self.status_msg = "No SHARP / manually kept photos to export.".to_string();
            return;
        }
        let dest = if pick_dest {
            let Some(d) = rfd::FileDialog::new()
                .set_title("Choose PC destination for KEEP transfer")
                .pick_folder()
            else {
                return;
            };
            Some(d)
        } else {
            None
        };

        match write_results(
            &root,
            &mut self.results,
            self.low,
            self.high,
            copy_mode,
            dest.as_deref(),
            self.xmp,
            self.scan_performance.as_ref(),
            None,
            None,
        ) {
            Ok((out, failures, rep)) => {
                self.output_dir = Some(out.clone());
                if let Some(r) = rep {
                    self.status_msg = format!(
                        "Exported {}/{} files ({:.1} MiB) to {} ({} errors)",
                        r.copied,
                        r.planned,
                        r.copied_bytes as f64 / 1_048_576.0,
                        out.display(),
                        failures.len()
                    );
                } else {
                    self.status_msg = format!("CSV & summary exported to {}", out.display());
                }
            }
            Err(e) => {
                self.status_msg = format!("Export failed: {e}");
            }
        }
    }

    fn measure_roi(&mut self, idx: usize, bbox: Box2D) {
        let Some(root) = self.root.clone() else {
            return;
        };
        let Some(r) = self.results.get(idx) else {
            return;
        };
        let path = root.join(&r.file);
        let tx = self.aux_tx.clone();
        self.status_msg = "Measuring selected subject area…".to_string();
        std::thread::spawn(move || {
            if let Ok(nat) = read_native(&path) {
                let m = region_measure(&nat, bbox, "Manual subject", 70.0, false);
                let _ = tx.send(BgMessage::RoiMeasured { idx, measurement: m });
            }
        });
    }

    fn request_gallery_thumb(&mut self, idx: usize) {
        if self.gallery_thumbs.contains_key(&idx) || self.gallery_requested.contains_key(&idx) {
            return;
        }
        // Bounded thumbnail cache to keep GPU memory tight on huge folders
        if self.gallery_thumbs.len() > 60 {
            let keep_min = self.gallery_page * 20;
            let keep_max = keep_min + 20;
            let stale: Vec<usize> = self
                .gallery_thumbs
                .keys()
                .copied()
                .filter(|&k| k < keep_min || k >= keep_max)
                .take(25)
                .collect();
            for k in stale {
                self.gallery_thumbs.remove(&k);
                self.gallery_requested.remove(&k);
            }
        }
        let Some(root) = self.root.clone() else {
            return;
        };
        let Some(r) = self.results.get(idx) else {
            return;
        };
        self.gallery_requested.insert(idx, true);
        let path = root.join(&r.file);
        let tx = self.aux_tx.clone();
        std::thread::spawn(move || {
            if let Ok(im) = thumbnail(&path, 240, 170) {
                let ci = ColorImage::from_rgb([im.width() as usize, im.height() as usize], im.as_raw());
                let _ = tx.send(BgMessage::GalleryThumb { idx, image: ci });
            }
        });
    }

    fn request_compare_slot(&mut self, slot: usize, idx: usize) {
        if let Some(cur) = &self.compare_tex[slot] {
            if cur.idx == idx {
                return;
            }
        }
        if self.compare_pending[slot] == Some(idx) {
            return;
        }
        let Some(root) = self.root.clone() else {
            return;
        };
        let Some(r) = self.results.get(idx).cloned() else {
            return;
        };
        self.compare_pending[slot] = Some(idx);
        let path = root.join(&r.file);
        let tx = self.aux_tx.clone();
        std::thread::spawn(move || {
            if let Ok(rgb) = read_preview_rgb(&path) {
                let (ow, oh) = (rgb.width(), rgb.height());
                let disp = resized_rgb(&rgb, 1600);
                let ci =
                    ColorImage::from_rgb([disp.width() as usize, disp.height() as usize], disp.as_raw());
                let _ = tx.send(BgMessage::CompareReady {
                    slot,
                    idx,
                    orig_w: ow.max(1),
                    orig_h: oh.max(1),
                    image: ci,
                });
            }
        });
    }

    fn handle_bg_msg(&mut self, ctx: &egui::Context, msg: BgMessage) {
        match msg {
            BgMessage::Setup {
                total,
                device,
                warning,
            } => {
                self.progress_total = total;
                self.device_label = device.clone();
                self.status_msg = if warning.is_empty() {
                    device
                } else {
                    format!("{device} — {warning}")
                };
            }
            BgMessage::AiWork { file } => {
                self.status_msg = format!("Local AI checking composition: {file}");
            }
            BgMessage::Progress {
                done,
                total,
                result,
            } => {
                self.progress_done = done;
                self.progress_total = total;
                let name = result.file.clone();
                self.results.push(*result);
                if self.selected_idx.is_none() {
                    self.selected_idx = Some(0);
                }
                self.status_msg = format!("{done}/{total} • {name}");
            }
            BgMessage::Done {
                cache,
                perf,
                wall,
                warning,
            } => {
                self.busy = false;
                self.cache = Some(cache);
                self.scan_performance = Some(perf);
                group_bursts(&mut self.results);
                if let Some(root) = self.root.clone() {
                    if let Ok((out, _, _)) = write_results(
                        &root,
                        &mut self.results,
                        self.low,
                        self.high,
                        ExportCopyMode::CsvOnly,
                        None,
                        self.xmp,
                        self.scan_performance.as_ref(),
                        None,
                        None,
                    ) {
                        self.output_dir = Some(out);
                    }
                }
                self.status_msg = format!(
                    "{} photos scanned in {wall:.1}s. CSV saved. {warning}",
                    self.results.len()
                );
            }
            BgMessage::Error(e) => {
                self.busy = false;
                self.status_msg = format!("Scan error: {e}");
            }
            BgMessage::PreviewReady {
                gen_id,
                idx,
                mode,
                base_rgb,
                histogram,
                image,
                orig_w,
                orig_h,
                face_crops,
            } => {
                if self.preview_loading == Some((idx, mode)) {
                    self.preview_loading = None;
                }
                if gen_id == self.preview_gen.load(Ordering::SeqCst)
                    || self.selected_idx == Some(idx)
                {
                    let tex = ctx.load_texture(
                        format!("preview_{idx}_{mode:?}"),
                        image,
                        egui::TextureOptions::LINEAR,
                    );
                    let crops: Vec<FaceCropInfo> = face_crops
                        .into_iter()
                        .enumerate()
                        .map(|(fi, rc)| FaceCropInfo {
                            label: rc.label,
                            texture: ctx.load_texture(
                                format!("face_{idx}_{fi}"),
                                rc.image,
                                egui::TextureOptions::LINEAR,
                            ),
                            best_eye: rc.best_eye,
                            blink_closed: rc.blink_closed,
                            is_group_blink: rc.is_group_blink,
                            sharp_ok: rc.sharp_ok,
                        })
                        .collect();
                    self.preview_lru.retain(|p| !(p.idx == idx && p.mode == mode));
                    if self.preview_lru.len() >= 16 {
                        self.preview_lru.pop_front();
                    }
                    self.preview_lru.push_back(CachedPreview {
                        idx,
                        mode,
                        base_rgb,
                        histogram: *histogram,
                        texture: tex,
                        overlay_key: (false, false),
                        overlay_tex: None,
                        orig_w: orig_w.max(1),
                        orig_h: orig_h.max(1),
                        face_crops: crops,
                    });
                    if self.selected_idx == Some(idx) {
                        self.active_preview_idx = Some(idx);
                        self.preview_err = None;
                    }
                }
            }
            BgMessage::PreviewError { gen_id, idx, err } => {
                if self.preview_loading.is_some_and(|(i, _)| i == idx) {
                    self.preview_loading = None;
                }
                if gen_id == self.preview_gen.load(Ordering::SeqCst)
                    && self.selected_idx == Some(idx)
                {
                    self.preview_err = Some(err);
                }
            }
            BgMessage::GalleryThumb { idx, image } => {
                let tex = ctx.load_texture(
                    format!("gthumb_{idx}"),
                    image,
                    egui::TextureOptions::LINEAR,
                );
                self.gallery_thumbs.insert(idx, tex);
            }
            BgMessage::CompareReady {
                slot,
                idx,
                orig_w,
                orig_h,
                image,
            } => {
                self.compare_pending[slot] = None;
                let tex = ctx.load_texture(
                    format!("cmp_{slot}_{idx}"),
                    image,
                    egui::TextureOptions::LINEAR,
                );
                self.compare_tex[slot] = Some(CompareSlotTex {
                    idx,
                    texture: tex,
                    orig_w,
                    orig_h,
                });
            }
            BgMessage::RoiMeasured { idx, measurement } => {
                let sh = self.current_settings_hash();
                if let Some(r) = self.results.get_mut(idx) {
                    r.regions = vec![measurement];
                    r.manual_region = true;
                    r.mode = EvalMode::ManualRegion;
                    reclassify(r, self.low, self.high);
                    if let (Some(root), Some(cache)) = (self.root.as_ref(), self.cache.as_mut()) {
                        if let Ok(key) = file_key(&root.join(&r.file), false, sh) {
                            cache.items.insert(
                                r.file.clone(),
                                crate::pipeline::CacheEntry {
                                    key,
                                    result: r.clone(),
                                },
                            );
                            let _ = save_cache(root, cache);
                        }
                    }
                    group_bursts(&mut self.results);
                    self.status_msg = "Selected subject area measured. Export to save.".to_string();
                }
            }
            BgMessage::OllamaModels { online, models } => {
                self.ollama_online = Some(online);
                if !models.is_empty() {
                    if !models.contains(&self.vlm_model) {
                        self.vlm_model = models[0].clone();
                    }
                    self.ollama_models = models;
                }
            }
        }
    }

    fn poll_bg(&mut self, ctx: &egui::Context) {
        let mut scan_msgs = Vec::new();
        let mut clear_rx = false;
        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                if matches!(msg, BgMessage::Done { .. } | BgMessage::Error(_)) {
                    clear_rx = true;
                }
                scan_msgs.push(msg);
            }
        }
        if clear_rx {
            self.rx = None;
        }
        for msg in scan_msgs {
            self.handle_bg_msg(ctx, msg);
        }

        let mut aux_msgs = Vec::new();
        while let Ok(msg) = self.aux_rx.try_recv() {
            aux_msgs.push(msg);
        }
        for msg in aux_msgs {
            self.handle_bg_msg(ctx, msg);
        }

        if self.busy || self.preview_loading.is_some() || self.compare_pending.iter().any(|p| p.is_some()) {
            ctx.request_repaint_after(std::time::Duration::from_millis(40));
        }
    }
}

fn status_color(s: Status, dark: bool) -> Color32 {
    if dark {
        match s {
            Status::Sharp => Color32::from_rgb(108, 219, 158),
            Status::Blur => Color32::from_rgb(255, 149, 149),
            Status::Review => Color32::from_rgb(243, 206, 122),
            Status::Error => Color32::from_rgb(170, 180, 194),
        }
    } else {
        match s {
            Status::Sharp => Color32::from_rgb(24, 134, 75),
            Status::Blur => Color32::from_rgb(196, 62, 56),
            Status::Review => Color32::from_rgb(173, 119, 13),
            Status::Error => Color32::from_rgb(119, 119, 119),
        }
    }
}

impl eframe::App for PortraitFocusApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_bg(ctx);
        ctx.set_visuals(if self.dark {
            egui::Visuals::dark()
        } else {
            egui::Visuals::light()
        });

        // Keyboard shortcuts when not editing text
        if !ctx.wants_keyboard_input() && !self.busy {
            type UiAction = Box<dyn FnOnce(&mut PortraitFocusApp)>;
            let mut action: Option<UiAction> = None;
            ctx.input(|i| {
                if i.modifiers.ctrl && i.key_pressed(egui::Key::Z) {
                    action = Some(Box::new(|s| s.undo()));
                } else if i.modifiers.ctrl && i.key_pressed(egui::Key::Y) {
                    action = Some(Box::new(|s| s.redo()));
                } else if i.key_pressed(egui::Key::Num1) {
                    action = Some(Box::new(|s| s.apply_manual(Some(Status::Blur))));
                } else if i.key_pressed(egui::Key::Num2) {
                    action = Some(Box::new(|s| s.apply_manual(Some(Status::Review))));
                } else if i.key_pressed(egui::Key::Num3) {
                    action = Some(Box::new(|s| s.apply_manual(Some(Status::Sharp))));
                } else if i.key_pressed(egui::Key::Num0) {
                    action = Some(Box::new(|s| s.apply_manual(None)));
                } else if i.key_pressed(egui::Key::Space) {
                    action = Some(Box::new(|s| {
                        s.face_zoom_1to1 = !s.face_zoom_1to1;
                        s.loupe_zoom = 1.0;
                        s.loupe_pan = Vec2::ZERO;
                    }));
                } else if i.key_pressed(egui::Key::P) {
                    action = Some(Box::new(|s| s.show_focus_peaking = !s.show_focus_peaking));
                } else if i.key_pressed(egui::Key::H) {
                    action = Some(Box::new(|s| s.show_histogram = !s.show_histogram));
                } else if i.key_pressed(egui::Key::B) {
                    action = Some(Box::new(|s| {
                        s.jump_next_burst();
                        s.loupe_zoom = 1.0;
                        s.loupe_pan = Vec2::ZERO;
                    }));
                } else if i.key_pressed(egui::Key::G) {
                    action = Some(Box::new(|s| s.view_tab = ViewTab::Gallery));
                } else if i.key_pressed(egui::Key::C) {
                    action = Some(Box::new(|s| s.view_tab = ViewTab::Compare));
                } else if i.key_pressed(egui::Key::L) {
                    action = Some(Box::new(|s| s.view_tab = ViewTab::Loupe));
                } else if i.key_pressed(egui::Key::ArrowDown)
                    || i.key_pressed(egui::Key::ArrowRight)
                {
                    action = Some(Box::new(|s| {
                        let visible: Vec<usize> = s
                            .results
                            .iter()
                            .enumerate()
                            .filter(|(_, r)| s.matches_filter(r))
                            .map(|(idx, _)| idx)
                            .collect();
                        if !visible.is_empty() {
                            let next = match s.selected_idx {
                                Some(cur) => visible
                                    .iter()
                                    .position(|&x| x == cur)
                                    .map(|p| (p + 1).min(visible.len() - 1))
                                    .unwrap_or(0),
                                None => 0,
                            };
                            s.selected_idx = Some(visible[next]);
                            s.loupe_zoom = 1.0;
                            s.loupe_pan = Vec2::ZERO;
                        }
                    }));
                } else if i.key_pressed(egui::Key::ArrowUp)
                    || i.key_pressed(egui::Key::ArrowLeft)
                {
                    action = Some(Box::new(|s| {
                        let visible: Vec<usize> = s
                            .results
                            .iter()
                            .enumerate()
                            .filter(|(_, r)| s.matches_filter(r))
                            .map(|(idx, _)| idx)
                            .collect();
                        if !visible.is_empty() {
                            let prev = match s.selected_idx {
                                Some(cur) => visible
                                    .iter()
                                    .position(|&x| x == cur)
                                    .map(|p| p.saturating_sub(1))
                                    .unwrap_or(0),
                                None => 0,
                            };
                            s.selected_idx = Some(visible[prev]);
                            s.loupe_zoom = 1.0;
                            s.loupe_pan = Vec2::ZERO;
                        }
                    }));
                }
            });
            if let Some(f) = action {
                f(self);
            }
        }

        if self.show_advanced {
            let mut do_calibrate = false;
            egui::Window::new("Advanced settings (v11.0)")
                .collapsible(false)
                .resizable(false)
                .open(&mut self.show_advanced)
                .show(ctx, |ui| {
                    ui.checkbox(&mut self.recursive, "Include subfolders");
                    ui.checkbox(&mut self.adaptive, "Adaptive lens profile");
                    ui.checkbox(&mut self.blink_review, "Flag closed eyes for review");
                    ui.checkbox(
                        &mut self.blink_reject,
                        "Reject likely closed eyes (single frontal face only)",
                    );
                    ui.checkbox(&mut self.xmp, "Write XMP sidecars (Rating + Color Label)");
                    ui.horizontal(|ui| {
                        ui.label("RAW workers:");
                        for w in [1usize, 2, 4, 6, 8, 12, 16] {
                            ui.selectable_value(&mut self.workers, w, w.to_string());
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("JPEG Export Max Edge:");
                        for px in [1920u32, 2560, 0] {
                            let lbl = if px == 0 {
                                "Full".to_string()
                            } else {
                                format!("{px}px")
                            };
                            ui.selectable_value(&mut self.jpeg_max_edge, px, lbl);
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Blur below:");
                        ui.add(egui::DragValue::new(&mut self.low).speed(0.1).range(0.0..=50.0));
                        ui.label("Sharp at:");
                        ui.add(egui::DragValue::new(&mut self.high).speed(0.1).range(0.1..=100.0));
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Relaxed (2 / 7)").clicked() {
                            self.low = 2.0;
                            self.high = 7.0;
                        }
                        if ui.button("Balanced (3 / 10)").clicked() {
                            self.low = 3.0;
                            self.high = 10.0;
                        }
                        if ui.button("Strict (5 / 18)").clicked() {
                            self.low = 5.0;
                            self.high = 18.0;
                        }
                        if ui
                            .add_enabled(!self.results.is_empty(), egui::Button::new("Auto-Calibrate"))
                            .clicked()
                        {
                            do_calibrate = true;
                        }
                    });
                    ui.label(format!(
                        "Learning labels: {} (suggestions only)",
                        self.learning.rows.len()
                    ));
                });
            if do_calibrate {
                self.run_auto_calibrate();
            }
        }

        if self.show_about {
            egui::Window::new("About & Credits — Portrait Focus v11.0")
                .collapsible(false)
                .resizable(false)
                .open(&mut self.show_about)
                .show(ctx, |ui| {
                    ui.heading("Portrait Focus v11.0 Pro");
                    ui.label("License: MIT License (Permissive Open Source)");
                    ui.separator();
                    ui.strong("AI Models");
                    ui.label("• OpenCV Zoo YuNet face detector (Apache-2.0)");
                    ui.label("• PFLD-106 106-point facial landmark refiner (MIT)");
                    ui.label("• Optional local Ollama VLM integration (HTTP 127.0.0.1:11434)");
                    ui.separator();
                    ui.strong("Core Permissive Rust Crates");
                    ui.label("• egui / eframe 0.29 (MIT / Apache-2.0)");
                    ui.label("• tract-onnx 0.23 (MIT / Apache-2.0), zune-jpeg 0.5 (MIT / Apache-2.0 / Zlib)");
                    ui.label("• fast_image_resize 5.5 (MIT / Apache-2.0), image_hasher 3.1 (MIT / Apache-2.0)");
                    ui.label("• kamadak-exif 0.5 (BSD-2-Clause), image 0.25, rayon, serde, clap, csv");
                    ui.label("• RAW demosaic fallback: rawloader 0.37 (LGPL-2.1), imagepipe 0.5 (LGPL-3.0-only)");
                    ui.separator();
                    ui.strong("Conceptual Inspirations (Clean-Room Implementation)");
                    ui.label("• Oculante (MIT) — Smooth egui zoom/pan viewport & histogram concepts");
                    ui.label("• Czkawka (MIT) — Perceptual hashing similarity workflows");
                    ui.label("• Darktable & RawTherapee (GPL) — Focus peaking & clipping UX concepts only (zero GPL code copied)");
                });
        }

        egui::TopBottomPanel::top("header").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.heading("Portrait Focus / v11.0 Pro");
                ui.separator();
                ui.selectable_value(&mut self.view_tab, ViewTab::Loupe, "Loupe [L]");
                ui.selectable_value(&mut self.view_tab, ViewTab::Gallery, "Gallery [G]");
                ui.selectable_value(&mut self.view_tab, ViewTab::Compare, "Compare [C]");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("About").clicked() {
                        self.show_about = !self.show_about;
                    }
                    ui.checkbox(&mut self.dark, "Dark");
                    let badge = match self.ollama_online {
                        Some(true) => ("Ollama: Online", Color32::from_rgb(90, 210, 140)),
                        Some(false) => ("Ollama: Offline", Color32::from_rgb(230, 120, 100)),
                        None => ("Ollama: Checking…", Color32::GRAY),
                    };
                    ui.colored_label(badge.1, badge.0);
                });
            });

            ui.horizontal(|ui| {
                ui.label("Photo folder:");
                ui.add_sized(
                    [ui.available_width() - 90.0, 22.0],
                    egui::TextEdit::singleline(&mut self.folder),
                );
                if ui.button("Browse").clicked() {
                    if let Some(p) = rfd::FileDialog::new().pick_folder() {
                        self.folder = p.display().to_string();
                        self.try_restore_session();
                    }
                }
            });

            ui.horizontal(|ui| {
                if ui
                    .add_enabled(!self.busy, egui::Button::new("Start scan"))
                    .clicked()
                {
                    self.start_scan();
                }
                if ui
                    .add_enabled(!self.busy, egui::Button::new("Clear Cache & Rescan"))
                    .on_hover_text("Delete persistent v11 session cache for this folder and run a clean full scan")
                    .clicked()
                {
                    self.clear_cache_and_rescan();
                }
                if ui
                    .add_enabled(self.busy, egui::Button::new("Stop"))
                    .clicked()
                {
                    self.cancel_flag.store(true, Ordering::Relaxed);
                }
                ui.checkbox(&mut self.turbo_preview, "Turbo Preview")
                    .on_hover_text("Use embedded 24MP NEF JPEG (~5x faster). Uncheck for 16-bit full RAW.");
                ui.checkbox(&mut self.reuse_cache, "Resume/Cache");
                egui::ComboBox::from_id_salt("ai_mode")
                    .selected_text(self.ai_mode.as_str())
                    .show_ui(ui, |ui| {
                        for m in AiMode::all() {
                            ui.selectable_value(&mut self.ai_mode, m, m.as_str());
                        }
                    });
                egui::ComboBox::from_id_salt("vlm_model")
                    .selected_text(&self.vlm_model)
                    .show_ui(ui, |ui| {
                        for m in &self.ollama_models {
                            ui.selectable_value(&mut self.vlm_model, m.clone(), m);
                        }
                    });
                if ui.button("↻").on_hover_text("Refresh Ollama models").clicked() {
                    self.refresh_ollama_models();
                }
                if ui
                    .add_enabled(!self.busy && !self.results.is_empty(), egui::Button::new("Apply"))
                    .clicked()
                {
                    self.apply_thresholds();
                }
                if ui.button("Advanced").clicked() {
                    self.show_advanced = !self.show_advanced;
                }
            });

            let frac = if self.progress_total > 0 {
                self.progress_done as f32 / self.progress_total as f32
            } else {
                0.0
            };
            ui.add(egui::ProgressBar::new(frac).show_percentage());
            ui.label(&self.status_msg);

            ui.horizontal(|ui| {
                let keep = self
                    .results
                    .iter()
                    .filter(|r| r.final_status() == Status::Sharp)
                    .count();
                let reject = self
                    .results
                    .iter()
                    .filter(|r| r.final_status() == Status::Blur)
                    .count();
                let review = self
                    .results
                    .iter()
                    .filter(|r| r.final_status() == Status::Review)
                    .count();
                let err = self
                    .results
                    .iter()
                    .filter(|r| r.final_status() == Status::Error)
                    .count();
                ui.strong(format!(
                    "Total {}  |  KEEP {keep}  REJECT {reject}  REVIEW {review}  ERROR {err}",
                    self.results.len()
                ));

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    egui::ComboBox::from_id_salt("filter")
                        .selected_text(self.filter.label())
                        .show_ui(ui, |ui| {
                            for f in FilterKind::all() {
                                ui.selectable_value(&mut self.filter, f, f.label());
                            }
                        });
                    ui.label("Filter:");
                    egui::ComboBox::from_id_salt("scan_limit")
                        .selected_text(
                            self.scan_limit
                                .map(|n| n.to_string())
                                .unwrap_or_else(|| "All".to_string()),
                        )
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.scan_limit, None, "All");
                            for n in [10usize, 25, 50, 100] {
                                ui.selectable_value(&mut self.scan_limit, Some(n), n.to_string());
                            }
                        });
                    ui.label("Limit:");
                });
            });
            ui.add_space(4.0);
        });

        egui::TopBottomPanel::bottom("footer").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("Manual:");
                if ui.button("Keep [3]").clicked() {
                    self.apply_manual(Some(Status::Sharp));
                }
                if ui.button("Review [2]").clicked() {
                    self.apply_manual(Some(Status::Review));
                }
                if ui.button("Reject [1]").clicked() {
                    self.apply_manual(Some(Status::Blur));
                }
                if ui.button("Auto [0]").clicked() {
                    self.apply_manual(None);
                }
                if ui
                    .add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo"))
                    .clicked()
                {
                    self.undo();
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_enabled(!self.busy && !self.results.is_empty(), egui::Button::new("Export CSV"))
                        .clicked()
                    {
                        self.export_with_mode(ExportCopyMode::CsvOnly, false);
                    }
                    if ui
                        .add_enabled(
                            !self.busy && !self.results.is_empty(),
                            egui::Button::new("Export KEEP RAW"),
                        )
                        .clicked()
                    {
                        self.export_with_mode(ExportCopyMode::KeepOnly, true);
                    }
                    if ui
                        .add_enabled(
                            !self.busy && !self.results.is_empty(),
                            egui::Button::new("Export KEEP JPEG (Android)"),
                        )
                        .clicked()
                    {
                        self.export_with_mode(
                            ExportCopyMode::KeepJpeg {
                                max_edge: self.jpeg_max_edge,
                                quality: 92,
                            },
                            true,
                        );
                    }
                });
            });
            ui.label("Keys: 1 Reject • 2 Review • 3 Keep • 0 Auto • Space 1:1 Face Zoom • P Peaking • H Histogram • B Next Burst • G Gallery • C Compare • L Loupe • Ctrl+Z Undo");
            ui.add_space(4.0);
        });

        egui::SidePanel::left("photo_list")
            .resizable(true)
            .default_width(470.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    egui::Grid::new("results_grid")
                        .num_columns(6)
                        .striped(true)
                        .spacing([8.0, 4.0])
                        .show(ui, |ui| {
                            ui.strong("File");
                            ui.strong("Status");
                            ui.strong("Score");
                            ui.strong("Mode");
                            ui.strong("Faces");
                            ui.strong("Burst");
                            ui.end_row();

                            let mut clicked_idx = None;
                            for (i, r) in self.results.iter().enumerate() {
                                if !self.matches_filter(r) {
                                    continue;
                                }
                                let selected = self.selected_idx == Some(i);
                                if ui.selectable_label(selected, &r.file).clicked() {
                                    clicked_idx = Some(i);
                                }
                                let col = status_color(r.final_status(), self.dark);
                                ui.colored_label(col, r.final_status().display_label());
                                ui.label(
                                    r.score
                                        .map(|s| format!("{s:.2}"))
                                        .unwrap_or_else(|| "—".to_string()),
                                );
                                ui.label(r.mode.as_str());
                                ui.label(r.faces.to_string());
                                let burst = if r.burst_role == "Winner" {
                                    format!("{} ★", r.group)
                                } else if r.burst_role == "Duplicate" {
                                    format!("{} dup", r.group)
                                } else {
                                    r.group.clone()
                                };
                                ui.label(burst);
                                ui.end_row();
                            }
                            if let Some(i) = clicked_idx {
                                self.selected_idx = Some(i);
                                self.loupe_zoom = 1.0;
                                self.loupe_pan = Vec2::ZERO;
                            }
                        });
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| match self.view_tab {
            ViewTab::Loupe => self.render_loupe(ui),
            ViewTab::Gallery => self.render_gallery(ui),
            ViewTab::Compare => self.render_compare(ui),
        });
    }
}

impl PortraitFocusApp {
    fn render_loupe(&mut self, ui: &mut egui::Ui) {
        let Some(idx) = self.selected_idx else {
            ui.centered_and_justified(|ui| {
                ui.label("Select a photo to inspect.");
            });
            return;
        };
        self.request_preview(idx);
        let Some(r) = self.results.get(idx).cloned() else {
            return;
        };

        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.preview_mode, PreviewMode::FullPhoto, "Full photo");
            ui.selectable_value(&mut self.preview_mode, PreviewMode::DetailMap, "Detail map");
            if ui
                .checkbox(&mut self.face_zoom_1to1, "1:1 Face Zoom [Space]")
                .changed()
            {
                self.loupe_zoom = 1.0;
                self.loupe_pan = Vec2::ZERO;
            }
            ui.separator();
            ui.toggle_value(&mut self.show_focus_peaking, "Peaking [P]")
                .on_hover_text("Highlight sharp focal-plane edges cleanly");
            ui.toggle_value(&mut self.show_histogram, "Histogram [H]")
                .on_hover_text("Show RGB histogram & highlight/shadow clipping stats");
            ui.toggle_value(&mut self.show_clipping, "Clipping")
                .on_hover_text("Show blown highlights (red) and crushed shadows (blue)");
            if self.loupe_zoom > 1.01 && ui.button(format!("Reset Zoom ({:.1}x)", self.loupe_zoom)).clicked() {
                self.loupe_zoom = 1.0;
                self.loupe_pan = Vec2::ZERO;
            }
        });

        let want_peaking = self.show_focus_peaking && self.preview_mode == PreviewMode::FullPhoto;
        let want_clipping = self.show_clipping && self.preview_mode == PreviewMode::FullPhoto;
        let overlay_key = (want_peaking, want_clipping);
        let ctx_clone = ui.ctx().clone();
        if let Some(entry) = self
            .preview_lru
            .iter_mut()
            .find(|p| p.idx == idx && p.mode == self.preview_mode)
        {
            if overlay_key != (false, false) && entry.overlay_key != overlay_key {
                let mut img = entry.base_rgb.clone();
                if want_peaking {
                    img = apply_focus_peaking(&img);
                }
                if want_clipping {
                    img = apply_clipping_overlay(&img);
                }
                let ci = ColorImage::from_rgb(
                    [img.width() as usize, img.height() as usize],
                    img.as_raw(),
                );
                let tex = ctx_clone.load_texture(
                    format!("ov_{idx}_{}_{}", want_peaking, want_clipping),
                    ci,
                    egui::TextureOptions::LINEAR,
                );
                entry.overlay_tex = Some(tex);
                entry.overlay_key = overlay_key;
            }
        }

        let cached_opt = self
            .preview_lru
            .iter()
            .find(|p| p.idx == idx && p.mode == self.preview_mode);

        let mut roi_box: Option<Box2D> = None;

        if let Some(err) = &self.preview_err {
            ui.label(format!("Preview unavailable: {err}"));
        } else if let Some(cached) = cached_opt {
            let has_faces = !cached.face_crops.is_empty();
            let side_panel_w = if has_faces || self.show_histogram { 176.0 } else { 0.0 };
            let avail_w = (ui.available_width() - side_panel_w - 12.0).max(200.0);
            let avail_h = (ui.available_height() - 105.0).max(200.0);

            ui.horizontal_top(|ui| {
                // Main image area (smooth Oculante-style zoom/pan, overlays, or ROI drag)
                ui.vertical(|ui| {
                    let tsize = cached.texture.size_vec2();
                    let active_tex_id = if overlay_key != (false, false) {
                        cached
                            .overlay_tex
                            .as_ref()
                            .map(|t| t.id())
                            .unwrap_or_else(|| cached.texture.id())
                    } else {
                        cached.texture.id()
                    };
                    let (disp, uv) = if self.face_zoom_1to1 && !r.boxes.is_empty() {
                        let b = r.boxes[0];
                        let ow = cached.orig_w as f32;
                        let oh = cached.orig_h as f32;
                        let cx = ((b.left() + b.right()) as f32 * 0.5) / ow;
                        let cy = ((b.top() + b.bottom()) as f32 * 0.5) / oh;
                        let zoom = (1.0 / ((b.width() as f32 * 1.8) / ow).clamp(0.16, 0.90))
                            .max(self.loupe_zoom);
                        let (w, h) = fit_aspect_box(avail_w, avail_h, ow, oh);
                        (
                            Vec2::new(w, h),
                            synced_uv_rect(cx, cy, zoom, self.loupe_pan),
                        )
                    } else {
                        let scale = (avail_w / tsize.x).min(avail_h / tsize.y).min(1.0);
                        let disp = tsize * scale.max(0.1);
                        let uv = synced_uv_rect(0.5, 0.5, self.loupe_zoom, self.loupe_pan);
                        (disp, uv)
                    };

                    let (rect, resp) = ui.allocate_exact_size(disp, egui::Sense::click_and_drag());
                    ui.painter()
                        .image(active_tex_id, rect, uv, Color32::WHITE);

                    // Scroll-wheel zoom smoothly inside Loupe
                    if resp.hovered() {
                        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                        if scroll.abs() > 0.1 {
                            let factor = (1.0 + scroll * 0.0025).clamp(0.75, 1.35);
                            self.loupe_zoom = (self.loupe_zoom * factor).clamp(1.0, 8.0);
                            if self.loupe_zoom <= 1.01 {
                                self.loupe_zoom = 1.0;
                                self.loupe_pan = Vec2::ZERO;
                            }
                        }
                    }

                    let panning_active = self.loupe_zoom > 1.01
                        || self.face_zoom_1to1
                        || ui.input(|i| i.modifiers.shift || i.pointer.middle_down());
                    if panning_active && resp.dragged() {
                        let delta = resp.drag_delta();
                        let eff_zoom = if self.face_zoom_1to1 {
                            self.loupe_zoom.max(2.0)
                        } else {
                            self.loupe_zoom
                        };
                        self.loupe_pan.x = (self.loupe_pan.x - delta.x / (rect.width().max(1.0) * eff_zoom))
                            .clamp(-0.48, 0.48);
                        self.loupe_pan.y = (self.loupe_pan.y - delta.y / (rect.height().max(1.0) * eff_zoom))
                            .clamp(-0.48, 0.48);
                    } else if self.preview_mode == PreviewMode::FullPhoto && !self.face_zoom_1to1 && self.loupe_zoom <= 1.01 {
                        let sx = rect.width() / cached.orig_w as f32;
                        let sy = rect.height() / cached.orig_h as f32;
                        let paint_box = |b: Box2D, col: Color32, w: f32| {
                            let min = Pos2::new(
                                rect.left() + b.left() as f32 * sx,
                                rect.top() + b.top() as f32 * sy,
                            );
                            let max = Pos2::new(
                                rect.left() + b.right() as f32 * sx,
                                rect.top() + b.bottom() as f32 * sy,
                            );
                            ui.painter()
                                .rect_stroke(Rect::from_min_max(min, max), 0.0, Stroke::new(w, col));
                        };
                        if !r.manual_region {
                            for &b in &r.boxes {
                                paint_box(b, Color32::from_rgb(233, 185, 73), 2.0);
                            }
                            for e in &r.eyes {
                                paint_box(e.bbox, Color32::from_rgb(0, 230, 176), 2.0);
                            }
                        }
                        for m in &r.regions {
                            paint_box(m.bbox, Color32::from_rgb(255, 141, 69), 2.0);
                        }

                        // Click-drag manual ROI subject selection
                        if resp.drag_started() {
                            self.roi_drag_start = resp.interact_pointer_pos();
                        }
                        if let (Some(start), Some(cur)) =
                            (self.roi_drag_start, resp.interact_pointer_pos())
                        {
                            let drag_rect = Rect::from_two_pos(start, cur).intersect(rect);
                            ui.painter().rect_stroke(
                                drag_rect,
                                0.0,
                                Stroke::new(2.0_f32, Color32::LIGHT_BLUE),
                            );
                            if resp.drag_stopped() {
                                self.roi_drag_start = None;
                                if drag_rect.width() >= 12.0 && drag_rect.height() >= 12.0 {
                                    let bx0 = ((drag_rect.left() - rect.left()) / sx) as f64;
                                    let by0 = ((drag_rect.top() - rect.top()) / sy) as f64;
                                    let bx1 = ((drag_rect.right() - rect.left()) / sx) as f64;
                                    let by1 = ((drag_rect.bottom() - rect.top()) / sy) as f64;
                                    let b = Box2D::clip_f64(
                                        bx0,
                                        by0,
                                        bx1,
                                        by1,
                                        cached.orig_w as i32,
                                        cached.orig_h as i32,
                                    );
                                    if b.width().min(b.height()) >= 48 {
                                        roi_box = Some(b);
                                    }
                                }
                            }
                        } else if resp.drag_stopped() {
                            self.roi_drag_start = None;
                        }
                    }
                });

                // Side inspection column: RGB Histogram [H] + Automatic Face Strip 1:1
                if has_faces || self.show_histogram {
                    ui.vertical(|ui| {
                        if self.show_histogram {
                            draw_rgb_histogram(ui, &cached.histogram, 156.0, 82.0);
                            ui.add_space(6.0);
                        }
                        if has_faces {
                            ui.strong("Face Strip 1:1");
                            egui::ScrollArea::vertical()
                                .max_height(if self.show_histogram { (avail_h - 115.0).max(120.0) } else { avail_h })
                                .show(ui, |ui| {
                                    for fc in &cached.face_crops {
                                        let (border, stroke_w) = if fc.blink_closed {
                                            (Color32::from_rgb(245, 65, 70), 3.0_f32)
                                        } else if fc.sharp_ok {
                                            (Color32::from_rgb(90, 220, 140), 2.0_f32)
                                        } else {
                                            (Color32::from_rgb(235, 185, 75), 2.0_f32)
                                        };
                                        let mut frame = egui::Frame::none()
                                            .stroke(Stroke::new(stroke_w, border))
                                            .inner_margin(4.0);
                                        if fc.is_group_blink {
                                            frame = frame.fill(Color32::from_rgba_unmultiplied(120, 24, 28, 60));
                                        }
                                        frame.show(ui, |ui| {
                                            let sz = fc.texture.size_vec2();
                                            let s = (140.0 / sz.x.max(sz.y)).min(1.0);
                                            ui.image((fc.texture.id(), sz * s));
                                            if fc.is_group_blink {
                                                ui.colored_label(
                                                    Color32::from_rgb(255, 120, 120),
                                                    format!("! GROUP BLINK • {}", fc.label),
                                                );
                                            } else if fc.blink_closed {
                                                ui.colored_label(
                                                    Color32::from_rgb(255, 130, 120),
                                                    format!("! BLINK • {}", fc.label),
                                                );
                                            } else {
                                                let eye_txt = match fc.best_eye {
                                                    Some(sc) => format!("Eye {sc:.1}"),
                                                    None => "No eye".to_string(),
                                                };
                                                ui.label(format!("{} • {eye_txt}", fc.label));
                                            }
                                        });
                                        ui.add_space(4.0);
                                    }
                                });
                        }
                    });
                }
            });
        } else {
            ui.label("Loading preview…");
        }

        if let Some(b) = roi_box {
            self.measure_roi(idx, b);
        }

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.strong(r.meta.telemetry_strip());
            ui.label(format!(
                "• {} ({}) • {}",
                r.meta.profile, r.meta.profile_source, r.decode
            ));
            for cause in &r.blur_causes {
                let bg = match cause {
                    crate::types::BlurCause::MotionBlur => Color32::from_rgb(190, 95, 30),
                    crate::types::BlurCause::GroupBlink | crate::types::BlurCause::Blink => {
                        Color32::from_rgb(195, 50, 55)
                    }
                    crate::types::BlurCause::LowContrast => Color32::from_rgb(110, 110, 130),
                    crate::types::BlurCause::OutOfFocus => Color32::from_rgb(165, 70, 50),
                };
                egui::Frame::none()
                    .fill(bg)
                    .rounding(4.0)
                    .inner_margin(egui::Margin::symmetric(6.0, 2.0))
                    .show(ui, |ui| {
                        ui.colored_label(Color32::WHITE, cause.as_str());
                    });
            }
        });
        ui.label(format!(
            "{} | Final: {} | AI: {} | {} | Burst: {} {}",
            r.file,
            r.final_status().display_label(),
            r.status.display_label(),
            r.mode.as_str(),
            if r.group.is_empty() { "—" } else { &r.group },
            r.burst_role
        ));
        ui.label(&r.reason);
    }

    fn render_gallery(&mut self, ui: &mut egui::Ui) {
        if self.results.is_empty() {
            ui.centered_and_justified(|ui| {
                ui.label("Scan a folder to browse the gallery.");
            });
            return;
        }
        let visible: Vec<usize> = self
            .results
            .iter()
            .enumerate()
            .filter(|(_, r)| self.matches_filter(r))
            .map(|(i, _)| i)
            .collect();
        let per_page = 20usize;
        let total_pages = visible.len().div_ceil(per_page).max(1);
        self.gallery_page = self.gallery_page.min(total_pages - 1);

        ui.horizontal(|ui| {
            ui.strong(format!(
                "Gallery • Page {}/{} ({} photos)",
                self.gallery_page + 1,
                total_pages,
                visible.len()
            ));
            if ui.button("Previous").clicked() {
                self.gallery_page = self.gallery_page.saturating_sub(1);
            }
            if ui.button("Next").clicked() {
                self.gallery_page = (self.gallery_page + 1).min(total_pages - 1);
            }
        });
        ui.separator();

        let start = self.gallery_page * per_page;
        let page_items: Vec<usize> = visible.into_iter().skip(start).take(per_page).collect();
        for &idx in &page_items {
            self.request_gallery_thumb(idx);
        }

        let mut select_and_loupe: Option<usize> = None;
        let mut manual_action: Option<(usize, Status)> = None;

        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Grid::new("gallery_grid")
                .num_columns(5)
                .spacing([10.0, 10.0])
                .show(ui, |ui| {
                    for (slot, &idx) in page_items.iter().enumerate() {
                        let r = &self.results[idx];
                        let col = status_color(r.final_status(), self.dark);
                        let frame = egui::Frame::none()
                            .stroke(Stroke::new(2.0_f32, col))
                            .inner_margin(4.0);
                        frame.show(ui, |ui| {
                            if let Some(tex) = self.gallery_thumbs.get(&idx) {
                                let sz = tex.size_vec2();
                                let s = (210.0 / sz.x.max(sz.y)).min(1.0);
                                if ui
                                    .add(egui::ImageButton::new((tex.id(), sz * s)))
                                    .clicked()
                                {
                                    select_and_loupe = Some(idx);
                                }
                            } else {
                                ui.allocate_exact_size(Vec2::new(210.0, 145.0), egui::Sense::hover());
                            }
                            ui.label(format!(
                                "{} • {}",
                                r.file,
                                r.final_status().display_label()
                            ));
                            ui.horizontal(|ui| {
                                if ui.small_button("K").clicked() {
                                    manual_action = Some((idx, Status::Sharp));
                                }
                                if ui.small_button("R").clicked() {
                                    manual_action = Some((idx, Status::Review));
                                }
                                if ui.small_button("X").clicked() {
                                    manual_action = Some((idx, Status::Blur));
                                }
                            });
                        });
                        if (slot + 1) % 5 == 0 {
                            ui.end_row();
                        }
                    }
                });
        });

        if let Some((idx, st)) = manual_action {
            self.apply_manual_inner(idx, Some(st), true);
        }
        if let Some(idx) = select_and_loupe {
            self.selected_idx = Some(idx);
            self.loupe_zoom = 1.0;
            self.loupe_pan = Vec2::ZERO;
            self.view_tab = ViewTab::Loupe;
        }
    }

    fn render_compare(&mut self, ui: &mut egui::Ui) {
        if self.results.len() < 2 {
            ui.centered_and_justified(|ui| {
                ui.label("Need at least 2 scanned photos to compare side-by-side.");
            });
            return;
        }
        let max_idx = self.results.len() - 1;
        self.compare_left = self.compare_left.min(max_idx);
        self.compare_right = self.compare_right.min(max_idx);

        ui.horizontal(|ui| {
            ui.checkbox(&mut self.compare_sync_eyes, "Sync to Primary Eyes")
                .on_hover_text("Automatically align primary eyes across both images and lock zoom/pan");
            if ui.button(format!("Reset Sync ({:.1}x)", self.compare_zoom)).clicked() {
                self.compare_zoom = 1.0;
                self.compare_pan = Vec2::ZERO;
            }
            if let Some(sel) = self.selected_idx {
                if ui.button("Compare Selected + Burst Pair").clicked() {
                    self.compare_left = sel;
                    let g = &self.results[sel].group;
                    self.compare_right = self
                        .results
                        .iter()
                        .enumerate()
                        .find(|(i, r)| *i != sel && !g.is_empty() && &r.group == g)
                        .map(|(i, _)| i)
                        .unwrap_or_else(|| (sel + 1) % self.results.len());
                    self.compare_zoom = 1.0;
                    self.compare_pan = Vec2::ZERO;
                }
            }
        });
        ui.separator();

        self.request_compare_slot(0, self.compare_left);
        self.request_compare_slot(1, self.compare_right);

        let avail_w = ((ui.available_width() - 24.0) * 0.5).max(200.0);
        let avail_h = (ui.available_height() - 110.0).max(200.0);

        ui.columns(2, |cols| {
            for slot in 0..2 {
                let idx_val = if slot == 0 {
                    &mut self.compare_left
                } else {
                    &mut self.compare_right
                };
                let cur_idx = *idx_val;
                let r_cur = self.results[cur_idx].clone();
                cols[slot].horizontal(|ui| {
                    egui::ComboBox::from_id_salt(format!("cmp_sel_{slot}"))
                        .selected_text(&r_cur.file)
                        .show_ui(ui, |ui| {
                            for (i, item) in self.results.iter().enumerate() {
                                ui.selectable_value(idx_val, i, &item.file);
                            }
                        });
                    ui.colored_label(
                        status_color(r_cur.final_status(), self.dark),
                        format!(
                            "{} • score {}",
                            r_cur.final_status().display_label(),
                            r_cur
                                .score
                                .map(|s| format!("{s:.2}"))
                                .unwrap_or_else(|| "—".into())
                        ),
                    );
                });
                if let Some(stex) = &self.compare_tex[slot] {
                    if stex.idx == cur_idx {
                        let ow = stex.orig_w as f32;
                        let oh = stex.orig_h as f32;
                        let (disp_w, disp_h) = fit_aspect_box(avail_w, avail_h, ow, oh);
                        let (cu, cv, eff_zoom) = if self.compare_sync_eyes {
                            let target_box = r_cur
                                .eyes
                                .iter()
                                .filter(|e| e.score.is_some())
                                .max_by(|a, b| a.score.unwrap_or(0.0).total_cmp(&b.score.unwrap_or(0.0)))
                                .map(|e| e.bbox)
                                .or_else(|| r_cur.boxes.first().copied());
                            if let Some(b) = target_box {
                                let u = ((b.left() + b.right()) as f32 * 0.5 / ow).clamp(0.05, 0.95);
                                let v = ((b.top() + b.bottom()) as f32 * 0.5 / oh).clamp(0.05, 0.95);
                                (u, v, self.compare_zoom.max(3.5))
                            } else {
                                (0.5, 0.5, self.compare_zoom)
                            }
                        } else {
                            (0.5, 0.5, self.compare_zoom)
                        };
                        let uv = synced_uv_rect(cu, cv, eff_zoom, self.compare_pan);
                        let (rect, resp) = cols[slot].allocate_exact_size(
                            Vec2::new(disp_w, disp_h),
                            egui::Sense::click_and_drag(),
                        );
                        cols[slot]
                            .painter()
                            .image(stex.texture.id(), rect, uv, Color32::WHITE);
                        if resp.hovered() {
                            let scroll = cols[slot].input(|i| i.smooth_scroll_delta.y);
                            if scroll.abs() > 0.1 {
                                let factor = (1.0 + scroll * 0.0025).clamp(0.75, 1.35);
                                self.compare_zoom = (self.compare_zoom * factor).clamp(1.0, 8.0);
                            }
                        }
                        if resp.dragged() {
                            let delta = resp.drag_delta();
                            self.compare_pan.x = (self.compare_pan.x
                                - delta.x / (rect.width().max(1.0) * eff_zoom))
                                .clamp(-0.48, 0.48);
                            self.compare_pan.y = (self.compare_pan.y
                                - delta.y / (rect.height().max(1.0) * eff_zoom))
                                .clamp(-0.48, 0.48);
                        }
                    } else {
                        cols[slot].label("Loading compare preview…");
                    }
                } else {
                    cols[slot].label("Loading compare preview…");
                }
                cols[slot].label(format!(
                    "{} • {} • {}",
                    r_cur.mode.as_str(),
                    r_cur.group,
                    r_cur.burst_role
                ));
                cols[slot].small(r_cur.meta.telemetry_strip());
                if !r_cur.blur_causes.is_empty() {
                    cols[slot].horizontal_wrapped(|ui| {
                        for c in &r_cur.blur_causes {
                            ui.colored_label(Color32::from_rgb(245, 130, 95), c.as_str());
                        }
                    });
                }
            }
        });
    }
}

fn fit_aspect_box(max_w: f32, max_h: f32, ow: f32, oh: f32) -> (f32, f32) {
    let aspect = (ow / oh.max(1.0)).max(0.1);
    let mut w = max_w;
    let mut h = w / aspect;
    if h > max_h {
        h = max_h;
        w = h * aspect;
    }
    (w.max(64.0), h.max(64.0))
}

fn synced_uv_rect(center_u: f32, center_v: f32, zoom: f32, pan: Vec2) -> Rect {
    let z = zoom.clamp(1.0, 12.0);
    let half = 0.5 / z;
    let cu = (center_u + pan.x).clamp(half, (1.0 - half).max(half));
    let cv = (center_v + pan.y).clamp(half, (1.0 - half).max(half));
    Rect::from_min_max(
        Pos2::new((cu - half).clamp(0.0, 1.0), (cv - half).clamp(0.0, 1.0)),
        Pos2::new((cu + half).clamp(0.0, 1.0), (cv + half).clamp(0.0, 1.0)),
    )
}

fn draw_rgb_histogram(ui: &mut egui::Ui, hist: &RgbHistogram, w: f32, h: f32) {
    ui.strong("RGB Histogram");
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 4.0, Color32::from_rgb(20, 22, 26));
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0_f32, Color32::from_gray(70)));

    let max_bin = hist
        .r
        .iter()
        .chain(hist.g.iter())
        .chain(hist.b.iter())
        .skip(2)
        .take(252)
        .copied()
        .max()
        .unwrap_or(1)
        .max(1) as f32;

    for (bins, col) in [
        (&hist.r, Color32::from_rgba_unmultiplied(235, 80, 80, 190)),
        (&hist.g, Color32::from_rgba_unmultiplied(80, 220, 110, 190)),
        (&hist.b, Color32::from_rgba_unmultiplied(90, 155, 250, 190)),
    ] {
        let mut pts = Vec::with_capacity(64);
        for step in 0..64 {
            let b0 = step * 4;
            let val = (bins[b0] + bins[b0 + 1] + bins[b0 + 2] + bins[b0 + 3]) as f32 * 0.25;
            let norm = (val / max_bin).clamp(0.0, 1.0).sqrt();
            let x = rect.left() + (step as f32 / 63.0) * rect.width();
            let y = rect.bottom() - norm * (rect.height() - 4.0) - 2.0;
            pts.push(Pos2::new(x, y));
        }
        painter.add(egui::Shape::line(pts, Stroke::new(1.5_f32, col)));
    }
    ui.small(format!(
        "Clip Hi {:.1}% • Lo {:.1}%",
        hist.highlight_clip_pct, hist.shadow_clip_pct
    ));
}
