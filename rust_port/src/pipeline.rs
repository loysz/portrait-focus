//! Streaming parallel scanning pipeline, crash-safe JSONL cache, smart burst winner,
//! and RAW decode benchmark.

use crate::detector::{analyze_pixels, reclassify, Detector};
use crate::image_io::{
    is_raw_path, read_captured, read_exif_metadata, read_for_scan, read_native, NativeImage,
};
use crate::learning::{photo_key, Learning};
use crate::metrics::eye::median_f64;
use crate::metrics::pixel::{global_focus, region_measure};
use crate::policy::v9;
use crate::types::{
    AiMode, EvalMode, PhotoResult, Status, CACHE_VERSION, EVIDENCE_VERSION, IMAGE_EXTS, OUT_DIR,
};
use crate::vision::VisionClient;
use chrono::NaiveDateTime;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Instant, UNIX_EPOCH};
use walkdir::WalkDir;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileKey {
    pub size: u64,
    pub mtime_ns: u128,
    pub gpu: bool,
    #[serde(default)]
    pub settings_hash: u64,
}

/// Deterministic FNV-1a 64-bit hash of the scan settings that affect raw/AI evidence.
pub fn compute_settings_hash(
    ai_mode: AiMode,
    turbo_preview: bool,
    vlm_model: &str,
    gpu: bool,
) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    };
    feed(&EVIDENCE_VERSION.to_le_bytes());
    feed(ai_mode.as_str().as_bytes());
    feed(&[turbo_preview as u8, gpu as u8]);
    if ai_mode != AiMode::Fast {
        feed(vlm_model.as_bytes());
    }
    h
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheEntry {
    pub key: FileKey,
    pub result: PhotoResult,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanCache {
    pub version: String,
    pub items: HashMap<String, CacheEntry>,
}

impl Default for ScanCache {
    fn default() -> Self {
        Self {
            version: CACHE_VERSION.to_string(),
            items: HashMap::new(),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct JsonlRecord {
    version: String,
    entry: CacheEntry,
}

pub fn load_cache(root: &Path) -> ScanCache {
    let dir = root.join(OUT_DIR);
    for name in ["scan_cache_v11.jsonl", "scan_cache_v10.jsonl"] {
        let jsonl_path = dir.join(name);
        if let Ok(file) = fs::File::open(&jsonl_path) {
            let mut items = HashMap::new();
            for line in BufReader::new(file).lines().map_while(Result::ok) {
                if line.trim().is_empty() {
                    continue;
                }
                if let Ok(rec) = serde_json::from_str::<JsonlRecord>(&line) {
                    items.insert(rec.entry.result.file.clone(), rec.entry);
                }
            }
            if !items.is_empty() {
                return ScanCache {
                    version: CACHE_VERSION.to_string(),
                    items,
                };
            }
        }
    }

    // Fallback: migrate legacy v5 JSON cache (preserving manual overrides)
    let legacy_path = dir.join("scan_cache_v5.json");
    if let Ok(txt) = fs::read_to_string(legacy_path) {
        if let Ok(c) = serde_json::from_str::<ScanCache>(&txt) {
            return c;
        }
    }
    ScanCache::default()
}

pub fn clear_cache(root: &Path) -> std::io::Result<()> {
    let dir = root.join(OUT_DIR);
    for name in [
        "scan_cache_v11.jsonl",
        "scan_cache_v11.tmp",
        "scan_cache_v10.jsonl",
        "scan_cache_v10.tmp",
        "scan_cache_v5.json",
    ] {
        let p = dir.join(name);
        if p.exists() {
            fs::remove_file(p)?;
        }
    }
    Ok(())
}

pub fn append_cache_entry(root: &Path, entry: &CacheEntry) -> std::io::Result<()> {
    let dir = root.join(OUT_DIR);
    fs::create_dir_all(&dir)?;
    let p = dir.join("scan_cache_v11.jsonl");
    let mut f = OpenOptions::new().create(true).append(true).open(p)?;
    let rec = JsonlRecord {
        version: CACHE_VERSION.to_string(),
        entry: entry.clone(),
    };
    let line = serde_json::to_string(&rec).map_err(std::io::Error::other)?;
    writeln!(f, "{line}")?;
    Ok(())
}

pub fn save_cache(root: &Path, cache: &ScanCache) -> std::io::Result<()> {
    let dir = root.join(OUT_DIR);
    fs::create_dir_all(&dir)?;
    let p = dir.join("scan_cache_v11.jsonl");
    let tmp = dir.join("scan_cache_v11.tmp");
    {
        let mut f = fs::File::create(&tmp)?;
        for entry in cache.items.values() {
            let rec = JsonlRecord {
                version: CACHE_VERSION.to_string(),
                entry: entry.clone(),
            };
            let line = serde_json::to_string(&rec).map_err(std::io::Error::other)?;
            writeln!(f, "{line}")?;
        }
    }
    fs::rename(&tmp, &p)?;
    Ok(())
}

pub fn file_key(path: &Path, gpu: bool, settings_hash: u64) -> std::io::Result<FileKey> {
    let meta = fs::metadata(path)?;
    let mtime_ns = meta
        .modified()?
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    Ok(FileKey {
        size: meta.len(),
        mtime_ns,
        gpu,
        settings_hash,
    })
}

/// Instant session restore for GUI/reopen: loads valid cached `v11` entries matching path, size,
/// mtime, and settings hash without rescanning unchanged files, restoring manual decisions too.
#[allow(clippy::too_many_arguments)]
pub fn restore_session_from_cache(
    root: &Path,
    recursive: bool,
    settings_hash: u64,
    low: f64,
    high: f64,
    adaptive: bool,
    blink_review: bool,
    blink_reject: bool,
) -> Option<(Vec<PhotoResult>, ScanCache, usize)> {
    let paths = image_paths(root, recursive);
    if paths.is_empty() {
        return None;
    }
    let cache = load_cache(root);
    if cache.items.is_empty() {
        return None;
    }
    let mut restored = Vec::new();
    for p in &paths {
        let rel = p
            .strip_prefix(root)
            .unwrap_or(p)
            .to_string_lossy()
            .replace('\\', "/");
        let Ok(key) = file_key(p, false, settings_hash) else {
            continue;
        };
        if let Some(entry) = cache.items.get(&rel) {
            if entry.key == key && entry.result.evidence_version == EVIDENCE_VERSION {
                let mut r = entry.result.clone();
                if r.status != Status::Error {
                    r.adaptive = adaptive;
                    r.blink_review = blink_review;
                    r.blink_reject = blink_reject;
                    reclassify(&mut r, low, high);
                    r.cache_hit = true;
                }
                restored.push(r);
            }
        }
    }
    if restored.is_empty() {
        return None;
    }
    group_bursts(&mut restored);
    Some((restored, cache, paths.len()))
}

pub fn image_paths(root: &Path, recursive: bool) -> Vec<PathBuf> {
    let max_depth = if recursive { usize::MAX } else { 1 };
    let mut paths: Vec<PathBuf> = WalkDir::new(root)
        .max_depth(max_depth)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .filter(|p| {
            let ext_ok = p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| IMAGE_EXTS.contains(&e.to_ascii_lowercase().as_str()));
            if !ext_ok {
                return false;
            }
            if let Ok(rel) = p.strip_prefix(root) {
                !rel.components().any(|c| {
                    let s = c.as_os_str().to_string_lossy();
                    s == OUT_DIR || s == "_subject_blur_results"
                })
            } else {
                true
            }
        })
        .collect();
    paths.sort_by_key(|a| a.to_string_lossy().to_ascii_lowercase());
    paths
}

fn compute_burst_score(r: &PhotoResult) -> f64 {
    let eye_part = r.score.unwrap_or(0.0);
    let native_scores: Vec<f64> = r.native.iter().filter_map(|m| m.score).collect();
    let native_med = median_f64(&native_scores).unwrap_or(1.0);
    let blink_pen = if r
        .flags
        .iter()
        .any(|f| f.starts_with("Likely both eyes closed"))
    {
        50.0
    } else {
        0.0
    };
    let motion_pen = if r.flags.iter().any(|f| f.starts_with("Possible motion blur")) {
        20.0
    } else {
        0.0
    };
    ((eye_part + (native_med - 1.0) * 5.0 - blink_pen - motion_pen) * 100.0).round() / 100.0
}

/// Smart Burst Winner grouping: groups consecutive shots within 3s (8s span) & pHash distance <= 8,
/// computes per-shot `burst_score`, crowns #1 `Winner` (`best = "Suggested best"`), and marks
/// remaining sharp shots in the burst as `Duplicate`.
pub fn group_bursts(results: &mut [PhotoResult]) {
    for r in results.iter_mut() {
        r.group.clear();
        r.best.clear();
        r.burst_role.clear();
        r.burst_score = None;
    }

    type BurstItem = (usize, NaiveDateTime, String, u64, Option<u64>);

    let mut ordered: Vec<BurstItem> = results
        .iter()
        .enumerate()
        .filter_map(|(i, r)| {
            let fp = r.fingerprint?;
            let dt = NaiveDateTime::parse_from_str(&r.captured, "%Y-%m-%dT%H:%M:%S").ok()?;
            Some((i, dt, r.file.clone(), fp, r.phash))
        })
        .collect();

    ordered.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)));

    let mut groups: Vec<Vec<BurstItem>> = Vec::new();
    for item in ordered {
        if let Some(last_group) = groups.last_mut() {
            let prev = last_group.last().unwrap();
            let first = last_group.first().unwrap();
            let dt = (item.1 - prev.1).num_milliseconds() as f64 / 1000.0;
            let span = (item.1 - first.1).num_milliseconds() as f64 / 1000.0;
            let same_dir = Path::new(&item.2).parent() == Path::new(&prev.2).parent();
            let dist_prev = (item.3 ^ prev.3).count_ones();
            let dist_first = (item.3 ^ first.3).count_ones();
            let phash_ok = match (item.4, prev.4) {
                (Some(a), Some(b)) => (a ^ b).count_ones() <= 6,
                _ => true,
            };
            let tight_burst = (0.0..=3.0).contains(&dt)
                && span <= 8.0
                && dist_prev <= 8
                && dist_first <= 10;
            // Czkawka-inspired perceptual hash grouping handles variable shutter intervals
            let perceptual_burst = (0.0..=8.0).contains(&dt)
                && span <= 20.0
                && dist_prev <= 5
                && dist_first <= 7
                && phash_ok;
            if same_dir && (tight_burst || perceptual_burst) {
                last_group.push(item);
                continue;
            }
        }
        groups.push(vec![item]);
    }

    let mut n = 0usize;
    for group in groups {
        if group.len() < 2 {
            continue;
        }
        n += 1;
        let label = format!("B{n:03}");
        for &(idx, _, _, _, _) in &group {
            results[idx].group = label.clone();
            results[idx].burst_score = Some(compute_burst_score(&results[idx]));
        }
        let eligible: Vec<(usize, f64, EvalMode)> = group
            .iter()
            .filter_map(|&(idx, _, _, _, _)| {
                let r = &results[idx];
                (r.final_status() == Status::Sharp)
                    .then(|| (idx, r.burst_score.unwrap_or(0.0), r.mode))
            })
            .collect();
        if !eligible.is_empty() {
            let first_mode = eligible[0].2;
            if eligible.iter().all(|&(_, _, m)| m == first_mode) {
                if let Some(&(best_idx, _, _)) =
                    eligible.iter().max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    for &(idx, _, _) in &eligible {
                        if idx == best_idx {
                            results[idx].best = "Suggested best".to_string();
                            results[idx].burst_role = "Winner".to_string();
                        } else {
                            results[idx].burst_role = "Duplicate".to_string();
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScanConfig {
    pub root: PathBuf,
    pub recursive: bool,
    pub gpu: bool,
    pub low: f64,
    pub high: f64,
    pub workers: usize,
    pub ai_mode: AiMode,
    pub scan_limit: Option<usize>,
    pub reuse_cache: bool,
    pub adaptive: bool,
    pub blink_review: bool,
    pub blink_reject: bool,
    pub learning_apply: bool,
    pub turbo_preview: bool,
    pub vlm_model: String,
}

#[derive(Debug, Clone)]
pub struct ScanOutput {
    pub results: Vec<PhotoResult>,
    pub cache: ScanCache,
    pub available_photos: usize,
    pub wall_seconds: f64,
    pub performance: serde_json::Value,
    pub device_label: String,
    pub warning: String,
}

pub enum ScanEvent {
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
}

enum StreamItem {
    Cached {
        idx: usize,
        result: Box<PhotoResult>,
    },
    Analyzed {
        idx: usize,
        path: PathBuf,
        key: FileKey,
        native: NativeImage,
        display: image::RgbImage,
        result: Box<PhotoResult>,
        old: Option<Box<PhotoResult>>,
        elapsed_so_far: f64,
    },
    Error {
        idx: usize,
        result: Box<PhotoResult>,
    },
}

pub fn run_scan(
    cfg: &ScanConfig,
    detector: &dyn Detector,
    learning: &mut Learning,
    cancel: Option<&AtomicBool>,
    mut on_event: Option<&mut dyn FnMut(ScanEvent)>,
) -> Result<ScanOutput, String> {
    let t_start = Instant::now();
    let settings_hash = compute_settings_hash(cfg.ai_mode, cfg.turbo_preview, &cfg.vlm_model, cfg.gpu);
    let mut cache = if cfg.reuse_cache {
        load_cache(&cfg.root)
    } else {
        ScanCache::default()
    };
    let mut paths = image_paths(&cfg.root, cfg.recursive);
    let available_photos = paths.len();
    if let Some(lim) = cfg.scan_limit {
        paths.truncate(lim);
    }
    if paths.is_empty() {
        return Err("No supported photos found.".to_string());
    }

    if let Some(cb) = on_event.as_mut() {
        cb(ScanEvent::Setup {
            total: paths.len(),
            device: detector.device_name().to_string(),
            warning: detector.warning().to_string(),
        });
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.workers.max(1))
        .build()
        .map_err(|e| e.to_string())?;

    let mut vlm = VisionClient::with_model(&cfg.vlm_model);
    let total = paths.len();
    let mut indexed_results: Vec<(usize, PhotoResult)> = Vec::with_capacity(total);
    let cache_snapshot = &cache.items;
    let mut new_entries: Vec<(String, CacheEntry)> = Vec::new();

    let (tx, rx) = mpsc::sync_channel::<StreamItem>(cfg.workers.max(2) * 2);

    std::thread::scope(|s| {
        s.spawn(move || {
            pool.install(|| {
                paths
                    .par_iter()
                    .enumerate()
                    .for_each_with(tx, |sender, (idx, p)| {
                        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                            return;
                        }
                        let t0 = Instant::now();
                        let rel = p
                            .strip_prefix(&cfg.root)
                            .unwrap_or(p)
                            .to_string_lossy()
                            .replace('\\', "/");
                        let key = match file_key(p, cfg.gpu, settings_hash) {
                            Ok(k) => k,
                            Err(e) => {
                                let mut err = PhotoResult::new(&rel);
                                err.status = Status::Error;
                                err.reason = e.to_string();
                                let _ = sender.send(StreamItem::Error {
                                    idx,
                                    result: Box::new(err),
                                });
                                return;
                            }
                        };

                        let cached_entry = cache_snapshot.get(&rel);
                        let mut old_match = None;
                        if let Some(entry) = cached_entry {
                            if entry.key == key {
                                let r = &entry.result;
                                let vlm_unavail = r
                                    .scene
                                    .vlm
                                    .as_ref()
                                    .is_some_and(|v| v.state == "unavailable");
                                let mode_ok = r.scene.ai_mode == Some(cfg.ai_mode);
                                let decode_ok = if is_raw_path(p) {
                                    if cfg.turbo_preview {
                                        r.decode == "Turbo RAW Preview"
                                            || r.decode == "Turbo NEF Preview"
                                            || r.decode == "16-bit fast RAW"
                                    } else {
                                        r.decode != "Turbo NEF Preview"
                                            && r.decode != "Turbo RAW Preview"
                                    }
                                } else {
                                    true
                                };
                                if cfg.reuse_cache
                                    && r.evidence_version == EVIDENCE_VERSION
                                    && mode_ok
                                    && decode_ok
                                    && !vlm_unavail
                                {
                                    let _ = sender.send(StreamItem::Cached {
                                        idx,
                                        result: Box::new(r.clone()),
                                    });
                                    return;
                                }
                                old_match = Some(Box::new(r.clone()));
                            } else if entry.key.size == key.size
                                && entry.key.mtime_ns == key.mtime_ns
                            {
                                old_match = Some(Box::new(entry.result.clone()));
                            }
                        }

                        let t_dec = Instant::now();
                        let (native, decode_label) = match read_for_scan(p, cfg.turbo_preview) {
                            Ok(pair) => pair,
                            Err(e) => {
                                let mut err = PhotoResult::new(&rel);
                                err.status = Status::Error;
                                err.reason = format!("Decode error: {e}");
                                let _ = sender.send(StreamItem::Error {
                                    idx,
                                    result: Box::new(err),
                                });
                                return;
                            }
                        };
                        let decode_secs = t_dec.elapsed().as_secs_f64();

                        let display = native.to_display_rgb();
                        let t_ai = Instant::now();
                        let mut r = analyze_pixels(
                            &display,
                            &rel,
                            detector,
                            cfg.low,
                            cfg.high,
                            Some(&native),
                            None,
                        );
                        let ai_elapsed = t_ai.elapsed().as_secs_f64();

                        let t_meta = Instant::now();
                        r.meta = read_exif_metadata(p);
                        let meta_elapsed = t_meta.elapsed().as_secs_f64();

                        r.captured = read_captured(p);
                        r.decode = decode_label.to_string();
                        r.timings
                            .insert("decode".into(), (decode_secs * 10000.0).round() / 10000.0);
                        r.timings.insert(
                            "legacy_detection_and_focus".into(),
                            (ai_elapsed * 10000.0).round() / 10000.0,
                        );
                        r.timings.insert(
                            "metadata".into(),
                            (meta_elapsed * 10000.0).round() / 10000.0,
                        );
                        r.evidence_version = EVIDENCE_VERSION;

                        if let Some(old_r) = old_match.as_ref() {
                            r.manual = old_r.manual;
                            if old_r.manual_region {
                                if let Some(reg) = old_r.regions.first() {
                                    r.regions = vec![region_measure(
                                        &native,
                                        reg.bbox,
                                        "Manual subject",
                                        70.0,
                                        false,
                                    )];
                                    r.manual_region = true;
                                    r.mode = EvalMode::ManualRegion;
                                }
                            }
                        }

                        r.scene.ai_mode = Some(cfg.ai_mode);
                        r.scene.engine = 9;
                        r.adaptive = cfg.adaptive;
                        r.blink_review = cfg.blink_review;
                        r.blink_reject = cfg.blink_reject;
                        reclassify(&mut r, cfg.low, cfg.high);

                        let _ = sender.send(StreamItem::Analyzed {
                            idx,
                            path: p.clone(),
                            key,
                            native,
                            display,
                            result: Box::new(r),
                            old: old_match,
                            elapsed_so_far: t0.elapsed().as_secs_f64(),
                        });
                    });
            });
        });

        for (i, item) in rx.into_iter().enumerate() {
            let done_cnt = i + 1;
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            let t_cons = Instant::now();
            let (idx, r) = match item {
                StreamItem::Error { idx, result } => (idx, *result),
                StreamItem::Cached { idx, mut result } => {
                    if result.status != Status::Error {
                        result.adaptive = cfg.adaptive;
                        result.blink_review = cfg.blink_review;
                        result.blink_reject = cfg.blink_reject;
                        result.learning_apply = cfg.learning_apply;
                        if let Ok(pk) = photo_key(&cfg.root, &result) {
                            result.learned = learning.suggest(&pk, &result);
                        }
                        reclassify(&mut result, cfg.low, cfg.high);
                        result.cache_hit = true;
                        result.scan_seconds =
                            (t_cons.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
                    }
                    (idx, *result)
                }
                StreamItem::Analyzed {
                    idx,
                    path: _path,
                    key,
                    native,
                    display,
                    result,
                    old,
                    elapsed_so_far,
                } => {
                    let mut r = *result;
                    let (actual_low, actual_high) = if r.adaptive {
                        crate::image_io::profile_cutoffs(&r.meta, cfg.low, cfg.high)
                    } else {
                        (cfg.low, cfg.high)
                    };

                    let t_vlm = Instant::now();
                    let prior = old
                        .as_ref()
                        .filter(|o| {
                            cfg.reuse_cache
                                && matches!(o.evidence_version, 3..=6)
                                && o.scene.ai_mode == Some(cfg.ai_mode)
                        })
                        .and_then(|o| o.scene.vlm.clone());

                    let prior_ok = prior.as_ref().is_some_and(|v| v.state == "ok");
                    if !r.manual_region
                        && (v9::needs_vision(&r, cfg.ai_mode, actual_low, actual_high)
                            || (cfg.ai_mode != AiMode::Fast && prior_ok))
                    {
                        if let Some(cb) = on_event.as_mut() {
                            cb(ScanEvent::AiWork {
                                file: r.file.clone(),
                            });
                        }
                        r.scene.vlm_called_this_scan = !prior_ok;
                        let mut v = if prior_ok {
                            prior.unwrap()
                        } else {
                            vlm.inspect(&display)
                        };
                        if v.state == "ok" && v.certain {
                            v.measurements = v
                                .regions
                                .iter()
                                .enumerate()
                                .map(|(j, m)| {
                                    region_measure(
                                        &native,
                                        m.bbox,
                                        &format!("AI region {}: {}", j + 1, m.label),
                                        70.0,
                                        true,
                                    )
                                })
                                .collect();
                        }
                        r.scene.vlm = Some(v);
                    }
                    r.timings.insert(
                        "local_vision".into(),
                        (t_vlm.elapsed().as_secs_f64() * 10000.0).round() / 10000.0,
                    );

                    if !r.manual_region
                        && v9::classify(&r, actual_low, actual_high).0 == Status::Review
                        && v9::face_evidence(&r).is_none()
                        && !r
                            .eyes
                            .iter()
                            .any(|e| e.score.is_some_and(|sc| sc >= actual_low))
                    {
                        let tg = Instant::now();
                        r.scene.global_focus = global_focus(&native);
                        r.timings.insert(
                            "global_focus".into(),
                            (tg.elapsed().as_secs_f64() * 10000.0).round() / 10000.0,
                        );
                    }

                    r.adaptive = cfg.adaptive;
                    r.blink_review = cfg.blink_review;
                    r.blink_reject = cfg.blink_reject;
                    r.learning_apply = cfg.learning_apply;
                    reclassify(&mut r, cfg.low, cfg.high);
                    r.cache_hit = false;
                    r.scan_seconds = ((elapsed_so_far + t_cons.elapsed().as_secs_f64()) * 1000.0)
                        .round()
                        / 1000.0;

                    if let Ok(pk) = photo_key(&cfg.root, &r) {
                        if r.manual.is_some() {
                            let _ = learning.record(&pk, &r);
                        }
                        r.learned = learning.suggest(&pk, &r);
                    }
                    reclassify(&mut r, cfg.low, cfg.high);

                    if r.status != Status::Error {
                        let entry = CacheEntry {
                            key,
                            result: r.clone(),
                        };
                        let _ = append_cache_entry(&cfg.root, &entry);
                        new_entries.push((r.file.clone(), entry));
                    }
                    (idx, r)
                }
            };

            if let Some(cb) = on_event.as_mut() {
                cb(ScanEvent::Progress {
                    done: done_cnt,
                    total,
                    result: Box::new(r.clone()),
                });
            }
            indexed_results.push((idx, r));
        }
    });

    for (k, entry) in new_entries {
        cache.items.insert(k, entry);
    }
    indexed_results.sort_by_key(|(idx, _)| *idx);
    let mut results: Vec<PhotoResult> = indexed_results.into_iter().map(|(_, r)| r).collect();

    group_bursts(&mut results);
    let _ = save_cache(&cfg.root, &cache);
    let wall_seconds = (t_start.elapsed().as_secs_f64() * 100.0).round() / 100.0;
    let perf = serde_json::json!({
        "wall_seconds": wall_seconds,
        "photos": results.len(),
        "workers": cfg.workers,
        "ai_mode": cfg.ai_mode.as_str(),
        "turbo_preview": cfg.turbo_preview,
        "vlm_model": cfg.vlm_model,
        "cache_hits": results.iter().filter(|r| r.cache_hit).count(),
        "requested_photos": total,
        "available_photos": available_photos,
        "sample_limit": cfg.scan_limit,
        "complete": results.len() == available_photos,
        "sample_complete": results.len() == total,
        "vlm_calls_this_scan": v9::summary(&results).vlm_calls_this_scan,
    });

    Ok(ScanOutput {
        results,
        cache,
        available_photos,
        wall_seconds,
        performance: perf,
        device_label: detector.device_name().to_string(),
        warning: detector.warning().to_string(),
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkRow {
    pub workers: usize,
    pub photos: usize,
    pub errors: usize,
    pub seconds: f64,
    pub photos_per_second: f64,
}

/// Port of `pro_features.benchmark(paths, decode, workers=(1,2,4,6,8))`.
pub fn benchmark_decode(
    paths: &[PathBuf],
    workers: &[usize],
    cancel: Option<&AtomicBool>,
) -> Vec<BenchmarkRow> {
    let mut report = Vec::new();
    for &w in workers {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(w.max(1)).build() else {
            continue;
        };
        let t0 = Instant::now();
        let outcomes: Vec<bool> = pool.install(|| {
            paths
                .par_iter()
                .map(|p| {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        return false;
                    }
                    read_native(p).is_ok()
                })
                .collect()
        });
        let elapsed = t0.elapsed().as_secs_f64();
        let n = outcomes.iter().filter(|&&ok| ok).count();
        let errors = outcomes.len().saturating_sub(n);
        report.push(BenchmarkRow {
            workers: w,
            photos: n,
            errors,
            seconds: (elapsed * 1000.0).round() / 1000.0,
            photos_per_second: ((n as f64 / elapsed.max(0.0001)) * 1000.0).round() / 1000.0,
        });
    }
    report
}
