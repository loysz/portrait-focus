use image::RgbImage;
use portrait_focus::detector::{analyze_pixels, DetectedFace, DetectedObject, Detector, DetectionOutput};
use portrait_focus::export::{
    import_labels, write_or_merge_xmp, write_results, write_xmp, xmp_keywords_for, ExportCopyMode,
};
use portrait_focus::image_io::{
    decode_jpeg_fast, extract_embedded_jpeg_bytes, hash_image, lens_profile, phash_image,
    profile_cutoffs, read_native, read_preview_rgb, resize_rgb_simd, NativeImage,
};
use portrait_focus::learning::{auto_calibrate, Learning};
use portrait_focus::metrics::edge::{gaussian_blur_f32, summary, widths};
use portrait_focus::metrics::eye::{
    classify_eyes, estimate_blink_prob, measure_eye, LEFT_EYE_INDICES, RIGHT_EYE_INDICES,
};
use portrait_focus::metrics::pixel::{
    apply_clipping_overlay, apply_focus_peaking, compute_rgb_histogram, diagnose_blur_causes,
    pixel_features, region_measure, tiles_for,
};
use portrait_focus::pipeline::{
    append_cache_entry, clear_cache, compute_settings_hash, file_key, group_bursts, load_cache,
    restore_session_from_cache, save_cache, CacheEntry, FileKey, ScanCache,
};
use portrait_focus::policy::{v8, v9};
use portrait_focus::types::{
    AiMode, BlurCause, Box2D, EdgeSummary, ExifMeta, Eye, PhotoResult, PixelFeatures,
    RegionMeasurement, SceneKind, Status, VlmKind, VlmRegion, VlmResponse, EVIDENCE_VERSION,
};
use portrait_focus::vision::parse_vlm_response;
use serde_json::json;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "portrait_focus_test_{name}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn edge_sharp_vs_blurred_and_flat() {
    let w = 64usize;
    let h = 64usize;
    // Sharp step edge
    let mut sharp = vec![20.0_f32; w * h];
    for y in 0..h {
        for x in (w / 2)..w {
            sharp[y * w + x] = 220.0;
        }
    }
    let sharp_widths = widths(&sharp, w, h);
    assert!(!sharp_widths.is_empty(), "sharp step edge should produce widths");
    let s_sum = summary(&sharp_widths);
    assert!(s_sum.count > 0);
    assert!(s_sum.p25.unwrap() < 3.5);

    // Heavily blurred edge
    let blurred = gaussian_blur_f32(&sharp, w, h, 3.2);
    let blur_widths = widths(&blurred, w, h);
    assert!(!blur_widths.is_empty(), "blurred edge should still be measured");
    let b_sum = summary(&blur_widths);
    assert!(
        b_sum.p25.unwrap() > s_sum.p25.unwrap(),
        "blurred p25 ({:?}) should exceed sharp p25 ({:?})",
        b_sum.p25,
        s_sum.p25
    );

    // Flat tile yields empty
    let flat = vec![128.0_f32; w * h];
    assert!(widths(&flat, w, h).is_empty());
}

fn make_eye_landmarks(cx: f64, cy: f64, ew: f64) -> Vec<(f64, f64)> {
    let mut lms = vec![(0.0, 0.0); 468];
    // Right eye corners and vertical aperture
    lms[RIGHT_EYE_INDICES[0]] = (cx - ew * 0.5, cy);
    lms[RIGHT_EYE_INDICES[1]] = (cx + ew * 0.5, cy);
    lms[RIGHT_EYE_INDICES[2]] = (cx, cy - ew * 0.16);
    lms[RIGHT_EYE_INDICES[3]] = (cx, cy + ew * 0.16);
    for &idx in &RIGHT_EYE_INDICES[4..] {
        lms[idx] = (cx, cy);
    }
    // Left eye (shifted)
    let lcx = cx + ew * 2.0;
    lms[LEFT_EYE_INDICES[0]] = (lcx - ew * 0.5, cy);
    lms[LEFT_EYE_INDICES[1]] = (lcx + ew * 0.5, cy);
    lms[LEFT_EYE_INDICES[2]] = (lcx, cy - ew * 0.16);
    lms[LEFT_EYE_INDICES[3]] = (lcx, cy + ew * 0.16);
    for &idx in &LEFT_EYE_INDICES[4..] {
        lms[idx] = (lcx, cy);
    }
    lms
}

#[test]
fn eye_sharp_vs_blurred_and_guards() {
    let mut img = RgbImage::from_pixel(400, 300, image::Rgb([210, 210, 210]));
    // Draw a crisp iris/pupil pattern centered at (120, 150)
    for y in 130..170 {
        for x in 90..150 {
            let dx = x as f64 - 120.0;
            let dy = y as f64 - 150.0;
            let r = (dx * dx + dy * dy).sqrt();
            let val = if r < 8.0 {
                20u8
            } else if r < 16.0 {
                if ((x + y) % 2) == 0 { 160u8 } else { 70u8 }
            } else {
                220u8
            };
            img.put_pixel(x, y, image::Rgb([val, val, val]));
        }
    }
    let lms = make_eye_landmarks(120.0, 150.0, 64.0);
    let sharp_eye = measure_eye(&img, &lms, "right", Some(0.1));
    assert!(sharp_eye.score.is_some(), "expected valid sharp eye score, got {:?}", sharp_eye);
    assert!(sharp_eye.score.unwrap() > 10.0);

    // Small eye (<22px) rejected
    let small_lms = make_eye_landmarks(120.0, 150.0, 16.0);
    let small_eye = measure_eye(&img, &small_lms, "right", Some(0.1));
    assert!(small_eye.score.is_none());
    assert!(small_eye.reason.contains("too small"));

    // Closed eye (blink >= 0.65) rejected
    let closed_eye = measure_eye(&img, &lms, "right", Some(0.9));
    assert!(closed_eye.score.is_none());
    assert!(closed_eye.reason.contains("closed"));

    // Classify eyes
    let (st, sc, _) = classify_eyes(&[sharp_eye], 1, 3.0, 10.0);
    assert_eq!(st, Status::Sharp);
    assert!(sc.unwrap() > 10.0);
}

#[test]
fn v9_assignment_and_overlap() {
    let people = vec![Box2D::new(0, 0, 100, 200), Box2D::new(90, 0, 200, 200)];
    let faces = vec![Box2D::new(20, 10, 60, 50), Box2D::new(130, 10, 170, 50)];
    let map = v9::assignment(&faces, &people).unwrap();
    assert_eq!(map, vec![0, 1]);

    // Ambiguous overlap where one face fits both people equally
    let ambig = vec![Box2D::new(92, 10, 98, 50)];
    assert!(v9::assignment(&ambig, &people).is_none());
}

fn make_region(label: &str, bbox: Box2D, score: f64, tiles: usize, p25: Option<f64>, med: Option<f64>) -> RegionMeasurement {
    RegionMeasurement {
        label: label.to_string(),
        bbox,
        score: Some(score),
        tiles,
        reason: String::new(),
        edge: p25.map(|p| EdgeSummary {
            count: 24,
            p25: Some(p),
            median: med,
        }),
    }
}

#[test]
fn v9_state_and_classify_portrait_group_and_whole_soft() {
    let b1 = Box2D::new(20, 10, 80, 70);
    let p1 = Box2D::new(0, 0, 120, 300);

    // Sharp portrait
    let mut r = PhotoResult::new("p1.nef");
    r.faces = 1;
    r.boxes = vec![b1];
    r.native = vec![make_region("Subject 1", b1, 1.35, 6, Some(2.4), Some(3.2))];
    r.eyes = vec![Eye {
        side: "Face 1 right".into(),
        bbox: Box2D::new(30, 20, 50, 30),
        score: Some(15.0),
        width: 70.0,
        blink: Some(0.05),
        reason: String::new(),
    }];
    r.scene.kind = SceneKind::People;
    r.scene.people_boxes = vec![p1];
    r.scene.face_fraction = 0.08;
    r.scene.engine = 9;
    let (st, _, _) = v9::classify(&r, 3.0, 10.0);
    assert_eq!(st, Status::Sharp);
    assert!(!v9::needs_vision(&r, AiMode::SmartHybrid, 3.0, 10.0));
    assert!(v9::needs_vision(&r, AiMode::DeepAi, 3.0, 10.0));
    assert!(!v9::needs_vision(&r, AiMode::Fast, 3.0, 10.0));

    // Blurred portrait
    let mut rb = PhotoResult::new("p2.nef");
    rb.faces = 1;
    rb.boxes = vec![b1];
    rb.native = vec![make_region("Subject 1", b1, 1.04, 6, Some(5.2), Some(6.0))];
    rb.eyes = vec![Eye {
        side: "Face 1 right".into(),
        bbox: Box2D::new(30, 20, 50, 30),
        score: Some(1.2),
        width: 70.0,
        blink: Some(0.05),
        reason: String::new(),
    }];
    rb.scene.kind = SceneKind::People;
    rb.scene.people_boxes = vec![p1];
    rb.scene.engine = 9;
    let (stb, _, _) = v9::classify(&rb, 3.0, 10.0);
    assert_eq!(stb, Status::Blur);

    // Whole-frame fallback softness (16 cells)
    let mut rw = PhotoResult::new("whole_soft.nef");
    rw.scene.kind = SceneKind::Unverified;
    rw.scene.global_focus = (0..16)
        .map(|i| make_region("Full-frame cell", Box2D::new(i, 0, i + 50, 50), 1.05, 4, Some(5.0), Some(6.0)))
        .collect();
    let (stw, _, _) = v9::classify(&rw, 3.0, 10.0);
    assert_eq!(stw, Status::Blur);

    // VLM-only face fallback when local face detector finds 0 faces
    let mut rv = PhotoResult::new("vlm_fallback.nef");
    rv.faces = 0;
    rv.scene.kind = SceneKind::Unverified;
    rv.scene.vlm = Some(VlmResponse {
        state: "ok".into(),
        kind: Some(VlmKind::Portrait),
        certain: true,
        regions: vec![VlmRegion {
            label: "subject face".into(),
            bbox: b1,
        }],
        measurements: vec![make_region("AI region 1: subject face", b1, 1.45, 8, Some(2.9), Some(3.6))],
        model: Some("qwen3-vl:4b-instruct-q4_K_M".into()),
        error: None,
    });
    let (stv, _, _) = v9::classify(&rv, 3.0, 10.0);
    assert_eq!(stv, Status::Sharp);
}

#[test]
fn v8_compatibility_policy() {
    let b1 = Box2D::new(20, 10, 80, 70);
    let p1 = Box2D::new(0, 0, 120, 300);
    let mut r = PhotoResult::new("legacy.nef");
    r.faces = 1;
    r.boxes = vec![b1];
    r.native = vec![make_region("Subject 1", b1, 1.35, 6, None, None)];
    r.eyes = vec![Eye {
        side: "Face 1 right".into(),
        bbox: Box2D::new(30, 20, 50, 30),
        score: Some(14.0),
        width: 70.0,
        blink: Some(0.05),
        reason: String::new(),
    }];
    r.scene.kind = SceneKind::People;
    r.scene.people_boxes = vec![p1];
    v8::decide(&mut r, 3.0, 10.0);
    assert_eq!(r.status, Status::Sharp);

    let mut rw = PhotoResult::new("legacy_soft.nef");
    rw.scene.global_focus = (0..16)
        .map(|i| make_region("Full-frame cell", Box2D::new(i, 0, i + 50, 50), 1.05, 4, None, None))
        .collect();
    assert!(v8::whole_soft(&rw.scene));
    v8::decide(&mut rw, 3.0, 10.0);
    assert_eq!(rw.status, Status::Blur);
}

#[test]
fn vision_parse_validation() {
    let ok = json!({
        "kind": "portrait",
        "certain": true,
        "regions": [{"label": "bride face", "box": [200, 150, 450, 450]}]
    });
    let parsed = parse_vlm_response(&ok, 1000, 1000).unwrap();
    assert!(parsed.certain);
    assert_eq!(parsed.kind, Some(VlmKind::Portrait));
    assert_eq!(parsed.regions[0].bbox, Box2D::new(200, 150, 450, 450));

    // Portrait with 2 regions downgrades certain to false
    let multi = json!({
        "kind": "portrait",
        "certain": true,
        "regions": [
            {"label": "face 1", "box": [100, 100, 250, 250]},
            {"label": "face 2", "box": [500, 100, 650, 250]}
        ]
    });
    let parsed_multi = parse_vlm_response(&multi, 1000, 1000).unwrap();
    assert!(!parsed_multi.certain);

    // Too small region (<48px) rejected
    let tiny = json!({
        "kind": "portrait",
        "certain": true,
        "regions": [{"label": "tiny", "box": [100, 100, 120, 120]}]
    });
    assert!(parse_vlm_response(&tiny, 1000, 1000).is_err());
}

#[test]
fn learning_knn_and_persistence() {
    let dir = temp_dir("learning");
    let path = dir.join("learning.json");
    let mut learn = Learning::load(&path);

    let make_res = |eye: f64, sub: f64, bg: f64, manual: Status| {
        let mut r = PhotoResult::new("f.nef");
        r.manual = Some(manual);
        r.meta.profile = "YN 35mm f/2".into();
        r.eyes = vec![Eye {
            side: "Face 1 right".into(),
            bbox: Box2D::default(),
            score: Some(eye),
            width: 60.0,
            blink: None,
            reason: String::new(),
        }];
        r.native = vec![make_region("Subject 1", Box2D::default(), sub, 4, None, None)];
        r.background = vec![make_region("Outside", Box2D::default(), bg, 4, None, None)];
        r
    };

    for i in 0..5 {
        let rs = make_res(14.0, 1.35, 1.10, Status::Sharp);
        learn.record(&format!("s{i}"), &rs).unwrap();
        let rb = make_res(1.2, 1.05, 1.30, Status::Blur);
        learn.record(&format!("b{i}"), &rb).unwrap();
    }

    let query_sharp = make_res(14.2, 1.35, 1.10, Status::Review);
    assert_eq!(learn.suggest("q1", &query_sharp), Some(Status::Sharp));

    let reloaded = Learning::load(&path);
    assert_eq!(reloaded.rows.len(), 10);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn export_xmp_and_import_labels() {
    let dir = temp_dir("xmp");
    let xmp_path = dir.join("test.xmp");
    write_xmp(&xmp_path, Status::Sharp).unwrap();
    let txt = fs::read_to_string(&xmp_path).unwrap();
    assert!(txt.contains("xmp:Rating=\"5\""));
    // Creating again must fail safely without overwriting
    let err = write_xmp(&xmp_path, Status::Blur).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);

    let csv_path = dir.join("labels.csv");
    fs::write(
        &csv_path,
        "file,captured,decision\nimg1.nef,2026-01-01T10:00:00,KEEP\nimg2.nef,2026-01-01T10:00:02,REJECT\n",
    )
    .unwrap();
    let mut r1 = PhotoResult::new("img1.nef");
    r1.captured = "2026-01-01T10:00:00".into();
    let mut r2 = PhotoResult::new("img2.nef");
    r2.captured = "2026-01-01T10:00:02".into();
    let matched = import_labels(&csv_path, &[r1, r2]).unwrap();
    assert_eq!(matched, vec![(0, Status::Sharp), (1, Status::Blur)]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn lens_profile_and_cutoffs() {
    let mut meta = ExifMeta {
        focal: Some(35.0),
        aperture: Some(2.0),
        ..Default::default()
    };
    let (prof, _) = lens_profile(&meta);
    assert_eq!(prof, "YN 35mm f/2");
    meta.profile = prof;
    let (lo, hi) = profile_cutoffs(&meta, 3.0, 10.0);
    assert_eq!(lo, 3.0);
    assert!((hi - 9.0).abs() < 1e-6);
}

#[test]
fn burst_grouping_and_cache_roundtrip() {
    let mut r1 = PhotoResult::new("a/1.nef");
    r1.captured = "2026-01-01T12:00:00".into();
    r1.fingerprint = Some(0b10101010);
    r1.status = Status::Sharp;
    r1.score = Some(11.0);

    let mut r2 = PhotoResult::new("a/2.nef");
    r2.captured = "2026-01-01T12:00:01".into();
    r2.fingerprint = Some(0b10101011);
    r2.status = Status::Sharp;
    r2.score = Some(18.5);

    let mut list = vec![r1, r2];
    group_bursts(&mut list);
    assert_eq!(list[0].group, "B001");
    assert_eq!(list[1].group, "B001");
    assert_eq!(list[1].best, "Suggested best");
    assert_eq!(list[1].burst_role, "Winner");
    assert_eq!(list[0].burst_role, "Duplicate");

    let dir = temp_dir("cache");
    let mut cache = ScanCache::default();
    let entry0 = CacheEntry {
        key: FileKey {
            size: 123,
            mtime_ns: 456,
            gpu: false,
            settings_hash: 0xABCD,
        },
        result: list[0].clone(),
    };
    cache.items.insert("a/1.nef".into(), entry0.clone());
    save_cache(&dir, &cache).unwrap();
    let mut entry1 = entry0;
    entry1.result = list[1].clone();
    append_cache_entry(&dir, &entry1).unwrap();
    let loaded = load_cache(&dir);
    assert_eq!(loaded.items.len(), 2);
    assert_eq!(loaded.items["a/1.nef"].result.group, "B001");
    assert_eq!(loaded.items["a/2.nef"].result.burst_role, "Winner");
    let _ = fs::remove_dir_all(&dir);
}

struct MockDetector {
    faces: Vec<DetectedFace>,
    objects: Vec<DetectedObject>,
}

impl Detector for MockDetector {
    fn detect(&self, _rgb: &RgbImage) -> DetectionOutput {
        DetectionOutput {
            faces: self.faces.clone(),
            objects: self.objects.clone(),
            scene_enabled: true,
            device_label: "Mock".into(),
            warning: String::new(),
        }
    }
    fn device_name(&self) -> &str {
        "Mock"
    }
}

#[test]
fn pipeline_analyze_pixels_and_tile_features() {
    let mut img = RgbImage::from_pixel(320, 320, image::Rgb([120, 120, 120]));
    for y in 40..280 {
        for x in 40..280 {
            let v = if ((x / 3 + y / 3) % 2) == 0 { 220u8 } else { 30u8 };
            img.put_pixel(x, y, image::Rgb([v, v, v]));
        }
    }
    let h1 = hash_image(&img);
    assert_ne!(h1, 0);

    let native = NativeImage::U8(img.clone());
    let m = region_measure(&native, Box2D::new(40, 40, 280, 280), "Test", 70.0, true);
    assert!(m.tiles > 0);
    assert!(m.score.unwrap() > 1.2);

    let tiles = tiles_for(&native, &[Box2D::new(40, 40, 280, 280)], 24);
    let pf = pixel_features(&tiles);
    assert!(pf.tiles > 0);
    assert_eq!(pf.backend, "CPU");

    let det = MockDetector {
        faces: Vec::new(),
        objects: Vec::new(),
    };
    let mut res = analyze_pixels(&img, "test.png", &det, 3.0, 10.0, Some(&native), None);
    res.evidence_version = EVIDENCE_VERSION;
    assert_eq!(res.file, "test.png");
    assert_eq!(res.faces, 0);
}

#[test]
fn yunet_model_loads_and_runs() {
    let det = portrait_focus::detector::yunet::YuNetDetector::new().expect("embedded YuNet must load");
    let img = RgbImage::from_pixel(800, 600, image::Rgb([128, 128, 128]));
    let out = det.detect(&img);
    assert!(out.faces.is_empty(), "flat grey image must contain no faces");
    assert!(out.scene_enabled);
}

#[test]
fn vlm_region_struct_check() {
    let vr = VlmRegion {
        label: "face".into(),
        bbox: Box2D::new(10, 10, 100, 100),
    };
    let v = VlmResponse {
        state: "ok".into(),
        kind: Some(VlmKind::Portrait),
        certain: true,
        regions: vec![vr],
        measurements: Vec::new(),
        model: None,
        error: None,
    };
    let mut hm = HashMap::new();
    hm.insert("k".to_string(), 1.0_f64);
    assert_eq!(v.state, "ok");
    assert_eq!(hm["k"], 1.0);
}

#[test]
fn auto_calibrate_and_blink_and_keep_jpeg_export() {
    // Auto-calibrate thresholds
    let mut samples = Vec::new();
    for (sc, man) in [(14.0, Status::Sharp), (11.5, Status::Sharp), (1.2, Status::Blur), (2.1, Status::Blur)] {
        let mut r = PhotoResult::new("x.nef");
        r.score = Some(sc);
        r.manual = Some(man);
        samples.push(r);
    }
    let (lo, hi, n) = auto_calibrate(&samples).expect("calibration should succeed");
    assert_eq!(n, 4);
    assert!(lo > 2.1 && lo <= 4.0);
    assert!((4.0..=11.5).contains(&hi));

    // Blink estimator: flat horizontal lid slit vs dark iris
    let w = 64usize;
    let h = 32usize;
    let mut closed_crop = vec![150.0_f32; w * h];
    for y in 0..h {
        let val = if (14..18).contains(&y) { 80.0 } else { 155.0 };
        for x in 0..w {
            closed_crop[y * w + x] = val;
        }
    }
    assert!(estimate_blink_prob(&closed_crop, w, h) >= 0.85);

    let mut open_crop = vec![200.0_f32; w * h];
    for y in 6..26 {
        for x in 22..42 {
            open_crop[y * w + x] = 30.0;
        }
    }
    assert!(estimate_blink_prob(&open_crop, w, h) < 0.30);

    // KeepJpeg export + XMP color label
    let dir = temp_dir("jpeg_export");
    let src_dir = dir.join("src");
    let out_dest = dir.join("android");
    fs::create_dir_all(&src_dir).unwrap();
    let img = RgbImage::from_pixel(400, 300, image::Rgb([100, 150, 200]));
    img.save(src_dir.join("keep1.png")).unwrap();
    let mut r = PhotoResult::new("keep1.png");
    r.status = Status::Sharp;
    r.score = Some(15.0);
    let mut res_list = vec![r];
    let (out, failures, rep) = write_results(
        &src_dir,
        &mut res_list,
        3.0,
        10.0,
        ExportCopyMode::KeepJpeg {
            max_edge: 256,
            quality: 90,
        },
        Some(&out_dest),
        false,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(failures.is_empty());
    assert_eq!(rep.unwrap().copied, 1);
    assert!(out.join("SHARP").join("keep1.jpg").is_file());

    let xmp_p = dir.join("label.xmp");
    write_xmp(&xmp_p, Status::Sharp).unwrap();
    let xmp_txt = fs::read_to_string(&xmp_p).unwrap();
    assert!(xmp_txt.contains("xmp:Label=\"Green\""));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sample_nef_embedded_preview_and_fast_decode() {
    let sample = PathBuf::from("../samples/DSC_0013.NEF");
    if !sample.is_file() {
        return;
    }
    let jpg_bytes = extract_embedded_jpeg_bytes(&sample).expect("Nikon NEF has embedded JPEG preview");
    assert!(jpg_bytes.len() > 100_000);
    let prev = read_preview_rgb(&sample).expect("Embedded preview decodes cleanly");
    assert!(prev.width() >= 4000 && prev.height() >= 3000);

    let nat = read_native(&sample).expect("Fast RAW demosaic succeeds");
    assert!(nat.width() >= 6000 && nat.height() >= 4000);
    let m = region_measure(&nat, Box2D::new(1316, 746, 1951, 1569), "Subject 1", 70.0, true);
    assert!(m.tiles >= 10);
    let p25 = m.edge.as_ref().and_then(|e| e.p25).unwrap_or(99.0);
    assert!(p25 < 7.0, "expected sharp face edge p25 < 7.0, got {p25}");
}

#[test]
fn pfld_106_model_loads_and_refines_sample_nef() {
    let _pfld = portrait_focus::detector::pfld::PfldLandmarker::new()
        .expect("embedded PFLD-106 ONNX model must load");
    let det = portrait_focus::detector::yunet::YuNetDetector::new()
        .expect("YuNet + PFLD-106 detector must load");
    assert!(det.device_name().contains("PFLD-106"));

    for name in ["DSC_0013.NEF", "DSC_0033.NEF"] {
        let sample = PathBuf::from(format!("../samples/{name}"));
        if !sample.is_file() {
            continue;
        }
        let prev = read_preview_rgb(&sample).expect("preview decodes");
        let res = analyze_pixels(&prev, name, &det, 3.0, 10.0, None, Some(&sample));
        assert!(res.faces >= 1, "{name} should detect faces");
        let scored_eyes = res.eyes.iter().filter(|e| e.score.is_some()).count();
        assert!(
            scored_eyes >= 1,
            "{name} should score at least 1 eye, got eyes: {:?}",
            res.eyes
        );
    }
}

#[test]
fn zune_jpeg_decode_and_fallback() {
    let mut img = RgbImage::new(160, 120);
    for (x, y, p) in img.enumerate_pixels_mut() {
        p.0 = [(x % 256) as u8, (y * 2 % 256) as u8, 128];
    }
    let mut jpg_bytes = Vec::new();
    let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg_bytes, 95);
    img.write_with_encoder(enc).unwrap();

    let decoded = decode_jpeg_fast(&jpg_bytes).expect("zune-jpeg decodes standard JPEG");
    assert_eq!(decoded.dimensions(), (160, 120));

    // Invalid JPEG triggers safe fallback and cleanly returns Err instead of panicking
    assert!(decode_jpeg_fast(b"not a valid jpeg").is_err());
}

#[test]
fn fast_image_resize_simd_and_export_sizing() {
    let mut img = RgbImage::new(400, 200);
    for (x, y, p) in img.enumerate_pixels_mut() {
        p.0 = [(x % 255) as u8, (y % 255) as u8, 200];
    }
    let resized_hq = resize_rgb_simd(&img, 100, 50, true);
    assert_eq!(resized_hq.dimensions(), (100, 50));
    let resized_fast = resize_rgb_simd(&img, 80, 40, false);
    assert_eq!(resized_fast.dimensions(), (80, 40));
}

#[test]
fn image_hasher_perceptual_burst_grouping() {
    let mut img_a = RgbImage::new(256, 256);
    for (x, y, p) in img_a.enumerate_pixels_mut() {
        let v = ((x + y) / 2 % 256) as u8;
        p.0 = [v, 255 - v, (x % 128) as u8];
    }
    let mut img_b = img_a.clone();
    img_b.put_pixel(10, 10, image::Rgb([0, 0, 0]));

    let d_a = hash_image(&img_a);
    let d_b = hash_image(&img_b);
    let p_a = phash_image(&img_a);
    let p_b = phash_image(&img_b);
    assert!((d_a ^ d_b).count_ones() <= 4);
    assert!((p_a ^ p_b).count_ones() <= 4);

    // Variable shutter interval (5.0s apart) groups cleanly when dHash + pHash match closely
    let mut r1 = PhotoResult::new("b/1.nef");
    r1.captured = "2026-01-01T12:00:00".into();
    r1.fingerprint = Some(d_a);
    r1.phash = Some(p_a);
    r1.status = Status::Sharp;
    r1.score = Some(14.0);

    let mut r2 = PhotoResult::new("b/2.nef");
    r2.captured = "2026-01-01T12:00:05".into();
    r2.fingerprint = Some(d_b);
    r2.phash = Some(p_b);
    r2.status = Status::Sharp;
    r2.score = Some(19.0);

    let mut list = vec![r1, r2];
    group_bursts(&mut list);
    assert_eq!(list[0].group, "B001");
    assert_eq!(list[1].group, "B001");
    assert_eq!(list[1].burst_role, "Winner");
}

#[test]
fn session_cache_save_load_invalidation_and_restore() {
    let dir = temp_dir("v11_session");
    let img_path = dir.join("portrait.png");
    RgbImage::from_pixel(120, 120, image::Rgb([110, 120, 130]))
        .save(&img_path)
        .unwrap();

    let h_fast = compute_settings_hash(AiMode::Fast, true, "qwen3-vl:4b", false);
    let h_deep = compute_settings_hash(AiMode::DeepAi, true, "qwen3-vl:4b", false);
    assert_ne!(h_fast, h_deep);

    let key = file_key(&img_path, false, h_fast).unwrap();
    let mut r = PhotoResult::new("portrait.png");
    r.evidence_version = EVIDENCE_VERSION;
    r.status = Status::Review;
    r.manual = Some(Status::Sharp);
    r.score = Some(12.5);

    let mut cache = ScanCache::default();
    cache
        .items
        .insert("portrait.png".into(), CacheEntry { key, result: r });
    save_cache(&dir, &cache).unwrap();

    // Auto-restore succeeds with matching settings hash and preserves manual decision
    let (restored, _, total) =
        restore_session_from_cache(&dir, true, h_fast, 3.0, 10.0, true, true, false)
            .expect("matching v11 cache must restore session");
    assert_eq!(total, 1);
    assert_eq!(restored[0].manual, Some(Status::Sharp));
    assert!(restored[0].cache_hit);

    // Settings hash mismatch invalidates restore
    assert!(restore_session_from_cache(&dir, true, h_deep, 3.0, 10.0, true, true, false).is_none());

    clear_cache(&dir).unwrap();
    assert!(restore_session_from_cache(&dir, true, h_fast, 3.0, 10.0, true, true, false).is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn exif_telemetry_and_blur_cause_diagnosis() {
    let mut r = PhotoResult::new("motion.nef");
    r.status = Status::Review;
    r.meta = ExifMeta {
        camera: Some("NIKON Z 6_2".into()),
        focal: Some(85.0),
        aperture: Some(2.0),
        shutter: Some(1.0 / 30.0),
        iso: Some(400.0),
        ..Default::default()
    };
    let strip = r.meta.telemetry_strip();
    assert!(strip.contains("1/30s"));
    assert!(strip.contains("f/2.0"));
    assert!(strip.contains("ISO 400"));
    assert!(strip.contains("85mm"));
    assert!(strip.contains("NIKON Z 6_2"));

    r.pixels = PixelFeatures {
        backend: "CPU".into(),
        tiles: 8,
        detail: 120.0,
        anisotropy: 3.4,
        coherence: 0.85,
        requested_gpu: false,
    };
    let causes = diagnose_blur_causes(&r, 3.0);
    assert!(causes.contains(&BlurCause::MotionBlur));
}

#[test]
fn raf_embedded_preview_clean_room_parser() {
    let dir = temp_dir("raf_preview");
    let raf_path = dir.join("sample.RAF");

    let img = RgbImage::from_pixel(240, 160, image::Rgb([60, 120, 180]));
    let mut jpg = Vec::new();
    let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 95);
    img.write_with_encoder(enc).unwrap();
    // Pad encoded JPEG comment/tail cleanly to exceed 16 KiB minimum embedded preview size
    jpg.resize(20_000, 0);

    let mut raf = vec![0u8; 256 + jpg.len()];
    raf[..16].copy_from_slice(b"FUJIFILMCCD-RAW ");
    let off = 256u32;
    let len = jpg.len() as u32;
    raf[84..88].copy_from_slice(&off.to_be_bytes());
    raf[88..92].copy_from_slice(&len.to_be_bytes());
    raf[256..].copy_from_slice(&jpg);
    fs::write(&raf_path, &raf).unwrap();

    let extracted = extract_embedded_jpeg_bytes(&raf_path).expect("RAF preview must extract cleanly");
    assert_eq!(extracted.len(), jpg.len());
    let decoded = read_preview_rgb(&raf_path).expect("RAF embedded JPEG must decode cleanly");
    assert_eq!(decoded.dimensions(), (240, 160));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn group_portrait_all_eyes_open_check() {
    let b1 = Box2D::new(20, 20, 120, 140);
    let b2 = Box2D::new(200, 20, 300, 140);
    let p1 = Box2D::new(0, 0, 150, 380);
    let p2 = Box2D::new(180, 0, 330, 380);

    let mut r = PhotoResult::new("group_blink.nef");
    r.faces = 2;
    r.boxes = vec![b1, b2];
    r.native = vec![
        make_region("Subject 1", b1, 1.40, 6, Some(2.4), Some(3.1)),
        make_region("Subject 2", b2, 1.38, 6, Some(2.5), Some(3.2)),
    ];
    r.eyes = vec![
        Eye {
            side: "Face 1 right".into(),
            bbox: Box2D::new(40, 50, 70, 65),
            score: Some(15.0),
            width: 55.0,
            blink: Some(0.05),
            reason: String::new(),
        },
        Eye {
            side: "Face 1 left".into(),
            bbox: Box2D::new(80, 50, 110, 65),
            score: Some(14.0),
            width: 55.0,
            blink: Some(0.05),
            reason: String::new(),
        },
        Eye {
            side: "Face 2 right".into(),
            bbox: Box2D::new(215, 50, 245, 65),
            score: Some(12.5),
            width: 52.0,
            blink: Some(0.95),
            reason: "closed".into(),
        },
        Eye {
            side: "Face 2 left".into(),
            bbox: Box2D::new(255, 50, 285, 65),
            score: Some(12.0),
            width: 52.0,
            blink: Some(0.92),
            reason: "closed".into(),
        },
    ];
    r.scene.kind = SceneKind::People;
    r.scene.people_boxes = vec![p1, p2];
    r.scene.engine = 9;

    portrait_focus::detector::reclassify(&mut r, 3.0, 10.0);
    assert_eq!(r.status, Status::Review, "group blink must prevent KEEP");
    assert!(r.reason.contains("GROUP_BLINK"));
    assert!(r.blur_causes.contains(&BlurCause::GroupBlink));

    // Tiny background face (< 35% area) must be filtered out into other_faces
    let bg_det = MockDetector {
        faces: vec![
            DetectedFace {
                bbox: Some(Box2D::new(50, 50, 250, 250)),
                landmarks: make_eye_landmarks(120.0, 130.0, 40.0),
                blendshapes: HashMap::new(),
                yaw_asymmetry: Some(0.05),
            },
            DetectedFace {
                bbox: Some(Box2D::new(300, 50, 340, 90)),
                landmarks: make_eye_landmarks(310.0, 65.0, 10.0),
                blendshapes: HashMap::new(),
                yaw_asymmetry: Some(0.05),
            },
        ],
        objects: Vec::new(),
    };
    let canvas = RgbImage::from_pixel(400, 400, image::Rgb([130, 130, 130]));
    let out = analyze_pixels(&canvas, "crowd.png", &bg_det, 3.0, 10.0, None, None);
    assert_eq!(out.faces, 1);
    assert_eq!(out.scene.other_faces.len(), 1);
}

#[test]
fn focus_peaking_and_rgb_histogram() {
    let mut img = RgbImage::from_pixel(64, 64, image::Rgb([10, 10, 10]));
    for y in 0..64 {
        for x in 32..64 {
            img.put_pixel(x, y, image::Rgb([255, 254, 253]));
        }
    }
    let hist = compute_rgb_histogram(&img);
    assert!(hist.highlight_clip_pct > 45.0);
    let _ = hist.shadow_clip_pct;

    let peaked = apply_focus_peaking(&img);
    assert_eq!(peaked.dimensions(), (64, 64));
    // Boundary edge around x=31..32 should pick up magenta-red focus peaking tint
    let edge_px = peaked.get_pixel(31, 32).0;
    assert!(edge_px[0] > 80);

    let clipped = apply_clipping_overlay(&img);
    assert_eq!(clipped.get_pixel(50, 20).0, [255, 35, 35]);
}

#[test]
fn xmp_full_keywords_and_safe_merge_backup() {
    let dir = temp_dir("xmp_merge");
    let xmp_path = dir.join("photo.xmp");

    let mut r = PhotoResult::new("photo.nef");
    r.status = Status::Sharp;
    r.burst_role = "Winner".into();
    let kws = xmp_keywords_for(&r);
    assert!(kws.contains(&"PF_KEEP"));
    assert!(kws.contains(&"PF_WINNER"));

    // Write pre-existing Adobe/Lightroom XMP with custom Develop tag & user keyword
    let existing = "<?xml version='1.0' encoding='utf-8'?>\n\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n\
  <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
    <rdf:Description rdf:about=\"\" xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\" crs:Exposure2012=\"+0.50\" xmp:Rating=\"1\" xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\">\n\
      <dc:subject>\n\
        <rdf:Bag>\n\
          <rdf:li>Wedding</rdf:li>\n\
          <rdf:li>PF_BLUR</rdf:li>\n\
        </rdf:Bag>\n\
      </dc:subject>\n\
    </rdf:Description>\n\
  </rdf:RDF>\n\
</x:xmpmeta>\n";
    fs::write(&xmp_path, existing).unwrap();

    write_or_merge_xmp(&xmp_path, &r).unwrap();
    let bak_path = dir.join("photo.xmp.bak");
    assert!(bak_path.is_file(), "existing XMP must be backed up before merge");

    let merged = fs::read_to_string(&xmp_path).unwrap();
    assert!(merged.contains("crs:Exposure2012=\"+0.50\""));
    assert!(merged.contains("xmp:Rating=\"5\""));
    assert!(merged.contains("xmp:Label=\"Green\""));
    assert!(merged.contains("<rdf:li>Wedding</rdf:li>"));
    assert!(merged.contains("<rdf:li>PF_KEEP</rdf:li>"));
    assert!(merged.contains("<rdf:li>PF_WINNER</rdf:li>"));
    assert!(!merged.contains("<rdf:li>PF_BLUR</rdf:li>"));

    let _ = fs::remove_dir_all(&dir);
}
