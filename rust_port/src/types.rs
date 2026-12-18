use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const EVIDENCE_VERSION: u32 = 8;
pub const CACHE_VERSION: &str = "v11.0-session";
pub const DEFAULT_LOW: f64 = 3.0;
pub const DEFAULT_HIGH: f64 = 10.0;
pub const OUT_DIR: &str = "_portrait_focus_results";

pub const RAW_EXTS: &[&str] = &["nef", "nrw", "dng", "cr2", "cr3", "arw", "raf", "rw2"];
pub const IMAGE_EXTS: &[&str] = &[
    "nef", "nrw", "dng", "cr2", "cr3", "arw", "raf", "rw2", "jpg", "jpeg", "png", "tif", "tiff",
    "webp", "bmp",
];

/// Classification status matching Python's `SHARP`, `REVIEW`, `BLUR`, `ERROR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "UPPERCASE")]
pub enum Status {
    Sharp,
    #[default]
    Review,
    Blur,
    Error,
}

impl Status {
    pub fn as_str(&self) -> &'static str {
        match self {
            Status::Sharp => "SHARP",
            Status::Review => "REVIEW",
            Status::Blur => "BLUR",
            Status::Error => "ERROR",
        }
    }

    pub fn display_label(&self) -> &'static str {
        match self {
            Status::Sharp => "KEEP",
            Status::Blur => "REJECT",
            Status::Review => "REVIEW",
            Status::Error => "ERROR",
        }
    }

    pub fn parse_label(s: &str) -> Option<Status> {
        match s.trim().to_ascii_uppercase().as_str() {
            "KEEP" | "SHARP" => Some(Status::Sharp),
            "REJECT" | "BLUR" => Some(Status::Blur),
            "UNSURE" | "REVIEW" => Some(Status::Review),
            "ERROR" => Some(Status::Error),
            _ => None,
        }
    }
}

/// AI routing mode matching `local_vision.MODES`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum AiMode {
    Fast,
    #[default]
    #[serde(rename = "Smart Hybrid")]
    SmartHybrid,
    #[serde(rename = "Deep AI")]
    DeepAi,
}

impl AiMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            AiMode::Fast => "Fast",
            AiMode::SmartHybrid => "Smart Hybrid",
            AiMode::DeepAi => "Deep AI",
        }
    }

    pub fn all() -> [AiMode; 3] {
        [AiMode::Fast, AiMode::SmartHybrid, AiMode::DeepAi]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BlurCause {
    OutOfFocus,
    MotionBlur,
    Blink,
    GroupBlink,
    LowContrast,
}

impl BlurCause {
    pub fn as_str(&self) -> &'static str {
        match self {
            BlurCause::OutOfFocus => "OUT_OF_FOCUS",
            BlurCause::MotionBlur => "MOTION_BLUR",
            BlurCause::Blink => "BLINK",
            BlurCause::GroupBlink => "GROUP_BLINK",
            BlurCause::LowContrast => "LOW_CONTRAST",
        }
    }
}

/// Evaluation mode matching `Result.mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum EvalMode {
    #[default]
    Eyes,
    #[serde(rename = "Single eye")]
    SingleEye,
    Group,
    Subject,
    #[serde(rename = "Manual region")]
    ManualRegion,
}

impl EvalMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            EvalMode::Eyes => "Eyes",
            EvalMode::SingleEye => "Single eye",
            EvalMode::Group => "Group",
            EvalMode::Subject => "Subject",
            EvalMode::ManualRegion => "Manual region",
        }
    }
}

/// Scene composition kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SceneKind {
    People,
    Object,
    Foreground,
    Ambiguous,
    #[default]
    Unverified,
}

/// Axis-aligned bounding box `[left, top, right, bottom]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct Box2D(pub [i32; 4]);

impl Box2D {
    pub fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self([left, top, right, bottom])
    }

    pub fn left(&self) -> i32 {
        self.0[0]
    }
    pub fn top(&self) -> i32 {
        self.0[1]
    }
    pub fn right(&self) -> i32 {
        self.0[2]
    }
    pub fn bottom(&self) -> i32 {
        self.0[3]
    }

    pub fn width(&self) -> i32 {
        (self.0[2] - self.0[0]).max(0)
    }

    pub fn height(&self) -> i32 {
        (self.0[3] - self.0[1]).max(0)
    }

    pub fn area(&self) -> i64 {
        self.width() as i64 * self.height() as i64
    }

    pub fn clip_f64(left: f64, top: f64, right: f64, bottom: f64, w: i32, h: i32) -> Self {
        Self([
            (left.floor() as i32).clamp(0, w),
            (top.floor() as i32).clamp(0, h),
            (right.ceil() as i32).clamp(0, w),
            (bottom.ceil() as i32).clamp(0, h),
        ])
    }

    pub fn iou(&self, other: &Box2D) -> f64 {
        let ix0 = self.0[0].max(other.0[0]);
        let iy0 = self.0[1].max(other.0[1]);
        let ix1 = self.0[2].min(other.0[2]);
        let iy1 = self.0[3].min(other.0[3]);
        let inter = (ix1 - ix0).max(0) as f64 * (iy1 - iy0).max(0) as f64;
        let union = self.area() as f64 + other.area() as f64 - inter;
        inter / union.max(1.0)
    }

    pub fn intersects(&self, other: &Box2D) -> bool {
        self.0[2].min(other.0[2]) > self.0[0].max(other.0[0])
            && self.0[3].min(other.0[3]) > self.0[1].max(other.0[1])
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Eye {
    pub side: String,
    #[serde(rename = "box")]
    pub bbox: Box2D,
    pub score: Option<f64>,
    pub width: f64,
    pub blink: Option<f64>,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct EdgeSummary {
    pub count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p25: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
}

impl EdgeSummary {
    pub fn is_informative(&self) -> bool {
        self.count >= 12
            && self.p25.is_some_and(f64::is_finite)
            && self.median.is_some_and(f64::is_finite)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RegionMeasurement {
    pub label: String,
    #[serde(rename = "box")]
    pub bbox: Box2D,
    pub score: Option<f64>,
    pub tiles: usize,
    #[serde(default)]
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge: Option<EdgeSummary>,
}

impl RegionMeasurement {
    pub fn is_valid(&self, min_tiles: usize) -> bool {
        self.score.is_some_and(f64::is_finite) && self.tiles >= min_tiles
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VlmRegion {
    pub label: String,
    #[serde(rename = "box")]
    pub bbox: Box2D,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VlmKind {
    Portrait,
    Group,
    Detail,
    Uncertain,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VlmResponse {
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<VlmKind>,
    #[serde(default)]
    pub certain: bool,
    #[serde(default)]
    pub regions: Vec<VlmRegion>,
    #[serde(default)]
    pub measurements: Vec<RegionMeasurement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubjectState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub person: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusDecision {
    pub status: Status,
    pub reason: String,
    #[serde(default)]
    pub subjects: Vec<SubjectState>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ExifMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub make: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aperture: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shutter: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iso: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_aperture_apex: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lens_spec: Vec<f64>,
    #[serde(default)]
    pub profile: String,
    #[serde(default)]
    pub profile_source: String,
}

impl ExifMeta {
    pub fn format_shutter(&self) -> Option<String> {
        let s = self.shutter.filter(|v| v.is_finite() && *v > 0.0)?;
        if s < 0.5 {
            let denom = (1.0 / s).round().max(1.0) as u64;
            Some(format!("1/{denom}s"))
        } else {
            Some(format!("{s:.2}s"))
        }
    }

    pub fn telemetry_strip(&self) -> String {
        let shutter = self.format_shutter().unwrap_or_else(|| "?s".to_string());
        let ap = self
            .aperture
            .map(|a| format!("f/{a:.1}"))
            .unwrap_or_else(|| "f/?".to_string());
        let iso = self
            .iso
            .map(|v| format!("ISO {}", v.round() as u32))
            .unwrap_or_else(|| "ISO ?".to_string());
        let focal = self
            .focal
            .map(|f| format!("{f:.0}mm"))
            .unwrap_or_else(|| "?mm".to_string());
        let cam = self.camera.as_deref().unwrap_or("Unknown camera");
        format!("{shutter} • {ap} • {iso} • {focal} • {cam}")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PixelFeatures {
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub tiles: usize,
    #[serde(default)]
    pub detail: f64,
    #[serde(default)]
    pub anisotropy: f64,
    #[serde(default)]
    pub coherence: f64,
    #[serde(default)]
    pub requested_gpu: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SceneInfo {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub kind: SceneKind,
    #[serde(default)]
    pub people_boxes: Vec<Box2D>,
    #[serde(default)]
    pub missing_people: usize,
    #[serde(default)]
    pub face_fraction: f64,
    #[serde(default)]
    pub other_faces: Vec<Box2D>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_mode: Option<AiMode>,
    #[serde(default)]
    pub engine: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vlm: Option<VlmResponse>,
    #[serde(default)]
    pub vlm_called_this_scan: bool,
    #[serde(default)]
    pub global_focus: Vec<RegionMeasurement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_decision: Option<FocusDecision>,
    #[serde(default)]
    pub head_pose_profile: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhotoResult {
    pub file: String,
    pub status: Status,
    pub score: Option<f64>,
    pub reason: String,
    pub faces: usize,
    pub eyes: Vec<Eye>,
    pub boxes: Vec<Box2D>,
    pub captured: String,
    pub fingerprint: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phash: Option<u64>,
    pub group: String,
    pub best: String,
    #[serde(default)]
    pub burst_role: String,
    #[serde(default)]
    pub burst_score: Option<f64>,
    pub manual: Option<Status>,
    pub decode: String,
    pub regions: Vec<RegionMeasurement>,
    pub mode: EvalMode,
    pub manual_region: bool,
    pub native: Vec<RegionMeasurement>,
    pub background: Vec<RegionMeasurement>,
    pub scan_seconds: f64,
    pub cache_hit: bool,
    pub meta: ExifMeta,
    pub pixels: PixelFeatures,
    pub flags: Vec<String>,
    #[serde(default)]
    pub blur_causes: Vec<BlurCause>,
    pub timings: HashMap<String, f64>,
    pub evidence_version: u32,
    pub learned: Option<Status>,
    pub adaptive: bool,
    pub blink_review: bool,
    pub blink_reject: bool,
    pub learning_apply: bool,
    pub scene: SceneInfo,
}

impl PhotoResult {
    pub fn new(file: impl Into<String>) -> Self {
        Self {
            file: file.into(),
            status: Status::Review,
            score: None,
            reason: String::new(),
            faces: 0,
            eyes: Vec::new(),
            boxes: Vec::new(),
            captured: String::new(),
            fingerprint: None,
            phash: None,
            group: String::new(),
            best: String::new(),
            burst_role: String::new(),
            burst_score: None,
            manual: None,
            decode: "Full RAW".to_string(),
            regions: Vec::new(),
            mode: EvalMode::Eyes,
            manual_region: false,
            native: Vec::new(),
            background: Vec::new(),
            scan_seconds: 0.0,
            cache_hit: false,
            meta: ExifMeta::default(),
            pixels: PixelFeatures::default(),
            flags: Vec::new(),
            blur_causes: Vec::new(),
            timings: HashMap::new(),
            evidence_version: 0,
            learned: None,
            adaptive: true,
            blink_review: true,
            blink_reject: false,
            learning_apply: false,
            scene: SceneInfo::default(),
        }
    }

    pub fn final_status(&self) -> Status {
        self.manual.unwrap_or(self.status)
    }
}
