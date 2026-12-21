//! VIper VR (`viper_vr` v0.3.2): True full-headset native D3D12 OpenXR VR for GTA VI.
//!
//! Renders GTA VI directly into your VR headset via **`XR_KHR_D3D12_enable`** (VDXR / Quest /
//! PCVR OpenXR runtimes) by hooking DXGI `IDXGISwapChain::Present` / `Present1` and submitting
//! GTA VI's D3D12 backbuffer into OpenXR stereo `XrSwapchain`s every frame, while reading live
//! 6DOF head tracking directly from `xrLocateViews`. Automatically falls back to
//! **`XR_MND_headless`** or **OpenTrack UDP (`127.0.0.1:4242`)** if D3D12 OpenXR is unavailable.
//!
//! Features:
//! - **True First-Person VR Camera Rig**: locks to the player's live `BONE_HEAD` skeleton position
//!   on foot and inside vehicles (cockpit VR), with zero head-bob smoothing, horizon leveling
//!   (anti-nausea), adjustable VR FOV (`85°`–`120°`, default `105°`), and configurable eye forward
//!   offset (`+0.08m`) + near-clip plane so the player's own head/hair never clips into view.
//! - **Direct VDXR / OpenXR Headless 6DOF Tracking (`src/openxr.rs`)**: dynamically discovers
//!   `openxr_loader.dll` or `HKLM\SOFTWARE\Khronos\OpenXR\1\ActiveRuntime` via PEB (zero static
//!   Windows imports), opens an `XR_MND_headless` session, and locates `VIEW` in `LOCAL` space
//!   every tick for native 6DOF orientation & position.
//! - **OpenTrack UDP Fallback (`127.0.0.1:4242`)**: non-blocking UDP listener via PEB-resolved
//!   `ws2_32.dll` receiving standard 48-byte OpenTrack `6 × f64` packets `[x, y, z, yaw, pitch,
//!   roll]`, with live Recenter (`Home` + menu), sensitivity (`0.5x`–`2.0x`), 6DOF positional head
//!   lean, and decoupled aim/look.
//! - **Alternate-Eye Stereo (AER) 3D Depth Mode**: Luke Ross style alternating left/right eye
//!   shifts (`±IPD/2 × depth_scale` along `cam_right`), configurable IPD (`55–75 mm`, default
//!   `64 mm`) and stereo depth scale (`0.5x`–`2.0x`).
//! - **VR Comfort & Persistence**: all settings persisted via `g.store()` in the standardized
//!   `m.mod_menu(...)`, with Snap Turn (`Smooth` / `30°` / `45°`), Vehicle Cockpit VR toggle,
//!   Horizon Lock, cutscene/death yielding, and clean OpenXR/socket/camera teardown on disable or
//!   `m.on_unload`.

#![cfg_attr(not(test), no_std)]
#![cfg_attr(test, allow(dead_code))]

extern crate alloc;

mod hud_inset;
mod hud_planes;
mod native_fp;
mod opentrack;
mod openxr;
mod motion_input;
mod vr_d3d12;

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

use native_fp::{
    clamp_native_fp_fov, compute_fov_override, NativeFpController, DEFAULT_NATIVE_FP_FOV,
    NATIVE_FP_FOV_PRESETS,
};
#[cfg(test)]
use native_fp::{MAX_NATIVE_FP_FOV, MIN_NATIVE_FP_FOV};
use opentrack::{relative_pose, HeadPose, OpenTrackReceiver, RawPose};
use openxr::OpenXrTracker;
use viper::controls;
use viper::events::GameEvent;
use viper::facial::SkeletonBufferView;
use viper::menu::{Event as MenuEvent, Menu, MenuHandler, Page, Row};
use viper::native_mesh::{ped_skeleton, skeleton_bone_index};
use viper::{
    Camera, DataFile, DataFileKind, Flow, Game, Key, Mod, Ped, Result, Rotation, TaskId, Vec3,
};
use viper_rt::layout::game as g_layout;
use viper_rt::math::{basis_of, wrap_angle};
use vr_d3d12::AntiBlurRenderMode;

#[cfg(not(test))]
viper::register!(register);

// --- Constants & bounds ----------------------------------------------------------------------------

const MOD_VERSION: &str = "0.3.16";

static VR_SHARP_XML: &[u8] = include_bytes!("vr_sharp.xml");
const VR_SHARP_MODIFIER_NAME: &str = "viper_vr_sharp";
const VR_SHARP_REAPPLY_MS: u64 = 5_000;

const TICK_MS: u64 = 0;

const DEFAULT_FOV: f32 = 105.0;
const MIN_FOV: f32 = 85.0;
const MAX_FOV: f32 = 120.0;
const FOV_PRESETS: &[f32] = &[85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0];

const DEFAULT_IPD_MM: u32 = 64;
const MIN_IPD_MM: u32 = 58;
const MAX_IPD_MM: u32 = 76;
const IPD_PRESETS: &[u32] = &[58, 60, 62, 64, 66, 68, 70, 72, 74, 76];

const DEFAULT_DEPTH_SCALE: f32 = 2.0;
const MIN_DEPTH_SCALE: f32 = 0.5;
const MAX_DEPTH_SCALE: f32 = 3.0;
const DEPTH_SCALE_PRESETS: &[f32] = &[0.5, 1.0, 1.5, 2.0, 2.5, 3.0];

const DEFAULT_HEAD_SENS: f32 = 1.0;
const MIN_HEAD_SENS: f32 = 0.5;
const MAX_HEAD_SENS: f32 = 2.0;

const DEFAULT_EYE_FORWARD: f32 = 0.08;
const MIN_EYE_FORWARD: f32 = 0.00;
const MAX_EYE_FORWARD: f32 = 0.30;

const DEFAULT_NEAR_CLIP: f32 = 0.16;
const MIN_NEAR_CLIP: f32 = 0.06;
const MAX_NEAR_CLIP: f32 = 0.40;
const MIN_FAR_CLIP: f32 = 1000.0;

// Fallback ped-local head bone offsets if crSkeleton is temporarily unavailable.
const FALLBACK_FOOT_HEAD: Vec3 = Vec3::new(0.0, 0.06, 0.66);
const FALLBACK_VEH_HEAD: Vec3 = Vec3::new(0.0, 0.10, 0.58);

// Zero head-bob exponential smoothing factors (ped-local space).
const BOB_SMOOTH_XY: f32 = 0.24;
const BOB_SMOOTH_Z: f32 = 0.14;
const BOB_SNAP_DIST_SQ: f32 = 0.45 * 0.45;

// Snap-turn stick thresholds.
const SNAP_TRIGGER_THRESHOLD: f32 = 0.65;
const SNAP_REARM_THRESHOLD: f32 = 0.25;

const MAX_PITCH_RAD: f32 = 1.48; // ~85 deg
const MAX_ROLL_RAD: f32 = 1.20;  // ~69 deg

// Menu page IDs
const PAGE_MAIN: u32 = 1;
const PAGE_FOV: u32 = 2;
const PAGE_IPD: u32 = 3;
const PAGE_ADVANCED: u32 = 4;
const PAGE_NATIVE_FP_FOV: u32 = 5;

// Persistent store keys
const K_ENABLED: &str = "vr.enabled";
const K_CAMERA_MODE: &str = "vr.camera_mode";
const K_AUTO_NATIVE_FP: &str = "vr.auto_native_fp";
const K_NATIVE_FP_FOV: &str = "vr.native_fp_fov";
const K_OUTPUT_MODE: &str = "vr.output_mode";
const K_FOV: &str = "vr.fov";
const K_STEREO: &str = "vr.stereo_mode";
const K_ANTI_BLUR: &str = "vr.anti_blur_mode";
const K_IPD_MM: &str = "vr.ipd_mm";
const K_DEPTH_SCALE: &str = "vr.depth_scale";
const K_HEAD_TRACK: &str = "vr.head_tracking";
const K_TRACK_SOURCE: &str = "vr.tracking_source";
const K_HEAD_SENS: &str = "vr.head_sens";
const K_POS_LEAN: &str = "vr.pos_lean";
const K_DECOUPLED: &str = "vr.decoupled_look";
const K_HORIZON_LOCK: &str = "vr.horizon_lock";
const K_VEH_COCKPIT: &str = "vr.vehicle_cockpit";
const K_SNAP_TURN: &str = "vr.snap_turn";
const K_EYE_FORWARD: &str = "vr.eye_forward";
const K_NEAR_CLIP: &str = "vr.near_clip";
const K_INVERT_PITCH: &str = "vr.invert_pitch";
const K_INVERT_YAW: &str = "vr.invert_yaw";
const K_TRUE_SIZE: &str = "vr.image_true_size";
const K_SCREEN_SIZE: &str = "vr.screen_size";
const K_MENU_ON_SCREEN: &str = "vr.menu_on_screen";
const K_OPEN_SEAT_HEAD: &str = "vr.open_seat_head";
const K_OPEN_SEAT_TRIM: &str = "vr.open_seat_trim";
/// HUD panels mode (0.3.10+). The 0.3.9 key `vr.hud_view` (panels always on) is no longer read,
/// so everyone starts on the new default.
const K_HUD_MODE: &str = "vr.hud_mode";
const K_HUD_SIZE: &str = "vr.hud_size";
const K_HUD_PLACEMENT: &str = "vr.hud_placement";
/// HUD layer (0.3.11+): `auto` or `off`. `diagnose` runs the (text-only) diagnose once at start
/// and is saved back as `auto`.
const K_HUD_LAYER: &str = "vr.hud_layer";
/// HUD Inset (0.3.15+): `game`, `90`, `80`, `75` or `70` (the game's safe zone while VR is on).
const K_HUD_INSET: &str = "vr.hud_inset";
/// The player's own safe zone (`x,y`), kept while ours is in place; given back when VR goes off,
/// on unload, and at the next start after a crash.
const K_HUD_INSET_SAVED: &str = "vr.hud_inset_saved";
/// HUD Distance (0.3.17+): metres to the HUD layer / panels (`1.0`, `1.5`, `2.5`, `4.0`).
const K_HUD_DISTANCE: &str = "vr.hud_distance";
/// Comfort Screen (0.3.17+): `off`, `90`, `80` or `70` (percent of the headset view).
const K_COMFORT_SCREEN: &str = "vr.comfort_screen";

// --- Configuration ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum CameraMode {
    #[default]
    NativeFirstPerson,
    ScriptCameraRig,
}

impl CameraMode {
    fn label(self) -> &'static str {
        match self {
            CameraMode::NativeFirstPerson => "Native First-Person",
            CameraMode::ScriptCameraRig => "Script Camera Rig (Legacy)",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            CameraMode::NativeFirstPerson => "native_fp",
            CameraMode::ScriptCameraRig => "script_rig",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "native_fp" | "native" => Some(CameraMode::NativeFirstPerson),
            "script_rig" | "script" | "legacy" => Some(CameraMode::ScriptCameraRig),
            _ => None,
        }
    }

    fn toggled(self) -> Self {
        match self {
            CameraMode::NativeFirstPerson => CameraMode::ScriptCameraRig,
            CameraMode::ScriptCameraRig => CameraMode::NativeFirstPerson,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum VrOutputMode {
    #[default]
    NativeD3d12,
    HeadlessOnly,
}

impl VrOutputMode {
    fn label(self) -> &'static str {
        match self {
            VrOutputMode::NativeD3d12 => "Native Headset VR (D3D12)",
            VrOutputMode::HeadlessOnly => "Headless Tracking Only",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            VrOutputMode::NativeD3d12 => "native_d3d12",
            VrOutputMode::HeadlessOnly => "headless",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "native_d3d12" | "native" => Some(VrOutputMode::NativeD3d12),
            "headless" => Some(VrOutputMode::HeadlessOnly),
            _ => None,
        }
    }

    fn toggled(self) -> Self {
        match self {
            VrOutputMode::NativeD3d12 => VrOutputMode::HeadlessOnly,
            VrOutputMode::HeadlessOnly => VrOutputMode::NativeD3d12,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum StereoMode {
    Mono,
    #[default]
    Aer,
}

impl StereoMode {
    fn label(self) -> &'static str {
        match self {
            StereoMode::Mono => "Full-Headset Mono",
            StereoMode::Aer => "Alternate-Eye Stereo (AER)",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            StereoMode::Mono => "mono",
            StereoMode::Aer => "aer",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "mono" => Some(StereoMode::Mono),
            "aer" => Some(StereoMode::Aer),
            _ => None,
        }
    }

    fn toggled(self) -> Self {
        match self {
            StereoMode::Mono => StereoMode::Aer,
            StereoMode::Aer => StereoMode::Mono,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum SnapTurn {
    #[default]
    Smooth,
    Deg30,
    Deg45,
}

impl SnapTurn {
    fn label(self) -> &'static str {
        match self {
            SnapTurn::Smooth => "Smooth",
            SnapTurn::Deg30 => "30°",
            SnapTurn::Deg45 => "45°",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            SnapTurn::Smooth => "smooth",
            SnapTurn::Deg30 => "30",
            SnapTurn::Deg45 => "45",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "smooth" => Some(SnapTurn::Smooth),
            "30" => Some(SnapTurn::Deg30),
            "45" => Some(SnapTurn::Deg45),
            _ => None,
        }
    }

    fn next(self) -> Self {
        match self {
            SnapTurn::Smooth => SnapTurn::Deg30,
            SnapTurn::Deg30 => SnapTurn::Deg45,
            SnapTurn::Deg45 => SnapTurn::Smooth,
        }
    }

    fn step_radians(self) -> Option<f32> {
        match self {
            SnapTurn::Smooth => None,
            SnapTurn::Deg30 => Some(30.0f32.to_radians()),
            SnapTurn::Deg45 => Some(45.0f32.to_radians()),
        }
    }
}

/// Size of the Screen View flat screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum ScreenSize {
    Small,
    #[default]
    Medium,
    Large,
}

impl ScreenSize {
    fn label(self) -> &'static str {
        match self {
            ScreenSize::Small => "Small",
            ScreenSize::Medium => "Medium",
            ScreenSize::Large => "Large",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            ScreenSize::Small => "small",
            ScreenSize::Medium => "medium",
            ScreenSize::Large => "large",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "small" => Some(ScreenSize::Small),
            "medium" => Some(ScreenSize::Medium),
            "large" => Some(ScreenSize::Large),
            _ => None,
        }
    }

    fn next(self) -> Self {
        match self {
            ScreenSize::Small => ScreenSize::Medium,
            ScreenSize::Medium => ScreenSize::Large,
            ScreenSize::Large => ScreenSize::Small,
        }
    }

    /// Horizontal angle (degrees) the screen covers at its 2 m distance.
    fn hfov_deg(self) -> f32 {
        match self {
            ScreenSize::Small => vr_d3d12::SCREEN_SIZE_SMALL_DEG,
            ScreenSize::Medium => vr_d3d12::SCREEN_SIZE_MEDIUM_DEG,
            ScreenSize::Large => vr_d3d12::SCREEN_SIZE_LARGE_DEG,
        }
    }
}

/// Size of the frame the HUD in View panels are laid out on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum HudSize {
    Small,
    #[default]
    Medium,
    Large,
}

impl HudSize {
    fn label(self) -> &'static str {
        match self {
            HudSize::Small => "Small",
            HudSize::Medium => "Medium",
            HudSize::Large => "Large",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            HudSize::Small => "small",
            HudSize::Medium => "medium",
            HudSize::Large => "large",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "small" => Some(HudSize::Small),
            "medium" => Some(HudSize::Medium),
            "large" => Some(HudSize::Large),
            _ => None,
        }
    }

    fn next(self) -> Self {
        match self {
            HudSize::Small => HudSize::Medium,
            HudSize::Medium => HudSize::Large,
            HudSize::Large => HudSize::Small,
        }
    }

    /// Horizontal angle (degrees) of the frame the HUD panels sit on.
    fn hfov_deg(self) -> f32 {
        match self {
            HudSize::Small => vr_d3d12::HUD_SIZE_SMALL_DEG,
            HudSize::Medium => vr_d3d12::HUD_SIZE_MEDIUM_DEG,
            HudSize::Large => vr_d3d12::HUD_SIZE_LARGE_DEG,
        }
    }
}

/// Where the HUD in View panels stay.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum HudPlacement {
    /// Locked to the head: always in the same place in the view.
    #[default]
    FollowHead,
    /// Fixed straight ahead (where you faced when it was turned on or at the last Recenter).
    FixedAhead,
    /// Follows the head a little behind it: head jitter is smoothed out, a turn brings it along.
    FollowSlowly,
}

impl HudPlacement {
    fn label(self) -> &'static str {
        match self {
            HudPlacement::FollowHead => "Follow Head",
            HudPlacement::FixedAhead => "Fixed Ahead",
            HudPlacement::FollowSlowly => "Follow Slowly",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            HudPlacement::FollowHead => "follow_head",
            HudPlacement::FixedAhead => "fixed_ahead",
            HudPlacement::FollowSlowly => "follow_slowly",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "follow_head" => Some(HudPlacement::FollowHead),
            "fixed_ahead" => Some(HudPlacement::FixedAhead),
            "follow_slowly" => Some(HudPlacement::FollowSlowly),
            _ => None,
        }
    }

    fn next(self) -> Self {
        match self {
            HudPlacement::FollowHead => HudPlacement::FollowSlowly,
            HudPlacement::FollowSlowly => HudPlacement::FixedAhead,
            HudPlacement::FixedAhead => HudPlacement::FollowHead,
        }
    }

    /// The compositor's placement value.
    fn code(self) -> u32 {
        match self {
            HudPlacement::FollowHead => vr_d3d12::HUD_PLACE_FOLLOW,
            HudPlacement::FixedAhead => vr_d3d12::HUD_PLACE_FIXED,
            HudPlacement::FollowSlowly => vr_d3d12::HUD_PLACE_LAGGED,
        }
    }
}

/// HUD Distance: how far away the HUD layer / panels float (metres). Their angular size (HUD
/// Size) stays the same; farther means the eyes converge less, which is easier to read.
#[derive(Clone, Copy, Debug, PartialEq)]
struct HudDistance(f32);

impl Default for HudDistance {
    fn default() -> Self {
        HudDistance(vr_d3d12::HUD_DISTANCE_M)
    }
}

const HUD_DISTANCE_STEPS: [f32; 4] = [1.0, 1.5, 2.5, 4.0];

impl HudDistance {
    fn as_str(self) -> String {
        format!("{:.1}", self.0)
    }

    fn parse(s: &str) -> Option<Self> {
        let v: f32 = s.trim().parse().ok()?;
        HUD_DISTANCE_STEPS.iter().find(|d| libm::fabsf(**d - v) < 0.05).map(|d| HudDistance(*d))
    }

    fn next(self) -> Self {
        let i = HUD_DISTANCE_STEPS.iter().position(|d| libm::fabsf(*d - self.0) < 0.05).unwrap_or(0);
        HudDistance(HUD_DISTANCE_STEPS[(i + 1) % HUD_DISTANCE_STEPS.len()])
    }

    fn label(self) -> String {
        format!("{:.1} m", self.0)
    }
}

/// Comfort Screen: the whole game picture fitted into a part of the headset view (`None` = off,
/// the picture mapped as before). For runtimes where the HUD is part of the picture (LarpCity):
/// the HUD corners come inside the comfortable view, at the cost of a smaller picture.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
struct ComfortScreen(Option<f32>);

const COMFORT_SCREEN_STEPS: [Option<f32>; 4] = [None, Some(0.90), Some(0.80), Some(0.70)];

impl ComfortScreen {
    fn as_str(self) -> String {
        match self.0 {
            None => String::from("off"),
            Some(v) => format!("{:.0}", v * 100.0),
        }
    }

    fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        if s == "off" {
            return Some(ComfortScreen(None));
        }
        let pct: f32 = s.parse().ok()?;
        COMFORT_SCREEN_STEPS
            .iter()
            .flatten()
            .find(|v| libm::fabsf(**v * 100.0 - pct) < 0.5)
            .map(|v| ComfortScreen(Some(*v)))
    }

    fn next(self) -> Self {
        let i = COMFORT_SCREEN_STEPS.iter().position(|v| *v == self.0).unwrap_or(0);
        ComfortScreen(COMFORT_SCREEN_STEPS[(i + 1) % COMFORT_SCREEN_STEPS.len()])
    }

    fn label(self) -> String {
        match self.0 {
            None => String::from("Off"),
            Some(v) => format!("{:.0}%", v * 100.0),
        }
    }

    /// The compositor's scale (`1.0` = off).
    fn scale(self) -> f32 {
        self.0.unwrap_or(1.0)
    }
}

/// When the HUD panels are shown in normal play.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum HudMode {
    /// Never (the HUD stays at the edges of the picture).
    Off,
    /// For a few seconds after the player asks for the HUD: the game's own "show HUD" button
    /// (D-pad Down, `INPUT_HUD_SPECIAL`) or the `hud_peek` action.
    #[default]
    Peek,
    /// All the time (the 0.3.9 behaviour).
    Always,
}

impl HudMode {
    fn label(self) -> &'static str {
        match self {
            HudMode::Off => "Off",
            HudMode::Peek => "Peek",
            HudMode::Always => "Always",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            HudMode::Off => "off",
            HudMode::Peek => "peek",
            HudMode::Always => "always",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "off" => Some(HudMode::Off),
            "peek" => Some(HudMode::Peek),
            "always" => Some(HudMode::Always),
            _ => None,
        }
    }

    fn next(self) -> Self {
        match self {
            HudMode::Off => HudMode::Peek,
            HudMode::Peek => HudMode::Always,
            HudMode::Always => HudMode::Off,
        }
    }
}

/// The HUD layer: the runtime's own HUD plane shown as a see-through layer, with HUD-free eyes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum HudLayer {
    /// Use the HUD plane when the runtime has one (measured: Darner), else the HUD Panels.
    #[default]
    Auto,
    /// Never (the 0.3.10 behaviour: HUD in the picture, HUD Panels on request).
    Off,
}

impl HudLayer {
    fn as_str(self) -> &'static str {
        match self {
            HudLayer::Auto => "auto",
            HudLayer::Off => "off",
        }
    }

    /// The saved value: `(layer, run the diagnose now)`.
    fn parse(s: &str) -> Option<(Self, bool)> {
        match s.trim() {
            "auto" => Some((HudLayer::Auto, false)),
            "off" => Some((HudLayer::Off, false)),
            "diagnose" => Some((HudLayer::Auto, true)),
            _ => None,
        }
    }
}

/// HUD Inset: the game's own safe zone while VR is on (`None` = the game's / the player's value).
#[derive(Clone, Copy, Debug, PartialEq)]
struct HudInset(Option<f32>);

impl Default for HudInset {
    fn default() -> Self {
        HudInset(Some(0.75))
    }
}

const HUD_INSET_STEPS: [Option<f32>; 5] = [None, Some(0.90), Some(0.80), Some(0.75), Some(0.70)];

impl HudInset {
    fn as_str(self) -> String {
        match self.0 {
            None => String::from("game"),
            Some(v) => format!("{:.0}", v * 100.0),
        }
    }

    fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        if s == "game" {
            return Some(HudInset(None));
        }
        let pct: f32 = s.parse().ok()?;
        HUD_INSET_STEPS.iter().flatten().find(|v| libm::fabsf(**v * 100.0 - pct) < 0.5).map(|v| HudInset(Some(*v)))
    }

    fn next(self) -> Self {
        let i = HUD_INSET_STEPS.iter().position(|v| *v == self.0).unwrap_or(0);
        HudInset(HUD_INSET_STEPS[(i + 1) % HUD_INSET_STEPS.len()])
    }

    fn label(self) -> String {
        match self.0 {
            None => String::from("Game"),
            Some(v) => format!("{:.0}%", v * 100.0),
        }
    }
}

/// The HUD Layer row cycles Auto -> Off -> Diagnose -> Auto. Diagnose is not a saved mode: it
/// runs once (a few seconds, text log only) and the row goes back to Auto.
fn hud_layer_row_next(layer: HudLayer, diagnosing: bool) -> (HudLayer, bool) {
    match (layer, diagnosing) {
        (_, true) => (HudLayer::Auto, false),
        (HudLayer::Auto, false) => (HudLayer::Off, false),
        (HudLayer::Off, false) => (HudLayer::Auto, true),
    }
}

fn hud_layer_label(layer: HudLayer, diagnosing: bool, status: vr_d3d12::HudLayerStatus) -> &'static str {
    use vr_d3d12::HudLayerStatus as S;
    if diagnosing {
        return "Diagnose (running)";
    }
    match (layer, status) {
        (HudLayer::Off, _) => "Off",
        (HudLayer::Auto, S::Active) => "Auto (active)",
        (HudLayer::Auto, S::NotFound) => "Auto (not found: Panels)",
        (HudLayer::Auto, S::Looking) => "Auto (looking)",
        (HudLayer::Auto, S::Idle) => "Auto",
    }
}

/// How long (ms) the HUD panels stay up after a peek.
const HUD_PEEK_MS: u64 = 6_000;

/// Whether the HUD panels show now: `peek_until_ms` is when the last peek ends.
fn hud_panels_shown(mode: HudMode, now_ms: u64, peek_until_ms: u64) -> bool {
    match mode {
        HudMode::Off => false,
        HudMode::Peek => now_ms < peek_until_ms,
        HudMode::Always => true,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum TrackingSource {
    #[default]
    Auto,
    OpenXrOnly,
    OpenTrackOnly,
    Off,
}

impl TrackingSource {
    fn label(self) -> &'static str {
        match self {
            TrackingSource::Auto => "Auto (VDXR OpenXR -> OpenTrack)",
            TrackingSource::OpenXrOnly => "OpenXR / VDXR Only",
            TrackingSource::OpenTrackOnly => "OpenTrack UDP (:4242)",
            TrackingSource::Off => "Off (Mouse / Stick)",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            TrackingSource::Auto => "auto",
            TrackingSource::OpenXrOnly => "openxr",
            TrackingSource::OpenTrackOnly => "opentrack",
            TrackingSource::Off => "off",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "auto" => Some(TrackingSource::Auto),
            "openxr" => Some(TrackingSource::OpenXrOnly),
            "opentrack" => Some(TrackingSource::OpenTrackOnly),
            "off" => Some(TrackingSource::Off),
            _ => None,
        }
    }

    fn next(self) -> Self {
        match self {
            TrackingSource::Auto => TrackingSource::OpenXrOnly,
            TrackingSource::OpenXrOnly => TrackingSource::OpenTrackOnly,
            TrackingSource::OpenTrackOnly => TrackingSource::Off,
            TrackingSource::Off => TrackingSource::Auto,
        }
    }

    fn uses_openxr(self) -> bool {
        matches!(self, TrackingSource::Auto | TrackingSource::OpenXrOnly)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum AntiBlurMode {
    #[default]
    AerPerEyeAtw,
    HalfRateLockstep,
    MonoCrisp,
}

impl AntiBlurMode {
    fn label(self) -> &'static str {
        match self {
            AntiBlurMode::AerPerEyeAtw => "AER + Per-Eye ATW",
            AntiBlurMode::HalfRateLockstep => "Half-Rate Lockstep",
            AntiBlurMode::MonoCrisp => "Mono Crisp (Zero AER Ghosting)",
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            AntiBlurMode::AerPerEyeAtw => "aer_atw",
            AntiBlurMode::HalfRateLockstep => "lockstep",
            AntiBlurMode::MonoCrisp => "mono_crisp",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "aer_atw" | "aer" => Some(AntiBlurMode::AerPerEyeAtw),
            "lockstep" | "half_rate" => Some(AntiBlurMode::HalfRateLockstep),
            "mono_crisp" | "mono" => Some(AntiBlurMode::MonoCrisp),
            _ => None,
        }
    }

    fn next(self) -> Self {
        match self {
            AntiBlurMode::AerPerEyeAtw => AntiBlurMode::HalfRateLockstep,
            AntiBlurMode::HalfRateLockstep => AntiBlurMode::MonoCrisp,
            AntiBlurMode::MonoCrisp => AntiBlurMode::AerPerEyeAtw,
        }
    }

    fn to_render_mode(self) -> AntiBlurRenderMode {
        match self {
            AntiBlurMode::AerPerEyeAtw => AntiBlurRenderMode::AerPerEyeAtw,
            AntiBlurMode::HalfRateLockstep => AntiBlurRenderMode::HalfRateLockstep,
            AntiBlurMode::MonoCrisp => AntiBlurRenderMode::MonoCrisp,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct VrConfig {
    enabled: bool,
    camera_mode: CameraMode,
    auto_native_fp: bool,
    native_fp_fov: f32,
    output_mode: VrOutputMode,
    fov: f32,
    stereo_mode: StereoMode,
    anti_blur_mode: AntiBlurMode,
    ipd_mm: u32,
    depth_scale: f32,
    tracking_source: TrackingSource,
    head_sensitivity: f32,
    positional_lean: bool,
    decoupled_look: bool,
    horizon_lock: bool,
    vehicle_cockpit: bool,
    snap_turn: SnapTurn,
    eye_forward: f32,
    near_clip: f32,
    /// Flip head-tracking pitch (look up -> camera down). Default OFF: the OpenXR -> GTA mapping
    /// already follows OpenXR conventions (+Y up, -Z forward); this is a per-setup override.
    invert_pitch: bool,
    /// Flip head-tracking yaw (look left -> camera right). Default OFF (see `invert_pitch`).
    invert_yaw: bool,
    /// Show the game picture at the angular size it was rendered with (ON), or stretch it over
    /// the whole headset view (OFF, the pre-0.3.7 behaviour).
    true_size: bool,
    /// Screen View size.
    screen_size: ScreenSize,
    /// Show the game on the flat screen while this mod's menu is open.
    menu_on_screen: bool,
    /// Raise the native first-person camera to the rider's eyes on bikes, quads and open seats.
    open_seat_head: bool,
    /// Eye-height trim (metres) for `open_seat_head`.
    open_seat_trim: f32,
    /// HUD panels: the HUD corners of the picture shown as panels inside the comfortable view.
    hud_mode: HudMode,
    hud_size: HudSize,
    hud_placement: HudPlacement,
    /// HUD layer (the runtime's own HUD plane, see-through, HUD-free eyes).
    hud_layer: HudLayer,
    /// HUD Inset: the game's safe zone while VR is on.
    hud_inset: HudInset,
    /// HUD Distance: metres to the HUD layer / panels.
    hud_distance: HudDistance,
    /// Comfort Screen: the whole picture in a part of the view.
    comfort_screen: ComfortScreen,
}

impl Default for VrConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            camera_mode: CameraMode::NativeFirstPerson,
            auto_native_fp: true,
            native_fp_fov: DEFAULT_NATIVE_FP_FOV,
            output_mode: VrOutputMode::NativeD3d12,
            fov: DEFAULT_FOV,
            stereo_mode: StereoMode::Aer,
            anti_blur_mode: AntiBlurMode::AerPerEyeAtw,
            ipd_mm: DEFAULT_IPD_MM,
            depth_scale: DEFAULT_DEPTH_SCALE,
            tracking_source: TrackingSource::Auto,
            head_sensitivity: DEFAULT_HEAD_SENS,
            positional_lean: true,
            decoupled_look: true,
            horizon_lock: true,
            vehicle_cockpit: true,
            snap_turn: SnapTurn::Smooth,
            eye_forward: DEFAULT_EYE_FORWARD,
            near_clip: DEFAULT_NEAR_CLIP,
            invert_pitch: false,
            invert_yaw: false,
            true_size: true,
            screen_size: ScreenSize::Medium,
            menu_on_screen: true,
            open_seat_head: true,
            open_seat_trim: 0.0,
            hud_mode: HudMode::Peek,
            hud_size: HudSize::Medium,
            hud_placement: HudPlacement::FollowHead,
            hud_layer: HudLayer::Auto,
            hud_inset: HudInset(Some(0.75)),
            hud_distance: HudDistance(vr_d3d12::HUD_DISTANCE_M),
            comfort_screen: ComfortScreen(None),
        }
    }
}

impl VrConfig {
    fn clamped(mut self) -> Self {
        self.fov = clamp_finite(self.fov, MIN_FOV, MAX_FOV, DEFAULT_FOV);
        self.native_fp_fov = clamp_native_fp_fov(self.native_fp_fov);
        self.ipd_mm = self.ipd_mm.clamp(MIN_IPD_MM, MAX_IPD_MM);
        self.depth_scale = clamp_finite(
            self.depth_scale,
            MIN_DEPTH_SCALE,
            MAX_DEPTH_SCALE,
            DEFAULT_DEPTH_SCALE,
        );
        self.head_sensitivity = clamp_finite(
            self.head_sensitivity,
            MIN_HEAD_SENS,
            MAX_HEAD_SENS,
            DEFAULT_HEAD_SENS,
        );
        self.eye_forward = clamp_finite(
            self.eye_forward,
            MIN_EYE_FORWARD,
            MAX_EYE_FORWARD,
            DEFAULT_EYE_FORWARD,
        );
        self.near_clip = clamp_finite(
            self.near_clip,
            MIN_NEAR_CLIP,
            MAX_NEAR_CLIP,
            DEFAULT_NEAR_CLIP,
        );
        self.open_seat_trim = clamp_finite(self.open_seat_trim, -0.10, 0.10, 0.0);
        self
    }

    /// Cycles the open-seat eye-height trim through `OPEN_SEAT_TRIM_PRESETS`.
    fn next_open_seat_trim(&self) -> f32 {
        for &preset in native_fp::OPEN_SEAT_TRIM_PRESETS {
            if preset > self.open_seat_trim + 0.01 {
                return preset;
            }
        }
        native_fp::OPEN_SEAT_TRIM_PRESETS[0]
    }

    fn load_from_store(&mut self, g: &Game<'_>) {
        let store = g.store();
        if let Some(v) = store.get_bool(K_ENABLED) {
            self.enabled = v;
        }
        if let Some(v) = store
            .get(K_CAMERA_MODE)
            .as_deref()
            .and_then(CameraMode::parse)
        {
            self.camera_mode = v;
        }
        if let Some(v) = store.get_bool(K_AUTO_NATIVE_FP) {
            self.auto_native_fp = v;
        }
        if let Some(v) = store.get_f64(K_NATIVE_FP_FOV) {
            self.native_fp_fov = v as f32;
        }
        if let Some(v) = store
            .get(K_OUTPUT_MODE)
            .as_deref()
            .and_then(VrOutputMode::parse)
        {
            self.output_mode = v;
        }
        if let Some(v) = store.get_f64(K_FOV) {
            self.fov = v as f32;
        }
        if let Some(v) = store.get(K_STEREO).as_deref().and_then(StereoMode::parse) {
            self.stereo_mode = v;
        }
        if let Some(v) = store
            .get(K_ANTI_BLUR)
            .as_deref()
            .and_then(AntiBlurMode::parse)
        {
            self.anti_blur_mode = v;
        }
        if let Some(v) = store.get_i64(K_IPD_MM) {
            if v > 0 {
                self.ipd_mm = v as u32;
            }
        }
        if let Some(v) = store.get_f64(K_DEPTH_SCALE) {
            self.depth_scale = v as f32;
        }
        if let Some(v) = store
            .get(K_TRACK_SOURCE)
            .as_deref()
            .and_then(TrackingSource::parse)
        {
            self.tracking_source = v;
        } else if let Some(legacy_on) = store.get_bool(K_HEAD_TRACK) {
            self.tracking_source = if legacy_on {
                TrackingSource::Auto
            } else {
                TrackingSource::Off
            };
        }
        if let Some(v) = store.get_f64(K_HEAD_SENS) {
            self.head_sensitivity = v as f32;
        }
        if let Some(v) = store.get_bool(K_POS_LEAN) {
            self.positional_lean = v;
        }
        if let Some(v) = store.get_bool(K_DECOUPLED) {
            self.decoupled_look = v;
        }
        if let Some(v) = store.get_bool(K_HORIZON_LOCK) {
            self.horizon_lock = v;
        }
        if let Some(v) = store.get_bool(K_VEH_COCKPIT) {
            self.vehicle_cockpit = v;
        }
        if let Some(v) = store.get(K_SNAP_TURN).as_deref().and_then(SnapTurn::parse) {
            self.snap_turn = v;
        }
        if let Some(v) = store.get_f64(K_EYE_FORWARD) {
            self.eye_forward = v as f32;
        }
        if let Some(v) = store.get_f64(K_NEAR_CLIP) {
            self.near_clip = v as f32;
        }
        if let Some(v) = store.get_bool(K_INVERT_PITCH) {
            self.invert_pitch = v;
        }
        if let Some(v) = store.get_bool(K_INVERT_YAW) {
            self.invert_yaw = v;
        }
        if let Some(v) = store.get_bool(K_TRUE_SIZE) {
            self.true_size = v;
        }
        if let Some(v) = store.get(K_SCREEN_SIZE).as_deref().and_then(ScreenSize::parse) {
            self.screen_size = v;
        }
        if let Some(v) = store.get_bool(K_MENU_ON_SCREEN) {
            self.menu_on_screen = v;
        }
        if let Some(v) = store.get_bool(K_OPEN_SEAT_HEAD) {
            self.open_seat_head = v;
        }
        if let Some(v) = store.get_f64(K_OPEN_SEAT_TRIM) {
            self.open_seat_trim = v as f32;
        }
        if let Some(v) = store.get(K_HUD_MODE).as_deref().and_then(HudMode::parse) {
            self.hud_mode = v;
        }
        if let Some(v) = store.get(K_HUD_SIZE).as_deref().and_then(HudSize::parse) {
            self.hud_size = v;
        }
        if let Some(v) = store.get(K_HUD_PLACEMENT).as_deref().and_then(HudPlacement::parse) {
            self.hud_placement = v;
        }
        if let Some((v, diagnose)) = store.get(K_HUD_LAYER).as_deref().and_then(HudLayer::parse) {
            self.hud_layer = v;
            if diagnose {
                // Run once, then it is Auto again (saved now so it does not run every start).
                let _ = store.set(K_HUD_LAYER, v.as_str());
                vr_d3d12::start_hud_diagnose();
            }
        }
        if let Some(v) = store.get(K_HUD_INSET).as_deref().and_then(HudInset::parse) {
            self.hud_inset = v;
        }
        if let Some(v) = store.get(K_HUD_DISTANCE).as_deref().and_then(HudDistance::parse) {
            self.hud_distance = v;
        }
        if let Some(v) = store.get(K_COMFORT_SCREEN).as_deref().and_then(ComfortScreen::parse) {
            self.comfort_screen = v;
        }
        *self = self.clamped();
    }

    fn save_to_store(&self, g: &Game<'_>) {
        let store = g.store();
        let _ = store.set(K_ENABLED, if self.enabled { "true" } else { "false" });
        let _ = store.set(K_CAMERA_MODE, self.camera_mode.as_str());
        let _ = store.set(
            K_AUTO_NATIVE_FP,
            if self.auto_native_fp { "true" } else { "false" },
        );
        let _ = store.set(K_NATIVE_FP_FOV, format!("{:.0}", self.native_fp_fov));
        let _ = store.set(K_OUTPUT_MODE, self.output_mode.as_str());
        let _ = store.set(K_FOV, format!("{:.0}", self.fov));
        let _ = store.set(K_STEREO, self.stereo_mode.as_str());
        let _ = store.set(K_ANTI_BLUR, self.anti_blur_mode.as_str());
        let _ = store.set(K_IPD_MM, self.ipd_mm);
        let _ = store.set(K_DEPTH_SCALE, format!("{:.2}", self.depth_scale));
        let _ = store.set(K_TRACK_SOURCE, self.tracking_source.as_str());
        let _ = store.set(
            K_HEAD_TRACK,
            if self.tracking_source != TrackingSource::Off {
                "true"
            } else {
                "false"
            },
        );
        let _ = store.set(K_HEAD_SENS, format!("{:.2}", self.head_sensitivity));
        let _ = store.set(K_POS_LEAN, if self.positional_lean { "true" } else { "false" });
        let _ = store.set(K_DECOUPLED, if self.decoupled_look { "true" } else { "false" });
        let _ = store.set(K_HORIZON_LOCK, if self.horizon_lock { "true" } else { "false" });
        let _ = store.set(K_VEH_COCKPIT, if self.vehicle_cockpit { "true" } else { "false" });
        let _ = store.set(K_SNAP_TURN, self.snap_turn.as_str());
        let _ = store.set(K_EYE_FORWARD, format!("{:.2}", self.eye_forward));
        let _ = store.set(K_NEAR_CLIP, format!("{:.2}", self.near_clip));
        let _ = store.set(K_INVERT_PITCH, if self.invert_pitch { "true" } else { "false" });
        let _ = store.set(K_INVERT_YAW, if self.invert_yaw { "true" } else { "false" });
        let _ = store.set(K_TRUE_SIZE, if self.true_size { "true" } else { "false" });
        let _ = store.set(K_SCREEN_SIZE, self.screen_size.as_str());
        let _ = store.set(K_MENU_ON_SCREEN, if self.menu_on_screen { "true" } else { "false" });
        let _ = store.set(K_OPEN_SEAT_HEAD, if self.open_seat_head { "true" } else { "false" });
        let _ = store.set(K_OPEN_SEAT_TRIM, format!("{:.2}", self.open_seat_trim));
        let _ = store.set(K_HUD_MODE, self.hud_mode.as_str());
        let _ = store.set(K_HUD_SIZE, self.hud_size.as_str());
        let _ = store.set(K_HUD_PLACEMENT, self.hud_placement.as_str());
        let _ = store.set(K_HUD_LAYER, self.hud_layer.as_str());
        let _ = store.set(K_HUD_INSET, self.hud_inset.as_str());
        let _ = store.set(K_HUD_DISTANCE, self.hud_distance.as_str());
        let _ = store.set(K_COMFORT_SCREEN, self.comfort_screen.as_str());
    }

    /// Half-IPD in metres scaled by `depth_scale` (for AER left/right eye offset).
    fn half_ipd_meters(&self) -> f32 {
        (self.ipd_mm as f32 * 0.001) * 0.5 * self.depth_scale
    }

    /// Cycles to the next `DEPTH_SCALE_PRESETS` value (`0.5x` -> `1.0x` -> ... -> `3.0x` -> `0.5x`).
    fn next_depth_scale_preset(&self) -> f32 {
        for &preset in DEPTH_SCALE_PRESETS {
            if preset > self.depth_scale + 0.05 {
                return preset;
            }
        }
        DEPTH_SCALE_PRESETS[0]
    }
}

// --- Runtime State ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
struct Attachment {
    ped_addr: usize,
    ped_slot: u32,
    offset: Vec3,
}

#[derive(Default)]
struct VrState {
    config: VrConfig,
    openxr: OpenXrTracker,
    tracker: OpenTrackReceiver,
    // Native D3D12 OpenXR bridge state (consumed from vr_d3d12 Present thread)
    native_hooks_attempted: bool,
    native_hooks_ok: bool,
    native_hook_err: Option<String>,
    native_pose_seq: u64,
    native_has_pose: bool,
    native_latest: RawPose,
    native_zero: RawPose,
    native_last_pose_ms: u64,
    last_native_diag_log_ms: u64,
    last_openxr_log_err: Option<String>,
    opentrack_logged_open: bool,
    cam: Option<Camera>,
    tick: Option<TaskId>,
    attachment: Option<Attachment>,
    paused_reason: PauseReason,
    applied_fov: f32,
    applied_near_clip: f32,
    far_clip: f32,
    /// Zero head-bob smoothed ped-local head anchor.
    smoothed_head_local: Option<Vec3>,
    last_in_vehicle: bool,
    /// AER eye phase: `false` = left eye (-IPD/2), `true` = right eye (+IPD/2).
    aer_right_eye: bool,
    /// Accumulated yaw offset from Comfort Snap Turn (radians).
    snap_yaw_offset: f32,
    /// True while the right stick is held past the snap threshold (prevents repeat triggers).
    snap_latched: bool,
    /// Last menu refresh timestamp (ms) so live tracker status updates cleanly while menu is open.
    last_menu_refresh_ms: u64,
    /// Rate-limited timestamp for VR camera activation errors.
    last_cam_err_log_ms: u64,
    /// Tracks whether we have logged VR camera activation since last pause/disable.
    logged_cam_active: bool,
    /// True while the VIper VR in-game menu is open (pauses native mouse-look injection).
    menu_open: bool,
    /// Direct controller for GTA VI's native first-person view (`camViewModeDirector`).
    native_fp: NativeFpController,
    /// Rate-limits logging if `camViewModeDirector` is unavailable on an unsupported game build.
    logged_native_fp_unavailable: bool,
    /// Rate-limits logging if the viewport FOV hook could not be installed.
    logged_fov_hook_err: bool,
    /// Loaded anti-blur timecycle modifier DataFile (`viper_vr_sharp.xml`).
    sharp_tc_file: Option<DataFile>,
    /// True while `viper_vr_sharp` timecycle modifier is currently applied.
    sharp_tc_active: bool,
    /// Last timestamp (ms) we refreshed `viper_vr_sharp` timecycle modifier.
    last_sharp_tc_ms: u64,
    /// Screen View turned on by the player (menu row or the `screen_view` action). Not saved.
    screen_view_on: bool,
    /// HUD panels in Peek mode: when the current peek ends (ms, `Game::now_ms`).
    hud_peek_until_ms: u64,
    /// The time of the last tick (ms), for the peek.
    now_ms: u64,
    /// Open-seat head anchor: current (smoothed) camera lift in metres.
    head_lift: f32,
    /// Logged the first time the open-seat head anchor engaged this session.
    logged_head_lift: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PauseReason {
    #[default]
    None,
    Cutscene,
    VehicleYield,
    Dead,
}

type Shared = Rc<RefCell<VrState>>;

// --- Registration ----------------------------------------------------------------------------------

#[cfg_attr(test, allow(dead_code))]
fn register(m: &mut Mod) {
    m.author("VIper").description(
        "VIper VR v0.3.13: true full-headset native D3D12 OpenXR VR (XR_KHR_D3D12_enable) for GTA VI with direct Native First-Person camera toggle & adjustable VR FP FOV (85-125 deg, default 108 deg), adjustable 3D Depth Scale stereo convergence, per-eye ATW anti-blur & motion-blur suppression, 60-90 Hz zero-lag head tracking, and headless OpenXR / OpenTrack fallback.",
    );

    let shared: Shared = Rc::new(RefCell::new(VrState::default()));

    // Standardized Mod Menu (auto-assigned free F5-F12 key in VIper Key Bindings).
    m.mod_menu(VrMenu {
        shared: shared.clone(),
    });

    // Live Recenter VR View action (default Home, rebindable in Key Bindings).
    let s = shared.clone();
    m.action("recenter", Key::Home, move |g| recenter_vr(g, &s));

    // Screen View: the whole game (menus, map, HUD) on a flat screen. Unbound by default; bind a
    // key in Key Bindings, or use the row in the VR menu.
    let s = shared.clone();
    m.unbound_action("screen_view", move |g| toggle_screen_view(g, &s));

    // HUD Peek: the HUD panels for a few seconds (the game's own show-HUD button does the same).
    let s = shared.clone();
    m.unbound_action("hud_peek", move |_| {
        start_hud_peek(&s);
        Ok(())
    });

    // Motion controllers for the VIper VR Motion Controls add-on. Nothing happens until an add-on
    // calls this; see `motion_input`.
    m.export(
        "motion.attach",
        "-> [abi, block address]: hand controllers for an add-on (VIper VR Motion Controls)",
        |_, _| {
            let addr = motion_input::attach(viper_rt::sys::now_ms());
            Ok(viper::Args::new().with(motion_input::BLOCK_ABI as i64).with(addr as i64))
        },
    );

    // Optional unbound VR toggle action so players can bind a direct toggle key if desired.
    let s = shared.clone();
    m.unbound_action("toggle_vr", move |g| toggle_vr(g, &s));

    // Load persisted settings and start VR rig + native D3D12 OpenXR / fallback tracking once in-world.
    let s = shared.clone();
    m.on_start(move |g| {
        let now_ms = g.now_ms();
        {
            let mut st = s.borrow_mut();
            st.config.load_from_store(g);
            if st.config.enabled {
                sync_trackers(&mut st, now_ms);
            }
        }
        let (
            should_enable,
            cam_mode,
            auto_fp,
            fp_fov,
            output_mode,
            fov,
            stereo,
            anti_blur,
            depth,
            source,
        ) = {
            let st = s.borrow();
            (
                st.config.enabled,
                st.config.camera_mode,
                st.config.auto_native_fp,
                st.config.native_fp_fov,
                st.config.output_mode.as_str(),
                st.config.fov,
                st.config.stereo_mode.as_str(),
                st.config.anti_blur_mode.as_str(),
                st.config.depth_scale,
                st.config.tracking_source.as_str(),
            )
        };
        if should_enable {
            apply_sharp_timecycle(g, &s, now_ms);
            start_vr_loop(g, &s);
            if cam_mode == CameraMode::ScriptCameraRig {
                let _ = try_activate_camera(g, &s);
            }
            // Native First-Person is switched on by the VR tick once the player is in-world
            // (switching during loading could be reset by the game and never retried).
        }
        viper::log!(
            "viper-vr v{} ready (enabled={}, cam={}, auto_fp={}, fp_fov={:.0}°, output={}, fov={:.0}°, stereo={}, anti_blur={}, depth={:.2}x, tracking={})",
            MOD_VERSION,
            should_enable,
            cam_mode.as_str(),
            auto_fp,
            fp_fov,
            output_mode,
            fov,
            stereo,
            anti_blur,
            depth,
            source
        );
        Ok(())
    });

    // HUD Inset: the game's safe zone while VR is on, the player's own otherwise (once a second).
    let s = shared.clone();
    m.on_start(move |g| {
        let s2 = s.clone();
        g.every(HUD_INSET_TICK_MS, move |g| {
            sync_hud_inset(g, &s2);
            Ok(Flow::Continue)
        });
        Ok(())
    });

    // Cleanly restore camera, unhook D3D12/DXGI vtables, and close OpenXR + UDP on unload.
    let s = shared.clone();
    m.on_unload(move |g| {
        restore_hud_inset(g);
        shutdown_vr(g, &s, true);
        viper::log!("viper-vr: unloaded cleanly (camera restored, D3D12 hooks & OpenXR/UDP closed)");
        Ok(())
    });

    // React immediately to death and vehicle entry/exit.
    let s = shared.clone();
    m.on_game_event(move |g, ev| match ev {
        GameEvent::PlayerDied => {
            if s.borrow().config.enabled {
                release_active_camera(g, &s, PauseReason::Dead);
            }
            Ok(())
        }
        GameEvent::EnteredVehicle { .. } | GameEvent::LeftVehicle { .. } => {
            // Reset head-bob smoother so seated/standing eye height transitions crisply.
            s.borrow_mut().smoothed_head_local = None;
            Ok(())
        }
        _ => Ok(()),
    });
}

// --- Core Lifecycle --------------------------------------------------------------------------------

fn start_vr_loop(g: &Game<'_>, shared: &Shared) {
    let mut st = shared.borrow_mut();
    if st.tick.is_some() {
        return;
    }
    let s = shared.clone();
    let task = g.every(TICK_MS, move |g| tick_vr(g, &s));
    st.tick = Some(task);
}

fn stop_vr_loop(g: &Game<'_>, shared: &Shared) {
    let tick = shared.borrow_mut().tick.take();
    if let Some(t) = tick {
        g.cancel(t);
    }
}

fn release_active_camera(g: &Game<'_>, shared: &Shared, reason: PauseReason) {
    let cam = {
        let mut st = shared.borrow_mut();
        st.paused_reason = reason;
        st.attachment = None;
        st.smoothed_head_local = None;
        st.logged_cam_active = false;
        st.cam.take()
    };
    if let Some(c) = cam {
        let _ = g.stop_rendering_cameras(0);
        c.destroy();
    }
}

fn native_pose_connected(st: &VrState, now_ms: u64) -> bool {
    st.native_has_pose
        && now_ms.saturating_sub(st.native_last_pose_ms) <= openxr::OPENXR_CONNECTED_TIMEOUT_MS
}

fn native_head_pose(st: &VrState, now_ms: u64) -> Option<HeadPose> {
    if !native_pose_connected(st, now_ms) {
        return None;
    }
    Some(relative_pose(
        st.native_latest,
        st.native_zero,
        st.config.head_sensitivity,
        st.config.positional_lean,
    ))
}

fn sync_trackers(st: &mut VrState, now_ms: u64) {
    let cfg = st.config;
    let source = cfg.tracking_source;
    let want_native = cfg.enabled
        && cfg.output_mode == VrOutputMode::NativeD3d12
        && source.uses_openxr();

    if want_native {
        if !st.native_hooks_attempted {
            st.native_hooks_attempted = true;
            match vr_d3d12::install_hooks() {
                Ok(()) => {
                    st.native_hooks_ok = true;
                    st.native_hook_err = None;
                }
                Err(e) => {
                    st.native_hooks_ok = false;
                    viper::log!(
                        "viper-vr[d3d12]: hook install unavailable ({}); falling back to headless/OpenTrack",
                        e
                    );
                    st.native_hook_err = Some(e);
                }
            }
        }
        if st.native_hooks_ok {
            vr_d3d12::set_anti_blur_mode(cfg.anti_blur_mode.to_render_mode());
            vr_d3d12::set_stereo_depth(
                cfg.ipd_mm,
                cfg.depth_scale,
                cfg.camera_mode == CameraMode::NativeFirstPerson,
            );
            vr_d3d12::set_active(
                true,
                cfg.stereo_mode == StereoMode::Aer
                    && cfg.anti_blur_mode != AntiBlurMode::MonoCrisp,
            );
            if let Some(sample) = vr_d3d12::latest_pose_sample() {
                if sample.seq != st.native_pose_seq {
                    st.native_pose_seq = sample.seq;
                    if !st.native_has_pose {
                        st.native_zero = sample.pose;
                    }
                    st.native_latest = sample.pose;
                    st.native_has_pose = true;
                    st.native_last_pose_ms = now_ms;
                }
            }
            // Rate-limited stage diagnostic logging while waiting for native frames.
            if now_ms.saturating_sub(st.last_native_diag_log_ms) >= 10_000 {
                let snap = vr_d3d12::snapshot();
                if snap.frames_submitted == 0 {
                    st.last_native_diag_log_ms = now_ms;
                    viper::log!("viper-vr[d3d12]: status {}", snap.diagnostic_summary());
                }
            }
        }
    } else {
        vr_d3d12::set_active(false, false);
    }

    // Use headless XR_MND_headless only when Native D3D12 VR is disabled OR unavailable/fatal.
    let native_owns_openxr =
        want_native && st.native_hooks_ok && !vr_d3d12::has_fatal_xr_error();
    let want_headless_xr = source.uses_openxr() && !native_owns_openxr;

    if want_headless_xr {
        match st.openxr.ensure_open(now_ms) {
            Ok(true) => {
                st.last_openxr_log_err = None;
                let rt = st.openxr.runtime_name();
                let label = if rt.is_empty() { "OpenXR" } else { rt };
                viper::log!(
                    "viper-vr: OpenXR headless session opened (runtime={}, vdxr={})",
                    label,
                    st.openxr.is_vdxr()
                );
            }
            Ok(false) => {}
            Err(reason) => {
                if st.last_openxr_log_err.as_deref() != Some(reason.as_str()) {
                    if source == TrackingSource::Auto {
                        viper::log!(
                            "viper-vr: OpenXR unavailable ({}); falling back to OpenTrack UDP :{}",
                            reason,
                            opentrack::OPENTRACK_PORT
                        );
                    } else {
                        viper::log!("viper-vr: OpenXR unavailable ({})", reason);
                    }
                    st.last_openxr_log_err = Some(reason);
                }
            }
        }
        if st.openxr.is_open() {
            st.openxr.poll(now_ms);
        }
    } else if st.openxr.is_open() {
        st.openxr.close();
        st.last_openxr_log_err = None;
    }

    let any_xr_connected =
        native_pose_connected(st, now_ms) || st.openxr.is_connected(now_ms);
    let want_opentrack = match source {
        TrackingSource::OpenTrackOnly => true,
        TrackingSource::Auto => !any_xr_connected,
        TrackingSource::OpenXrOnly | TrackingSource::Off => false,
    };

    if want_opentrack {
        if !st.tracker.is_open() {
            let opened = st.tracker.ensure_open();
            if !st.opentrack_logged_open {
                st.opentrack_logged_open = true;
                viper::log!(
                    "viper-vr: OpenTrack UDP 127.0.0.1:{} {}",
                    opentrack::OPENTRACK_PORT,
                    if opened { "listening" } else { "bind failed" }
                );
            }
        }
        st.tracker.poll(now_ms);
    } else if st.tracker.is_open() {
        st.tracker.close();
        st.opentrack_logged_open = false;
    }
}

fn active_head_pose(st: &VrState, now_ms: u64) -> Option<HeadPose> {
    let cfg = st.config;
    match cfg.tracking_source {
        TrackingSource::Auto => native_head_pose(st, now_ms)
            .or_else(|| {
                st.openxr
                    .current_pose(now_ms, cfg.head_sensitivity, cfg.positional_lean)
            })
            .or_else(|| {
                st.tracker
                    .current_pose(now_ms, cfg.head_sensitivity, cfg.positional_lean)
            }),
        TrackingSource::OpenXrOnly => native_head_pose(st, now_ms).or_else(|| {
            st.openxr
                .current_pose(now_ms, cfg.head_sensitivity, cfg.positional_lean)
        }),
        TrackingSource::OpenTrackOnly => {
            st.tracker
                .current_pose(now_ms, cfg.head_sensitivity, cfg.positional_lean)
        }
        TrackingSource::Off => None,
    }
}

fn format_pose_angles(pose: HeadPose) -> String {
    let y = pose.rotation.yaw.to_degrees();
    let p = pose.rotation.pitch.to_degrees();
    let r = pose.rotation.roll.to_degrees();
    format!("Y:{y:+.0}° P:{p:+.0}° R:{r:+.0}°")
}

fn format_connected_status(prefix: &str, pose: Option<HeadPose>) -> String {
    match pose {
        Some(hp) => format!("{prefix} ({})", format_pose_angles(hp)),
        None => String::from(prefix),
    }
}

fn format_native_vr_status(
    snap: &vr_d3d12::NativeVrSnapshot,
    pose: Option<HeadPose>,
) -> String {
    let prefix = if snap.is_vdxr {
        "VDXR Native VR"
    } else {
        "OpenXR Native VR"
    };
    let fps = snap.fps_whole();
    match (pose, fps > 0) {
        (Some(hp), true) => format!("{prefix} ({} | {fps}fps)", format_pose_angles(hp)),
        (Some(hp), false) => format!("{prefix} ({})", format_pose_angles(hp)),
        (None, true) => format!("{prefix} ({fps}fps)"),
        (None, false) => format!("{prefix} ({})", openxr::xr_session_state_name(snap.xr_state)),
    }
}

fn tracking_status_label(st: &VrState, now_ms: u64) -> String {
    let cfg = st.config;
    if cfg.output_mode == VrOutputMode::NativeD3d12 && cfg.tracking_source.uses_openxr() {
        let snap = vr_d3d12::snapshot();
        if snap.has_stage(vr_d3d12::STAGE_XR_D3D12_SESSION_OK) {
            return format_native_vr_status(&snap, native_head_pose(st, now_ms));
        }
    }
    match cfg.tracking_source {
        TrackingSource::Off => String::from("Off (Mouse / Stick)"),
        TrackingSource::OpenXrOnly => {
            if st.openxr.is_connected(now_ms) {
                let pose = st
                    .openxr
                    .current_pose(now_ms, cfg.head_sensitivity, cfg.positional_lean);
                let prefix = if st.openxr.is_vdxr() {
                    "VDXR Connected"
                } else {
                    "OpenXR Connected"
                };
                format_connected_status(prefix, pose)
            } else if st.openxr.is_untracked() {
                if st.openxr.is_vdxr() {
                    String::from("VDXR Untracked (No HMD Pose)")
                } else {
                    String::from("OpenXR Untracked (No HMD Pose)")
                }
            } else {
                String::from("Waiting...")
            }
        }
        TrackingSource::OpenTrackOnly => {
            if st.tracker.is_connected(now_ms) {
                let pose = st
                    .tracker
                    .current_pose(now_ms, cfg.head_sensitivity, cfg.positional_lean);
                format_connected_status("OpenTrack :4242", pose)
            } else {
                String::from("Waiting...")
            }
        }
        TrackingSource::Auto => {
            if st.openxr.is_connected(now_ms) {
                let pose = st
                    .openxr
                    .current_pose(now_ms, cfg.head_sensitivity, cfg.positional_lean);
                let prefix = if st.openxr.is_vdxr() {
                    "VDXR Connected"
                } else {
                    "OpenXR Connected"
                };
                format_connected_status(prefix, pose)
            } else if st.tracker.is_connected(now_ms) {
                let pose = st
                    .tracker
                    .current_pose(now_ms, cfg.head_sensitivity, cfg.positional_lean);
                format_connected_status("OpenTrack :4242", pose)
            } else if st.openxr.is_untracked() {
                if st.openxr.is_vdxr() {
                    String::from("VDXR Untracked (No HMD Pose)")
                } else {
                    String::from("OpenXR Untracked (No HMD Pose)")
                }
            } else {
                String::from("Waiting...")
            }
        }
    }
}

fn apply_sharp_timecycle(g: &Game<'_>, shared: &Shared, now_ms: u64) {
    let need_load = shared.borrow().sharp_tc_file.is_none();
    if need_load {
        match g.load_data_bytes(
            DataFileKind::TimecycleModifiers,
            "viper_vr_sharp.xml",
            VR_SHARP_XML,
        ) {
            Ok(f) => {
                shared.borrow_mut().sharp_tc_file = Some(f);
            }
            Err(_) => return,
        }
    }
    if g.set_timecycle_modifier(VR_SHARP_MODIFIER_NAME).is_ok() {
        let _ = g.set_timecycle_modifier_strength(1.0);
        let mut st = shared.borrow_mut();
        st.sharp_tc_active = true;
        st.last_sharp_tc_ms = now_ms;
    }
}

fn clear_sharp_timecycle(g: &Game<'_>, shared: &Shared, unload_file: bool) {
    let (was_active, file_to_unload) = {
        let mut st = shared.borrow_mut();
        let active = st.sharp_tc_active;
        st.sharp_tc_active = false;
        st.last_sharp_tc_ms = 0;
        let f = if unload_file {
            st.sharp_tc_file.take()
        } else {
            None
        };
        (active, f)
    };
    if was_active {
        g.clear_timecycle_modifier();
    }
    if let Some(f) = file_to_unload {
        g.unload_data_file(f);
    }
}

/// Directly activates GTA VI's native first-person view via `camViewModeDirector` (`0x0504_7900`).
/// Works both on foot and inside vehicles with zero simulated key taps.
fn ensure_native_fp_enabled(shared: &Shared, manual: bool) -> Option<bool> {
    let Some(currently_fp) = native_fp::is_native_fp_active() else {
        let mut st = shared.borrow_mut();
        if !st.logged_native_fp_unavailable {
            st.logged_native_fp_unavailable = true;
            viper::log!(
                "viper-vr: native first-person camViewModeDirector unavailable (build mismatch?)"
            );
        }
        return None;
    };
    let should_enable = {
        let mut st = shared.borrow_mut();
        if manual {
            st.native_fp.trigger_manual_enable(currently_fp)
        } else {
            st.native_fp.step_auto_enable(currently_fp)
        }
    };
    if should_enable {
        if native_fp::set_native_fp(true) {
            viper::log!(
                "viper-vr: enabled native first-person directly (manual={})",
                manual
            );
            return Some(true);
        }
        return None;
    }
    Some(currently_fp)
}

/// Applies or disables the per-frame Native First-Person FOV override (`85°–125°`, default `108°`).
fn sync_native_fp_fov(shared: &Shared, paused: bool) {
    let (vr_enabled, is_native_fp_mode, fov_deg) = {
        let st = shared.borrow();
        (
            st.config.enabled,
            st.config.camera_mode == CameraMode::NativeFirstPerson,
            st.config.native_fp_fov,
        )
    };
    let fp_active = if vr_enabled && is_native_fp_mode && !paused {
        native_fp::is_native_fp_active().unwrap_or(false)
    } else {
        false
    };
    let (active, clamped) =
        compute_fov_override(vr_enabled, is_native_fp_mode, fp_active, paused, fov_deg);
    if let Some(err) = native_fp::set_fov_override(active, clamped) {
        let mut st = shared.borrow_mut();
        if !st.logged_fov_hook_err {
            st.logged_fov_hook_err = true;
            viper::log!("viper-vr: Native FP FOV hook unavailable ({err})");
        }
    }
}

fn restore_native_fp_if_switched(shared: &Shared, unhook_d3d12: bool) {
    // Always restore GTA VI's default FOV first.
    let _ = native_fp::set_fov_override(false, DEFAULT_NATIVE_FP_FOV);
    let currently_fp = native_fp::is_native_fp_active().unwrap_or(false);
    let need_restore = shared
        .borrow_mut()
        .native_fp
        .take_restore_needed(currently_fp);
    if need_restore && native_fp::set_native_fp(false) {
        viper::log!("viper-vr: restored third-person view from Native First-Person");
    }
    if unhook_d3d12 {
        native_fp::uninstall_fov_hook();
    }
}

fn shutdown_vr(g: &Game<'_>, shared: &Shared, unhook_d3d12: bool) {
    stop_vr_loop(g, shared);
    clear_open_seat_head(shared);
    vr_d3d12::set_screen_view(false, vr_d3d12::SCREEN_SIZE_MEDIUM_DEG);
    restore_native_fp_if_switched(shared, unhook_d3d12);
    clear_sharp_timecycle(g, shared, unhook_d3d12);
    vr_d3d12::set_native_look(false, DEFAULT_HEAD_SENS);
    if unhook_d3d12 {
        vr_d3d12::shutdown();
    } else {
        vr_d3d12::set_active(false, false);
    }
    let cam = {
        let mut st = shared.borrow_mut();
        st.openxr.close();
        st.tracker.close();
        st.native_has_pose = false;
        st.native_last_pose_ms = 0;
        if unhook_d3d12 {
            st.native_hooks_attempted = false;
            st.native_hooks_ok = false;
            st.native_hook_err = None;
        }
        st.last_openxr_log_err = None;
        st.opentrack_logged_open = false;
        st.attachment = None;
        st.smoothed_head_local = None;
        st.paused_reason = PauseReason::None;
        st.logged_cam_active = false;
        st.native_fp.reset();
        st.cam.take()
    };
    if let Some(c) = cam {
        let _ = g.stop_rendering_cameras(0);
        c.destroy();
    }
}

fn toggle_screen_view(g: &Game<'_>, shared: &Shared) -> Result<()> {
    let on = {
        let mut st = shared.borrow_mut();
        st.screen_view_on = !st.screen_view_on;
        st.screen_view_on
    };
    sync_screen_view(shared);
    g.notify(if on {
        "VIper VR: Screen View ON (whole game on a flat screen)"
    } else {
        "VIper VR: Screen View OFF"
    })
}

/// Whether the flat screen should be up now (player's toggle, or this mod's menu is open).
fn screen_view_wanted(st: &VrState) -> bool {
    st.config.enabled && (st.screen_view_on || (st.menu_open && st.config.menu_on_screen))
}

/// Whether the HUD panels should be drawn in normal play (Screen View hides them).
fn hud_view_wanted(st: &VrState) -> bool {
    st.config.enabled && hud_panels_shown(st.config.hud_mode, st.now_ms, st.hud_peek_until_ms)
}

/// Starts (or extends) a HUD peek.
fn start_hud_peek(shared: &Shared) {
    {
        let mut st = shared.borrow_mut();
        st.hud_peek_until_ms = st.now_ms.saturating_add(HUD_PEEK_MS);
    }
    sync_screen_view(shared);
}

/// The game's own "show HUD" control (D-pad Down in play).
const CTRL_HUD_SPECIAL: controls::Control = controls::Control::named("INPUT_HUD_SPECIAL");

/// Pushes the Screen View state and the True Size image mapping to the compositor.
fn sync_screen_view(shared: &Shared) {
    let st = shared.borrow();
    let cfg = st.config;
    vr_d3d12::set_hud_layer(cfg.hud_layer == HudLayer::Auto);
    vr_d3d12::set_screen_view(screen_view_wanted(&st), cfg.screen_size.hfov_deg());
    vr_d3d12::set_hud_view(
        hud_view_wanted(&st),
        cfg.hud_size.hfov_deg(),
        cfg.hud_placement.code(),
        cfg.hud_distance.0,
    );
    vr_d3d12::set_comfort_screen(if cfg.enabled { cfg.comfort_screen.scale() } else { 1.0 });
    // True Size only in live play: cutscenes, death and the vehicle yield keep filling the view.
    let game_vfov = if st.paused_reason != PauseReason::None {
        0.0
    } else {
        native_fp::last_frame_fov_deg().unwrap_or(if cfg.camera_mode == CameraMode::ScriptCameraRig {
            cfg.fov
        } else {
            0.0
        })
    };
    vr_d3d12::set_image_mapping(cfg.true_size, game_vfov);
}

/// Player eye position in world space from the ped's origin, basis (`[right, forward, up]`) and
/// the eye point in ped-local coordinates.
fn eye_world_from_local(origin: Vec3, basis: [Vec3; 3], local: Vec3) -> Vec3 {
    let [right, fwd, up] = basis;
    origin + right * local.x + fwd * local.y + up * local.z
}

/// Open-seat head anchor: raises the native first-person camera to the rider's eyes on scooters,
/// motorbikes, bicycles, quads and open boats, where the game's camera sits at chest height.
fn update_open_seat_head(shared: &Shared, me: &Ped<'_>, in_vehicle: bool) {
    let (enabled, trim, prev) = {
        let st = shared.borrow();
        (st.config.open_seat_head, st.config.open_seat_trim, st.head_lift)
    };
    let fp_active = native_fp::is_native_fp_active().unwrap_or(false);
    let target = if enabled && in_vehicle && fp_active {
        match (
            native_fp::last_frame_camera(),
            read_head_bone_local(me),
            me.position(),
            me.basis(),
        ) {
            (Some((cam, _)), Some(local), Ok(origin), Ok(basis)) => {
                let eye = eye_world_from_local(origin, basis, local);
                native_fp::open_seat_lift_target(cam, [eye.x, eye.y, eye.z], trim)
            }
            _ => prev,
        }
    } else {
        0.0
    };
    let next = if target == 0.0 && (!enabled || !in_vehicle || !fp_active) {
        0.0
    } else {
        native_fp::smooth_lift(prev, target)
    };
    let log_now = {
        let mut st = shared.borrow_mut();
        st.head_lift = next;
        let first = next > 0.05 && !st.logged_head_lift;
        if first {
            st.logged_head_lift = true;
        }
        first
    };
    if let Some(err) = native_fp::set_head_lift(next > 0.0, next) {
        viper::log!("viper-vr: open-seat head anchor unavailable ({err})");
    }
    if log_now {
        viper::log!(
            "viper-vr: open-seat head anchor engaged (camera raised {:.2} m to eye level)",
            next
        );
    }
}

fn clear_open_seat_head(shared: &Shared) {
    shared.borrow_mut().head_lift = 0.0;
    let _ = native_fp::set_head_lift(false, 0.0);
}

fn toggle_vr(g: &Game<'_>, shared: &Shared) -> Result<()> {
    let next = !shared.borrow().config.enabled;
    set_vr_enabled(g, shared, next)?;
    g.notify(if next { "VIper VR: ON" } else { "VIper VR: OFF" })
}

fn set_vr_enabled(g: &Game<'_>, shared: &Shared, on: bool) -> Result<()> {
    {
        let mut st = shared.borrow_mut();
        st.config.enabled = on;
        st.config.save_to_store(g);
    }
    if on {
        let now_ms = g.now_ms();
        let (cam_mode, auto_fp) = {
            let mut st = shared.borrow_mut();
            st.openxr.reset_backoff();
            if vr_d3d12::has_fatal_xr_error() || vr_d3d12::snapshot().frames_submitted == 0 {
                vr_d3d12::request_reinit();
            }
            sync_trackers(&mut st, now_ms);
            st.paused_reason = PauseReason::None;
            st.native_fp.reset();
            (st.config.camera_mode, st.config.auto_native_fp)
        };
        apply_sharp_timecycle(g, shared, now_ms);
        vr_d3d12::reset_look_delta();
        start_vr_loop(g, shared);
        if cam_mode == CameraMode::ScriptCameraRig {
            let _ = try_activate_camera(g, shared);
        } else {
            if auto_fp {
                ensure_native_fp_enabled(shared, false);
            }
            sync_native_fp_fov(shared, false);
        }
        sync_hud_inset(g, shared);
        viper::log!("viper-vr: enabled (cam={})", cam_mode.as_str());
    } else {
        shutdown_vr(g, shared, false);
        sync_hud_inset(g, shared);
        viper::log!("viper-vr: disabled");
    }
    Ok(())
}

const HUD_INSET_TICK_MS: u64 = 1_000;

/// The player's own safe zone, while ours is in place.
fn hud_inset_saved(g: &Game<'_>) -> Option<hud_inset::SafeZone> {
    g.store().get(K_HUD_INSET_SAVED).as_deref().and_then(hud_inset::SafeZone::from_store)
}

/// HUD Inset, one step: ours while VR is on (the player's value saved first, in the store, so a
/// crash cannot lose it), the player's back otherwise. Only in the world, where the game's
/// settings are loaded.
fn sync_hud_inset(g: &Game<'_>, shared: &Shared) {
    if g.player().is_err() {
        return;
    }
    let Some(now) = hud_inset::read() else { return };
    let cfg = shared.borrow().config;
    let want = hud_inset::wanted(cfg.enabled, cfg.hud_inset.0);
    let saved = hud_inset_saved(g);
    let (keep, ask) = hud_inset::step(want, now, saved);
    if keep != saved {
        let store = g.store();
        match keep {
            Some(z) => {
                let _ = store.set(K_HUD_INSET_SAVED, z.to_store());
            }
            None => {
                store.remove(K_HUD_INSET_SAVED);
            }
        }
        let _ = store.save();
    }
    if let Some(z) = ask {
        let r = hud_inset::request(z);
        if r != hud_inset::Outcome::Busy {
            viper::log!(
                "viper-vr[hud-inset]: safe zone {:.2}x{:.2} -> {:.2}x{:.2} ({:?}, {})",
                now.x,
                now.y,
                z.x,
                z.y,
                r,
                if want.is_some() { "VR on" } else { "the player's own" }
            );
        }
    }
}

/// On unload: hand the player's own safe zone back now (kept in the store until the game has it,
/// so the next start finishes the job if the game closes first).
fn restore_hud_inset(g: &Game<'_>) {
    if let Some(z) = hud_inset_saved(g) {
        let r = hud_inset::request(z);
        viper::log!("viper-vr[hud-inset]: unload, safe zone back to {:.2}x{:.2} ({:?})", z.x, z.y, r);
    }
}

fn recenter_vr(g: &Game<'_>, shared: &Shared) -> Result<()> {
    let now_ms = g.now_ms();
    let (native_conn, xr_conn, xr_vdxr, ot_conn) = {
        let mut st = shared.borrow_mut();
        if st.native_has_pose {
            st.native_zero = st.native_latest;
        }
        st.openxr.recenter();
        st.tracker.recenter();
        vr_d3d12::reset_look_delta();
        vr_d3d12::reanchor_screen();
        st.snap_yaw_offset = 0.0;
        st.smoothed_head_local = None;
        let snap = vr_d3d12::snapshot();
        (
            native_pose_connected(&st, now_ms),
            st.openxr.is_connected(now_ms),
            snap.is_vdxr || st.openxr.is_vdxr(),
            st.tracker.is_connected(now_ms),
        )
    };
    if native_conn {
        g.notify(if xr_vdxr {
            "VIper VR: Recentered (VDXR Native VR 6DOF zeroed)"
        } else {
            "VIper VR: Recentered (OpenXR Native VR 6DOF zeroed)"
        })
    } else if xr_conn {
        g.notify(if xr_vdxr {
            "VIper VR: Recentered (VDXR OpenXR 6DOF zeroed)"
        } else {
            "VIper VR: Recentered (OpenXR 6DOF zeroed)"
        })
    } else if ot_conn {
        g.notify("VIper VR: Recentered (OpenTrack 6DOF zeroed)")
    } else {
        g.notify("VIper VR: View recentered")
    }
}

fn try_activate_camera(g: &Game<'_>, shared: &Shared) -> Result<()> {
    if g.cutscene_active() {
        shared.borrow_mut().paused_reason = PauseReason::Cutscene;
        return Ok(());
    }
    let me = g.player()?;
    if me.death_state().is_ok_and(|d| d.is_dead()) {
        shared.borrow_mut().paused_reason = PauseReason::Dead;
        return Ok(());
    }
    let in_vehicle = me.vehicle()?.is_some();
    let cfg = shared.borrow().config;
    if in_vehicle && !cfg.vehicle_cockpit {
        shared.borrow_mut().paused_reason = PauseReason::VehicleYield;
        return Ok(());
    }
    if g.cameras_rendering() && shared.borrow().cam.is_none() {
        // Yield politely if another mod (e.g. Photo Mode) currently owns a script camera.
        return Ok(());
    }

    let initial_local = read_head_bone_local(&me).unwrap_or(if in_vehicle {
        FALLBACK_VEH_HEAD
    } else {
        FALLBACK_FOOT_HEAD
    });
    let gp = g.gameplay_camera();
    let rot = sanitize_rotation(gp.rotation, true);
    let start_pos = me.position()? + Vec3::new(0.0, 0.0, initial_local.z);

    let cam = g.create_camera(start_pos, rot, cfg.fov)?;
    let far_clip = g.rendered_clip().1.max(MIN_FAR_CLIP);
    let _ = cam.set_clip(cfg.near_clip, far_clip);
    if let Err(e) = cam.attach_to(&me.entity(), initial_local) {
        cam.destroy();
        return Err(e);
    }
    if let Err(e) = g.render_cameras(&cam, 0) {
        cam.destroy();
        return Err(e);
    }

    let should_log = {
        let mut st = shared.borrow_mut();
        st.cam = Some(cam);
        st.attachment = Some(Attachment {
            ped_addr: me.entity().address(),
            ped_slot: me.entity().slot(),
            offset: initial_local,
        });
        st.smoothed_head_local = Some(initial_local);
        st.last_in_vehicle = in_vehicle;
        st.applied_fov = cfg.fov;
        st.applied_near_clip = cfg.near_clip;
        st.far_clip = far_clip;
        st.paused_reason = PauseReason::None;
        let first = !st.logged_cam_active;
        st.logged_cam_active = true;
        first
    };
    if should_log {
        viper::log!(
            "viper-vr: VR camera active (in_vehicle={}, fov={:.0}°, rendering={})",
            in_vehicle,
            cfg.fov,
            cam.is_rendering()
        );
    }
    Ok(())
}

// --- Per-Tick VR Camera Pipeline -------------------------------------------------------------------

fn tick_vr(g: &Game<'_>, shared: &Shared) -> Result<Flow> {
    let cfg = shared.borrow().config;
    if !cfg.enabled {
        vr_d3d12::set_native_look(false, cfg.head_sensitivity);
        return Ok(Flow::Stop);
    }

    let now_ms = g.now_ms();

    // Poll active head-tracking backends (VDXR / OpenXR headless + OpenTrack UDP fallback).
    {
        let mut st = shared.borrow_mut();
        st.now_ms = now_ms;
        sync_trackers(&mut st, now_ms);
        // The player asked the game for its HUD: show the panels while it is up.
        if st.config.hud_mode == HudMode::Peek && controls::just_pressed(g, CTRL_HUD_SPECIAL) {
            st.hud_peek_until_ms = now_ms.saturating_add(HUD_PEEK_MS);
        }
    }
    sync_screen_view(shared);
    let screen_on = screen_view_wanted(&shared.borrow());

    // Yield cleanly during cutscenes.
    if g.cutscene_active() {
        sync_native_fp_fov(shared, true);
        clear_open_seat_head(shared);
        vr_d3d12::set_native_look(false, cfg.head_sensitivity);
        if shared.borrow().cam.is_some() {
            release_active_camera(g, shared, PauseReason::Cutscene);
        } else {
            shared.borrow_mut().paused_reason = PauseReason::Cutscene;
        }
        return Ok(Flow::Continue);
    }

    let Ok(me) = g.player() else {
        sync_native_fp_fov(shared, true);
        clear_open_seat_head(shared);
        vr_d3d12::set_native_look(false, cfg.head_sensitivity);
        return Ok(Flow::Continue);
    };

    // Yield cleanly while dead; automatically resumes after respawn.
    if me.death_state().is_ok_and(|d| d.is_dead()) {
        sync_native_fp_fov(shared, true);
        clear_open_seat_head(shared);
        vr_d3d12::set_native_look(false, cfg.head_sensitivity);
        if shared.borrow().cam.is_some() {
            release_active_camera(g, shared, PauseReason::Dead);
        } else {
            shared.borrow_mut().paused_reason = PauseReason::Dead;
        }
        return Ok(Flow::Continue);
    }

    let in_vehicle = me.vehicle().ok().flatten().is_some();

    // If Vehicle Cockpit VR is disabled and player is in a vehicle, yield to gameplay camera.
    if in_vehicle && !cfg.vehicle_cockpit {
        sync_native_fp_fov(shared, true);
        clear_open_seat_head(shared);
        vr_d3d12::set_native_look(false, cfg.head_sensitivity);
        if shared.borrow().cam.is_some() {
            release_active_camera(g, shared, PauseReason::VehicleYield);
        } else {
            shared.borrow_mut().paused_reason = PauseReason::VehicleYield;
        }
        return Ok(Flow::Continue);
    }

    // Keep GTA VI's motion-blur & DoF suppression active (re-apply gently every 5s in case an
    // interior or cutscene cleared the active timecycle modifier).
    let need_sharp_refresh = {
        let st = shared.borrow();
        !st.sharp_tc_active || now_ms.saturating_sub(st.last_sharp_tc_ms) >= VR_SHARP_REAPPLY_MS
    };
    if need_sharp_refresh {
        apply_sharp_timecycle(g, shared, now_ms);
    }

    // --- Native First-Person Mode (DEFAULT) ---
    // Keeps script cameras completely OFF so weapon wheel, character switching, phone, aiming,
    // cover, and cockpit interactions work 100% natively. Activates GTA VI's real native
    // first-person view directly via `camViewModeDirector` (0x0504_7900) and applies the
    // user's configurable VR Native FP FOV (85°–125°, default 108°) per frame.
    if cfg.camera_mode == CameraMode::NativeFirstPerson {
        if shared.borrow().cam.is_some() {
            release_active_camera(g, shared, PauseReason::None);
        } else {
            let mut st = shared.borrow_mut();
            // Cutscenes and respawns put the game back in third-person: re-arm the auto switch.
            if matches!(st.paused_reason, PauseReason::Cutscene | PauseReason::Dead) {
                st.native_fp.rearm();
            }
            st.paused_reason = PauseReason::None;
        }
        let (menu_open, native_conn, fallback_pose) = {
            let st = shared.borrow();
            let native_ok = native_pose_connected(&st, now_ms);
            let fb = if !native_ok {
                active_head_pose(&st, now_ms)
            } else {
                None
            };
            (st.menu_open, native_ok, fb)
        };
        if cfg.auto_native_fp {
            ensure_native_fp_enabled(shared, false);
        }
        sync_native_fp_fov(shared, false);
        update_open_seat_head(shared, &me, in_vehicle);
        // While the flat screen is up, the head looks at the screen, not around the world.
        let look_active = !menu_open && !screen_on && cfg.tracking_source != TrackingSource::Off;
        vr_d3d12::set_native_look_invert(cfg.invert_pitch, cfg.invert_yaw);
        vr_d3d12::set_native_look(look_active, cfg.head_sensitivity);
        // When using Headless OpenXR or OpenTrack UDP without D3D12 Present tracking,
        // feed the incremental head-look delta into the native gameplay camera here.
        if look_active && !native_conn {
            if let Some(hp) = fallback_pose {
                vr_d3d12::inject_external_look_pose(
                    hp.rotation.yaw,
                    hp.rotation.pitch,
                    1.0, // sensitivity already applied by active_head_pose
                );
            }
        }
        return Ok(Flow::Continue);
    }
    sync_native_fp_fov(shared, true);
    clear_open_seat_head(shared);

    // --- Legacy Script Camera Rig Mode ---
    vr_d3d12::set_native_look(false, cfg.head_sensitivity);

    // Ensure camera exists and is rendering.
    let existing = shared.borrow().cam;
    let cam = match existing {
        Some(c) if c.exists() => {
            // Re-engage rendering if the game silently yielded back to gameplay cam
            // (e.g. after entering/exiting a vehicle or interior transition) while no other mod owns a cam.
            if !c.is_rendering() && !g.cameras_rendering() {
                let _ = g.render_cameras(&c, 0);
            }
            c
        }
        _ => {
            shared.borrow_mut().cam = None;
            if let Err(e) = try_activate_camera(g, shared) {
                let mut st = shared.borrow_mut();
                if st.last_cam_err_log_ms == 0
                    || now_ms.saturating_sub(st.last_cam_err_log_ms) >= 5_000
                {
                    st.last_cam_err_log_ms = now_ms;
                    viper::log!("viper-vr: camera activation failed: {:?}", e);
                }
            }
            return Ok(Flow::Continue);
        }
    };

    // Update Comfort Snap Turn state from horizontal look input.
    let snap_yaw = {
        let mut st_ref = shared.borrow_mut();
        let st = &mut *st_ref;
        update_snap_turn(
            cfg.snap_turn,
            controls::value(g, controls::LOOK_LR),
            &mut st.snap_yaw_offset,
            &mut st.snap_latched,
        );
        st.snap_yaw_offset
    };

    // Fetch live 6DOF head-tracking delta (OpenXR / VDXR primary, OpenTrack UDP fallback).
    let head_pose: Option<HeadPose> = {
        let st = shared.borrow();
        active_head_pose(&st, now_ms)
    };

    // Compute final camera rotation:
    // - Base orientation from gameplay camera (horizon-leveled when Horizon Lock is ON).
    // - Optional vehicle bank/pitch blend when Horizon Lock is OFF in a vehicle.
    // - Plus Comfort Snap Turn offset.
    // - Plus 6DOF head-tracking yaw/pitch/roll (respecting Decoupled Aim / Look).
    let gp = g.gameplay_camera();
    let mut base_rot = sanitize_rotation(gp.rotation, cfg.horizon_lock);

    if in_vehicle && !cfg.horizon_lock {
        if let Ok(Some(veh)) = me.vehicle() {
            if let Ok(vrot) = veh.entity().rotation() {
                if vrot.roll.is_finite() {
                    base_rot.roll = vrot.roll.clamp(-MAX_ROLL_RAD, MAX_ROLL_RAD);
                }
            }
        }
    }

    let aiming = g.is_aiming();
    let head_pose = head_pose.map(|hp| apply_look_invert(hp, cfg.invert_pitch, cfg.invert_yaw));
    let final_rot = compose_vr_rotation(base_rot, snap_yaw, head_pose, cfg.decoupled_look, aiming);

    // Compute camera orthonormal basis in world space for forward-offset, 6DOF lean, and AER IPD.
    let [cam_right, cam_fwd, cam_up] = basis_of(final_rot);

    // Read live BONE_HEAD in ped-local space and apply Zero Head-Bob exponential smoothing.
    let raw_head_local = read_head_bone_local(&me).unwrap_or(if in_vehicle {
        FALLBACK_VEH_HEAD
    } else {
        FALLBACK_FOOT_HEAD
    });

    let smoothed_head = {
        let mut st = shared.borrow_mut();
        if st.last_in_vehicle != in_vehicle {
            st.last_in_vehicle = in_vehicle;
            st.smoothed_head_local = Some(raw_head_local);
            raw_head_local
        } else {
            let next = smooth_head_local(st.smoothed_head_local, raw_head_local);
            st.smoothed_head_local = Some(next);
            next
        }
    };

    // Compute world-space displacement from head center:
    //   1. Eye forward offset (+0.08m default) to clear player's own face/hair/collar
    //   2. 6DOF positional head lean (if connected & enabled)
    //   3. Alternate-Eye Stereo (AER) left/right shift along cam_right (±IPD/2 * depth_scale)
    let mut world_delta = cam_fwd * cfg.eye_forward;

    if let Some(hp) = head_pose {
        if cfg.positional_lean {
            world_delta = world_delta
                + cam_right * hp.lean_local.x
                + cam_fwd * hp.lean_local.y
                + cam_up * hp.lean_local.z;
        }
    }

    if cfg.stereo_mode == StereoMode::Aer {
        let right_eye = {
            let mut st = shared.borrow_mut();
            if native_pose_connected(&st, now_ms) {
                vr_d3d12::aer_next_eye_right()
            } else {
                let cur = st.aer_right_eye;
                st.aer_right_eye = !cur;
                cur
            }
        };
        let eye_shift = aer_eye_offset(cam_right, cfg.half_ipd_meters(), right_eye);
        world_delta = world_delta + eye_shift;
    }

    // Project world-space displacement into ped-local axes so the camera remains attached to the
    // ped entity (zero positional lag even at 200+ mph in vehicles!).
    let ped_local_offset = match me.basis() {
        Ok([ped_right, ped_fwd, ped_up]) => {
            let local_delta = Vec3::new(
                world_delta.dot(ped_right),
                world_delta.dot(ped_fwd),
                world_delta.dot(ped_up),
            );
            smoothed_head + local_delta
        }
        Err(_) => smoothed_head + Vec3::new(0.0, cfg.eye_forward, 0.0),
    };

    let ped_addr = me.entity().address();
    let ped_slot = me.entity().slot();
    let needs_attach = {
        let st = shared.borrow();
        match st.attachment {
            Some(att) => {
                att.ped_addr != ped_addr
                    || att.ped_slot != ped_slot
                    || !vec3_approx_eq(att.offset, ped_local_offset)
            }
            None => true,
        }
    };
    if needs_attach {
        let _ = cam.attach_to(&me.entity(), ped_local_offset);
        shared.borrow_mut().attachment = Some(Attachment {
            ped_addr,
            ped_slot,
            offset: ped_local_offset,
        });
    }

    // Apply live FOV and near-clip updates.
    let (fov_changed, clip_changed, far_clip) = {
        let st = shared.borrow();
        (
            !approx_eq(st.applied_fov, cfg.fov),
            !approx_eq(st.applied_near_clip, cfg.near_clip),
            st.far_clip.max(MIN_FAR_CLIP),
        )
    };
    if fov_changed {
        let _ = cam.set_fov(cfg.fov);
        shared.borrow_mut().applied_fov = cfg.fov;
    }
    if clip_changed {
        let _ = cam.set_clip(cfg.near_clip, far_clip);
        shared.borrow_mut().applied_near_clip = cfg.near_clip;
    }

    let _ = cam.set_rotation(final_rot);
    Ok(Flow::Continue)
}

// --- Pure Math & Skeleton Helpers ------------------------------------------------------------------

#[inline]
fn plausible_ptr(addr: usize) -> bool {
    addr >= 0x1_0000 && addr < 0x0000_7FFF_FFFF_FFFF && (addr & 0x7) == 0
}

/// Reads the player ped's live `BONE_HEAD` position in ped-local space (`x` right, `y` forward, `z` up).
fn read_head_bone_local(ped: &Ped<'_>) -> Option<Vec3> {
    let skel = ped_skeleton(ped);
    if !plausible_ptr(skel) {
        return None;
    }
    let idx = skeleton_bone_index(skel, g_layout::native_mesh::BONE_HEAD)? as usize;
    // SAFETY: `skel` is a live `crSkeleton` returned by `ped_skeleton` and verified plausible.
    let view = unsafe { SkeletonBufferView::from_skeleton(skel)? };
    let obj = view.read_object(view.bone_to_slot(idx)?)?;
    let v = Vec3::new(obj.trans[0], obj.trans[1], obj.trans[2]);
    if !v.is_finite() {
        return None;
    }
    // Sanity bounds: head bone should sit within ~1.6m of ped root.
    if v.length() > 1.8 {
        return None;
    }
    // Raise slightly from head-joint pivot (base of skull) to eye level (+0.07m).
    Some(Vec3::new(v.x, v.y, v.z + 0.07))
}

/// Zero head-bob exponential smoother operating in ped-local coordinates.
fn smooth_head_local(prev: Option<Vec3>, target: Vec3) -> Vec3 {
    let Some(p) = prev else {
        return target;
    };
    let d = target - p;
    if d.dot(d) > BOB_SNAP_DIST_SQ {
        return target;
    }
    Vec3::new(
        p.x + d.x * BOB_SMOOTH_XY,
        p.y + d.y * BOB_SMOOTH_XY,
        p.z + d.z * BOB_SMOOTH_Z,
    )
}

/// Computes the AER stereo eye offset vector along `cam_right`.
fn aer_eye_offset(cam_right: Vec3, half_ipd_m: f32, right_eye: bool) -> Vec3 {
    let sign = if right_eye { 1.0 } else { -1.0 };
    cam_right * (sign * half_ipd_m)
}

/// Applies the user's Invert Pitch / Invert Yaw overrides to a head-tracking delta.
fn apply_look_invert(mut hp: HeadPose, invert_pitch: bool, invert_yaw: bool) -> HeadPose {
    if invert_pitch {
        hp.rotation.pitch = -hp.rotation.pitch;
    }
    if invert_yaw {
        hp.rotation.yaw = wrap_angle(-hp.rotation.yaw);
    }
    hp
}

/// Composes base gameplay rotation, snap-turn yaw, and 6DOF head-tracking rotation.
fn compose_vr_rotation(
    base: Rotation,
    snap_yaw: f32,
    head_pose: Option<HeadPose>,
    decoupled_look: bool,
    is_aiming: bool,
) -> Rotation {
    let mut pitch = base.pitch;
    let mut roll = base.roll;
    let mut yaw = wrap_angle(base.yaw + snap_yaw);

    if let Some(hp) = head_pose {
        // When Decoupled Look is OFF and the player is aiming a weapon, damp head-track offset
        // so the iron sights stay locked to the aim direction.
        let scale = if !decoupled_look && is_aiming { 0.15 } else { 1.0 };
        pitch = (pitch + hp.rotation.pitch * scale).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        roll = (roll + hp.rotation.roll * scale).clamp(-MAX_ROLL_RAD, MAX_ROLL_RAD);
        yaw = wrap_angle(yaw + hp.rotation.yaw * scale);
    }

    Rotation { pitch, roll, yaw }
}

/// Updates discrete Comfort Snap Turn yaw offset from horizontal look stick value `[-1, 1]`.
fn update_snap_turn(mode: SnapTurn, look_lr: f32, snap_yaw: &mut f32, latched: &mut bool) {
    let Some(step) = mode.step_radians() else {
        *latched = false;
        return;
    };
    if !look_lr.is_finite() {
        return;
    }
    if *latched {
        if look_lr.abs() < SNAP_REARM_THRESHOLD {
            *latched = false;
        }
    } else if look_lr >= SNAP_TRIGGER_THRESHOLD {
        // Stick right -> turn clockwise (-yaw in GTA CCW convention).
        *snap_yaw = wrap_angle(*snap_yaw - step);
        *latched = true;
    } else if look_lr <= -SNAP_TRIGGER_THRESHOLD {
        // Stick left -> turn counter-clockwise (+yaw in GTA CCW convention).
        *snap_yaw = wrap_angle(*snap_yaw + step);
        *latched = true;
    }
}

fn sanitize_rotation(rot: Rotation, horizon_lock: bool) -> Rotation {
    let pitch = if rot.pitch.is_finite() {
        rot.pitch.clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD)
    } else {
        0.0
    };
    let yaw = if rot.yaw.is_finite() {
        wrap_angle(rot.yaw)
    } else {
        0.0
    };
    let roll = if horizon_lock || !rot.roll.is_finite() {
        0.0
    } else {
        rot.roll.clamp(-MAX_ROLL_RAD, MAX_ROLL_RAD)
    };
    Rotation { pitch, roll, yaw }
}

fn clamp_finite(v: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        fallback
    }
}

fn approx_eq(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

fn vec3_approx_eq(a: Vec3, b: Vec3) -> bool {
    approx_eq(a.x, b.x) && approx_eq(a.y, b.y) && approx_eq(a.z, b.z)
}

// --- In-Game VR Menu (`m.mod_menu`) ----------------------------------------------------------------

struct VrMenu {
    shared: Shared,
}

impl VrMenu {
    fn main_page(&self, now_ms: u64) -> Page {
        let st = self.shared.borrow();
        let cfg = st.config;
        let status_label = tracking_status_label(&st, now_ms);
        let status_desc = if cfg.output_mode == VrOutputMode::NativeD3d12
            && cfg.tracking_source.uses_openxr()
        {
            let snap = vr_d3d12::snapshot();
            if let Some(ref hook_err) = st.native_hook_err {
                format!(
                    "Native D3D12 VR hook failed ({hook_err}); using fallback. Select to retry."
                )
            } else {
                format!(
                    "Native D3D12 OpenXR status (select to re-init): {}",
                    snap.diagnostic_summary()
                )
            }
        } else if cfg.tracking_source.uses_openxr() && st.openxr.is_untracked() {
            let flags = st.openxr.last_flags();
            match st.openxr.diagnostic_summary() {
                Some(diag) => format!(
                    "OpenXR returned untracked identity pose (flags=0x{flags:x}). Switch VR Output Mode to Native Headset VR (D3D12) for full VDXR headset tracking. ({diag})"
                ),
                None => format!(
                    "OpenXR returned untracked identity pose (flags=0x{flags:x}). Switch to Native Headset VR (D3D12) or OpenTrack :4242."
                ),
            }
        } else if cfg.tracking_source.uses_openxr() && !st.openxr.is_connected(now_ms) {
            match st.openxr.diagnostic_summary() {
                Some(diag) => format!("Live tracker status (select to retry OpenXR). {diag}"),
                None => alloc::string::String::from(
                    "Live head-tracking connection status. Select to re-probe OpenXR / VDXR.",
                ),
            }
        } else {
            alloc::string::String::from(
                "Live head-tracking connection status with Y/P/R angles. Select to re-probe OpenXR / VDXR.",
            )
        };
        let eff_ipd = (cfg.ipd_mm as f32 * cfg.depth_scale + 0.5) as u32;
        let native_fp_detail = match native_fp::is_native_fp_active() {
            Some(true) => "Active",
            Some(false) => "3rd-Person",
            None => "Direct",
        };
        let rows = vec![
            Row::toggle("VR Mode", cfg.enabled)
                .description("Master switch for VR head tracking & native headset output."),
            Row::action("Camera Mode")
                .detail(cfg.camera_mode.label())
                .description("Native First-Person keeps Weapon Wheel, Phone & Character Switch working at 60–90 Hz; Script Camera Rig uses a custom attached cam."),
            Row::toggle("Auto Native First-Person", cfg.auto_native_fp)
                .description("Automatically activate GTA VI's native 1st-person view (on foot & in vehicles) when VR is active, and restore 3rd-person when VR turns off."),
            Row::action("Switch to Native First-Person Now")
                .detail(native_fp_detail)
                .description("Immediately activates GTA VI's native 1st-person camera directly (no key-tap simulation or separate mod needed)."),
            Row::submenu("VR Native FP FOV")
                .detail(format!("{:.0}°", cfg.native_fp_fov))
                .description("Adjust GTA VI's Native First-Person camera FOV for VR (85°–125°, default 108°). Restores game default when VR turns off."),
            Row::action("VR Output Mode")
                .detail(cfg.output_mode.label())
                .description("Native Headset VR (D3D12 XR_KHR_D3D12_enable) submits stereo frames directly to VDXR/Quest/PCVR; Headless uses tracking only."),
            Row::action("Recenter VR View")
                .detail("Home")
                .description("Zero 6DOF headset yaw/pitch/roll, positional lean, and snap-turn offset."),
            Row::submenu("VR FOV (Script Rig)")
                .detail(format!("{:.0}°", cfg.fov))
                .description("Adjust Script Camera Rig VR FOV (85°–120°, default 105°)."),
            Row::action("Stereo Mode")
                .detail(cfg.stereo_mode.label())
                .description("Toggle Alternate-Eye Stereo (AER) 3D (default) or Full-Headset Mono."),
            Row::action("3D Depth Scale")
                .detail(format!("{:.1}x ({eff_ipd} mm)", cfg.depth_scale))
                .description("Cycle 3D stereo separation strength (0.5x–3.0x, default 2.0x) in both Native 1st-Person and Script Camera Rig."),
            Row::action("Anti-Blur / Sharpen")
                .detail(cfg.anti_blur_mode.label())
                .description("AER + Per-Eye ATW (default, sharp 3D + no motion blur), Half-Rate Lockstep (zero L/R lag), or Mono Crisp (zero AER ghosting)."),
            Row::submenu("IPD (mm)")
                .detail(format!("{} mm", cfg.ipd_mm))
                .description("Interpupillary distance for 3D stereo baseline (58–76 mm, default 64 mm)."),
            Row::action("Tracking Source")
                .detail(cfg.tracking_source.label())
                .description("Cycle 6DOF tracking: Auto (VDXR OpenXR -> OpenTrack), OpenXR / VDXR Only, OpenTrack UDP (:4242), or Off."),
            Row::action("Tracking Status")
                .detail(format!("[{status_label}]"))
                .description(status_desc),
            Row::toggle("6DOF Positional Head Lean", cfg.positional_lean)
                .description("Apply physical headset X/Y/Z lean in Script Camera Rig mode."),
            Row::toggle("Horizon Lock (Anti-Nausea)", cfg.horizon_lock)
                .description("Keep the horizon level over hills and vehicle banking in Script Camera Rig mode."),
            Row::toggle("Vehicle Cockpit VR", cfg.vehicle_cockpit)
                .description("Keep VR head tracking active inside vehicles; OFF yields to car cam."),
            Row::action("Snap Turn (Comfort)")
                .detail(cfg.snap_turn.label())
                .description("Cycle right-stick turning: Smooth, 30°, or 45° comfort snap turn."),
            Row::submenu("Advanced VR Tuning")
                .detail(format!(
                    "Sens {:.1}x  Depth {:.1}x",
                    cfg.head_sensitivity, cfg.depth_scale
                ))
                .description("Head-tracking sensitivity, fine 3D depth scale, decoupled aim, eye offset & clip."),
            Row::toggle("Invert Pitch", cfg.invert_pitch)
                .description("Flip head-tracking up/down. Turn ON if looking up moves the camera down."),
            Row::toggle("Invert Yaw", cfg.invert_yaw)
                .description("Flip head-tracking left/right. Turn ON if looking left turns the camera right."),
            Row::toggle("Screen View (Menus, Map, HUD)", st.screen_view_on)
                .description("Show the whole game on a flat screen in front of you, so the pause menu, map, phone and HUD corners are readable. Head look pauses while it is on. Bindable as 'screen_view' in Key Bindings."),
            Row::action("Screen Size")
                .detail(cfg.screen_size.label())
                .description("Size of the Screen View flat screen (2 m away): Small 45°, Medium 60°, Large 75° wide."),
            Row::toggle("VR Menu on Screen", cfg.menu_on_screen)
                .description("Show the game on the flat screen while this menu is open. Turn OFF to preview depth/IPD changes live in 3D."),
            Row::action("Image Size")
                .detail(if cfg.true_size { "True Size (1:1)" } else { "Fill Headset" })
                .description("True Size shows the game at the angle it was rendered with, so head turns match 1:1 and nothing looks zoomed. Fill Headset stretches it over the whole view (old behaviour)."),
            Row::toggle("Head Camera on Bikes", cfg.open_seat_head)
                .description("Raise the first-person camera to the rider's eyes on scooters, motorbikes, bicycles, quads and open boats, where the game puts it at chest height."),
            Row::action("Bike Eye Height")
                .detail(format!("{:+.2} m", cfg.open_seat_trim))
                .description("Fine-tune the rider eye height for Head Camera on Bikes (-0.10 to +0.10 m)."),
            Row::action("HUD Layer")
                .detail(hud_layer_label(
                    cfg.hud_layer,
                    vr_d3d12::hud_diagnose_running(),
                    vr_d3d12::hud_layer_status(),
                ))
                .description("Experimental. Auto: when the runtime keeps the HUD apart from the picture (Darner does), your eyes get the picture without HUD and the HUD floats in front of you, see-through, sized and placed by HUD Size and HUD Placement. Other runtimes keep the HUD Panels. Off: the 0.3.10 behaviour. Diagnose: for a few seconds, writes how this runtime draws its HUD (texture sizes, formats, barrier order) to the mod log as text, then goes back to Auto. No screenshots or images are ever taken or uploaded; you choose whether to send the log."),
            Row::action("HUD Panels")
                .detail(cfg.hud_mode.label())
                .description("Copies of the HUD corners (minimap, help text, money/weapon, subtitles) as panels inside your view, used when the HUD Layer is Off or not found. Peek: for a few seconds after you press the game's show-HUD button (D-pad Down) or the 'hud_peek' key. Always: all the time (they cover part of the view). Off: never."),
            Row::action("HUD Size")
                .detail(cfg.hud_size.label())
                .description("How wide the HUD layer is, or how far the HUD panels sit from the centre of your view: Small 45°, Medium 55°, Large 65° wide. Larger is easier to read, smaller is easier to see without moving your eyes."),
            Row::action("HUD Placement")
                .detail(cfg.hud_placement.label())
                .description("Follow Head keeps the HUD in the same place in your view. Follow Slowly follows your head a little behind it, so small head movements do not shake it. Fixed Ahead leaves it straight ahead (Recenter moves it to where you look)."),
            Row::action("HUD Inset")
                .detail(cfg.hud_inset.label())
                .description("Pulls the game's own HUD (minimap, notifications, help text, subtitles) in from the edges of the picture while VR is on, using the game's Safe Zone: 90%, 80%, 75% or 70% of the picture (70% is the smallest the game accepts). Game: the HUD where the game puts it. Works on every runtime. Your own Safe Zone setting comes back when VR is off."),
            Row::action("HUD Distance")
                .detail(cfg.hud_distance.label())
                .description("How far away the HUD Layer and HUD Panels float: 1.0, 1.5, 2.5 or 4.0 m. They keep the same size in your view (HUD Size); farther away the eyes relax more and the HUD sits closer to the depth of the scene. Has no effect on the HUD that is part of the picture (LarpCity): use HUD Inset and Comfort Screen there."),
            Row::action("Comfort Screen")
                .detail(cfg.comfort_screen.label())
                .description("Shows the whole game picture smaller, on 90%, 80% or 70% of your headset view with black around it, so the picture's corners (and a HUD that is part of the picture, as on LarpCity) come inside the comfortable view. Use with HUD Inset. The picture no longer turns 1:1 with your head, which some people find less comfortable: try 90% first. Off: the picture as set by Image Size."),
        ];
        Page::new(PAGE_MAIN, format!("VIper VR v{MOD_VERSION}"), rows)
    }

    fn native_fp_fov_page(&self) -> Page {
        let fov = self.shared.borrow().config.native_fp_fov;
        let mut rows = Vec::with_capacity(NATIVE_FP_FOV_PRESETS.len() + 4);
        rows.push(
            Row::action("Increase Native FP FOV (+1°)")
                .detail(format!("{:.0}°", fov))
                .description("Widen Native First-Person VR FOV by 1 degree (max 125°)."),
        );
        rows.push(
            Row::action("Decrease Native FP FOV (-1°)")
                .detail(format!("{:.0}°", fov))
                .description("Narrow Native First-Person VR FOV by 1 degree (min 85°)."),
        );
        rows.push(
            Row::action("Increase Native FP FOV (+2°)")
                .detail(format!("{:.0}°", fov))
                .description("Widen Native First-Person VR FOV by 2 degrees (max 125°)."),
        );
        rows.push(
            Row::action("Decrease Native FP FOV (-2°)")
                .detail(format!("{:.0}°", fov))
                .description("Narrow Native First-Person VR FOV by 2 degrees (min 85°)."),
        );
        for &preset in NATIVE_FP_FOV_PRESETS {
            let mark = if (fov - preset).abs() < 0.5 {
                "Active"
            } else {
                ""
            };
            rows.push(
                Row::action(format!("Set {:.0}°", preset))
                    .detail(mark)
                    .description("Apply this Native First-Person VR FOV preset immediately."),
            );
        }
        Page::new(PAGE_NATIVE_FP_FOV, "VR Native FP FOV", rows)
    }

    fn fov_page(&self) -> Page {
        let fov = self.shared.borrow().config.fov;
        let mut rows = Vec::with_capacity(FOV_PRESETS.len() + 2);
        rows.push(
            Row::action("Increase FOV (+1°)")
                .detail(format!("{:.0}°", fov))
                .description("Widen VR field of view by 1 degree (max 120°)."),
        );
        rows.push(
            Row::action("Decrease FOV (-1°)")
                .detail(format!("{:.0}°", fov))
                .description("Narrow VR field of view by 1 degree (min 85°)."),
        );
        for &preset in FOV_PRESETS {
            let mark = if (fov - preset).abs() < 0.5 { "Active" } else { "" };
            rows.push(
                Row::action(format!("Set {:.0}°", preset))
                    .detail(mark)
                    .description("Apply this VR FOV preset immediately."),
            );
        }
        Page::new(PAGE_FOV, "VR Field of View", rows)
    }

    fn ipd_page(&self) -> Page {
        let ipd = self.shared.borrow().config.ipd_mm;
        let mut rows = Vec::with_capacity(IPD_PRESETS.len() + 2);
        rows.push(
            Row::action("Increase IPD (+1 mm)")
                .detail(format!("{ipd} mm"))
                .description("Widen stereo eye separation by 1 mm (max 76 mm)."),
        );
        rows.push(
            Row::action("Decrease IPD (-1 mm)")
                .detail(format!("{ipd} mm"))
                .description("Narrow stereo eye separation by 1 mm (min 58 mm)."),
        );
        for &preset in IPD_PRESETS {
            let mark = if ipd == preset { "Active" } else { "" };
            rows.push(
                Row::action(format!("Set {preset} mm"))
                    .detail(mark)
                    .description("Apply this IPD preset immediately."),
            );
        }
        Page::new(PAGE_IPD, "Stereo IPD (mm)", rows)
    }

    fn advanced_page(&self) -> Page {
        let cfg = self.shared.borrow().config;
        let rows = vec![
            Row::action("Head-Tracking Sensitivity +0.1x")
                .detail(format!("{:.1}x", cfg.head_sensitivity))
                .description("Increase head-tracking rotation scale (0.5x–2.0x)."),
            Row::action("Head-Tracking Sensitivity -0.1x")
                .detail(format!("{:.1}x", cfg.head_sensitivity))
                .description("Decrease head-tracking rotation scale (0.5x–2.0x)."),
            Row::action("3D Depth Scale +0.25x")
                .detail(format!("{:.2}x", cfg.depth_scale))
                .description("Increase 3D stereo separation scale (0.5x–3.0x, default 2.0x)."),
            Row::action("3D Depth Scale -0.25x")
                .detail(format!("{:.2}x", cfg.depth_scale))
                .description("Decrease 3D stereo separation scale (0.5x–3.0x, default 2.0x)."),
            Row::toggle("Decoupled Aim / Look", cfg.decoupled_look)
                .description("ON: free head look while aiming; OFF: damp head-track on iron sights."),
            Row::action("Eye Forward Offset +0.02 m")
                .detail(format!("+{:.2} m", cfg.eye_forward))
                .description("Push eye anchor further forward to eliminate nose/hair clipping."),
            Row::action("Eye Forward Offset -0.02 m")
                .detail(format!("+{:.2} m", cfg.eye_forward))
                .description("Pull eye anchor closer to head center."),
            Row::action("Near Clip Plane +0.02 m")
                .detail(format!("{:.2} m", cfg.near_clip))
                .description("Raise near-clip plane if player collar/head clips into view."),
            Row::action("Near Clip Plane -0.02 m")
                .detail(format!("{:.2} m", cfg.near_clip))
                .description("Lower near-clip plane to keep dashboards & weapons crisp."),
            Row::action("Reset All VR Defaults")
                .description("Restore default FOV (105°), IPD (64 mm), offsets, and comfort toggles."),
        ];
        Page::new(PAGE_ADVANCED, "Advanced VR Tuning", rows)
    }

    fn refresh_current_page(&self, g: &Game<'_>, menu: &mut Menu) {
        let Some(id) = menu.page().map(|p| p.id) else {
            return;
        };
        let fresh = match id {
            PAGE_MAIN => self.main_page(g.now_ms()),
            PAGE_FOV => self.fov_page(),
            PAGE_NATIVE_FP_FOV => self.native_fp_fov_page(),
            PAGE_IPD => self.ipd_page(),
            PAGE_ADVANCED => self.advanced_page(),
            _ => return,
        };
        if let Some(page) = menu.page_mut() {
            page.set_rows(fresh.rows);
        }
    }

    fn update_config(&self, g: &Game<'_>, menu: &mut Menu, f: impl FnOnce(&mut VrConfig)) {
        {
            let mut st = self.shared.borrow_mut();
            f(&mut st.config);
            st.config = st.config.clamped();
            st.config.save_to_store(g);
            let cfg = st.config;
            vr_d3d12::set_anti_blur_mode(cfg.anti_blur_mode.to_render_mode());
            vr_d3d12::set_stereo_depth(
                cfg.ipd_mm,
                cfg.depth_scale,
                cfg.camera_mode == CameraMode::NativeFirstPerson,
            );
            if st.native_hooks_ok && cfg.enabled && cfg.output_mode == VrOutputMode::NativeD3d12 {
                vr_d3d12::set_active(
                    true,
                    cfg.stereo_mode == StereoMode::Aer
                        && cfg.anti_blur_mode != AntiBlurMode::MonoCrisp,
                );
            }
        }
        sync_native_fp_fov(&self.shared, false);
        self.refresh_current_page(g, menu);
    }
}

impl MenuHandler for VrMenu {
    fn open(&mut self, g: &Game<'_>) -> Result<Page> {
        let now = g.now_ms();
        {
            let mut st = self.shared.borrow_mut();
            st.last_menu_refresh_ms = now;
            st.menu_open = true;
        }
        sync_screen_view(&self.shared);
        vr_d3d12::set_native_look(false, self.shared.borrow().config.head_sensitivity);
        Ok(self.main_page(now))
    }

    fn closed(&mut self, _: &Game<'_>) {
        self.shared.borrow_mut().menu_open = false;
        sync_screen_view(&self.shared);
        vr_d3d12::reset_look_delta();
    }

    fn tick(&mut self, g: &Game<'_>, menu: &mut Menu) {
        // Refresh main page every 250 ms so live Tracking Status & Y/P/R readout stay responsive.
        if menu.page().map(|p| p.id) != Some(PAGE_MAIN) {
            return;
        }
        let now = g.now_ms();
        let last = self.shared.borrow().last_menu_refresh_ms;
        if now.saturating_sub(last) >= 250 {
            self.shared.borrow_mut().last_menu_refresh_ms = now;
            self.refresh_current_page(g, menu);
        }
    }

    fn event(&mut self, g: &Game<'_>, menu: &mut Menu, event: MenuEvent) -> Result<()> {
        match event {
            MenuEvent::Toggled {
                page: PAGE_MAIN,
                row,
                on,
            } => match row {
                0 => {
                    set_vr_enabled(g, &self.shared, on)?;
                    let _ = g.notify(if on { "VIper VR: ON" } else { "VIper VR: OFF" });
                    self.refresh_current_page(g, menu);
                }
                2 => {
                    self.update_config(g, menu, |c| c.auto_native_fp = on);
                    if on {
                        self.shared.borrow_mut().native_fp.reset();
                        if self.shared.borrow().config.enabled
                            && self.shared.borrow().config.camera_mode
                                == CameraMode::NativeFirstPerson
                        {
                            ensure_native_fp_enabled(&self.shared, false);
                            sync_native_fp_fov(&self.shared, false);
                        }
                    }
                    let _ = g.notify(if on {
                        "VIper VR: Auto Native First-Person ON"
                    } else {
                        "VIper VR: Auto Native First-Person OFF"
                    });
                }
                14 => self.update_config(g, menu, |c| c.positional_lean = on),
                15 => self.update_config(g, menu, |c| c.horizon_lock = on),
                16 => self.update_config(g, menu, |c| c.vehicle_cockpit = on),
                19 => self.update_config(g, menu, |c| c.invert_pitch = on),
                20 => self.update_config(g, menu, |c| c.invert_yaw = on),
                21 => {
                    self.shared.borrow_mut().screen_view_on = on;
                    sync_screen_view(&self.shared);
                    self.refresh_current_page(g, menu);
                }
                23 => {
                    self.update_config(g, menu, |c| c.menu_on_screen = on);
                    sync_screen_view(&self.shared);
                }
                25 => {
                    self.update_config(g, menu, |c| c.open_seat_head = on);
                    if !on {
                        clear_open_seat_head(&self.shared);
                    }
                }
                _ => {}
            },
            MenuEvent::Selected {
                page: PAGE_MAIN,
                row,
            } => match row {
                1 => {
                    let next = self.shared.borrow().config.camera_mode.toggled();
                    self.update_config(g, menu, |c| c.camera_mode = next);
                    vr_d3d12::reset_look_delta();
                    if next == CameraMode::NativeFirstPerson {
                        release_active_camera(g, &self.shared, PauseReason::None);
                        self.shared.borrow_mut().native_fp.reset();
                        if self.shared.borrow().config.enabled
                            && self.shared.borrow().config.auto_native_fp
                        {
                            ensure_native_fp_enabled(&self.shared, false);
                        }
                        sync_native_fp_fov(&self.shared, false);
                    } else if self.shared.borrow().config.enabled {
                        sync_native_fp_fov(&self.shared, true);
                        let _ = try_activate_camera(g, &self.shared);
                    }
                    let _ = g.notify(&format!("VIper VR Camera: {}", next.label()));
                    self.refresh_current_page(g, menu);
                }
                3 => {
                    match ensure_native_fp_enabled(&self.shared, true) {
                        Some(true) => {
                            sync_native_fp_fov(&self.shared, false);
                            let fov = self.shared.borrow().config.native_fp_fov;
                            let _ = g.notify(&format!(
                                "VIper VR: Native 1st-Person active (FOV {fov:.0}°)"
                            ));
                        }
                        Some(false) => {
                            let _ = g.notify("VIper VR: Already in Native 1st-Person");
                        }
                        None => {
                            let _ = g.notify(
                                "VIper VR: Native 1st-Person unavailable (game build mismatch)",
                            );
                        }
                    }
                    self.refresh_current_page(g, menu);
                }
                4 => menu.push(self.native_fp_fov_page()),
                5 => {
                    let next = self.shared.borrow().config.output_mode.toggled();
                    self.update_config(g, menu, |c| c.output_mode = next);
                    let now_ms = g.now_ms();
                    {
                        let mut st = self.shared.borrow_mut();
                        if next == VrOutputMode::NativeD3d12 {
                            vr_d3d12::request_reinit();
                        } else {
                            vr_d3d12::set_active(false, false);
                            st.openxr.reset_backoff();
                        }
                        if st.config.enabled {
                            sync_trackers(&mut st, now_ms);
                        }
                    }
                    let _ = g.notify(&format!("VIper VR Output: {}", next.label()));
                    self.refresh_current_page(g, menu);
                }
                6 => {
                    recenter_vr(g, &self.shared)?;
                    self.refresh_current_page(g, menu);
                }
                7 => menu.push(self.fov_page()),
                8 => {
                    self.update_config(g, menu, |c| c.stereo_mode = c.stereo_mode.toggled());
                    let label = self.shared.borrow().config.stereo_mode.label();
                    let _ = g.notify(&format!("VIper VR Stereo: {label}"));
                }
                9 => {
                    self.update_config(g, menu, |c| c.depth_scale = c.next_depth_scale_preset());
                    let ds = self.shared.borrow().config.depth_scale;
                    let _ = g.notify(&format!("VIper VR 3D Depth Scale: {ds:.1}x"));
                }
                10 => {
                    self.update_config(g, menu, |c| c.anti_blur_mode = c.anti_blur_mode.next());
                    let label = self.shared.borrow().config.anti_blur_mode.label();
                    let _ = g.notify(&format!("VIper VR Anti-Blur: {label}"));
                }
                11 => menu.push(self.ipd_page()),
                12 => {
                    let next = self.shared.borrow().config.tracking_source.next();
                    self.update_config(g, menu, |c| c.tracking_source = next);
                    let now_ms = g.now_ms();
                    {
                        let mut st = self.shared.borrow_mut();
                        st.openxr.reset_backoff();
                        st.last_openxr_log_err = None;
                        if st.config.enabled {
                            sync_trackers(&mut st, now_ms);
                        }
                    }
                    let _ = g.notify(&format!("VIper VR Tracking: {}", next.label()));
                    self.refresh_current_page(g, menu);
                }
                13 => {
                    let now_ms = g.now_ms();
                    let status = {
                        let mut st = self.shared.borrow_mut();
                        if st.config.output_mode == VrOutputMode::NativeD3d12 {
                            vr_d3d12::request_reinit();
                        }
                        if st.openxr.is_open() && !st.openxr.is_connected(now_ms) {
                            st.openxr.close();
                        }
                        st.openxr.reset_backoff();
                        st.last_openxr_log_err = None;
                        if st.config.enabled {
                            sync_trackers(&mut st, now_ms);
                        }
                        tracking_status_label(&st, now_ms)
                    };
                    let _ = g.notify(&format!("VIper VR Status: [{status}]"));
                    self.refresh_current_page(g, menu);
                }
                17 => {
                    self.update_config(g, menu, |c| c.snap_turn = c.snap_turn.next());
                    if self.shared.borrow().config.snap_turn == SnapTurn::Smooth {
                        self.shared.borrow_mut().snap_yaw_offset = 0.0;
                    }
                }
                18 => menu.push(self.advanced_page()),
                22 => {
                    self.update_config(g, menu, |c| c.screen_size = c.screen_size.next());
                    sync_screen_view(&self.shared);
                }
                24 => {
                    self.update_config(g, menu, |c| c.true_size = !c.true_size);
                    sync_screen_view(&self.shared);
                }
                26 => self.update_config(g, menu, |c| c.open_seat_trim = c.next_open_seat_trim()),
                27 => {
                    let (layer, diagnose) =
                        hud_layer_row_next(self.shared.borrow().config.hud_layer, vr_d3d12::hud_diagnose_running());
                    if vr_d3d12::hud_diagnose_running() {
                        vr_d3d12::stop_hud_diagnose();
                    }
                    self.update_config(g, menu, |c| c.hud_layer = layer);
                    sync_screen_view(&self.shared);
                    if diagnose && !vr_d3d12::start_hud_diagnose() {
                        viper::log!("viper-vr: HUD Layer Diagnose could not start (no D3D12 hooks)");
                    }
                }
                28 => {
                    self.update_config(g, menu, |c| c.hud_mode = c.hud_mode.next());
                    if self.shared.borrow().config.hud_mode == HudMode::Peek {
                        start_hud_peek(&self.shared);
                    }
                    sync_screen_view(&self.shared);
                }
                29 => {
                    self.update_config(g, menu, |c| c.hud_size = c.hud_size.next());
                    sync_screen_view(&self.shared);
                }
                30 => {
                    self.update_config(g, menu, |c| c.hud_placement = c.hud_placement.next());
                    sync_screen_view(&self.shared);
                }
                31 => {
                    self.update_config(g, menu, |c| c.hud_inset = c.hud_inset.next());
                    sync_hud_inset(g, &self.shared);
                }
                32 => {
                    self.update_config(g, menu, |c| c.hud_distance = c.hud_distance.next());
                    sync_screen_view(&self.shared);
                }
                33 => {
                    self.update_config(g, menu, |c| c.comfort_screen = c.comfort_screen.next());
                    sync_screen_view(&self.shared);
                }
                _ => {}
            },
            MenuEvent::Selected {
                page: PAGE_NATIVE_FP_FOV,
                row,
            } => match row {
                0 => self.update_config(g, menu, |c| c.native_fp_fov += 1.0),
                1 => self.update_config(g, menu, |c| c.native_fp_fov -= 1.0),
                2 => self.update_config(g, menu, |c| c.native_fp_fov += 2.0),
                3 => self.update_config(g, menu, |c| c.native_fp_fov -= 2.0),
                idx => {
                    if let Some(&preset) = NATIVE_FP_FOV_PRESETS.get(idx - 4) {
                        self.update_config(g, menu, |c| c.native_fp_fov = preset);
                    }
                }
            },
            MenuEvent::Selected {
                page: PAGE_FOV,
                row,
            } => match row {
                0 => self.update_config(g, menu, |c| c.fov += 1.0),
                1 => self.update_config(g, menu, |c| c.fov -= 1.0),
                idx => {
                    if let Some(&preset) = FOV_PRESETS.get(idx - 2) {
                        self.update_config(g, menu, |c| c.fov = preset);
                    }
                }
            },
            MenuEvent::Selected {
                page: PAGE_IPD,
                row,
            } => match row {
                0 => self.update_config(g, menu, |c| c.ipd_mm = c.ipd_mm.saturating_add(1)),
                1 => self.update_config(g, menu, |c| c.ipd_mm = c.ipd_mm.saturating_sub(1)),
                idx => {
                    if let Some(&preset) = IPD_PRESETS.get(idx - 2) {
                        self.update_config(g, menu, |c| c.ipd_mm = preset);
                    }
                }
            },
            MenuEvent::Toggled {
                page: PAGE_ADVANCED,
                row: 4,
                on,
            } => {
                self.update_config(g, menu, |c| c.decoupled_look = on);
            }
            MenuEvent::Selected {
                page: PAGE_ADVANCED,
                row,
            } => match row {
                0 => self.update_config(g, menu, |c| c.head_sensitivity += 0.1),
                1 => self.update_config(g, menu, |c| c.head_sensitivity -= 0.1),
                2 => self.update_config(g, menu, |c| c.depth_scale += 0.25),
                3 => self.update_config(g, menu, |c| c.depth_scale -= 0.25),
                5 => self.update_config(g, menu, |c| c.eye_forward += 0.02),
                6 => self.update_config(g, menu, |c| c.eye_forward -= 0.02),
                7 => self.update_config(g, menu, |c| c.near_clip += 0.02),
                8 => self.update_config(g, menu, |c| c.near_clip -= 0.02),
                9 => {
                    let was_enabled = self.shared.borrow().config.enabled;
                    self.update_config(g, menu, |c| {
                        *c = VrConfig {
                            enabled: was_enabled,
                            ..VrConfig::default()
                        };
                    });
                    self.shared.borrow_mut().snap_yaw_offset = 0.0;
                    let _ = g.notify("VIper VR: Settings reset to defaults");
                }
                _ => {}
            },
            _ => {}
        }
        Ok(())
    }
}

// --- Host Unit Tests -------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opentrack::{parse_opentrack_packet, relative_pose, RawPose};

    // --- 0.3.7: open-seat head anchor, True Size and Screen View --------------------------------

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn eye_world_from_local_follows_ped_basis() {
        // Ped facing north (identity basis): local offsets map straight onto world axes.
        let id = [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)];
        let e = eye_world_from_local(Vec3::new(10.0, 20.0, 5.0), id, Vec3::new(0.0, 0.06, 0.73));
        assert!(vec3_approx_eq(e, Vec3::new(10.0, 20.06, 5.73)));

        // Ped facing east (heading -90°): right = -north... use the game's own basis.
        let b = viper_rt::math::basis(-core::f32::consts::FRAC_PI_2);
        let e = eye_world_from_local(Vec3::new(0.0, 0.0, 1.0), b, Vec3::new(0.0, 0.5, 0.7));
        // Forward is east (+x): 0.5 m forward lands at x = +0.5; height adds along up.
        assert!(approx(e.x, 0.5, 1e-4) && approx(e.y, 0.0, 1e-4) && approx(e.z, 1.7, 1e-4));

        // A leaning bike (rolled 20°) moves the eye sideways and lowers it.
        let roll = 20f32.to_radians();
        let leaned = [
            Vec3::new(roll.cos(), 0.0, -roll.sin()),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(roll.sin(), 0.0, roll.cos()),
        ];
        let e = eye_world_from_local(Vec3::ZERO, leaned, Vec3::new(0.0, 0.0, 0.8));
        assert!(approx(e.x, 0.8 * roll.sin(), 1e-4) && approx(e.z, 0.8 * roll.cos(), 1e-4));
    }

    #[test]
    fn open_seat_lift_raises_chest_camera_to_eyes_only() {
        use crate::native_fp::{
            open_seat_lift_target, smooth_lift, OPEN_SEAT_DEADZONE_M, OPEN_SEAT_MAX_LIFT_M,
        };
        let eye = [100.0, 200.0, 31.6];

        // Scooter: camera 0.45 m below the eyes (chest), 0.2 m ahead -> raised by gap - deadzone.
        let lift = open_seat_lift_target([100.0, 200.2, 31.15], eye, 0.0);
        assert!(approx(lift, 0.45 - OPEN_SEAT_DEADZONE_M, 1e-4), "{lift}");
        // Trim adds on top once engaged.
        let trimmed = open_seat_lift_target([100.0, 200.2, 31.15], eye, 0.05);
        assert!(approx(trimmed, 0.45 - OPEN_SEAT_DEADZONE_M + 0.05, 1e-4));

        // Closed car: camera already within the dead zone of the eyes -> untouched, even with trim.
        assert_eq!(open_seat_lift_target([100.0, 200.0, 31.55], eye, 0.0), 0.0);
        assert_eq!(open_seat_lift_target([100.0, 200.0, 31.55], eye, 0.10), 0.0);
        // Camera above the eyes (e.g. a tall seat) is never lowered.
        assert_eq!(open_seat_lift_target([100.0, 200.0, 31.9], eye, 0.0), 0.0);

        // Third-person or cinematic camera metres away -> not a seat camera.
        assert_eq!(open_seat_lift_target([100.0, 195.0, 31.0], eye, 0.0), 0.0);
        // Camera far below (under the vehicle / bogus) -> ignored.
        assert_eq!(open_seat_lift_target([100.0, 200.0, 29.0], eye, 0.0), 0.0);
        // Large but plausible gaps are capped.
        let capped = open_seat_lift_target([100.0, 200.0, 31.6 - 0.95], eye, 0.10);
        assert!(capped <= OPEN_SEAT_MAX_LIFT_M + 1e-6);
        // NaN never produces a lift.
        assert_eq!(open_seat_lift_target([f32::NAN, 0.0, 0.0], eye, 0.0), 0.0);
        assert_eq!(open_seat_lift_target([100.0, 200.0, 31.0], [f32::INFINITY, 0.0, 0.0], 0.0), 0.0);

        // Smoothing converges without overshoot and snaps when close.
        let mut v = 0.0;
        for _ in 0..60 {
            let n = smooth_lift(v, 0.37);
            assert!(n >= v && n <= 0.37);
            v = n;
        }
        assert_eq!(v, 0.37);
        // Dismount: eases back down to exactly zero.
        for _ in 0..80 {
            v = smooth_lift(v, 0.0);
        }
        assert_eq!(v, 0.0);
        assert_eq!(smooth_lift(f32::NAN, 0.2), 0.2 * crate::native_fp::OPEN_SEAT_LIFT_SMOOTH);
    }

    #[test]
    fn open_seat_trim_cycles_and_clamps() {
        let mut c = VrConfig::default();
        assert!(c.open_seat_head && c.open_seat_trim == 0.0);
        let mut seen = Vec::new();
        for _ in 0..5 {
            c.open_seat_trim = c.next_open_seat_trim();
            seen.push((c.open_seat_trim * 100.0).round() as i32);
        }
        assert_eq!(seen, vec![5, 10, -10, -5, 0]);
        assert_eq!(VrConfig { open_seat_trim: 0.5, ..c }.clamped().open_seat_trim, 0.10);
        assert_eq!(VrConfig { open_seat_trim: f32::NAN, ..c }.clamped().open_seat_trim, 0.0);
    }

    #[test]
    fn true_size_fov_matches_the_rendered_angles() {
        use crate::vr_d3d12::{compute_true_size_copy_and_subimage, true_size_fov};
        // Full 1080-row picture at 108° vertical spans exactly ±54° vertically.
        let f = true_size_fov(108.0, 1080, 1832, 1080).unwrap();
        assert!(approx(f.angle_up, 54f32.to_radians(), 1e-4));
        assert!(approx(f.angle_down, -54f32.to_radians(), 1e-4));
        // Width follows square pixels: tan(h) = tan(54°) * 1832/1080.
        let expect_h = (54f32.to_radians().tan() * 1832.0 / 1080.0).atan();
        assert!(approx(f.angle_right, expect_h, 1e-4) && approx(f.angle_left, -expect_h, 1e-4));
        // A crop of half the height covers the matching (smaller) angle.
        let half = true_size_fov(90.0, 1000, 500, 500).unwrap();
        assert!(approx(half.angle_up, (0.5f32).atan(), 1e-4));
        // Unknown / scope / bogus FOVs fall back to filling the headset.
        assert!(true_size_fov(0.0, 1080, 100, 100).is_none());
        assert!(true_size_fov(20.0, 1080, 100, 100).is_none());
        assert!(true_size_fov(f32::NAN, 1080, 100, 100).is_none());
        assert!(true_size_fov(108.0, 0, 100, 100).is_none());

        // True Size copies the whole height and as much width as the eye image holds.
        let (r, rect) = compute_true_size_copy_and_subimage(1920, 1080, 1832, 1920, 0, 0).unwrap();
        assert_eq!(r.src_box.bottom - r.src_box.top, 1080);
        assert_eq!(r.src_box.right - r.src_box.left, 1832);
        assert_eq!(r.src_box.left, 44);
        assert_eq!((rect.offset.x, rect.offset.y), (0, 420));
        assert_eq!((rect.extent.width, rect.extent.height), (1832, 1080));
        // A 4K picture taller than the eye image is cropped vertically, centered.
        let (r, _) = compute_true_size_copy_and_subimage(3840, 2160, 1832, 1920, 1, 0).unwrap();
        assert_eq!(r.src_box.bottom - r.src_box.top, 1920);
        assert_eq!(r.src_box.top, 120);
        // Convergence shifts the two eyes in opposite directions within the margin.
        let (l, _) = compute_true_size_copy_and_subimage(1920, 1080, 1832, 1920, 0, 10).unwrap();
        let (rr, _) = compute_true_size_copy_and_subimage(1920, 1080, 1832, 1920, 1, 10).unwrap();
        assert_eq!((l.src_box.left, rr.src_box.left), (34, 54));
        assert!(compute_true_size_copy_and_subimage(0, 1080, 1832, 1920, 0, 0).is_none());
    }

    #[test]
    fn screen_quad_sits_ahead_upright_and_sized() {
        use crate::openxr::{XrPosef, XrQuaternionf, XrVector3f};
        use crate::vr_d3d12::{screen_quad_pose, screen_quad_size, SCREEN_DISTANCE_M};

        // 60° wide at 2 m: 2 * 2 * tan(30°) = 2.309 m, 16:9 height.
        let (w, h) = screen_quad_size(SCREEN_DISTANCE_M, 60.0, 16.0 / 9.0);
        assert!(approx(w, 4.0 * 30f32.to_radians().tan(), 1e-4));
        assert!(approx(h, w * 9.0 / 16.0, 1e-4));
        let (w2, _) = screen_quad_size(f32::NAN, f32::NAN, f32::NAN);
        assert!(w2.is_finite() && w2 > 0.5);

        // Looking straight ahead from (0, 1.6, 0): screen 2 m ahead along -Z, identity rotation.
        let head = XrPosef {
            orientation: XrQuaternionf::IDENTITY,
            position: XrVector3f { x: 0.0, y: 1.6, z: 0.0 },
        };
        let p = screen_quad_pose(head, 2.0);
        assert!(approx(p.position.x, 0.0, 1e-5) && approx(p.position.y, 1.6, 1e-5));
        assert!(approx(p.position.z, -2.0, 1e-5));
        assert!(approx(p.orientation.y, 0.0, 1e-5) && approx(p.orientation.w, 1.0, 1e-5));

        // Head turned 90° left (yaw about +Y) and pitched down 30°: screen still at eye height,
        // 2 m to the left (-X), upright (no pitch/roll in the quad's rotation).
        let yaw = core::f32::consts::FRAC_PI_2;
        let pitch = -30f32.to_radians();
        let qy = XrQuaternionf { x: 0.0, y: (yaw / 2.0).sin(), z: 0.0, w: (yaw / 2.0).cos() };
        let qx = XrQuaternionf { x: (pitch / 2.0).sin(), y: 0.0, z: 0.0, w: (pitch / 2.0).cos() };
        // q = qy * qx (yaw then local pitch)
        let q = XrQuaternionf {
            w: qy.w * qx.w - qy.y * 0.0 - 0.0 - 0.0,
            x: qy.w * qx.x,
            y: qy.y * qx.w,
            z: -qy.y * qx.x,
        };
        let p = screen_quad_pose(
            XrPosef { orientation: q, position: XrVector3f { x: 1.0, y: 1.7, z: 3.0 } },
            2.0,
        );
        assert!(approx(p.position.x, -1.0, 1e-4), "{:?}", p.position);
        assert!(approx(p.position.y, 1.7, 1e-5));
        assert!(approx(p.position.z, 3.0, 1e-4));
        assert!(approx(p.orientation.x, 0.0, 1e-6) && approx(p.orientation.z, 0.0, 1e-6));
        assert!(approx(p.orientation.y, (yaw / 2.0).sin(), 1e-4));
        assert!(approx(p.orientation.w, (yaw / 2.0).cos(), 1e-4));
    }

    // --- 0.3.9: HUD in View ------------------------------------------------------------------

    /// Angle (degrees) from straight ahead of a point at `(x, y, z)` (viewer at the origin).
    fn off_axis_deg(x: f32, y: f32, z: f32) -> f32 {
        ((x * x + y * y).sqrt()).atan2(-z).to_degrees()
    }

    #[test]
    fn hud_panels_stay_inside_the_comfortable_view() {
        use crate::openxr::{XrExtent2Di, XrOffset2Di, XrRect2Di};
        use crate::vr_d3d12::{hud_panels, true_size_fov, HUD_DISTANCE_M, HUD_REGIONS};

        let frame = XrRect2Di {
            offset: XrOffset2Di { x: 0, y: 0 },
            extent: XrExtent2Di { width: 2560, height: 1440 },
        };
        // What the player saw before: the True Size picture at a 59° vertical game FOV puts the
        // picture's corners about 50° off centre, at the edge of the lens or outside the view.
        let ts = true_size_fov(59.0, 1440, 2560, 1440).unwrap();
        let corner_before = off_axis_deg(ts.angle_right.tan(), ts.angle_up.tan(), -1.0);
        assert!(corner_before > 48.0, "{corner_before}");

        for (hfov, max_corner) in [(45.0f32, 26.0f32), (55.0, 31.0), (65.0, 37.0)] {
            let panels = hud_panels(frame, hfov, HUD_DISTANCE_M).unwrap();
            let half_w = HUD_DISTANCE_M * (hfov.to_radians() * 0.5).tan();
            let half_h = half_w * 1440.0 / 2560.0;
            for p in &panels {
                let r = p.image_rect;
                // Inside the copied picture, never empty.
                assert!(r.offset.x >= 0 && r.offset.y >= 0);
                assert!(r.extent.width > 0 && r.extent.height > 0);
                assert!(r.offset.x + r.extent.width <= 2560 && r.offset.y + r.extent.height <= 1440);
                // Square pixels: the panel keeps the aspect of the pixels it shows.
                let px_aspect = r.extent.width as f32 / r.extent.height as f32;
                assert!(approx(p.size.width / p.size.height, px_aspect, 1e-3), "{p:?}");
                // Inside the HUD frame, at the HUD distance, facing the viewer.
                assert!(approx(p.offset.z, -HUD_DISTANCE_M, 1e-6));
                assert!(p.offset.x.abs() + p.size.width * 0.5 <= half_w + 1e-4, "{p:?}");
                assert!(p.offset.y.abs() + p.size.height * 0.5 <= half_h + 1e-4, "{p:?}");
                // Every panel corner is well inside the view (vs ~50° before).
                for sx in [-0.5f32, 0.5] {
                    for sy in [-0.5f32, 0.5] {
                        let a = off_axis_deg(
                            p.offset.x + sx * p.size.width,
                            p.offset.y + sy * p.size.height,
                            p.offset.z,
                        );
                        assert!(a <= max_corner, "{hfov}°: corner {a}° {p:?}");
                    }
                }
            }
            // Each HUD part keeps its side: tips/minimap left, money right, subtitles low centre.
            assert!(panels[0].offset.x < 0.0 && panels[0].offset.y > 0.0);
            assert!(panels[1].offset.x < 0.0 && panels[1].offset.y < 0.0);
            assert!(panels[2].offset.x > 0.0 && panels[2].offset.y > 0.0);
            assert!(panels[3].offset.x.abs() < 1e-3 && panels[3].offset.y < 0.0);
            // The left panels touch the left edge of the frame, the right one the right edge.
            assert!(approx(panels[0].offset.x - panels[0].size.width * 0.5, -half_w, 1e-3));
            assert!(approx(panels[2].offset.x + panels[2].size.width * 0.5, half_w, 1e-3));
        }

        // The pixel rectangles follow the regions (minimap region: left quarter, lower part).
        let panels = hud_panels(frame, 55.0, HUD_DISTANCE_M).unwrap();
        let mm = panels[1].image_rect;
        assert_eq!((mm.offset.x, mm.extent.width), (0, 640));
        assert_eq!(mm.offset.y + mm.extent.height, 1440);
        assert_eq!(HUD_REGIONS.len(), panels.len());

        // Bigger setting = bigger, further-out panels.
        let small = hud_panels(frame, 45.0, HUD_DISTANCE_M).unwrap();
        let large = hud_panels(frame, 65.0, HUD_DISTANCE_M).unwrap();
        assert!(large[1].size.width > small[1].size.width);
        assert!(large[1].offset.x < small[1].offset.x);
    }

    #[test]
    fn hud_panels_follow_frame_offset_and_reject_bad_input() {
        use crate::openxr::{XrExtent2Di, XrOffset2Di, XrRect2Di};
        use crate::vr_d3d12::{hud_panels, HUD_DISTANCE_M};

        let at = |x: i32, y: i32, w: i32, h: i32| XrRect2Di {
            offset: XrOffset2Di { x, y },
            extent: XrExtent2Di { width: w, height: h },
        };
        // A picture copied with an offset (backbuffer smaller than the swapchain).
        let base = hud_panels(at(0, 0, 1920, 1080), 55.0, HUD_DISTANCE_M).unwrap();
        let moved = hud_panels(at(100, 60, 1920, 1080), 55.0, HUD_DISTANCE_M).unwrap();
        for (a, b) in base.iter().zip(moved.iter()) {
            assert_eq!(b.image_rect.offset.x, a.image_rect.offset.x + 100);
            assert_eq!(b.image_rect.offset.y, a.image_rect.offset.y + 60);
            assert_eq!(a.image_rect.extent, b.image_rect.extent);
            assert_eq!(a.offset, b.offset);
            assert!(b.image_rect.offset.x + b.image_rect.extent.width <= 100 + 1920);
            assert!(b.image_rect.offset.y + b.image_rect.extent.height <= 60 + 1080);
        }
        // Ultrawide picture: panels still inside the frame and the requested angle.
        let uw = hud_panels(at(0, 0, 3440, 1440), 55.0, HUD_DISTANCE_M).unwrap();
        let half_w = HUD_DISTANCE_M * 27.5f32.to_radians().tan();
        assert!(uw.iter().all(|p| p.offset.x.abs() + p.size.width * 0.5 <= half_w + 1e-4));
        // Nothing to show, or nonsense input.
        assert!(hud_panels(at(0, 0, 0, 1080), 55.0, HUD_DISTANCE_M).is_none());
        assert!(hud_panels(at(0, 0, 8, 8), 55.0, HUD_DISTANCE_M).is_none());
        let nan = hud_panels(at(0, 0, 1920, 1080), f32::NAN, f32::NAN).unwrap();
        assert!(nan.iter().all(|p| p.size.width.is_finite() && p.offset.z < -0.1));
        assert_eq!(nan, base, "NaN falls back to Medium at the default distance");
    }

    #[test]
    fn hud_panel_pose_follows_the_base_and_anchor_is_upright() {
        use crate::openxr::{XrPosef, XrQuaternionf, XrVector3f};
        use crate::vr_d3d12::{hud_anchor_pose, hud_panel_pose};

        let off = XrVector3f { x: -0.4, y: 0.2, z: -1.5 };
        // VIEW space (identity base): the panel sits exactly at its offset.
        let p = hud_panel_pose(XrPosef::IDENTITY, off);
        assert_eq!(p.position, off);
        assert_eq!(p.orientation, XrQuaternionf::IDENTITY);

        // Base turned 90° left (+Y) at (1, 1.6, 2): ahead (-Z) becomes -X, left (-X) becomes +Z.
        let h = core::f32::consts::FRAC_PI_4;
        let q = XrQuaternionf { x: 0.0, y: h.sin(), z: 0.0, w: h.cos() };
        let base = XrPosef { orientation: q, position: XrVector3f { x: 1.0, y: 1.6, z: 2.0 } };
        let p = hud_panel_pose(base, off);
        assert!(approx(p.position.x, 1.0 - 1.5, 1e-5), "{:?}", p.position);
        assert!(approx(p.position.y, 1.6 + 0.2, 1e-5));
        assert!(approx(p.position.z, 2.0 + 0.4, 1e-5), "{:?}", p.position);
        assert_eq!(p.orientation, q);
        // Rotation keeps the distance from the base.
        let d = |v: XrVector3f| (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
        let rel = XrVector3f {
            x: p.position.x - 1.0,
            y: p.position.y - 1.6,
            z: p.position.z - 2.0,
        };
        assert!(approx(d(rel), d(off), 1e-5));

        // Fixed Ahead anchor: at the head, turned only by its yaw (pitch/roll dropped).
        let pitch = -25f32.to_radians();
        let head = XrPosef {
            orientation: XrQuaternionf {
                w: h.cos() * (pitch / 2.0).cos(),
                x: h.cos() * (pitch / 2.0).sin(),
                y: h.sin() * (pitch / 2.0).cos(),
                z: -h.sin() * (pitch / 2.0).sin(),
            },
            position: XrVector3f { x: 0.3, y: 1.7, z: -0.2 },
        };
        let a = hud_anchor_pose(head);
        assert_eq!(a.position, head.position);
        assert!(approx(a.orientation.x, 0.0, 1e-6) && approx(a.orientation.z, 0.0, 1e-6));
        assert!(approx(a.orientation.y, h.sin(), 1e-4) && approx(a.orientation.w, h.cos(), 1e-4));
    }

    #[test]
    fn hud_view_settings_parse_cycle_and_defaults() {
        let def = VrConfig::default();
        assert_eq!(def.hud_mode, HudMode::Peek, "HUD panels only on request by default");
        assert_eq!(def.hud_size, HudSize::Medium);
        assert_eq!(def.hud_placement, HudPlacement::FollowHead);
        for sz in [HudSize::Small, HudSize::Medium, HudSize::Large] {
            assert_eq!(HudSize::parse(sz.as_str()), Some(sz));
            assert_eq!(sz.next().next().next(), sz);
        }
        for pl in [HudPlacement::FollowHead, HudPlacement::FixedAhead, HudPlacement::FollowSlowly] {
            assert_eq!(HudPlacement::parse(pl.as_str()), Some(pl));
            assert_eq!(pl.next().next().next(), pl);
        }
        for md in [HudMode::Off, HudMode::Peek, HudMode::Always] {
            assert_eq!(HudMode::parse(md.as_str()), Some(md));
            assert_eq!(md.next().next().next(), md);
        }
        // The 0.3.9 values of the old key mean nothing to the new one.
        assert_eq!(HudMode::parse("true"), None);
        assert_eq!(HudSize::parse("huge"), None);
        assert!(HudSize::Small.hfov_deg() < HudSize::Medium.hfov_deg());
        assert!(HudSize::Medium.hfov_deg() < HudSize::Large.hfov_deg());
    }

    #[test]
    fn hud_panels_show_only_while_peeking_unless_always() {
        // No peek yet: nothing in Peek mode, Always shows, Off never.
        assert!(!hud_panels_shown(HudMode::Peek, 10_000, 0));
        // HUD Layer: Auto by default; the row cycles Auto -> Off -> Diagnose -> Auto, and a
        // running diagnose always goes back to Auto.
        assert_eq!(VrConfig::default().hud_layer, HudLayer::Auto);
        assert_eq!(hud_layer_row_next(HudLayer::Auto, false), (HudLayer::Off, false));
        assert_eq!(hud_layer_row_next(HudLayer::Off, false), (HudLayer::Auto, true));
        assert_eq!(hud_layer_row_next(HudLayer::Auto, true), (HudLayer::Auto, false));
        assert_eq!(HudLayer::parse("auto"), Some((HudLayer::Auto, false)));
        assert_eq!(HudLayer::parse(" off "), Some((HudLayer::Off, false)));
        assert_eq!(HudLayer::parse("diagnose"), Some((HudLayer::Auto, true)));
        assert_eq!(HudLayer::parse("diagnose_images"), None, "no picture option");
        assert_eq!(HudLayer::parse(HudLayer::Off.as_str()), Some((HudLayer::Off, false)));
        assert_eq!(HudLayer::parse("on"), None);
        assert!(hud_panels_shown(HudMode::Always, 10_000, 0));
        assert!(!hud_panels_shown(HudMode::Off, 10_000, u64::MAX));
        // A peek at t = 10 s lasts HUD_PEEK_MS.
        let until = 10_000 + HUD_PEEK_MS;
        assert!(hud_panels_shown(HudMode::Peek, 10_000, until));
        assert!(hud_panels_shown(HudMode::Peek, until - 1, until));
        assert!(!hud_panels_shown(HudMode::Peek, until, until));

        let mut st = VrState::default();
        st.now_ms = 50_000;
        assert!(!hud_view_wanted(&st), "Peek mode shows nothing until asked");
        st.hud_peek_until_ms = st.now_ms + HUD_PEEK_MS;
        assert!(hud_view_wanted(&st));
        st.now_ms += HUD_PEEK_MS;
        assert!(!hud_view_wanted(&st), "the peek ends by itself");
        st.config.hud_mode = HudMode::Always;
        assert!(hud_view_wanted(&st));
        st.config.enabled = false;
        assert!(!hud_view_wanted(&st));
    }

    #[test]
    fn screen_view_settings_parse_cycle_and_persist_defaults() {
        let def = VrConfig::default();
        assert!(def.true_size && def.menu_on_screen);
        assert_eq!(def.screen_size, ScreenSize::Medium);
        assert_eq!(ScreenSize::Medium.next(), ScreenSize::Large);
        assert_eq!(ScreenSize::Large.next(), ScreenSize::Small);
        for sz in [ScreenSize::Small, ScreenSize::Medium, ScreenSize::Large] {
            assert_eq!(ScreenSize::parse(sz.as_str()), Some(sz));
        }
        assert!(ScreenSize::Small.hfov_deg() < ScreenSize::Large.hfov_deg());

        // The flat screen shows for the player's toggle, or for this menu when enabled.
        let mut st = VrState::default();
        assert!(!screen_view_wanted(&st));
        st.menu_open = true;
        assert!(screen_view_wanted(&st));
        st.config.menu_on_screen = false;
        assert!(!screen_view_wanted(&st));
        st.screen_view_on = true;
        assert!(screen_view_wanted(&st));
        st.config.enabled = false;
        assert!(!screen_view_wanted(&st));
    }

    fn make_packet(vals: [f64; 6]) -> [u8; 48] {
        let mut out = [0u8; 48];
        for (i, v) in vals.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn opentrack_packet_parses_and_recenters() {
        let pkt = make_packet([10.0, 5.0, -20.0, 30.0, 15.0, -10.0]);
        let pose = parse_opentrack_packet(&pkt).expect("valid 48-byte packet");
        assert!((pose.x_m - 0.10).abs() < 1e-4);
        assert!((pose.y_m - 0.05).abs() < 1e-4);
        assert!((pose.z_m - 0.20).abs() < 1e-4);
        assert!((pose.yaw_rad - (-30.0f32).to_radians()).abs() < 1e-4);
        assert!((pose.pitch_rad - 15.0f32.to_radians()).abs() < 1e-4);
        assert!((pose.roll_rad - (-10.0f32).to_radians()).abs() < 1e-4);

        let zeroed = relative_pose(pose, pose, 1.0, true);
        assert!(zeroed.lean_local.length() < 1e-5);
        assert!(zeroed.rotation.yaw.abs() < 1e-5);
        assert!(zeroed.rotation.pitch.abs() < 1e-5);
        assert!(zeroed.rotation.roll.abs() < 1e-5);
    }

    #[test]
    fn opentrack_rejects_short_or_nan_packets() {
        assert!(parse_opentrack_packet(&[0u8; 47]).is_none());
        let bad = make_packet([0.0, f64::NAN, 0.0, 0.0, 0.0, 0.0]);
        assert!(parse_opentrack_packet(&bad).is_none());
    }

    #[test]
    fn opentrack_clamps_positional_lean() {
        let extreme = RawPose {
            x_m: 3.0,
            y_m: -2.0,
            z_m: 4.0,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            roll_rad: 0.0,
        };
        let hp = relative_pose(extreme, RawPose::default(), 1.0, true);
        assert!((hp.lean_local.x - opentrack::MAX_LEAN_METERS).abs() < 1e-5);
        assert!((hp.lean_local.y - opentrack::MAX_LEAN_METERS).abs() < 1e-5);
        assert!((hp.lean_local.z + opentrack::MAX_LEAN_METERS).abs() < 1e-5);

        let no_lean = relative_pose(extreme, RawPose::default(), 1.0, false);
        assert_eq!(no_lean.lean_local, Vec3::ZERO);
    }

    #[test]
    fn aer_eye_offset_alternates_symmetrically() {
        let cfg = VrConfig {
            ipd_mm: 64,
            depth_scale: 1.0,
            ..VrConfig::default()
        };
        let half = cfg.half_ipd_meters();
        assert!((half - 0.032).abs() < 1e-5);
        let right = Vec3::new(1.0, 0.0, 0.0);
        let left_shift = aer_eye_offset(right, half, false);
        let right_shift = aer_eye_offset(right, half, true);
        assert!((left_shift.x + 0.032).abs() < 1e-5);
        assert!((right_shift.x - 0.032).abs() < 1e-5);
    }

    #[test]
    fn snap_turn_latches_and_rearms() {
        let mut yaw = 0.0;
        let mut latched = false;
        update_snap_turn(SnapTurn::Deg30, 0.8, &mut yaw, &mut latched);
        assert!(latched);
        assert!((yaw - (-30.0f32).to_radians()).abs() < 1e-4);

        // Holding stick does not double-trigger.
        update_snap_turn(SnapTurn::Deg30, 0.9, &mut yaw, &mut latched);
        assert!((yaw - (-30.0f32).to_radians()).abs() < 1e-4);

        // Returning near center rearms.
        update_snap_turn(SnapTurn::Deg30, 0.1, &mut yaw, &mut latched);
        assert!(!latched);

        // Left snap adds +30 deg back to 0.
        update_snap_turn(SnapTurn::Deg30, -0.8, &mut yaw, &mut latched);
        assert!(yaw.abs() < 1e-4);
    }

    #[test]
    fn default_config_is_within_bounds() {
        let cfg = VrConfig::default();
        assert_eq!(cfg, cfg.clamped());
        assert_eq!(cfg.fov, 105.0);
        assert_eq!(cfg.ipd_mm, 64);
        assert!(cfg.enabled);
        assert_eq!(cfg.camera_mode, CameraMode::NativeFirstPerson);
        assert_eq!(cfg.stereo_mode, StereoMode::Aer);
        assert_eq!(cfg.tracking_source, TrackingSource::Auto);
        assert!(cfg.positional_lean);
        assert!(cfg.horizon_lock);
        assert!(cfg.vehicle_cockpit);
    }

    #[test]
    fn camera_mode_and_stereo_defaults_parse_and_toggle() {
        assert_eq!(CameraMode::default(), CameraMode::NativeFirstPerson);
        assert_eq!(StereoMode::default(), StereoMode::Aer);
        assert_eq!(CameraMode::parse("native_fp"), Some(CameraMode::NativeFirstPerson));
        assert_eq!(CameraMode::parse("script_rig"), Some(CameraMode::ScriptCameraRig));
        assert_eq!(CameraMode::NativeFirstPerson.toggled(), CameraMode::ScriptCameraRig);
        assert_eq!(CameraMode::ScriptCameraRig.toggled(), CameraMode::NativeFirstPerson);
        assert_eq!(CameraMode::parse(CameraMode::NativeFirstPerson.as_str()), Some(CameraMode::NativeFirstPerson));
        assert_eq!(CameraMode::parse(CameraMode::ScriptCameraRig.as_str()), Some(CameraMode::ScriptCameraRig));
    }

    #[test]
    fn tracking_source_cycles_and_parses() {
        let mut s = TrackingSource::Auto;
        assert_eq!(TrackingSource::parse(s.as_str()), Some(TrackingSource::Auto));
        s = s.next();
        assert_eq!(s, TrackingSource::OpenXrOnly);
        assert_eq!(TrackingSource::parse(s.as_str()), Some(TrackingSource::OpenXrOnly));
        s = s.next();
        assert_eq!(s, TrackingSource::OpenTrackOnly);
        assert_eq!(TrackingSource::parse(s.as_str()), Some(TrackingSource::OpenTrackOnly));
        s = s.next();
        assert_eq!(s, TrackingSource::Off);
        assert_eq!(TrackingSource::parse(s.as_str()), Some(TrackingSource::Off));
        s = s.next();
        assert_eq!(s, TrackingSource::Auto);
    }

    #[test]
    fn openxr_pose_converts_yaw_pitch_roll_and_position() {
        use crate::openxr::{xr_pose_to_raw_pose, XrPosef, XrQuaternionf, XrVector3f};

        // 1. Identity quaternion + 6DOF position (+X right, +Y up, -Z forward in OpenXR).
        let id = xr_pose_to_raw_pose(
            XrPosef {
                orientation: XrQuaternionf::IDENTITY,
                position: XrVector3f {
                    x: 0.12,
                    y: 0.05,
                    z: -0.20,
                },
            },
            true,
            true,
        )
        .expect("identity pose");
        assert!((id.x_m - 0.12).abs() < 1e-4);
        assert!((id.y_m - 0.05).abs() < 1e-4);
        assert!((id.z_m - 0.20).abs() < 1e-4);
        assert!(id.yaw_rad.abs() < 1e-4);
        assert!(id.pitch_rad.abs() < 1e-4);
        assert!(id.roll_rad.abs() < 1e-4);

        // 2. Turn head LEFT by +30 deg (CCW around OpenXR +Y up).
        let half_yaw = 15.0f32.to_radians();
        let yaw_left = xr_pose_to_raw_pose(
            XrPosef {
                orientation: XrQuaternionf {
                    x: 0.0,
                    y: half_yaw.sin(),
                    z: 0.0,
                    w: half_yaw.cos(),
                },
                position: XrVector3f::default(),
            },
            true,
            false,
        )
        .expect("yaw left");
        assert!((yaw_left.yaw_rad - 30.0f32.to_radians()).abs() < 1e-4);
        assert!(yaw_left.pitch_rad.abs() < 1e-4);
        assert!(yaw_left.roll_rad.abs() < 1e-4);

        // 3. Pitch head UP by +30 deg (+X right-hand rule in OpenXR).
        let half_pitch = 15.0f32.to_radians();
        let pitch_up = xr_pose_to_raw_pose(
            XrPosef {
                orientation: XrQuaternionf {
                    x: half_pitch.sin(),
                    y: 0.0,
                    z: 0.0,
                    w: half_pitch.cos(),
                },
                position: XrVector3f::default(),
            },
            true,
            false,
        )
        .expect("pitch up");
        assert!((pitch_up.pitch_rad - 30.0f32.to_radians()).abs() < 1e-4);
        assert!(pitch_up.yaw_rad.abs() < 1e-4);
        assert!(pitch_up.roll_rad.abs() < 1e-4);

        // 4. Tilt head RIGHT ear down by +20 deg (-Z rotation in OpenXR).
        let half_roll = 10.0f32.to_radians();
        let roll_right = xr_pose_to_raw_pose(
            XrPosef {
                orientation: XrQuaternionf {
                    x: 0.0,
                    y: 0.0,
                    z: -half_roll.sin(),
                    w: half_roll.cos(),
                },
                position: XrVector3f::default(),
            },
            true,
            false,
        )
        .expect("roll right");
        assert!((roll_right.roll_rad - 20.0f32.to_radians()).abs() < 1e-4);
        assert!(roll_right.yaw_rad.abs() < 1e-4);
        assert!(roll_right.pitch_rad.abs() < 1e-4);

        // 5. Invalid orientation or zero/NaN quaternion rejected.
        assert!(xr_pose_to_raw_pose(XrPosef::IDENTITY, false, true).is_none());
        assert!(xr_pose_to_raw_pose(
            XrPosef {
                orientation: XrQuaternionf {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                    w: 0.0,
                },
                position: XrVector3f::default(),
            },
            true,
            true
        )
        .is_none());
    }

    #[test]
    fn openxr_manifest_json_and_path_resolution() {
        use crate::openxr::{
            is_vdxr_name, parse_runtime_manifest_library_path, parse_runtime_manifest_name,
            resolve_library_path,
        };

        let vdxr_json = r#"{
            "file_format_version": "1.0.0",
            "runtime": {
                "name": "VDXR",
                "library_path": ".\\virtualdesktop-openxr.dll"
            }
        }"#;
        let lib = parse_runtime_manifest_library_path(vdxr_json).expect("library_path");
        assert_eq!(lib, ".\\virtualdesktop-openxr.dll");
        let name = parse_runtime_manifest_name(vdxr_json).expect("name");
        assert_eq!(name, "VDXR");
        assert!(is_vdxr_name(&name));

        let manifest = r"C:\Program Files\Virtual Desktop Streamer\OpenXR\virtualdesktop-openxr.json";
        let resolved = resolve_library_path(manifest, &lib);
        assert_eq!(
            resolved,
            r"C:\Program Files\Virtual Desktop Streamer\OpenXR\virtualdesktop-openxr.dll"
        );

        let abs_json = r#"{
            "runtime": {
                "library_path": "C:\\Program Files\\Virtual Desktop Streamer\\OpenXR\\virtualdesktop-openxr.dll"
            }
        }"#;
        let abs_lib = parse_runtime_manifest_library_path(abs_json).expect("abs library_path");
        assert_eq!(
            resolve_library_path(manifest, &abs_lib),
            r"C:\Program Files\Virtual Desktop Streamer\OpenXR\virtualdesktop-openxr.dll"
        );
        assert!(is_vdxr_name(manifest));
        assert!(!is_vdxr_name("SteamVR/OpenXR"));
    }

    #[test]
    fn openxr_manifest_json_bom_whitespace_and_relative_joining() {
        use crate::openxr::{
            build_vdxr_fallback_candidates, parse_runtime_manifest_library_path,
            resolve_library_path, xr_make_version, RuntimeCandidateKind, XR_API_VERSION_1_0,
            XR_API_VERSION_1_MAX,
        };

        let manifest = r"C:\Program Files\Virtual Desktop Streamer\OpenXR\virtualdesktop-openxr.json";

        // UTF-8 BOM + whitespace around ':' + relative ".\openxr-virtualdesktop.dll"
        let bom_json = "\u{FEFF}{\n  \"file_format_version\" : \"1.0.0\",\n  \"runtime\" : {\n    \"library_path\"  :  \".\\\\openxr-virtualdesktop.dll\"\n  }\n}";
        let lib = parse_runtime_manifest_library_path(bom_json).expect("BOM library_path");
        assert_eq!(lib, r".\openxr-virtualdesktop.dll");
        assert_eq!(
            resolve_library_path(manifest, &lib),
            r"C:\Program Files\Virtual Desktop Streamer\OpenXR\openxr-virtualdesktop.dll"
        );

        // Bare filename relative to manifest directory
        assert_eq!(
            resolve_library_path(manifest, "openxr-virtualdesktop.dll"),
            r"C:\Program Files\Virtual Desktop Streamer\OpenXR\openxr-virtualdesktop.dll"
        );

        // Forward-slash relative path normalized to Windows backslashes
        assert_eq!(
            resolve_library_path(manifest, "./sub/virtualdesktop-openxr.dll"),
            r"C:\Program Files\Virtual Desktop Streamer\OpenXR\sub\virtualdesktop-openxr.dll"
        );

        // Escaped backslashes in absolute path
        let escaped_abs = r#"{ "runtime" : { "library_path" : "D:\\Apps\\Virtual Desktop Streamer\\OpenXR\\virtualdesktop-openxr.dll" } }"#;
        let parsed_abs = parse_runtime_manifest_library_path(escaped_abs).expect("escaped abs");
        assert_eq!(
            parsed_abs,
            r"D:\Apps\Virtual Desktop Streamer\OpenXR\virtualdesktop-openxr.dll"
        );
        assert_eq!(resolve_library_path(manifest, &parsed_abs), parsed_abs);

        // Fallback candidates deduplicate C:\Program Files when %ProgramFiles% matches
        let cands = build_vdxr_fallback_candidates(
            Some(r"C:\Program Files"),
            Some(r"C:\Program Files (x86)"),
        );
        assert_eq!(cands.len(), 8);
        assert_eq!(
            cands[0],
            (
                RuntimeCandidateKind::ManifestJson,
                String::from(r"C:\Program Files\Virtual Desktop Streamer\OpenXR\virtualdesktop-openxr.json")
            )
        );
        assert_eq!(
            cands[1],
            (
                RuntimeCandidateKind::DirectDll,
                String::from(r"C:\Program Files\Virtual Desktop Streamer\OpenXR\virtualdesktop-openxr.dll")
            )
        );
        assert_eq!(
            cands[2],
            (
                RuntimeCandidateKind::DirectDll,
                String::from(r"C:\Program Files\Virtual Desktop Streamer\OpenXR\openxr-virtualdesktop.dll")
            )
        );
        assert_eq!(
            cands[3],
            (
                RuntimeCandidateKind::DirectDll,
                String::from(r"C:\Program Files\Virtual Desktop Streamer\OpenXR\vdxr.dll")
            )
        );

        // Custom %ProgramFiles% is prepended before C:\Program Files
        let custom = build_vdxr_fallback_candidates(Some(r"D:\Program Files\"), None);
        assert_eq!(custom.len(), 12);
        assert!(custom[0].1.starts_with(r"D:\Program Files\Virtual Desktop Streamer\OpenXR\"));

        // Negotiation max API version covers OpenXR 1.0.x and 1.1.x+ (e.g. VDXR 1.1.45)
        assert!(XR_API_VERSION_1_MAX >= XR_API_VERSION_1_0);
        assert!(XR_API_VERSION_1_MAX >= xr_make_version(1, 1, 45));
        assert!(XR_API_VERSION_1_MAX >= xr_make_version(1, 2, 100));
    }

    #[test]
    fn openxr_session_state_names_and_center_eye_pose() {
        use crate::openxr::{
            center_eye_pose, xr_session_state_name, XrPosef, XrQuaternionf, XrVector3f,
        };

        assert_eq!(xr_session_state_name(0), "UNKNOWN");
        assert_eq!(xr_session_state_name(1), "IDLE");
        assert_eq!(xr_session_state_name(2), "READY");
        assert_eq!(xr_session_state_name(3), "SYNCHRONIZED");
        assert_eq!(xr_session_state_name(4), "VISIBLE");
        assert_eq!(xr_session_state_name(5), "FOCUSED");
        assert_eq!(xr_session_state_name(6), "STOPPING");
        assert_eq!(xr_session_state_name(7), "LOSS_PENDING");
        assert_eq!(xr_session_state_name(8), "EXITING");
        assert_eq!(xr_session_state_name(99), "OTHER");

        assert!(center_eye_pose(&[]).is_none());

        let left = XrPosef {
            orientation: XrQuaternionf::IDENTITY,
            position: XrVector3f {
                x: -0.032,
                y: 1.65,
                z: -0.10,
            },
        };
        let right = XrPosef {
            orientation: XrQuaternionf::IDENTITY,
            position: XrVector3f {
                x: 0.032,
                y: 1.65,
                z: -0.10,
            },
        };
        assert_eq!(center_eye_pose(&[left]), Some(left));
        let mid = center_eye_pose(&[left, right]).expect("midpoint");
        assert!(mid.position.x.abs() < 1e-6);
        assert!((mid.position.y - 1.65).abs() < 1e-6);
        assert!((mid.position.z + 0.10).abs() < 1e-6);
    }

    #[test]
    fn openxr_tracked_vs_untracked_identity_pose_status() {
        use crate::openxr::{
            evaluate_xr_pose, is_non_identity_orientation, XrPoseQuality, XrPosef, XrQuaternionf,
            XrVector3f, XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT,
            XR_SPACE_LOCATION_ORIENTATION_VALID_BIT, XR_SPACE_LOCATION_POSITION_TRACKED_BIT,
            XR_SPACE_LOCATION_POSITION_VALID_BIT,
        };

        // 1. Identity quaternion with VALID_BIT only (no TRACKED_BIT) is classified as untracked!
        let (q_untracked, raw_untracked) = evaluate_xr_pose(
            XrPosef::IDENTITY,
            XR_SPACE_LOCATION_ORIENTATION_VALID_BIT | XR_SPACE_LOCATION_POSITION_VALID_BIT,
        );
        assert_eq!(q_untracked, XrPoseQuality::ValidUntrackedIdentity);
        assert!(!q_untracked.is_active());
        assert!(raw_untracked.is_some());
        assert!(!is_non_identity_orientation(XrQuaternionf::IDENTITY));

        // 2. Identity quaternion WITH TRACKED_BIT IS actively tracked.
        let tracked_flags = XR_SPACE_LOCATION_ORIENTATION_VALID_BIT
            | XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT
            | XR_SPACE_LOCATION_POSITION_VALID_BIT
            | XR_SPACE_LOCATION_POSITION_TRACKED_BIT;
        let (q_tracked, raw_tracked) = evaluate_xr_pose(XrPosef::IDENTITY, tracked_flags);
        assert_eq!(q_tracked, XrPoseQuality::Tracked);
        assert!(q_tracked.is_active());
        assert!(raw_tracked.is_some());

        // 3. Non-identity rotated pose with VALID_BIT only (runtime omitted TRACKED_BIT) -> ValidUntrackedLive.
        let half_yaw = 10.0f32.to_radians(); // +20 deg yaw
        let rotated_pose = XrPosef {
            orientation: XrQuaternionf {
                x: 0.0,
                y: half_yaw.sin(),
                z: 0.0,
                w: half_yaw.cos(),
            },
            position: XrVector3f::default(),
        };
        assert!(is_non_identity_orientation(rotated_pose.orientation));
        let (q_live, raw_live) =
            evaluate_xr_pose(rotated_pose, XR_SPACE_LOCATION_ORIENTATION_VALID_BIT);
        assert_eq!(q_live, XrPoseQuality::ValidUntrackedLive);
        assert!(q_live.is_active());
        assert!((raw_live.unwrap().yaw_rad - 20.0f32.to_radians()).abs() < 1e-4);

        // 4. OpenXrTracker + tracking_status_label: untracked identity must NOT claim Connected.
        let mut st = VrState::default();
        st.openxr.open_stub_for_test("VDXR");
        let q = st.openxr.inject_pose_for_test(
            XrPosef::IDENTITY,
            XR_SPACE_LOCATION_ORIENTATION_VALID_BIT,
            1000,
        );
        assert_eq!(q, XrPoseQuality::ValidUntrackedIdentity);
        assert!(!st.openxr.is_connected(1000));
        assert!(st.openxr.is_untracked());
        assert_eq!(
            tracking_status_label(&st, 1000),
            "VDXR Untracked (No HMD Pose)"
        );

        // 5. Once a tracked pose arrives, auto-zeroes on first pose, then turning head updates Y/P/R readout.
        let q_first = st
            .openxr
            .inject_pose_for_test(XrPosef::IDENTITY, tracked_flags, 1100);
        assert_eq!(q_first, XrPoseQuality::Tracked);
        assert!(st.openxr.is_connected(1100));
        assert!(!st.openxr.is_untracked());
        assert_eq!(
            tracking_status_label(&st, 1100),
            "VDXR Connected (Y:+0° P:+0° R:+0°)"
        );

        // Turn head left +12 deg.
        let half_12 = 6.0f32.to_radians();
        let turned = XrPosef {
            orientation: XrQuaternionf {
                x: 0.0,
                y: half_12.sin(),
                z: 0.0,
                w: half_12.cos(),
            },
            position: XrVector3f::default(),
        };
        st.openxr.inject_pose_for_test(turned, tracked_flags, 1116);
        assert_eq!(
            tracking_status_label(&st, 1116),
            "VDXR Connected (Y:+12° P:+0° R:+0°)"
        );

        // Recenter zeroes the +12 deg pose back to +0 deg.
        st.openxr.recenter();
        assert_eq!(
            tracking_status_label(&st, 1132),
            "VDXR Connected (Y:+0° P:+0° R:+0°)"
        );
    }

    #[test]
    fn camera_rotation_applies_head_pose_snap_turn_and_aim_damping() {
        let base = Rotation {
            pitch: 5.0f32.to_radians(),
            roll: 0.0,
            yaw: 30.0f32.to_radians(),
        };
        let hp = HeadPose {
            lean_local: Vec3::ZERO,
            rotation: Rotation {
                pitch: (-10.0f32).to_radians(),
                roll: 8.0f32.to_radians(),
                yaw: 20.0f32.to_radians(),
            },
        };

        // Normal decoupled look: full head yaw/pitch/roll + snap_yaw added to base rotation.
        let snap = (-30.0f32).to_radians();
        let rot = compose_vr_rotation(base, snap, Some(hp), true, false);
        assert!((rot.yaw - 20.0f32.to_radians()).abs() < 1e-4);
        assert!((rot.pitch - (-5.0f32).to_radians()).abs() < 1e-4);
        assert!((rot.roll - 8.0f32.to_radians()).abs() < 1e-4);

        // Aiming with decoupled_look OFF damps head-track offset to 15%.
        let aimed = compose_vr_rotation(base, 0.0, Some(hp), false, true);
        assert!((aimed.yaw - (30.0f32 + 20.0 * 0.15).to_radians()).abs() < 1e-4);
        assert!((aimed.pitch - (5.0f32 - 10.0 * 0.15).to_radians()).abs() < 1e-4);
        assert!((aimed.roll - (8.0f32 * 0.15).to_radians()).abs() < 1e-4);

        // Horizon lock zeros base roll.
        let tilted = sanitize_rotation(
            Rotation {
                pitch: 0.2,
                roll: 0.5,
                yaw: 1.0,
            },
            true,
        );
        assert_eq!(tilted.roll, 0.0);
        assert!((tilted.pitch - 0.2).abs() < 1e-5);
        assert!((tilted.yaw - 1.0).abs() < 1e-5);
    }

    #[test]
    fn openxr_d3d12_and_frame_abi_layouts_match_x64_spec() {
        use crate::openxr::*;
        use core::mem::{offset_of, size_of};

        // Structure type constants (verify XR_TYPE_SESSION_BEGIN_INFO == 10, XR_TYPE_FRAME_STATE == 44).
        assert_eq!(XR_TYPE_SWAPCHAIN_CREATE_INFO, 9);
        assert_eq!(XR_TYPE_SESSION_BEGIN_INFO, 10);
        assert_eq!(XR_TYPE_FRAME_END_INFO, 12);
        assert_eq!(XR_TYPE_FRAME_WAIT_INFO, 33);
        assert_eq!(XR_TYPE_COMPOSITION_LAYER_PROJECTION, 35);
        assert_eq!(XR_TYPE_COMPOSITION_LAYER_QUAD, 36);
        // XrCompositionLayerQuad (OpenXR 1.0, x64): 112 bytes.
        assert_eq!(size_of::<XrCompositionLayerQuad>(), 112);
        assert_eq!(offset_of!(XrCompositionLayerQuad, layer_flags), 16);
        assert_eq!(offset_of!(XrCompositionLayerQuad, space), 24);
        assert_eq!(offset_of!(XrCompositionLayerQuad, eye_visibility), 32);
        assert_eq!(offset_of!(XrCompositionLayerQuad, sub_image), 40);
        assert_eq!(offset_of!(XrCompositionLayerQuad, pose), 72);
        assert_eq!(offset_of!(XrCompositionLayerQuad, size), 100);
        assert_eq!(XR_TYPE_VIEW_CONFIGURATION_VIEW, 41);
        assert_eq!(XR_TYPE_FRAME_STATE, 44);
        assert_eq!(XR_TYPE_FRAME_BEGIN_INFO, 46);
        assert_eq!(XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW, 48);
        assert_eq!(XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO, 55);
        assert_eq!(XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO, 56);
        assert_eq!(XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO, 57);
        assert_eq!(XR_TYPE_GRAPHICS_BINDING_D3D12_KHR, 1_000_028_000);
        assert_eq!(XR_TYPE_SWAPCHAIN_IMAGE_D3D12_KHR, 1_000_028_001);
        assert_eq!(XR_TYPE_GRAPHICS_REQUIREMENTS_D3D12_KHR, 1_000_028_002);

        // XrGraphicsBindingD3D12KHR
        assert_eq!(size_of::<XrGraphicsBindingD3D12KHR>(), 32);
        assert_eq!(offset_of!(XrGraphicsBindingD3D12KHR, ty), 0);
        assert_eq!(offset_of!(XrGraphicsBindingD3D12KHR, next), 8);
        assert_eq!(offset_of!(XrGraphicsBindingD3D12KHR, device), 16);
        assert_eq!(offset_of!(XrGraphicsBindingD3D12KHR, queue), 24);

        // XrGraphicsRequirementsD3D12KHR
        assert_eq!(size_of::<XrGraphicsRequirementsD3D12KHR>(), 32);
        assert_eq!(offset_of!(XrGraphicsRequirementsD3D12KHR, adapter_luid), 16);
        assert_eq!(offset_of!(XrGraphicsRequirementsD3D12KHR, min_feature_level), 24);

        // XrViewConfigurationView
        assert_eq!(size_of::<XrViewConfigurationView>(), 40);
        assert_eq!(offset_of!(XrViewConfigurationView, recommended_image_rect_width), 16);
        assert_eq!(offset_of!(XrViewConfigurationView, recommended_image_rect_height), 24);
        assert_eq!(offset_of!(XrViewConfigurationView, recommended_swapchain_sample_count), 32);

        // XrSwapchainCreateInfo
        assert_eq!(size_of::<XrSwapchainCreateInfo>(), 64);
        assert_eq!(offset_of!(XrSwapchainCreateInfo, create_flags), 16);
        assert_eq!(offset_of!(XrSwapchainCreateInfo, usage_flags), 24);
        assert_eq!(offset_of!(XrSwapchainCreateInfo, format), 32);
        assert_eq!(offset_of!(XrSwapchainCreateInfo, sample_count), 40);
        assert_eq!(offset_of!(XrSwapchainCreateInfo, width), 44);
        assert_eq!(offset_of!(XrSwapchainCreateInfo, height), 48);
        assert_eq!(offset_of!(XrSwapchainCreateInfo, face_count), 52);
        assert_eq!(offset_of!(XrSwapchainCreateInfo, array_size), 56);
        assert_eq!(offset_of!(XrSwapchainCreateInfo, mip_count), 60);

        // XrSwapchainImageD3D12KHR & acquire/wait/release
        assert_eq!(size_of::<XrSwapchainImageD3D12KHR>(), 24);
        assert_eq!(offset_of!(XrSwapchainImageD3D12KHR, texture), 16);
        assert_eq!(size_of::<XrSwapchainImageAcquireInfo>(), 16);
        assert_eq!(size_of::<XrSwapchainImageWaitInfo>(), 24);
        assert_eq!(offset_of!(XrSwapchainImageWaitInfo, timeout), 16);
        assert_eq!(size_of::<XrSwapchainImageReleaseInfo>(), 16);

        // XrFrameWaitInfo / XrFrameState / XrFrameBeginInfo / XrFrameEndInfo
        assert_eq!(size_of::<XrFrameWaitInfo>(), 16);
        assert_eq!(size_of::<XrFrameState>(), 40);
        assert_eq!(offset_of!(XrFrameState, predicted_display_time), 16);
        assert_eq!(offset_of!(XrFrameState, predicted_display_period), 24);
        assert_eq!(offset_of!(XrFrameState, should_render), 32);
        assert_eq!(size_of::<XrFrameBeginInfo>(), 16);
        assert_eq!(size_of::<XrFrameEndInfo>(), 40);
        assert_eq!(offset_of!(XrFrameEndInfo, display_time), 16);
        assert_eq!(offset_of!(XrFrameEndInfo, environment_blend_mode), 24);
        assert_eq!(offset_of!(XrFrameEndInfo, layer_count), 28);
        assert_eq!(offset_of!(XrFrameEndInfo, layers), 32);

        // XrSwapchainSubImage / XrCompositionLayerProjectionView / XrCompositionLayerProjection
        assert_eq!(size_of::<XrSwapchainSubImage>(), 32);
        assert_eq!(offset_of!(XrSwapchainSubImage, swapchain), 0);
        assert_eq!(offset_of!(XrSwapchainSubImage, image_rect), 8);
        assert_eq!(offset_of!(XrSwapchainSubImage, image_array_index), 24);

        assert_eq!(size_of::<XrCompositionLayerProjectionView>(), 96);
        assert_eq!(offset_of!(XrCompositionLayerProjectionView, pose), 16);
        assert_eq!(offset_of!(XrCompositionLayerProjectionView, fov), 44);
        assert_eq!(offset_of!(XrCompositionLayerProjectionView, sub_image), 64);

        assert_eq!(size_of::<XrCompositionLayerProjection>(), 48);
        assert_eq!(offset_of!(XrCompositionLayerProjection, layer_flags), 16);
        assert_eq!(offset_of!(XrCompositionLayerProjection, space), 24);
        assert_eq!(offset_of!(XrCompositionLayerProjection, view_count), 32);
        assert_eq!(offset_of!(XrCompositionLayerProjection, views), 40);
    }

    #[test]
    fn d3d12_and_dxgi_abi_struct_layouts_match_windows_x64() {
        use crate::vr_d3d12::*;
        use core::mem::{offset_of, size_of};

        assert_eq!(size_of::<Guid>(), 16);
        assert_eq!(size_of::<DxgiSampleDesc>(), 8);
        assert_eq!(size_of::<DxgiSwapChainDesc1>(), 48);
        assert_eq!(offset_of!(DxgiSwapChainDesc1, format), 8);
        assert_eq!(offset_of!(DxgiSwapChainDesc1, buffer_usage), 24);
        assert_eq!(offset_of!(DxgiSwapChainDesc1, swap_effect), 36);

        assert_eq!(size_of::<D3D12CommandQueueDesc>(), 16);
        assert_eq!(size_of::<D3D12ResourceDesc>(), 56);
        assert_eq!(offset_of!(D3D12ResourceDesc, width), 16);
        assert_eq!(offset_of!(D3D12ResourceDesc, height), 24);
        assert_eq!(offset_of!(D3D12ResourceDesc, format), 32);

        assert_eq!(size_of::<D3D12ResourceTransitionBarrier>(), 24);
        assert_eq!(size_of::<D3D12ResourceBarrier>(), 32);
        assert_eq!(offset_of!(D3D12ResourceBarrier, transition), 8);

        assert_eq!(size_of::<D3D12TextureCopyLocation>(), 48);
        assert_eq!(offset_of!(D3D12TextureCopyLocation, type_), 8);
        assert_eq!(offset_of!(D3D12TextureCopyLocation, subresource_index), 16);

        assert_eq!(size_of::<D3D12Box>(), 24);
    }

    #[test]
    fn copy_region_clamping_and_format_selection() {
        use crate::vr_d3d12::*;

        // Exact match
        let exact = compute_copy_region(1920, 1080, 1920, 1080).unwrap();
        assert_eq!(exact.dst_x, 0);
        assert_eq!(exact.dst_y, 0);
        assert_eq!(exact.src_box, D3D12Box { left: 0, top: 0, front: 0, right: 1920, bottom: 1080, back: 1 });

        // Source smaller than destination (1920x1080 into 2048x2048 eye): centered in dst
        let into_bigger = compute_copy_region(1920, 1080, 2048, 2048).unwrap();
        assert_eq!(into_bigger.src_box.left, 0);
        assert_eq!(into_bigger.src_box.right, 1920);
        assert_eq!(into_bigger.src_box.top, 0);
        assert_eq!(into_bigger.src_box.bottom, 1080);
        assert_eq!(into_bigger.dst_x, 64);
        assert_eq!(into_bigger.dst_y, 484);
        assert!(into_bigger.dst_x + 1920 <= 2048);
        assert!(into_bigger.dst_y + 1080 <= 2048);

        // Source larger than destination (2560x1440 into 1832x1920 Quest eye): clamped per axis
        let mixed = compute_copy_region(2560, 1440, 1832, 1920).unwrap();
        assert_eq!(mixed.src_box.right - mixed.src_box.left, 1832);
        assert_eq!(mixed.src_box.bottom - mixed.src_box.top, 1440);
        assert_eq!(mixed.src_box.left, (2560 - 1832) / 2);
        assert_eq!(mixed.src_box.top, 0);
        assert_eq!(mixed.dst_x, 0);
        assert_eq!(mixed.dst_y, (1920 - 1440) / 2);

        // Zero dimensions rejected
        assert!(compute_copy_region(0, 1080, 1920, 1080).is_none());
        assert!(compute_copy_region(1920, 1080, 1920, 0).is_none());

        // Format selection prefers sRGB in same family for flip-model UNORM backbuffer
        let supported = [28i64, 29, 87, 91, 24, 10];
        assert_eq!(select_xr_swapchain_format(DXGI_FORMAT_R8G8B8A8_UNORM, &supported), Some(29));
        assert_eq!(select_xr_swapchain_format(DXGI_FORMAT_B8G8R8A8_UNORM, &supported), Some(91));
        assert_eq!(select_xr_swapchain_format(DXGI_FORMAT_R10G10B10A2_UNORM, &supported), Some(24));
        assert_eq!(select_xr_swapchain_format(DXGI_FORMAT_R16G16B16A16_FLOAT, &supported), Some(10));
        assert!(formats_copy_compatible(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB));
        assert!(formats_copy_compatible(DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB));
        assert!(!formats_copy_compatible(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM));
    }

    #[test]
    fn output_mode_and_native_vr_status_formatting() {
        use crate::vr_d3d12::*;

        assert_eq!(VrConfig::default().output_mode, VrOutputMode::NativeD3d12);
        assert_eq!(VrOutputMode::parse("native_d3d12"), Some(VrOutputMode::NativeD3d12));
        assert_eq!(VrOutputMode::parse("headless"), Some(VrOutputMode::HeadlessOnly));
        assert_eq!(VrOutputMode::NativeD3d12.toggled(), VrOutputMode::HeadlessOnly);

        let snap = NativeVrSnapshot {
            stages: STAGE_D3D12_HOOK_OK
                | STAGE_DEVICE_CAPTURED
                | STAGE_QUEUE_CAPTURED
                | STAGE_XR_D3D12_SESSION_OK
                | STAGE_SWAPCHAIN_OK
                | STAGE_XR_SESSION_RUNNING,
            frames_submitted: 1200,
            fps_x10: 897,
            xr_state: 5, // FOCUSED
            is_vdxr: true,
            eye_width: 2048,
            eye_height: 2048,
            backbuffer_fmt: DXGI_FORMAT_R8G8B8A8_UNORM,
            xr_fmt: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB as i64,
            runtime_name: String::from("VDXR"),
            last_error: None,
        };
        let hp = HeadPose {
            lean_local: Vec3::ZERO,
            rotation: Rotation {
                yaw: 12.0f32.to_radians(),
                pitch: (-4.0f32).to_radians(),
                roll: 1.0f32.to_radians(),
            },
        };
        assert_eq!(
            format_native_vr_status(&snap, Some(hp)),
            "VDXR Native VR (Y:+12° P:-4° R:+1° | 90fps)"
        );
        let diag = snap.diagnostic_summary();
        assert!(diag.contains("d3d12_hook_ok=1"));
        assert!(diag.contains("device_captured=1"));
        assert!(diag.contains("queue_captured=1"));
        assert!(diag.contains("xr_d3d12_session_ok=1"));
        assert!(diag.contains("swapchain_ok=1"));
        assert!(diag.contains("frames_submitted=1200"));
    }

    #[test]
    fn vr_subimage_matches_exact_copied_pixels_with_zero_black_borders() {
        use crate::vr_d3d12::compute_vr_copy_and_subimage;

        // 16:9 1920x1080 desktop into Quest/VDXR 2496x2592 eye swapchain:
        // Aspect-matched center crop with subImage.imageRect == exact copied region!
        let (reg, sub) = compute_vr_copy_and_subimage(1920, 1080, 2496, 2592).unwrap();
        let copy_w = reg.src_box.right - reg.src_box.left;
        let copy_h = reg.src_box.bottom - reg.src_box.top;
        assert_eq!(copy_h, 1080);
        assert_eq!(copy_w, 1040); // floor_even(1080 * 2496 / 2592) == 1040
        assert_eq!(sub.offset.x, reg.dst_x as i32);
        assert_eq!(sub.offset.y, reg.dst_y as i32);
        assert_eq!(sub.extent.width, copy_w as i32);
        assert_eq!(sub.extent.height, copy_h as i32);
        assert!(reg.dst_x + copy_w <= 2496);
        assert!(reg.dst_y + copy_h <= 2592);
        assert!(reg.src_box.right <= 1920);
        assert!(reg.src_box.bottom <= 1080);
        // Aspect ratio of copied rect matches eye swapchain within 1%
        let eye_aspect = 2496.0f32 / 2592.0f32;
        let sub_aspect = (sub.extent.width as f32) / (sub.extent.height as f32);
        assert!((eye_aspect - sub_aspect).abs() < 0.01);

        // 2560x1440 desktop into 1832x1920 Quest 2 eye:
        let (reg2, sub2) = compute_vr_copy_and_subimage(2560, 1440, 1832, 1920).unwrap();
        let cw2 = reg2.src_box.right - reg2.src_box.left;
        let ch2 = reg2.src_box.bottom - reg2.src_box.top;
        assert_eq!(ch2, 1440);
        assert_eq!(cw2, 1374); // floor_even(1440 * 1832 / 1920) == 1374
        assert_eq!(sub2.offset.x, reg2.dst_x as i32);
        assert_eq!(sub2.offset.y, reg2.dst_y as i32);
        assert_eq!(sub2.extent.width, cw2 as i32);
        assert_eq!(sub2.extent.height, ch2 as i32);

        // Exact aspect match 1920x1080 -> 1920x1080: full frame, zero offset.
        let (reg3, sub3) = compute_vr_copy_and_subimage(1920, 1080, 1920, 1080).unwrap();
        assert_eq!(sub3.offset.x, 0);
        assert_eq!(sub3.offset.y, 0);
        assert_eq!(sub3.extent.width, 1920);
        assert_eq!(sub3.extent.height, 1080);
        assert_eq!(reg3.src_box.left, 0);
        assert_eq!(reg3.src_box.top, 0);

        // Zero dimensions rejected.
        assert!(compute_vr_copy_and_subimage(0, 1080, 2048, 2048).is_none());
        assert!(compute_vr_copy_and_subimage(1920, 1080, 0, 2048).is_none());
    }

    #[test]
    fn incremental_head_look_delta_wrap_around_and_subpixel_smoothing() {
        use crate::vr_d3d12::{
            compute_head_look_delta, HeadLookDeltaTracker, MouseInput, Win32Input,
        };
        use core::mem::{offset_of, size_of};

        // Verify Windows x64 SendInput ABI layout.
        assert_eq!(size_of::<MouseInput>(), 32);
        assert_eq!(size_of::<Win32Input>(), 40);
        assert_eq!(offset_of!(Win32Input, mi), 8);
        assert_eq!(offset_of!(MouseInput, extra_info), 24);

        // Wrap-around across +179 deg -> -179 deg (+2 deg left turn, NOT -358 deg spin!).
        let prev_yaw = 179.0f32.to_radians();
        let curr_yaw = (-179.0f32).to_radians();
        let (dyaw, dpitch) = compute_head_look_delta(prev_yaw, 0.0, curr_yaw, 0.05, 1.0);
        assert!((dyaw - 2.0f32.to_radians()).abs() < 1e-4);
        assert!((dpitch - 0.05).abs() < 1e-5);

        // Wrap-around in opposite direction: -179 deg -> +179 deg (-2 deg right turn).
        let (dyaw_r, _) = compute_head_look_delta(curr_yaw, 0.0, prev_yaw, 0.0, 1.0);
        assert!((dyaw_r - (-2.0f32).to_radians()).abs() < 1e-4);

        // Tracker initializes cleanly on first pose with zero jump.
        let mut tr = HeadLookDeltaTracker::new();
        assert_eq!(tr.update(1.2, 0.3, 1.0), (0, 0));

        // Turn head RIGHT (-0.1 rad yaw) -> positive mouse dx; pitch UP (+0.1 rad) -> negative mouse dy.
        let (dx, dy) = tr.update(1.1, 0.4, 1.0);
        assert!((dx - 85).abs() <= 1, "dx={dx}");
        assert!((dy - (-85)).abs() <= 1, "dy={dy}");

        // Sub-pixel remainder accumulation: 10 tiny 0.0005 rad steps (0.425 counts each -> 4.25 total)
        // must produce 4 total mouse counts instead of dropping to 0!
        tr.reset();
        assert_eq!(tr.update(0.0, 0.0, 1.0), (0, 0));
        let mut total_dx = 0i32;
        for i in 1..=10 {
            let (sx, _) = tr.update(-(i as f32) * 0.0005, 0.0, 1.0);
            total_dx += sx;
        }
        assert_eq!(total_dx, 4);
    }

    #[test]
    fn depth_scale_scales_stereo_baseline_and_convergence_in_both_modes() {
        use crate::openxr::{XrPosef, XrQuaternionf, XrVector3f};
        use crate::vr_d3d12::{
            compute_stereo_convergence_px, compute_vr_copy_and_subimage_for_eye,
            scale_stereo_view_poses,
        };

        // 1. Default config uses 2.0x depth scale, auto_native_fp=true, AerPerEyeAtw, IPD 58..76.
        let def = VrConfig::default();
        assert_eq!(def.depth_scale, 2.0);
        assert!(def.auto_native_fp);
        assert_eq!(def.anti_blur_mode, AntiBlurMode::AerPerEyeAtw);
        assert_eq!(VrConfig { ipd_mm: 50, ..def }.clamped().ipd_mm, 58);
        assert_eq!(VrConfig { ipd_mm: 85, ..def }.clamped().ipd_mm, 76);
        assert_eq!(VrConfig { depth_scale: 5.0, ..def }.clamped().depth_scale, 3.0);

        // 2. Preset cycling covers 0.5 -> 1.0 -> 1.5 -> 2.0 -> 2.5 -> 3.0 -> 0.5.
        let mut c = VrConfig { depth_scale: 0.5, ..def };
        for &expected in &[1.0, 1.5, 2.0, 2.5, 3.0, 0.5] {
            c.depth_scale = c.next_depth_scale_preset();
            assert!((c.depth_scale - expected).abs() < 1e-4);
        }

        // 3. Script Camera Rig: half_ipd_meters scales linearly with depth_scale & ipd_mm.
        let c1 = VrConfig { ipd_mm: 64, depth_scale: 1.0, ..def };
        let c2 = VrConfig { ipd_mm: 64, depth_scale: 2.0, ..def };
        let c3 = VrConfig { ipd_mm: 64, depth_scale: 3.0, ..def };
        assert!((c1.half_ipd_meters() - 0.032).abs() < 1e-5);
        assert!((c2.half_ipd_meters() - 0.064).abs() < 1e-5);
        assert!((c3.half_ipd_meters() - 0.096).abs() < 1e-5);

        // 4. Native First-Person: horizontal convergence shift grows monotonically with depth_scale
        //    and shifts Left eye crop left (-shift) and Right eye crop right (+shift) within bounds.
        let conv_1x = compute_stereo_convergence_px(1040, 440, 64, 1.0);
        let conv_2x = compute_stereo_convergence_px(1040, 440, 64, 2.0);
        let conv_3x = compute_stereo_convergence_px(1040, 440, 64, 3.0);
        assert!(conv_1x > 0 && conv_2x > conv_1x && conv_3x > conv_2x);

        let (reg_l, sub_l) =
            compute_vr_copy_and_subimage_for_eye(1920, 1080, 2496, 2592, 0, conv_2x).unwrap();
        let (reg_r, sub_r) =
            compute_vr_copy_and_subimage_for_eye(1920, 1080, 2496, 2592, 1, conv_2x).unwrap();
        assert_eq!(reg_r.src_box.left - reg_l.src_box.left, conv_2x * 2);
        assert!(reg_r.src_box.right <= 1920);
        assert_eq!(sub_l, sub_r);

        // 5. OpenXR stereo view pose baseline scales symmetrically around midpoint.
        let base_views = [
            XrPosef {
                orientation: XrQuaternionf::IDENTITY,
                position: XrVector3f { x: -0.032, y: 1.60, z: 0.0 },
            },
            XrPosef {
                orientation: XrQuaternionf::IDENTITY,
                position: XrVector3f { x: 0.032, y: 1.60, z: 0.0 },
            },
        ];
        let scaled_2x = scale_stereo_view_poses(base_views, 64, 2.0);
        assert!((scaled_2x[0].position.x + 0.064).abs() < 1e-5);
        assert!((scaled_2x[1].position.x - 0.064).abs() < 1e-5);
        assert!((scaled_2x[0].position.y - 1.60).abs() < 1e-5);
    }

    #[test]
    fn aer_frame_tracker_preserves_per_eye_render_poses_for_openxr_atw() {
        use crate::openxr::{XrFovf, XrPosef, XrQuaternionf, XrVector3f};
        use crate::vr_d3d12::{AerFrameTracker, AntiBlurRenderMode, EyeRenderPlan};

        let make_pose = |x: f32, yaw_deg: f32| -> XrPosef {
            let half = (yaw_deg * 0.5).to_radians();
            XrPosef {
                orientation: XrQuaternionf {
                    x: 0.0,
                    y: half.sin(),
                    z: 0.0,
                    w: half.cos(),
                },
                position: XrVector3f { x, y: 1.6, z: 0.0 },
            }
        };
        let fov = XrFovf {
            angle_left: -0.8,
            angle_right: 0.8,
            angle_up: 0.8,
            angle_down: -0.8,
        };

        // 1. AER + Per-Eye ATW: initial frame populates both eyes, then alternates [0] and [1],
        //    updating ONLY the rendered eye's pose while preserving the other eye's pose!
        let mut tr = AerFrameTracker::new();
        assert!(!tr.ready_for_submission());
        assert_eq!(tr.plan_eyes(AntiBlurRenderMode::AerPerEyeAtw), EyeRenderPlan::Both);
        let p0_l = make_pose(-0.032, 0.0);
        let p0_r = make_pose(0.032, 0.0);
        tr.record_eye_rendered(0, p0_l, fov);
        tr.record_eye_rendered(1, p0_r, fov);
        assert!(tr.ready_for_submission());

        // Frame 1: Right eye renders at yaw +5 deg; Left eye MUST keep yaw 0 deg for ATW!
        assert_eq!(
            tr.plan_eyes(AntiBlurRenderMode::AerPerEyeAtw),
            EyeRenderPlan::Single(1)
        );
        let p1_r = make_pose(0.032, 5.0);
        tr.record_eye_rendered(1, p1_r, fov);
        assert_eq!(tr.last_rendered_pose[0], p0_l);
        assert_eq!(tr.last_rendered_pose[1], p1_r);

        // Frame 2: Left eye renders at yaw +10 deg; Right eye MUST keep yaw +5 deg for ATW!
        assert_eq!(
            tr.plan_eyes(AntiBlurRenderMode::AerPerEyeAtw),
            EyeRenderPlan::Single(0)
        );
        let p2_l = make_pose(-0.032, 10.0);
        tr.record_eye_rendered(0, p2_l, fov);
        assert_eq!(tr.last_rendered_pose[0], p2_l);
        assert_eq!(tr.last_rendered_pose[1], p1_r);

        // 2. Half-Rate Lockstep: alternates Both <-> ReprojectOnly so L/R are always time-locked.
        let mut lock = AerFrameTracker::new();
        assert_eq!(
            lock.plan_eyes(AntiBlurRenderMode::HalfRateLockstep),
            EyeRenderPlan::Both
        );
        lock.record_eye_rendered(0, p0_l, fov);
        lock.record_eye_rendered(1, p0_r, fov);
        assert_eq!(
            lock.plan_eyes(AntiBlurRenderMode::HalfRateLockstep),
            EyeRenderPlan::ReprojectOnly
        );
        assert_eq!(
            lock.plan_eyes(AntiBlurRenderMode::HalfRateLockstep),
            EyeRenderPlan::Both
        );

        // 3. Mono Crisp always renders both eyes every frame.
        assert_eq!(
            lock.plan_eyes(AntiBlurRenderMode::MonoCrisp),
            EyeRenderPlan::Both
        );
        assert_eq!(
            lock.plan_eyes(AntiBlurRenderMode::MonoCrisp),
            EyeRenderPlan::Both
        );

        // 4. AntiBlurMode cycles and parses round-trip.
        let mut m = AntiBlurMode::default();
        assert_eq!(m, AntiBlurMode::AerPerEyeAtw);
        assert_eq!(AntiBlurMode::parse(m.as_str()), Some(AntiBlurMode::AerPerEyeAtw));
        m = m.next();
        assert_eq!(m, AntiBlurMode::HalfRateLockstep);
        assert_eq!(AntiBlurMode::parse(m.as_str()), Some(AntiBlurMode::HalfRateLockstep));
        m = m.next();
        assert_eq!(m, AntiBlurMode::MonoCrisp);
        assert_eq!(AntiBlurMode::parse(m.as_str()), Some(AntiBlurMode::MonoCrisp));
        assert_eq!(m.next(), AntiBlurMode::AerPerEyeAtw);
    }

    #[test]
    fn native_fp_controller_direct_toggle_and_clean_restore() {
        // 1. Starting in third-person: auto-enable switches once and remembers to restore on exit.
        let mut ctrl = NativeFpController::default();
        assert!(!ctrl.switched_from_third_person());
        assert!(ctrl.step_auto_enable(false));
        assert!(ctrl.switched_from_third_person());
        // Already applied in this session -> does not fight player if they later exit FP.
        assert!(!ctrl.step_auto_enable(true));
        assert!(!ctrl.step_auto_enable(false));
        // On VR disable while still in FP -> restores third-person ONCE and resets.
        assert!(ctrl.take_restore_needed(true));
        assert!(!ctrl.switched_from_third_person());
        assert!(!ctrl.take_restore_needed(true));

        // 2. Starting already in Native FP: auto-enable is a no-op and exit does NOT force 3rd-person.
        let mut already_fp = NativeFpController::default();
        assert!(!already_fp.step_auto_enable(true));
        assert!(!already_fp.switched_from_third_person());
        assert!(!already_fp.take_restore_needed(true));

        // 3. Manual "Switch to Native First-Person Now" enables immediately when in 3rd-person
        //    and returns false when already in Native FP.
        let mut manual = NativeFpController::default();
        assert!(manual.trigger_manual_enable(false));
        assert!(manual.switched_from_third_person());
        assert!(!manual.trigger_manual_enable(true));
        // If user already left FP before VR turns off, restore is not needed.
        assert!(!manual.take_restore_needed(false));
        assert!(!manual.switched_from_third_person());

        // 4. Reset clears session state so re-enabling VR auto-applies again.
        assert!(manual.step_auto_enable(false));
        manual.reset();
        assert!(!manual.switched_from_third_person());
        assert!(manual.step_auto_enable(false));
    }

    #[test]
    fn native_fp_fov_defaults_clamping_and_override_gating() {
        // Default Native FP FOV is 108.0 (within 85.0..=125.0).
        let def = VrConfig::default();
        assert_eq!(def.native_fp_fov, 108.0);
        assert_eq!(DEFAULT_NATIVE_FP_FOV, 108.0);
        assert_eq!(MIN_NATIVE_FP_FOV, 85.0);
        assert_eq!(MAX_NATIVE_FP_FOV, 125.0);

        // Clamping covers below-min, above-max, exact bounds, and non-finite inputs.
        assert_eq!(clamp_native_fp_fov(60.0), 85.0);
        assert_eq!(clamp_native_fp_fov(85.0), 85.0);
        assert_eq!(clamp_native_fp_fov(108.0), 108.0);
        assert_eq!(clamp_native_fp_fov(125.0), 125.0);
        assert_eq!(clamp_native_fp_fov(150.0), 125.0);
        assert_eq!(clamp_native_fp_fov(f32::NAN), 108.0);
        assert_eq!(clamp_native_fp_fov(f32::INFINITY), 108.0);
        assert_eq!(clamp_native_fp_fov(f32::NEG_INFINITY), 108.0);

        // VrConfig::clamped() enforces 85..=125 on native_fp_fov.
        assert_eq!(VrConfig { native_fp_fov: 40.0, ..def }.clamped().native_fp_fov, 85.0);
        assert_eq!(VrConfig { native_fp_fov: 180.0, ..def }.clamped().native_fp_fov, 125.0);
        assert_eq!(VrConfig { native_fp_fov: f32::NAN, ..def }.clamped().native_fp_fov, 108.0);

        // compute_fov_override activates ONLY when VR enabled + NativeFirstPerson + FP active + not paused.
        assert_eq!(compute_fov_override(true, true, true, false, 110.0), (true, 110.0));
        assert_eq!(compute_fov_override(true, true, true, false, 200.0), (true, 125.0));
        assert_eq!(compute_fov_override(false, true, true, false, 110.0), (false, 110.0));
        assert_eq!(compute_fov_override(true, false, true, false, 110.0), (false, 110.0));
        assert_eq!(compute_fov_override(true, true, false, false, 110.0), (false, 110.0));
        assert_eq!(compute_fov_override(true, true, true, true, 110.0), (false, 110.0));

        // Verify VR Native FP FOV submenu exists and has +1/-1/+2/-2 + all presets including 108°.
        let menu = VrMenu {
            shared: Rc::new(RefCell::new(VrState::default())),
        };
        let main = menu.main_page(0);
        assert_eq!(main.rows.len(), 34);

        // HUD Inset: 75% by default, cycles Game -> 90 -> 80 -> 75 -> 70 -> Game, store round trip.
        assert_eq!(def.hud_inset, HudInset(Some(0.75)));
        let mut h = HudInset(None);
        let mut seen = Vec::new();
        for _ in 0..5 {
            h = h.next();
            seen.push(h.label());
            assert_eq!(HudInset::parse(&h.as_str()), Some(h));
        }
        assert_eq!(seen, ["90%", "80%", "75%", "70%", "Game"]);
        assert_eq!(HudInset::parse("65"), None);

        // HUD Distance: 1.5 m by default (unchanged), cycles 1.5 -> 2.5 -> 4.0 -> 1.0 -> 1.5.
        assert_eq!(def.hud_distance, HudDistance(1.5));
        let mut d = def.hud_distance;
        let mut seen = Vec::new();
        for _ in 0..4 {
            d = d.next();
            seen.push(d.label());
            assert_eq!(HudDistance::parse(&d.as_str()), Some(d));
        }
        assert_eq!(seen, ["2.5 m", "4.0 m", "1.0 m", "1.5 m"]);
        assert_eq!(HudDistance::parse("3.0"), None);

        // Comfort Screen: Off by default (unchanged picture), cycles Off -> 90 -> 80 -> 70 -> Off.
        assert_eq!(def.comfort_screen, ComfortScreen(None));
        assert_eq!(def.comfort_screen.scale(), 1.0);
        let mut c = def.comfort_screen;
        let mut seen = Vec::new();
        for _ in 0..4 {
            c = c.next();
            seen.push(c.label());
            assert_eq!(ComfortScreen::parse(&c.as_str()), Some(c));
        }
        assert_eq!(seen, ["90%", "80%", "70%", "Off"]);
        assert_eq!(ComfortScreen::parse("50"), None);

        // HUD Placement: three choices, each round-trips.
        let mut pl = HudPlacement::FollowHead;
        for _ in 0..3 {
            pl = pl.next();
            assert_eq!(HudPlacement::parse(pl.as_str()), Some(pl));
        }
        assert_eq!(pl, HudPlacement::FollowHead);

        // Invert Pitch / Invert Yaw default OFF and flip only their own axis.
        assert!(!def.invert_pitch && !def.invert_yaw);
        let mut hp = HeadPose::default();
        hp.rotation.pitch = 0.2;
        hp.rotation.yaw = 0.3;
        let p = apply_look_invert(hp, true, false);
        assert!((p.rotation.pitch + 0.2).abs() < 1e-6 && (p.rotation.yaw - 0.3).abs() < 1e-6);
        let y = apply_look_invert(hp, false, true);
        assert!((y.rotation.pitch - 0.2).abs() < 1e-6 && (y.rotation.yaw + 0.3).abs() < 1e-6);
        assert!(NATIVE_FP_FOV_PRESETS.contains(&108.0));
        let fp_fov_page = menu.native_fp_fov_page();
        assert_eq!(fp_fov_page.id, PAGE_NATIVE_FP_FOV);
        assert_eq!(fp_fov_page.rows.len(), NATIVE_FP_FOV_PRESETS.len() + 4);
    }

    fn sym_fov(h_deg: f32, v_deg: f32) -> crate::openxr::XrFovf {
        let (h, v) = ((h_deg * 0.5).to_radians(), (v_deg * 0.5).to_radians());
        crate::openxr::XrFovf { angle_left: -h, angle_right: h, angle_up: v, angle_down: -v }
    }

    #[test]
    fn comfort_screen_fits_whole_picture_in_part_of_the_view() {
        use crate::vr_d3d12::{common_half_tangents, comfort_screen_fov, true_size_fov};
        let ap = |a: f32, b: f32| (a - b).abs() < 1e-4;
        // Canted, asymmetric eyes: the shared view is the smaller side of each eye.
        let l = crate::openxr::XrFovf {
            angle_left: -50f32.to_radians(),
            angle_right: 40f32.to_radians(),
            angle_up: 44f32.to_radians(),
            angle_down: -48f32.to_radians(),
        };
        let r = crate::openxr::XrFovf {
            angle_left: -40f32.to_radians(),
            angle_right: 50f32.to_radians(),
            angle_up: 42f32.to_radians(),
            angle_down: -46f32.to_radians(),
        };
        let (hw, hh) = common_half_tangents(&[l, r]).unwrap();
        assert!(ap(hw, 40f32.to_radians().tan()));
        assert!(ap(hh, 42f32.to_radians().tan()));
        assert!(common_half_tangents(&[]).is_none());
        assert!(common_half_tangents(&[sym_fov(0.0, 90.0)]).is_none());

        // 16:9 picture in a 90x90 view at 80%: width-limited, tangent width 0.8, aspect kept,
        // centred (symmetric), so both eyes get the same angles.
        let view = common_half_tangents(&[sym_fov(90.0, 90.0)]).unwrap();
        let f = comfort_screen_fov(view, 0.8, 1920, 1080, None).unwrap();
        assert!(ap(f.angle_right.tan(), 0.8));
        assert!(ap(f.angle_up.tan(), 0.8 * 1080.0 / 1920.0));
        assert!(ap(f.angle_left, -f.angle_right) && ap(f.angle_down, -f.angle_up));
        // The picture's corner (where the HUD is) is now inside 80% of the view on both axes.
        assert!(f.angle_right.tan() <= 0.8 * view.0 + 1e-5 && f.angle_up.tan() <= 0.8 * view.1 + 1e-5);
        // A tall picture is height-limited.
        let t = comfort_screen_fov(view, 0.7, 1000, 2000, None).unwrap();
        assert!(ap(t.angle_up.tan(), 0.7) && ap(t.angle_right.tan(), 0.35));
        // Smaller scale = smaller picture; scale is clamped to 50%..100%.
        let f9 = comfort_screen_fov(view, 0.9, 1920, 1080, None).unwrap();
        let f7 = comfort_screen_fov(view, 0.7, 1920, 1080, None).unwrap();
        assert!(f7.angle_right < f.angle_right && f.angle_right < f9.angle_right);
        let tiny = comfort_screen_fov(view, 0.1, 1920, 1080, None).unwrap();
        assert!(ap(tiny.angle_right.tan(), 0.5));

        // True Size wider than the comfort screen (59° vfov, 16:9 = ~94° wide): shrunk.
        let ts = true_size_fov(59.0, 1080, 1832, 1080).unwrap();
        let c = comfort_screen_fov(view, 0.8, 1832, 1080, Some(ts)).unwrap();
        assert!(c.angle_right < ts.angle_right);
        // True Size already smaller (narrow game FOV): never enlarged.
        let narrow = true_size_fov(35.0, 1080, 1832, 1080).unwrap();
        let c2 = comfort_screen_fov(view, 0.9, 1832, 1080, Some(narrow)).unwrap();
        assert_eq!(c2, narrow);

        // Bad input.
        assert!(comfort_screen_fov(view, 0.8, 0, 1080, None).is_none());
        assert!(comfort_screen_fov((0.0, 1.0), 0.8, 1920, 1080, None).is_none());
        assert!(comfort_screen_fov((f32::NAN, 1.0), 0.8, 1920, 1080, None).is_none());
    }

    #[test]
    fn hud_distance_keeps_the_angle_and_follow_slowly_converges() {
        use crate::openxr::XrQuaternionf;
        use crate::vr_d3d12::{clamp_hud_distance, hud_follow_step, hud_layer_quad_size, HUD_DISTANCE_M};
        let ap = |a: f32, b: f32, e: f32| (a - b).abs() <= e;
        // Same angular width at every distance: width / (2 d) == tan(hfov / 2).
        for d in [1.0f32, 1.5, 2.5, 4.0] {
            let (w, h) = hud_layer_quad_size(55.0, d, 3840, 2160);
            assert!(ap(w / (2.0 * d), 27.5f32.to_radians().tan(), 1e-5));
            assert!(ap(w / h, 3840.0 / 2160.0, 1e-4));
        }
        let (w1, _) = hud_layer_quad_size(55.0, 1.0, 3840, 2160);
        let (w4, _) = hud_layer_quad_size(55.0, 4.0, 3840, 2160);
        assert!(ap(w4, 4.0 * w1, 1e-4));
        assert_eq!(clamp_hud_distance(f32::NAN), HUD_DISTANCE_M);
        assert_eq!(clamp_hud_distance(100.0), 6.0);
        assert_eq!(clamp_hud_distance(0.1), 0.75);

        // Follow Slowly: a 60° yaw turn is followed, smoothly, and reached.
        let yaw = |deg: f32| {
            let h = (deg * 0.5).to_radians();
            XrQuaternionf { x: 0.0, y: h.sin(), z: 0.0, w: h.cos() }
        };
        let target = yaw(60.0);
        let mut q = yaw(0.0);
        let angle = |q: XrQuaternionf| 2.0 * q.y.atan2(q.w).to_degrees();
        let first = hud_follow_step(q, target, 0.12);
        assert!(angle(first) > 0.0 && angle(first) < 15.0);
        for _ in 0..60 {
            let next = hud_follow_step(q, target, 0.12);
            assert!(angle(next) >= angle(q) - 1e-3);
            q = next;
        }
        assert!(ap(angle(q), 60.0, 0.5));
        let n = (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w).sqrt();
        assert!(ap(n, 1.0, 1e-5));
        // Short arc: the same rotation with a flipped sign is not a 360° detour.
        let neg = XrQuaternionf { x: -target.x, y: -target.y, z: -target.z, w: -target.w };
        let s = hud_follow_step(target, neg, 0.5);
        assert!(ap((s.y * target.y + s.w * target.w).abs(), 1.0, 1e-5));
        // Alpha 1 jumps; NaN alpha jumps.
        assert_eq!(hud_follow_step(yaw(0.0), target, 1.0), target);
        assert_eq!(hud_follow_step(yaw(0.0), target, f32::NAN), target);
    }

    #[test]
    fn quest3_eye_swapchain_dims_and_aspect_clamping() {
        use crate::vr_d3d12::{
            compute_eye_swapchain_dims, compute_vr_copy_and_subimage_for_aspect,
            compute_vr_copy_and_subimage_for_eye,
        };
        // Quest 3 VDXR Godlike (3072x3216) with 1080p backbuffer: clamps to 1920x1080 (4.7x less VRAM).
        assert_eq!(compute_eye_swapchain_dims(3072, 3216, 1920, 1080), (1920, 1080));
        // Quest 3 Ultra (2688x2784) with 1440p backbuffer: clamps to 2560x1440.
        assert_eq!(compute_eye_swapchain_dims(2688, 2784, 2560, 1440), (2560, 1440));
        // Unknown backbuffer falls back to recommended dims (even-aligned).
        assert_eq!(compute_eye_swapchain_dims(2688, 2784, 0, 0), (2688, 2784));
        // Smaller recommended dims are preserved.
        assert_eq!(compute_eye_swapchain_dims(1440, 1584, 2560, 1440), (1440, 1440));

        // Fill Headset aspect ratio preserved even when swapchain is clamped to 1920x1080!
        let (reg_clamped, rect_clamped) =
            compute_vr_copy_and_subimage_for_aspect(1920, 1080, 1920, 1080, 3072, 3216, 0, 0)
                .unwrap();
        let (reg_full, rect_full) =
            compute_vr_copy_and_subimage_for_eye(1920, 1080, 3072, 3216, 0, 0).unwrap();
        assert_eq!(reg_clamped.src_box, reg_full.src_box);
        assert_eq!(rect_clamped.extent, rect_full.extent);
    }

    #[test]
    fn quest3_typeless_formats_and_quaternion_validation() {
        use crate::openxr::{build_meta_link_fallback_candidates, XrQuaternionf};
        use crate::vr_d3d12::{
            formats_copy_compatible, is_valid_xr_quaternion, select_xr_swapchain_format,
            DXGI_FORMAT_B8G8R8A8_TYPELESS, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            DXGI_FORMAT_R10G10B10A2_TYPELESS, DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        };
        assert!(formats_copy_compatible(
            DXGI_FORMAT_R8G8B8A8_TYPELESS,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        ));
        assert!(formats_copy_compatible(
            DXGI_FORMAT_B8G8R8A8_TYPELESS,
            DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        ));
        assert!(formats_copy_compatible(
            DXGI_FORMAT_R10G10B10A2_TYPELESS,
            DXGI_FORMAT_R10G10B10A2_UNORM
        ));
        assert!(!formats_copy_compatible(
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        ));
        assert_eq!(
            select_xr_swapchain_format(
                DXGI_FORMAT_R8G8B8A8_TYPELESS,
                &[DXGI_FORMAT_R8G8B8A8_UNORM_SRGB as i64]
            ),
            Some(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB as i64)
        );
        assert!(is_valid_xr_quaternion(XrQuaternionf::IDENTITY));
        assert!(!is_valid_xr_quaternion(XrQuaternionf { x: 0.0, y: 0.0, z: 0.0, w: 0.0 }));
        assert!(!is_valid_xr_quaternion(XrQuaternionf { x: f32::NAN, y: 0.0, z: 0.0, w: 1.0 }));

        let meta = build_meta_link_fallback_candidates(Some(r"C:\Program Files"), None);
        assert!(meta
            .iter()
            .any(|(_, p)| p.ends_with(r"Oculus\Support\oculus-runtime\oculus_openxr_64.json")));
    }
}
