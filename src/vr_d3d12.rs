//! Native full-headset D3D12 + OpenXR VR rendering pipeline (`XR_KHR_D3D12_enable`).
//!
//! Hooks DXGI `IDXGISwapChain::Present` (slot 8), `IDXGISwapChain1::Present1` (slot 22), and
//! `ID3D12CommandQueue::ExecuteCommandLists` (slot 10) via atomic COM vtable patching (zero
//! static Windows imports — all Win32 / D3D12 / DXGI / OpenXR symbols resolved via PEB).
//!
//! Per-frame pipeline inside GTA VI's live `Present`:
//! 1. Captures GTA VI's live `ID3D12Device` + DIRECT `ID3D12CommandQueue`.
//! 2. Initializes an OpenXR session with `XR_KHR_D3D12_enable` (`XrGraphicsBindingD3D12KHR`),
//!    calling `xrGetD3D12GraphicsRequirementsKHR` first per OpenXR spec.
//! 3. Creates left & right eye `XrSwapchain`s and enumerates their `XrSwapchainImageD3D12KHR`
//!    `ID3D12Resource*` textures.
//! 4. Each frame: `xrPollEvent` -> `xrWaitFrame` -> `xrBeginFrame` -> `xrLocateViews` (publishes
//!    live 6DOF headset pose with `ORIENTATION_TRACKED_BIT` to the camera rig) -> GPU copy of
//!    GTA VI's rendered backbuffer into the acquired eye swapchain texture(s) -> `xrEndFrame`
//!    with `XrCompositionLayerProjection` (2 stereo eye views with exact headset FOV & pose).

use alloc::format;
use alloc::string::String;

use crate::opentrack::RawPose;
use crate::openxr::{
    xr_session_state_name, XrExtent2Df, XrExtent2Di, XrFovf, XrOffset2Di, XrPosef, XrQuaternionf,
    XrRect2Di, XrVector3f,
};
use viper_rt::math::wrap_angle;

// --- Stage Milestone Bitmask -----------------------------------------------------------------------

pub const STAGE_D3D12_HOOK_OK: u32 = 1 << 0;
pub const STAGE_DEVICE_CAPTURED: u32 = 1 << 1;
pub const STAGE_QUEUE_CAPTURED: u32 = 1 << 2;
pub const STAGE_XR_D3D12_SESSION_OK: u32 = 1 << 3;
pub const STAGE_SWAPCHAIN_OK: u32 = 1 << 4;
pub const STAGE_XR_SESSION_RUNNING: u32 = 1 << 5;

// --- DXGI Format Constants -------------------------------------------------------------------------

pub const DXGI_FORMAT_R16G16B16A16_TYPELESS: u32 = 9;
pub const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
pub const DXGI_FORMAT_R10G10B10A2_TYPELESS: u32 = 23;
pub const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
pub const DXGI_FORMAT_R8G8B8A8_TYPELESS: u32 = 27;
pub const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
pub const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
pub const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
pub const DXGI_FORMAT_B8G8R8A8_TYPELESS: u32 = 90;
pub const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;

// --- D3D12 / DXGI ABI Structs (Windows x64) --------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DxgiSampleDesc {
    pub count: u32,
    pub quality: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DxgiSwapChainDesc1 {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub stereo: i32,
    pub sample_desc: DxgiSampleDesc,
    pub buffer_usage: u32,
    pub buffer_count: u32,
    pub scaling: u32,
    pub swap_effect: u32,
    pub alpha_mode: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12CommandQueueDesc {
    pub type_: i32,
    pub priority: i32,
    pub flags: u32,
    pub node_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12ResourceDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub layout: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12ResourceTransitionBarrier {
    pub resource: *mut core::ffi::c_void,
    pub subresource: u32,
    pub state_before: u32,
    pub state_after: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12ResourceBarrier {
    pub type_: u32,
    pub flags: u32,
    pub transition: D3D12ResourceTransitionBarrier,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12TextureCopyLocation {
    pub resource: *mut core::ffi::c_void,
    pub type_: u32,
    /// Padding to align the C++ union (`D3D12_PLACED_SUBRESOURCE_FOOTPRINT` contains `UINT64`) to offset 16.
    pub _pad0: u32,
    pub subresource_index: u32,
    pub _union_pad: [u32; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

/// Win32 `INPUT_MOUSE` type constant.
pub const WIN32_INPUT_MOUSE: u32 = 0;
/// Win32 `INPUT_KEYBOARD` type constant.
pub const WIN32_INPUT_KEYBOARD: u32 = 1;
/// Win32 `MOUSEEVENTF_MOVE` relative mouse movement flag.
pub const WIN32_MOUSEEVENTF_MOVE: u32 = 0x0001;
/// Win32 `KEYEVENTF_KEYUP` flag.
pub const WIN32_KEYEVENTF_KEYUP: u32 = 0x0002;
/// Win32 `KEYEVENTF_SCANCODE` flag.
pub const WIN32_KEYEVENTF_SCANCODE: u32 = 0x0008;
/// Virtual-key code for `Tab` (VIctory/Darner/LARP default keyboard fallback for `PAD_VIEW` / `INPUT_NEXT_CAMERA`).
pub const VK_TAB: u16 = 0x09;
/// Hardware scan code for `Tab`.
pub const SCANCODE_TAB: u16 = 0x0F;
/// Virtual-key code for `M` (`viper_kbm` default `camera_switch` -> `PAD_VIEW` / `INPUT_NEXT_CAMERA`).
pub const VK_M: u16 = 0x4D;
/// Hardware scan code for `M`.
pub const SCANCODE_M: u16 = 0x32;
/// Virtual-key code for `V`.
pub const VK_V: u16 = 0x56;
/// Hardware scan code for `V`.
pub const SCANCODE_V: u16 = 0x2F;

/// Win32 `MOUSEINPUT` (32 bytes on Windows x64).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MouseInput {
    pub dx: i32,
    pub dy: i32,
    pub mouse_data: u32,
    pub dw_flags: u32,
    pub time: u32,
    pub _pad: u32,
    pub extra_info: usize,
}

/// Win32 `INPUT` union wrapper for `INPUT_MOUSE` (40 bytes on Windows x64).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Win32Input {
    pub type_: u32,
    pub _pad: u32,
    pub mi: MouseInput,
}

/// Win32 `KEYBDINPUT` (24 bytes + 8 bytes union tail padding to match 40-byte `INPUT` on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeybdInput {
    pub w_vk: u16,
    pub w_scan: u16,
    pub dw_flags: u32,
    pub time: u32,
    pub _pad: u32,
    pub extra_info: usize,
    pub _union_tail_pad: u64,
}

/// Win32 `INPUT` union wrapper for `INPUT_KEYBOARD` (40 bytes on Windows x64).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Win32KeyboardInput {
    pub type_: u32,
    pub _pad: u32,
    pub ki: KeybdInput,
}

/// Anti-blur / AER cadence mode used by the D3D12 OpenXR compositor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AntiBlurRenderMode {
    /// True 3D AER alternating eyes every frame with exact per-eye render-pose submission to ATW.
    #[default]
    AerPerEyeAtw = 0,
    /// Updates both eyes in lockstep on even frames and lets OpenXR ATW reproject on odd frames
    /// (zero inter-eye temporal phase lag).
    HalfRateLockstep = 1,
    /// Updates both eyes identically every frame with zero stereo shift (zero AER ghosting).
    MonoCrisp = 2,
}

impl AntiBlurRenderMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::HalfRateLockstep,
            2 => Self::MonoCrisp,
            _ => Self::AerPerEyeAtw,
        }
    }
}

/// Which eye swapchain(s) to acquire and copy on the current `Present` frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EyeRenderPlan {
    /// Skip D3D12 copy on this frame; resubmit last locked stereo pair for OpenXR ATW reprojection.
    ReprojectOnly,
    /// Copy backbuffer into a single eye (`0` = Left, `1` = Right).
    Single(usize),
    /// Copy backbuffer into both eyes `[0, 1]`.
    Both,
}

/// Tracks exact per-eye render-time poses and FOVs for OpenXR Asynchronous Timewarp (ATW).
///
/// In AER, frame `N` renders eye `E` at pose `P_N` while the other eye's swapchain still holds
/// frame `N-1` rendered at pose `P_{N-1}`. Storing `last_rendered_pose[0]` and
/// `last_rendered_pose[1]` independently lets OpenXR's compositor reproject the older eye cleanly
/// during fast head turns instead of smearing or ghosting.
#[derive(Clone, Copy, Debug)]
pub struct AerFrameTracker {
    pub last_rendered_pose: [XrPosef; 2],
    pub last_rendered_fov: [XrFovf; 2],
    pub eye_ready: [bool; 2],
    pub aer_eye_phase: bool,
    pub lockstep_odd_frame: bool,
}

impl Default for AerFrameTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl AerFrameTracker {
    pub fn new() -> Self {
        Self {
            last_rendered_pose: [XrPosef::IDENTITY; 2],
            last_rendered_fov: [XrFovf::default(); 2],
            eye_ready: [false; 2],
            aer_eye_phase: false,
            lockstep_odd_frame: false,
        }
    }

    /// Decides which eye(s) to render on this frame and advances the AER / lockstep phase.
    pub fn plan_eyes(&mut self, mode: AntiBlurRenderMode) -> EyeRenderPlan {
        let both_initialized = self.eye_ready[0] && self.eye_ready[1];
        match mode {
            AntiBlurRenderMode::MonoCrisp => {
                self.aer_eye_phase = false;
                self.lockstep_odd_frame = false;
                EyeRenderPlan::Both
            }
            AntiBlurRenderMode::HalfRateLockstep => {
                if !both_initialized {
                    self.lockstep_odd_frame = true;
                    EyeRenderPlan::Both
                } else if self.lockstep_odd_frame {
                    self.lockstep_odd_frame = false;
                    EyeRenderPlan::ReprojectOnly
                } else {
                    self.lockstep_odd_frame = true;
                    EyeRenderPlan::Both
                }
            }
            AntiBlurRenderMode::AerPerEyeAtw => {
                self.lockstep_odd_frame = false;
                let plan = if !both_initialized {
                    EyeRenderPlan::Both
                } else if self.aer_eye_phase {
                    EyeRenderPlan::Single(1)
                } else {
                    EyeRenderPlan::Single(0)
                };
                self.aer_eye_phase = !self.aer_eye_phase;
                plan
            }
        }
    }

    /// Records the exact OpenXR pose & FOV at the moment `eye_idx` was captured/copied.
    /// Leaves the other eye's `last_rendered_pose` untouched for OpenXR ATW.
    pub fn record_eye_rendered(&mut self, eye_idx: usize, pose: XrPosef, fov: XrFovf) {
        if eye_idx < 2 {
            self.last_rendered_pose[eye_idx] = pose;
            self.last_rendered_fov[eye_idx] = fov;
            self.eye_ready[eye_idx] = true;
        }
    }

    /// Returns `true` once both Left and Right eye swapchains have been populated at least once.
    pub fn ready_for_submission(&self) -> bool {
        self.eye_ready[0] && self.eye_ready[1]
    }
}

/// Calibrated mouse counts per radian of head rotation at 1.0x sensitivity.
pub const MOUSE_COUNTS_PER_RAD: f32 = 850.0;
/// Maximum mouse delta injected in a single frame (prevents sudden spins on recenter/tracking recovery).
pub const MAX_MOUSE_STEP: i32 = 200;
/// Tiny IMU micro-jitter deadzone (~0.003°) to prevent 1-pixel shimmer when holding head still
/// while preserving 0-frame 1:1 tracking latency on any real head motion.
pub const MICRO_JITTER_DEADZONE_RAD: f32 = 0.00005;

/// Computes wrapped incremental `(delta_yaw_rad, delta_pitch_rad)` between consecutive headset poses.
///
/// Correctly handles `±π` (`±180°`) yaw wrap-around via `wrap_angle` and rejects non-finite inputs.
pub fn compute_head_look_delta(
    prev_yaw: f32,
    prev_pitch: f32,
    curr_yaw: f32,
    curr_pitch: f32,
    sensitivity: f32,
) -> (f32, f32) {
    if !prev_yaw.is_finite()
        || !prev_pitch.is_finite()
        || !curr_yaw.is_finite()
        || !curr_pitch.is_finite()
        || !sensitivity.is_finite()
    {
        return (0.0, 0.0);
    }
    let sens = sensitivity.clamp(0.1, 4.0);
    let dyaw = wrap_angle(curr_yaw - prev_yaw) * sens;
    let dpitch = (curr_pitch - prev_pitch) * sens;
    (dyaw, dpitch)
}

/// Frame-locked incremental head-look tracker with sub-pixel remainder accumulation.
///
/// Converts consecutive 60–90 Hz headset `(yaw_rad, pitch_rad)` samples into smooth relative
/// mouse deltas `(dx, dy)` for GTA VI's native gameplay camera without stepping or deadzoning.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeadLookDeltaTracker {
    prev_yaw: Option<f32>,
    prev_pitch: Option<f32>,
    rem_x: f32,
    rem_y: f32,
}

impl HeadLookDeltaTracker {
    pub const fn new() -> Self {
        Self {
            prev_yaw: None,
            prev_pitch: None,
            rem_x: 0.0,
            rem_y: 0.0,
        }
    }

    /// Resets tracking reference so the next pose initializes cleanly with zero jump.
    pub fn reset(&mut self) {
        self.prev_yaw = None;
        self.prev_pitch = None;
        self.rem_x = 0.0;
        self.rem_y = 0.0;
    }

    /// Feeds the latest live headset `(yaw_rad, pitch_rad)` and returns integer mouse counts `(dx, dy)`.
    pub fn update(&mut self, yaw_rad: f32, pitch_rad: f32, sensitivity: f32) -> (i32, i32) {
        if !yaw_rad.is_finite() || !pitch_rad.is_finite() {
            return (0, 0);
        }
        let (Some(py), Some(pp)) = (self.prev_yaw, self.prev_pitch) else {
            self.prev_yaw = Some(yaw_rad);
            self.prev_pitch = Some(pitch_rad);
            self.rem_x = 0.0;
            self.rem_y = 0.0;
            return (0, 0);
        };
        let (mut dyaw, mut dpitch) = compute_head_look_delta(py, pp, yaw_rad, pitch_rad, sensitivity);
        self.prev_yaw = Some(yaw_rad);
        self.prev_pitch = Some(pitch_rad);

        if dyaw.abs() < MICRO_JITTER_DEADZONE_RAD {
            dyaw = 0.0;
        }
        if dpitch.abs() < MICRO_JITTER_DEADZONE_RAD {
            dpitch = 0.0;
        }

        // GTA yaw is CCW (+left, -right), so turning head RIGHT (-dyaw) maps to +dx (mouse right).
        // GTA pitch is +up / -down, so looking UP (+dpitch) maps to -dy (mouse up).
        let fx = -dyaw * MOUSE_COUNTS_PER_RAD + self.rem_x;
        let fy = -dpitch * MOUSE_COUNTS_PER_RAD + self.rem_y;

        let raw_dx = fx as i32;
        let raw_dy = fy as i32;
        let dx = raw_dx.clamp(-MAX_MOUSE_STEP, MAX_MOUSE_STEP);
        let dy = raw_dy.clamp(-MAX_MOUSE_STEP, MAX_MOUSE_STEP);

        self.rem_x = if dx == raw_dx { fx - (dx as f32) } else { 0.0 };
        self.rem_y = if dy == raw_dy { fy - (dy as f32) } else { 0.0 };

        (dx, dy)
    }
}

// --- Pure Geometry & Format Helpers (Unit-Tested on Host) ------------------------------------------

/// Clamped, centered copy region for `ID3D12GraphicsCommandList::CopyTextureRegion`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyRegion {
    pub src_box: D3D12Box,
    pub dst_x: u32,
    pub dst_y: u32,
}

/// Computes a safe, centered, bounds-clamped copy region between a source backbuffer
/// (`src_w × src_h`) and a destination OpenXR swapchain texture (`dst_w × dst_h`).
///
/// Guarantees:
/// - `src_box.right <= src_w` and `src_box.bottom <= src_h`
/// - `dst_x + (src_box.right - src_box.left) <= dst_w`
/// - `dst_y + (src_box.bottom - src_box.top) <= dst_h`
/// - Returns `None` if either dimension is zero.
pub fn compute_copy_region(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Option<CopyRegion> {
    let copy_w = src_w.min(dst_w);
    let copy_h = src_h.min(dst_h);
    if copy_w == 0 || copy_h == 0 {
        return None;
    }
    let src_left = (src_w - copy_w) / 2;
    let src_top = (src_h - copy_h) / 2;
    let dst_x = (dst_w - copy_w) / 2;
    let dst_y = (dst_h - copy_h) / 2;
    Some(CopyRegion {
        src_box: D3D12Box {
            left: src_left,
            top: src_top,
            front: 0,
            right: src_left + copy_w,
            bottom: src_top + copy_h,
            back: 1,
        },
        dst_x,
        dst_y,
    })
}

/// Computes the per-eye horizontal stereo convergence shift (in source pixels) for Native
/// First-Person VR mode from `ipd_mm` (`58..76`) and `depth_scale` (`0.5..3.0`).
///
/// Always clamped to `max_margin_px` (available horizontal headroom on each side of the center
/// crop) and to `copy_w / 24` (~4.1% per eye) so stereo convergence stays comfortable and never
/// exceeds backbuffer bounds.
pub fn compute_stereo_convergence_px(
    copy_w: u32,
    max_margin_px: u32,
    ipd_mm: u32,
    depth_scale: f32,
) -> u32 {
    if copy_w == 0 || max_margin_px == 0 || !depth_scale.is_finite() || depth_scale <= 0.0 {
        return 0;
    }
    let ipd_ratio = (ipd_mm.clamp(58, 76) as f32) / 64.0;
    let scale = depth_scale.clamp(0.5, 3.0);
    // ~0.6% of eye width per 1.0x at 64mm (~6px @ 1040w, ~12px @ 2.0x, ~19px @ 3.0x).
    let raw = (copy_w as f32) * 0.006 * ipd_ratio * scale;
    let px = (raw + 0.5) as u32;
    let comfort_cap = (copy_w / 24).max(1);
    px.min(max_margin_px).min(comfort_cap)
}

/// Scales the inter-eye stereo baseline of a pair of OpenXR eye poses around their midpoint
/// according to `ipd_mm` (`58..76`) and `depth_scale` (`0.5..3.0`).
pub fn scale_stereo_view_poses(
    views: [XrPosef; 2],
    ipd_mm: u32,
    depth_scale: f32,
) -> [XrPosef; 2] {
    if !depth_scale.is_finite() {
        return views;
    }
    let factor = ((ipd_mm.clamp(58, 76) as f32) / 64.0) * depth_scale.clamp(0.5, 3.0);
    let mid = XrVector3f {
        x: (views[0].position.x + views[1].position.x) * 0.5,
        y: (views[0].position.y + views[1].position.y) * 0.5,
        z: (views[0].position.z + views[1].position.z) * 0.5,
    };
    let mut out = views;
    for i in 0..2 {
        out[i].position = XrVector3f {
            x: mid.x + (views[i].position.x - mid.x) * factor,
            y: mid.y + (views[i].position.y - mid.y) * factor,
            z: mid.z + (views[i].position.z - mid.z) * factor,
        };
    }
    out
}

/// Computes an aspect-matched center-cropped copy region and the **exact matching**
/// `XrSwapchainSubImage.image_rect` so the VR headset displays 100% live game pixels across its
/// full FOV with **zero black borders** and **zero aspect distortion**.
///
/// Guarantees:
/// - `sub_rect.offset.x == region.dst_x as i32` and `sub_rect.offset.y == region.dst_y as i32`
/// - `sub_rect.extent.width == (region.src_box.right - region.src_box.left) as i32`
/// - `sub_rect.extent.height == (region.src_box.bottom - region.src_box.top) as i32`
/// - Every pixel inside `sub_rect` is written by `CopyTextureRegion` (no black margins!).
pub fn compute_vr_copy_and_subimage(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Option<(CopyRegion, XrRect2Di)> {
    compute_vr_copy_and_subimage_for_eye(src_w, src_h, dst_w, dst_h, 0, 0)
}

/// Computes VRAM-optimal OpenXR eye swapchain dimensions given the runtime's recommended
/// per-eye resolution (`rec_w × rec_h`) and the game's backbuffer resolution (`bb_w × bb_h`).
///
/// Because `CopyTextureRegion` performs a 1:1 pixel copy with zero upscaling, allocating an eye
/// swapchain larger than the game's backbuffer wastes VRAM on permanently unused black margin
/// pixels (e.g. Quest 3 VDXR Godlike 3072×3216 vs 1920×1080 backbuffer = 4.7× excess VRAM).
pub fn compute_eye_swapchain_dims(rec_w: u32, rec_h: u32, bb_w: u32, bb_h: u32) -> (u32, u32) {
    let base_w = if (64..=4096).contains(&rec_w) { rec_w } else { 1920 };
    let base_h = if (64..=4096).contains(&rec_h) { rec_h } else { 1080 };
    let mut w = if (64..=4096).contains(&bb_w) { base_w.min(bb_w) } else { base_w };
    let mut h = if (64..=4096).contains(&bb_h) { base_h.min(bb_h) } else { base_h };
    w = (w & !1).max(64);
    h = (h & !1).max(64);
    (w, h)
}

/// Returns `true` if `q` is a finite, non-zero OpenXR orientation quaternion (safe to submit in
/// `XrCompositionLayerProjectionView.pose` without triggering `XR_ERROR_POSE_INVALID`).
pub fn is_valid_xr_quaternion(q: XrQuaternionf) -> bool {
    if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() || !q.w.is_finite() {
        return false;
    }
    let len_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    len_sq.is_finite() && len_sq > 1e-6
}

/// Like [`compute_vr_copy_and_subimage`], with an optional horizontal stereo convergence shift
/// (`convergence_px > 0`): Left eye (`eye_idx == 0`) shifts the source crop left (`-shift`) and
/// Right eye (`eye_idx == 1`) shifts it right (`+shift`) within the available horizontal margin.
pub fn compute_vr_copy_and_subimage_for_eye(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    eye_idx: usize,
    convergence_px: u32,
) -> Option<(CopyRegion, XrRect2Di)> {
    compute_vr_copy_and_subimage_for_aspect(src_w, src_h, dst_w, dst_h, dst_w, dst_h, eye_idx, convergence_px)
}

/// Like [`compute_vr_copy_and_subimage_for_eye`], matching the target headset aspect ratio
/// (`aspect_w / aspect_h`) independently of the allocated swapchain dimensions (`dst_w × dst_h`).
/// This keeps Fill Headset framing identical when `dst_w × dst_h` is clamped to save VRAM.
#[allow(clippy::too_many_arguments)]
pub fn compute_vr_copy_and_subimage_for_aspect(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    aspect_w: u32,
    aspect_h: u32,
    eye_idx: usize,
    convergence_px: u32,
) -> Option<(CopyRegion, XrRect2Di)> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return None;
    }
    let aw = if aspect_w > 0 { aspect_w } else { dst_w };
    let ah = if aspect_h > 0 { aspect_h } else { dst_h };
    let max_w = src_w.min(dst_w);
    let max_h = src_h.min(dst_h);

    // Match the headset eye's aspect ratio (aw / ah) inside the source backbuffer
    // without exceeding either source or destination bounds.
    let (mut copy_w, mut copy_h) = if (max_w as u64) * (ah as u64) > (aw as u64) * (max_h as u64) {
        // Available region is wider than eye aspect (e.g. 16:9 into ~1:1 VR eye): crop horizontally.
        let h = max_h;
        let w = (((h as u64) * (aw as u64)) / (ah as u64)) as u32;
        (w.clamp(1, max_w), h)
    } else {
        // Available region is taller or equal aspect: crop vertically.
        let w = max_w;
        let h = (((w as u64) * (ah as u64)) / (aw as u64)) as u32;
        (w, h.clamp(1, max_h))
    };

    // Align to even pixel dimensions when possible for clean GPU texture copies.
    if copy_w >= 2 {
        copy_w &= !1;
    }
    if copy_h >= 2 {
        copy_h &= !1;
    }

    Some(centered_region(src_w, src_h, dst_w, dst_h, copy_w, copy_h, eye_idx, convergence_px))
}

/// Centers a `copy_w × copy_h` copy in both the source and the destination, shifting the source
/// window by the eye's convergence (`-shift` left eye, `+shift` right eye) within the margin.
#[allow(clippy::too_many_arguments)]
fn centered_region(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    copy_w: u32,
    copy_h: u32,
    eye_idx: usize,
    convergence_px: u32,
) -> (CopyRegion, XrRect2Di) {
    let center_left = (src_w - copy_w) / 2;
    let max_margin = center_left.min(src_w.saturating_sub(center_left + copy_w));
    let shift = convergence_px.min(max_margin);
    let src_left = if eye_idx == 0 {
        center_left.saturating_sub(shift)
    } else {
        (center_left + shift).min(src_w - copy_w)
    };
    let src_top = (src_h - copy_h) / 2;
    let dst_x = (dst_w - copy_w) / 2;
    let dst_y = (dst_h - copy_h) / 2;

    let region = CopyRegion {
        src_box: D3D12Box {
            left: src_left,
            top: src_top,
            front: 0,
            right: src_left + copy_w,
            bottom: src_top + copy_h,
            back: 1,
        },
        dst_x,
        dst_y,
    };
    let sub_rect = XrRect2Di {
        offset: XrOffset2Di {
            x: dst_x as i32,
            y: dst_y as i32,
        },
        extent: XrExtent2Di {
            width: copy_w as i32,
            height: copy_h as i32,
        },
    };
    (region, sub_rect)
}

/// Game vertical FOVs below this (degrees) are scope / zoom views: they keep filling the headset
/// instead of being shown at their (tiny) true angular size.
pub const TRUE_SIZE_MIN_GAME_VFOV: f32 = 30.0;

/// Copy region for **True Size** mode: as much of the backbuffer as fits in the eye image
/// (full height, full width when possible), centered, with the same per-eye convergence shift as
/// [`compute_vr_copy_and_subimage_for_eye`]. The layer FOV then comes from [`true_size_fov`], so
/// whatever part of the picture lies outside the headset's view is simply not visible.
pub fn compute_true_size_copy_and_subimage(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    eye_idx: usize,
    convergence_px: u32,
) -> Option<(CopyRegion, XrRect2Di)> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return None;
    }
    let mut copy_w = src_w.min(dst_w);
    let mut copy_h = src_h.min(dst_h);
    if copy_w >= 2 {
        copy_w &= !1;
    }
    if copy_h >= 2 {
        copy_h &= !1;
    }
    Some(centered_region(src_w, src_h, dst_w, dst_h, copy_w, copy_h, eye_idx, convergence_px))
}

/// The angles a copied region of the game picture really covers, from the game's vertical FOV.
///
/// `src_h` is the backbuffer height the game's vertical FOV spans; `copy_w × copy_h` the pixels
/// copied (centered). Pixels are square, so one pixel is `2·tan(vfov/2) / src_h` in tangent
/// space. Returns `None` for an unknown, implausible or zoomed-in (scope) FOV, so the caller
/// falls back to filling the headset view.
pub fn true_size_fov(game_vfov_deg: f32, src_h: u32, copy_w: u32, copy_h: u32) -> Option<XrFovf> {
    if !game_vfov_deg.is_finite()
        || game_vfov_deg < TRUE_SIZE_MIN_GAME_VFOV
        || game_vfov_deg > 170.0
        || src_h == 0
        || copy_w == 0
        || copy_h == 0
    {
        return None;
    }
    let tan_half_v = libm_tan(game_vfov_deg.to_radians() * 0.5);
    let per_px = 2.0 * tan_half_v / src_h as f32;
    let half_w = libm_atan(per_px * copy_w as f32 * 0.5);
    let half_h = libm_atan(per_px * copy_h as f32 * 0.5);
    Some(XrFovf {
        angle_left: -half_w,
        angle_right: half_w,
        angle_up: half_h,
        angle_down: -half_h,
    })
}

#[inline]
fn libm_tan(x: f32) -> f32 {
    libm::tanf(x)
}

#[inline]
fn libm_atan(x: f32) -> f32 {
    libm::atanf(x)
}

/// Flat-screen ("Screen View") sizes: the horizontal angle (degrees) the screen covers.
pub const SCREEN_SIZE_SMALL_DEG: f32 = 45.0;
pub const SCREEN_SIZE_MEDIUM_DEG: f32 = 60.0;
pub const SCREEN_SIZE_LARGE_DEG: f32 = 75.0;
/// Distance (metres) from the eyes to the flat screen.
pub const SCREEN_DISTANCE_M: f32 = 2.0;

/// Width and height (metres) of a flat screen at `distance_m` that covers `hfov_deg`
/// horizontally and keeps the game picture's aspect (`aspect = width / height`).
pub fn screen_quad_size(distance_m: f32, hfov_deg: f32, aspect: f32) -> (f32, f32) {
    let d = if distance_m.is_finite() && distance_m > 0.1 { distance_m } else { SCREEN_DISTANCE_M };
    let h = if hfov_deg.is_finite() { hfov_deg.clamp(20.0, 120.0) } else { SCREEN_SIZE_MEDIUM_DEG };
    let a = if aspect.is_finite() && aspect > 0.2 { aspect } else { 16.0 / 9.0 };
    let w = 2.0 * d * libm_tan(h.to_radians() * 0.5);
    (w, w / a)
}

/// Where to put the flat screen: `distance_m` straight ahead of `head` (OpenXR: `+Y` up, `-Z`
/// forward) at eye height, upright, turned only by the head's yaw so it never tilts or rolls,
/// facing the viewer.
pub fn screen_quad_pose(head: XrPosef, distance_m: f32) -> XrPosef {
    let q = head.orientation;
    // Forward = q * (0, 0, -1).
    let fx = -2.0 * (q.x * q.z + q.w * q.y);
    let fz = -(1.0 - 2.0 * (q.x * q.x + q.y * q.y));
    let len = libm::sqrtf(fx * fx + fz * fz);
    let (fx, fz) = if len.is_finite() && len > 1e-4 { (fx / len, fz / len) } else { (0.0, -1.0) };
    // Yaw about +Y that turns (0, 0, -1) into (fx, 0, fz).
    let yaw = libm::atan2f(-fx, -fz);
    let half = yaw * 0.5;
    let d = if distance_m.is_finite() && distance_m > 0.1 { distance_m } else { SCREEN_DISTANCE_M };
    XrPosef {
        orientation: XrQuaternionf {
            x: 0.0,
            y: libm::sinf(half),
            z: 0.0,
            w: libm::cosf(half),
        },
        position: XrVector3f {
            x: head.position.x + fx * d,
            y: head.position.y,
            z: head.position.z + fz * d,
        },
    }
}

/// HUD in View sizes: the horizontal angle (degrees) of the frame the HUD panels are laid out on.
pub const HUD_SIZE_SMALL_DEG: f32 = 45.0;
pub const HUD_SIZE_MEDIUM_DEG: f32 = 55.0;
pub const HUD_SIZE_LARGE_DEG: f32 = 65.0;
/// Distance (metres) from the eyes to the HUD panels.
pub const HUD_DISTANCE_M: f32 = 1.5;

/// `XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT`: blend the layer with its alpha. The HUD
/// plane is premultiplied, so `XR_COMPOSITION_LAYER_UNPREMULTIPLIED_ALPHA_BIT` stays off.
pub const XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT: u64 = 0x0000_0002;

/// HUD Distance range (metres). The HUD keeps its angular size (HUD Size) at every distance, so
/// only the depth the eyes converge on changes; the runtime draws each eye's view of the quad,
/// which gives the stereo disparity of that depth.
pub const HUD_DISTANCE_MIN_M: f32 = 0.75;
pub const HUD_DISTANCE_MAX_M: f32 = 6.0;

/// `distance_m` limited to the HUD Distance range (`HUD_DISTANCE_M` when not a number).
pub fn clamp_hud_distance(distance_m: f32) -> f32 {
    if distance_m.is_finite() {
        distance_m.clamp(HUD_DISTANCE_MIN_M, HUD_DISTANCE_MAX_M)
    } else {
        HUD_DISTANCE_M
    }
}

/// Size (m) of the HUD layer quad at `distance_m`: `hud_hfov_deg` wide (the HUD Size setting),
/// the HUD plane's aspect. The angle stays the same at any distance.
pub fn hud_layer_quad_size(hud_hfov_deg: f32, distance_m: f32, plane_w: u32, plane_h: u32) -> (f32, f32) {
    let h = if hud_hfov_deg.is_finite() { hud_hfov_deg.clamp(30.0, 90.0) } else { HUD_SIZE_MEDIUM_DEG };
    screen_quad_size(clamp_hud_distance(distance_m), h, plane_w as f32 / plane_h.max(1) as f32)
}

/// How much the Follow Slowly HUD turns toward the head each headset frame (`0..1`). At 72-90 Hz
/// this is a time constant of about 0.1 s: small head jitter is smoothed out, a real turn brings
/// the HUD along at once.
pub const HUD_FOLLOW_ALPHA: f32 = 0.12;

/// HUD Placement values for `set_hud_view`.
pub const HUD_PLACE_FOLLOW: u32 = 0;
pub const HUD_PLACE_FIXED: u32 = 1;
pub const HUD_PLACE_LAGGED: u32 = 2;

/// One Follow Slowly step: `prev` turned `alpha` of the way toward `target` (normalised lerp on
/// the short arc). Falls back to `target` on a degenerate input.
pub fn hud_follow_step(prev: XrQuaternionf, target: XrQuaternionf, alpha: f32) -> XrQuaternionf {
    let a = if alpha.is_finite() { alpha.clamp(0.0, 1.0) } else { 1.0 };
    let dot = prev.x * target.x + prev.y * target.y + prev.z * target.z + prev.w * target.w;
    let s = if dot < 0.0 { -1.0 } else { 1.0 };
    let x = prev.x * s * (1.0 - a) + target.x * a;
    let y = prev.y * s * (1.0 - a) + target.y * a;
    let z = prev.z * s * (1.0 - a) + target.z * a;
    let w = prev.w * s * (1.0 - a) + target.w * a;
    let len = libm::sqrtf(x * x + y * y + z * z + w * w);
    if !len.is_finite() || len < 1e-6 {
        return target;
    }
    XrQuaternionf { x: x / len, y: y / len, z: z / len, w: w / len }
}

/// Comfort Screen sizes (fraction of the headset view the whole game picture is fitted into;
/// `1.0` = off).
pub const COMFORT_SCREEN_MIN: f32 = 0.5;

/// The view both eyes share, as half-tangents straight ahead: `(horizontal, vertical)`. Each
/// eye's FOV may be asymmetric (canted displays), so this takes the smaller side of each eye and
/// the smaller of the two eyes, which keeps the picture centred and identical in both eyes (no
/// false disparity).
pub fn common_half_tangents(fovs: &[XrFovf]) -> Option<(f32, f32)> {
    let mut hw = f32::INFINITY;
    let mut hh = f32::INFINITY;
    for f in fovs {
        let w = libm_tan(-f.angle_left).min(libm_tan(f.angle_right));
        let h = libm_tan(f.angle_up).min(libm_tan(-f.angle_down));
        hw = hw.min(w);
        hh = hh.min(h);
    }
    if fovs.is_empty() || !hw.is_finite() || !hh.is_finite() || hw < 0.05 || hh < 0.05 {
        return None;
    }
    Some((hw, hh))
}

/// Comfort Screen: the layer FOV that shows the whole copied picture (`copy_w × copy_h`, its
/// aspect kept) inside `scale` of the shared headset view (`view_half_tan`, from
/// [`common_half_tangents`]), like a screen in front of you with black around it. Sizes are in
/// tangent space, so `scale` is a fraction of the visible width/height, not of the angle.
///
/// `current` is the FOV the picture already has (True Size): Comfort Screen only ever makes the
/// picture smaller, never larger than it was rendered. `None` on bad input.
pub fn comfort_screen_fov(
    view_half_tan: (f32, f32),
    scale: f32,
    copy_w: u32,
    copy_h: u32,
    current: Option<XrFovf>,
) -> Option<XrFovf> {
    let (vw, vh) = view_half_tan;
    if copy_w == 0 || copy_h == 0 || !(vw.is_finite() && vh.is_finite()) || vw <= 0.0 || vh <= 0.0 {
        return None;
    }
    let s = if scale.is_finite() { scale.clamp(COMFORT_SCREEN_MIN, 1.0) } else { 1.0 };
    let aspect = copy_w as f32 / copy_h as f32;
    let (bw, bh) = (vw * s, vh * s);
    let (w, h) = if bw / bh > aspect { (bh * aspect, bh) } else { (bw, bw / aspect) };
    if let Some(c) = current {
        let cw = libm_tan(-c.angle_left).max(libm_tan(c.angle_right));
        if cw.is_finite() && cw > 0.0 && cw <= w {
            return Some(c);
        }
    }
    let (aw, ah) = (libm_atan(w), libm_atan(h));
    Some(XrFovf { angle_left: -aw, angle_right: aw, angle_up: ah, angle_down: -ah })
}

/// What the HUD layer (the runtime's own HUD plane on its own layer) is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HudLayerStatus {
    /// Off, or VR is not running.
    Idle,
    /// Armed, no HUD plane yet.
    Looking,
    /// The eyes get the HUD-free scene and the HUD is its own layer.
    Active,
    /// No HUD plane on this runtime: the backbuffer path (HUD Panels) is used.
    NotFound,
}

/// A part of the game picture that holds HUD, as fractions of the picture (`0..1`, top-left
/// origin).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HudRegion {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

/// Where GTA VI draws its HUD: help text and tips on the left, the minimap and notifications
/// bottom left, money / weapon / wanted level top right, subtitles bottom centre. The weapon
/// wheel and prompts in the middle are already inside the headset view.
pub const HUD_REGIONS: [HudRegion; 4] = [
    // Help text and tips (left, upper half).
    HudRegion { left: 0.0, top: 0.0, right: 0.27, bottom: 0.45 },
    // Minimap and notifications (bottom left).
    HudRegion { left: 0.0, top: 0.58, right: 0.25, bottom: 1.0 },
    // Money, weapon, wanted level (top right).
    HudRegion { left: 0.75, top: 0.0, right: 1.0, bottom: 0.28 },
    // Subtitles (bottom centre).
    HudRegion { left: 0.25, top: 0.82, right: 0.75, bottom: 0.98 },
];

/// One HUD panel: the part of the copied game picture it shows, its centre relative to the
/// viewer (`+X` right, `+Y` up, `-Z` ahead) and its size in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HudPanel {
    pub image_rect: XrRect2Di,
    pub offset: XrVector3f,
    pub size: XrExtent2Df,
}

/// Lays the HUD regions of the copied game picture (`frame`, in swapchain pixels) out on a
/// virtual copy of the picture that covers `hfov_deg` horizontally at `distance_m`, so each part
/// of the HUD keeps its place in the layout but sits inside the comfortable view. The 3D scene
/// is unchanged; only these panels are drawn on top of it.
pub fn hud_panels(frame: XrRect2Di, hfov_deg: f32, distance_m: f32) -> Option<[HudPanel; 4]> {
    let fw = frame.extent.width;
    let fh = frame.extent.height;
    if fw < 16 || fh < 16 {
        return None;
    }
    let d = if distance_m.is_finite() && distance_m > 0.1 { distance_m } else { HUD_DISTANCE_M };
    let h = if hfov_deg.is_finite() { hfov_deg.clamp(30.0, 90.0) } else { HUD_SIZE_MEDIUM_DEG };
    let (vw, vh) = screen_quad_size(d, h, fw as f32 / fh as f32);
    let mut out = [HudPanel {
        image_rect: XrRect2Di::default(),
        offset: XrVector3f::default(),
        size: XrExtent2Df::default(),
    }; 4];
    for (panel, r) in out.iter_mut().zip(HUD_REGIONS.iter()) {
        let x0 = ((r.left.clamp(0.0, 1.0) * fw as f32) as i32).clamp(0, fw - 1);
        let y0 = ((r.top.clamp(0.0, 1.0) * fh as f32) as i32).clamp(0, fh - 1);
        let x1 = (libm::ceilf(r.right.clamp(0.0, 1.0) * fw as f32) as i32).clamp(x0 + 1, fw);
        let y1 = (libm::ceilf(r.bottom.clamp(0.0, 1.0) * fh as f32) as i32).clamp(y0 + 1, fh);
        // Place and size from the pixels actually shown, so the panel keeps their aspect.
        let u0 = x0 as f32 / fw as f32;
        let u1 = x1 as f32 / fw as f32;
        let v0 = y0 as f32 / fh as f32;
        let v1 = y1 as f32 / fh as f32;
        *panel = HudPanel {
            image_rect: XrRect2Di {
                offset: XrOffset2Di { x: frame.offset.x + x0, y: frame.offset.y + y0 },
                extent: XrExtent2Di { width: x1 - x0, height: y1 - y0 },
            },
            offset: XrVector3f {
                x: ((u0 + u1) * 0.5 - 0.5) * vw,
                y: (0.5 - (v0 + v1) * 0.5) * vh,
                z: -d,
            },
            size: XrExtent2Df { width: (u1 - u0) * vw, height: (v1 - v0) * vh },
        };
    }
    Some(out)
}

/// Pose of a HUD panel at `offset` in the frame of `base` (the head for Follow Head, the
/// anchored yaw-only pose for Fixed Ahead). The panel faces the same way as `base`.
pub fn hud_panel_pose(base: XrPosef, offset: XrVector3f) -> XrPosef {
    let q = base.orientation;
    // v' = v + 2w(u x v) + 2(u x (u x v)), u = (q.x, q.y, q.z).
    let (ux, uy, uz) = (q.x, q.y, q.z);
    let (vx, vy, vz) = (offset.x, offset.y, offset.z);
    let (cx, cy, cz) = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
    let (ccx, ccy, ccz) = (uy * cz - uz * cy, uz * cx - ux * cz, ux * cy - uy * cx);
    XrPosef {
        orientation: q,
        position: XrVector3f {
            x: base.position.x + vx + 2.0 * (q.w * cx + ccx),
            y: base.position.y + vy + 2.0 * (q.w * cy + ccy),
            z: base.position.z + vz + 2.0 * (q.w * cz + ccz),
        },
    }
}

/// The yaw-only anchor for Fixed Ahead HUD placement: at the head, turned only by its yaw.
pub fn hud_anchor_pose(head: XrPosef) -> XrPosef {
    let ahead = screen_quad_pose(head, 1.0);
    XrPosef { orientation: ahead.orientation, position: head.position }
}

/// Selects the best OpenXR D3D12 swapchain format from `supported` given GTA VI's backbuffer
/// `DXGI_FORMAT`.
///
/// Strongly prefers formats in the **same DXGI typeless family** as `backbuffer_fmt` so
/// `CopyTextureRegion` is always valid in D3D12 (preferring `_SRGB` when the backbuffer is
/// linear-typed flip-model UNORM so headset gamma matches the monitor).
pub fn select_xr_swapchain_format(backbuffer_fmt: u32, supported: &[i64]) -> Option<i64> {
    if supported.is_empty() {
        return None;
    }
    let family_prefs: &[i64] = match backbuffer_fmt {
        DXGI_FORMAT_R8G8B8A8_TYPELESS
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => &[
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB as i64,
            DXGI_FORMAT_R8G8B8A8_UNORM as i64,
        ],
        DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => &[
            DXGI_FORMAT_B8G8R8A8_UNORM_SRGB as i64,
            DXGI_FORMAT_B8G8R8A8_UNORM as i64,
        ],
        DXGI_FORMAT_R10G10B10A2_TYPELESS | DXGI_FORMAT_R10G10B10A2_UNORM => {
            &[DXGI_FORMAT_R10G10B10A2_UNORM as i64]
        }
        DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R16G16B16A16_FLOAT => {
            &[DXGI_FORMAT_R16G16B16A16_FLOAT as i64]
        }
        other => {
            let exact = other as i64;
            if supported.contains(&exact) {
                return Some(exact);
            }
            &[]
        }
    };
    for &pref in family_prefs {
        if supported.contains(&pref) {
            return Some(pref);
        }
    }
    const FALLBACK_ORDER: &[i64] = &[
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB as i64,
        DXGI_FORMAT_R8G8B8A8_UNORM as i64,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB as i64,
        DXGI_FORMAT_B8G8R8A8_UNORM as i64,
        DXGI_FORMAT_R10G10B10A2_UNORM as i64,
        DXGI_FORMAT_R16G16B16A16_FLOAT as i64,
    ];
    for &fb in FALLBACK_ORDER {
        if supported.contains(&fb) {
            return Some(fb);
        }
    }
    Some(supported[0])
}

/// Returns `true` if `src_fmt` and `dst_fmt` belong to the same D3D12 `CopyTextureRegion`
/// compatible format family.
pub fn formats_copy_compatible(src_fmt: u32, dst_fmt: u32) -> bool {
    if src_fmt == dst_fmt {
        return true;
    }
    let family = |f: u32| -> u8 {
        match f {
            DXGI_FORMAT_R8G8B8A8_TYPELESS
            | DXGI_FORMAT_R8G8B8A8_UNORM
            | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => 1,
            DXGI_FORMAT_B8G8R8A8_TYPELESS
            | DXGI_FORMAT_B8G8R8A8_UNORM
            | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => 2,
            DXGI_FORMAT_R10G10B10A2_TYPELESS | DXGI_FORMAT_R10G10B10A2_UNORM => 3,
            DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R16G16B16A16_FLOAT => 4,
            _ => 0,
        }
    };
    let sf = family(src_fmt);
    sf != 0 && sf == family(dst_fmt)
}

// --- Shared Telemetry & Pose Snapshot Types --------------------------------------------------------

/// Latest live 6DOF pose published by the Present thread from `xrLocateViews`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct NativePoseSample {
    pub seq: u64,
    pub pose: RawPose,
    pub flags: u64,
    pub tracked: bool,
    pub raw_quat: XrQuaternionf,
}

/// Live telemetry snapshot of the Native D3D12 OpenXR VR pipeline.
#[allow(dead_code)]
#[derive(Clone, Debug, Default)]
pub struct NativeVrSnapshot {
    pub stages: u32,
    pub frames_submitted: u64,
    pub fps_x10: u32,
    pub xr_state: i32,
    pub is_vdxr: bool,
    pub eye_width: u32,
    pub eye_height: u32,
    pub backbuffer_fmt: u32,
    pub xr_fmt: i64,
    pub runtime_name: String,
    pub last_error: Option<String>,
}

impl NativeVrSnapshot {
    pub fn has_stage(&self, bit: u32) -> bool {
        (self.stages & bit) != 0
    }

    pub fn fps_whole(&self) -> u32 {
        (self.fps_x10 + 5) / 10
    }

    /// Compact single-line diagnostic summary for `viper.log` and menu descriptions.
    pub fn diagnostic_summary(&self) -> String {
        let mut s = format!(
            "d3d12_hook_ok={} device_captured={} queue_captured={} xr_d3d12_session_ok={} swapchain_ok={} state={} frames_submitted={}",
            if self.has_stage(STAGE_D3D12_HOOK_OK) { 1 } else { 0 },
            if self.has_stage(STAGE_DEVICE_CAPTURED) { 1 } else { 0 },
            if self.has_stage(STAGE_QUEUE_CAPTURED) { 1 } else { 0 },
            if self.has_stage(STAGE_XR_D3D12_SESSION_OK) { 1 } else { 0 },
            if self.has_stage(STAGE_SWAPCHAIN_OK) { 1 } else { 0 },
            xr_session_state_name(self.xr_state),
            self.frames_submitted,
        );
        if self.fps_x10 > 0 {
            s.push_str(&format!(" fps={}.{}", self.fps_x10 / 10, self.fps_x10 % 10));
        }
        if self.eye_width > 0 && self.eye_height > 0 {
            s.push_str(&format!(" eye={}x{}", self.eye_width, self.eye_height));
        }
        if let Some(ref e) = self.last_error {
            s.push_str(&format!(" err={e}"));
        }
        s
    }
}

// --- Windows x64 Implementation --------------------------------------------------------------------

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod imp {
    use super::*;
    use alloc::boxed::Box;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::UnsafeCell;
    use core::ffi::c_void;
    use core::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering};

    use crate::openxr::win_xr::{
        copy_cstr, cstr_buf_to_string, get_xr_proc, load_get_instance_proc_addr, resolve_kernel,
        resolve_kernel_sym, to_wide_nul, PfnXrBeginSession, PfnXrGetInstanceProcAddr, PfnXrCreateInstance,
        PfnXrCreateReferenceSpace, PfnXrCreateSession, PfnXrDestroyInstance, PfnXrDestroySession,
        PfnXrDestroySpace, PfnXrEndSession, PfnXrEnumerateInstanceExtensionProperties,
        PfnXrGetInstanceProperties, PfnXrGetSystem, PfnXrLocateViews, PfnXrPollEvent,
        XrApplicationInfo, XrEventDataBuffer, XrEventDataSessionStateChanged,
        XrExtensionProperties, XrInstanceCreateInfo, XrInstanceProperties,
        XrReferenceSpaceCreateInfo, XrSessionBeginInfo, XrSessionCreateInfo, XrSystemGetInfo,
        XrViewLocateInfo, XrViewState, EXT_D3D12_ENABLE, EXT_META_TOUCH_PLUS, EXT_WIN32_QPC_TIME,
        XR_ERROR_SESSION_RUNNING, XR_EVENT_UNAVAILABLE, XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY,
        XR_NULL_HANDLE, XR_NULL_SYSTEM_ID, XR_REFERENCE_SPACE_TYPE_LOCAL,
        XR_REFERENCE_SPACE_TYPE_VIEW, XR_SESSION_STATE_EXITING,
        XR_SESSION_STATE_FOCUSED, XR_SESSION_STATE_IDLE, XR_SESSION_STATE_LOSS_PENDING,
        XR_SESSION_STATE_READY, XR_SESSION_STATE_STOPPING, XR_SESSION_STATE_SYNCHRONIZED,
        XR_SESSION_STATE_UNKNOWN, XR_SESSION_STATE_VISIBLE, XR_SUCCESS,
        XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,
    };
    use crate::openxr::{
        center_eye_pose, evaluate_xr_pose, is_vdxr_name, XrCompositionLayerProjection,
        XrCompositionLayerQuad, XrExtent2Df, XR_EYE_VISIBILITY_BOTH, XR_TYPE_COMPOSITION_LAYER_QUAD,
        XrCompositionLayerProjectionView, XrExtent2Di, XrFovf, XrFrameBeginInfo, XrFrameEndInfo,
        XrFrameState, XrFrameWaitInfo, XrGraphicsBindingD3D12KHR, XrGraphicsRequirementsD3D12KHR,
        XrLuid, XrOffset2Di, XrPoseQuality, XrPosef, XrRect2Di, XrSwapchainCreateInfo,
        XrSwapchainImageAcquireInfo, XrSwapchainImageD3D12KHR, XrSwapchainImageReleaseInfo,
        XrSwapchainImageWaitInfo, XrSwapchainSubImage, XrView, XrViewConfigurationView,
        XR_API_VERSION_1_0, XR_ENVIRONMENT_BLEND_MODE_OPAQUE,
        XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT, XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT,
        XR_TYPE_COMPOSITION_LAYER_PROJECTION, XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW,
        XR_TYPE_EVENT_DATA_BUFFER, XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING,
        XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED, XR_TYPE_EXTENSION_PROPERTIES,
        XR_TYPE_FRAME_BEGIN_INFO, XR_TYPE_FRAME_END_INFO, XR_TYPE_FRAME_STATE,
        XR_TYPE_FRAME_WAIT_INFO, XR_TYPE_GRAPHICS_BINDING_D3D12_KHR,
        XR_TYPE_GRAPHICS_REQUIREMENTS_D3D12_KHR, XR_TYPE_INSTANCE_CREATE_INFO,
        XR_TYPE_INSTANCE_PROPERTIES, XR_TYPE_REFERENCE_SPACE_CREATE_INFO,
        XR_TYPE_SESSION_BEGIN_INFO, XR_TYPE_SESSION_CREATE_INFO, XR_TYPE_SWAPCHAIN_CREATE_INFO,
        XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO, XR_TYPE_SWAPCHAIN_IMAGE_D3D12_KHR,
        XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO, XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO,
        XR_TYPE_SYSTEM_GET_INFO, XR_TYPE_VIEW, XR_TYPE_VIEW_CONFIGURATION_VIEW,
        XR_TYPE_VIEW_LOCATE_INFO, XR_TYPE_VIEW_STATE, XR_VIEW_STATE_ORIENTATION_VALID_BIT,
    };
    use viper_rt::win32::{self, Handle, Hwnd, PAGE_READWRITE};

    use crate::hud_planes::{self, PathEvent, PathTracker, PlaneDesc, ScanState, TexDesc, Transition};

    // --- COM GUIDs ---

    const IID_ID3D12_DEVICE: Guid = Guid {
        data1: 0x1898_19f1,
        data2: 0x1db6,
        data3: 0x4b57,
        data4: [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
    };
    const IID_ID3D12_COMMAND_QUEUE: Guid = Guid {
        data1: 0x0ec8_70a6,
        data2: 0x5d7e,
        data3: 0x4c22,
        data4: [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    };
    const IID_ID3D12_COMMAND_ALLOCATOR: Guid = Guid {
        data1: 0x6102_dee4,
        data2: 0xaf59,
        data3: 0x4b09,
        data4: [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    };
    const IID_ID3D12_GRAPHICS_COMMAND_LIST: Guid = Guid {
        data1: 0x5b16_0d0f,
        data2: 0xac1b,
        data3: 0x4185,
        data4: [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    };
    const IID_ID3D12_FENCE: Guid = Guid {
        data1: 0x0a75_3dcf,
        data2: 0xc4d8,
        data3: 0x4b91,
        data4: [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    };
    const IID_ID3D12_RESOURCE: Guid = Guid {
        data1: 0x6964_42be,
        data2: 0xa72e,
        data3: 0x4059,
        data4: [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    };
    const IID_IDXGI_FACTORY2: Guid = Guid {
        data1: 0x50c8_3a1c,
        data2: 0xe072,
        data3: 0x4c48,
        data4: [0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0],
    };
    const IID_IDXGI_SWAP_CHAIN3: Guid = Guid {
        data1: 0x94d9_9bdb,
        data2: 0xf1f8,
        data3: 0x4ab0,
        data4: [0xb2, 0x36, 0x7d, 0xa0, 0x17, 0x0e, 0xda, 0xb1],
    };

    // --- D3D12 / DXGI Constants ---

    const D3D_FEATURE_LEVEL_11_0: u32 = 0xb000;
    const D3D12_COMMAND_LIST_TYPE_DIRECT: i32 = 0;
    const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: u32 = 0;
    const D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES: u32 = 0xFFFF_FFFF;
    const D3D12_RESOURCE_STATE_COMMON_PRESENT: u32 = 0;
    const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 0x4;
    const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x400;
    const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 0x800;
    const D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX: u32 = 0;
    const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 0x20;
    const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;
    const XR_WAIT_IMAGE_TIMEOUT_NS: i64 = 100_000_000; // 100 ms bounded wait (never deadlock Present)
    const RETRY_INTERVAL_QPC_SECS: i64 = 5;

    // --- OpenXR D3D12 / Swapchain / Frame Function Pointer Types ---

    type PfnXrGetD3D12GraphicsRequirementsKHR =
        unsafe extern "system" fn(u64, u64, *mut XrGraphicsRequirementsD3D12KHR) -> i32;
    type PfnXrEnumerateViewConfigurationViews =
        unsafe extern "system" fn(u64, u64, i32, u32, *mut u32, *mut XrViewConfigurationView) -> i32;
    type PfnXrEnumerateSwapchainFormats =
        unsafe extern "system" fn(u64, u32, *mut u32, *mut i64) -> i32;
    type PfnXrCreateSwapchain =
        unsafe extern "system" fn(u64, *const XrSwapchainCreateInfo, *mut u64) -> i32;
    type PfnXrDestroySwapchain = unsafe extern "system" fn(u64) -> i32;
    type PfnXrEnumerateSwapchainImages =
        unsafe extern "system" fn(u64, u32, *mut u32, *mut XrSwapchainImageD3D12KHR) -> i32;
    type PfnXrAcquireSwapchainImage =
        unsafe extern "system" fn(u64, *const XrSwapchainImageAcquireInfo, *mut u32) -> i32;
    type PfnXrWaitSwapchainImage =
        unsafe extern "system" fn(u64, *const XrSwapchainImageWaitInfo) -> i32;
    type PfnXrReleaseSwapchainImage =
        unsafe extern "system" fn(u64, *const XrSwapchainImageReleaseInfo) -> i32;
    type PfnXrWaitFrame =
        unsafe extern "system" fn(u64, *const XrFrameWaitInfo, *mut XrFrameState) -> i32;
    type PfnXrBeginFrame = unsafe extern "system" fn(u64, *const XrFrameBeginInfo) -> i32;
    type PfnXrEndFrame = unsafe extern "system" fn(u64, *const XrFrameEndInfo) -> i32;

    // --- Win32 / D3D12 / DXGI Function Types ---

    type D3D12CreateDeviceFn =
        unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32;
    type CreateDxgiFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
    type CreateEventWFn =
        unsafe extern "system" fn(*const c_void, i32, i32, *const u16) -> Handle;
    type WaitForSingleObjectFn = unsafe extern "system" fn(Handle, u32) -> u32;
    type CloseHandleFn = unsafe extern "system" fn(Handle) -> i32;
    type SleepFn = unsafe extern "system" fn(u32);
    type GetModuleHandleWFn = unsafe extern "system" fn(*const u16) -> *mut c_void;
    type RegisterClassExWFn = unsafe extern "system" fn(*const WndClassExW) -> u16;
    type UnregisterClassWFn = unsafe extern "system" fn(*const u16, *mut c_void) -> i32;
    type CreateWindowExWFn = unsafe extern "system" fn(
        u32,
        *const u16,
        *const u16,
        u32,
        i32,
        i32,
        i32,
        i32,
        Hwnd,
        *mut c_void,
        *mut c_void,
        *mut c_void,
    ) -> Hwnd;
    type DestroyWindowFn = unsafe extern "system" fn(Hwnd) -> i32;
    type DefWindowProcWFn =
        unsafe extern "system" fn(Hwnd, u32, usize, isize) -> isize;
    type SendInputFn = unsafe extern "system" fn(u32, *const Win32Input, i32) -> u32;
    type GetForegroundWindowFn = unsafe extern "system" fn() -> Hwnd;
    type GetWindowThreadProcessIdFn = unsafe extern "system" fn(Hwnd, *mut u32) -> u32;
    type GetCurrentProcessIdFn = unsafe extern "system" fn() -> u32;

    type PresentFn = unsafe extern "system" fn(*mut c_void, u32, u32) -> i32;
    type Present1Fn =
        unsafe extern "system" fn(*mut c_void, u32, u32, *const c_void) -> i32;
    type ExecuteCommandListsFn =
        unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: DefWindowProcWFn,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: *mut c_void,
        h_icon: *mut c_void,
        h_cursor: *mut c_void,
        hbr_background: *mut c_void,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: *mut c_void,
    }

    // --- COM Vtable Helpers ---

    #[inline]
    unsafe fn vtable_fn(obj: *mut c_void, slot: usize) -> *const c_void {
        let vt = *(obj as *const *const *const c_void);
        *vt.add(slot)
    }

    #[inline]
    unsafe fn com_add_ref(obj: *mut c_void) -> u32 {
        if obj.is_null() {
            return 0;
        }
        let f: unsafe extern "system" fn(*mut c_void) -> u32 =
            core::mem::transmute(vtable_fn(obj, 1));
        f(obj)
    }

    #[inline]
    unsafe fn com_release(obj: *mut c_void) -> u32 {
        if obj.is_null() {
            return 0;
        }
        let f: unsafe extern "system" fn(*mut c_void) -> u32 =
            core::mem::transmute(vtable_fn(obj, 2));
        f(obj)
    }

    #[inline]
    unsafe fn com_qi(obj: *mut c_void, iid: &Guid) -> Option<*mut c_void> {
        if obj.is_null() {
            return None;
        }
        let f: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(obj, 0));
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(obj, iid, &mut out) >= 0 && !out.is_null() {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn dxgi_subobject_get_device(obj: *mut c_void, iid: &Guid) -> Option<*mut c_void> {
        // IDXGIDeviceSubObject::GetDevice & ID3D12DeviceChild::GetDevice are both slot 7!
        let f: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(obj, 7));
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(obj, iid, &mut out) >= 0 && !out.is_null() {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn swapchain_get_buffer(sc: *mut c_void, index: u32) -> Option<*mut c_void> {
        let f: unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(sc, 9));
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(sc, index, &IID_ID3D12_RESOURCE, &mut out) >= 0 && !out.is_null() {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn swapchain_get_desc1(sc: *mut c_void) -> Option<DxgiSwapChainDesc1> {
        let f: unsafe extern "system" fn(*mut c_void, *mut DxgiSwapChainDesc1) -> i32 =
            core::mem::transmute(vtable_fn(sc, 18));
        let mut desc = DxgiSwapChainDesc1::default();
        if f(sc, &mut desc) >= 0 {
            Some(desc)
        } else {
            None
        }
    }

    unsafe fn swapchain3_current_backbuffer_index(sc: *mut c_void) -> u32 {
        if let Some(sc3) = com_qi(sc, &IID_IDXGI_SWAP_CHAIN3) {
            let f: unsafe extern "system" fn(*mut c_void) -> u32 =
                core::mem::transmute(vtable_fn(sc3, 36));
            let idx = f(sc3);
            com_release(sc3);
            idx
        } else {
            0
        }
    }

    unsafe fn queue_get_desc(queue: *mut c_void) -> D3D12CommandQueueDesc {
        // Windows x64 MSVC C++ ABI: >8-byte struct return uses hidden rdx out-ptr.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *mut D3D12CommandQueueDesc,
        ) -> *mut D3D12CommandQueueDesc = core::mem::transmute(vtable_fn(queue, 18));
        let mut desc = D3D12CommandQueueDesc::default();
        let _ = f(queue, &mut desc);
        desc
    }

    unsafe fn queue_signal(queue: *mut c_void, fence: *mut c_void, value: u64) -> i32 {
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> i32 =
            core::mem::transmute(vtable_fn(queue, 14));
        f(queue, fence, value)
    }

    unsafe fn resource_get_desc(res: *mut c_void) -> D3D12ResourceDesc {
        // Windows x64 MSVC C++ ABI: 56-byte struct return uses hidden rdx out-ptr.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *mut D3D12ResourceDesc,
        ) -> *mut D3D12ResourceDesc = core::mem::transmute(vtable_fn(res, 10));
        let mut desc = D3D12ResourceDesc::default();
        let _ = f(res, &mut desc);
        desc
    }

    unsafe fn device_create_command_allocator(dev: *mut c_void) -> Option<*mut c_void> {
        let f: unsafe extern "system" fn(*mut c_void, i32, *const Guid, *mut *mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(dev, 9));
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(
            dev,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &IID_ID3D12_COMMAND_ALLOCATOR,
            &mut out,
        ) >= 0
            && !out.is_null()
        {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn device_create_command_list(
        dev: *mut c_void,
        alloc: *mut c_void,
    ) -> Option<*mut c_void> {
        let f: unsafe extern "system" fn(
            *mut c_void,
            u32,
            i32,
            *mut c_void,
            *mut c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> i32 = core::mem::transmute(vtable_fn(dev, 12));
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(
            dev,
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            alloc,
            core::ptr::null_mut(),
            &IID_ID3D12_GRAPHICS_COMMAND_LIST,
            &mut out,
        ) >= 0
            && !out.is_null()
        {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn device_create_fence(dev: *mut c_void) -> Option<*mut c_void> {
        let f: unsafe extern "system" fn(
            *mut c_void,
            u64,
            i32,
            *const Guid,
            *mut *mut c_void,
        ) -> i32 = core::mem::transmute(vtable_fn(dev, 36));
        let mut out: *mut c_void = core::ptr::null_mut();
        if f(dev, 0, 0, &IID_ID3D12_FENCE, &mut out) >= 0 && !out.is_null() {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn cmd_alloc_reset(alloc: *mut c_void) -> i32 {
        let f: unsafe extern "system" fn(*mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(alloc, 8));
        f(alloc)
    }

    unsafe fn cmd_list_close(list: *mut c_void) -> i32 {
        let f: unsafe extern "system" fn(*mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(list, 9));
        f(list)
    }

    unsafe fn cmd_list_reset(list: *mut c_void, alloc: *mut c_void) -> i32 {
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> i32 =
            core::mem::transmute(vtable_fn(list, 10));
        f(list, alloc, core::ptr::null_mut())
    }

    unsafe fn cmd_list_copy_texture_region(
        list: *mut c_void,
        dst: &D3D12TextureCopyLocation,
        dst_x: u32,
        dst_y: u32,
        src: &D3D12TextureCopyLocation,
        src_box: &D3D12Box,
    ) {
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const D3D12TextureCopyLocation,
            u32,
            u32,
            u32,
            *const D3D12TextureCopyLocation,
            *const D3D12Box,
        ) = core::mem::transmute(vtable_fn(list, 16));
        f(list, dst, dst_x, dst_y, 0, src, src_box);
    }

    unsafe fn cmd_list_resource_barriers(list: *mut c_void, barriers: &[D3D12ResourceBarrier]) {
        // The mod's own lists skip its ResourceBarrier hook.
        let orig = ORIG_RESOURCE_BARRIER.load(Ordering::Acquire);
        let f: unsafe extern "system" fn(*mut c_void, u32, *const D3D12ResourceBarrier) =
            core::mem::transmute(if orig != 0 { orig as *const c_void } else { vtable_fn(list, 26) });
        f(list, barriers.len() as u32, barriers.as_ptr());
    }

    unsafe fn fence_completed_value(fence: *mut c_void) -> u64 {
        let f: unsafe extern "system" fn(*mut c_void) -> u64 =
            core::mem::transmute(vtable_fn(fence, 8));
        f(fence)
    }

    unsafe fn fence_set_event(fence: *mut c_void, value: u64, event: Handle) -> i32 {
        let f: unsafe extern "system" fn(*mut c_void, u64, Handle) -> i32 =
            core::mem::transmute(vtable_fn(fence, 9));
        f(fence, value, event)
    }

    // --- Global Hook & Bridge State ---

    struct SyncCell<T>(UnsafeCell<T>);
    unsafe impl<T> Sync for SyncCell<T> {}

    static HOOKS_INSTALLED: AtomicBool = AtomicBool::new(false);
    static NATIVE_VR_ENABLED: AtomicBool = AtomicBool::new(false);
    static STEREO_AER_MODE: AtomicBool = AtomicBool::new(true);
    static ANTI_BLUR_MODE: AtomicU32 = AtomicU32::new(AntiBlurRenderMode::AerPerEyeAtw as u32);
    static STEREO_IPD_MM: AtomicU32 = AtomicU32::new(64);
    static STEREO_DEPTH_SCALE_X100: AtomicU32 = AtomicU32::new(200);
    static STEREO_CONVERGENCE_ENABLED: AtomicBool = AtomicBool::new(true);
    static AER_NEXT_EYE_RIGHT: AtomicBool = AtomicBool::new(false);
    static NATIVE_LOOK_ENABLED: AtomicBool = AtomicBool::new(false);
    static NATIVE_LOOK_SENS_X100: AtomicU32 = AtomicU32::new(100);
    /// User look-invert overrides: bit 0 = invert pitch, bit 1 = invert yaw.
    static NATIVE_LOOK_INVERT: AtomicU32 = AtomicU32::new(0);
    /// True Size image mapping on/off and the game's vertical FOV (degrees x100, 0 = unknown).
    static TRUE_SIZE_ENABLED: AtomicBool = AtomicBool::new(true);
    static GAME_VFOV_X100: AtomicU32 = AtomicU32::new(0);
    /// Screen View: the whole game picture on a flat screen in front of the player.
    static SCREEN_VIEW_ON: AtomicBool = AtomicBool::new(false);
    static SCREEN_HFOV_X100: AtomicU32 = AtomicU32::new(6000);
    static SCREEN_REANCHOR: AtomicBool = AtomicBool::new(false);
    /// HUD in View: the HUD corners of the game picture as panels inside the comfortable view.
    static HUD_VIEW_ON: AtomicBool = AtomicBool::new(true);
    static HUD_HFOV_X100: AtomicU32 = AtomicU32::new(5500);
    /// HUD placement: `HUD_PLACE_FOLLOW` (head-locked), `HUD_PLACE_FIXED` (fixed ahead,
    /// re-placed by Recenter) or `HUD_PLACE_LAGGED` (follows the head slowly).
    static HUD_PLACE: AtomicU32 = AtomicU32::new(HUD_PLACE_FOLLOW);
    /// HUD Distance (metres x100).
    static HUD_DIST_X100: AtomicU32 = AtomicU32::new(150);
    /// Comfort Screen (percent of the headset view the whole picture fits in; 100 = off).
    static COMFORT_PCT: AtomicU32 = AtomicU32::new(100);
    static HUD_REANCHOR: AtomicBool = AtomicBool::new(false);
    static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);
    static REINIT_REQUESTED: AtomicBool = AtomicBool::new(false);
    static IN_PRESENT: AtomicBool = AtomicBool::new(false);
    static IN_HOOK_COUNT: AtomicU32 = AtomicU32::new(0);

    // Cached PEB-resolved Win32 SendInput + foreground-check function pointers (0 = unresolved).
    static PFN_SEND_INPUT: AtomicUsize = AtomicUsize::new(0);
    static PFN_GET_FOREGROUND_WINDOW: AtomicUsize = AtomicUsize::new(0);
    static PFN_GET_WINDOW_THREAD_PROCESS_ID: AtomicUsize = AtomicUsize::new(0);
    static PFN_GET_CURRENT_PROCESS_ID: AtomicUsize = AtomicUsize::new(0);

    // Frame-locked incremental head-look tracker (updated at 60–90 Hz on Present or external fallback).
    static LOOK_LOCK: AtomicBool = AtomicBool::new(false);
    static LOOK_TRACKER: SyncCell<HeadLookDeltaTracker> =
        SyncCell(UnsafeCell::new(HeadLookDeltaTracker::new()));

    // Saved vtable slot addresses + original function pointers for atomic restore on unload.
    static PRESENT_SLOT_ADDR: AtomicUsize = AtomicUsize::new(0);
    static PRESENT1_SLOT_ADDR: AtomicUsize = AtomicUsize::new(0);
    static EXEC_SLOT_ADDR: AtomicUsize = AtomicUsize::new(0);
    static ORIG_PRESENT: AtomicUsize = AtomicUsize::new(0);
    static ORIG_PRESENT1: AtomicUsize = AtomicUsize::new(0);
    static ORIG_EXECUTE_COMMAND_LISTS: AtomicUsize = AtomicUsize::new(0);

    // Captured GTA VI D3D12 objects (1 owned COM reference each, released on shutdown).
    static CAPTURED_DEVICE: AtomicUsize = AtomicUsize::new(0);
    static CAPTURED_QUEUE: AtomicUsize = AtomicUsize::new(0);

    // Lock-free telemetry atomics.
    static STAGE_BITS: AtomicU32 = AtomicU32::new(0);
    static FRAMES_SUBMITTED: AtomicU64 = AtomicU64::new(0);
    static FPS_X10: AtomicU32 = AtomicU32::new(0);
    static XR_STATE: AtomicI32 = AtomicI32::new(XR_SESSION_STATE_UNKNOWN);
    static IS_VDXR: AtomicBool = AtomicBool::new(false);
    static FATAL_XR_UNAVAILABLE: AtomicBool = AtomicBool::new(false);
    static EYE_WIDTH: AtomicU32 = AtomicU32::new(0);
    static EYE_HEIGHT: AtomicU32 = AtomicU32::new(0);
    static BACKBUFFER_FMT: AtomicU32 = AtomicU32::new(0);
    static XR_SWAPCHAIN_FMT: AtomicI32 = AtomicI32::new(0);

    // Spinlock-protected pose & diagnostic strings (very short critical sections).
    static POSE_LOCK: AtomicBool = AtomicBool::new(false);
    static LATEST_POSE: SyncCell<Option<NativePoseSample>> = SyncCell(UnsafeCell::new(None));
    static POSE_SEQ: AtomicU64 = AtomicU64::new(0);

    static DIAG_LOCK: AtomicBool = AtomicBool::new(false);
    static RUNTIME_NAME_BUF: SyncCell<Option<String>> = SyncCell(UnsafeCell::new(None));
    static LAST_ERR_BUF: SyncCell<Option<String>> = SyncCell(UnsafeCell::new(None));

    // Exclusive lock for the D3D12/OpenXR pipeline (Present thread uses try_lock; shutdown spins).
    static PIPELINE_LOCK: AtomicBool = AtomicBool::new(false);
    static PIPELINE: SyncCell<Option<NativeVrPipeline>> = SyncCell(UnsafeCell::new(None));

    #[inline]
    fn with_spinlock<T>(lock: &AtomicBool, f: impl FnOnce() -> T) -> T {
        while lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        let out = f();
        lock.store(false, Ordering::Release);
        out
    }

    fn set_last_error(err: Option<String>) {
        with_spinlock(&DIAG_LOCK, || unsafe {
            *LAST_ERR_BUF.0.get() = err;
        });
    }

    fn set_runtime_name(name: String) {
        with_spinlock(&DIAG_LOCK, || unsafe {
            *RUNTIME_NAME_BUF.0.get() = Some(name);
        });
    }

    fn publish_pose(pose: RawPose, flags: u64, tracked: bool, raw_quat: XrQuaternionf) {
        let seq = POSE_SEQ.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        with_spinlock(&POSE_LOCK, || unsafe {
            *LATEST_POSE.0.get() = Some(NativePoseSample {
                seq,
                pose,
                flags,
                tracked,
                raw_quat,
            });
        });
    }

    /// Lazily resolves `user32!SendInput`, `user32!GetForegroundWindow`,
    /// `user32!GetWindowThreadProcessId`, and `kernel32!GetCurrentProcessId` via PEB.
    unsafe fn ensure_mouse_input_fns() -> bool {
        if PFN_SEND_INPUT.load(Ordering::Acquire) != 0 {
            return true;
        }
        if let Some(u32_base) = win32::find_module("user32.dll") {
            if let Some(p) = win32::find_export(u32_base, "SendInput") {
                PFN_SEND_INPUT.store(p as usize, Ordering::Release);
            }
            if let Some(p) = win32::find_export(u32_base, "GetForegroundWindow") {
                PFN_GET_FOREGROUND_WINDOW.store(p as usize, Ordering::Release);
            }
            if let Some(p) = win32::find_export(u32_base, "GetWindowThreadProcessId") {
                PFN_GET_WINDOW_THREAD_PROCESS_ID.store(p as usize, Ordering::Release);
            }
        }
        if let Some(p) = resolve_kernel_sym("GetCurrentProcessId") {
            PFN_GET_CURRENT_PROCESS_ID.store(p as usize, Ordering::Release);
        }
        PFN_SEND_INPUT.load(Ordering::Acquire) != 0
    }

    /// Returns `true` if the current process owns the foreground window (prevents hijacking mouse
    /// when the player alt-tabs out of GTA VI).
    unsafe fn is_game_window_foreground() -> bool {
        let fg_p = PFN_GET_FOREGROUND_WINDOW.load(Ordering::Acquire);
        let pid_p = PFN_GET_WINDOW_THREAD_PROCESS_ID.load(Ordering::Acquire);
        let cur_p = PFN_GET_CURRENT_PROCESS_ID.load(Ordering::Acquire);
        if fg_p == 0 || pid_p == 0 || cur_p == 0 {
            return true;
        }
        let get_fg: GetForegroundWindowFn = core::mem::transmute(fg_p);
        let get_wtpid: GetWindowThreadProcessIdFn = core::mem::transmute(pid_p);
        let get_cur_pid: GetCurrentProcessIdFn = core::mem::transmute(cur_p);
        let hwnd = get_fg();
        if hwnd.is_null() {
            return false;
        }
        let mut fg_pid: u32 = 0;
        let _ = get_wtpid(hwnd, &mut fg_pid);
        fg_pid != 0 && fg_pid == get_cur_pid()
    }

    /// Injects a relative mouse delta `(dx, dy)` into GTA VI's native gameplay camera at 60–90 Hz.
    unsafe fn inject_mouse_delta_if_foreground(dx: i32, dy: i32) {
        if dx == 0 && dy == 0 {
            return;
        }
        if !ensure_mouse_input_fns() || !is_game_window_foreground() {
            return;
        }
        let send_p = PFN_SEND_INPUT.load(Ordering::Acquire);
        if send_p == 0 {
            return;
        }
        let send_input: SendInputFn = core::mem::transmute(send_p);
        let inp = Win32Input {
            type_: WIN32_INPUT_MOUSE,
            _pad: 0,
            mi: MouseInput {
                dx,
                dy,
                mouse_data: 0,
                dw_flags: WIN32_MOUSEEVENTF_MOVE,
                time: 0,
                _pad: 0,
                extra_info: 0,
            },
        };
        let _ = send_input(1, &inp, core::mem::size_of::<Win32Input>() as i32);
    }

    /// Applies an incremental head-pose delta to GTA VI's native gameplay camera.
    unsafe fn apply_native_look_pose(yaw_rad: f32, pitch_rad: f32, sensitivity: f32) {
        // Negating the absolute angles negates every frame-to-frame delta the tracker derives.
        let inv = NATIVE_LOOK_INVERT.load(Ordering::Relaxed);
        let pitch_rad = if inv & 1 != 0 { -pitch_rad } else { pitch_rad };
        let yaw_rad = if inv & 2 != 0 { -yaw_rad } else { yaw_rad };
        let (dx, dy) = with_spinlock(&LOOK_LOCK, || {
            (*LOOK_TRACKER.0.get()).update(yaw_rad, pitch_rad, sensitivity)
        });
        inject_mouse_delta_if_foreground(dx, dy);
    }

    static FP_HELD_KEY_PACKED: AtomicU32 = AtomicU32::new(0);
    static FP_KEY_RELEASE_MS: AtomicU64 = AtomicU64::new(0);

    /// Sends a single `KEY_DOWN` or `KEY_UP` event for `(vk, scan)` via PEB-resolved `user32!SendInput`.
    unsafe fn send_single_key_event(vk: u16, scan: u16, key_up: bool) -> bool {
        let send_p = PFN_SEND_INPUT.load(Ordering::Acquire);
        if send_p == 0 {
            return false;
        }
        type SendKbInputFn =
            unsafe extern "system" fn(u32, *const Win32KeyboardInput, i32) -> u32;
        let send_input: SendKbInputFn = core::mem::transmute(send_p);
        let ev = Win32KeyboardInput {
            type_: WIN32_INPUT_KEYBOARD,
            _pad: 0,
            ki: KeybdInput {
                w_vk: vk,
                w_scan: scan,
                dw_flags: if key_up { WIN32_KEYEVENTF_KEYUP } else { 0 },
                time: 0,
                _pad: 0,
                extra_info: 0,
                _union_tail_pad: 0,
            },
        };
        send_input(1, &ev, core::mem::size_of::<Win32KeyboardInput>() as i32) == 1
    }

    /// Releases a held camera-switch key once `now_ms >= deadline` (or immediately when `force` is true).
    /// Safe to call from Present (60-90 Hz), `tick_vr`, `g.after`, and `shutdown`.
    pub fn poll_release_native_fp_key(now_ms: u64, force: bool) {
        let deadline = FP_KEY_RELEASE_MS.load(Ordering::Acquire);
        if deadline == 0 || (!force && now_ms < deadline) {
            return;
        }
        if FP_KEY_RELEASE_MS
            .compare_exchange(deadline, 0, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let packed = FP_HELD_KEY_PACKED.swap(0, Ordering::AcqRel);
        if packed != 0 {
            let vk = (packed & 0xFFFF) as u16;
            let scan = ((packed >> 16) & 0xFFFF) as u16;
            unsafe {
                let _ = send_single_key_event(vk, scan, true);
            }
        }
    }

    /// Begins a clean timed key tap (`KEY_DOWN` held for `hold_ms`, then `KEY_UP` released by
    /// `poll_release_native_fp_key` on Present / tick) for `(vk, scan)` when GTA VI is foreground.
    /// Holding for ~60 ms ensures per-frame `GetAsyncKeyState` / `GameInput` pollers reliably see
    /// the press while staying well below GTA VI's long-press threshold on `PAD_VIEW`.
    pub fn tap_native_fp_key(vk: u16, scan: u16, hold_ms: u64) -> bool {
        let now_ms = viper_rt::sys::now_ms();
        poll_release_native_fp_key(now_ms, false);
        if FP_KEY_RELEASE_MS.load(Ordering::Acquire) != 0 {
            return false;
        }
        unsafe {
            if !ensure_mouse_input_fns() || !is_game_window_foreground() {
                return false;
            }
            if !send_single_key_event(vk, scan, false) {
                return false;
            }
            let packed = (vk as u32) | ((scan as u32) << 16);
            FP_HELD_KEY_PACKED.store(packed, Ordering::Release);
            let deadline = now_ms.saturating_add(hold_ms.clamp(30, 120)).max(1);
            FP_KEY_RELEASE_MS.store(deadline, Ordering::Release);
            true
        }
    }

    /// Synthesizes a clean timed tap of `Tab` (`VK_TAB`, VIctory default `PAD_VIEW`).
    #[allow(dead_code)]
    pub fn send_native_fp_cycle_key() -> bool {
        tap_native_fp_key(VK_TAB, SCANCODE_TAB, 60)
    }

    struct HookGuard;
    impl HookGuard {
        #[inline]
        fn enter() -> Self {
            IN_HOOK_COUNT.fetch_add(1, Ordering::AcqRel);
            Self
        }
    }
    impl Drop for HookGuard {
        #[inline]
        fn drop(&mut self) {
            IN_HOOK_COUNT.fetch_sub(1, Ordering::AcqRel);
        }
    }

    // --- Atomic COM Vtable Slot Patching ---

    unsafe fn patch_vtable_slot(slot_ptr: *mut usize, new_fn: usize) -> Option<usize> {
        let api = win32::api()?;
        let mut old_prot: u32 = 0;
        if (api.virtual_protect)(
            slot_ptr as *const c_void,
            core::mem::size_of::<usize>(),
            PAGE_READWRITE,
            &mut old_prot,
        ) == 0
        {
            return None;
        }
        let prev = AtomicUsize::from_ptr(slot_ptr).swap(new_fn, Ordering::AcqRel);
        let mut unused: u32 = 0;
        let _ = (api.virtual_protect)(
            slot_ptr as *const c_void,
            core::mem::size_of::<usize>(),
            old_prot,
            &mut unused,
        );
        Some(prev)
    }

    // --- Hook Callbacks ---

    unsafe extern "system" fn hook_execute_command_lists(
        queue: *mut c_void,
        num_command_lists: u32,
        command_lists: *const *mut c_void,
    ) {
        let _guard = HookGuard::enter();
        PERF_SUBMITS.fetch_add(1, Ordering::Relaxed);
        if HUD_ARMED.load(Ordering::Relaxed) {
            note_composite_submit(queue, num_command_lists, command_lists);
        }
        if DIAG_ON.load(Ordering::Relaxed) && !queue.is_null() {
            diag_exec(queue, num_command_lists, command_lists);
        }
        let orig_addr = ORIG_EXECUTE_COMMAND_LISTS.load(Ordering::Acquire);
        if orig_addr != 0 {
            let orig: ExecuteCommandListsFn = core::mem::transmute(orig_addr);
            orig(queue, num_command_lists, command_lists);
        }

        // Fast-path once captured (single relaxed atomic load).
        if CAPTURED_QUEUE.load(Ordering::Relaxed) != 0
            || SHUTTING_DOWN.load(Ordering::Relaxed)
            || !NATIVE_VR_ENABLED.load(Ordering::Relaxed)
            || queue.is_null()
        {
            return;
        }

        let dev_addr = CAPTURED_DEVICE.load(Ordering::Acquire);
        if dev_addr == 0 {
            return;
        }

        let desc = queue_get_desc(queue);
        if desc.type_ != D3D12_COMMAND_LIST_TYPE_DIRECT {
            return;
        }

        if let Some(q_dev) = dxgi_subobject_get_device(queue, &IID_ID3D12_DEVICE) {
            let matches = (q_dev as usize) == dev_addr;
            com_release(q_dev);
            if matches {
                com_add_ref(queue);
                if CAPTURED_QUEUE
                    .compare_exchange(0, queue as usize, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    STAGE_BITS.fetch_or(STAGE_QUEUE_CAPTURED, Ordering::Release);
                    viper::log!(
                        "viper-vr[d3d12]: captured DIRECT ID3D12CommandQueue=0x{:x}",
                        queue as usize
                    );
                } else {
                    com_release(queue);
                }
            }
        }
    }

    #[inline]
    unsafe fn handle_present_vr(swapchain: *mut c_void) {
        if SHUTTING_DOWN.load(Ordering::Acquire) || swapchain.is_null() {
            return;
        }
        if FP_KEY_RELEASE_MS.load(Ordering::Relaxed) != 0 {
            poll_release_native_fp_key(viper_rt::sys::now_ms(), false);
        }
        if IN_PRESENT.swap(true, Ordering::AcqRel) {
            return;
        }
        let t0 = perf_qpc();
        present_body(swapchain);
        perf_present(t0);
        IN_PRESENT.store(false, Ordering::Release);
    }

    /// The mod's work in one Present (under IN_PRESENT).
    #[inline]
    unsafe fn present_body(swapchain: *mut c_void) {
        // HUD layer: arm/disarm the plane capture and decide this frame's path (cheap when off).
        plane_capture_present(swapchain);

        let enabled = NATIVE_VR_ENABLED.load(Ordering::Acquire);
        if !enabled {
            // If VR was disabled or switched to Headless, cleanly release the active D3D12 session.
            if PIPELINE_LOCK
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                if let Some(mut pipe) = (*PIPELINE.0.get()).take() {
                    pipe.close();
                    STAGE_BITS.fetch_and(
                        !(STAGE_XR_D3D12_SESSION_OK
                            | STAGE_SWAPCHAIN_OK
                            | STAGE_XR_SESSION_RUNNING),
                        Ordering::Release,
                    );
                    XR_STATE.store(XR_SESSION_STATE_UNKNOWN, Ordering::Release);
                    FPS_X10.store(0, Ordering::Release);
                }
                PIPELINE_LOCK.store(false, Ordering::Release);
            }
            return;
        }

        // Capture GTA VI's live ID3D12Device from its IDXGISwapChain.
        let mut dev_addr = CAPTURED_DEVICE.load(Ordering::Acquire);
        if dev_addr == 0 {
            if let Some(dev) = dxgi_subobject_get_device(swapchain, &IID_ID3D12_DEVICE) {
                if CAPTURED_DEVICE
                    .compare_exchange(0, dev as usize, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    dev_addr = dev as usize;
                    STAGE_BITS.fetch_or(STAGE_DEVICE_CAPTURED, Ordering::Release);
                    viper::log!(
                        "viper-vr[d3d12]: captured ID3D12Device=0x{:x} from swapchain=0x{:x}",
                        dev_addr,
                        swapchain as usize
                    );
                } else {
                    com_release(dev);
                    dev_addr = CAPTURED_DEVICE.load(Ordering::Acquire);
                }
            }
        }

        let queue_addr = CAPTURED_QUEUE.load(Ordering::Acquire);
        if dev_addr != 0 && queue_addr != 0 {
            if PIPELINE_LOCK
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                if REINIT_REQUESTED.swap(false, Ordering::AcqRel) {
                    if let Some(mut old) = (*PIPELINE.0.get()).take() {
                        old.close();
                    }
                    FATAL_XR_UNAVAILABLE.store(false, Ordering::Release);
                    STAGE_BITS.fetch_and(
                        !(STAGE_XR_D3D12_SESSION_OK
                            | STAGE_SWAPCHAIN_OK
                            | STAGE_XR_SESSION_RUNNING),
                        Ordering::Release,
                    );
                    XR_STATE.store(XR_SESSION_STATE_UNKNOWN, Ordering::Release);
                }

                let pipe_slot = &mut *PIPELINE.0.get();
                if pipe_slot.is_none() {
                    *pipe_slot = Some(NativeVrPipeline::new());
                }
                if let Some(pipe) = pipe_slot.as_mut() {
                    pipe.on_present(
                        swapchain,
                        dev_addr as *mut c_void,
                        queue_addr as *mut c_void,
                    );
                }
                PIPELINE_LOCK.store(false, Ordering::Release);
            }
        }
    }

    unsafe extern "system" fn hook_present(
        swapchain: *mut c_void,
        sync_interval: u32,
        flags: u32,
    ) -> i32 {
        let _guard = HookGuard::enter();
        handle_present_vr(swapchain);
        let orig_addr = ORIG_PRESENT.load(Ordering::Acquire);
        if orig_addr != 0 {
            let orig: PresentFn = core::mem::transmute(orig_addr);
            orig(swapchain, sync_interval, flags)
        } else {
            0
        }
    }

    unsafe extern "system" fn hook_present1(
        swapchain: *mut c_void,
        sync_interval: u32,
        present_flags: u32,
        present_params: *const c_void,
    ) -> i32 {
        let _guard = HookGuard::enter();
        handle_present_vr(swapchain);
        let orig_addr = ORIG_PRESENT1.load(Ordering::Acquire);
        if orig_addr != 0 {
            let orig: Present1Fn = core::mem::transmute(orig_addr);
            orig(swapchain, sync_interval, present_flags, present_params)
        } else {
            0
        }
    }

    // --- HUD layer: the runtime's present planes (see hud_planes.rs) ---
    //
    // The ResourceBarrier hook runs on the game's recording threads; everything here is atomics
    // plus one tiny spinlock taken only for barriers that pass the prefilter. The Present side
    // (`plane_capture_present`) owns the mod's plane textures and runs under IN_PRESENT.

    type ResourceBarrierFn = unsafe extern "system" fn(*mut c_void, u32, *const D3D12ResourceBarrier);

    static ORIG_RESOURCE_BARRIER: AtomicUsize = AtomicUsize::new(0);
    static BARRIER_SLOT_ADDR: AtomicUsize = AtomicUsize::new(0);
    /// Menu: HUD Layer Auto (true) or Off.
    static HUD_LAYER_AUTO: AtomicBool = AtomicBool::new(true);
    /// The barrier hook looks for the composite only while this is set (fast path otherwise).
    static HUD_ARMED: AtomicBool = AtomicBool::new(false);
    /// The game swapchain's buffers (addresses only, for comparison).
    static BB_ADDRS: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];
    static SCAN_LOCK: AtomicBool = AtomicBool::new(false);
    static SCAN: SyncCell<ScanState> =
        SyncCell(UnsafeCell::new(ScanState { list: 0, bb_left_rt: false, next_plane: 0 }));
    /// Mirror of `SCAN.list` for the lock-free prefilter.
    static SCAN_LIST: AtomicUsize = AtomicUsize::new(0);
    /// Last seen plane descriptions (packed `PlaneDesc`), written by the hook.
    static PLANE_SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    /// The mod's copies of the planes and their exact descriptions (packed).
    static CAP_TEX: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
    static CAP_TEX_DESC: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    /// Bit i: plane i was found in a composite recorded since the last Present; bit 2: a whole
    /// composite signature was confirmed.
    static SEEN_BITS: AtomicU32 = AtomicU32::new(0);
    /// Bit i: plane i was copied in a list recorded since the last Present.
    static CAP_BITS: AtomicU32 = AtomicU32::new(0);
    /// The list holding this frame's copies, and whether it has been submitted since.
    static CAP_LIST: AtomicUsize = AtomicUsize::new(0);
    static CAP_SUBMITTED: AtomicBool = AtomicBool::new(false);
    /// The queue the composite list ran on.
    static COMPOSITE_QUEUE: AtomicUsize = AtomicUsize::new(0);
    /// 0 off, 1 looking, 2 active (plane capture), 3 not found (backbuffer path).
    static HUD_LAYER_STATE: AtomicU32 = AtomicU32::new(0);
    /// No plane on this runtime: the search stopped and the barrier hook is out until the
    /// swapchain or a setting changes (or a Diagnose starts).
    static HUD_DORMANT: AtomicBool = AtomicBool::new(false);
    /// The ResourceBarrier slot holds the mod's hook now (it is in only while it is needed).
    static BARRIER_PATCHED: AtomicBool = AtomicBool::new(false);
    static BARRIER_PATCH_LOCK: AtomicBool = AtomicBool::new(false);

    /// Puts the ResourceBarrier hook in or takes it out. Out, the game's barriers never reach the
    /// mod (the mod's own lists call the original directly either way). Cheap when nothing
    /// changes: one atomic load.
    unsafe fn set_barrier_hook(on: bool) {
        if BARRIER_PATCHED.load(Ordering::Acquire) == on {
            return;
        }
        with_spinlock(&BARRIER_PATCH_LOCK, || {
            if BARRIER_PATCHED.load(Ordering::Acquire) == on {
                return;
            }
            let slot = BARRIER_SLOT_ADDR.load(Ordering::Acquire) as *mut usize;
            let orig = ORIG_RESOURCE_BARRIER.load(Ordering::Acquire);
            if slot.is_null() || orig == 0 {
                return;
            }
            let hook = hook_resource_barrier as *const () as usize;
            if on {
                if let Some(prev) = patch_vtable_slot(slot, hook) {
                    if prev != hook {
                        ORIG_RESOURCE_BARRIER.store(prev, Ordering::Release);
                    }
                    BARRIER_PATCHED.store(true, Ordering::Release);
                }
            } else {
                // Someone hooked the slot on top of the mod: leave the chain alone (the hook
                // stays a passthrough then).
                if core::ptr::read_volatile(slot) != hook {
                    return;
                }
                if patch_vtable_slot(slot, orig).is_some() {
                    BARRIER_PATCHED.store(false, Ordering::Release);
                }
            }
        });
    }

    // --- Frame timing (one log line every 10 s, to compare runtimes and versions) ---

    static PERF_QPC_FN: AtomicUsize = AtomicUsize::new(0);
    static PERF_QPF: AtomicI64 = AtomicI64::new(0);
    /// ExecuteCommandLists calls since the last report.
    static PERF_SUBMITS: AtomicU32 = AtomicU32::new(0);
    static PERF_TIMING: SyncCell<hud_planes::FrameTiming> =
        SyncCell(UnsafeCell::new(hud_planes::FrameTiming::new()));
    static PERF_LAST_XR_FRAMES: AtomicU64 = AtomicU64::new(0);

    fn perf_qpc() -> i64 {
        let mut f = PERF_QPC_FN.load(Ordering::Relaxed);
        if f == 0 {
            unsafe {
                if let Some(p) = resolve_kernel_sym("QueryPerformanceFrequency") {
                    let qpf: unsafe extern "system" fn(*mut i64) -> i32 = core::mem::transmute(p);
                    let mut hz = 0i64;
                    if qpf(&mut hz) != 0 && hz > 0 {
                        PERF_QPF.store(hz, Ordering::Relaxed);
                    }
                }
                f = resolve_kernel_sym("QueryPerformanceCounter").map(|p| p as usize).unwrap_or(usize::MAX);
            }
            PERF_QPC_FN.store(f, Ordering::Relaxed);
        }
        if f == usize::MAX {
            return 0;
        }
        let qpc: unsafe extern "system" fn(*mut i64) -> i32 = unsafe { core::mem::transmute(f) };
        let mut v = 0i64;
        unsafe {
            let _ = qpc(&mut v);
        }
        v
    }

    /// Present thread (under IN_PRESENT): sums this Present and logs the window every 10 s.
    unsafe fn perf_present(t0: i64) {
        if t0 == 0 {
            return;
        }
        let t1 = perf_qpc();
        let timing = &mut *PERF_TIMING.0.get();
        let Some(r) = timing.on_present(t0, t1, PERF_QPF.load(Ordering::Relaxed)) else {
            return;
        };
        let submits = PERF_SUBMITS.swap(0, Ordering::Relaxed);
        let xr = FRAMES_SUBMITTED.load(Ordering::Relaxed);
        let xr_frames = xr.saturating_sub(PERF_LAST_XR_FRAMES.swap(xr, Ordering::Relaxed));
        let hud = match HUD_LAYER_STATE.load(Ordering::Relaxed) {
            1 => "looking",
            2 => "active",
            3 => "not found (Panels)",
            _ => "off",
        };
        viper::log!(
            "viper-vr[perf] last {:.1} s: {} presents ({:.1}/s), present interval avg {:.2} ms max {:.1} ms, mod time per present avg {:.3} ms max {:.2} ms, headset frames {}, submits per present {:.0}, HUD layer {}, barrier hook {}, diagnose hooks {}",
            r.secs,
            r.presents,
            r.per_sec,
            r.interval_avg_ms,
            r.interval_max_ms,
            r.mod_avg_ms,
            r.mod_max_ms,
            xr_frames,
            submits as f64 / r.presents.max(1) as f64,
            hud,
            if BARRIER_PATCHED.load(Ordering::Relaxed) { "in" } else { "out" },
            if DIAG_DRAW_HOOKS.load(Ordering::Relaxed) { "in" } else { "out" }
        );
    }

    const D3D12_RESOURCE_STATE_COMMON: u32 = 0;

    #[derive(Clone, Copy)]
    struct FramePlanes {
        scene: *mut c_void,
        scene_desc: PlaneDesc,
        hud: *mut c_void,
        hud_desc: PlaneDesc,
    }

    struct PlaneCapture {
        device: *mut c_void,
        tex: [*mut c_void; 2],
        desc: [PlaneDesc; 2],
        /// Retired textures and the frame they were retired on (released 60 frames later).
        graveyard: [(*mut c_void, u64); 4],
        tracker: PathTracker,
        /// Frames in a row with a complete, valid plane pair (textures only after 10).
        stable_frames: u32,
        frame: u64,
        armed_frames: u64,
        last_swapchain: usize,
        last_bb_refresh: u64,
        bb_size: (u32, u32),
        last_create_frame: u64,
        create_failures: u32,
        logged_not_found: bool,
        logged_queue: bool,
        frame_planes: Option<FramePlanes>,
        /// Since the last swapchain change: any trace of a plane, and the HUD layer ever active.
        ever_seen: bool,
        ever_active: bool,
        /// The swapchains presented while the search ran (a runtime may present two in turn,
        /// e.g. with frame generation): only another one wakes a stopped search.
        searched: [usize; 4],
    }

    static PLANE_CAPTURE: SyncCell<PlaneCapture> = SyncCell(UnsafeCell::new(PlaneCapture {
        device: core::ptr::null_mut(),
        tex: [core::ptr::null_mut(); 2],
        desc: [PlaneDesc { format: 0, width: 0, height: 0 }; 2],
        graveyard: [(core::ptr::null_mut(), 0); 4],
        tracker: PathTracker::new(),
        stable_frames: 0,
        frame: 0,
        armed_frames: 0,
        last_swapchain: 0,
        last_bb_refresh: 0,
        bb_size: (0, 0),
        last_create_frame: 0,
        create_failures: 0,
        logged_not_found: false,
        logged_queue: false,
        frame_planes: None,
        ever_seen: false,
        ever_active: false,
        searched: [0; 4],
    }));

    #[inline]
    fn is_backbuffer(res: usize) -> bool {
        res != 0 && BB_ADDRS.iter().any(|a| a.load(Ordering::Relaxed) == res)
    }

    #[inline]
    fn transition_of(b: &D3D12ResourceBarrier) -> Option<Transition> {
        if b.type_ != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
            return None;
        }
        Some(Transition {
            resource: b.transition.resource as usize,
            subresource: b.transition.subresource,
            before: b.transition.state_before,
            after: b.transition.state_after,
        })
    }

    unsafe fn tex_desc_of(res: usize) -> TexDesc {
        let d = resource_get_desc(res as *mut c_void);
        TexDesc {
            dimension: d.dimension,
            width: d.width,
            height: d.height,
            depth_or_array_size: d.depth_or_array_size,
            mip_levels: d.mip_levels,
            format: d.format,
            sample_count: d.sample_desc.count,
        }
    }

    fn full_box(w: u32, h: u32) -> D3D12Box {
        D3D12Box { left: 0, top: 0, front: 0, right: w, bottom: h, back: 1 }
    }

    fn sub0(res: *mut c_void) -> D3D12TextureCopyLocation {
        D3D12TextureCopyLocation {
            resource: res,
            type_: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            _pad0: 0,
            subresource_index: 0,
            _union_pad: [0; 7],
        }
    }

    fn transition(res: *mut c_void, sub: u32, before: u32, after: u32) -> D3D12ResourceBarrier {
        D3D12ResourceBarrier {
            type_: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: 0,
            transition: D3D12ResourceTransitionBarrier {
                resource: res,
                subresource: sub,
                state_before: before,
                state_after: after,
            },
        }
    }

    /// Looks at one barrier batch of a game list; in the composite list, copies the planes into
    /// the mod's textures (recorded into that same list, before the batch is forwarded).
    unsafe fn hud_scan_barriers(
        list: *mut c_void,
        n: u32,
        barriers: *const D3D12ResourceBarrier,
        orig: ResourceBarrierFn,
    ) {
        let batch = core::slice::from_raw_parts(barriers, n as usize);
        let scan_list = SCAN_LIST.load(Ordering::Relaxed);
        if !hud_planes::batch_relevant(list as usize, scan_list, batch.iter().filter_map(transition_of), is_backbuffer) {
            return;
        }
        // Transition barriers only, with their batch positions (batches here are tiny).
        let mut trans = [Transition { resource: 0, subresource: 0, before: 0, after: 0 }; 16];
        let mut pos = [0usize; 16];
        let mut k = 0usize;
        for (i, b) in batch.iter().enumerate() {
            if let Some(t) = transition_of(b) {
                if k == trans.len() {
                    return; // unusually large batch: leave it alone
                }
                trans[k] = t;
                pos[k] = i;
                k += 1;
            }
        }
        let found = with_spinlock(&SCAN_LOCK, || {
            let st = &mut *SCAN.0.get();
            let r = hud_planes::scan_batch(st, list as usize, &trans[..k], is_backbuffer, |res| {
                hud_planes::plane_desc(&tex_desc_of(res))
            });
            SCAN_LIST.store(st.list, Ordering::Relaxed);
            r
        });
        let copy: unsafe extern "system" fn(
            *mut c_void,
            *const D3D12TextureCopyLocation,
            u32,
            u32,
            u32,
            *const D3D12TextureCopyLocation,
            *const D3D12Box,
        ) = core::mem::transmute(vtable_fn(list, 16));
        if found.confirmed {
            SEEN_BITS.fetch_or(4, Ordering::AcqRel);
        }
        for p in found.planes.iter().flatten() {
            let i = p.plane as usize;
            let packed = p.desc.pack();
            PLANE_SEEN[i].store(packed, Ordering::Relaxed);
            SEEN_BITS.fetch_or(1 << i, Ordering::AcqRel);
            let tex = CAP_TEX[i].load(Ordering::Acquire);
            if tex == 0 || CAP_TEX_DESC[i].load(Ordering::Acquire) != packed {
                continue; // no matching texture yet: never touch the game's barriers
            }
            let src = p.resource as *mut c_void;
            let tex = tex as *mut c_void;
            let g = batch[pos[p.batch_index]].transition;
            let pre = [
                transition(src, g.subresource, g.state_before, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(tex, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
            ];
            let post = [
                transition(src, g.subresource, D3D12_RESOURCE_STATE_COPY_SOURCE, g.state_before),
                transition(tex, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
            ];
            orig(list, 2, pre.as_ptr());
            copy(list, &sub0(tex), 0, 0, 0, &sub0(src), &full_box(p.desc.width, p.desc.height));
            orig(list, 2, post.as_ptr());
            CAP_LIST.store(list as usize, Ordering::Relaxed);
            CAP_BITS.fetch_or(1 << i, Ordering::AcqRel);
        }
    }

    unsafe extern "system" fn hook_resource_barrier(
        list: *mut c_void,
        n: u32,
        barriers: *const D3D12ResourceBarrier,
    ) {
        let _guard = HookGuard::enter();
        let orig_addr = ORIG_RESOURCE_BARRIER.load(Ordering::Acquire);
        if orig_addr == 0 {
            return;
        }
        let orig: ResourceBarrierFn = core::mem::transmute(orig_addr);
        if !barriers.is_null() && n > 0 && n <= 64 && !list.is_null() {
            if DIAG_ON.load(Ordering::Relaxed) {
                diag_barriers(list, core::slice::from_raw_parts(barriers, n as usize));
            }
            if HUD_ARMED.load(Ordering::Relaxed) {
                hud_scan_barriers(list, n, barriers, orig);
            }
        }
        orig(list, n, barriers)
    }

    /// ExecuteCommandLists side: note the queue the list with this frame's copies runs on.
    #[inline]
    unsafe fn note_composite_submit(queue: *mut c_void, n: u32, lists: *const *mut c_void) {
        let cl = CAP_LIST.load(Ordering::Relaxed);
        if cl == 0 || lists.is_null() || n > 256 {
            return;
        }
        for i in 0..n as usize {
            if *lists.add(i) as usize == cl {
                COMPOSITE_QUEUE.store(queue as usize, Ordering::Release);
                CAP_SUBMITTED.store(true, Ordering::Release);
                CAP_LIST.store(0, Ordering::Relaxed);
                return;
            }
        }
    }

    unsafe fn device_create_texture(dev: *mut c_void, d: PlaneDesc) -> Option<*mut c_void> {
        #[repr(C)]
        struct HeapProps {
            ty: u32,
            cpu: u32,
            pool: u32,
            creation: u32,
            visible: u32,
        }
        let hp = HeapProps { ty: 1, cpu: 0, pool: 0, creation: 1, visible: 1 };
        let rd = D3D12ResourceDesc {
            dimension: hud_planes::RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: d.width as u64,
            height: d.height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: d.format,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 0,
        };
        create_committed(dev, &hp as *const HeapProps as *const c_void, &rd, D3D12_RESOURCE_STATE_COMMON)
    }

    unsafe fn create_committed(
        dev: *mut c_void,
        heap: *const c_void,
        desc: &D3D12ResourceDesc,
        state: u32,
    ) -> Option<*mut c_void> {
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const c_void,
            u32,
            *const D3D12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> i32 = core::mem::transmute(vtable_fn(dev, 27));
        let mut out: *mut c_void = core::ptr::null_mut();
        let hr = f(dev, heap, 0, desc, state, core::ptr::null(), &IID_ID3D12_RESOURCE, &mut out);
        if hr >= 0 && !out.is_null() {
            Some(out)
        } else {
            None
        }
    }

    unsafe fn refresh_backbuffers(pc: &mut PlaneCapture, swapchain: *mut c_void) {
        let count = swapchain_get_desc1(swapchain).map(|d| d.buffer_count).unwrap_or(2).clamp(1, 8);
        for (i, slot) in BB_ADDRS.iter().enumerate() {
            let mut addr = 0usize;
            if (i as u32) < count {
                if let Some(b) = swapchain_get_buffer(swapchain, i as u32) {
                    addr = b as usize;
                    if i == 0 {
                        let d = resource_get_desc(b);
                        pc.bb_size = (d.width.min(u32::MAX as u64) as u32, d.height);
                    }
                    com_release(b);
                }
            }
            slot.store(addr, Ordering::Relaxed);
        }
        pc.last_swapchain = swapchain as usize;
        pc.last_bb_refresh = pc.frame;
    }

    unsafe fn release_graveyard(pc: &mut PlaneCapture, all: bool) {
        for g in pc.graveyard.iter_mut() {
            if !g.0.is_null() && (all || pc.frame.saturating_sub(g.1) >= 60) {
                com_release(g.0);
                *g = (core::ptr::null_mut(), 0);
            }
        }
    }

    /// Stops the hook from using texture `i`, then parks it until the GPU is surely done.
    unsafe fn retire_texture(pc: &mut PlaneCapture, i: usize) {
        CAP_TEX[i].store(0, Ordering::Release);
        CAP_TEX_DESC[i].store(0, Ordering::Release);
        let old = core::mem::replace(&mut pc.tex[i], core::ptr::null_mut());
        if old.is_null() {
            return;
        }
        if let Some(slot) = pc.graveyard.iter_mut().find(|g| g.0.is_null()) {
            *slot = (old, pc.frame);
        } else {
            viper::log!("viper-vr[hud]: retire queue full; keeping an old plane texture");
        }
    }

    unsafe fn disarm_capture(pc: &mut PlaneCapture) {
        HUD_ARMED.store(false, Ordering::Release);
        with_spinlock(&SCAN_LOCK, || *SCAN.0.get() = ScanState::default());
        SCAN_LIST.store(0, Ordering::Relaxed);
        CAP_BITS.store(0, Ordering::Release);
        CAP_SUBMITTED.store(false, Ordering::Release);
        CAP_LIST.store(0, Ordering::Relaxed);
        pc.tracker.reset();
        pc.frame_planes = None;
        pc.armed_frames = 0;
    }

    /// Present side of the HUD layer: arms the hook, keeps the textures matching the planes and
    /// decides whether this frame uses the planes (`frame_planes`). Runs under IN_PRESENT.
    unsafe fn plane_capture_present(swapchain: *mut c_void) {
        let pc = &mut *PLANE_CAPTURE.0.get();
        pc.frame = pc.frame.wrapping_add(1);
        pc.frame_planes = None;
        release_graveyard(pc, false);

        let want = HOOKS_INSTALLED.load(Ordering::Acquire)
            && ORIG_RESOURCE_BARRIER.load(Ordering::Acquire) != 0
            && HUD_LAYER_AUTO.load(Ordering::Acquire)
            && !SHUTTING_DOWN.load(Ordering::Acquire)
            && (NATIVE_VR_ENABLED.load(Ordering::Acquire) || DIAG_FRAMES_LEFT.load(Ordering::Acquire) > 0);
        if !want {
            if HUD_ARMED.load(Ordering::Acquire) {
                viper::log!("viper-vr[hud]: HUD layer off; using the backbuffer path");
                // Free the plane copies (after the GPU is surely done with them).
                for i in 0..2 {
                    retire_texture(pc, i);
                }
                pc.stable_frames = 0;
            }
            disarm_capture(pc);
            HUD_DORMANT.store(false, Ordering::Release);
            HUD_LAYER_STATE.store(0, Ordering::Release);
            if !DIAG_ON.load(Ordering::Acquire) {
                set_barrier_hook(false);
            }
            return;
        }
        // No plane on this runtime: nothing to do per frame until the swapchain changes (a new
        // swapchain may come from another runtime path, so look again then).
        if HUD_DORMANT.load(Ordering::Acquire) {
            if hud_planes::swapchain_searched(&pc.searched, swapchain as usize) {
                if !DIAG_ON.load(Ordering::Acquire) {
                    set_barrier_hook(false);
                }
                return;
            }
            HUD_DORMANT.store(false, Ordering::Release);
            pc.ever_seen = false;
            pc.ever_active = false;
            pc.searched = [0; 4];
            viper::log!("viper-vr[hud]: new swapchain; looking for the HUD plane again");
        }
        if swapchain as usize != pc.last_swapchain || pc.frame.wrapping_sub(pc.last_bb_refresh) >= 120 {
            refresh_backbuffers(pc, swapchain);
        }
        if !HUD_ARMED.load(Ordering::Acquire) {
            set_barrier_hook(true);
            viper::log!("viper-vr[hud]: HUD layer Auto: looking for the runtime's HUD plane");
            HUD_LAYER_STATE.store(1, Ordering::Release);
            pc.logged_not_found = false;
            HUD_ARMED.store(true, Ordering::Release);
            return; // this frame's lists were recorded before the hook was armed
        }
        pc.armed_frames = pc.armed_frames.saturating_add(1);
        hud_planes::note_searched(&mut pc.searched, swapchain as usize);

        let bits = CAP_BITS.swap(0, Ordering::AcqRel);
        let seen_bits = SEEN_BITS.swap(0, Ordering::AcqRel);
        let submitted = CAP_SUBMITTED.swap(false, Ordering::AcqRel);
        if seen_bits != 0 {
            pc.ever_seen = true;
        }
        CAP_LIST.store(0, Ordering::Relaxed);
        with_spinlock(&SCAN_LOCK, || *SCAN.0.get() = ScanState::default());
        SCAN_LIST.store(0, Ordering::Relaxed);

        if pc.device.is_null() {
            if let Some(d) = dxgi_subobject_get_device(swapchain, &IID_ID3D12_DEVICE) {
                pc.device = d;
            }
        }

        // A complete plane pair, valid for this swapchain, in 10 frames in a row before the mod
        // creates its textures (and so before the hook ever records a copy).
        let seen = [
            PlaneDesc::unpack(PLANE_SEEN[0].load(Ordering::Relaxed)),
            PlaneDesc::unpack(PLANE_SEEN[1].load(Ordering::Relaxed)),
        ];
        let pair_ok = match (seen_bits & 7 == 7, seen[0], seen[1]) {
            (true, Some(p0), Some(p1)) => {
                let (s, h) = hud_planes::assign_roles(p0, p1, pc.bb_size);
                let d = [p0, p1];
                hud_planes::validate_pair(d[s], d[h], pc.bb_size)
            }
            _ => false,
        };
        pc.stable_frames = if pair_ok { pc.stable_frames.saturating_add(1) } else { 0 };
        if pc.stable_frames >= 10 && !pc.device.is_null() && pc.create_failures < 3 {
            for i in 0..2 {
                let Some(want_desc) = seen[i] else {
                    continue;
                };
                if !pc.tex[i].is_null() && pc.desc[i] == want_desc {
                    continue;
                }
                if !pc.tex[i].is_null()
                    && pc.last_create_frame != 0
                    && pc.frame.wrapping_sub(pc.last_create_frame) < 120
                {
                    continue; // rate limit: a resize recreates, a flood of sizes does not
                }
                retire_texture(pc, i);
                pc.last_create_frame = pc.frame;
                match device_create_texture(pc.device, want_desc) {
                    Some(t) => {
                        pc.tex[i] = t;
                        pc.desc[i] = want_desc;
                        CAP_TEX_DESC[i].store(want_desc.pack(), Ordering::Release);
                        CAP_TEX[i].store(t as usize, Ordering::Release);
                        viper::log!(
                            "viper-vr[hud]: plane {} is {}x{} fmt {}; capture texture ready",
                            i,
                            want_desc.width,
                            want_desc.height,
                            want_desc.format
                        );
                    }
                    None => {
                        pc.create_failures += 1;
                        viper::log!("viper-vr[hud]: could not create the plane {} texture", i);
                    }
                }
            }
        }

        let queue = COMPOSITE_QUEUE.load(Ordering::Acquire);
        let xr_queue = CAPTURED_QUEUE.load(Ordering::Acquire);
        // The eye copies run on the XR queue: the planes must be written on that same queue, or
        // the two would race.
        let queue_ok =
            !NATIVE_VR_ENABLED.load(Ordering::Acquire) || xr_queue == 0 || queue == 0 || xr_queue == queue;
        if !queue_ok && !pc.logged_queue {
            pc.logged_queue = true;
            viper::log!("viper-vr[hud]: the composite runs on another queue; HUD layer unavailable");
        }
        let captured = bits & 3 == 3
            && pair_ok
            && queue != 0
            && submitted
            && queue != 0
            && queue_ok
            && !pc.tex[0].is_null()
            && !pc.tex[1].is_null();
        let event = pc.tracker.on_present(captured);
        if event == PathEvent::Activated {
            pc.ever_active = true;
        }
        match event {
            PathEvent::Activated => viper::log!(
                "viper-vr[hud]: HUD layer active: eyes get the scene plane ({}x{}), the HUD plane ({}x{}) goes on its own layer",
                pc.desc[0].width,
                pc.desc[0].height,
                pc.desc[1].width,
                pc.desc[1].height
            ),
            PathEvent::FellBack => viper::log!(
                "viper-vr[hud]: no HUD plane for {} frames; using the backbuffer path (HUD Panels)",
                hud_planes::NO_COMPOSITE_FALLBACK_FRAMES
            ),
            PathEvent::None => {}
        }
        let diagnosing = DIAG_FRAMES_LEFT.load(Ordering::Acquire) > 0;
        if pc.tex[0].is_null()
            && pc.tex[1].is_null()
            && hud_planes::should_stop_looking(pc.armed_frames, pc.ever_seen, pc.ever_active, diagnosing)
        {
            // The 0.3.9 cost from here on: no scan, no hook on the game's barriers.
            viper::log!(
                "viper-vr[hud]: no HUD plane found in {} frames (this runtime composites differently); using the backbuffer path (HUD Panels), stopped looking (barrier hook out)",
                hud_planes::NO_COMPOSITE_FALLBACK_FRAMES
            );
            disarm_capture(pc);
            HUD_DORMANT.store(true, Ordering::Release);
            HUD_LAYER_STATE.store(3, Ordering::Release);
            set_barrier_hook(false);
            return;
        }
        if !pc.tracker.active()
            && !pc.logged_not_found
            && pc.armed_frames >= hud_planes::NO_COMPOSITE_FALLBACK_FRAMES as u64
            && pc.tex[0].is_null()
        {
            pc.logged_not_found = true;
            viper::log!(
                "viper-vr[hud]: no HUD plane found in {} frames (this runtime composites differently); using the backbuffer path (HUD Panels)",
                hud_planes::NO_COMPOSITE_FALLBACK_FRAMES
            );
        }
        HUD_LAYER_STATE.store(
            if pc.tracker.active() {
                2
            } else if pc.armed_frames >= hud_planes::NO_COMPOSITE_FALLBACK_FRAMES as u64 {
                3
            } else {
                1
            },
            Ordering::Release,
        );
        if captured {
            let (s, h) = hud_planes::assign_roles(pc.desc[0], pc.desc[1], pc.bb_size);
            pc.frame_planes = Some(FramePlanes {
                scene: pc.tex[s],
                scene_desc: pc.desc[s],
                hud: pc.tex[h],
                hud_desc: pc.desc[h],
            });
        }
        if DIAG_FRAMES_LEFT.load(Ordering::Acquire) > 0 {
            diag_present(pc, bits, seen_bits, captured);
        }
    }

    /// This frame's planes, if the HUD layer is the path for it (Present thread only).
    unsafe fn current_frame_planes() -> Option<FramePlanes> {
        (*PLANE_CAPTURE.0.get()).frame_planes
    }

    /// The HUD layer is the current path, so the Peek panels stay off (Present thread only).
    unsafe fn hud_layer_path_active() -> bool {
        (*PLANE_CAPTURE.0.get()).tracker.active()
    }

    /// Shutdown: stop using the plane textures. They are deliberately not released (the game's
    /// last command lists may still copy into them on the GPU; 40 MB once beats a device removal).
    unsafe fn release_plane_capture() {
        let pc = &mut *PLANE_CAPTURE.0.get();
        disarm_capture(pc);
        for i in 0..2 {
            CAP_TEX[i].store(0, Ordering::Release);
            CAP_TEX_DESC[i].store(0, Ordering::Release);
            pc.tex[i] = core::ptr::null_mut();
        }
        release_graveyard(pc, false);
        for a in BB_ADDRS.iter() {
            a.store(0, Ordering::Relaxed);
        }
        if !pc.device.is_null() {
            com_release(pc.device);
            pc.device = core::ptr::null_mut();
        }
        HUD_LAYER_STATE.store(0, Ordering::Release);
        HUD_DORMANT.store(false, Ordering::Release);
    }

    // --- HUD Layer: Diagnose (menu; off by default, runs DIAG_FRAMES then stops itself) ---
    //
    // Logs the end-of-frame pattern so a runtime we could not measure (LARP, VIctory on NVIDIA)
    // can be added: every barrier that touches a swapchain buffer, every wide shader-resource ->
    // RENDER_TARGET release (the plane signature), the draws and copies in the list that takes a
    // swapchain buffer out of PRESENT, and the submits. Detailed lines for the first frames, one
    // summary line per frame after. Text only: no picture is ever read back, saved or sent. The
    // draw/copy hooks are patched in only when a diagnose starts.

    pub const DIAG_FRAMES: u32 = 120;
    const DIAG_DETAIL_FRAMES: u32 = 4;
    const DIAG_MAX_BUF: usize = 512 * 1024;
    const DIAG_MAX_LINES_PER_FRAME: u32 = 400;

    static DIAG_FRAMES_LEFT: AtomicU32 = AtomicU32::new(0);
    static DIAG_ON: AtomicBool = AtomicBool::new(false);
    static DIAG_DETAIL: AtomicBool = AtomicBool::new(false);
    static HUD_DIAG_LOCK: AtomicBool = AtomicBool::new(false);
    static DIAG_BUF: SyncCell<Option<String>> = SyncCell(UnsafeCell::new(None));
    static DIAG_LINES: AtomicU32 = AtomicU32::new(0);
    /// The list that last took a swapchain buffer out of PRESENT (any target state).
    static DIAG_LIST: AtomicUsize = AtomicUsize::new(0);
    /// 0 barrier calls, 1 swapchain-buffer transitions, 2 buffer-leaves-PRESENT, 3 wide SR->RT,
    /// 4 draws in DIAG_LIST, 5 copies touching a swapchain buffer, 6 submits, 7 indirect draws.
    static DIAG_COUNTS: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
    static DIAG_DRAW_HOOKS: AtomicBool = AtomicBool::new(false);
    static LIST_VTABLE: AtomicUsize = AtomicUsize::new(0);
    /// Original command list functions for the on-demand diagnose hooks, by vtable slot.
    static ORIG_LIST_FN: [AtomicUsize; 64] = [const { AtomicUsize::new(0) }; 64];
    const DIAG_SLOTS: [usize; 5] = [12, 13, 16, 17, 59];

    fn diag_line(args: core::fmt::Arguments<'_>) {
        if DIAG_LINES.fetch_add(1, Ordering::Relaxed) >= DIAG_MAX_LINES_PER_FRAME {
            return;
        }
        with_spinlock(&HUD_DIAG_LOCK, || unsafe {
            let buf = (*DIAG_BUF.0.get()).get_or_insert_with(String::new);
            if buf.len() < DIAG_MAX_BUF {
                let _ = core::fmt::Write::write_fmt(buf, args);
                buf.push('\n');
            }
        });
    }

    unsafe fn diag_desc(res: usize) -> String {
        if res == 0 {
            return String::from("null");
        }
        let d = resource_get_desc(res as *mut c_void);
        format!("{:x}[{}x{} f{} dim{} mips{}]", res, d.width, d.height, d.format, d.dimension, d.mip_levels)
    }

    unsafe fn diag_barriers(list: *mut c_void, batch: &[D3D12ResourceBarrier]) {
        DIAG_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        let detail = DIAG_DETAIL.load(Ordering::Relaxed);
        let diag_list = DIAG_LIST.load(Ordering::Relaxed);
        for b in batch {
            let Some(t) = transition_of(b) else {
                if detail && list as usize == diag_list {
                    diag_line(format_args!("  L{:x} barrier type {}", list as usize, b.type_));
                }
                continue;
            };
            if is_backbuffer(t.resource) {
                DIAG_COUNTS[1].fetch_add(1, Ordering::Relaxed);
                if t.before == hud_planes::RS_COMMON_PRESENT && t.after != 0 {
                    DIAG_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                    DIAG_LIST.store(list as usize, Ordering::Relaxed);
                }
                if detail {
                    diag_line(format_args!(
                        "  L{:x} SWAPCHAIN {} {:x}->{:x} sub {:x}",
                        list as usize,
                        diag_desc(t.resource),
                        t.before,
                        t.after,
                        t.subresource
                    ));
                }
                continue;
            }
            let in_list = list as usize == DIAG_LIST.load(Ordering::Relaxed);
            if hud_planes::is_plane_release(&t) {
                let d = resource_get_desc(t.resource as *mut c_void);
                if d.width >= hud_planes::PLANE_MIN_WIDTH as u64 {
                    DIAG_COUNTS[3].fetch_add(1, Ordering::Relaxed);
                    if detail {
                        diag_line(format_args!(
                            "  L{:x} SR->RT {} {:x}->{:x} sub {:x}{}",
                            list as usize,
                            diag_desc(t.resource),
                            t.before,
                            t.after,
                            t.subresource,
                            if in_list { " (in swapchain list)" } else { "" }
                        ));
                    }
                    continue;
                }
            }
            if detail && in_list {
                diag_line(format_args!(
                    "  L{:x} barrier {} {:x}->{:x} sub {:x}",
                    list as usize,
                    diag_desc(t.resource),
                    t.before,
                    t.after,
                    t.subresource
                ));
            }
        }
    }

    unsafe fn diag_exec(queue: *mut c_void, n: u32, lists: *const *mut c_void) {
        DIAG_COUNTS[6].fetch_add(1, Ordering::Relaxed);
        if lists.is_null() {
            return;
        }
        let diag_list = DIAG_LIST.load(Ordering::Relaxed);
        let mut has = false;
        for i in 0..(n as usize).min(256) {
            has |= *lists.add(i) as usize == diag_list;
        }
        if !DIAG_DETAIL.load(Ordering::Relaxed) {
            return;
        }
        diag_line(format_args!(
            "  EXEC q={:x} type={} lists={}{}",
            queue as usize,
            queue_get_desc(queue).type_,
            n,
            if has { " (has the swapchain list)" } else { "" }
        ));
    }

    #[inline]
    fn orig_list_fn(slot: usize) -> usize {
        ORIG_LIST_FN[slot].load(Ordering::Acquire)
    }

    #[inline]
    fn diag_in_list(list: *mut c_void) -> bool {
        DIAG_ON.load(Ordering::Relaxed) && list as usize == DIAG_LIST.load(Ordering::Relaxed)
    }

    unsafe extern "system" fn hook_draw_instanced(list: *mut c_void, vc: u32, ic: u32, sv: u32, si: u32) {
        let _guard = HookGuard::enter();
        if diag_in_list(list) {
            DIAG_COUNTS[4].fetch_add(1, Ordering::Relaxed);
            if DIAG_DETAIL.load(Ordering::Relaxed) {
                diag_line(format_args!("  L{:x} DRAW vertices={} instances={}", list as usize, vc, ic));
            }
        }
        let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32) = core::mem::transmute(orig_list_fn(12));
        f(list, vc, ic, sv, si)
    }

    unsafe extern "system" fn hook_draw_indexed(list: *mut c_void, ic: u32, inst: u32, si: u32, bv: i32, sinst: u32) {
        let _guard = HookGuard::enter();
        if diag_in_list(list) {
            DIAG_COUNTS[4].fetch_add(1, Ordering::Relaxed);
            if DIAG_DETAIL.load(Ordering::Relaxed) {
                diag_line(format_args!("  L{:x} DRAW_INDEXED indices={} instances={}", list as usize, ic, inst));
            }
        }
        let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32) = core::mem::transmute(orig_list_fn(13));
        f(list, ic, inst, si, bv, sinst)
    }

    unsafe extern "system" fn hook_execute_indirect(
        list: *mut c_void,
        sig: *mut c_void,
        max: u32,
        args: *mut c_void,
        args_off: u64,
        count: *mut c_void,
        count_off: u64,
    ) {
        let _guard = HookGuard::enter();
        if diag_in_list(list) {
            DIAG_COUNTS[7].fetch_add(1, Ordering::Relaxed);
            if DIAG_DETAIL.load(Ordering::Relaxed) {
                diag_line(format_args!("  L{:x} EXECUTE_INDIRECT max={}", list as usize, max));
            }
        }
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64) =
            core::mem::transmute(orig_list_fn(59));
        f(list, sig, max, args, args_off, count, count_off)
    }

    unsafe extern "system" fn hook_copy_texture_region(
        list: *mut c_void,
        dst: *const D3D12TextureCopyLocation,
        x: u32,
        y: u32,
        z: u32,
        src: *const D3D12TextureCopyLocation,
        bx: *const D3D12Box,
    ) {
        let _guard = HookGuard::enter();
        if DIAG_ON.load(Ordering::Relaxed) && !dst.is_null() && !src.is_null() {
            let (d, s) = ((*dst).resource as usize, (*src).resource as usize);
            if is_backbuffer(d) || is_backbuffer(s) || list as usize == DIAG_LIST.load(Ordering::Relaxed) {
                DIAG_COUNTS[5].fetch_add(is_backbuffer(d) as u32 | is_backbuffer(s) as u32, Ordering::Relaxed);
                if DIAG_DETAIL.load(Ordering::Relaxed) {
                    diag_line(format_args!(
                        "  L{:x} COPY_REGION dst {} (type {}) <- src {} (type {})",
                        list as usize,
                        diag_desc(d),
                        (*dst).type_,
                        diag_desc(s),
                        (*src).type_
                    ));
                }
            }
        }
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const D3D12TextureCopyLocation,
            u32,
            u32,
            u32,
            *const D3D12TextureCopyLocation,
            *const D3D12Box,
        ) = core::mem::transmute(orig_list_fn(16));
        f(list, dst, x, y, z, src, bx)
    }

    unsafe extern "system" fn hook_copy_resource(list: *mut c_void, dst: *mut c_void, src: *mut c_void) {
        let _guard = HookGuard::enter();
        if DIAG_ON.load(Ordering::Relaxed) {
            let (d, s) = (dst as usize, src as usize);
            if is_backbuffer(d) || is_backbuffer(s) || list as usize == DIAG_LIST.load(Ordering::Relaxed) {
                DIAG_COUNTS[5].fetch_add(is_backbuffer(d) as u32 | is_backbuffer(s) as u32, Ordering::Relaxed);
                if DIAG_DETAIL.load(Ordering::Relaxed) {
                    diag_line(format_args!(
                        "  L{:x} COPY_RESOURCE dst {} <- src {}",
                        list as usize,
                        diag_desc(d),
                        diag_desc(s)
                    ));
                }
            }
        }
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) = core::mem::transmute(orig_list_fn(17));
        f(list, dst, src)
    }

    /// Patches the diagnose-only draw/copy hooks into the command list vtable (once).
    unsafe fn install_diag_hooks() -> bool {
        with_spinlock(&DIAG_HOOK_LOCK, || install_diag_hooks_locked())
    }

    unsafe fn uninstall_diag_hooks() {
        with_spinlock(&DIAG_HOOK_LOCK, || uninstall_diag_hooks_locked())
    }

    static DIAG_HOOK_LOCK: AtomicBool = AtomicBool::new(false);

    unsafe fn install_diag_hooks_locked() -> bool {
        if DIAG_DRAW_HOOKS.load(Ordering::Acquire) {
            return true;
        }
        let vt = LIST_VTABLE.load(Ordering::Acquire) as *mut usize;
        if vt.is_null() {
            return false;
        }
        let hooks: [usize; 5] = [
            hook_draw_instanced as *const () as usize,
            hook_draw_indexed as *const () as usize,
            hook_copy_texture_region as *const () as usize,
            hook_copy_resource as *const () as usize,
            hook_execute_indirect as *const () as usize,
        ];
        for (k, &slot) in DIAG_SLOTS.iter().enumerate() {
            ORIG_LIST_FN[slot].store(*vt.add(slot), Ordering::Release);
            match patch_vtable_slot(vt.add(slot), hooks[k]) {
                Some(prev) => ORIG_LIST_FN[slot].store(prev, Ordering::Release),
                None => {
                    // Undo what was patched so far.
                    for &s2 in &DIAG_SLOTS[..k] {
                        let _ = patch_vtable_slot(vt.add(s2), ORIG_LIST_FN[s2].load(Ordering::Acquire));
                    }
                    return false;
                }
            }
        }
        DIAG_DRAW_HOOKS.store(true, Ordering::Release);
        true
    }

    unsafe fn uninstall_diag_hooks_locked() {
        if !DIAG_DRAW_HOOKS.swap(false, Ordering::AcqRel) {
            return;
        }
        let vt = LIST_VTABLE.load(Ordering::Acquire) as *mut usize;
        if vt.is_null() {
            return;
        }
        for &slot in &DIAG_SLOTS {
            let o = ORIG_LIST_FN[slot].load(Ordering::Acquire);
            if o != 0 {
                let _ = patch_vtable_slot(vt.add(slot), o);
            }
        }
    }

    fn diag_flush() {
        let text = with_spinlock(&HUD_DIAG_LOCK, || unsafe { (*DIAG_BUF.0.get()).take() });
        if let Some(text) = text {
            for line in text.lines() {
                viper::log!("viper-vr[hud-diag]{}", line);
            }
        }
        DIAG_LINES.store(0, Ordering::Relaxed);
    }

    /// Present side of Diagnose: one summary line per frame, flush, stop at the end.
    unsafe fn diag_present(pc: &mut PlaneCapture, bits: u32, seen_bits: u32, captured: bool) {
        let left = DIAG_FRAMES_LEFT.load(Ordering::Acquire);
        if left == 0 {
            return;
        }
        let idx = DIAG_FRAMES - left + 1;
        let c: [u32; 8] = core::array::from_fn(|i| DIAG_COUNTS[i].swap(0, Ordering::Relaxed));
        diag_flush();
        viper::log!(
            "viper-vr[hud-diag] frame {}/{}: barrier calls {}, swapchain transitions {}, swapchain leaves PRESENT {}, wide SR->RT {}, draws in swapchain list {} (+{} indirect), copies with swapchain {}, submits {}, signature (confirmed,plane1,plane0) {:03b} copied {:02b}, valid pair frames {}, path {}",
            idx,
            DIAG_FRAMES,
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[7],
            c[5],
            c[6],
            seen_bits,
            bits,
            pc.stable_frames,
            if captured { "HUD layer" } else { "backbuffer" }
        );
        DIAG_DETAIL.store(idx < DIAG_DETAIL_FRAMES, Ordering::Release);
        if left == 1 {
            DIAG_ON.store(false, Ordering::Release);
            DIAG_DETAIL.store(false, Ordering::Release);
            // The draw/copy hooks were only for the Diagnose: out again.
            uninstall_diag_hooks();
            diag_flush();
            let found = match HUD_LAYER_STATE.load(Ordering::Acquire) {
                2 => "found the planes",
                _ => "found no planes (backbuffer path)",
            };
            viper::log!("viper-vr[hud-diag] done: HUD layer {} (text log only)", found);
        }
        DIAG_FRAMES_LEFT.store(left - 1, Ordering::Release);
    }

    // --- Native OpenXR + D3D12 Pipeline ---

    struct EyeSwapchain {
        handle: u64,
        images: Vec<*mut c_void>,
        width: u32,
        height: u32,
        /// Exact non-black pixel rectangle written into this eye's swapchain image.
        last_image_rect: XrRect2Di,
        /// True Size: the angles the last copied picture covers (`None` = fill the headset view).
        last_true_fov: Option<XrFovf>,
    }

    struct ActiveXrD3d12 {
        instance: u64,
        session: u64,
        local_space: u64,
        /// The runtime's `xrGetInstanceProcAddr` (motion controllers load their calls with it).
        gipa: PfnXrGetInstanceProcAddr,
        /// Motion controllers for an add-on (`motion_input`): created only once one asks.
        motion: Option<crate::motion_input::XrControllers>,
        motion_failed: bool,
        /// VIEW reference space (head-locked HUD panels); `XR_NULL_HANDLE` if the runtime
        /// refused it, then the panels are placed from the located head pose instead.
        view_space: u64,
        eyes: [EyeSwapchain; 2],
        /// Recommended per-eye resolution reported by OpenXR (preserved for Fill Headset aspect
        /// even when allocated eye swapchains are clamped to the game backbuffer to save VRAM).
        rec_eye_w: u32,
        rec_eye_h: u32,
        /// Chosen OpenXR swapchain DXGI_FORMAT for eye & screen swapchains.
        chosen_fmt: i64,
        /// Screen View / HUD Panels swapchain (lazily allocated on first use to save VRAM).
        screen: Option<EyeSwapchain>,
        screen_failed: bool,
        screen_pose: Option<XrPosef>,
        screen_was_on: bool,
        /// HUD in View: the picture rectangle last copied into the screen swapchain for the HUD
        /// panels, and the Fixed Ahead anchor.
        hud_rect: Option<XrRect2Di>,
        hud_anchor: Option<XrPosef>,
        /// HUD layer: swapchain sized like the runtime's HUD plane (created on first use), its
        /// plane description, and whether an image has been released into it yet.
        hud_layer: Option<EyeSwapchain>,
        hud_layer_desc: PlaneDesc,
        hud_layer_failed: bool,
        hud_layer_ready: bool,
        /// The last frame with an eye copy used the HUD layer (so the quad, not the panels).
        hud_layer_live: bool,
        /// Swapchain formats the runtime offers (for the HUD layer swapchain).
        xr_formats: Vec<i64>,
        frame_tracker: AerFrameTracker,
        session_state: i32,
        session_begun: bool,
        begin_retry_cd: u32,
        frame_err_cd: u32,
        last_frame_err: i32,
        logged_first_frame: bool,
        logged_fmt_mismatch: bool,
        event_buf: Box<XrEventDataBuffer>,
        // D3D12 copy infrastructure owned by us on GTA VI's ID3D12Device:
        cmd_alloc: *mut c_void,
        cmd_list: *mut c_void,
        fence: *mut c_void,
        fence_event: Handle,
        fence_val: u64,
        // Win32 kernel sync fns:
        wait_for_single_object: WaitForSingleObjectFn,
        close_handle: CloseHandleFn,
        // OpenXR function pointers:
        pfn_destroy_instance: PfnXrDestroyInstance,
        pfn_destroy_session: PfnXrDestroySession,
        pfn_begin_session: PfnXrBeginSession,
        pfn_end_session: PfnXrEndSession,
        pfn_destroy_space: PfnXrDestroySpace,
        pfn_destroy_swapchain: PfnXrDestroySwapchain,
        pfn_create_swapchain: PfnXrCreateSwapchain,
        pfn_enum_images: PfnXrEnumerateSwapchainImages,
        pfn_acquire_image: PfnXrAcquireSwapchainImage,
        pfn_wait_image: PfnXrWaitSwapchainImage,
        pfn_release_image: PfnXrReleaseSwapchainImage,
        pfn_wait_frame: PfnXrWaitFrame,
        pfn_begin_frame: PfnXrBeginFrame,
        pfn_end_frame: PfnXrEndFrame,
        pfn_locate_views: PfnXrLocateViews,
        pfn_poll_event: PfnXrPollEvent,
    }

    struct NativeVrPipeline {
        active: Option<ActiveXrD3d12>,
        last_attempt_qpc: i64,
        qpf_hz: i64,
        qpc_fn: Option<unsafe extern "system" fn(*mut i64) -> i32>,
        fps_window_start_qpc: i64,
        fps_window_frames: u32,
        verbose_next: bool,
    }

    impl NativeVrPipeline {
        fn new() -> Self {
            let mut qpf_hz: i64 = 10_000_000;
            let qpc_fn = unsafe {
                if let Some(p_qpf) = resolve_kernel_sym("QueryPerformanceFrequency") {
                    let qpf: unsafe extern "system" fn(*mut i64) -> i32 =
                        core::mem::transmute(p_qpf);
                    let mut hz: i64 = 0;
                    if qpf(&mut hz) != 0 && hz > 0 {
                        qpf_hz = hz;
                    }
                }
                resolve_kernel_sym("QueryPerformanceCounter")
                    .map(|p| core::mem::transmute(p))
            };
            Self {
                active: None,
                last_attempt_qpc: 0,
                qpf_hz,
                qpc_fn,
                fps_window_start_qpc: 0,
                fps_window_frames: 0,
                verbose_next: true,
            }
        }

        fn now_qpc(&self) -> i64 {
            if let Some(f) = self.qpc_fn {
                let mut v: i64 = 0;
                unsafe {
                    let _ = f(&mut v);
                }
                v
            } else {
                0
            }
        }

        unsafe fn on_present(
            &mut self,
            swapchain: *mut c_void,
            device: *mut c_void,
            queue: *mut c_void,
        ) {
            let now = self.now_qpc();

            if self.active.is_none() {
                let retry_ticks = self.qpf_hz.saturating_mul(RETRY_INTERVAL_QPC_SECS);
                if self.last_attempt_qpc != 0
                    && now.saturating_sub(self.last_attempt_qpc) < retry_ticks
                {
                    return;
                }
                self.last_attempt_qpc = now;
                let verbose = self.verbose_next;
                self.verbose_next = false;

                match ActiveXrD3d12::init(swapchain, device, queue, verbose) {
                    Ok(xr) => {
                        set_last_error(None);
                        FATAL_XR_UNAVAILABLE.store(false, Ordering::Release);
                        self.fps_window_start_qpc = now;
                        self.fps_window_frames = 0;
                        self.active = Some(xr);
                    }
                    Err((fatal, reason)) => {
                        if fatal {
                            FATAL_XR_UNAVAILABLE.store(true, Ordering::Release);
                        }
                        viper::log!(
                            "viper-vr[d3d12]: OpenXR D3D12 init failed (fatal={}): {}",
                            fatal,
                            reason
                        );
                        set_last_error(Some(reason));
                        return;
                    }
                }
            }

            let mut lost = false;
            let mut submitted = false;
            if let Some(xr) = self.active.as_mut() {
                match xr.submit_frame(swapchain, queue, STEREO_AER_MODE.load(Ordering::Relaxed)) {
                    FrameResult::Submitted => {
                        submitted = true;
                    }
                    FrameResult::Idle => {}
                    FrameResult::Lost => {
                        lost = true;
                    }
                }
            }

            if submitted {
                FRAMES_SUBMITTED.fetch_add(1, Ordering::Relaxed);
                self.fps_window_frames = self.fps_window_frames.saturating_add(1);
                let elapsed = now.saturating_sub(self.fps_window_start_qpc);
                if self.fps_window_start_qpc == 0 {
                    self.fps_window_start_qpc = now;
                } else if elapsed >= self.qpf_hz / 2 && elapsed > 0 {
                    // FPS * 10 = frames * 10 * qpf_hz / elapsed
                    let fps10 = ((self.fps_window_frames as u128)
                        .saturating_mul(10)
                        .saturating_mul(self.qpf_hz as u128)
                        / (elapsed as u128)) as u32;
                    FPS_X10.store(fps10.min(9999), Ordering::Relaxed);
                    self.fps_window_start_qpc = now;
                    self.fps_window_frames = 0;
                }
            }

            if lost {
                viper::log!("viper-vr[d3d12]: OpenXR D3D12 session lost/exiting; resetting");
                self.close();
                self.last_attempt_qpc = now;
                self.verbose_next = true;
                set_last_error(Some(String::from("session_lost")));
            }
        }

        fn close(&mut self) {
            if let Some(mut xr) = self.active.take() {
                unsafe { xr.close() };
            }
            STAGE_BITS.fetch_and(
                !(STAGE_XR_D3D12_SESSION_OK | STAGE_SWAPCHAIN_OK | STAGE_XR_SESSION_RUNNING),
                Ordering::Release,
            );
            XR_STATE.store(XR_SESSION_STATE_UNKNOWN, Ordering::Release);
            FPS_X10.store(0, Ordering::Release);
        }
    }

    enum FrameResult {
        Submitted,
        Idle,
        Lost,
    }

    enum ScreenSubmitOutcome {
        Submitted,
        EndFrameFailed,
        FallbackBeforeEndFrame,
    }

    impl ActiveXrD3d12 {
        unsafe fn init(
            swapchain: *mut c_void,
            device: *mut c_void,
            queue: *mut c_void,
            verbose: bool,
        ) -> Result<Self, (bool, String)> {
            let k = resolve_kernel().ok_or_else(|| (true, String::from("kernel_peb_err")))?;
            let create_event: CreateEventWFn = core::mem::transmute(
                resolve_kernel_sym("CreateEventW")
                    .ok_or_else(|| (true, String::from("no_CreateEventW")))?,
            );
            let wait_for_single_object: WaitForSingleObjectFn = core::mem::transmute(
                resolve_kernel_sym("WaitForSingleObject")
                    .ok_or_else(|| (true, String::from("no_WaitForSingleObject")))?,
            );
            let close_handle: CloseHandleFn = k.close_handle;

            let (gipa, hint_name) =
                load_get_instance_proc_addr(&k, verbose).map_err(|e| (true, e))?;

            let pfn_create_instance: PfnXrCreateInstance = core::mem::transmute(
                get_xr_proc(gipa, XR_NULL_HANDLE, b"xrCreateInstance\0")
                    .ok_or_else(|| (true, String::from("no_xrCreateInstance")))?,
            );

            // Check extensions for XR_KHR_D3D12_enable + optional QPC time + Quest 3 Touch Plus.
            let mut has_d3d12 = true;
            let mut has_qpc_time = false;
            let mut has_meta_touch_plus = false;
            if let Some(enum_ptr) = get_xr_proc(
                gipa,
                XR_NULL_HANDLE,
                b"xrEnumerateInstanceExtensionProperties\0",
            ) {
                let pfn_enum: PfnXrEnumerateInstanceExtensionProperties =
                    core::mem::transmute(enum_ptr);
                let mut count: u32 = 0;
                if pfn_enum(core::ptr::null(), 0, &mut count, core::ptr::null_mut()) >= 0
                    && count > 0
                    && count <= 256
                {
                    let mut exts = vec![
                        XrExtensionProperties {
                            ty: XR_TYPE_EXTENSION_PROPERTIES,
                            next: core::ptr::null_mut(),
                            extension_name: [0u8; 128],
                            extension_version: 0,
                        };
                        count as usize
                    ];
                    let mut out_count: u32 = 0;
                    if pfn_enum(
                        core::ptr::null(),
                        count,
                        &mut out_count,
                        exts.as_mut_ptr(),
                    ) >= 0
                    {
                        has_d3d12 = false;
                        for ext in &exts[..(out_count as usize).min(exts.len())] {
                            let name = cstr_buf_to_string(&ext.extension_name);
                            if name == "XR_KHR_D3D12_enable" {
                                has_d3d12 = true;
                            } else if name == "XR_KHR_win32_convert_performance_counter_time" {
                                has_qpc_time = true;
                            } else if name == "XR_META_touch_controller_plus" {
                                has_meta_touch_plus = true;
                            }
                        }
                    }
                }
            }

            if !has_d3d12 {
                return Err((true, String::from("no_xr_d3d12_ext")));
            }

            let mut app_info = XrApplicationInfo {
                application_name: [0u8; 128],
                application_version: 3,
                engine_name: [0u8; 128],
                engine_version: 3,
                api_version: XR_API_VERSION_1_0,
            };
            copy_cstr(&mut app_info.application_name, b"VIper VR");
            copy_cstr(&mut app_info.engine_name, b"VIper");

            let mut exts_opt: Vec<*const u8> = Vec::with_capacity(3);
            exts_opt.push(EXT_D3D12_ENABLE.as_ptr());
            if has_qpc_time {
                exts_opt.push(EXT_WIN32_QPC_TIME.as_ptr());
            }
            if has_meta_touch_plus {
                exts_opt.push(EXT_META_TOUCH_PLUS.as_ptr());
            }
            let exts_only = [EXT_D3D12_ENABLE.as_ptr()];

            let mut instance: u64 = XR_NULL_HANDLE;
            let mut res = if exts_opt.len() > 1 {
                let ci = XrInstanceCreateInfo {
                    ty: XR_TYPE_INSTANCE_CREATE_INFO,
                    next: core::ptr::null(),
                    create_flags: 0,
                    application_info: XrApplicationInfo {
                        application_name: app_info.application_name,
                        application_version: app_info.application_version,
                        engine_name: app_info.engine_name,
                        engine_version: app_info.engine_version,
                        api_version: app_info.api_version,
                    },
                    enabled_api_layer_count: 0,
                    enabled_api_layer_names: core::ptr::null(),
                    enabled_extension_count: exts_opt.len() as u32,
                    enabled_extension_names: exts_opt.as_ptr(),
                };
                pfn_create_instance(&ci, &mut instance)
            } else {
                -1
            };
            if res < 0 || instance == XR_NULL_HANDLE {
                let ci = XrInstanceCreateInfo {
                    ty: XR_TYPE_INSTANCE_CREATE_INFO,
                    next: core::ptr::null(),
                    create_flags: 0,
                    application_info: app_info,
                    enabled_api_layer_count: 0,
                    enabled_api_layer_names: core::ptr::null(),
                    enabled_extension_count: exts_only.len() as u32,
                    enabled_extension_names: exts_only.as_ptr(),
                };
                res = pfn_create_instance(&ci, &mut instance);
            }
            if res < 0 || instance == XR_NULL_HANDLE {
                return Err((false, format!("create_inst_err={res}")));
            }

            let pfn_destroy_instance: PfnXrDestroyInstance = core::mem::transmute(
                match get_xr_proc(gipa, instance, b"xrDestroyInstance\0") {
                    Some(p) => p,
                    None => return Err((true, String::from("no_xrDestroyInstance"))),
                },
            );
            let fail_inst = |fatal: bool, msg: String| -> Result<Self, (bool, String)> {
                let _ = pfn_destroy_instance(instance);
                Err((fatal, msg))
            };

            macro_rules! load_xr {
                ($sym:literal, $ty:ty) => {
                    match get_xr_proc(gipa, instance, concat!($sym, "\0").as_bytes()) {
                        Some(p) => core::mem::transmute::<_, $ty>(p),
                        None => return fail_inst(true, format!("no_{}", $sym)),
                    }
                };
            }

            let pfn_get_system = load_xr!("xrGetSystem", PfnXrGetSystem);
            let pfn_get_d3d12_reqs = load_xr!(
                "xrGetD3D12GraphicsRequirementsKHR",
                PfnXrGetD3D12GraphicsRequirementsKHR
            );
            let pfn_create_session = load_xr!("xrCreateSession", PfnXrCreateSession);
            let pfn_destroy_session = load_xr!("xrDestroySession", PfnXrDestroySession);
            let pfn_begin_session = load_xr!("xrBeginSession", PfnXrBeginSession);
            let pfn_end_session = load_xr!("xrEndSession", PfnXrEndSession);
            let pfn_create_ref_space =
                load_xr!("xrCreateReferenceSpace", PfnXrCreateReferenceSpace);
            let pfn_destroy_space = load_xr!("xrDestroySpace", PfnXrDestroySpace);
            let pfn_enum_views = load_xr!(
                "xrEnumerateViewConfigurationViews",
                PfnXrEnumerateViewConfigurationViews
            );
            let pfn_enum_formats =
                load_xr!("xrEnumerateSwapchainFormats", PfnXrEnumerateSwapchainFormats);
            let pfn_create_swapchain = load_xr!("xrCreateSwapchain", PfnXrCreateSwapchain);
            let pfn_destroy_swapchain = load_xr!("xrDestroySwapchain", PfnXrDestroySwapchain);
            let pfn_enum_images =
                load_xr!("xrEnumerateSwapchainImages", PfnXrEnumerateSwapchainImages);
            let pfn_acquire_image =
                load_xr!("xrAcquireSwapchainImage", PfnXrAcquireSwapchainImage);
            let pfn_wait_image = load_xr!("xrWaitSwapchainImage", PfnXrWaitSwapchainImage);
            let pfn_release_image =
                load_xr!("xrReleaseSwapchainImage", PfnXrReleaseSwapchainImage);
            let pfn_wait_frame = load_xr!("xrWaitFrame", PfnXrWaitFrame);
            let pfn_begin_frame = load_xr!("xrBeginFrame", PfnXrBeginFrame);
            let pfn_end_frame = load_xr!("xrEndFrame", PfnXrEndFrame);
            let pfn_locate_views = load_xr!("xrLocateViews", PfnXrLocateViews);
            let pfn_poll_event = load_xr!("xrPollEvent", PfnXrPollEvent);

            // Runtime name & VDXR detection.
            let mut runtime_name = hint_name.clone();
            if let Some(props_ptr) = get_xr_proc(gipa, instance, b"xrGetInstanceProperties\0") {
                let pfn_props: PfnXrGetInstanceProperties = core::mem::transmute(props_ptr);
                let mut props = XrInstanceProperties {
                    ty: XR_TYPE_INSTANCE_PROPERTIES,
                    next: core::ptr::null_mut(),
                    runtime_version: 0,
                    runtime_name: [0u8; 128],
                };
                if pfn_props(instance, &mut props) >= 0 {
                    let n = cstr_buf_to_string(&props.runtime_name);
                    if !n.is_empty() {
                        runtime_name = n;
                    }
                }
            }
            let is_vdxr = is_vdxr_name(&runtime_name) || is_vdxr_name(&hint_name);
            IS_VDXR.store(is_vdxr, Ordering::Release);
            set_runtime_name(runtime_name.clone());

            // 1. Get HMD SystemId.
            let sys_info = XrSystemGetInfo {
                ty: XR_TYPE_SYSTEM_GET_INFO,
                next: core::ptr::null(),
                form_factor: XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY,
            };
            let mut system_id: u64 = XR_NULL_SYSTEM_ID;
            let sys_res = pfn_get_system(instance, &sys_info, &mut system_id);
            if sys_res < 0 || system_id == XR_NULL_SYSTEM_ID {
                return fail_inst(false, format!("no_hmd(err={sys_res})"));
            }

            // 2. Mandatory OpenXR spec call: xrGetD3D12GraphicsRequirementsKHR before xrCreateSession!
            let mut reqs = XrGraphicsRequirementsD3D12KHR {
                ty: XR_TYPE_GRAPHICS_REQUIREMENTS_D3D12_KHR,
                next: core::ptr::null_mut(),
                adapter_luid: XrLuid::default(),
                min_feature_level: 0,
            };
            let req_res = pfn_get_d3d12_reqs(instance, system_id, &mut reqs);
            if req_res < 0 {
                return fail_inst(false, format!("d3d12_reqs_err={req_res}"));
            }

            // 3. Create D3D12-bound OpenXR Session!
            let binding = XrGraphicsBindingD3D12KHR {
                ty: XR_TYPE_GRAPHICS_BINDING_D3D12_KHR,
                next: core::ptr::null(),
                device,
                queue,
            };
            let sess_ci = XrSessionCreateInfo {
                ty: XR_TYPE_SESSION_CREATE_INFO,
                next: (&binding as *const XrGraphicsBindingD3D12KHR).cast(),
                create_flags: 0,
                system_id,
            };
            let mut session: u64 = XR_NULL_HANDLE;
            let sess_res = pfn_create_session(instance, &sess_ci, &mut session);
            if sess_res < 0 || session == XR_NULL_HANDLE {
                return fail_inst(false, format!("create_d3d12_sess_err={sess_res}"));
            }
            STAGE_BITS.fetch_or(STAGE_XR_D3D12_SESSION_OK, Ordering::Release);

            // 4. Create LOCAL reference space.
            let local_ci = XrReferenceSpaceCreateInfo {
                ty: XR_TYPE_REFERENCE_SPACE_CREATE_INFO,
                next: core::ptr::null(),
                reference_space_type: XR_REFERENCE_SPACE_TYPE_LOCAL,
                pose_in_reference_space: XrPosef::IDENTITY,
            };
            let mut local_space: u64 = XR_NULL_HANDLE;
            let local_res = pfn_create_ref_space(session, &local_ci, &mut local_space);
            if local_res < 0 || local_space == XR_NULL_HANDLE {
                let _ = pfn_destroy_session(session);
                return fail_inst(false, format!("ref_space_local_err={local_res}"));
            }

            // 5. Query recommended eye resolution for PRIMARY_STEREO.
            let mut view_count: u32 = 0;
            let _ = pfn_enum_views(
                instance,
                system_id,
                XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,
                0,
                &mut view_count,
                core::ptr::null_mut(),
            );
            let mut rec_eye_w: u32 = 1920;
            let mut rec_eye_h: u32 = 1080;
            if view_count >= 2 && view_count <= 8 {
                let mut cfg_views = vec![
                    XrViewConfigurationView {
                        ty: XR_TYPE_VIEW_CONFIGURATION_VIEW,
                        next: core::ptr::null_mut(),
                        recommended_image_rect_width: 0,
                        max_image_rect_width: 0,
                        recommended_image_rect_height: 0,
                        max_image_rect_height: 0,
                        recommended_swapchain_sample_count: 1,
                        max_swapchain_sample_count: 1,
                    };
                    view_count as usize
                ];
                let mut out_v: u32 = 0;
                if pfn_enum_views(
                    instance,
                    system_id,
                    XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,
                    view_count,
                    &mut out_v,
                    cfg_views.as_mut_ptr(),
                ) >= 0
                    && out_v >= 2
                {
                    let rw = cfg_views[0].recommended_image_rect_width;
                    let rh = cfg_views[0].recommended_image_rect_height;
                    if rw >= 64 && rw <= 4096 && rh >= 64 && rh <= 4096 {
                        rec_eye_w = rw;
                        rec_eye_h = rh;
                    }
                }
            }

            // 6. Query GTA VI's backbuffer size & format and match against OpenXR supported formats.
            let sc_desc1 = swapchain_get_desc1(swapchain);
            let (bb_w, bb_h, bb_fmt) = if let Some(d) = sc_desc1 {
                (d.width, d.height, d.format)
            } else if let Some(bb) = swapchain_get_buffer(swapchain, 0) {
                let rd = resource_get_desc(bb);
                com_release(bb);
                (rd.width.min(u32::MAX as u64) as u32, rd.height, rd.format)
            } else {
                (0, 0, DXGI_FORMAT_R8G8B8A8_UNORM)
            };
            BACKBUFFER_FMT.store(bb_fmt, Ordering::Release);

            // Clamp allocated eye swapchain dimensions to the game's backbuffer (CopyTextureRegion
            // is 1:1 with zero upscaling, so pixels beyond bb_w x bb_h are unused black margins
            // that waste hundreds of MB of VRAM on Quest 3 Ultra/Godlike).
            let (eye_w, eye_h) = compute_eye_swapchain_dims(rec_eye_w, rec_eye_h, bb_w, bb_h);

            let mut fmt_count: u32 = 0;
            let _ = pfn_enum_formats(session, 0, &mut fmt_count, core::ptr::null_mut());
            let mut fmts = vec![0i64; (fmt_count as usize).min(64)];
            let mut out_fmts: u32 = 0;
            if !fmts.is_empty() {
                let _ = pfn_enum_formats(
                    session,
                    fmts.len() as u32,
                    &mut out_fmts,
                    fmts.as_mut_ptr(),
                );
            }
            let supported_fmts = &fmts[..(out_fmts as usize).min(fmts.len())];
            let chosen_fmt = select_xr_swapchain_format(bb_fmt, supported_fmts)
                .unwrap_or(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB as i64);
            XR_SWAPCHAIN_FMT.store(chosen_fmt as i32, Ordering::Release);

            // 7. Create Left & Right eye XrSwapchains + enumerate ID3D12Resource* images.
            let create_swapchain = |sc_w: u32, sc_h: u32| -> Result<EyeSwapchain, String> {
                let mut sc_ci = XrSwapchainCreateInfo {
                    ty: XR_TYPE_SWAPCHAIN_CREATE_INFO,
                    next: core::ptr::null(),
                    create_flags: 0,
                    usage_flags: XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT
                        | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT,
                    format: chosen_fmt,
                    sample_count: 1,
                    width: sc_w,
                    height: sc_h,
                    face_count: 1,
                    array_size: 1,
                    mip_count: 1,
                };
                let mut sc_handle: u64 = XR_NULL_HANDLE;
                let mut r = pfn_create_swapchain(session, &sc_ci, &mut sc_handle);
                if r < 0 || sc_handle == XR_NULL_HANDLE {
                    // Fallback without TRANSFER_DST_BIT (D3D12 color targets still allow COPY_DEST).
                    sc_ci.usage_flags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT;
                    r = pfn_create_swapchain(session, &sc_ci, &mut sc_handle);
                }
                if r < 0 || sc_handle == XR_NULL_HANDLE {
                    return Err(format!("create_swapchain_err={r}"));
                }

                let mut img_count: u32 = 0;
                let ir1 = pfn_enum_images(sc_handle, 0, &mut img_count, core::ptr::null_mut());
                if ir1 < 0 || img_count == 0 || img_count > 16 {
                    let _ = pfn_destroy_swapchain(sc_handle);
                    return Err(format!("enum_images_count_err={ir1}(n={img_count})"));
                }
                let mut raw_imgs = vec![
                    XrSwapchainImageD3D12KHR {
                        ty: XR_TYPE_SWAPCHAIN_IMAGE_D3D12_KHR,
                        next: core::ptr::null_mut(),
                        texture: core::ptr::null_mut(),
                    };
                    img_count as usize
                ];
                let mut out_imgs: u32 = 0;
                let ir2 = pfn_enum_images(
                    sc_handle,
                    img_count,
                    &mut out_imgs,
                    raw_imgs.as_mut_ptr(),
                );
                if ir2 < 0 || out_imgs == 0 {
                    let _ = pfn_destroy_swapchain(sc_handle);
                    return Err(format!("enum_images_err={ir2}"));
                }
                let mut texs = Vec::with_capacity(out_imgs as usize);
                for img in &raw_imgs[..(out_imgs as usize).min(raw_imgs.len())] {
                    texs.push(img.texture);
                }
                Ok(EyeSwapchain {
                    handle: sc_handle,
                    images: texs,
                    width: sc_w,
                    height: sc_h,
                    last_image_rect: XrRect2Di {
                        offset: XrOffset2Di { x: 0, y: 0 },
                        extent: XrExtent2Di {
                            width: sc_w as i32,
                            height: sc_h as i32,
                        },
                    },
                    last_true_fov: None,
                })
            };

            let left_eye = match create_swapchain(eye_w, eye_h) {
                Ok(e) => e,
                Err(msg) => {
                    let _ = pfn_destroy_space(local_space);
                    let _ = pfn_destroy_session(session);
                    return fail_inst(false, msg);
                }
            };
            let right_eye = match create_swapchain(eye_w, eye_h) {
                Ok(e) => e,
                Err(msg) => {
                    let _ = pfn_destroy_swapchain(left_eye.handle);
                    let _ = pfn_destroy_space(local_space);
                    let _ = pfn_destroy_session(session);
                    return fail_inst(false, msg);
                }
            };

            // 7b. Screen View swapchain is now allocated lazily on first use (saves 25-100+ MB VRAM
            //     during normal play when Screen View and HUD Panels are not shown).
            let screen: Option<EyeSwapchain> = None;

            // 8. Create our own D3D12 copy CommandAllocator + CommandList + Fence + Event.
            let Some(cmd_alloc) = device_create_command_allocator(device) else {
                if let Some(ref sc) = screen {
                    let _ = pfn_destroy_swapchain(sc.handle);
                }
                let _ = pfn_destroy_swapchain(right_eye.handle);
                let _ = pfn_destroy_swapchain(left_eye.handle);
                let _ = pfn_destroy_space(local_space);
                let _ = pfn_destroy_session(session);
                return fail_inst(false, String::from("d3d12_alloc_err"));
            };
            let Some(cmd_list) = device_create_command_list(device, cmd_alloc) else {
                com_release(cmd_alloc);
                if let Some(ref sc) = screen {
                    let _ = pfn_destroy_swapchain(sc.handle);
                }
                let _ = pfn_destroy_swapchain(right_eye.handle);
                let _ = pfn_destroy_swapchain(left_eye.handle);
                let _ = pfn_destroy_space(local_space);
                let _ = pfn_destroy_session(session);
                return fail_inst(false, String::from("d3d12_cmdlist_err"));
            };
            let _ = cmd_list_close(cmd_list);

            let Some(fence) = device_create_fence(device) else {
                com_release(cmd_list);
                com_release(cmd_alloc);
                if let Some(ref sc) = screen {
                    let _ = pfn_destroy_swapchain(sc.handle);
                }
                let _ = pfn_destroy_swapchain(right_eye.handle);
                let _ = pfn_destroy_swapchain(left_eye.handle);
                let _ = pfn_destroy_space(local_space);
                let _ = pfn_destroy_session(session);
                return fail_inst(false, String::from("d3d12_fence_err"));
            };
            let fence_event = create_event(core::ptr::null(), 0, 0, core::ptr::null());
            if fence_event.is_null() {
                com_release(fence);
                com_release(cmd_list);
                com_release(cmd_alloc);
                if let Some(ref sc) = screen {
                    let _ = pfn_destroy_swapchain(sc.handle);
                }
                let _ = pfn_destroy_swapchain(right_eye.handle);
                let _ = pfn_destroy_swapchain(left_eye.handle);
                let _ = pfn_destroy_space(local_space);
                let _ = pfn_destroy_session(session);
                return fail_inst(false, String::from("win32_event_err"));
            }

            // 8b. VIEW reference space for head-locked HUD panels (optional).
            let view_ci = XrReferenceSpaceCreateInfo {
                ty: XR_TYPE_REFERENCE_SPACE_CREATE_INFO,
                next: core::ptr::null(),
                reference_space_type: XR_REFERENCE_SPACE_TYPE_VIEW,
                pose_in_reference_space: XrPosef::IDENTITY,
            };
            let mut view_space: u64 = XR_NULL_HANDLE;
            if pfn_create_ref_space(session, &view_ci, &mut view_space) < 0 {
                view_space = XR_NULL_HANDLE;
            }

            EYE_WIDTH.store(eye_w, Ordering::Release);
            EYE_HEIGHT.store(eye_h, Ordering::Release);
            STAGE_BITS.fetch_or(STAGE_SWAPCHAIN_OK, Ordering::Release);
            XR_STATE.store(XR_SESSION_STATE_IDLE, Ordering::Release);

            let fmt_compat = formats_copy_compatible(bb_fmt, chosen_fmt as u32);
            viper::log!(
                "viper-vr[d3d12]: XR_KHR_D3D12_enable session ready (runtime={}, vdxr={}, rec_eye={}x{}, alloc_eye={}x{}, bb={}x{}, bb_fmt={}, xr_fmt={}, compat={}, xr_fmts={:?}, imgs={}/{})",
                runtime_name,
                is_vdxr,
                rec_eye_w,
                rec_eye_h,
                eye_w,
                eye_h,
                bb_w,
                bb_h,
                bb_fmt,
                chosen_fmt,
                fmt_compat,
                supported_fmts,
                left_eye.images.len(),
                right_eye.images.len()
            );
            if !fmt_compat {
                viper::log!(
                    "viper-vr[d3d12]: WARNING: backbuffer fmt {} is NOT CopyTextureRegion-compatible with OpenXR swapchain fmt {} (supported={:?}); headset will not receive frames until format matches!",
                    bb_fmt,
                    chosen_fmt,
                    supported_fmts
                );
            } else if matches!(
                (bb_fmt, chosen_fmt as u32),
                (DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM)
                    | (DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM)
            ) {
                viper::log!(
                    "viper-vr[d3d12]: WARNING: OpenXR runtime did not offer _SRGB for bb_fmt={}; linear UNORM fallback may appear washed-out/hazy",
                    bb_fmt
                );
            }

            let mut active = Self {
                instance,
                session,
                local_space,
                gipa,
                motion: None,
                motion_failed: false,
                view_space,
                eyes: [left_eye, right_eye],
                rec_eye_w,
                rec_eye_h,
                chosen_fmt,
                screen,
                screen_failed: false,
                screen_pose: None,
                screen_was_on: false,
                hud_rect: None,
                hud_anchor: None,
                hud_layer: None,
                hud_layer_desc: PlaneDesc { format: 0, width: 0, height: 0 },
                hud_layer_failed: false,
                hud_layer_ready: false,
                hud_layer_live: false,
                xr_formats: supported_fmts.to_vec(),
                frame_tracker: AerFrameTracker::new(),
                session_state: XR_SESSION_STATE_IDLE,
                session_begun: false,
                begin_retry_cd: 0,
                frame_err_cd: 0,
                last_frame_err: 0,
                logged_first_frame: false,
                logged_fmt_mismatch: false,
                event_buf: Box::new(XrEventDataBuffer {
                    ty: XR_TYPE_EVENT_DATA_BUFFER,
                    next: core::ptr::null(),
                    varying: [0u8; 4000],
                }),
                cmd_alloc,
                cmd_list,
                fence,
                fence_event,
                fence_val: 0,
                wait_for_single_object,
                close_handle,
                pfn_destroy_instance,
                pfn_destroy_session,
                pfn_begin_session,
                pfn_end_session,
                pfn_destroy_space,
                pfn_destroy_swapchain,
                pfn_create_swapchain,
                pfn_enum_images,
                pfn_acquire_image,
                pfn_wait_image,
                pfn_release_image,
                pfn_wait_frame,
                pfn_begin_frame,
                pfn_end_frame,
                pfn_locate_views,
                pfn_poll_event,
            };

            let _ = active.drain_events();
            Ok(active)
        }

        unsafe fn drain_events(&mut self) -> bool {
            for _ in 0..64 {
                self.event_buf.ty = XR_TYPE_EVENT_DATA_BUFFER;
                self.event_buf.next = core::ptr::null();
                let res = (self.pfn_poll_event)(self.instance, &mut *self.event_buf);
                if res == XR_EVENT_UNAVAILABLE || res < 0 {
                    break;
                }
                if res == XR_SUCCESS {
                    if self.event_buf.ty == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING {
                        return false;
                    }
                    if self.event_buf.ty == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED {
                        let ev = &*(&*self.event_buf as *const XrEventDataBuffer
                            as *const XrEventDataSessionStateChanged);
                        let prev = self.session_state;
                        self.session_state = ev.state;
                        XR_STATE.store(ev.state, Ordering::Release);
                        viper::log!(
                            "viper-vr[d3d12]: session state {} -> {}",
                            xr_session_state_name(prev),
                            xr_session_state_name(ev.state)
                        );
                        match ev.state {
                            XR_SESSION_STATE_READY => {
                                if !self.session_begun {
                                    let bi = XrSessionBeginInfo {
                                        ty: XR_TYPE_SESSION_BEGIN_INFO,
                                        next: core::ptr::null(),
                                        primary_view_configuration_type:
                                            XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,
                                    };
                                    let br = (self.pfn_begin_session)(self.session, &bi);
                                    if br >= 0 || br == XR_ERROR_SESSION_RUNNING {
                                        self.session_begun = true;
                                        STAGE_BITS.fetch_or(
                                            STAGE_XR_SESSION_RUNNING,
                                            Ordering::Release,
                                        );
                                        viper::log!("viper-vr[d3d12]: xrBeginSession(PRIMARY_STEREO) ok");
                                    } else {
                                        viper::log!(
                                            "viper-vr[d3d12]: xrBeginSession failed (res={})",
                                            br
                                        );
                                    }
                                }
                            }
                            XR_SESSION_STATE_SYNCHRONIZED
                            | XR_SESSION_STATE_VISIBLE
                            | XR_SESSION_STATE_FOCUSED => {
                                self.session_begun = true;
                                STAGE_BITS.fetch_or(STAGE_XR_SESSION_RUNNING, Ordering::Release);
                            }
                            XR_SESSION_STATE_STOPPING => {
                                if self.session_begun {
                                    let _ = (self.pfn_end_session)(self.session);
                                    self.session_begun = false;
                                }
                                STAGE_BITS.fetch_and(!STAGE_XR_SESSION_RUNNING, Ordering::Release);
                            }
                            XR_SESSION_STATE_EXITING | XR_SESSION_STATE_LOSS_PENDING => {
                                return false;
                            }
                            _ => {}
                        }
                    }
                }
            }
            true
        }

        unsafe fn wait_gpu_copy(&self, timeout_ms: u32) {
            if self.fence_val == 0 || self.fence.is_null() {
                return;
            }
            if fence_completed_value(self.fence) < self.fence_val {
                let _ = fence_set_event(self.fence, self.fence_val, self.fence_event);
                let _ = (self.wait_for_single_object)(self.fence_event, timeout_ms);
            }
        }

        #[allow(clippy::too_many_arguments)]
        unsafe fn copy_backbuffer_to_eyes(
            &mut self,
            queue: *mut c_void,
            backbuffer: *mut c_void,
            targets: &[(usize, u32)],
            use_stereo_convergence: bool,
            ipd_mm: u32,
            depth_scale: f32,
            hud_target: Option<(*mut c_void, u32, u32)>,
            hud_layer_copy: Option<(*mut c_void, *mut c_void, u32, u32)>,
        ) -> bool {
            if targets.is_empty() || backbuffer.is_null() {
                return false;
            }
            let src_desc = resource_get_desc(backbuffer);
            let src_w = src_desc.width.min(u32::MAX as u64) as u32;
            let src_h = src_desc.height;
            let xr_fmt = XR_SWAPCHAIN_FMT.load(Ordering::Relaxed) as u32;
            if !formats_copy_compatible(src_desc.format, xr_fmt) {
                if !self.logged_fmt_mismatch {
                    self.logged_fmt_mismatch = true;
                    viper::log!(
                        "viper-vr[d3d12]: skipping copy due to incompatible formats (src={}, xr={})",
                        src_desc.format,
                        xr_fmt
                    );
                }
                return false;
            }

            // Wait for our previous frame's copy command list to finish before resetting allocator.
            self.wait_gpu_copy(100);

            if cmd_alloc_reset(self.cmd_alloc) < 0 {
                return false;
            }
            if cmd_list_reset(self.cmd_list, self.cmd_alloc) < 0 {
                return false;
            }

            // Build pre-copy barriers (backbuffer + 1 or 2 eye textures).
            let mut pre_barriers = [D3D12ResourceBarrier {
                type_: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                flags: 0,
                transition: D3D12ResourceTransitionBarrier {
                    resource: core::ptr::null_mut(),
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: 0,
                    state_after: 0,
                },
            }; 6];
            let mut post_barriers = pre_barriers;
            let mut b_count = 0usize;

            pre_barriers[b_count].transition = D3D12ResourceTransitionBarrier {
                resource: backbuffer,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: D3D12_RESOURCE_STATE_COMMON_PRESENT,
                state_after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            };
            post_barriers[b_count].transition = D3D12ResourceTransitionBarrier {
                resource: backbuffer,
                subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                state_before: D3D12_RESOURCE_STATE_COPY_SOURCE,
                state_after: D3D12_RESOURCE_STATE_COMMON_PRESENT,
            };
            b_count += 1;

            let mut copy_ops: [(usize, *mut c_void, CopyRegion, XrRect2Di, Option<XrFovf>); 2] = [(
                0,
                core::ptr::null_mut(),
                CopyRegion {
                    src_box: D3D12Box::default(),
                    dst_x: 0,
                    dst_y: 0,
                },
                XrRect2Di::default(),
                None,
            ); 2];
            let mut copy_count = 0usize;

            for &(eye_idx, img_idx) in targets {
                let eye = &self.eyes[eye_idx];
                let Some(&dst_tex) = eye.images.get(img_idx as usize) else {
                    continue;
                };
                if dst_tex.is_null() {
                    continue;
                }
                let conv_px = if use_stereo_convergence {
                    if let Some((base_reg, _)) = compute_vr_copy_and_subimage_for_aspect(
                        src_w,
                        src_h,
                        eye.width,
                        eye.height,
                        self.rec_eye_w,
                        self.rec_eye_h,
                        0,
                        0,
                    ) {
                        let copy_w = base_reg.src_box.right.saturating_sub(base_reg.src_box.left);
                        let max_margin = base_reg
                            .src_box
                            .left
                            .min(src_w.saturating_sub(base_reg.src_box.right));
                        compute_stereo_convergence_px(copy_w, max_margin, ipd_mm, depth_scale)
                    } else {
                        0
                    }
                } else {
                    0
                };
                let game_vfov = (GAME_VFOV_X100.load(Ordering::Relaxed) as f32) * 0.01;
                let true_size = TRUE_SIZE_ENABLED.load(Ordering::Relaxed)
                    && true_size_fov(game_vfov, src_h, 2, 2).is_some();
                // Comfort Screen shows the whole picture, so it copies it like True Size does.
                let regions = if true_size || comfort_scale().is_some() {
                    compute_true_size_copy_and_subimage(
                        src_w, src_h, eye.width, eye.height, eye_idx, conv_px,
                    )
                } else {
                    compute_vr_copy_and_subimage_for_aspect(
                        src_w,
                        src_h,
                        eye.width,
                        eye.height,
                        self.rec_eye_w,
                        self.rec_eye_h,
                        eye_idx,
                        conv_px,
                    )
                };
                let Some((region, sub_rect)) = regions else {
                    continue;
                };
                let layer_fov = if true_size {
                    true_size_fov(
                        game_vfov,
                        src_h,
                        region.src_box.right - region.src_box.left,
                        region.src_box.bottom - region.src_box.top,
                    )
                } else {
                    None
                };
                pre_barriers[b_count].transition = D3D12ResourceTransitionBarrier {
                    resource: dst_tex,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                    state_after: D3D12_RESOURCE_STATE_COPY_DEST,
                };
                post_barriers[b_count].transition = D3D12ResourceTransitionBarrier {
                    resource: dst_tex,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                    state_after: D3D12_RESOURCE_STATE_RENDER_TARGET,
                };
                b_count += 1;
                copy_ops[copy_count] = (eye_idx, dst_tex, region, sub_rect, layer_fov);
                copy_count += 1;
            }

            if copy_count == 0 {
                let _ = cmd_list_close(self.cmd_list);
                return false;
            }

            // HUD in View: the whole picture into the screen swapchain, in the same list, so the
            // HUD panels cost one more copy and no extra GPU wait.
            let hud_op = hud_target
                .filter(|&(tex, _, _)| !tex.is_null())
                .and_then(|(tex, w, h)| compute_copy_region(src_w, src_h, w, h).map(|r| (tex, r)));
            if let Some((tex, _)) = hud_op {
                pre_barriers[b_count].transition = D3D12ResourceTransitionBarrier {
                    resource: tex,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_RENDER_TARGET,
                    state_after: D3D12_RESOURCE_STATE_COPY_DEST,
                };
                post_barriers[b_count].transition = D3D12ResourceTransitionBarrier {
                    resource: tex,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                    state_after: D3D12_RESOURCE_STATE_RENDER_TARGET,
                };
                b_count += 1;
            }

            // HUD layer: the HUD plane copy (premultiplied RGBA, whole texture) into the HUD layer
            // swapchain image, in the same list as the eyes.
            let layer_op = hud_layer_copy.filter(|&(src, dst, _, _)| !src.is_null() && !dst.is_null());
            if let Some((src, dst, _, _)) = layer_op {
                pre_barriers[b_count] = transition(src, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
                post_barriers[b_count] = transition(src, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
                b_count += 1;
                pre_barriers[b_count] = transition(dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST);
                post_barriers[b_count] = transition(dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET);
                b_count += 1;
            }

            cmd_list_resource_barriers(self.cmd_list, &pre_barriers[..b_count]);

            if let Some((src, dst, w, h)) = layer_op {
                cmd_list_copy_texture_region(self.cmd_list, &sub0(dst), 0, 0, &sub0(src), &full_box(w, h));
            }

            let src_loc = D3D12TextureCopyLocation {
                resource: backbuffer,
                type_: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                _pad0: 0,
                subresource_index: 0,
                _union_pad: [0; 7],
            };
            for &(eye_idx, dst_tex, region, sub_rect, layer_fov) in &copy_ops[..copy_count] {
                let dst_loc = D3D12TextureCopyLocation {
                    resource: dst_tex,
                    type_: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    _pad0: 0,
                    subresource_index: 0,
                    _union_pad: [0; 7],
                };
                cmd_list_copy_texture_region(
                    self.cmd_list,
                    &dst_loc,
                    region.dst_x,
                    region.dst_y,
                    &src_loc,
                    &region.src_box,
                );
                self.eyes[eye_idx].last_image_rect = sub_rect;
                self.eyes[eye_idx].last_true_fov = layer_fov;
            }
            self.hud_rect = None;
            if let Some((tex, region)) = hud_op {
                let dst_loc = D3D12TextureCopyLocation {
                    resource: tex,
                    type_: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    _pad0: 0,
                    subresource_index: 0,
                    _union_pad: [0; 7],
                };
                cmd_list_copy_texture_region(
                    self.cmd_list,
                    &dst_loc,
                    region.dst_x,
                    region.dst_y,
                    &src_loc,
                    &region.src_box,
                );
                self.hud_rect = Some(XrRect2Di {
                    offset: XrOffset2Di { x: region.dst_x as i32, y: region.dst_y as i32 },
                    extent: XrExtent2Di {
                        width: (region.src_box.right - region.src_box.left) as i32,
                        height: (region.src_box.bottom - region.src_box.top) as i32,
                    },
                });
            }

            cmd_list_resource_barriers(self.cmd_list, &post_barriers[..b_count]);

            if cmd_list_close(self.cmd_list) < 0 {
                return false;
            }

            // Execute directly via original ExecuteCommandLists (no hook re-entry).
            let orig_exec = ORIG_EXECUTE_COMMAND_LISTS.load(Ordering::Acquire);
            if orig_exec == 0 {
                return false;
            }
            let exec: ExecuteCommandListsFn = core::mem::transmute(orig_exec);
            let list_ptr = self.cmd_list;
            exec(queue, 1, &list_ptr);

            self.fence_val = self.fence_val.wrapping_add(1);
            let _ = queue_signal(queue, self.fence, self.fence_val);
            true
        }

        /// Motion controllers for an add-on: creates the action set the first time one asks, then
        /// syncs it and publishes the controllers with this frame's head pose. Does nothing (and
        /// creates nothing) while no add-on wants them.
        unsafe fn sample_motion(&mut self, frame_state: &XrFrameState, views_ok: bool, views: &[XrView]) {
            use crate::motion_input as mi;
            let now = viper_rt::sys::now_ms();
            if !mi::wanted(now) {
                return;
            }
            let Some(block) = mi::block() else { return };
            if self.motion.is_none() {
                if self.motion_failed {
                    return;
                }
                match mi::XrControllers::create(self.gipa, self.instance, self.session) {
                    Ok(m) => {
                        viper::log!("viper-vr[d3d12]: motion controllers attached for an add-on");
                        self.motion = Some(m);
                        block.status.store(mi::S_RUNNING, Ordering::Release);
                    }
                    Err(e) => {
                        viper::log!("viper-vr[d3d12]: motion controllers unavailable: {}", e);
                        self.motion_failed = true;
                        block.status.store(mi::S_FAILED, Ordering::Release);
                        return;
                    }
                }
            }
            let head = if views_ok {
                let mut poses = [XrPosef::IDENTITY; 2];
                let n = views.len().min(2);
                for (dst, v) in poses.iter_mut().zip(views) {
                    *dst = v.pose;
                }
                center_eye_pose(&poses[..n]).map(|c| mi::Pose {
                    p: [c.position.x, c.position.y, c.position.z],
                    q: [c.orientation.x, c.orientation.y, c.orientation.z, c.orientation.w],
                })
            } else {
                None
            };
            if let Some(m) = &self.motion {
                let snap = m.sample(self.session, self.local_space, frame_state.predicted_display_time, head);
                block.write(&snap, now);
            }
        }

        fn log_frame_err(&mut self, stage: &str, code: i32) {
            if code != self.last_frame_err || self.frame_err_cd == 0 {
                self.last_frame_err = code;
                self.frame_err_cd = 300;
                viper::log!(
                    "viper-vr[d3d12]: {} failed (res={}, state={})",
                    stage,
                    code,
                    xr_session_state_name(self.session_state)
                );
            }
        }

        /// Lazily allocates the Screen View / HUD Panels swapchain on first use (saves VRAM
        /// during normal play when neither Screen View nor HUD Panels are active).
        unsafe fn ensure_screen_swapchain(&mut self, swapchain: *mut c_void) -> bool {
            if self.screen.is_some() {
                return true;
            }
            if self.screen_failed {
                return false;
            }
            let Some(d) = swapchain_get_desc1(swapchain)
                .filter(|d| (64..=4096).contains(&d.width) && (64..=4096).contains(&d.height))
            else {
                return false;
            };
            let w = d.width & !1;
            let h = d.height & !1;
            match self.create_color_swapchain(w, h, self.chosen_fmt) {
                Ok(sc) => {
                    viper::log!(
                        "viper-vr[d3d12]: lazy Screen View swapchain {}x{} fmt {} ({} images)",
                        w,
                        h,
                        self.chosen_fmt,
                        sc.images.len()
                    );
                    self.screen = Some(sc);
                    true
                }
                Err(msg) => {
                    self.screen_failed = true;
                    viper::log!("viper-vr[d3d12]: Screen View unavailable ({msg})");
                    false
                }
            }
        }

        unsafe fn submit_frame(
            &mut self,
            swapchain: *mut c_void,
            queue: *mut c_void,
            aer_mode: bool,
        ) -> FrameResult {
            if self.frame_err_cd > 0 {
                self.frame_err_cd -= 1;
            }
            if !self.drain_events() {
                return FrameResult::Lost;
            }
            if !self.session_begun {
                // Retry xrBeginSession if session is READY and the initial attempt failed (e.g.
                // headset waking up on Meta Quest Link / SteamVR).
                if self.session_state == XR_SESSION_STATE_READY {
                    if self.begin_retry_cd == 0 {
                        self.begin_retry_cd = 60;
                        let bi = XrSessionBeginInfo {
                            ty: XR_TYPE_SESSION_BEGIN_INFO,
                            next: core::ptr::null(),
                            primary_view_configuration_type:
                                XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,
                        };
                        let br = (self.pfn_begin_session)(self.session, &bi);
                        if br >= 0 || br == XR_ERROR_SESSION_RUNNING {
                            self.session_begun = true;
                            STAGE_BITS.fetch_or(STAGE_XR_SESSION_RUNNING, Ordering::Release);
                            viper::log!("viper-vr[d3d12]: xrBeginSession(PRIMARY_STEREO) retry ok");
                        } else {
                            self.log_frame_err("xrBeginSession", br);
                        }
                    } else {
                        self.begin_retry_cd -= 1;
                    }
                }
                if !self.session_begun {
                    return FrameResult::Idle;
                }
            }
            if !matches!(
                self.session_state,
                XR_SESSION_STATE_READY
                    | XR_SESSION_STATE_SYNCHRONIZED
                    | XR_SESSION_STATE_VISIBLE
                    | XR_SESSION_STATE_FOCUSED
            ) {
                return FrameResult::Idle;
            }

            // 1. xrWaitFrame
            let wait_info = XrFrameWaitInfo {
                ty: XR_TYPE_FRAME_WAIT_INFO,
                next: core::ptr::null(),
            };
            let mut frame_state = XrFrameState {
                ty: XR_TYPE_FRAME_STATE,
                next: core::ptr::null_mut(),
                predicted_display_time: 0,
                predicted_display_period: 0,
                should_render: 0,
            };
            let wait_res = (self.pfn_wait_frame)(self.session, &wait_info, &mut frame_state);
            if wait_res < 0 {
                self.log_frame_err("xrWaitFrame", wait_res);
                return FrameResult::Idle;
            }

            // 2. xrBeginFrame
            let begin_info = XrFrameBeginInfo {
                ty: XR_TYPE_FRAME_BEGIN_INFO,
                next: core::ptr::null(),
            };
            let begin_res = (self.pfn_begin_frame)(self.session, &begin_info);
            if begin_res < 0 {
                self.log_frame_err("xrBeginFrame", begin_res);
                return FrameResult::Idle;
            }

            // 3. xrLocateViews (PRIMARY_STEREO in LOCAL space) -> live 6DOF head pose!
            let loc_info = XrViewLocateInfo {
                ty: XR_TYPE_VIEW_LOCATE_INFO,
                next: core::ptr::null(),
                view_configuration_type: XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,
                display_time: frame_state.predicted_display_time,
                space: self.local_space,
            };
            let mut view_state = XrViewState {
                ty: XR_TYPE_VIEW_STATE,
                next: core::ptr::null_mut(),
                view_state_flags: 0,
            };
            let mut views = [
                XrView {
                    ty: XR_TYPE_VIEW,
                    next: core::ptr::null_mut(),
                    pose: XrPosef::IDENTITY,
                    fov: XrFovf::default(),
                };
                2
            ];
            let mut view_count: u32 = 0;
            let loc_res = (self.pfn_locate_views)(
                self.session,
                &loc_info,
                &mut view_state,
                2,
                &mut view_count,
                views.as_mut_ptr(),
            );
            if loc_res < 0 {
                self.log_frame_err("xrLocateViews", loc_res);
            }

            if loc_res >= 0 && view_count >= 1 {
                let n = (view_count as usize).min(2);
                let poses = [views[0].pose, views[1].pose];
                if let Some(center) = center_eye_pose(&poses[..n]) {
                    let (q, raw_opt) = evaluate_xr_pose(center, view_state.view_state_flags);
                    if let (
                        XrPoseQuality::Tracked | XrPoseQuality::ValidUntrackedLive,
                        Some(raw),
                    ) = (q, raw_opt)
                    {
                        publish_pose(
                            raw,
                            view_state.view_state_flags,
                            q == XrPoseQuality::Tracked,
                            center.orientation,
                        );
                        // Drive GTA VI's native first-person camera directly on every Present
                        // frame (60–90 Hz) — completely bypassing VIper's ~4 Hz ThreadGate!
                        if NATIVE_LOOK_ENABLED.load(Ordering::Acquire) {
                            let sens = (NATIVE_LOOK_SENS_X100.load(Ordering::Relaxed) as f32) * 0.01;
                            apply_native_look_pose(raw.yaw_rad, raw.pitch_rad, sens);
                        }
                    }
                }
            }

            // 3a. Motion controllers, only while an add-on wants them (see `motion_input`).
            self.sample_motion(&frame_state, loc_res >= 0 && view_count >= 1, &views[..(view_count as usize).min(2)]);

            // 3b. Screen View: the whole game picture on a flat screen (menus, map, HUD).
            let screen_wanted = SCREEN_VIEW_ON.load(Ordering::Acquire);
            let screen_on = screen_wanted && self.ensure_screen_swapchain(swapchain);
            if screen_on && frame_state.should_render != 0 && loc_res >= 0 && view_count >= 1 {
                let reanchor = SCREEN_REANCHOR.swap(false, Ordering::AcqRel);
                if !self.screen_was_on || reanchor || self.screen_pose.is_none() {
                    let n = (view_count as usize).min(2);
                    let poses = [views[0].pose, views[1].pose];
                    if let Some(center) = center_eye_pose(&poses[..n]) {
                        self.screen_pose = Some(screen_quad_pose(center, SCREEN_DISTANCE_M));
                    }
                }
                self.screen_was_on = true;
                if let Some(pose) = self.screen_pose {
                    match self.submit_screen(swapchain, queue, &frame_state, pose) {
                        ScreenSubmitOutcome::Submitted => return FrameResult::Submitted,
                        ScreenSubmitOutcome::EndFrameFailed => return FrameResult::Idle,
                        ScreenSubmitOutcome::FallbackBeforeEndFrame => {}
                    }
                }
            } else if !screen_wanted {
                self.screen_was_on = false;
            }

            // 4. Render / submit swapchains if runtime wants a frame and we have 2 valid stereo views.
            let views_pose_valid = loc_res >= 0
                && view_count == 2
                && (view_state.view_state_flags & XR_VIEW_STATE_ORIENTATION_VALID_BIT) != 0
                && is_valid_xr_quaternion(views[0].pose.orientation)
                && is_valid_xr_quaternion(views[1].pose.orientation);
            let mut submitted_layer = false;
            let mut frame_ended = false;
            if frame_state.should_render != 0 && views_pose_valid {
                let configured_mode =
                    AntiBlurRenderMode::from_u8(ANTI_BLUR_MODE.load(Ordering::Relaxed) as u8);
                let effective_mode = if !aer_mode {
                    AntiBlurRenderMode::MonoCrisp
                } else {
                    configured_mode
                };
                let ipd_mm = STEREO_IPD_MM.load(Ordering::Relaxed);
                let depth_scale =
                    (STEREO_DEPTH_SCALE_X100.load(Ordering::Relaxed) as f32) * 0.01;
                let use_stereo_depth = effective_mode != AntiBlurRenderMode::MonoCrisp;
                let use_convergence =
                    use_stereo_depth && STEREO_CONVERGENCE_ENABLED.load(Ordering::Relaxed);

                let scaled_poses = if use_stereo_depth {
                    scale_stereo_view_poses([views[0].pose, views[1].pose], ipd_mm, depth_scale)
                } else {
                    [views[0].pose, views[1].pose]
                };

                let plan = self.frame_tracker.plan_eyes(effective_mode);
                AER_NEXT_EYE_RIGHT.store(self.frame_tracker.aer_eye_phase, Ordering::Release);

                let eye_indices: &[usize] = match plan {
                    EyeRenderPlan::ReprojectOnly => &[],
                    EyeRenderPlan::Single(0) => &[0],
                    EyeRenderPlan::Single(_) => &[1],
                    EyeRenderPlan::Both => &[0, 1],
                };

                if !eye_indices.is_empty() {
                    let bb_idx = swapchain3_current_backbuffer_index(swapchain);
                    if let Some(backbuffer) = swapchain_get_buffer(swapchain, bb_idx) {
                        let acq_info = XrSwapchainImageAcquireInfo {
                            ty: XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO,
                            next: core::ptr::null(),
                        };
                        let wait_img_info = XrSwapchainImageWaitInfo {
                            ty: XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO,
                            next: core::ptr::null(),
                            timeout: XR_WAIT_IMAGE_TIMEOUT_NS,
                        };
                        let rel_info = XrSwapchainImageReleaseInfo {
                            ty: XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO,
                            next: core::ptr::null(),
                        };

                        let mut acquired: [(usize, u32); 2] = [(0, 0); 2];
                        let mut acq_count = 0usize;

                        for &eye_idx in eye_indices {
                            let sc = self.eyes[eye_idx].handle;
                            let mut img_idx: u32 = 0;
                            let ar = (self.pfn_acquire_image)(sc, &acq_info, &mut img_idx);
                            if ar >= 0 {
                                let wr = (self.pfn_wait_image)(sc, &wait_img_info);
                                if wr >= 0 {
                                    acquired[acq_count] = (eye_idx, img_idx);
                                    acq_count += 1;
                                } else {
                                    self.log_frame_err("xrWaitSwapchainImage", wr);
                                    let _ = (self.pfn_release_image)(sc, &rel_info);
                                }
                            } else {
                                self.log_frame_err("xrAcquireSwapchainImage", ar);
                            }
                        }

                        // HUD layer: this frame's planes, if the runtime composited them
                        // and the HUD layer swapchain can take the HUD plane.
                        let xr_fmt = XR_SWAPCHAIN_FMT.load(Ordering::Relaxed) as u32;
                        let layer_planes = current_frame_planes()
                            .filter(|p| acq_count > 0 && formats_copy_compatible(p.scene_desc.format, xr_fmt));
                        let layer_planes = match layer_planes {
                            Some(p) if self.ensure_hud_layer(p.hud_desc) => Some(p),
                            _ => None,
                        };
                        let mut layer_img: Option<(u64, *mut c_void)> = None;
                        if layer_planes.is_some() {
                            if let Some(sc) = self.hud_layer.as_ref() {
                                let h = sc.handle;
                                let mut idx: u32 = 0;
                                if (self.pfn_acquire_image)(h, &acq_info, &mut idx) >= 0 {
                                    if (self.pfn_wait_image)(h, &wait_img_info) >= 0 {
                                        let tex = sc.images.get(idx as usize).copied().unwrap_or(core::ptr::null_mut());
                                        layer_img = Some((h, tex));
                                    } else {
                                        let _ = (self.pfn_release_image)(h, &rel_info);
                                    }
                                }
                            }
                        }
                        // Without its swapchain image this frame, keep the old path.
                        let layer_planes = layer_planes.filter(|_| layer_img.is_some_and(|(_, t)| !t.is_null()));
                        let source = layer_planes.map(|p| p.scene).unwrap_or(backbuffer);
                        // The Peek panels are the fallback: off while the HUD layer is the path.
                        let panels_allowed = !(hud_layer_path_active() && !self.hud_layer_failed)
                            && layer_planes.is_none();

                        // HUD in View: borrow the Screen View swapchain (lazily allocated on first
                        // use) for a copy of the whole picture.
                        let mut hud_img: Option<(u64, *mut c_void, u32, u32)> = None;
                        if HUD_VIEW_ON.load(Ordering::Acquire)
                            && panels_allowed
                            && acq_count > 0
                            && self.ensure_screen_swapchain(swapchain)
                        {
                            if let Some(sc) = self.screen.as_ref() {
                                let (h, w, ht) = (sc.handle, sc.width, sc.height);
                                let mut idx: u32 = 0;
                                if (self.pfn_acquire_image)(h, &acq_info, &mut idx) >= 0 {
                                    if (self.pfn_wait_image)(h, &wait_img_info) >= 0 {
                                        let tex = sc
                                            .images
                                            .get(idx as usize)
                                            .copied()
                                            .unwrap_or(core::ptr::null_mut());
                                        hud_img = Some((h, tex, w, ht));
                                    } else {
                                        let _ = (self.pfn_release_image)(h, &rel_info);
                                        self.hud_rect = None;
                                    }
                                }
                            }
                        }

                        let copied = self.copy_backbuffer_to_eyes(
                            queue,
                            source,
                            &acquired[..acq_count],
                            use_convergence,
                            ipd_mm,
                            depth_scale,
                            hud_img.map(|(_, tex, w, h)| (tex, w, h)),
                            layer_planes.zip(layer_img).map(|(p, (_, tex))| {
                                (p.hud, tex, p.hud_desc.width, p.hud_desc.height)
                            }),
                        );
                        if let Some((h, _, _, _)) = hud_img {
                            let _ = (self.pfn_release_image)(h, &rel_info);
                            if !copied {
                                self.hud_rect = None;
                            }
                        }
                        if let Some((h, _)) = layer_img {
                            let _ = (self.pfn_release_image)(h, &rel_info);
                            if copied && layer_planes.is_some() {
                                self.hud_layer_ready = true;
                            }
                        }
                        if copied {
                            // Frames without a copy keep the last decision.
                            self.hud_layer_live = layer_planes.is_some();
                        }
                        if !panels_allowed {
                            self.hud_rect = None;
                        }

                        for &(eye_idx, _) in &acquired[..acq_count] {
                            let _ = (self.pfn_release_image)(self.eyes[eye_idx].handle, &rel_info);
                            if copied {
                                let rect = self.eyes[eye_idx].last_image_rect;
                                let fov = comfort_scale()
                                    .and_then(|s| {
                                        comfort_screen_fov(
                                            common_half_tangents(&[views[0].fov, views[1].fov])?,
                                            s,
                                            rect.extent.width.max(0) as u32,
                                            rect.extent.height.max(0) as u32,
                                            self.eyes[eye_idx].last_true_fov,
                                        )
                                    })
                                    .or(self.eyes[eye_idx].last_true_fov)
                                    .unwrap_or(views[eye_idx].fov);
                                self.frame_tracker.record_eye_rendered(
                                    eye_idx,
                                    scaled_poses[eye_idx],
                                    fov,
                                );
                            }
                        }

                        com_release(backbuffer);
                    }
                }

                if self.frame_tracker.ready_for_submission() {
                    let proj_views = [
                        XrCompositionLayerProjectionView {
                            ty: XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW,
                            next: core::ptr::null(),
                            pose: self.frame_tracker.last_rendered_pose[0],
                            fov: self.frame_tracker.last_rendered_fov[0],
                            sub_image: XrSwapchainSubImage {
                                swapchain: self.eyes[0].handle,
                                image_rect: self.eyes[0].last_image_rect,
                                image_array_index: 0,
                            },
                        },
                        XrCompositionLayerProjectionView {
                            ty: XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW,
                            next: core::ptr::null(),
                            pose: self.frame_tracker.last_rendered_pose[1],
                            fov: self.frame_tracker.last_rendered_fov[1],
                            sub_image: XrSwapchainSubImage {
                                swapchain: self.eyes[1].handle,
                                image_rect: self.eyes[1].last_image_rect,
                                image_array_index: 0,
                            },
                        },
                    ];
                    let proj_layer = XrCompositionLayerProjection {
                        ty: XR_TYPE_COMPOSITION_LAYER_PROJECTION,
                        next: core::ptr::null(),
                        layer_flags: 0,
                        space: self.local_space,
                        view_count: 2,
                        views: proj_views.as_ptr(),
                    };
                    let mut layer_ptrs: [*const c_void; 5] = [core::ptr::null(); 5];
                    layer_ptrs[0] = (&proj_layer as *const XrCompositionLayerProjection).cast();
                    let mut layer_count = 1usize;
                    let hud_quads = if self.hud_layer_live && self.hud_layer_ready {
                        [self.hud_layer_quad(&views), None, None, None]
                    } else {
                        self.hud_quads(&views)
                    };
                    for quad in hud_quads.iter().flatten() {
                        layer_ptrs[layer_count] = (quad as *const XrCompositionLayerQuad).cast();
                        layer_count += 1;
                    }
                    let end_info = XrFrameEndInfo {
                        ty: XR_TYPE_FRAME_END_INFO,
                        next: core::ptr::null(),
                        display_time: frame_state.predicted_display_time,
                        environment_blend_mode: XR_ENVIRONMENT_BLEND_MODE_OPAQUE,
                        layer_count: layer_count as u32,
                        layers: layer_ptrs.as_ptr(),
                    };
                    let end_res = (self.pfn_end_frame)(self.session, &end_info);
                    frame_ended = true;
                    if end_res >= 0 {
                        submitted_layer = true;
                        if !self.logged_first_frame {
                            self.logged_first_frame = true;
                            viper::log!(
                                "viper-vr[d3d12]: FIRST NATIVE VR FRAME SUBMITTED TO HEADSET! (eye={}x{}, aer={}, depth={:.2}x)",
                                self.eyes[0].width,
                                self.eyes[0].height,
                                aer_mode,
                                depth_scale
                            );
                        }
                    } else {
                        self.log_frame_err("xrEndFrame(proj)", end_res);
                    }
                }
            }

            if !frame_ended {
                let end_info = XrFrameEndInfo {
                    ty: XR_TYPE_FRAME_END_INFO,
                    next: core::ptr::null(),
                    display_time: frame_state.predicted_display_time,
                    environment_blend_mode: XR_ENVIRONMENT_BLEND_MODE_OPAQUE,
                    layer_count: 0,
                    layers: core::ptr::null(),
                };
                let er = (self.pfn_end_frame)(self.session, &end_info);
                if er < 0 {
                    self.log_frame_err("xrEndFrame(empty)", er);
                }
            }

            if !submitted_layer {
                return FrameResult::Idle;
            }

            FrameResult::Submitted
        }

        /// Creates the HUD layer swapchain for a HUD plane of `desc` (again if the plane size
        /// changed). False if the runtime cannot give one; then the old path stays.
        unsafe fn ensure_hud_layer(&mut self, desc: PlaneDesc) -> bool {
            if self.hud_layer.is_some() && self.hud_layer_desc == desc {
                return true;
            }
            if self.hud_layer_failed {
                return false;
            }
            if let Some(old) = self.hud_layer.take() {
                self.wait_gpu_copy(200);
                let _ = (self.pfn_destroy_swapchain)(old.handle);
                self.hud_layer_ready = false;
                self.hud_layer_live = false;
            }
            let fmt = select_xr_swapchain_format(desc.format, &self.xr_formats)
                .filter(|&f| f > 0 && formats_copy_compatible(desc.format, f as u32));
            let Some(fmt) = fmt else {
                self.hud_layer_failed = true;
                viper::log!("viper-vr[hud]: no OpenXR swapchain format fits the HUD plane (fmt {}); HUD layer unavailable", desc.format);
                return false;
            };
            match self.create_color_swapchain(desc.width, desc.height, fmt) {
                Ok(sc) => {
                    viper::log!(
                        "viper-vr[hud]: HUD layer swapchain {}x{} fmt {} ({} images)",
                        desc.width,
                        desc.height,
                        fmt,
                        sc.images.len()
                    );
                    self.hud_layer = Some(sc);
                    self.hud_layer_desc = desc;
                    true
                }
                Err(e) => {
                    self.hud_layer_failed = true;
                    viper::log!("viper-vr[hud]: HUD layer swapchain failed ({}); HUD layer unavailable", e);
                    false
                }
            }
        }

        unsafe fn create_color_swapchain(&self, w: u32, h: u32, fmt: i64) -> Result<EyeSwapchain, String> {
            let mut sc_ci = XrSwapchainCreateInfo {
                ty: XR_TYPE_SWAPCHAIN_CREATE_INFO,
                next: core::ptr::null(),
                create_flags: 0,
                usage_flags: XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT,
                format: fmt,
                sample_count: 1,
                width: w,
                height: h,
                face_count: 1,
                array_size: 1,
                mip_count: 1,
            };
            let mut handle: u64 = XR_NULL_HANDLE;
            let mut r = (self.pfn_create_swapchain)(self.session, &sc_ci, &mut handle);
            if r < 0 || handle == XR_NULL_HANDLE {
                sc_ci.usage_flags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT;
                r = (self.pfn_create_swapchain)(self.session, &sc_ci, &mut handle);
            }
            if r < 0 || handle == XR_NULL_HANDLE {
                return Err(format!("create_swapchain_err={r}"));
            }
            let mut count: u32 = 0;
            let r1 = (self.pfn_enum_images)(handle, 0, &mut count, core::ptr::null_mut());
            if r1 < 0 || count == 0 || count > 16 {
                let _ = (self.pfn_destroy_swapchain)(handle);
                return Err(format!("enum_images_count_err={r1}(n={count})"));
            }
            let mut raw = vec![
                XrSwapchainImageD3D12KHR {
                    ty: XR_TYPE_SWAPCHAIN_IMAGE_D3D12_KHR,
                    next: core::ptr::null_mut(),
                    texture: core::ptr::null_mut(),
                };
                count as usize
            ];
            let mut out: u32 = 0;
            let r2 = (self.pfn_enum_images)(handle, count, &mut out, raw.as_mut_ptr());
            if r2 < 0 || out == 0 {
                let _ = (self.pfn_destroy_swapchain)(handle);
                return Err(format!("enum_images_err={r2}"));
            }
            let images = raw[..(out as usize).min(raw.len())].iter().map(|i| i.texture).collect();
            Ok(EyeSwapchain {
                handle,
                images,
                width: w,
                height: h,
                last_image_rect: XrRect2Di {
                    offset: XrOffset2Di { x: 0, y: 0 },
                    extent: XrExtent2Di { width: w as i32, height: h as i32 },
                },
                last_true_fov: None,
            })
        }

        /// Where the HUD sits: the VIEW space (Follow Head) or the Fixed Ahead anchor, shared by
        /// the HUD layer and the HUD panels. `None` if no head pose is known yet.
        fn hud_space_and_base(&mut self, views: &[XrView; 2], reanchor: bool) -> Option<(u64, XrPosef)> {
            let head = center_eye_pose(&[views[0].pose, views[1].pose]);
            let place = HUD_PLACE.load(Ordering::Relaxed);
            if place == HUD_PLACE_FIXED {
                if reanchor || self.hud_anchor.is_none() {
                    self.hud_anchor = head.map(hud_anchor_pose);
                }
                self.hud_anchor.map(|a| (self.local_space, a))
            } else if place == HUD_PLACE_LAGGED {
                // At the head, turned part of the way toward where it looks each frame.
                let h = head?;
                let q = match self.hud_anchor.filter(|_| !reanchor) {
                    Some(prev) => hud_follow_step(prev.orientation, h.orientation, HUD_FOLLOW_ALPHA),
                    None => h.orientation,
                };
                let a = XrPosef { orientation: q, position: h.position };
                self.hud_anchor = Some(a);
                Some((self.local_space, a))
            } else {
                self.hud_anchor = None;
                if self.view_space != XR_NULL_HANDLE {
                    Some((self.view_space, XrPosef::IDENTITY))
                } else {
                    head.map(|h| (self.local_space, h))
                }
            }
        }

        /// HUD layer: the whole HUD plane as one quad straight ahead (HUD Size sets its width,
        /// HUD Placement where it stays), blended with its premultiplied alpha.
        fn hud_layer_quad(&mut self, views: &[XrView; 2]) -> Option<XrCompositionLayerQuad> {
            let reanchor = HUD_REANCHOR.swap(false, Ordering::AcqRel);
            let sc_handle = self.hud_layer.as_ref()?.handle;
            let d = self.hud_layer_desc;
            let (space, base) = self.hud_space_and_base(views, reanchor)?;
            let hfov = (HUD_HFOV_X100.load(Ordering::Relaxed) as f32) * 0.01;
            let dist = hud_distance();
            let (w, h) = hud_layer_quad_size(hfov, dist, d.width, d.height);
            Some(XrCompositionLayerQuad {
                ty: XR_TYPE_COMPOSITION_LAYER_QUAD,
                next: core::ptr::null(),
                layer_flags: XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT,
                space,
                eye_visibility: XR_EYE_VISIBILITY_BOTH,
                sub_image: XrSwapchainSubImage {
                    swapchain: sc_handle,
                    image_rect: XrRect2Di {
                        offset: XrOffset2Di { x: 0, y: 0 },
                        extent: XrExtent2Di { width: d.width as i32, height: d.height as i32 },
                    },
                    image_array_index: 0,
                },
                pose: hud_panel_pose(base, XrVector3f { x: 0.0, y: 0.0, z: -dist }),
                size: XrExtent2Df { width: w, height: h },
            })
        }

        /// HUD in View: the quad layers that show the HUD parts of the last copied picture
        /// inside the comfortable view, head-locked (VIEW space) or fixed ahead (LOCAL space).
        fn hud_quads(&mut self, views: &[XrView; 2]) -> [Option<XrCompositionLayerQuad>; 4] {
            let mut out = [None; 4];
            let reanchor = HUD_REANCHOR.swap(false, Ordering::AcqRel);
            if !HUD_VIEW_ON.load(Ordering::Acquire) {
                self.hud_anchor = None;
                return out;
            }
            let (Some(rect), Some(sc_handle)) = (self.hud_rect, self.screen.as_ref().map(|sc| sc.handle)) else {
                return out;
            };
            let hfov = (HUD_HFOV_X100.load(Ordering::Relaxed) as f32) * 0.01;
            let Some(panels) = hud_panels(rect, hfov, hud_distance()) else {
                return out;
            };
            let Some((space, base)) = self.hud_space_and_base(views, reanchor) else {
                return out;
            };
            for (slot, p) in out.iter_mut().zip(panels.iter()) {
                *slot = Some(XrCompositionLayerQuad {
                    ty: XR_TYPE_COMPOSITION_LAYER_QUAD,
                    next: core::ptr::null(),
                    layer_flags: 0,
                    space,
                    eye_visibility: XR_EYE_VISIBILITY_BOTH,
                    sub_image: XrSwapchainSubImage {
                        swapchain: sc_handle,
                        image_rect: p.image_rect,
                        image_array_index: 0,
                    },
                    pose: hud_panel_pose(base, p.offset),
                    size: p.size,
                });
            }
            out
        }

        /// Copies the whole backbuffer into the Screen View swapchain and submits it as one flat
        /// quad layer. Returns `false` (nothing submitted) on any failure, so the caller falls
        /// back to the normal stereo path for this frame.
        unsafe fn submit_screen(
            &mut self,
            swapchain: *mut c_void,
            queue: *mut c_void,
            frame_state: &XrFrameState,
            pose: XrPosef,
        ) -> ScreenSubmitOutcome {
            let Some(screen) = self.screen.as_ref() else {
                return ScreenSubmitOutcome::FallbackBeforeEndFrame;
            };
            let (sc_handle, sc_w, sc_h) = (screen.handle, screen.width, screen.height);
            let acq_info = XrSwapchainImageAcquireInfo {
                ty: XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO,
                next: core::ptr::null(),
            };
            let wait_img_info = XrSwapchainImageWaitInfo {
                ty: XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO,
                next: core::ptr::null(),
                timeout: XR_WAIT_IMAGE_TIMEOUT_NS,
            };
            let rel_info = XrSwapchainImageReleaseInfo {
                ty: XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO,
                next: core::ptr::null(),
            };
            let bb_idx = swapchain3_current_backbuffer_index(swapchain);
            let Some(backbuffer) = swapchain_get_buffer(swapchain, bb_idx) else {
                return ScreenSubmitOutcome::FallbackBeforeEndFrame;
            };
            let mut img_idx: u32 = 0;
            if (self.pfn_acquire_image)(sc_handle, &acq_info, &mut img_idx) < 0 {
                com_release(backbuffer);
                return ScreenSubmitOutcome::FallbackBeforeEndFrame;
            }
            if (self.pfn_wait_image)(sc_handle, &wait_img_info) < 0 {
                let _ = (self.pfn_release_image)(sc_handle, &rel_info);
                com_release(backbuffer);
                return ScreenSubmitOutcome::FallbackBeforeEndFrame;
            }
            let dst_tex = self
                .screen
                .as_ref()
                .and_then(|sc| sc.images.get(img_idx as usize).copied())
                .unwrap_or(core::ptr::null_mut());
            let copied = if dst_tex.is_null() {
                None
            } else {
                self.copy_backbuffer_full(queue, backbuffer, dst_tex, sc_w, sc_h)
            };
            let _ = (self.pfn_release_image)(sc_handle, &rel_info);
            com_release(backbuffer);
            let Some(rect) = copied else {
                return ScreenSubmitOutcome::FallbackBeforeEndFrame;
            };

            let hfov = (SCREEN_HFOV_X100.load(Ordering::Relaxed) as f32) * 0.01;
            let aspect = rect.extent.width as f32 / (rect.extent.height.max(1) as f32);
            let (w, h) = screen_quad_size(SCREEN_DISTANCE_M, hfov, aspect);
            let quad = XrCompositionLayerQuad {
                ty: XR_TYPE_COMPOSITION_LAYER_QUAD,
                next: core::ptr::null(),
                layer_flags: 0,
                space: self.local_space,
                eye_visibility: XR_EYE_VISIBILITY_BOTH,
                sub_image: XrSwapchainSubImage {
                    swapchain: sc_handle,
                    image_rect: rect,
                    image_array_index: 0,
                },
                pose,
                size: XrExtent2Df { width: w, height: h },
            };
            let layer_ptrs: [*const c_void; 1] =
                [(&quad as *const XrCompositionLayerQuad).cast()];
            let end_info = XrFrameEndInfo {
                ty: XR_TYPE_FRAME_END_INFO,
                next: core::ptr::null(),
                display_time: frame_state.predicted_display_time,
                environment_blend_mode: XR_ENVIRONMENT_BLEND_MODE_OPAQUE,
                layer_count: 1,
                layers: layer_ptrs.as_ptr(),
            };
            let er = (self.pfn_end_frame)(self.session, &end_info);
            if er >= 0 {
                ScreenSubmitOutcome::Submitted
            } else {
                self.log_frame_err("xrEndFrame(screen)", er);
                ScreenSubmitOutcome::EndFrameFailed
            }
        }

        /// Copies as much of the backbuffer as fits (centered) into `dst_tex` (`dst_w × dst_h`)
        /// and returns the written rectangle.
        unsafe fn copy_backbuffer_full(
            &mut self,
            queue: *mut c_void,
            backbuffer: *mut c_void,
            dst_tex: *mut c_void,
            dst_w: u32,
            dst_h: u32,
        ) -> Option<XrRect2Di> {
            let src_desc = resource_get_desc(backbuffer);
            let src_w = src_desc.width.min(u32::MAX as u64) as u32;
            let src_h = src_desc.height;
            let xr_fmt = XR_SWAPCHAIN_FMT.load(Ordering::Relaxed) as u32;
            if !formats_copy_compatible(src_desc.format, xr_fmt) {
                return None;
            }
            let region = compute_copy_region(src_w, src_h, dst_w, dst_h)?;
            self.wait_gpu_copy(100);
            if cmd_alloc_reset(self.cmd_alloc) < 0 || cmd_list_reset(self.cmd_list, self.cmd_alloc) < 0 {
                return None;
            }
            let barrier = |res: *mut c_void, before: u32, after: u32| D3D12ResourceBarrier {
                type_: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                flags: 0,
                transition: D3D12ResourceTransitionBarrier {
                    resource: res,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: before,
                    state_after: after,
                },
            };
            let pre = [
                barrier(backbuffer, D3D12_RESOURCE_STATE_COMMON_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE),
                barrier(dst_tex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST),
            ];
            let post = [
                barrier(backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON_PRESENT),
                barrier(dst_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET),
            ];
            cmd_list_resource_barriers(self.cmd_list, &pre);
            let src_loc = D3D12TextureCopyLocation {
                resource: backbuffer,
                type_: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                _pad0: 0,
                subresource_index: 0,
                _union_pad: [0; 7],
            };
            let dst_loc = D3D12TextureCopyLocation {
                resource: dst_tex,
                type_: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                _pad0: 0,
                subresource_index: 0,
                _union_pad: [0; 7],
            };
            cmd_list_copy_texture_region(
                self.cmd_list,
                &dst_loc,
                region.dst_x,
                region.dst_y,
                &src_loc,
                &region.src_box,
            );
            cmd_list_resource_barriers(self.cmd_list, &post);
            if cmd_list_close(self.cmd_list) < 0 {
                return None;
            }
            let orig_exec = ORIG_EXECUTE_COMMAND_LISTS.load(Ordering::Acquire);
            if orig_exec == 0 {
                return None;
            }
            let exec: ExecuteCommandListsFn = core::mem::transmute(orig_exec);
            let list_ptr = self.cmd_list;
            exec(queue, 1, &list_ptr);
            self.fence_val = self.fence_val.wrapping_add(1);
            let _ = queue_signal(queue, self.fence, self.fence_val);
            Some(XrRect2Di {
                offset: XrOffset2Di {
                    x: region.dst_x as i32,
                    y: region.dst_y as i32,
                },
                extent: XrExtent2Di {
                    width: (region.src_box.right - region.src_box.left) as i32,
                    height: (region.src_box.bottom - region.src_box.top) as i32,
                },
            })
        }

        unsafe fn close(&mut self) {
            self.wait_gpu_copy(200);
            if !self.fence_event.is_null() {
                let _ = (self.close_handle)(self.fence_event);
                self.fence_event = core::ptr::null_mut();
            }
            if !self.fence.is_null() {
                com_release(self.fence);
                self.fence = core::ptr::null_mut();
            }
            if !self.cmd_list.is_null() {
                com_release(self.cmd_list);
                self.cmd_list = core::ptr::null_mut();
            }
            if !self.cmd_alloc.is_null() {
                com_release(self.cmd_alloc);
                self.cmd_alloc = core::ptr::null_mut();
            }
            for eye in self
                .eyes
                .iter_mut()
                .chain(self.screen.iter_mut())
                .chain(self.hud_layer.iter_mut())
            {
                if eye.handle != XR_NULL_HANDLE {
                    let _ = (self.pfn_destroy_swapchain)(eye.handle);
                    eye.handle = XR_NULL_HANDLE;
                }
                eye.images.clear();
            }
            if let Some(mut m) = self.motion.take() {
                m.destroy();
            }
            if let Some(b) = crate::motion_input::block() {
                b.status.store(crate::motion_input::S_IDLE, Ordering::Release);
            }
            if self.view_space != XR_NULL_HANDLE {
                let _ = (self.pfn_destroy_space)(self.view_space);
                self.view_space = XR_NULL_HANDLE;
            }
            if self.local_space != XR_NULL_HANDLE {
                let _ = (self.pfn_destroy_space)(self.local_space);
                self.local_space = XR_NULL_HANDLE;
            }
            if self.session_begun && self.session != XR_NULL_HANDLE {
                let _ = (self.pfn_end_session)(self.session);
                self.session_begun = false;
            }
            if self.session != XR_NULL_HANDLE {
                let _ = (self.pfn_destroy_session)(self.session);
                self.session = XR_NULL_HANDLE;
            }
            if self.instance != XR_NULL_HANDLE {
                let _ = (self.pfn_destroy_instance)(self.instance);
                self.instance = XR_NULL_HANDLE;
            }
            self.session_state = XR_SESSION_STATE_UNKNOWN;
        }
    }

    // --- Hook Installation via Temporary Dummy D3D12 SwapChain ---

    pub fn install_hooks() -> Result<(), String> {
        if HOOKS_INSTALLED.load(Ordering::Acquire) {
            return Ok(());
        }
        unsafe {
            let k = resolve_kernel().ok_or_else(|| String::from("kernel_peb_err"))?;

            let load_dll = |name: &str| -> Option<*const u8> {
                if let Some(b) = win32::find_module(name) {
                    return Some(b);
                }
                let wide = to_wide_nul(name);
                let b = (k.load_library_w)(wide.as_ptr());
                if b.is_null() { None } else { Some(b) }
            };

            let d3d12_base =
                load_dll("d3d12.dll").ok_or_else(|| String::from("d3d12_dll_missing"))?;
            let dxgi_base =
                load_dll("dxgi.dll").ok_or_else(|| String::from("dxgi_dll_missing"))?;
            let user32_base =
                load_dll("user32.dll").ok_or_else(|| String::from("user32_dll_missing"))?;

            let d3d12_create_device: D3D12CreateDeviceFn = core::mem::transmute(
                win32::find_export(d3d12_base, "D3D12CreateDevice")
                    .ok_or_else(|| String::from("no_D3D12CreateDevice"))?,
            );
            let create_dxgi_factory1: CreateDxgiFactory1Fn = core::mem::transmute(
                win32::find_export(dxgi_base, "CreateDXGIFactory1")
                    .ok_or_else(|| String::from("no_CreateDXGIFactory1"))?,
            );
            let get_module_handle_w: GetModuleHandleWFn = core::mem::transmute(
                resolve_kernel_sym("GetModuleHandleW")
                    .ok_or_else(|| String::from("no_GetModuleHandleW"))?,
            );
            let register_class_ex_w: RegisterClassExWFn = core::mem::transmute(
                win32::find_export(user32_base, "RegisterClassExW")
                    .ok_or_else(|| String::from("no_RegisterClassExW"))?,
            );
            let unregister_class_w: UnregisterClassWFn = core::mem::transmute(
                win32::find_export(user32_base, "UnregisterClassW")
                    .ok_or_else(|| String::from("no_UnregisterClassW"))?,
            );
            let create_window_ex_w: CreateWindowExWFn = core::mem::transmute(
                win32::find_export(user32_base, "CreateWindowExW")
                    .ok_or_else(|| String::from("no_CreateWindowExW"))?,
            );
            let destroy_window: DestroyWindowFn = core::mem::transmute(
                win32::find_export(user32_base, "DestroyWindow")
                    .ok_or_else(|| String::from("no_DestroyWindow"))?,
            );
            let def_window_proc_w: DefWindowProcWFn = core::mem::transmute(
                win32::find_export(user32_base, "DefWindowProcW")
                    .ok_or_else(|| String::from("no_DefWindowProcW"))?,
            );

            // 1. Create hidden 64x64 dummy HWND.
            let h_inst = get_module_handle_w(core::ptr::null());
            let class_name = to_wide_nul("VIperVrDummyD3D12Wnd");
            let wc = WndClassExW {
                cb_size: core::mem::size_of::<WndClassExW>() as u32,
                style: 0,
                lpfn_wnd_proc: def_window_proc_w,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: h_inst,
                h_icon: core::ptr::null_mut(),
                h_cursor: core::ptr::null_mut(),
                hbr_background: core::ptr::null_mut(),
                lpsz_menu_name: core::ptr::null(),
                lpsz_class_name: class_name.as_ptr(),
                h_icon_sm: core::ptr::null_mut(),
            };
            let _ = register_class_ex_w(&wc);
            let dummy_hwnd = create_window_ex_w(
                0,
                class_name.as_ptr(),
                class_name.as_ptr(),
                0x00CF_0000, // WS_OVERLAPPEDWINDOW (not WS_VISIBLE)
                0,
                0,
                64,
                64,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                h_inst,
                core::ptr::null_mut(),
            );
            if dummy_hwnd.is_null() {
                let _ = unregister_class_w(class_name.as_ptr(), h_inst);
                return Err(String::from("dummy_hwnd_failed"));
            }

            // 2. Create dummy ID3D12Device + DIRECT ID3D12CommandQueue + IDXGIFactory2 + SwapChain.
            let mut dummy_dev: *mut c_void = core::ptr::null_mut();
            let hr_dev = d3d12_create_device(
                core::ptr::null_mut(),
                D3D_FEATURE_LEVEL_11_0,
                &IID_ID3D12_DEVICE,
                &mut dummy_dev,
            );
            if hr_dev < 0 || dummy_dev.is_null() {
                let _ = destroy_window(dummy_hwnd);
                let _ = unregister_class_w(class_name.as_ptr(), h_inst);
                return Err(format!("dummy_d3d12_dev_err=0x{:x}", hr_dev as u32));
            }

            let q_desc = D3D12CommandQueueDesc {
                type_: D3D12_COMMAND_LIST_TYPE_DIRECT,
                priority: 0,
                flags: 0,
                node_mask: 0,
            };
            let create_q: unsafe extern "system" fn(
                *mut c_void,
                *const D3D12CommandQueueDesc,
                *const Guid,
                *mut *mut c_void,
            ) -> i32 = core::mem::transmute(vtable_fn(dummy_dev, 8));
            let mut dummy_queue: *mut c_void = core::ptr::null_mut();
            let hr_q = create_q(dummy_dev, &q_desc, &IID_ID3D12_COMMAND_QUEUE, &mut dummy_queue);
            if hr_q < 0 || dummy_queue.is_null() {
                com_release(dummy_dev);
                let _ = destroy_window(dummy_hwnd);
                let _ = unregister_class_w(class_name.as_ptr(), h_inst);
                return Err(format!("dummy_queue_err=0x{:x}", hr_q as u32));
            }

            let mut dummy_factory: *mut c_void = core::ptr::null_mut();
            let hr_fac = create_dxgi_factory1(&IID_IDXGI_FACTORY2, &mut dummy_factory);
            if hr_fac < 0 || dummy_factory.is_null() {
                com_release(dummy_queue);
                com_release(dummy_dev);
                let _ = destroy_window(dummy_hwnd);
                let _ = unregister_class_w(class_name.as_ptr(), h_inst);
                return Err(format!("dummy_factory_err=0x{:x}", hr_fac as u32));
            }

            let sc_desc = DxgiSwapChainDesc1 {
                width: 64,
                height: 64,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                stereo: 0,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                buffer_count: 2,
                scaling: 0,
                swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                alpha_mode: 0,
                flags: 0,
            };
            let create_sc: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                Hwnd,
                *const DxgiSwapChainDesc1,
                *const c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32 = core::mem::transmute(vtable_fn(dummy_factory, 15));
            let mut dummy_sc: *mut c_void = core::ptr::null_mut();
            let hr_sc = create_sc(
                dummy_factory,
                dummy_queue,
                dummy_hwnd,
                &sc_desc,
                core::ptr::null(),
                core::ptr::null_mut(),
                &mut dummy_sc,
            );
            if hr_sc < 0 || dummy_sc.is_null() {
                com_release(dummy_factory);
                com_release(dummy_queue);
                com_release(dummy_dev);
                let _ = destroy_window(dummy_hwnd);
                let _ = unregister_class_w(class_name.as_ptr(), h_inst);
                return Err(format!("dummy_sc_err=0x{:x}", hr_sc as u32));
            }

            // 3. Read static COM vtable slot addresses BEFORE releasing dummy objects.
            let sc_vtable = *(dummy_sc as *const *mut usize);
            let q_vtable = *(dummy_queue as *const *mut usize);
            let present_slot = sc_vtable.add(8);
            let present1_slot = sc_vtable.add(22);
            let exec_slot = q_vtable.add(10);
            // Command list vtable (ResourceBarrier = slot 26) for the HUD layer. Optional: without
            // it the HUD layer is simply never found and everything else works as before.
            let mut list_vtable: *mut usize = core::ptr::null_mut();
            if let Some(alloc) = device_create_command_allocator(dummy_dev) {
                if let Some(list) = device_create_command_list(dummy_dev, alloc) {
                    list_vtable = *(list as *const *mut usize);
                    let _ = cmd_list_close(list);
                    com_release(list);
                }
                com_release(alloc);
            }

            // Release all dummy objects immediately!
            com_release(dummy_sc);
            com_release(dummy_factory);
            com_release(dummy_queue);
            com_release(dummy_dev);
            let _ = destroy_window(dummy_hwnd);
            let _ = unregister_class_w(class_name.as_ptr(), h_inst);

            // 4. Patch vtable slots atomically (saving originals first so live calls never see 0).
            ORIG_EXECUTE_COMMAND_LISTS.store(*exec_slot, Ordering::Release);
            ORIG_PRESENT.store(*present_slot, Ordering::Release);
            ORIG_PRESENT1.store(*present1_slot, Ordering::Release);

            let Some(prev_exec) =
                patch_vtable_slot(exec_slot, hook_execute_command_lists as *const () as usize)
            else {
                return Err(String::from("vtable_patch_exec_failed"));
            };
            ORIG_EXECUTE_COMMAND_LISTS.store(prev_exec, Ordering::Release);
            EXEC_SLOT_ADDR.store(exec_slot as usize, Ordering::Release);

            let Some(prev_present) =
                patch_vtable_slot(present_slot, hook_present as *const () as usize)
            else {
                let _ = patch_vtable_slot(exec_slot, prev_exec);
                return Err(String::from("vtable_patch_present_failed"));
            };
            ORIG_PRESENT.store(prev_present, Ordering::Release);
            PRESENT_SLOT_ADDR.store(present_slot as usize, Ordering::Release);

            let Some(prev_present1) =
                patch_vtable_slot(present1_slot, hook_present1 as *const () as usize)
            else {
                let _ = patch_vtable_slot(present_slot, prev_present);
                let _ = patch_vtable_slot(exec_slot, prev_exec);
                return Err(String::from("vtable_patch_present1_failed"));
            };
            ORIG_PRESENT1.store(prev_present1, Ordering::Release);
            PRESENT1_SLOT_ADDR.store(present1_slot as usize, Ordering::Release);

            if !list_vtable.is_null() {
                let barrier_slot = list_vtable.add(26);
                ORIG_RESOURCE_BARRIER.store(*barrier_slot, Ordering::Release);
                match patch_vtable_slot(barrier_slot, hook_resource_barrier as *const () as usize) {
                    Some(prev) => {
                        ORIG_RESOURCE_BARRIER.store(prev, Ordering::Release);
                        BARRIER_SLOT_ADDR.store(barrier_slot as usize, Ordering::Release);
                        BARRIER_PATCHED.store(true, Ordering::Release);
                        LIST_VTABLE.store(list_vtable as usize, Ordering::Release);
                    }
                    None => {
                        ORIG_RESOURCE_BARRIER.store(0, Ordering::Release);
                        viper::log!("viper-vr[hud]: ResourceBarrier hook unavailable; HUD layer off");
                    }
                }
            } else {
                viper::log!("viper-vr[hud]: no command list vtable; HUD layer off");
            }

            HOOKS_INSTALLED.store(true, Ordering::Release);
            STAGE_BITS.fetch_or(STAGE_D3D12_HOOK_OK, Ordering::Release);

            viper::log!(
                "viper-vr[d3d12]: hooks installed (Present=0x{:x}, Present1=0x{:x}, ExecuteCommandLists=0x{:x}, ResourceBarrier=0x{:x})",
                prev_present,
                prev_present1,
                prev_exec,
                ORIG_RESOURCE_BARRIER.load(Ordering::Acquire)
            );
            Ok(())
        }
    }

    pub fn set_active(enabled: bool, aer_mode: bool) {
        STEREO_AER_MODE.store(aer_mode, Ordering::Release);
        NATIVE_VR_ENABLED.store(enabled, Ordering::Release);
    }

    pub fn set_anti_blur_mode(mode: AntiBlurRenderMode) {
        ANTI_BLUR_MODE.store(mode as u32, Ordering::Release);
    }

    pub fn set_stereo_depth(ipd_mm: u32, depth_scale: f32, apply_convergence: bool) {
        STEREO_IPD_MM.store(ipd_mm.clamp(58, 76), Ordering::Release);
        let scale_x100 = if depth_scale.is_finite() {
            (depth_scale.clamp(0.5, 3.0) * 100.0 + 0.5) as u32
        } else {
            200
        };
        STEREO_DEPTH_SCALE_X100.store(scale_x100, Ordering::Release);
        STEREO_CONVERGENCE_ENABLED.store(apply_convergence, Ordering::Release);
    }

    pub fn set_native_look(enabled: bool, sensitivity: f32) {
        let was_enabled = NATIVE_LOOK_ENABLED.swap(enabled, Ordering::AcqRel);
        let sens_x100 = if sensitivity.is_finite() {
            (sensitivity.clamp(0.1, 4.0) * 100.0 + 0.5) as u32
        } else {
            100
        };
        NATIVE_LOOK_SENS_X100.store(sens_x100, Ordering::Release);
        if !enabled || !was_enabled {
            reset_look_delta();
        }
    }

    pub fn set_native_look_invert(invert_pitch: bool, invert_yaw: bool) {
        let bits = (invert_pitch as u32) | ((invert_yaw as u32) << 1);
        let prev = NATIVE_LOOK_INVERT.swap(bits, Ordering::AcqRel);
        if prev != bits {
            reset_look_delta();
        }
    }

    /// True Size image mapping: show the game picture at the angular size it was rendered with.
    /// `game_vfov_deg` is the game's current vertical FOV (`0` or unknown = fill the headset).
    pub fn set_image_mapping(true_size: bool, game_vfov_deg: f32) {
        TRUE_SIZE_ENABLED.store(true_size, Ordering::Relaxed);
        let x100 = if game_vfov_deg.is_finite() && game_vfov_deg > 0.0 && game_vfov_deg < 179.0 {
            (game_vfov_deg * 100.0 + 0.5) as u32
        } else {
            0
        };
        GAME_VFOV_X100.store(x100, Ordering::Relaxed);
    }

    /// Screen View on/off and its size (horizontal degrees). Turning it on places the screen
    /// straight ahead of the current head direction.
    pub fn set_screen_view(on: bool, hfov_deg: f32) {
        let h = if hfov_deg.is_finite() { hfov_deg.clamp(20.0, 120.0) } else { SCREEN_SIZE_MEDIUM_DEG };
        SCREEN_HFOV_X100.store((h * 100.0 + 0.5) as u32, Ordering::Relaxed);
        SCREEN_VIEW_ON.store(on, Ordering::Release);
    }

    /// Re-places the Screen View screen (and the Fixed Ahead HUD) straight ahead of the current
    /// head direction.
    pub fn reanchor_screen() {
        SCREEN_REANCHOR.store(true, Ordering::Release);
        HUD_REANCHOR.store(true, Ordering::Release);
    }

    /// HUD in View on/off, the angle of the frame its panels are laid out on (horizontal
    /// degrees) and whether the panels stay fixed ahead (`true`) or follow the head.
    pub fn set_hud_view(on: bool, hfov_deg: f32, placement: u32, distance_m: f32) {
        let h = if hfov_deg.is_finite() { hfov_deg.clamp(30.0, 90.0) } else { HUD_SIZE_MEDIUM_DEG };
        HUD_HFOV_X100.store((h * 100.0 + 0.5) as u32, Ordering::Relaxed);
        HUD_DIST_X100.store((clamp_hud_distance(distance_m) * 100.0 + 0.5) as u32, Ordering::Relaxed);
        let placement = if placement > HUD_PLACE_LAGGED { HUD_PLACE_FOLLOW } else { placement };
        if HUD_PLACE.swap(placement, Ordering::AcqRel) != placement {
            HUD_REANCHOR.store(true, Ordering::Release);
        }
        HUD_VIEW_ON.store(on, Ordering::Release);
    }

    fn hud_distance() -> f32 {
        clamp_hud_distance(HUD_DIST_X100.load(Ordering::Relaxed) as f32 * 0.01)
    }

    /// Comfort Screen: the whole picture fitted into `scale` (`0.5..1`) of the headset view;
    /// `1.0` = off (the picture is mapped as before).
    pub fn set_comfort_screen(scale: f32) {
        let s = if scale.is_finite() { scale.clamp(COMFORT_SCREEN_MIN, 1.0) } else { 1.0 };
        COMFORT_PCT.store((s * 100.0 + 0.5) as u32, Ordering::Relaxed);
    }

    /// The Comfort Screen scale, `None` when off.
    fn comfort_scale() -> Option<f32> {
        let p = COMFORT_PCT.load(Ordering::Relaxed);
        (p < 100).then(|| p as f32 * 0.01)
    }

    /// HUD Layer: Auto (capture the runtime's HUD plane when it has one) or Off.
    pub fn set_hud_layer(auto: bool) {
        HUD_LAYER_AUTO.store(auto, Ordering::Release);
    }

    /// What the HUD layer is doing now (for the menu).
    pub fn hud_layer_status() -> HudLayerStatus {
        match HUD_LAYER_STATE.load(Ordering::Acquire) {
            1 => HudLayerStatus::Looking,
            2 => HudLayerStatus::Active,
            3 => HudLayerStatus::NotFound,
            _ => HudLayerStatus::Idle,
        }
    }

    /// Starts HUD Layer: Diagnose (installs the D3D12 hooks if VR has not): a text log of the
    /// end-of-frame GPU pattern, nothing else. Returns false if the hooks are unavailable.
    pub fn start_hud_diagnose() -> bool {
        if let Err(e) = install_hooks() {
            viper::log!("viper-vr[hud-diag] cannot start: hooks unavailable ({})", e);
            return false;
        }
        if ORIG_RESOURCE_BARRIER.load(Ordering::Acquire) == 0 {
            viper::log!("viper-vr[hud-diag] cannot start: no ResourceBarrier hook");
            return false;
        }
        // Look again (the search may have stopped on this runtime), with the barrier hook in.
        HUD_DORMANT.store(false, Ordering::Release);
        unsafe { set_barrier_hook(true) };
        let draws = unsafe { install_diag_hooks() };
        for c in DIAG_COUNTS.iter() {
            c.store(0, Ordering::Relaxed);
        }
        DIAG_DETAIL.store(true, Ordering::Release);
        DIAG_FRAMES_LEFT.store(DIAG_FRAMES, Ordering::Release);
        DIAG_ON.store(true, Ordering::Release);
        viper::log!(
            "viper-vr[hud-diag] start: {} frames, text log only (draw/copy hooks {}), HUD Layer {}, VR {}",
            DIAG_FRAMES,
            if draws { "on" } else { "unavailable" },
            if HUD_LAYER_AUTO.load(Ordering::Acquire) { "Auto" } else { "Off" },
            if NATIVE_VR_ENABLED.load(Ordering::Acquire) { "on" } else { "off" }
        );
        true
    }

    pub fn hud_diagnose_running() -> bool {
        DIAG_FRAMES_LEFT.load(Ordering::Acquire) > 0
    }

    pub fn stop_hud_diagnose() {
        if DIAG_FRAMES_LEFT.swap(0, Ordering::AcqRel) > 0 {
            DIAG_ON.store(false, Ordering::Release);
            unsafe { uninstall_diag_hooks() };
            viper::log!("viper-vr[hud-diag] stopped from the menu");
        }
    }

    pub fn reset_look_delta() {
        with_spinlock(&LOOK_LOCK, || unsafe {
            (*LOOK_TRACKER.0.get()).reset();
        });
    }

    pub fn inject_external_look_pose(yaw_rad: f32, pitch_rad: f32, sensitivity: f32) {
        if !NATIVE_LOOK_ENABLED.load(Ordering::Acquire) {
            return;
        }
        unsafe {
            apply_native_look_pose(yaw_rad, pitch_rad, sensitivity);
        }
    }

    pub fn aer_next_eye_right() -> bool {
        AER_NEXT_EYE_RIGHT.load(Ordering::Acquire)
    }

    pub fn request_reinit() {
        FATAL_XR_UNAVAILABLE.store(false, Ordering::Release);
        REINIT_REQUESTED.store(true, Ordering::Release);
    }

    pub fn shutdown() {
        SHUTTING_DOWN.store(true, Ordering::Release);
        poll_release_native_fp_key(0, true);
        NATIVE_VR_ENABLED.store(false, Ordering::Release);
        NATIVE_LOOK_ENABLED.store(false, Ordering::Release);
        reset_look_delta();

        unsafe {
            // 1. Atomically restore all 3 COM vtable slots.
            let p_slot = PRESENT_SLOT_ADDR.swap(0, Ordering::AcqRel);
            let p_orig = ORIG_PRESENT.load(Ordering::Acquire);
            if p_slot != 0 && p_orig != 0 {
                let _ = patch_vtable_slot(p_slot as *mut usize, p_orig);
            }
            let p1_slot = PRESENT1_SLOT_ADDR.swap(0, Ordering::AcqRel);
            let p1_orig = ORIG_PRESENT1.load(Ordering::Acquire);
            if p1_slot != 0 && p1_orig != 0 {
                let _ = patch_vtable_slot(p1_slot as *mut usize, p1_orig);
            }
            let e_slot = EXEC_SLOT_ADDR.swap(0, Ordering::AcqRel);
            let e_orig = ORIG_EXECUTE_COMMAND_LISTS.load(Ordering::Acquire);
            if e_slot != 0 && e_orig != 0 {
                let _ = patch_vtable_slot(e_slot as *mut usize, e_orig);
            }
            HUD_ARMED.store(false, Ordering::Release);
            DIAG_ON.store(false, Ordering::Release);
            DIAG_FRAMES_LEFT.store(0, Ordering::Release);
            let b_slot = BARRIER_SLOT_ADDR.swap(0, Ordering::AcqRel);
            let b_orig = ORIG_RESOURCE_BARRIER.load(Ordering::Acquire);
            with_spinlock(&BARRIER_PATCH_LOCK, || {
                if b_slot != 0 && b_orig != 0 && BARRIER_PATCHED.swap(false, Ordering::AcqRel) {
                    let _ = patch_vtable_slot(b_slot as *mut usize, b_orig);
                }
            });
            uninstall_diag_hooks();
            HOOKS_INSTALLED.store(false, Ordering::Release);

            // 2. Wait briefly for any in-flight hook call on the render thread to exit.
            let sleep_fn: Option<SleepFn> =
                resolve_kernel_sym("Sleep").map(|p| core::mem::transmute(p));
            for _ in 0..200 {
                if IN_HOOK_COUNT.load(Ordering::Acquire) == 0 {
                    break;
                }
                if let Some(s) = sleep_fn {
                    s(1);
                } else {
                    core::hint::spin_loop();
                }
            }

            // 3. Tear down OpenXR + D3D12 pipeline & release captured device/queue refs.
            with_spinlock(&PIPELINE_LOCK, || {
                if let Some(mut pipe) = (*PIPELINE.0.get()).take() {
                    pipe.close();
                }
            });
            // The plane textures may still be in flight in the game's last lists; the pipeline's
            // close above waited on the XR queue. Release them only when nothing is presenting.
            if !IN_PRESENT.swap(true, Ordering::AcqRel) {
                release_plane_capture();
                IN_PRESENT.store(false, Ordering::Release);
            }

            let q = CAPTURED_QUEUE.swap(0, Ordering::AcqRel);
            if q != 0 {
                com_release(q as *mut c_void);
            }
            let d = CAPTURED_DEVICE.swap(0, Ordering::AcqRel);
            if d != 0 {
                com_release(d as *mut c_void);
            }

            STAGE_BITS.store(0, Ordering::Release);
            XR_STATE.store(XR_SESSION_STATE_UNKNOWN, Ordering::Release);
            FPS_X10.store(0, Ordering::Release);
            with_spinlock(&POSE_LOCK, || {
                *LATEST_POSE.0.get() = None;
            });
        }
    }

    pub fn snapshot() -> NativeVrSnapshot {
        let (runtime_name, last_error) = with_spinlock(&DIAG_LOCK, || unsafe {
            (
                (*RUNTIME_NAME_BUF.0.get()).clone().unwrap_or_default(),
                (*LAST_ERR_BUF.0.get()).clone(),
            )
        });
        NativeVrSnapshot {
            stages: STAGE_BITS.load(Ordering::Acquire),
            frames_submitted: FRAMES_SUBMITTED.load(Ordering::Relaxed),
            fps_x10: FPS_X10.load(Ordering::Relaxed),
            xr_state: XR_STATE.load(Ordering::Acquire),
            is_vdxr: IS_VDXR.load(Ordering::Acquire),
            eye_width: EYE_WIDTH.load(Ordering::Acquire),
            eye_height: EYE_HEIGHT.load(Ordering::Acquire),
            backbuffer_fmt: BACKBUFFER_FMT.load(Ordering::Acquire),
            xr_fmt: XR_SWAPCHAIN_FMT.load(Ordering::Acquire) as i64,
            runtime_name,
            last_error,
        }
    }

    pub fn latest_pose_sample() -> Option<NativePoseSample> {
        with_spinlock(&POSE_LOCK, || unsafe { *LATEST_POSE.0.get() })
    }

    pub fn has_fatal_xr_error() -> bool {
        FATAL_XR_UNAVAILABLE.load(Ordering::Acquire)
    }
}

// --- Non-Windows Host Stubs ------------------------------------------------------------------------

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
mod imp {
    use super::*;

    pub fn install_hooks() -> Result<(), String> {
        Err(String::from("D3D12 VR hooks only supported on Windows x64"))
    }

    pub fn set_active(_enabled: bool, _aer_mode: bool) {}

    pub fn set_anti_blur_mode(_mode: AntiBlurRenderMode) {}

    pub fn set_stereo_depth(_ipd_mm: u32, _depth_scale: f32, _apply_convergence: bool) {}

    pub fn poll_release_native_fp_key(_now_ms: u64, _force: bool) {}

    pub fn tap_native_fp_key(_vk: u16, _scan: u16, _hold_ms: u64) -> bool {
        false
    }

    #[allow(dead_code)]
    pub fn send_native_fp_cycle_key() -> bool {
        false
    }

    pub fn set_native_look(_enabled: bool, _sensitivity: f32) {}

    pub fn set_native_look_invert(_invert_pitch: bool, _invert_yaw: bool) {}

    pub fn reset_look_delta() {}

    pub fn set_image_mapping(_true_size: bool, _game_vfov_deg: f32) {}

    pub fn set_screen_view(_on: bool, _hfov_deg: f32) {}

    pub fn reanchor_screen() {}

    pub fn set_hud_view(_on: bool, _hfov_deg: f32, _placement: u32, _distance_m: f32) {}

    pub fn set_comfort_screen(_scale: f32) {}

    pub fn set_hud_layer(_auto: bool) {}

    pub fn hud_layer_status() -> HudLayerStatus {
        HudLayerStatus::Idle
    }

    pub fn start_hud_diagnose() -> bool {
        false
    }

    pub fn hud_diagnose_running() -> bool {
        false
    }

    pub fn stop_hud_diagnose() {}

    pub fn inject_external_look_pose(_yaw_rad: f32, _pitch_rad: f32, _sensitivity: f32) {}

    pub fn aer_next_eye_right() -> bool {
        false
    }

    pub fn request_reinit() {}

    pub fn shutdown() {}

    pub fn snapshot() -> NativeVrSnapshot {
        NativeVrSnapshot::default()
    }

    pub fn latest_pose_sample() -> Option<NativePoseSample> {
        None
    }

    pub fn has_fatal_xr_error() -> bool {
        false
    }
}

pub use imp::{
    aer_next_eye_right, has_fatal_xr_error, inject_external_look_pose, install_hooks,
    latest_pose_sample, poll_release_native_fp_key, reanchor_screen, request_reinit,
    reset_look_delta, set_active, set_anti_blur_mode, set_image_mapping,
    set_hud_view, set_comfort_screen, set_native_look, set_native_look_invert, set_screen_view, set_stereo_depth, shutdown, snapshot,
    tap_native_fp_key, set_hud_layer, hud_layer_status, start_hud_diagnose, hud_diagnose_running,
    stop_hud_diagnose,
};
