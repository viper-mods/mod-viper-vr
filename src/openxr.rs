//! Direct headless OpenXR / VDXR 6DOF head-tracking (`XR_MND_headless`).
//!
//! Connects directly to the system's active OpenXR runtime (such as Virtual Desktop's VDXR)
//! without SteamVR, without OpenTrack, and without creating a GPU swapchain (zero rendering
//! overhead).
//!
//! Discovery & loading (zero static Windows imports — all Win32 symbols resolved via PEB):
//! 1. Try `openxr_loader.dll` if already loaded or on the search path.
//! 2. Otherwise read `XR_RUNTIME_JSON` or `HKLM\SOFTWARE\Khronos\OpenXR\1\ActiveRuntime`,
//!    parse `"library_path"` from the runtime manifest JSON (e.g.
//!    `C:\Program Files\Virtual Desktop Streamer\OpenXR\virtualdesktop-openxr.json`),
//!    load the runtime DLL directly (`virtualdesktop-openxr.dll`), and obtain
//!    `xrGetInstanceProcAddr` via `xrNegotiateLoaderRuntimeInterface` (falling back to
//!    direct `xrGetInstanceProcAddr` export lookup).
//! 3. Create a headless OpenXR session (`XR_MND_headless`, plus optional
//!    `XR_KHR_win32_convert_performance_counter_time`), create `LOCAL` and `VIEW` reference
//!    spaces, begin the session on `XR_SESSION_STATE_READY`, and query `xrLocateSpace` each
//!    tick to extract live 6DOF `(position, orientation)` for `viper-vr`'s camera rig.

use alloc::string::String;
use alloc::vec::Vec;

use crate::opentrack::{relative_pose, HeadPose, RawPose};
use viper_rt::math::{rotation_of, wrap_angle, Vec3};

/// Retry interval (ms) after an OpenXR initialization failure so we never spam the registry/DLL.
pub const OPENXR_RETRY_INTERVAL_MS: u64 = 5_000;
/// Consider OpenXR disconnected if no valid tracked pose has been located within this window.
pub const OPENXR_CONNECTED_TIMEOUT_MS: u64 = 1_500;

/// OpenXR `XrSpaceLocationFlags` / `XrViewStateFlags` bitmasks (identical bit positions in OpenXR 1.0).
pub const XR_SPACE_LOCATION_ORIENTATION_VALID_BIT: u64 = 0x0000_0001;
pub const XR_SPACE_LOCATION_POSITION_VALID_BIT: u64 = 0x0000_0002;
pub const XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT: u64 = 0x0000_0004;
pub const XR_SPACE_LOCATION_POSITION_TRACKED_BIT: u64 = 0x0000_0008;
#[allow(dead_code)]
pub const XR_VIEW_STATE_ORIENTATION_VALID_BIT: u64 = 0x0000_0001;
#[allow(dead_code)]
pub const XR_VIEW_STATE_POSITION_VALID_BIT: u64 = 0x0000_0002;
#[allow(dead_code)]
pub const XR_VIEW_STATE_ORIENTATION_TRACKED_BIT: u64 = 0x0000_0004;
#[allow(dead_code)]
pub const XR_VIEW_STATE_POSITION_TRACKED_BIT: u64 = 0x0000_0008;

/// Classification of an OpenXR pose sample returned by `xrLocateSpace` / `xrLocateViews`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XrPoseQuality {
    /// Orientation flag invalid or quaternion malformed/zero.
    Invalid,
    /// `ORIENTATION_VALID_BIT` set, `ORIENTATION_TRACKED_BIT` clear, and quaternion is identity
    /// `(0, 0, 0, ±1)` — typical of an untracked / idle headless session (e.g. VDXR in flat desktop mode).
    ValidUntrackedIdentity,
    /// `ORIENTATION_VALID_BIT` set, `ORIENTATION_TRACKED_BIT` clear, but orientation is genuinely
    /// rotated away from identity (live fallback for runtimes that omit the tracked bit).
    ValidUntrackedLive,
    /// Both `ORIENTATION_VALID_BIT` and `ORIENTATION_TRACKED_BIT` are set.
    Tracked,
}

impl XrPoseQuality {
    /// Returns `true` when the pose represents active live head tracking (not an untracked identity pose).
    #[allow(dead_code)]
    pub fn is_active(self) -> bool {
        matches!(self, XrPoseQuality::Tracked | XrPoseQuality::ValidUntrackedLive)
    }
}

/// Returns `true` if quaternion `q` is finite, non-zero, and rotated away from identity `(0, 0, 0, ±1)`
/// by more than ~0.25 degrees.
pub fn is_non_identity_orientation(q: XrQuaternionf) -> bool {
    if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() || !q.w.is_finite() {
        return false;
    }
    let xyz_sq = q.x * q.x + q.y * q.y + q.z * q.z;
    let len_sq = xyz_sq + q.w * q.w;
    if !len_sq.is_finite() || len_sq < 1e-12 {
        return false;
    }
    // sin^2(theta/2) = xyz_sq / len_sq. For theta = 0.25 deg, sin^2(0.125 deg) ≈ 4.76e-6.
    (xyz_sq / len_sq) > 5e-6
}

/// Evaluates OpenXR `location_flags` / `view_state_flags` and `XrPosef`, classifying whether the
/// pose is actively tracked vs an untracked default/identity pose.
pub fn evaluate_xr_pose(pose: XrPosef, flags: u64) -> (XrPoseQuality, Option<RawPose>) {
    let ori_valid = (flags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT) != 0;
    if !ori_valid {
        return (XrPoseQuality::Invalid, None);
    }
    let ori_tracked = (flags & XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT) != 0;
    let pos_valid = (flags & XR_SPACE_LOCATION_POSITION_VALID_BIT) != 0;
    let pos_tracked = (flags & XR_SPACE_LOCATION_POSITION_TRACKED_BIT) != 0;
    let non_identity = is_non_identity_orientation(pose.orientation);

    let use_pos = pos_valid && (pos_tracked || ori_tracked || non_identity);
    let Some(raw) = xr_pose_to_raw_pose(pose, true, use_pos) else {
        return (XrPoseQuality::Invalid, None);
    };

    let quality = if ori_tracked {
        XrPoseQuality::Tracked
    } else if non_identity {
        XrPoseQuality::ValidUntrackedLive
    } else {
        XrPoseQuality::ValidUntrackedIdentity
    };
    (quality, Some(raw))
}

/// OpenXR quaternion (`x, y, z, w`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XrQuaternionf {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl XrQuaternionf {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };
}

/// OpenXR 3D vector (metres: `+X` right, `+Y` up, `-Z` forward).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XrVector3f {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// OpenXR `XrStructureType` constants (exact Khronos OpenXR 1.0 / 1.1 values).
pub const XR_TYPE_EXTENSION_PROPERTIES: i32 = 2;
pub const XR_TYPE_INSTANCE_CREATE_INFO: i32 = 3;
pub const XR_TYPE_SYSTEM_GET_INFO: i32 = 4;
pub const XR_TYPE_VIEW_LOCATE_INFO: i32 = 6;
pub const XR_TYPE_VIEW: i32 = 7;
pub const XR_TYPE_SESSION_CREATE_INFO: i32 = 8;
pub const XR_TYPE_SWAPCHAIN_CREATE_INFO: i32 = 9;
pub const XR_TYPE_SESSION_BEGIN_INFO: i32 = 10;
pub const XR_TYPE_VIEW_STATE: i32 = 11;
pub const XR_TYPE_FRAME_END_INFO: i32 = 12;
pub const XR_TYPE_EVENT_DATA_BUFFER: i32 = 16;
pub const XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING: i32 = 17;
pub const XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED: i32 = 18;
pub const XR_TYPE_INSTANCE_PROPERTIES: i32 = 32;
pub const XR_TYPE_FRAME_WAIT_INFO: i32 = 33;
pub const XR_TYPE_COMPOSITION_LAYER_PROJECTION: i32 = 35;
pub const XR_TYPE_COMPOSITION_LAYER_QUAD: i32 = 36;
pub const XR_TYPE_REFERENCE_SPACE_CREATE_INFO: i32 = 37;
pub const XR_TYPE_VIEW_CONFIGURATION_VIEW: i32 = 41;
pub const XR_TYPE_SPACE_LOCATION: i32 = 42;
pub const XR_TYPE_FRAME_STATE: i32 = 44;
pub const XR_TYPE_FRAME_BEGIN_INFO: i32 = 46;
pub const XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW: i32 = 48;
pub const XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO: i32 = 55;
pub const XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO: i32 = 56;
pub const XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO: i32 = 57;

/// OpenXR `XR_KHR_D3D12_enable` structure types.
pub const XR_TYPE_GRAPHICS_BINDING_D3D12_KHR: i32 = 1_000_028_000;
pub const XR_TYPE_SWAPCHAIN_IMAGE_D3D12_KHR: i32 = 1_000_028_001;
pub const XR_TYPE_GRAPHICS_REQUIREMENTS_D3D12_KHR: i32 = 1_000_028_002;

/// OpenXR swapchain usage flags (`XrSwapchainUsageFlagBits`).
pub const XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT: u64 = 0x0000_0001;
pub const XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT: u64 = 0x0000_0010;
pub const XR_SWAPCHAIN_USAGE_SAMPLED_BIT: u64 = 0x0000_0020;

/// OpenXR environment blend mode: opaque VR headset display.
pub const XR_ENVIRONMENT_BLEND_MODE_OPAQUE: i32 = 1;

/// OpenXR field-of-view angles (radians).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XrFovf {
    pub angle_left: f32,
    pub angle_right: f32,
    pub angle_up: f32,
    pub angle_down: f32,
}

/// OpenXR `XrView`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrView {
    pub ty: i32,
    pub next: *mut core::ffi::c_void,
    pub pose: XrPosef,
    pub fov: XrFovf,
}

/// Windows `LUID` (8 bytes, align 4) used in `XrGraphicsRequirementsD3D12KHR`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XrLuid {
    pub low_part: u32,
    pub high_part: i32,
}

/// OpenXR `XrGraphicsBindingD3D12KHR` (32 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrGraphicsBindingD3D12KHR {
    pub ty: i32,
    pub next: *const core::ffi::c_void,
    pub device: *mut core::ffi::c_void,
    pub queue: *mut core::ffi::c_void,
}

/// OpenXR `XrGraphicsRequirementsD3D12KHR` (32 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrGraphicsRequirementsD3D12KHR {
    pub ty: i32,
    pub next: *mut core::ffi::c_void,
    pub adapter_luid: XrLuid,
    pub min_feature_level: i32,
}

/// OpenXR `XrViewConfigurationView` (40 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrViewConfigurationView {
    pub ty: i32,
    pub next: *mut core::ffi::c_void,
    pub recommended_image_rect_width: u32,
    pub max_image_rect_width: u32,
    pub recommended_image_rect_height: u32,
    pub max_image_rect_height: u32,
    pub recommended_swapchain_sample_count: u32,
    pub max_swapchain_sample_count: u32,
}

/// OpenXR `XrSwapchainCreateInfo` (64 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrSwapchainCreateInfo {
    pub ty: i32,
    pub next: *const core::ffi::c_void,
    pub create_flags: u64,
    pub usage_flags: u64,
    pub format: i64,
    pub sample_count: u32,
    pub width: u32,
    pub height: u32,
    pub face_count: u32,
    pub array_size: u32,
    pub mip_count: u32,
}

/// OpenXR `XrSwapchainImageD3D12KHR` (24 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrSwapchainImageD3D12KHR {
    pub ty: i32,
    pub next: *mut core::ffi::c_void,
    pub texture: *mut core::ffi::c_void,
}

/// OpenXR `XrSwapchainImageAcquireInfo` (16 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrSwapchainImageAcquireInfo {
    pub ty: i32,
    pub next: *const core::ffi::c_void,
}

/// OpenXR `XrSwapchainImageWaitInfo` (24 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrSwapchainImageWaitInfo {
    pub ty: i32,
    pub next: *const core::ffi::c_void,
    pub timeout: i64,
}

/// OpenXR `XrSwapchainImageReleaseInfo` (16 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrSwapchainImageReleaseInfo {
    pub ty: i32,
    pub next: *const core::ffi::c_void,
}

/// OpenXR `XrFrameWaitInfo` (16 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrFrameWaitInfo {
    pub ty: i32,
    pub next: *const core::ffi::c_void,
}

/// OpenXR `XrFrameState` (40 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrFrameState {
    pub ty: i32,
    pub next: *mut core::ffi::c_void,
    pub predicted_display_time: i64,
    pub predicted_display_period: i64,
    pub should_render: u32,
}

/// OpenXR `XrFrameBeginInfo` (16 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrFrameBeginInfo {
    pub ty: i32,
    pub next: *const core::ffi::c_void,
}

/// OpenXR `XrOffset2Di` (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XrOffset2Di {
    pub x: i32,
    pub y: i32,
}

/// OpenXR `XrExtent2Di` (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XrExtent2Di {
    pub width: i32,
    pub height: i32,
}

/// OpenXR `XrRect2Di` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XrRect2Di {
    pub offset: XrOffset2Di,
    pub extent: XrExtent2Di,
}

/// OpenXR `XrSwapchainSubImage` (32 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrSwapchainSubImage {
    pub swapchain: u64,
    pub image_rect: XrRect2Di,
    pub image_array_index: u32,
}

/// OpenXR `XrCompositionLayerProjectionView` (96 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrCompositionLayerProjectionView {
    pub ty: i32,
    pub next: *const core::ffi::c_void,
    pub pose: XrPosef,
    pub fov: XrFovf,
    pub sub_image: XrSwapchainSubImage,
}

/// OpenXR `XrCompositionLayerProjection` (48 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrCompositionLayerProjection {
    pub ty: i32,
    pub next: *const core::ffi::c_void,
    pub layer_flags: u64,
    pub space: u64,
    pub view_count: u32,
    pub views: *const XrCompositionLayerProjectionView,
}

/// OpenXR `XrExtent2Df` (metres).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XrExtent2Df {
    pub width: f32,
    pub height: f32,
}

/// OpenXR `XrEyeVisibility`: the layer is shown to both eyes.
pub const XR_EYE_VISIBILITY_BOTH: u32 = 0;

/// OpenXR `XrCompositionLayerQuad` (a flat image placed in a reference space; 112 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrCompositionLayerQuad {
    pub ty: i32,
    pub next: *const core::ffi::c_void,
    pub layer_flags: u64,
    pub space: u64,
    pub eye_visibility: u32,
    pub sub_image: XrSwapchainSubImage,
    pub pose: XrPosef,
    pub size: XrExtent2Df,
}

/// OpenXR `XrFrameEndInfo` (40 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XrFrameEndInfo {
    pub ty: i32,
    pub next: *const core::ffi::c_void,
    pub display_time: i64,
    pub environment_blend_mode: i32,
    pub layer_count: u32,
    pub layers: *const *const core::ffi::c_void,
}

/// OpenXR `XrPosef`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XrPosef {
    pub orientation: XrQuaternionf,
    pub position: XrVector3f,
}

impl XrPosef {
    pub const IDENTITY: Self = Self {
        orientation: XrQuaternionf::IDENTITY,
        position: XrVector3f {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        },
    };
}

/// Converts an OpenXR `XrPosef` (`+X` right, `+Y` up, `-Z` forward) into `viper-vr`'s [`RawPose`].
///
/// Orientation is converted via exact orthonormal basis projection into VIper's world convention
/// (`+X` right, `+Y` forward, `+Z` up) and [`viper_rt::math::rotation_of`], guaranteeing matching
/// yaw/pitch/roll signs with `basis_of`.
pub fn xr_pose_to_raw_pose(
    pose: XrPosef,
    orientation_valid: bool,
    position_valid: bool,
) -> Option<RawPose> {
    if !orientation_valid {
        return None;
    }
    let q = pose.orientation;
    if !q.x.is_finite() || !q.y.is_finite() || !q.z.is_finite() || !q.w.is_finite() {
        return None;
    }
    let len = Vec3::new(Vec3::new(q.x, q.y, q.z).length(), q.w, 0.0).length();
    if !len.is_finite() || len < 1e-6 {
        return None;
    }
    let inv = 1.0 / len;
    let (x, y, z, w) = (q.x * inv, q.y * inv, q.z * inv, q.w * inv);

    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;

    // Rotate OpenXR local basis vectors:
    //   right_xr   = q * (1, 0, 0)
    //   up_xr      = q * (0, 1, 0)
    //   forward_xr = q * (0, 0, -1)
    let rx = 1.0 - 2.0 * (yy + zz);
    let ry = 2.0 * (xy + wz);
    let rz = 2.0 * (xz - wy);

    let ux = 2.0 * (xy - wz);
    let uy = 1.0 - 2.0 * (xx + zz);
    let uz = 2.0 * (yz + wx);

    let fx = -2.0 * (xz + wy);
    let fy = -2.0 * (yz - wx);
    let fz = -(1.0 - 2.0 * (xx + yy));

    // Map OpenXR (x=right, y=up, z=back) -> VIper (x=right, y=forward=-z, z=up=y).
    let right_gta = Vec3::new(rx, -rz, ry);
    let forward_gta = Vec3::new(fx, -fz, fy);
    let up_gta = Vec3::new(ux, -uz, uy);

    let rot = rotation_of([right_gta, forward_gta, up_gta]);
    if !rot.yaw.is_finite() || !rot.pitch.is_finite() || !rot.roll.is_finite() {
        return None;
    }

    let (x_m, y_m, z_m) = if position_valid
        && pose.position.x.is_finite()
        && pose.position.y.is_finite()
        && pose.position.z.is_finite()
    {
        (pose.position.x, pose.position.y, -pose.position.z)
    } else {
        (0.0, 0.0, 0.0)
    };

    Some(RawPose {
        x_m,
        y_m,
        z_m,
        yaw_rad: wrap_angle(rot.yaw),
        pitch_rad: rot.pitch.clamp(-1.52, 1.52),
        roll_rad: rot.roll.clamp(-1.52, 1.52),
    })
}

/// Extracts a JSON string value for `key` (e.g. `"library_path"` or `"name"`), unescaping `\\`,
/// `\"`, `\/`, etc. Lightweight, allocation-minimal `no_std` parser for OpenXR runtime manifests.
/// Handles optional UTF-8 BOM and arbitrary whitespace around `:`.
pub fn parse_json_string_field(json: &str, key: &str) -> Option<String> {
    let json = json.strip_prefix('\u{FEFF}').unwrap_or(json);
    let bytes = json.as_bytes();
    let key_bytes = key.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] != b'"' {
            i += 1;
            continue;
        }
        let (parsed_key, next_i) = parse_json_string(bytes, i)?;
        i = next_i;

        // Skip ASCII whitespace after the string.
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b':' {
            continue;
        }
        i += 1; // consume ':'
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }

        if parsed_key.as_bytes() == key_bytes {
            if i < bytes.len() && bytes[i] == b'"' {
                let (val, _) = parse_json_string(bytes, i)?;
                return Some(val);
            }
            return None;
        }
    }
    None
}

fn parse_json_string(bytes: &[u8], start_quote: usize) -> Option<(String, usize)> {
    if start_quote >= bytes.len() || bytes[start_quote] != b'"' {
        return None;
    }
    let mut out = Vec::new();
    let mut i = start_quote + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            let s = String::from_utf8(out).ok()?;
            return Some((s, i + 1));
        }
        if b == b'\\' {
            i += 1;
            if i >= bytes.len() {
                return None;
            }
            match bytes[i] {
                b'"' => out.push(b'"'),
                b'\\' => out.push(b'\\'),
                b'/' => out.push(b'/'),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0C),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                other => out.push(other),
            }
            i += 1;
        } else {
            out.push(b);
            i += 1;
        }
    }
    None
}

/// Extracts `"library_path"` from an OpenXR `ActiveRuntime` manifest JSON.
pub fn parse_runtime_manifest_library_path(json: &str) -> Option<String> {
    let path = parse_json_string_field(json, "library_path")?;
    let trimmed = path.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(String::from(trimmed))
    }
}

/// Extracts optional `"name"` from an OpenXR `ActiveRuntime` manifest JSON.
pub fn parse_runtime_manifest_name(json: &str) -> Option<String> {
    let name = parse_json_string_field(json, "name")?;
    let trimmed = name.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(String::from(trimmed))
    }
}

/// Resolves a manifest's `library_path` relative to `manifest_path` when `library_path` is relative.
/// Normalizes `/` separators to `\` when joining onto a Windows path so `LoadLibraryExW` with
/// `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR` accepts the resulting path.
pub fn resolve_library_path(manifest_path: &str, library_path: &str) -> String {
    let lib = library_path.trim();
    let lib_bytes = lib.as_bytes();
    let is_abs = lib_bytes.starts_with(b"\\\\")
        || lib_bytes.starts_with(b"/")
        || (lib_bytes.len() >= 2 && lib_bytes[1] == b':');
    if is_abs {
        return if lib.contains('\\') || (lib_bytes.len() >= 2 && lib_bytes[1] == b':') {
            lib.replace('/', "\\")
        } else {
            String::from(lib)
        };
    }

    let dir = match manifest_path.rfind(['\\', '/']) {
        Some(idx) => &manifest_path[..=idx],
        None => "",
    };
    let mut rel = lib;
    while let Some(rest) = rel.strip_prefix(".\\").or_else(|| rel.strip_prefix("./")) {
        rel = rest;
    }

    let mut full = String::with_capacity(dir.len() + rel.len());
    full.push_str(dir);
    if dir.contains('\\') {
        for ch in rel.chars() {
            full.push(if ch == '/' { '\\' } else { ch });
        }
    } else {
        full.push_str(rel);
    }
    full
}

/// OpenXR `XR_MAKE_VERSION(major, minor, patch)`.
pub const fn xr_make_version(major: u16, minor: u16, patch: u32) -> u64 {
    ((major as u64) << 48) | ((minor as u64) << 32) | (patch as u64)
}

/// OpenXR 1.0.0 base API version.
pub const XR_API_VERSION_1_0: u64 = xr_make_version(1, 0, 0);
/// Maximum OpenXR 1.x API version accepted during loader-runtime negotiation.
/// Matches Khronos OpenXR loader (`XR_MAKE_VERSION(1, 0x3ff, 0xfff)`) so OpenXR 1.1.x+ runtimes
/// (including VDXR >= 1.1.36) pass `maxApiVersion >= XR_CURRENT_API_VERSION`.
pub const XR_API_VERSION_1_MAX: u64 = xr_make_version(1, 0x03FF, 0x0FFF);

/// Candidate kind for OpenXR runtime discovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeCandidateKind {
    ManifestJson,
    DirectDll,
}

/// Builds deduplicated Virtual Desktop Streamer (VDXR) fallback probe paths from optional
/// `%ProgramFiles%` and `%ProgramFiles(x86)%` environment values plus standard default roots.
pub fn build_vdxr_fallback_candidates(
    program_files: Option<&str>,
    program_files_x86: Option<&str>,
) -> Vec<(RuntimeCandidateKind, String)> {
    const VDXR_ENTRIES: &[(RuntimeCandidateKind, &str)] = &[
        (
            RuntimeCandidateKind::ManifestJson,
            "Virtual Desktop Streamer\\OpenXR\\virtualdesktop-openxr.json",
        ),
        (
            RuntimeCandidateKind::DirectDll,
            "Virtual Desktop Streamer\\OpenXR\\virtualdesktop-openxr.dll",
        ),
        (
            RuntimeCandidateKind::DirectDll,
            "Virtual Desktop Streamer\\OpenXR\\openxr-virtualdesktop.dll",
        ),
        (
            RuntimeCandidateKind::DirectDll,
            "Virtual Desktop Streamer\\OpenXR\\vdxr.dll",
        ),
    ];

    let mut roots: Vec<String> = Vec::new();
    let mut push_root = |raw: &str| {
        let trimmed = raw.trim().trim_end_matches(['\\', '/']);
        if trimmed.is_empty() {
            return;
        }
        if !roots.iter().any(|r| r.eq_ignore_ascii_case(trimmed)) {
            roots.push(String::from(trimmed));
        }
    };

    if let Some(pf) = program_files {
        push_root(pf);
    }
    push_root(r"C:\Program Files");
    if let Some(pf86) = program_files_x86 {
        push_root(pf86);
    }
    push_root(r"C:\Program Files (x86)");

    let mut out = Vec::with_capacity(roots.len() * VDXR_ENTRIES.len());
    for root in &roots {
        for &(kind, suffix) in VDXR_ENTRIES {
            let mut p = String::with_capacity(root.len() + 1 + suffix.len());
            p.push_str(root);
            p.push('\\');
            p.push_str(suffix);
            out.push((kind, p));
        }
    }
    out
}

/// Builds deduplicated Meta Quest Link (Oculus PC OpenXR) fallback probe paths from optional
/// `%ProgramFiles%` and `%ProgramFiles(x86)%` environment values plus standard default roots.
pub fn build_meta_link_fallback_candidates(
    program_files: Option<&str>,
    program_files_x86: Option<&str>,
) -> Vec<(RuntimeCandidateKind, String)> {
    const META_ENTRIES: &[(RuntimeCandidateKind, &str)] = &[
        (
            RuntimeCandidateKind::ManifestJson,
            "Oculus\\Support\\oculus-runtime\\oculus_openxr_64.json",
        ),
        (
            RuntimeCandidateKind::ManifestJson,
            "Meta Horizon\\Support\\oculus-runtime\\oculus_openxr_64.json",
        ),
    ];

    let mut roots: Vec<String> = Vec::new();
    let mut push_root = |raw: &str| {
        let trimmed = raw.trim().trim_end_matches(['\\', '/']);
        if trimmed.is_empty() {
            return;
        }
        if !roots.iter().any(|r| r.eq_ignore_ascii_case(trimmed)) {
            roots.push(String::from(trimmed));
        }
    };

    if let Some(pf) = program_files {
        push_root(pf);
    }
    push_root(r"C:\Program Files");
    if let Some(pf86) = program_files_x86 {
        push_root(pf86);
    }
    push_root(r"C:\Program Files (x86)");

    let mut out = Vec::with_capacity(roots.len() * META_ENTRIES.len());
    for root in &roots {
        for &(kind, suffix) in META_ENTRIES {
            let mut p = String::with_capacity(root.len() + 1 + suffix.len());
            p.push_str(root);
            p.push('\\');
            p.push_str(suffix);
            out.push((kind, p));
        }
    }
    out
}

/// Returns `true` if the runtime name or manifest path identifies Virtual Desktop's VDXR runtime.
pub fn is_vdxr_name(s: &str) -> bool {
    contains_ascii_ignore_case(s, "vdxr") || contains_ascii_ignore_case(s, "virtual desktop") || contains_ascii_ignore_case(s, "virtualdesktop")
}

fn contains_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return false;
    }
    h.windows(n.len()).any(|w| {
        w.iter()
            .zip(n.iter())
            .all(|(a, b)| a.to_ascii_lowercase() == b.to_ascii_lowercase())
    })
}

    /// Converts an OpenXR `XrSessionState` enum value to a compact human-readable label.
pub fn xr_session_state_name(state: i32) -> &'static str {
    match state {
        0 => "UNKNOWN",
        1 => "IDLE",
        2 => "READY",
        3 => "SYNCHRONIZED",
        4 => "VISIBLE",
        5 => "FOCUSED",
        6 => "STOPPING",
        7 => "LOSS_PENDING",
        8 => "EXITING",
        _ => "OTHER",
    }
}

/// Computes the center head pose from 1+ `xrLocateViews` eye poses (midpoint position,
/// first eye's orientation — stereo eyes share head orientation in OpenXR).
pub fn center_eye_pose(poses: &[XrPosef]) -> Option<XrPosef> {
    let first = *poses.first()?;
    if poses.len() < 2 {
        return Some(first);
    }
    let second = poses[1];
    Some(XrPosef {
        orientation: first.orientation,
        position: XrVector3f {
            x: (first.position.x + second.position.x) * 0.5,
            y: (first.position.y + second.position.y) * 0.5,
            z: (first.position.z + second.position.z) * 0.5,
        },
    })
}

/// Live headless OpenXR / VDXR head-tracking receiver.
pub struct OpenXrTracker {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    session: Option<win_xr::OpenXrSession>,
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    open_stub: bool,
    runtime_name: String,
    is_vdxr: bool,
    last_error: Option<String>,
    verbose_next: bool,
    last_attempt_ms: u64,
    has_attempted: bool,
    opened_at_ms: u64,
    last_diag_log_ms: u64,
    last_diag_logged: String,
    diag_log_count: u8,
    logged_first_pose: bool,
    last_pose_log_ms: u64,
    pose_log_count: u8,
    last_logged_pose: RawPose,
    saw_untracked_identity: bool,
    last_flags: u64,
    orientation_tracked: bool,
    has_pose: bool,
    latest: RawPose,
    zero: RawPose,
    last_pose_ms: u64,
}

impl Default for OpenXrTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenXrTracker {
    pub fn new() -> Self {
        Self {
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            session: None,
            #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
            open_stub: false,
            runtime_name: String::new(),
            is_vdxr: false,
            last_error: None,
            verbose_next: true,
            last_attempt_ms: 0,
            has_attempted: false,
            opened_at_ms: 0,
            last_diag_log_ms: 0,
            last_diag_logged: String::new(),
            diag_log_count: 0,
            logged_first_pose: false,
            last_pose_log_ms: 0,
            pose_log_count: 0,
            last_logged_pose: RawPose::default(),
            saw_untracked_identity: false,
            last_flags: 0,
            orientation_tracked: false,
            has_pose: false,
            latest: RawPose::default(),
            zero: RawPose::default(),
            last_pose_ms: 0,
        }
    }

    pub fn is_open(&self) -> bool {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            self.session.is_some()
        }
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        {
            self.open_stub
        }
    }

    pub fn runtime_name(&self) -> &str {
        &self.runtime_name
    }

    pub fn is_vdxr(&self) -> bool {
        self.is_vdxr
    }

    /// Returns `true` when OpenXR is open and returning only untracked identity poses
    /// (`ORIENTATION_TRACKED_BIT == 0` and `(0, 0, 0, 1)`).
    pub fn is_untracked(&self) -> bool {
        self.is_open() && !self.has_pose && self.saw_untracked_identity
    }

    /// Last `location_flags` / `view_state_flags` observed from OpenXR.
    pub fn last_flags(&self) -> u64 {
        self.last_flags
    }

    /// Whether the most recent active pose had `ORIENTATION_TRACKED_BIT` set.
    #[allow(dead_code)]
    pub fn is_orientation_tracked(&self) -> bool {
        self.orientation_tracked
    }

    #[allow(dead_code)]
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Concise live telemetry for menu notes and `viper.log` while waiting for a valid 6DOF pose.
    pub fn diagnostic_summary(&self) -> Option<String> {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            if let Some(sess) = self.session.as_ref() {
                return Some(sess.diagnostic_summary());
            }
        }
        self.last_error.clone()
    }

    /// Resets the retry cooldown so the next `ensure_open` attempts immediately with full logging.
    pub fn reset_backoff(&mut self) {
        self.has_attempted = false;
        self.last_attempt_ms = 0;
        self.verbose_next = true;
    }

    /// Attempts to open a headless OpenXR session if not already open (respecting retry backoff).
    ///
    /// Returns:
    /// - `Ok(true)` if a new session was just established.
    /// - `Ok(false)` if already open or waiting for retry backoff.
    /// - `Err(reason)` if a new connection attempt just failed (caller can log `reason`).
    pub fn ensure_open(&mut self, now_ms: u64) -> Result<bool, String> {
        if self.is_open() {
            return Ok(false);
        }
        if self.has_attempted && now_ms.saturating_sub(self.last_attempt_ms) < OPENXR_RETRY_INTERVAL_MS
        {
            return Ok(false);
        }
        self.has_attempted = true;
        self.last_attempt_ms = now_ms;
        let verbose = self.verbose_next;
        self.verbose_next = false;

        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            match win_xr::OpenXrSession::open(verbose) {
                Ok(sess) => {
                    self.runtime_name = sess.runtime_name.clone();
                    self.is_vdxr = sess.is_vdxr;
                    self.last_error = None;
                    self.opened_at_ms = now_ms;
                    self.last_diag_log_ms = 0;
                    self.last_diag_logged.clear();
                    self.diag_log_count = 0;
                    self.logged_first_pose = false;
                    self.last_pose_log_ms = 0;
                    self.pose_log_count = 0;
                    self.last_logged_pose = RawPose::default();
                    self.saw_untracked_identity = false;
                    self.last_flags = 0;
                    self.orientation_tracked = false;
                    self.has_pose = false;
                    self.last_pose_ms = 0;
                    self.session = Some(sess);
                    Ok(true)
                }
                Err(reason) => {
                    self.last_error = Some(reason.clone());
                    Err(reason)
                }
            }
        }
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        {
            let _ = (now_ms, verbose);
            let msg = String::from("OpenXR only supported on Windows x64");
            self.last_error = Some(msg.clone());
            Err(msg)
        }
    }

    /// Polls OpenXR events and locates the headset `VIEW` space in `LOCAL`/`STAGE` (or `xrLocateViews`).
    pub fn poll(&mut self, now_ms: u64) {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            let mut lost = false;
            if let Some(sess) = self.session.as_mut() {
                match sess.poll_pose(now_ms) {
                    win_xr::PollOutcome::Pose {
                        pose,
                        source,
                        flags,
                        tracked,
                        raw_quat,
                    } => {
                        if !self.has_pose {
                            // Auto-zero initial heading/position on first genuinely tracked/live pose.
                            self.zero = pose;
                        }
                        self.latest = pose;
                        self.has_pose = true;
                        self.last_pose_ms = now_ms;
                        self.saw_untracked_identity = false;
                        self.last_flags = flags;
                        self.orientation_tracked = tracked;

                        let rel = relative_pose(self.latest, self.zero, 1.0, false);
                        let moved_since_log =
                            wrap_angle(pose.yaw_rad - self.last_logged_pose.yaw_rad).abs() > 0.05
                                || (pose.pitch_rad - self.last_logged_pose.pitch_rad).abs() > 0.05
                                || (pose.roll_rad - self.last_logged_pose.roll_rad).abs() > 0.05;
                        if !self.logged_first_pose {
                            self.logged_first_pose = true;
                            self.last_pose_log_ms = now_ms;
                            self.last_logged_pose = pose;
                            self.pose_log_count = 1;
                            viper::log!(
                                "viper-vr[xr]: first 6DOF pose via {} (state={}, flags=0x{:x}, tracked={}, q=({:.3},{:.3},{:.3},{:.3}), raw Y:{:+.1}° P:{:+.1}° R:{:+.1}°)",
                                source,
                                xr_session_state_name(sess.session_state()),
                                flags,
                                tracked,
                                raw_quat.x,
                                raw_quat.y,
                                raw_quat.z,
                                raw_quat.w,
                                pose.yaw_rad.to_degrees(),
                                pose.pitch_rad.to_degrees(),
                                pose.roll_rad.to_degrees()
                            );
                        } else if self.pose_log_count < 5
                            && now_ms.saturating_sub(self.last_pose_log_ms) >= 5_000
                            && (moved_since_log || self.pose_log_count < 2)
                        {
                            self.last_pose_log_ms = now_ms;
                            self.last_logged_pose = pose;
                            self.pose_log_count = self.pose_log_count.saturating_add(1);
                            viper::log!(
                                "viper-vr[xr]: pose sample via {} (flags=0x{:x}, tracked={}, rel Y:{:+.1}° P:{:+.1}° R:{:+.1}°, raw Y:{:+.1}° P:{:+.1}° R:{:+.1}°)",
                                source,
                                flags,
                                tracked,
                                rel.rotation.yaw.to_degrees(),
                                rel.rotation.pitch.to_degrees(),
                                rel.rotation.roll.to_degrees(),
                                pose.yaw_rad.to_degrees(),
                                pose.pitch_rad.to_degrees(),
                                pose.roll_rad.to_degrees()
                            );
                        }
                    }
                    win_xr::PollOutcome::Untracked {
                        source,
                        flags,
                        raw_quat,
                    } => {
                        self.saw_untracked_identity = true;
                        self.last_flags = flags;
                        self.orientation_tracked = false;
                        // Rate-limited diagnostic log so viper.log immediately reveals untracked identity poses.
                        let since_last = now_ms.saturating_sub(self.last_diag_log_ms);
                        if self.diag_log_count < 8
                            && (self.last_diag_log_ms == 0 || since_last >= 5_000)
                        {
                            let diag = sess.diagnostic_summary();
                            viper::log!(
                                "viper-vr[xr]: untracked identity pose via {} (flags=0x{:x}, q=({:.3},{:.3},{:.3},{:.3}), {}) — HMD not streaming live 6DOF to headless session",
                                source,
                                flags,
                                raw_quat.x,
                                raw_quat.y,
                                raw_quat.z,
                                raw_quat.w,
                                diag
                            );
                            self.last_diag_logged = diag;
                            self.last_diag_log_ms = now_ms;
                            self.diag_log_count = self.diag_log_count.saturating_add(1);
                        }
                    }
                    win_xr::PollOutcome::Waiting => {
                        // Rate-limited telemetry while waiting for valid 6DOF poses.
                        let waited = now_ms.saturating_sub(self.opened_at_ms);
                        let since_last = now_ms.saturating_sub(self.last_diag_log_ms);
                        if self.diag_log_count < 8
                            && waited >= 1_000
                            && (self.last_diag_log_ms == 0 || since_last >= 5_000)
                        {
                            let diag = sess.diagnostic_summary();
                            if self.last_diag_log_ms == 0
                                || diag != self.last_diag_logged
                                || since_last >= 10_000
                            {
                                viper::log!("viper-vr[xr]: waiting for pose ({})", diag);
                                self.last_diag_logged = diag;
                                self.last_diag_log_ms = now_ms;
                                self.diag_log_count = self.diag_log_count.saturating_add(1);
                            }
                        }
                    }
                    win_xr::PollOutcome::Lost => {
                        lost = true;
                    }
                }
            }
            if lost {
                viper::log!("viper-vr[xr]: session lost/exiting; closing and will retry");
                self.close();
                self.last_error = Some(String::from("session_lost"));
                self.has_attempted = true;
                self.last_attempt_ms = now_ms;
            }
        }
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        {
            let _ = now_ms;
        }
    }

    /// Cleanly destroys OpenXR spaces, session, and instance.
    pub fn close(&mut self) {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            if let Some(mut sess) = self.session.take() {
                sess.close();
            }
        }
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        {
            self.open_stub = false;
        }
        self.has_pose = false;
        self.last_pose_ms = 0;
        self.opened_at_ms = 0;
        self.last_diag_log_ms = 0;
        self.last_diag_logged.clear();
        self.diag_log_count = 0;
        self.logged_first_pose = false;
        self.last_pose_log_ms = 0;
        self.pose_log_count = 0;
        self.last_logged_pose = RawPose::default();
        self.saw_untracked_identity = false;
        self.last_flags = 0;
        self.orientation_tracked = false;
        self.runtime_name.clear();
        self.is_vdxr = false;
        self.verbose_next = true;
    }

    /// Captures the current OpenXR pose as the new recentered neutral origin.
    pub fn recenter(&mut self) {
        if self.has_pose {
            self.zero = self.latest;
        }
    }

    /// Returns whether a valid OpenXR pose was received recently.
    pub fn is_connected(&self, now_ms: u64) -> bool {
        self.is_open()
            && self.has_pose
            && now_ms.saturating_sub(self.last_pose_ms) <= OPENXR_CONNECTED_TIMEOUT_MS
    }

    /// Returns the current processed 6DOF head-tracking delta if connected, else `None`.
    pub fn current_pose(&self, now_ms: u64, sensitivity: f32, enable_lean: bool) -> Option<HeadPose> {
        if !self.is_connected(now_ms) {
            return None;
        }
        Some(relative_pose(self.latest, self.zero, sensitivity, enable_lean))
    }

    #[cfg(test)]
    pub fn open_stub_for_test(&mut self, runtime_name: &str) {
        self.open_stub = true;
        self.runtime_name = String::from(runtime_name);
        self.is_vdxr = is_vdxr_name(runtime_name);
    }

    #[cfg(test)]
    pub fn inject_pose_for_test(&mut self, pose: XrPosef, flags: u64, now_ms: u64) -> XrPoseQuality {
        let (quality, raw_opt) = evaluate_xr_pose(pose, flags);
        self.last_flags = flags;
        match (quality, raw_opt) {
            (XrPoseQuality::Tracked | XrPoseQuality::ValidUntrackedLive, Some(raw)) => {
                if !self.has_pose {
                    self.zero = raw;
                }
                self.latest = raw;
                self.has_pose = true;
                self.last_pose_ms = now_ms;
                self.saw_untracked_identity = false;
                self.orientation_tracked = quality == XrPoseQuality::Tracked;
            }
            (XrPoseQuality::ValidUntrackedIdentity, _) => {
                self.saw_untracked_identity = true;
                self.orientation_tracked = false;
            }
            _ => {
                self.orientation_tracked = false;
            }
        }
        quality
    }
}

impl Drop for OpenXrTracker {
    fn drop(&mut self) {
        self.close();
    }
}

// --- Windows x64 PEB-resolved OpenXR 1.0 headless backend -----------------------------------------

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub(crate) mod win_xr {
    use super::*;
    use alloc::boxed::Box;
    use alloc::format;
    use alloc::vec;
    use core::ffi::c_void;
    use viper_rt::win32;

    // --- OpenXR 1.0 constants ---

    pub const XR_SUCCESS: i32 = 0;
    pub const XR_EVENT_UNAVAILABLE: i32 = 4;
    pub const XR_ERROR_SESSION_RUNNING: i32 = -14;

    pub const XR_NULL_HANDLE: u64 = 0;
    pub const XR_NULL_SYSTEM_ID: u64 = 0;

    pub const XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY: i32 = 1;
    pub const XR_REFERENCE_SPACE_TYPE_VIEW: i32 = 1;
    pub const XR_REFERENCE_SPACE_TYPE_LOCAL: i32 = 2;
    pub const XR_REFERENCE_SPACE_TYPE_STAGE: i32 = 3;
    pub const XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO: i32 = 2;

    pub const XR_SESSION_STATE_UNKNOWN: i32 = 0;
    pub const XR_SESSION_STATE_IDLE: i32 = 1;
    pub const XR_SESSION_STATE_READY: i32 = 2;
    pub const XR_SESSION_STATE_SYNCHRONIZED: i32 = 3;
    pub const XR_SESSION_STATE_VISIBLE: i32 = 4;
    pub const XR_SESSION_STATE_FOCUSED: i32 = 5;
    pub const XR_SESSION_STATE_STOPPING: i32 = 6;
    pub const XR_SESSION_STATE_LOSS_PENDING: i32 = 7;
    pub const XR_SESSION_STATE_EXITING: i32 = 8;

    const XR_LOADER_INTERFACE_STRUCT_LOADER_INFO: u32 = 1;
    const XR_LOADER_INTERFACE_STRUCT_RUNTIME_REQUEST: u32 = 3;
    const XR_CURRENT_LOADER_RUNTIME_VERSION: u32 = 1;

    pub const EXT_MND_HEADLESS: &[u8] = b"XR_MND_headless\0";
    pub const EXT_D3D12_ENABLE: &[u8] = b"XR_KHR_D3D12_enable\0";
    pub const EXT_WIN32_QPC_TIME: &[u8] = b"XR_KHR_win32_convert_performance_counter_time\0";
    pub const EXT_META_TOUCH_PLUS: &[u8] = b"XR_META_touch_controller_plus\0";

    // --- OpenXR 1.0 structs ---

    pub type PfnXrVoidFunction = unsafe extern "system" fn();
    pub type PfnXrGetInstanceProcAddr =
        unsafe extern "system" fn(u64, *const u8, *mut Option<PfnXrVoidFunction>) -> i32;
    type PfnXrNegotiateLoaderRuntimeInterface = unsafe extern "system" fn(
        *const XrNegotiateLoaderInfo,
        *mut XrNegotiateRuntimeRequest,
    ) -> i32;

    pub type PfnXrEnumerateInstanceExtensionProperties =
        unsafe extern "system" fn(*const u8, u32, *mut u32, *mut XrExtensionProperties) -> i32;
    pub type PfnXrCreateInstance =
        unsafe extern "system" fn(*const XrInstanceCreateInfo, *mut u64) -> i32;
    pub type PfnXrDestroyInstance = unsafe extern "system" fn(u64) -> i32;
    pub type PfnXrGetInstanceProperties =
        unsafe extern "system" fn(u64, *mut XrInstanceProperties) -> i32;
    pub type PfnXrGetSystem =
        unsafe extern "system" fn(u64, *const XrSystemGetInfo, *mut u64) -> i32;
    pub type PfnXrCreateSession =
        unsafe extern "system" fn(u64, *const XrSessionCreateInfo, *mut u64) -> i32;
    pub type PfnXrDestroySession = unsafe extern "system" fn(u64) -> i32;
    pub type PfnXrBeginSession =
        unsafe extern "system" fn(u64, *const XrSessionBeginInfo) -> i32;
    pub type PfnXrEndSession = unsafe extern "system" fn(u64) -> i32;
    pub type PfnXrCreateReferenceSpace =
        unsafe extern "system" fn(u64, *const XrReferenceSpaceCreateInfo, *mut u64) -> i32;
    pub type PfnXrDestroySpace = unsafe extern "system" fn(u64) -> i32;
    pub type PfnXrLocateSpace =
        unsafe extern "system" fn(u64, u64, i64, *mut XrSpaceLocation) -> i32;
    pub type PfnXrEnumerateViewConfigurations =
        unsafe extern "system" fn(u64, u64, u32, *mut u32, *mut i32) -> i32;
    pub type PfnXrLocateViews = unsafe extern "system" fn(
        u64,
        *const XrViewLocateInfo,
        *mut XrViewState,
        u32,
        *mut u32,
        *mut XrView,
    ) -> i32;
    pub type PfnXrPollEvent = unsafe extern "system" fn(u64, *mut XrEventDataBuffer) -> i32;
    pub type PfnXrConvertWin32PerformanceCounterToTimeKHR =
        unsafe extern "system" fn(u64, *const i64, *mut i64) -> i32;

    #[repr(C)]
    struct XrNegotiateLoaderInfo {
        struct_type: u32,
        struct_version: u32,
        struct_size: usize,
        min_interface_version: u32,
        max_interface_version: u32,
        min_api_version: u64,
        max_api_version: u64,
    }

    #[repr(C)]
    struct XrNegotiateRuntimeRequest {
        struct_type: u32,
        struct_version: u32,
        struct_size: usize,
        runtime_interface_version: u32,
        runtime_api_version: u64,
        get_instance_proc_addr: Option<PfnXrGetInstanceProcAddr>,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct XrExtensionProperties {
        pub ty: i32,
        pub next: *mut c_void,
        pub extension_name: [u8; 128],
        pub extension_version: u32,
    }

    #[repr(C)]
    pub struct XrApplicationInfo {
        pub application_name: [u8; 128],
        pub application_version: u32,
        pub engine_name: [u8; 128],
        pub engine_version: u32,
        pub api_version: u64,
    }

    #[repr(C)]
    pub struct XrInstanceCreateInfo {
        pub ty: i32,
        pub next: *const c_void,
        pub create_flags: u64,
        pub application_info: XrApplicationInfo,
        pub enabled_api_layer_count: u32,
        pub enabled_api_layer_names: *const *const u8,
        pub enabled_extension_count: u32,
        pub enabled_extension_names: *const *const u8,
    }

    #[repr(C)]
    pub struct XrInstanceProperties {
        pub ty: i32,
        pub next: *mut c_void,
        pub runtime_version: u64,
        pub runtime_name: [u8; 128],
    }

    #[repr(C)]
    pub struct XrSystemGetInfo {
        pub ty: i32,
        pub next: *const c_void,
        pub form_factor: i32,
    }

    #[repr(C)]
    pub struct XrSessionCreateInfo {
        pub ty: i32,
        pub next: *const c_void,
        pub create_flags: u64,
        pub system_id: u64,
    }

    #[repr(C)]
    pub struct XrSessionBeginInfo {
        pub ty: i32,
        pub next: *const c_void,
        pub primary_view_configuration_type: i32,
    }

    #[repr(C)]
    pub struct XrReferenceSpaceCreateInfo {
        pub ty: i32,
        pub next: *const c_void,
        pub reference_space_type: i32,
        pub pose_in_reference_space: XrPosef,
    }

    #[repr(C)]
    pub struct XrSpaceLocation {
        pub ty: i32,
        pub next: *mut c_void,
        pub location_flags: u64,
        pub pose: XrPosef,
    }

    #[repr(C)]
    pub struct XrViewLocateInfo {
        pub ty: i32,
        pub next: *const c_void,
        pub view_configuration_type: i32,
        pub display_time: i64,
        pub space: u64,
    }

    #[repr(C)]
    pub struct XrViewState {
        pub ty: i32,
        pub next: *mut c_void,
        pub view_state_flags: u64,
    }

    #[repr(C)]
    pub struct XrEventDataBuffer {
        pub ty: i32,
        pub next: *const c_void,
        pub varying: [u8; 4000],
    }

    #[repr(C)]
    pub struct XrEventDataSessionStateChanged {
        pub ty: i32,
        pub next: *const c_void,
        pub session: u64,
        pub state: i32,
        pub time: i64,
    }

    // --- Win32 PEB helpers (zero static imports) ---

    type LoadLibraryWFn = unsafe extern "system" fn(*const u16) -> *const u8;
    type LoadLibraryExWFn = unsafe extern "system" fn(*const u16, *mut c_void, u32) -> *const u8;
    type GetProcAddressFn = unsafe extern "system" fn(*const u8, *const u8) -> *const c_void;
    type GetLastErrorFn = unsafe extern "system" fn() -> u32;
    type ExpandEnvironmentStringsWFn = unsafe extern "system" fn(*const u16, *mut u16, u32) -> u32;
    type CreateFileWFn = unsafe extern "system" fn(
        *const u16,
        u32,
        u32,
        *const c_void,
        u32,
        u32,
        *mut c_void,
    ) -> *mut c_void;
    type ReadFileFn =
        unsafe extern "system" fn(*mut c_void, *mut u8, u32, *mut u32, *mut c_void) -> i32;
    type CloseHandleFn = unsafe extern "system" fn(*mut c_void) -> i32;
    type QueryPerformanceCounterFn = unsafe extern "system" fn(*mut i64) -> i32;
    type QueryPerformanceFrequencyFn = unsafe extern "system" fn(*mut i64) -> i32;

    type RegOpenKeyExWFn =
        unsafe extern "system" fn(usize, *const u16, u32, u32, *mut *mut c_void) -> i32;
    type RegQueryValueExWFn = unsafe extern "system" fn(
        *mut c_void,
        *const u16,
        *mut u32,
        *mut u32,
        *mut u8,
        *mut u32,
    ) -> i32;
    type RegCloseKeyFn = unsafe extern "system" fn(*mut c_void) -> i32;

    const HKEY_CURRENT_USER: usize = 0x8000_0001;
    const HKEY_LOCAL_MACHINE: usize = 0x8000_0002;
    const KEY_READ: u32 = 0x0002_0019;
    const KEY_WOW64_64KEY: u32 = 0x0100;
    const REG_SZ: u32 = 1;
    const REG_EXPAND_SZ: u32 = 2;

    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
    const INVALID_HANDLE_VALUE: *mut c_void = (!0usize) as *mut c_void;
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
    const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
    const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

    pub struct WinKernel {
        pub load_library_w: LoadLibraryWFn,
        pub load_library_ex_w: Option<LoadLibraryExWFn>,
        pub get_proc_address: Option<GetProcAddressFn>,
        pub get_last_error: Option<GetLastErrorFn>,
        pub expand_env_strings_w: Option<ExpandEnvironmentStringsWFn>,
        pub create_file_w: CreateFileWFn,
        pub read_file: ReadFileFn,
        pub close_handle: CloseHandleFn,
        pub qpc: QueryPerformanceCounterFn,
        pub qpf: QueryPerformanceFrequencyFn,
    }

    pub unsafe fn resolve_kernel_sym(name: &str) -> Option<*const c_void> {
        win32::resolve_proc("kernel32.dll", name)
            .or_else(|| win32::resolve_proc("kernelbase.dll", name))
    }

    pub unsafe fn resolve_kernel() -> Option<WinKernel> {
        Some(WinKernel {
            load_library_w: core::mem::transmute(resolve_kernel_sym("LoadLibraryW")?),
            load_library_ex_w: resolve_kernel_sym("LoadLibraryExW")
                .map(|p| core::mem::transmute(p)),
            get_proc_address: resolve_kernel_sym("GetProcAddress")
                .map(|p| core::mem::transmute(p)),
            get_last_error: resolve_kernel_sym("GetLastError").map(|p| core::mem::transmute(p)),
            expand_env_strings_w: resolve_kernel_sym("ExpandEnvironmentStringsW")
                .map(|p| core::mem::transmute(p)),
            create_file_w: core::mem::transmute(resolve_kernel_sym("CreateFileW")?),
            read_file: core::mem::transmute(resolve_kernel_sym("ReadFile")?),
            close_handle: core::mem::transmute(resolve_kernel_sym("CloseHandle")?),
            qpc: core::mem::transmute(resolve_kernel_sym("QueryPerformanceCounter")?),
            qpf: core::mem::transmute(resolve_kernel_sym("QueryPerformanceFrequency")?),
        })
    }

    unsafe fn last_win32_error(k: &WinKernel) -> u32 {
        match k.get_last_error {
            Some(f) => f(),
            None => 0,
        }
    }

    unsafe fn expand_env_string(k: &WinKernel, raw: &str) -> String {
        if !raw.contains('%') {
            return String::from(raw);
        }
        let Some(expand) = k.expand_env_strings_w else {
            return String::from(raw);
        };
        let wide = to_wide_nul(raw);
        let mut buf = [0u16; 1024];
        let n = expand(wide.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) as usize;
        if n == 0 || n > buf.len() {
            return String::from(raw);
        }
        let end = if n > 0 && buf[n - 1] == 0 { n - 1 } else { n };
        String::from_utf16_lossy(&buf[..end])
    }

    unsafe fn resolve_sym(
        k: &WinKernel,
        module_base: *const u8,
        name_cstr: &[u8],
        name_str: &str,
    ) -> Option<*const c_void> {
        if let Some(gpa) = k.get_proc_address {
            let p = gpa(module_base, name_cstr.as_ptr());
            if !p.is_null() {
                return Some(p);
            }
        }
        win32::find_export(module_base, name_str)
    }

    pub fn to_wide_nul(s: &str) -> Vec<u16> {
        let mut out: Vec<u16> = s.encode_utf16().collect();
        out.push(0);
        out
    }

    unsafe fn resolve_registry_fns(
        k: &WinKernel,
        verbose: bool,
    ) -> Option<(RegOpenKeyExWFn, RegQueryValueExWFn, RegCloseKeyFn)> {
        let advapi_wide = to_wide_nul("advapi32.dll");
        let advapi = win32::find_module("advapi32.dll")
            .unwrap_or_else(|| (k.load_library_w)(advapi_wide.as_ptr()));
        let mut bases: [*const u8; 2] = [core::ptr::null(); 2];
        let mut count = 0usize;
        if !advapi.is_null() {
            bases[count] = advapi;
            count += 1;
        } else if verbose {
            viper::log!(
                "viper-vr[xr]: LoadLibraryW(advapi32.dll) failed (err={}), trying kernelbase.dll",
                last_win32_error(k)
            );
        }
        if let Some(kb) = win32::find_module("kernelbase.dll") {
            bases[count] = kb;
            count += 1;
        }
        for &base in &bases[..count] {
            let open = resolve_sym(k, base, b"RegOpenKeyExW\0", "RegOpenKeyExW");
            let query = resolve_sym(k, base, b"RegQueryValueExW\0", "RegQueryValueExW");
            let close = resolve_sym(k, base, b"RegCloseKey\0", "RegCloseKey");
            if let (Some(o), Some(q), Some(c)) = (open, query, close) {
                return Some((
                    core::mem::transmute(o),
                    core::mem::transmute(q),
                    core::mem::transmute(c),
                ));
            }
        }
        if verbose {
            viper::log!("viper-vr[xr]: failed to resolve RegOpenKeyExW/RegQueryValueExW/RegCloseKey");
        }
        None
    }

    unsafe fn read_active_runtime_from_hive(
        k: &WinKernel,
        reg_open: RegOpenKeyExWFn,
        reg_query: RegQueryValueExWFn,
        reg_close: RegCloseKeyFn,
        hive: usize,
        hive_name: &str,
        verbose: bool,
    ) -> Option<String> {
        let subkey = to_wide_nul("SOFTWARE\\Khronos\\OpenXR\\1");
        let mut hkey: *mut c_void = core::ptr::null_mut();
        let rc = reg_open(
            hive,
            subkey.as_ptr(),
            0,
            KEY_READ | KEY_WOW64_64KEY,
            &mut hkey,
        );
        if rc != 0 || hkey.is_null() {
            if verbose {
                viper::log!(
                    "viper-vr[xr]: reg open {}\\SOFTWARE\\Khronos\\OpenXR\\1 failed (rc={})",
                    hive_name,
                    rc
                );
            }
            return None;
        }

        let value_name = to_wide_nul("ActiveRuntime");
        let mut val_type: u32 = 0;
        let mut buf = [0u16; 512];
        let mut byte_len: u32 = (buf.len() * 2) as u32;
        let qrc = reg_query(
            hkey,
            value_name.as_ptr(),
            core::ptr::null_mut(),
            &mut val_type,
            buf.as_mut_ptr() as *mut u8,
            &mut byte_len,
        );
        let _ = reg_close(hkey);

        if qrc != 0 || (val_type != REG_SZ && val_type != REG_EXPAND_SZ) || byte_len < 2 {
            if verbose {
                viper::log!(
                    "viper-vr[xr]: reg query {}\\ActiveRuntime failed (rc={}, type={}, bytes={})",
                    hive_name,
                    qrc,
                    val_type,
                    byte_len
                );
            }
            return None;
        }
        let mut u16_len = (byte_len as usize) / 2;
        if u16_len > buf.len() {
            u16_len = buf.len();
        }
        while u16_len > 0 && buf[u16_len - 1] == 0 {
            u16_len -= 1;
        }
        if u16_len == 0 {
            return None;
        }
        let raw = String::from_utf16_lossy(&buf[..u16_len]);
        let expanded = if val_type == REG_EXPAND_SZ {
            expand_env_string(k, &raw)
        } else {
            raw
        };
        if verbose {
            viper::log!(
                "viper-vr[xr]: reg {}\\ActiveRuntime = \"{}\"",
                hive_name,
                expanded
            );
        }
        Some(expanded)
    }

    unsafe fn read_file_utf8(k: &WinKernel, path: &str) -> Result<String, u32> {
        let wide = to_wide_nul(path);
        let handle = (k.create_file_w)(
            wide.as_ptr(),
            GENERIC_READ,
            FILE_SHARE_READ,
            core::ptr::null(),
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            core::ptr::null_mut(),
        );
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            return Err(last_win32_error(k));
        }

        let mut data = Vec::new();
        let mut chunk = [0u8; 4096];
        const MAX_MANIFEST_BYTES: usize = 64 * 1024;
        loop {
            let mut read: u32 = 0;
            let ok = (k.read_file)(
                handle,
                chunk.as_mut_ptr(),
                chunk.len() as u32,
                &mut read,
                core::ptr::null_mut(),
            );
            if ok == 0 || read == 0 {
                break;
            }
            let n = read as usize;
            if data.len() + n > MAX_MANIFEST_BYTES {
                break;
            }
            data.extend_from_slice(&chunk[..n]);
        }
        let _ = (k.close_handle)(handle);
        if data.is_empty() {
            return Err(0);
        }
        let s = String::from_utf8(data).map_err(|_| 0u32)?;
        Ok(String::from(s.strip_prefix('\u{FEFF}').unwrap_or(&s)))
    }

    unsafe fn load_runtime_dll(
        k: &WinKernel,
        dll_path: &str,
        verbose: bool,
    ) -> Result<*const u8, u32> {
        let dll_wide = to_wide_nul(dll_path);
        let mut first_err: u32 = 0;

        if let Some(load_ex) = k.load_library_ex_w {
            let p = load_ex(
                dll_wide.as_ptr(),
                core::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            );
            if !p.is_null() {
                if verbose {
                    viper::log!("viper-vr[xr]: loaded DLL (flags=0x1100): {}", dll_path);
                }
                return Ok(p);
            }
            let e1 = last_win32_error(k);
            first_err = e1;
            if verbose {
                viper::log!(
                    "viper-vr[xr]: LoadLibraryExW(0x1100) failed (err={}) for {}",
                    e1,
                    dll_path
                );
            }

            let p2 = load_ex(
                dll_wide.as_ptr(),
                core::ptr::null_mut(),
                LOAD_WITH_ALTERED_SEARCH_PATH,
            );
            if !p2.is_null() {
                if verbose {
                    viper::log!("viper-vr[xr]: loaded DLL (flags=0x8): {}", dll_path);
                }
                return Ok(p2);
            }
            let e2 = last_win32_error(k);
            if e2 != 0 && (first_err == 0 || first_err == 87) {
                first_err = e2;
            }
            if verbose {
                viper::log!(
                    "viper-vr[xr]: LoadLibraryExW(0x8) failed (err={}) for {}",
                    e2,
                    dll_path
                );
            }
        }

        let p3 = (k.load_library_w)(dll_wide.as_ptr());
        if !p3.is_null() {
            if verbose {
                viper::log!("viper-vr[xr]: loaded DLL (LoadLibraryW): {}", dll_path);
            }
            return Ok(p3);
        }
        let e3 = last_win32_error(k);
        if verbose {
            viper::log!(
                "viper-vr[xr]: LoadLibraryW failed (err={}) for {}",
                e3,
                dll_path
            );
        }
        Err(if first_err != 0 { first_err } else { e3 })
    }

    unsafe fn negotiate_runtime_dll(
        k: &WinKernel,
        rt_base: *const u8,
        hint_name: String,
        dll_path: &str,
        verbose: bool,
    ) -> Result<(PfnXrGetInstanceProcAddr, String), String> {
        let mut neg_err: Option<i32> = None;

        // 1. Prefer standard OpenXR loader-runtime negotiation interface.
        if let Some(neg_ptr) = resolve_sym(
            k,
            rt_base,
            b"xrNegotiateLoaderRuntimeInterface\0",
            "xrNegotiateLoaderRuntimeInterface",
        ) {
            let negotiate: PfnXrNegotiateLoaderRuntimeInterface = core::mem::transmute(neg_ptr);
            let loader_info = XrNegotiateLoaderInfo {
                struct_type: XR_LOADER_INTERFACE_STRUCT_LOADER_INFO,
                struct_version: XR_CURRENT_LOADER_RUNTIME_VERSION,
                struct_size: core::mem::size_of::<XrNegotiateLoaderInfo>(),
                min_interface_version: XR_CURRENT_LOADER_RUNTIME_VERSION,
                max_interface_version: XR_CURRENT_LOADER_RUNTIME_VERSION,
                min_api_version: XR_API_VERSION_1_0,
                max_api_version: XR_API_VERSION_1_MAX,
            };
            let mut rt_req = XrNegotiateRuntimeRequest {
                struct_type: XR_LOADER_INTERFACE_STRUCT_RUNTIME_REQUEST,
                struct_version: XR_CURRENT_LOADER_RUNTIME_VERSION,
                struct_size: core::mem::size_of::<XrNegotiateRuntimeRequest>(),
                runtime_interface_version: 0,
                runtime_api_version: 0,
                get_instance_proc_addr: None,
            };
            let res = negotiate(&loader_info, &mut rt_req);
            if res >= 0 {
                if let Some(gipa) = rt_req.get_instance_proc_addr {
                    if verbose {
                        viper::log!(
                            "viper-vr[xr]: negotiated {} (iface={}, api=0x{:x})",
                            dll_path,
                            rt_req.runtime_interface_version,
                            rt_req.runtime_api_version
                        );
                    }
                    return Ok((gipa, hint_name));
                }
            }
            neg_err = Some(res);
            if verbose {
                viper::log!(
                    "viper-vr[xr]: xrNegotiateLoaderRuntimeInterface failed (res={}) on {}",
                    res,
                    dll_path
                );
            }
        }

        // 2. Fallback: direct xrGetInstanceProcAddr export.
        if let Some(p) = resolve_sym(
            k,
            rt_base,
            b"xrGetInstanceProcAddr\0",
            "xrGetInstanceProcAddr",
        ) {
            if verbose {
                viper::log!("viper-vr[xr]: resolved direct xrGetInstanceProcAddr on {}", dll_path);
            }
            return Ok((core::mem::transmute(p), hint_name));
        }

        match neg_err {
            Some(res) => Err(format!("neg_err={res}")),
            None => Err(String::from("no_xr_exports")),
        }
    }

    pub unsafe fn load_get_instance_proc_addr(
        k: &WinKernel,
        verbose: bool,
    ) -> Result<(PfnXrGetInstanceProcAddr, String), String> {
        // 1. Try openxr_loader.dll first (if already loaded or in game folder / PATH).
        let loader_wide = to_wide_nul("openxr_loader.dll");
        let loader_base = win32::find_module("openxr_loader.dll")
            .unwrap_or_else(|| (k.load_library_w)(loader_wide.as_ptr()));
        if !loader_base.is_null() {
            if let Some(p) = resolve_sym(
                k,
                loader_base,
                b"xrGetInstanceProcAddr\0",
                "xrGetInstanceProcAddr",
            ) {
                if verbose {
                    viper::log!("viper-vr[xr]: using openxr_loader.dll");
                }
                return Ok((core::mem::transmute(p), String::from("openxr_loader")));
            }
        } else if verbose {
            viper::log!(
                "viper-vr[xr]: openxr_loader.dll not present (err={}), probing ActiveRuntime & VDXR paths",
                last_win32_error(k)
            );
        }

        // 2. Build ordered, deduplicated runtime candidates:
        //    XR_RUNTIME_JSON -> HKLM ActiveRuntime -> HKCU ActiveRuntime -> VDXR fallback paths.
        let mut candidates: Vec<(&'static str, RuntimeCandidateKind, String)> = Vec::new();
        let mut push_candidate = |src: &'static str, kind: RuntimeCandidateKind, path: String| {
            let trimmed = path.trim();
            if trimmed.is_empty() {
                return;
            }
            if !candidates
                .iter()
                .any(|(_, k2, p2)| *k2 == kind && p2.eq_ignore_ascii_case(trimmed))
            {
                candidates.push((src, kind, String::from(trimmed)));
            }
        };

        let mut had_configured_runtime = false;

        if let Some(env_path) = win32::env_var("XR_RUNTIME_JSON") {
            if verbose {
                viper::log!("viper-vr[xr]: XR_RUNTIME_JSON = \"{}\"", env_path);
            }
            had_configured_runtime = true;
            push_candidate("env", RuntimeCandidateKind::ManifestJson, env_path);
        }

        if let Some((reg_open, reg_query, reg_close)) = resolve_registry_fns(k, verbose) {
            if let Some(p) = read_active_runtime_from_hive(
                k,
                reg_open,
                reg_query,
                reg_close,
                HKEY_LOCAL_MACHINE,
                "HKLM",
                verbose,
            ) {
                had_configured_runtime = true;
                push_candidate("HKLM", RuntimeCandidateKind::ManifestJson, p);
            }
            if let Some(p) = read_active_runtime_from_hive(
                k,
                reg_open,
                reg_query,
                reg_close,
                HKEY_CURRENT_USER,
                "HKCU",
                verbose,
            ) {
                had_configured_runtime = true;
                push_candidate("HKCU", RuntimeCandidateKind::ManifestJson, p);
            }
        }

        let pf = win32::env_var("ProgramFiles");
        let pf86 = win32::env_var("ProgramFiles(x86)");
        for (kind, path) in build_vdxr_fallback_candidates(pf.as_deref(), pf86.as_deref()) {
            push_candidate("vdxr-fallback", kind, path);
        }
        for (kind, path) in build_meta_link_fallback_candidates(pf.as_deref(), pf86.as_deref()) {
            push_candidate("meta-link-fallback", kind, path);
        }

        // Track the most specific failure observed (priority: higher = more informative).
        let mut best_err: Option<(u8, String)> = None;
        let mut record_err = |prio: u8, msg: String| {
            if best_err.as_ref().is_none_or(|(p, _)| prio > *p) {
                best_err = Some((prio, msg));
            }
        };

        for (src, kind, path) in &candidates {
            match kind {
                RuntimeCandidateKind::ManifestJson => {
                    let manifest_json = match read_file_utf8(k, path) {
                        Ok(s) => s,
                        Err(e) => {
                            if verbose {
                                viper::log!(
                                    "viper-vr[xr]: [{}] manifest unreadable (err={}): {}",
                                    src,
                                    e,
                                    path
                                );
                            }
                            if *src != "vdxr-fallback" && *src != "meta-link-fallback" {
                                record_err(2, format!("json_err(read={e})"));
                            }
                            continue;
                        }
                    };
                    let Some(raw_lib) = parse_runtime_manifest_library_path(&manifest_json) else {
                        if verbose {
                            viper::log!(
                                "viper-vr[xr]: [{}] manifest missing library_path: {}",
                                src,
                                path
                            );
                        }
                        record_err(3, String::from("json_err(no_library_path)"));
                        continue;
                    };
                    let hint_name = parse_runtime_manifest_name(&manifest_json)
                        .unwrap_or_else(|| path.clone());
                    let dll_path = resolve_library_path(path, &raw_lib);
                    if verbose {
                        viper::log!(
                            "viper-vr[xr]: [{}] manifest \"{}\" -> DLL \"{}\"",
                            src,
                            path,
                            dll_path
                        );
                    }
                    let rt_base = match load_runtime_dll(k, &dll_path, verbose) {
                        Ok(b) => b,
                        Err(e) => {
                            record_err(4, format!("dll_load_err={e}"));
                            continue;
                        }
                    };
                    match negotiate_runtime_dll(k, rt_base, hint_name, &dll_path, verbose) {
                        Ok(ok) => return Ok(ok),
                        Err(e) => {
                            record_err(5, e);
                            continue;
                        }
                    }
                }
                RuntimeCandidateKind::DirectDll => {
                    let rt_base = match load_runtime_dll(k, path, verbose) {
                        Ok(b) => b,
                        Err(e) => {
                            // ERROR_FILE_NOT_FOUND (2) / ERROR_PATH_NOT_FOUND (3) / ERROR_MOD_NOT_FOUND (126)
                            // on fallback probes shouldn't overwrite a configured-runtime error.
                            let prio = if e != 2 && e != 3 && e != 126 { 4 } else { 1 };
                            record_err(prio, format!("dll_load_err={e}"));
                            continue;
                        }
                    };
                    match negotiate_runtime_dll(k, rt_base, path.clone(), path, verbose) {
                        Ok(ok) => return Ok(ok),
                        Err(e) => {
                            record_err(5, e);
                            continue;
                        }
                    }
                }
            }
        }

        if let Some((prio, msg)) = best_err {
            if !had_configured_runtime && prio <= 1 {
                return Err(format!("reg=none, {msg}"));
            }
            return Err(msg);
        }
        Err(String::from("reg=none"))
    }

    pub unsafe fn get_xr_proc(
        gipa: PfnXrGetInstanceProcAddr,
        instance: u64,
        name_cstr: &[u8],
    ) -> Option<PfnXrVoidFunction> {
        let mut pfn: Option<PfnXrVoidFunction> = None;
        let res = gipa(instance, name_cstr.as_ptr(), &mut pfn);
        if res >= 0 {
            pfn
        } else {
            None
        }
    }

    pub fn cstr_buf_to_string(buf: &[u8]) -> String {
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end]).into_owned()
    }

    pub fn copy_cstr(dst: &mut [u8], src: &[u8]) {
        let max = dst.len().saturating_sub(1);
        let n = src.len().min(max);
        dst[..n].copy_from_slice(&src[..n]);
        dst[n] = 0;
    }

    pub enum PollOutcome {
        Pose {
            pose: RawPose,
            source: &'static str,
            flags: u64,
            tracked: bool,
            raw_quat: XrQuaternionf,
        },
        Untracked {
            source: &'static str,
            flags: u64,
            raw_quat: XrQuaternionf,
        },
        Waiting,
        Lost,
    }

    pub struct OpenXrSession {
        pub runtime_name: String,
        pub is_vdxr: bool,
        instance: u64,
        session: u64,
        local_space: u64,
        stage_space: u64,
        view_space: u64,
        primary_view_config: i32,
        session_state: i32,
        session_begun: bool,
        last_begin_res: Option<i32>,
        last_begin_attempt_ms: u64,
        last_poll_event_err: Option<i32>,
        last_locate_res: i32,
        last_location_flags: u64,
        last_stage_res: Option<i32>,
        last_stage_flags: u64,
        last_views_res: Option<i32>,
        last_views_flags: u64,
        last_time_src: &'static str,
        last_qpc_conv_res: Option<i32>,
        qpc: QueryPerformanceCounterFn,
        qpf_hz: i64,
        anchor_xr_time: Option<(i64, i64)>,
        event_buf: Box<XrEventDataBuffer>,
        pfn_destroy_instance: PfnXrDestroyInstance,
        pfn_destroy_session: PfnXrDestroySession,
        pfn_begin_session: PfnXrBeginSession,
        pfn_end_session: PfnXrEndSession,
        pfn_destroy_space: PfnXrDestroySpace,
        pfn_locate_space: PfnXrLocateSpace,
        pfn_locate_views: Option<PfnXrLocateViews>,
        pfn_poll_event: PfnXrPollEvent,
        pfn_qpc_to_time: Option<PfnXrConvertWin32PerformanceCounterToTimeKHR>,
    }

    impl OpenXrSession {
        pub fn open(verbose: bool) -> Result<Self, String> {
            unsafe {
                let k = resolve_kernel()
                    .ok_or_else(|| String::from("kernel_peb_err"))?;
                let (gipa, hint_name) = load_get_instance_proc_addr(&k, verbose)?;

                let pfn_create_instance: PfnXrCreateInstance = core::mem::transmute(
                    get_xr_proc(gipa, XR_NULL_HANDLE, b"xrCreateInstance\0")
                        .ok_or_else(|| String::from("no_xrCreateInstance"))?,
                );

                // Query available extensions (optional: if unavailable, try creating directly).
                let mut has_headless = true;
                let mut has_qpc_time = false;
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
                            has_headless = false;
                            for ext in &exts[..(out_count as usize).min(exts.len())] {
                                let name = cstr_buf_to_string(&ext.extension_name);
                                if name == "XR_MND_headless" {
                                    has_headless = true;
                                } else if name == "XR_KHR_win32_convert_performance_counter_time" {
                                    has_qpc_time = true;
                                }
                            }
                        }
                    }
                }

                if !has_headless {
                    return Err(String::from("no_headless"));
                }

                let mut app_info = XrApplicationInfo {
                    application_name: [0u8; 128],
                    application_version: 4,
                    engine_name: [0u8; 128],
                    engine_version: 4,
                    api_version: XR_API_VERSION_1_0,
                };
                copy_cstr(&mut app_info.application_name, b"VIper VR");
                copy_cstr(&mut app_info.engine_name, b"VIper");

                let ext_ptrs_both = [EXT_MND_HEADLESS.as_ptr(), EXT_WIN32_QPC_TIME.as_ptr()];
                let ext_ptrs_headless = [EXT_MND_HEADLESS.as_ptr()];

                let mut instance: u64 = XR_NULL_HANDLE;
                let mut res = if has_qpc_time {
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
                        enabled_extension_count: ext_ptrs_both.len() as u32,
                        enabled_extension_names: ext_ptrs_both.as_ptr(),
                    };
                    pfn_create_instance(&ci, &mut instance)
                } else {
                    -1
                };

                if res < 0 || instance == XR_NULL_HANDLE {
                    if has_qpc_time && verbose {
                        viper::log!(
                            "viper-vr[xr]: xrCreateInstance with QPC time ext failed (res={}), retrying headless-only",
                            res
                        );
                    }
                    has_qpc_time = false;
                    let ci = XrInstanceCreateInfo {
                        ty: XR_TYPE_INSTANCE_CREATE_INFO,
                        next: core::ptr::null(),
                        create_flags: 0,
                        application_info: app_info,
                        enabled_api_layer_count: 0,
                        enabled_api_layer_names: core::ptr::null(),
                        enabled_extension_count: ext_ptrs_headless.len() as u32,
                        enabled_extension_names: ext_ptrs_headless.as_ptr(),
                    };
                    res = pfn_create_instance(&ci, &mut instance);
                }

                if res < 0 || instance == XR_NULL_HANDLE {
                    return Err(format!("create_inst_err={res}"));
                }

                let pfn_destroy_instance: PfnXrDestroyInstance = core::mem::transmute(
                    match get_xr_proc(gipa, instance, b"xrDestroyInstance\0") {
                        Some(p) => p,
                        None => return Err(String::from("no_xrDestroyInstance")),
                    },
                );

                // Resolve core instance functions.
                let fail_instance = |msg: String| -> Result<Self, String> {
                    let _ = pfn_destroy_instance(instance);
                    Err(msg)
                };

                let Some(pfn_get_system) = get_xr_proc(gipa, instance, b"xrGetSystem\0") else {
                    return fail_instance(String::from("no_xrGetSystem"));
                };
                let Some(pfn_create_session) = get_xr_proc(gipa, instance, b"xrCreateSession\0")
                else {
                    return fail_instance(String::from("no_xrCreateSession"));
                };
                let Some(pfn_destroy_session) = get_xr_proc(gipa, instance, b"xrDestroySession\0")
                else {
                    return fail_instance(String::from("no_xrDestroySession"));
                };
                let Some(pfn_begin_session) = get_xr_proc(gipa, instance, b"xrBeginSession\0")
                else {
                    return fail_instance(String::from("no_xrBeginSession"));
                };
                let Some(pfn_end_session) = get_xr_proc(gipa, instance, b"xrEndSession\0") else {
                    return fail_instance(String::from("no_xrEndSession"));
                };
                let Some(pfn_create_ref_space) =
                    get_xr_proc(gipa, instance, b"xrCreateReferenceSpace\0")
                else {
                    return fail_instance(String::from("no_xrCreateReferenceSpace"));
                };
                let Some(pfn_destroy_space) = get_xr_proc(gipa, instance, b"xrDestroySpace\0")
                else {
                    return fail_instance(String::from("no_xrDestroySpace"));
                };
                let Some(pfn_locate_space) = get_xr_proc(gipa, instance, b"xrLocateSpace\0") else {
                    return fail_instance(String::from("no_xrLocateSpace"));
                };
                let Some(pfn_poll_event) = get_xr_proc(gipa, instance, b"xrPollEvent\0") else {
                    return fail_instance(String::from("no_xrPollEvent"));
                };

                let pfn_get_system: PfnXrGetSystem = core::mem::transmute(pfn_get_system);
                let pfn_create_session: PfnXrCreateSession =
                    core::mem::transmute(pfn_create_session);
                let pfn_destroy_session: PfnXrDestroySession =
                    core::mem::transmute(pfn_destroy_session);
                let pfn_begin_session: PfnXrBeginSession = core::mem::transmute(pfn_begin_session);
                let pfn_end_session: PfnXrEndSession = core::mem::transmute(pfn_end_session);
                let pfn_create_ref_space: PfnXrCreateReferenceSpace =
                    core::mem::transmute(pfn_create_ref_space);
                let pfn_destroy_space: PfnXrDestroySpace = core::mem::transmute(pfn_destroy_space);
                let pfn_locate_space: PfnXrLocateSpace = core::mem::transmute(pfn_locate_space);
                let pfn_poll_event: PfnXrPollEvent = core::mem::transmute(pfn_poll_event);

                let pfn_locate_views: Option<PfnXrLocateViews> =
                    get_xr_proc(gipa, instance, b"xrLocateViews\0")
                        .map(|p| core::mem::transmute(p));

                let pfn_qpc_to_time: Option<PfnXrConvertWin32PerformanceCounterToTimeKHR> =
                    if has_qpc_time {
                        get_xr_proc(
                            gipa,
                            instance,
                            b"xrConvertWin32PerformanceCounterToTimeKHR\0",
                        )
                        .map(|p| core::mem::transmute(p))
                    } else {
                        None
                    };

                // Query runtime name via xrGetInstanceProperties.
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
                        let name = cstr_buf_to_string(&props.runtime_name);
                        if !name.is_empty() {
                            runtime_name = name;
                        }
                    }
                }
                let is_vdxr = is_vdxr_name(&runtime_name) || is_vdxr_name(&hint_name);

                // Locate HMD system.
                let sys_info = XrSystemGetInfo {
                    ty: XR_TYPE_SYSTEM_GET_INFO,
                    next: core::ptr::null(),
                    form_factor: XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY,
                };
                let mut system_id: u64 = XR_NULL_SYSTEM_ID;
                let sys_res = pfn_get_system(instance, &sys_info, &mut system_id);
                if sys_res < 0 || system_id == XR_NULL_SYSTEM_ID {
                    return fail_instance(format!("no_hmd(err={sys_res})"));
                }

                // Discover supported primary view configuration (prefer PRIMARY_STEREO).
                let mut primary_view_config = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                if let Some(evc_ptr) =
                    get_xr_proc(gipa, instance, b"xrEnumerateViewConfigurations\0")
                {
                    let pfn_evc: PfnXrEnumerateViewConfigurations = core::mem::transmute(evc_ptr);
                    let mut vc_count: u32 = 0;
                    if pfn_evc(instance, system_id, 0, &mut vc_count, core::ptr::null_mut()) >= 0
                        && vc_count > 0
                        && vc_count <= 16
                    {
                        let mut vcs = vec![0i32; vc_count as usize];
                        let mut out_count: u32 = 0;
                        if pfn_evc(instance, system_id, vc_count, &mut out_count, vcs.as_mut_ptr())
                            >= 0
                            && out_count > 0
                        {
                            let slice = &vcs[..(out_count as usize).min(vcs.len())];
                            if !slice.contains(&XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO) {
                                primary_view_config = slice[0];
                            }
                        }
                    }
                }

                // Create headless session (next = NULL!).
                let sess_info = XrSessionCreateInfo {
                    ty: XR_TYPE_SESSION_CREATE_INFO,
                    next: core::ptr::null(),
                    create_flags: 0,
                    system_id,
                };
                let mut session: u64 = XR_NULL_HANDLE;
                let sess_res = pfn_create_session(instance, &sess_info, &mut session);
                if sess_res < 0 || session == XR_NULL_HANDLE {
                    return fail_instance(format!("create_sess_err={sess_res}"));
                }

                // Create LOCAL, optional STAGE, and VIEW reference spaces.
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
                    let _ = pfn_destroy_instance(instance);
                    return Err(format!("ref_space_local_err={local_res}"));
                }

                let stage_ci = XrReferenceSpaceCreateInfo {
                    ty: XR_TYPE_REFERENCE_SPACE_CREATE_INFO,
                    next: core::ptr::null(),
                    reference_space_type: XR_REFERENCE_SPACE_TYPE_STAGE,
                    pose_in_reference_space: XrPosef::IDENTITY,
                };
                let mut stage_space: u64 = XR_NULL_HANDLE;
                let stage_res = pfn_create_ref_space(session, &stage_ci, &mut stage_space);
                if stage_res < 0 {
                    stage_space = XR_NULL_HANDLE;
                }

                let view_ci = XrReferenceSpaceCreateInfo {
                    ty: XR_TYPE_REFERENCE_SPACE_CREATE_INFO,
                    next: core::ptr::null(),
                    reference_space_type: XR_REFERENCE_SPACE_TYPE_VIEW,
                    pose_in_reference_space: XrPosef::IDENTITY,
                };
                let mut view_space: u64 = XR_NULL_HANDLE;
                let view_res = pfn_create_ref_space(session, &view_ci, &mut view_space);
                if view_res < 0 || view_space == XR_NULL_HANDLE {
                    if stage_space != XR_NULL_HANDLE {
                        let _ = pfn_destroy_space(stage_space);
                    }
                    let _ = pfn_destroy_space(local_space);
                    let _ = pfn_destroy_session(session);
                    let _ = pfn_destroy_instance(instance);
                    return Err(format!("ref_space_view_err={view_res}"));
                }

                let mut qpf_hz: i64 = 0;
                let _ = (k.qpf)(&mut qpf_hz);
                if qpf_hz <= 0 {
                    qpf_hz = 10_000_000;
                }

                viper::log!(
                    "viper-vr[xr]: session init (qpc_time={}, view_cfg={}, stage={}, locate_views={})",
                    pfn_qpc_to_time.is_some(),
                    primary_view_config,
                    stage_space != XR_NULL_HANDLE,
                    pfn_locate_views.is_some()
                );

                let mut sess = Self {
                    runtime_name,
                    is_vdxr,
                    instance,
                    session,
                    local_space,
                    stage_space,
                    view_space,
                    primary_view_config,
                    session_state: XR_SESSION_STATE_IDLE,
                    session_begun: false,
                    last_begin_res: None,
                    last_begin_attempt_ms: 0,
                    last_poll_event_err: None,
                    last_locate_res: 0,
                    last_location_flags: 0,
                    last_stage_res: None,
                    last_stage_flags: 0,
                    last_views_res: None,
                    last_views_flags: 0,
                    last_time_src: "init",
                    last_qpc_conv_res: None,
                    qpc: k.qpc,
                    qpf_hz,
                    anchor_xr_time: None,
                    event_buf: Box::new(XrEventDataBuffer {
                        ty: XR_TYPE_EVENT_DATA_BUFFER,
                        next: core::ptr::null(),
                        varying: [0u8; 4000],
                    }),
                    pfn_destroy_instance,
                    pfn_destroy_session,
                    pfn_begin_session,
                    pfn_end_session,
                    pfn_destroy_space,
                    pfn_locate_space,
                    pfn_locate_views,
                    pfn_poll_event,
                    pfn_qpc_to_time,
                };

                // Drain initial READY event right away if already queued.
                let _ = sess.drain_events(0);
                Ok(sess)
            }
        }

        pub fn session_state(&self) -> i32 {
            self.session_state
        }

        pub fn diagnostic_summary(&self) -> String {
            let mut s = format!(
                "state={} begun={} t={} loc={} flags=0x{:x}",
                xr_session_state_name(self.session_state),
                if self.session_begun { 1 } else { 0 },
                self.last_time_src,
                self.last_locate_res,
                self.last_location_flags,
            );
            if let Some(br) = self.last_begin_res {
                if br < 0 {
                    s.push_str(&format!(" begin={br}"));
                }
            }
            if let Some(qr) = self.last_qpc_conv_res {
                if qr < 0 {
                    s.push_str(&format!(" qpc={qr}"));
                }
            }
            if let Some(pe) = self.last_poll_event_err {
                s.push_str(&format!(" ev={pe}"));
            }
            if let Some(sr) = self.last_stage_res {
                s.push_str(&format!(" stg={sr}/0x{:x}", self.last_stage_flags));
            }
            if let Some(vr) = self.last_views_res {
                s.push_str(&format!(" vw={vr}/0x{:x}", self.last_views_flags));
            }
            s
        }

        fn current_xr_time(&mut self) -> i64 {
            let mut qpc_now: i64 = 0;
            unsafe {
                let _ = (self.qpc)(&mut qpc_now);
            }
            if let Some(conv) = self.pfn_qpc_to_time {
                let mut xr_time: i64 = 0;
                let res = unsafe { conv(self.instance, &qpc_now, &mut xr_time) };
                self.last_qpc_conv_res = Some(res);
                if res >= 0 && xr_time > 0 {
                    self.last_time_src = "qpc";
                    return xr_time;
                }
            }
            if let Some((anchor_xr, anchor_qpc)) = self.anchor_xr_time {
                self.last_time_src = "anc";
                let delta_ticks = qpc_now.saturating_sub(anchor_qpc) as i128;
                let delta_ns = (delta_ticks * 1_000_000_000) / (self.qpf_hz as i128);
                let t = (anchor_xr as i128 + delta_ns).max(1);
                return t.min(i64::MAX as i128) as i64;
            }
            self.last_time_src = "raw";
            let ns = ((qpc_now.max(1) as i128) * 1_000_000_000) / (self.qpf_hz as i128);
            ns.clamp(1, i64::MAX as i128) as i64
        }

        unsafe fn try_begin_session(&mut self, now_ms: u64) {
            self.last_begin_attempt_ms = now_ms;
            let bi = XrSessionBeginInfo {
                ty: XR_TYPE_SESSION_BEGIN_INFO,
                next: core::ptr::null(),
                primary_view_configuration_type: self.primary_view_config,
            };
            let mut res = (self.pfn_begin_session)(self.session, &bi);
            if res < 0 && res != XR_ERROR_SESSION_RUNNING && self.primary_view_config != 0 {
                // Fallback for headless runtimes expecting primaryViewConfigurationType = 0.
                let bi_zero = XrSessionBeginInfo {
                    ty: XR_TYPE_SESSION_BEGIN_INFO,
                    next: core::ptr::null(),
                    primary_view_configuration_type: 0,
                };
                let res_zero = (self.pfn_begin_session)(self.session, &bi_zero);
                if res_zero >= 0 || res_zero == XR_ERROR_SESSION_RUNNING {
                    res = res_zero;
                    self.primary_view_config = 0;
                }
            }
            self.last_begin_res = Some(res);
            if res >= 0 || res == XR_ERROR_SESSION_RUNNING {
                self.session_begun = true;
                viper::log!(
                    "viper-vr[xr]: xrBeginSession ok (res={}, view_cfg={})",
                    res,
                    self.primary_view_config
                );
            } else {
                viper::log!(
                    "viper-vr[xr]: xrBeginSession failed (res={}, view_cfg={})",
                    res,
                    self.primary_view_config
                );
            }
        }

        /// Returns `false` if the session is exiting / lost.
        unsafe fn drain_events(&mut self, now_ms: u64) -> bool {
            for _ in 0..64 {
                self.event_buf.ty = XR_TYPE_EVENT_DATA_BUFFER;
                self.event_buf.next = core::ptr::null();
                let res = (self.pfn_poll_event)(self.instance, &mut *self.event_buf);
                if res == XR_EVENT_UNAVAILABLE {
                    self.last_poll_event_err = None;
                    break;
                }
                if res < 0 {
                    if self.last_poll_event_err != Some(res) {
                        viper::log!("viper-vr[xr]: xrPollEvent failed (res={})", res);
                        self.last_poll_event_err = Some(res);
                    }
                    break;
                }
                if res == XR_SUCCESS {
                    self.last_poll_event_err = None;
                    if self.event_buf.ty == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING {
                        viper::log!("viper-vr[xr]: XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING");
                        return false;
                    }
                    if self.event_buf.ty == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED {
                        let ev = &*(&*self.event_buf as *const XrEventDataBuffer
                            as *const XrEventDataSessionStateChanged);
                        let prev = self.session_state;
                        self.session_state = ev.state;
                        viper::log!(
                            "viper-vr[xr]: session state {} -> {} (time={})",
                            xr_session_state_name(prev),
                            xr_session_state_name(ev.state),
                            ev.time
                        );
                        if ev.time > 0 {
                            let mut qpc_now: i64 = 0;
                            let _ = (self.qpc)(&mut qpc_now);
                            self.anchor_xr_time = Some((ev.time, qpc_now));
                        }
                        match ev.state {
                            XR_SESSION_STATE_READY => {
                                if !self.session_begun {
                                    self.try_begin_session(now_ms);
                                }
                            }
                            XR_SESSION_STATE_SYNCHRONIZED
                            | XR_SESSION_STATE_VISIBLE
                            | XR_SESSION_STATE_FOCUSED => {
                                self.session_begun = true;
                            }
                            XR_SESSION_STATE_STOPPING => {
                                if self.session_begun {
                                    let _ = (self.pfn_end_session)(self.session);
                                    self.session_begun = false;
                                }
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

        unsafe fn locate_space_pose(
            &self,
            base_space: u64,
            xr_time: i64,
        ) -> (i32, u64, XrPoseQuality, Option<RawPose>, XrQuaternionf) {
            let mut loc = XrSpaceLocation {
                ty: XR_TYPE_SPACE_LOCATION,
                next: core::ptr::null_mut(),
                location_flags: 0,
                pose: XrPosef::IDENTITY,
            };
            let res = (self.pfn_locate_space)(self.view_space, base_space, xr_time, &mut loc);
            if res < 0 {
                return (
                    res,
                    loc.location_flags,
                    XrPoseQuality::Invalid,
                    None,
                    loc.pose.orientation,
                );
            }
            let (quality, pose) = evaluate_xr_pose(loc.pose, loc.location_flags);
            (res, loc.location_flags, quality, pose, loc.pose.orientation)
        }

        unsafe fn locate_views_pose(
            &self,
            pfn_locate_views: PfnXrLocateViews,
            base_space: u64,
            xr_time: i64,
        ) -> (i32, u64, XrPoseQuality, Option<RawPose>, XrQuaternionf) {
            let view_cfg = if self.primary_view_config != 0 {
                self.primary_view_config
            } else {
                XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO
            };
            let info = XrViewLocateInfo {
                ty: XR_TYPE_VIEW_LOCATE_INFO,
                next: core::ptr::null(),
                view_configuration_type: view_cfg,
                display_time: xr_time,
                space: base_space,
            };
            let mut state = XrViewState {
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
            let mut count: u32 = 0;
            let res = pfn_locate_views(
                self.session,
                &info,
                &mut state,
                views.len() as u32,
                &mut count,
                views.as_mut_ptr(),
            );
            if res < 0 || count == 0 {
                return (
                    res,
                    state.view_state_flags,
                    XrPoseQuality::Invalid,
                    None,
                    XrQuaternionf::IDENTITY,
                );
            }
            let n = (count as usize).min(views.len());
            let mut poses = [XrPosef::IDENTITY; 2];
            for i in 0..n {
                poses[i] = views[i].pose;
            }
            let Some(center) = center_eye_pose(&poses[..n]) else {
                return (
                    res,
                    state.view_state_flags,
                    XrPoseQuality::Invalid,
                    None,
                    XrQuaternionf::IDENTITY,
                );
            };
            let (quality, pose) = evaluate_xr_pose(center, state.view_state_flags);
            (
                res,
                state.view_state_flags,
                quality,
                pose,
                center.orientation,
            )
        }

        pub fn poll_pose(&mut self, now_ms: u64) -> PollOutcome {
            unsafe {
                if !self.drain_events(now_ms) {
                    return PollOutcome::Lost;
                }
                // Retry xrBeginSession if we're in READY and the first attempt failed.
                if !self.session_begun
                    && self.session_state == XR_SESSION_STATE_READY
                    && now_ms.saturating_sub(self.last_begin_attempt_ms) >= 500
                {
                    self.try_begin_session(now_ms);
                }
                // Do not locate while stopping/exiting.
                if matches!(
                    self.session_state,
                    XR_SESSION_STATE_STOPPING
                        | XR_SESSION_STATE_LOSS_PENDING
                        | XR_SESSION_STATE_EXITING
                ) {
                    return PollOutcome::Waiting;
                }

                let xr_time = self.current_xr_time();

                let mut best_live: Option<(RawPose, &'static str, u64, XrQuaternionf)> = None;
                let mut best_untracked: Option<(&'static str, u64, XrQuaternionf)> = None;

                // 1. Primary path: xrLocateSpace(VIEW in LOCAL).
                let (loc_res, loc_flags, loc_q, loc_pose, loc_quat) =
                    self.locate_space_pose(self.local_space, xr_time);
                self.last_locate_res = loc_res;
                self.last_location_flags = loc_flags;
                match (loc_q, loc_pose) {
                    (XrPoseQuality::Tracked, Some(pose)) => {
                        self.last_stage_res = None;
                        self.last_views_res = None;
                        return PollOutcome::Pose {
                            pose,
                            source: "local",
                            flags: loc_flags,
                            tracked: true,
                            raw_quat: loc_quat,
                        };
                    }
                    (XrPoseQuality::ValidUntrackedLive, Some(pose)) => {
                        best_live = Some((pose, "local", loc_flags, loc_quat));
                    }
                    (XrPoseQuality::ValidUntrackedIdentity, _) => {
                        best_untracked = Some(("local", loc_flags, loc_quat));
                    }
                    _ => {}
                }

                // 2. Fallback: xrLocateSpace(VIEW in STAGE) if STAGE space exists.
                if self.stage_space != XR_NULL_HANDLE {
                    let (stg_res, stg_flags, stg_q, stg_pose, stg_quat) =
                        self.locate_space_pose(self.stage_space, xr_time);
                    self.last_stage_res = Some(stg_res);
                    self.last_stage_flags = stg_flags;
                    match (stg_q, stg_pose) {
                        (XrPoseQuality::Tracked, Some(pose)) => {
                            self.last_views_res = None;
                            return PollOutcome::Pose {
                                pose,
                                source: "stage",
                                flags: stg_flags,
                                tracked: true,
                                raw_quat: stg_quat,
                            };
                        }
                        (XrPoseQuality::ValidUntrackedLive, Some(pose)) if best_live.is_none() => {
                            best_live = Some((pose, "stage", stg_flags, stg_quat));
                        }
                        (XrPoseQuality::ValidUntrackedIdentity, _) if best_untracked.is_none() => {
                            best_untracked = Some(("stage", stg_flags, stg_quat));
                        }
                        _ => {}
                    }
                }

                // 3. Fallback: xrLocateViews in LOCAL (and STAGE if available) once session has begun.
                if self.session_begun {
                    if let Some(pfn_lv) = self.pfn_locate_views {
                        let (vw_res, vw_flags, vw_q, vw_pose, vw_quat) =
                            self.locate_views_pose(pfn_lv, self.local_space, xr_time);
                        self.last_views_res = Some(vw_res);
                        self.last_views_flags = vw_flags;
                        match (vw_q, vw_pose) {
                            (XrPoseQuality::Tracked, Some(pose)) => {
                                return PollOutcome::Pose {
                                    pose,
                                    source: "views-local",
                                    flags: vw_flags,
                                    tracked: true,
                                    raw_quat: vw_quat,
                                };
                            }
                            (XrPoseQuality::ValidUntrackedLive, Some(pose))
                                if best_live.is_none() =>
                            {
                                best_live = Some((pose, "views-local", vw_flags, vw_quat));
                            }
                            (XrPoseQuality::ValidUntrackedIdentity, _)
                                if best_untracked.is_none() =>
                            {
                                best_untracked = Some(("views-local", vw_flags, vw_quat));
                            }
                            _ => {}
                        }

                        if self.stage_space != XR_NULL_HANDLE {
                            let (_vs_res, vs_flags, vs_q, vs_pose, vs_quat) =
                                self.locate_views_pose(pfn_lv, self.stage_space, xr_time);
                            match (vs_q, vs_pose) {
                                (XrPoseQuality::Tracked, Some(pose)) => {
                                    return PollOutcome::Pose {
                                        pose,
                                        source: "views-stage",
                                        flags: vs_flags,
                                        tracked: true,
                                        raw_quat: vs_quat,
                                    };
                                }
                                (XrPoseQuality::ValidUntrackedLive, Some(pose))
                                    if best_live.is_none() =>
                                {
                                    best_live = Some((pose, "views-stage", vs_flags, vs_quat));
                                }
                                (XrPoseQuality::ValidUntrackedIdentity, _)
                                    if best_untracked.is_none() =>
                                {
                                    best_untracked = Some(("views-stage", vs_flags, vs_quat));
                                }
                                _ => {}
                            }
                        }
                    }
                }

                if let Some((pose, source, flags, raw_quat)) = best_live {
                    return PollOutcome::Pose {
                        pose,
                        source,
                        flags,
                        tracked: false,
                        raw_quat,
                    };
                }
                if let Some((source, flags, raw_quat)) = best_untracked {
                    return PollOutcome::Untracked {
                        source,
                        flags,
                        raw_quat,
                    };
                }

                PollOutcome::Waiting
            }
        }

        pub fn close(&mut self) {
            unsafe {
                if self.view_space != XR_NULL_HANDLE {
                    let _ = (self.pfn_destroy_space)(self.view_space);
                    self.view_space = XR_NULL_HANDLE;
                }
                if self.stage_space != XR_NULL_HANDLE {
                    let _ = (self.pfn_destroy_space)(self.stage_space);
                    self.stage_space = XR_NULL_HANDLE;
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
    }
}
