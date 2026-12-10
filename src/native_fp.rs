//! Direct GTA VI Native First-Person View & Per-Frame FOV Override (`viper_vr` v0.3.5).
//!
//! Replaces simulated keyboard taps (`SendInput`) with direct access to GTA VI `1.0.2.1`'s
//! native `camViewModeDirector` (`RVA 0x0504_7900`) and installs a verified 5-byte `CallSite`
//! hook on `camManager::Update`'s viewport frame propagation (`RVA 0x00A8_1B24 -> 0x04A2_47E0`)
//! to apply a flicker-free, 60–90 Hz adjustable Native First-Person FOV (`85°–125°`, default
//! `108°`) without altering any D3D12 / OpenXR / AER rendering code in `vr_d3d12.rs`.

#![allow(dead_code)]

use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

// --- Constants & Bounds ----------------------------------------------------------------------------

/// Default VR Native First-Person vertical FOV (degrees) — tuned for VR headsets (105°–110°).
pub const DEFAULT_NATIVE_FP_FOV: f32 = 108.0;
pub const MIN_NATIVE_FP_FOV: f32 = 85.0;
pub const MAX_NATIVE_FP_FOV: f32 = 125.0;
pub const NATIVE_FP_FOV_PRESETS: &[f32] = &[
    85.0, 90.0, 95.0, 100.0, 105.0, 108.0, 110.0, 115.0, 120.0, 125.0,
];

/// GTA VI Scarlett `1.0.2.1` RVA for the `camViewModeDirector` getter thunk:
/// `jmp 0x05073C40` (`E9 3B C3 02 00`).
const CAM_VIEW_MODE_DIRECTOR_GET_RVA: usize = 0x0504_7900;
const CAM_VIEW_MODE_DIRECTOR_SIG: [u8; 5] = [0xE9, 0x3B, 0xC3, 0x02, 0x00];

/// Offsets inside `camViewModeDirector`:
/// - `+0x98`: `u32` current view mode (`2` = Native First-Person, `0` = Third-Person)
/// - `+0x9C`: `u32` previous view mode
/// - `+0xA0`: `u32` target/pending view mode
/// - `+0xD4`: `u8`  native first-person active/request flag (`1` = ON, `0` = OFF)
const OFF_VIEW_MODE_CURRENT: usize = 0x98;
const OFF_VIEW_MODE_PREV: usize = 0x9C;
const OFF_VIEW_MODE_TARGET: usize = 0xA0;
const OFF_FP_TOGGLE: usize = 0xD4;

const VIEW_MODE_THIRD_PERSON: u32 = 0;
const VIEW_MODE_FIRST_PERSON: u32 = 2;

/// GTA VI Scarlett `1.0.2.1` RVA for `camManager::Update`'s call to
/// `propagate_frame_to_viewport(frame: *mut CamFrame, viewport: *mut u8, mgr: *mut u8)`.
/// Stock 5 bytes: `E8 B7 2C FA 03` (`call 0x04A2_47E0`).
const CALL_PROPAGATE_VIEWPORT_RVA: u32 = 0x00A8_1B24;
const PROPAGATE_VIEWPORT_FN_RVA: u32 = 0x04A2_47E0;
const CALL_PROPAGATE_VIEWPORT_ORIG_BYTES: [u8; 5] = [0xE8, 0xB7, 0x2C, 0xFA, 0x03];

/// Offset of `m_Fov: f32` inside `camFrame` (`GET_FINAL_RENDERED_CAM_FOV` reads
/// `finalRenderedCamFrame + 0x50`).
const CAM_FRAME_FOV_OFF: usize = 0x50;

/// Offset of the camera position (`x, y, z: f32`, then a packed precision word) inside `camFrame`.
/// The rows before it are right (`+0x00`), forward (`+0x10`) and up (`+0x20`); the game's frame
/// validity check (`0x14A248B0`) reads the position from `frame[3]`.
const CAM_FRAME_POS_OFF: usize = 0x30;

/// Open-seat head anchor: the native first-person camera is raised only by the part of the
/// head-to-camera gap above this dead zone (metres), so seats where the game already puts the
/// camera at eye level (closed cars) are left alone.
pub const OPEN_SEAT_DEADZONE_M: f32 = 0.08;
/// Largest lift ever applied (metres): a camera this far below the eyes is not a seat camera.
pub const OPEN_SEAT_MAX_LIFT_M: f32 = 0.70;
/// The game camera must be this close to the eyes horizontally (metres) to count as a
/// first-person seat camera (third-person and cinematic cameras sit metres away).
pub const OPEN_SEAT_MAX_HORIZONTAL_M: f32 = 2.0;
/// Per-tick smoothing factor for the lift (0..1), so mounting and dismounting don't pop.
pub const OPEN_SEAT_LIFT_SMOOTH: f32 = 0.2;
/// User eye-height trim presets (metres) for the open-seat head anchor.
pub const OPEN_SEAT_TRIM_PRESETS: &[f32] = &[-0.10, -0.05, 0.0, 0.05, 0.10];

/// Game FOVs below this (degrees) are scope / zoom views and are not overridden.
const SCOPE_FOV_PASSTHROUGH_BELOW: f32 = 30.0;

/// GTA VI Scarlett `1.0.2.1` RVA for `finalRenderedCamFrame.m_Fov` (`0x0A02_CF40 + 0x50`),
/// read by `GET_FINAL_RENDERED_CAM_FOV`.
const FINAL_RENDERED_CAM_FOV_RVA: usize = 0x0A02_CF90;

/// Valid user-space pointer bounds on Windows x64.
const USER_PTR_MIN: usize = 0x0001_0001;
const USER_PTR_MAX: usize = 0x7FFF_FFFE_FFFF;

// --- Pure Logic & State Machine (Host-Testable) ----------------------------------------------------

/// Clamps a Native First-Person FOV value to `[85.0, 125.0]`, falling back to `108.0` if non-finite.
pub fn clamp_native_fp_fov(fov: f32) -> f32 {
    if fov.is_finite() {
        fov.clamp(MIN_NATIVE_FP_FOV, MAX_NATIVE_FP_FOV)
    } else {
        DEFAULT_NATIVE_FP_FOV
    }
}

/// Computes whether the per-frame Native First-Person FOV override should be active and the
/// sanitized FOV value to apply.
pub fn compute_fov_override(
    vr_enabled: bool,
    is_native_fp_mode: bool,
    is_fp_active: bool,
    paused: bool,
    fov_deg: f32,
) -> (bool, f32) {
    let clamped = clamp_native_fp_fov(fov_deg);
    let active = vr_enabled && is_native_fp_mode && is_fp_active && !paused;
    (active, clamped)
}

/// How far (metres) to raise the game's first-person camera so it sits at the rider's eyes.
///
/// `cam` is the camera position the game produced (before any lift) and `eye` the player's eye
/// position (head bone + eye offset), both in world space (`z` up). Returns `0.0` when the
/// camera is not a first-person seat camera (too far away horizontally), already at or above eye
/// level, or when either input is not finite. `trim` is the user's eye-height adjustment and is
/// only added once the anchor is engaged.
pub fn open_seat_lift_target(cam: [f32; 3], eye: [f32; 3], trim: f32) -> f32 {
    if !cam.iter().chain(eye.iter()).all(|v| v.is_finite()) {
        return 0.0;
    }
    let dx = eye[0] - cam[0];
    let dy = eye[1] - cam[1];
    if dx * dx + dy * dy > OPEN_SEAT_MAX_HORIZONTAL_M * OPEN_SEAT_MAX_HORIZONTAL_M {
        return 0.0;
    }
    let gap = eye[2] - cam[2];
    if gap > OPEN_SEAT_MAX_LIFT_M + OPEN_SEAT_DEADZONE_M + 0.3 {
        // Far below the eyes: not a seat camera (e.g. the camera is under the vehicle).
        return 0.0;
    }
    let lift = gap - OPEN_SEAT_DEADZONE_M;
    if lift <= 0.0 {
        return 0.0;
    }
    let trim = if trim.is_finite() { trim.clamp(-0.2, 0.2) } else { 0.0 };
    (lift + trim).clamp(0.0, OPEN_SEAT_MAX_LIFT_M)
}

/// One smoothing step of the open-seat lift toward `target` (both in metres).
pub fn smooth_lift(prev: f32, target: f32) -> f32 {
    let prev = if prev.is_finite() { prev } else { 0.0 };
    let target = if target.is_finite() { target.clamp(0.0, OPEN_SEAT_MAX_LIFT_M) } else { 0.0 };
    let next = prev + (target - prev) * OPEN_SEAT_LIFT_SMOOTH;
    if (next - target).abs() < 0.002 {
        target
    } else {
        next
    }
}

/// Pure-Rust controller for GTA VI's direct Native First-Person camera toggle.
///
/// Tracks whether *this mod* switched GTA VI from third-person into native first-person so that
/// turning VR off or unloading restores third-person cleanly, while leaving players who entered
/// native first-person manually beforehand untouched.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeFpController {
    /// True if we already auto-switched during the current VR session.
    auto_applied: bool,
    /// True if we switched GTA VI from third-person into Native FP (so we should restore on exit).
    switched_from_third_person: bool,
}

impl NativeFpController {
    /// Evaluates auto-enabling Native First-Person when VR is active in `NativeFirstPerson` mode.
    ///
    /// Returns `true` if the caller should invoke `set_native_fp(true)` now.
    pub fn step_auto_enable(&mut self, is_currently_fp: bool) -> bool {
        if is_currently_fp {
            self.auto_applied = true;
            return false;
        }
        if self.auto_applied {
            // Respect the player if they manually switched back to third-person after we enabled FP.
            return false;
        }
        self.auto_applied = true;
        self.switched_from_third_person = true;
        true
    }

    /// Evaluates a manual "Switch to Native First-Person Now" request.
    ///
    /// Returns `true` if the caller should invoke `set_native_fp(true)` now (`false` if already FP).
    pub fn trigger_manual_enable(&mut self, is_currently_fp: bool) -> bool {
        self.auto_applied = true;
        if is_currently_fp {
            return false;
        }
        self.switched_from_third_person = true;
        true
    }

    /// Returns `true` if we were the ones who switched into Native FP and the game is still in FP,
    /// meaning the caller should call `set_native_fp(false)` to restore third-person on VR off / unload.
    pub fn take_restore_needed(&mut self, is_currently_fp: bool) -> bool {
        let need = self.switched_from_third_person && is_currently_fp;
        self.reset();
        need
    }

    /// Allows the auto switch to fire once more (after a cutscene or respawn reset the view),
    /// keeping the memory of whether we switched the player out of third-person.
    pub fn rearm(&mut self) {
        self.auto_applied = false;
    }

    /// Resets session tracking (e.g. when VR is toggled on or Auto Native FP is re-enabled).
    pub fn reset(&mut self) {
        self.auto_applied = false;
        self.switched_from_third_person = false;
    }

    /// Whether we currently remember having switched the player from third-person.
    pub fn switched_from_third_person(&self) -> bool {
        self.switched_from_third_person
    }
}

// --- Shared Atomic State for Per-Frame FOV Hook ----------------------------------------------------

static FOV_OVERRIDE_ACTIVE: AtomicBool = AtomicBool::new(false);
static FOV_OVERRIDE_BITS: AtomicU32 = AtomicU32::new(DEFAULT_NATIVE_FP_FOV.to_bits());
static ORIG_PROPAGATE_FN: AtomicUsize = AtomicUsize::new(0);
static FOV_HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);
static FOV_HOOK_FAILED: AtomicBool = AtomicBool::new(false);
static PATCHED_CALL_BYTES: AtomicU64 = AtomicU64::new(0);

/// Open-seat head anchor: lift (metres, `f32` bits) added to the camera frame's `z` while active.
static HEAD_LIFT_ACTIVE: AtomicBool = AtomicBool::new(false);
static HEAD_LIFT_BITS: AtomicU32 = AtomicU32::new(0);
/// The camera position and FOV the game produced in the latest frame (before our lift), published
/// by the hook for the VR tick. `FRAME_SEQ` counts hook calls (0 = never ran).
static FRAME_POS_BITS: [AtomicU32; 3] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
static FRAME_FOV_BITS: AtomicU32 = AtomicU32::new(0);
static FRAME_SEQ: AtomicU32 = AtomicU32::new(0);

/// The camera position the game produced in the latest frame (before the open-seat lift) and the
/// hook call counter, or `None` if the hook never ran.
pub fn last_frame_camera() -> Option<([f32; 3], u32)> {
    let seq = FRAME_SEQ.load(Ordering::Acquire);
    if seq == 0 {
        return None;
    }
    let p = [
        f32::from_bits(FRAME_POS_BITS[0].load(Ordering::Relaxed)),
        f32::from_bits(FRAME_POS_BITS[1].load(Ordering::Relaxed)),
        f32::from_bits(FRAME_POS_BITS[2].load(Ordering::Relaxed)),
    ];
    Some((p, seq))
}

/// The vertical FOV (degrees) the latest frame was rendered with (after our override), or `None`.
pub fn last_frame_fov_deg() -> Option<f32> {
    if FRAME_SEQ.load(Ordering::Acquire) == 0 {
        return None;
    }
    let f = f32::from_bits(FRAME_FOV_BITS.load(Ordering::Relaxed));
    (f.is_finite() && f > 1.0 && f < 179.0).then_some(f)
}

// --- Windows x64 Runtime Implementation ------------------------------------------------------------

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod imp {
    use super::*;
    use alloc::format;
    use core::ffi::c_void;
    use viper_rt::hooks::{self, CallSite, HookStatus};

    type GetViewModeDirectorFn = unsafe extern "C" fn() -> *mut u8;
    type PropagateViewportFn = unsafe extern "C" fn(*mut u8, *mut u8, *mut u8);

    fn is_valid_user_ptr(p: *mut u8) -> bool {
        let addr = p as usize;
        (USER_PTR_MIN..=USER_PTR_MAX).contains(&addr)
    }

    /// Resolves GTA VI's `camViewModeDirector` singleton via the verified `0x0504_7900` thunk.
    fn find_view_mode_director() -> Option<*mut u8> {
        let base = hooks::game_base();
        if base == 0 {
            return None;
        }
        let thunk_addr = base.checked_add(CAM_VIEW_MODE_DIRECTOR_GET_RVA)?;
        // SAFETY: `base` is the mapped GTA VI image; verify the exact 5-byte thunk prologue
        // before calling so a mismatched game build can never crash.
        let sig = unsafe { core::slice::from_raw_parts(thunk_addr as *const u8, 5) };
        if sig != CAM_VIEW_MODE_DIRECTOR_SIG {
            return None;
        }
        let func: GetViewModeDirectorFn = unsafe { core::mem::transmute(thunk_addr) };
        let ptr = unsafe { func() };
        is_valid_user_ptr(ptr).then_some(ptr)
    }

    pub fn is_native_fp_available() -> bool {
        find_view_mode_director().is_some()
    }

    pub fn is_native_fp_active() -> Option<bool> {
        let dir = find_view_mode_director()?;
        // SAFETY: `dir` was returned by GTA VI's own `camViewModeDirector` getter and validated.
        unsafe {
            let mode = core::ptr::read_volatile(dir.add(OFF_VIEW_MODE_CURRENT) as *const u32);
            let toggle = core::ptr::read_volatile(dir.add(OFF_FP_TOGGLE));
            Some(mode == VIEW_MODE_FIRST_PERSON || toggle != 0)
        }
    }

    pub fn set_native_fp(enable: bool) -> bool {
        let Some(dir) = find_view_mode_director() else {
            return false;
        };
        // SAFETY: `dir` is GTA VI's verified `camViewModeDirector` singleton.
        unsafe {
            if enable {
                core::ptr::write_volatile(dir.add(OFF_FP_TOGGLE), 1);
            } else {
                core::ptr::write_volatile(dir.add(OFF_FP_TOGGLE), 0);
                core::ptr::write_volatile(
                    dir.add(OFF_VIEW_MODE_TARGET) as *mut u32,
                    VIEW_MODE_THIRD_PERSON,
                );
                core::ptr::write_volatile(
                    dir.add(OFF_VIEW_MODE_CURRENT) as *mut u32,
                    VIEW_MODE_THIRD_PERSON,
                );
                core::ptr::write_volatile(
                    dir.add(OFF_VIEW_MODE_PREV) as *mut u32,
                    VIEW_MODE_FIRST_PERSON,
                );
            }
        }
        true
    }

    unsafe extern "C" fn hook_propagate_viewport(frame: *mut u8, viewport: *mut u8, mgr: *mut u8) {
        if !frame.is_null() {
            // Publish the camera position the game produced, then raise it for the open-seat
            // head anchor (vertical only, so the packed precision word stays valid).
            let pos = frame.add(CAM_FRAME_POS_OFF) as *mut f32;
            let p = [
                core::ptr::read_volatile(pos),
                core::ptr::read_volatile(pos.add(1)),
                core::ptr::read_volatile(pos.add(2)),
            ];
            if p.iter().all(|v| v.is_finite()) {
                for (slot, v) in FRAME_POS_BITS.iter().zip(p) {
                    slot.store(v.to_bits(), Ordering::Relaxed);
                }
                if HEAD_LIFT_ACTIVE.load(Ordering::Relaxed) {
                    let lift = f32::from_bits(HEAD_LIFT_BITS.load(Ordering::Relaxed));
                    if lift.is_finite() && lift > 0.0 && lift <= OPEN_SEAT_MAX_LIFT_M {
                        core::ptr::write_volatile(pos.add(2), p[2] + lift);
                    }
                }
            }
        }
        if FOV_OVERRIDE_ACTIVE.load(Ordering::Relaxed) && !frame.is_null() {
            let fov = f32::from_bits(FOV_OVERRIDE_BITS.load(Ordering::Relaxed));
            let game_fov = core::ptr::read_volatile(frame.add(CAM_FRAME_FOV_OFF) as *const f32);
            // Leave narrow zoom FOVs (sniper scopes, phone camera zoom) to the game.
            if fov.is_finite()
                && (MIN_NATIVE_FP_FOV..=MAX_NATIVE_FP_FOV).contains(&fov)
                && game_fov.is_finite()
                && game_fov >= SCOPE_FOV_PASSTHROUGH_BELOW
            {
                core::ptr::write_volatile(frame.add(CAM_FRAME_FOV_OFF) as *mut f32, fov);
                let base = hooks::game_base();
                if base != 0 {
                    core::ptr::write_volatile(
                        (base + FINAL_RENDERED_CAM_FOV_RVA) as *mut f32,
                        fov,
                    );
                }
            }
        }
        if !frame.is_null() {
            let f = core::ptr::read_volatile(frame.add(CAM_FRAME_FOV_OFF) as *const f32);
            FRAME_FOV_BITS.store(f.to_bits(), Ordering::Relaxed);
            let seq = FRAME_SEQ.load(Ordering::Relaxed).wrapping_add(1).max(1);
            FRAME_SEQ.store(seq, Ordering::Release);
        }
        let orig = ORIG_PROPAGATE_FN.load(Ordering::Acquire);
        if orig != 0 {
            let f: PropagateViewportFn = core::mem::transmute(orig);
            f(frame, viewport, mgr);
        }
    }

    pub fn install_fov_hook() -> Result<bool, String> {
        if FOV_HOOK_INSTALLED.load(Ordering::Acquire) {
            return Ok(true);
        }
        if FOV_HOOK_FAILED.load(Ordering::Acquire) {
            return Ok(false);
        }
        let base = hooks::game_base();
        if base == 0 {
            return Err(String::from("game image base unavailable"));
        }
        let size = hooks::game_size();
        ORIG_PROPAGATE_FN.store(base + PROPAGATE_VIEWPORT_FN_RVA as usize, Ordering::Release);

        let site = CallSite {
            call_rva: CALL_PROPAGATE_VIEWPORT_RVA,
            original_rva: PROPAGATE_VIEWPORT_FN_RVA,
            replacement: hook_propagate_viewport as *const c_void,
        };
        match unsafe { hooks::redirect_with_tail_jumps(base, size, &[site], &[]) } {
            Ok(HookStatus::Installed) => {
                // Record the exact 5 patched bytes so `uninstall_fov_hook` can cleanly restore
                // stock bytes on `on_unload` / hot reload.
                let site_ptr = (base + CALL_PROPAGATE_VIEWPORT_RVA as usize) as *const u8;
                let mut patched = [0u8; 8];
                unsafe {
                    core::ptr::copy_nonoverlapping(site_ptr, patched.as_mut_ptr(), 5);
                }
                patched[7] = 1; // sentinel indicating we own the patch
                PATCHED_CALL_BYTES.store(u64::from_le_bytes(patched), Ordering::Release);
                FOV_HOOK_INSTALLED.store(true, Ordering::Release);
                Ok(true)
            }
            Ok(HookStatus::AlreadyPatched) => {
                // Already redirected (e.g. another mod); do not overwrite or restore it on unload.
                FOV_HOOK_FAILED.store(true, Ordering::Release);
                Err(format!(
                    "viewport FOV call site {CALL_PROPAGATE_VIEWPORT_RVA:#x} already patched"
                ))
            }
            Err(e) => {
                FOV_HOOK_FAILED.store(true, Ordering::Release);
                Err(e)
            }
        }
    }

    pub fn set_fov_override(active: bool, fov_deg: f32) -> Option<String> {
        let clamped = clamp_native_fp_fov(fov_deg);
        FOV_OVERRIDE_BITS.store(clamped.to_bits(), Ordering::Relaxed);
        if active {
            if !FOV_HOOK_INSTALLED.load(Ordering::Acquire)
                && !FOV_HOOK_FAILED.load(Ordering::Acquire)
            {
                if let Err(e) = install_fov_hook() {
                    FOV_OVERRIDE_ACTIVE.store(false, Ordering::Release);
                    return Some(e);
                }
            }
            FOV_OVERRIDE_ACTIVE.store(
                FOV_HOOK_INSTALLED.load(Ordering::Acquire),
                Ordering::Release,
            );
        } else {
            FOV_OVERRIDE_ACTIVE.store(false, Ordering::Release);
        }
        None
    }

    /// Sets the open-seat head anchor lift (metres). Installs the viewport hook if needed.
    pub fn set_head_lift(active: bool, lift_m: f32) -> Option<String> {
        let lift = if lift_m.is_finite() { lift_m.clamp(0.0, OPEN_SEAT_MAX_LIFT_M) } else { 0.0 };
        HEAD_LIFT_BITS.store(lift.to_bits(), Ordering::Relaxed);
        if !active || lift <= 0.0 {
            HEAD_LIFT_ACTIVE.store(false, Ordering::Release);
            return None;
        }
        if !FOV_HOOK_INSTALLED.load(Ordering::Acquire) && !FOV_HOOK_FAILED.load(Ordering::Acquire) {
            if let Err(e) = install_fov_hook() {
                HEAD_LIFT_ACTIVE.store(false, Ordering::Release);
                return Some(e);
            }
        }
        HEAD_LIFT_ACTIVE.store(FOV_HOOK_INSTALLED.load(Ordering::Acquire), Ordering::Release);
        None
    }

    pub fn uninstall_fov_hook() {
        FOV_OVERRIDE_ACTIVE.store(false, Ordering::Release);
        HEAD_LIFT_ACTIVE.store(false, Ordering::Release);
        if !FOV_HOOK_INSTALLED.swap(false, Ordering::AcqRel) {
            return;
        }
        let packed = PATCHED_CALL_BYTES.swap(0, Ordering::AcqRel).to_le_bytes();
        if packed[7] != 1 {
            return;
        }
        let base = hooks::game_base();
        if base == 0 {
            return;
        }
        let size = hooks::game_size();
        let _ = unsafe {
            hooks::patch_bytes(
                base,
                size,
                CALL_PROPAGATE_VIEWPORT_RVA,
                &CALL_PROPAGATE_VIEWPORT_ORIG_BYTES,
                &packed[..5],
                false,
            )
        };
    }

    pub fn is_fov_hook_active() -> bool {
        FOV_HOOK_INSTALLED.load(Ordering::Relaxed) && FOV_OVERRIDE_ACTIVE.load(Ordering::Relaxed)
    }
}

// --- Non-Windows Host Stubs (for `cargo test` on macOS/Linux) --------------------------------------

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
mod imp {
    use super::*;

    pub fn is_native_fp_available() -> bool {
        false
    }

    pub fn is_native_fp_active() -> Option<bool> {
        None
    }

    pub fn set_native_fp(_enable: bool) -> bool {
        false
    }

    pub fn install_fov_hook() -> Result<bool, String> {
        Ok(false)
    }

    pub fn set_fov_override(active: bool, fov_deg: f32) -> Option<String> {
        let clamped = clamp_native_fp_fov(fov_deg);
        FOV_OVERRIDE_BITS.store(clamped.to_bits(), Ordering::Relaxed);
        FOV_OVERRIDE_ACTIVE.store(active, Ordering::Release);
        None
    }

    pub fn set_head_lift(active: bool, lift_m: f32) -> Option<String> {
        HEAD_LIFT_BITS.store(lift_m.to_bits(), Ordering::Relaxed);
        HEAD_LIFT_ACTIVE.store(active && lift_m > 0.0, Ordering::Release);
        None
    }

    pub fn uninstall_fov_hook() {
        FOV_OVERRIDE_ACTIVE.store(false, Ordering::Release);
        HEAD_LIFT_ACTIVE.store(false, Ordering::Release);
    }

    pub fn is_fov_hook_active() -> bool {
        FOV_OVERRIDE_ACTIVE.load(Ordering::Relaxed)
    }
}

pub use imp::{is_native_fp_active, set_fov_override, set_head_lift, set_native_fp, uninstall_fov_hook};
