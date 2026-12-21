//! Motion controllers for add-on mods (opt-in).
//!
//! VIper VR owns the only OpenXR session in the game. An add-on that wants the hand controllers
//! (VIper VR Motion Controls) calls this mod's `motion.attach` export once. From then on, and only
//! while the add-on keeps asking ([`ControllerBlock::requested_ms`] is its heartbeat), the Present
//! thread creates one OpenXR action set for the controllers on the existing session, syncs it each
//! frame and writes the result into a [`ControllerBlock`] the add-on reads. Nobody else touches the
//! session, so there is never a second one, and without the add-on none of this runs: no action set
//! is created and VIper VR behaves exactly as before.
//!
//! The block is the whole ABI between the two mods. It is allocated once from the game heap and
//! never freed, so its address stays valid even if either mod is reloaded. Layout changes bump
//! [`BLOCK_ABI`]; the reader refuses a block whose magic, ABI or size it doesn't know.
//!
//! Poses are in VIper VR's LOCAL reference space (metres; +x right, +y up, -z forward), the same
//! space and display time as the head pose written next to them, so the reader can take the hands
//! relative to the head.

use core::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicUsize, Ordering};

pub const BLOCK_MAGIC: u64 = u64::from_le_bytes(*b"VVRCTL01");
pub const BLOCK_ABI: u32 = 1;

/// `valid` bits.
pub const V_HEAD: u32 = 1 << 0;
pub const V_LEFT_GRIP: u32 = 1 << 1;
pub const V_LEFT_AIM: u32 = 1 << 2;
pub const V_RIGHT_GRIP: u32 = 1 << 3;
pub const V_RIGHT_AIM: u32 = 1 << 4;
/// The runtime reports the left / right controller's inputs as active.
pub const V_LEFT_ACTIVE: u32 = 1 << 5;
pub const V_RIGHT_ACTIVE: u32 = 1 << 6;
/// The session has input focus (`xrSyncActions` returned `XR_SUCCESS`).
pub const V_FOCUSED: u32 = 1 << 7;

/// `buttons` bits.
pub const B_A: u32 = 1 << 0;
pub const B_B: u32 = 1 << 1;
pub const B_X: u32 = 1 << 2;
pub const B_Y: u32 = 1 << 3;
pub const B_MENU: u32 = 1 << 4;
pub const B_LEFT_STICK: u32 = 1 << 5;
pub const B_RIGHT_STICK: u32 = 1 << 6;

/// `axes` order.
pub const AX_LEFT_X: usize = 0;
pub const AX_LEFT_Y: usize = 1;
pub const AX_RIGHT_X: usize = 2;
pub const AX_RIGHT_Y: usize = 3;
pub const AX_LEFT_TRIGGER: usize = 4;
pub const AX_LEFT_GRIP: usize = 5;
pub const AX_RIGHT_TRIGGER: usize = 6;
pub const AX_RIGHT_GRIP: usize = 7;
pub const AXES: usize = 8;

/// `poses` order.
pub const P_HEAD: usize = 0;
pub const P_LEFT_GRIP: usize = 1;
pub const P_LEFT_AIM: usize = 2;
pub const P_RIGHT_GRIP: usize = 3;
pub const P_RIGHT_AIM: usize = 4;
pub const POSES: usize = 5;

/// `status` values.
pub const S_IDLE: u32 = 0;
pub const S_RUNNING: u32 = 1;
/// Creating the action set, its bindings or attaching it failed; see the VIper VR log.
pub const S_FAILED: u32 = 2;

/// Data words: valid, buttons, axes, then 7 per pose (px py pz qx qy qz qw).
pub const DATA_WORDS: usize = 2 + AXES + POSES * 7;

/// A pose as position + orientation quaternion (x, y, z, w).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub p: [f32; 3],
    pub q: [f32; 4],
}

impl Default for Pose {
    fn default() -> Self {
        Self { p: [0.0; 3], q: [0.0, 0.0, 0.0, 1.0] }
    }
}

/// One frame of controller state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Snapshot {
    pub valid: u32,
    pub buttons: u32,
    pub axes: [f32; AXES],
    pub poses: [Pose; POSES],
}

pub fn encode(s: &Snapshot) -> [u32; DATA_WORDS] {
    let mut w = [0u32; DATA_WORDS];
    w[0] = s.valid;
    w[1] = s.buttons;
    for (i, a) in s.axes.iter().enumerate() {
        w[2 + i] = a.to_bits();
    }
    for (k, pose) in s.poses.iter().enumerate() {
        let base = 2 + AXES + k * 7;
        for i in 0..3 {
            w[base + i] = pose.p[i].to_bits();
        }
        for i in 0..4 {
            w[base + 3 + i] = pose.q[i].to_bits();
        }
    }
    w
}

/// The reader side (the add-on has its own copy); here for the tests that pin the format.
#[cfg_attr(not(test), allow(dead_code))]
pub fn decode(w: &[u32; DATA_WORDS]) -> Snapshot {
    let mut s = Snapshot { valid: w[0], buttons: w[1], ..Snapshot::default() };
    for i in 0..AXES {
        s.axes[i] = f32::from_bits(w[2 + i]);
    }
    for k in 0..POSES {
        let base = 2 + AXES + k * 7;
        for i in 0..3 {
            s.poses[k].p[i] = f32::from_bits(w[base + i]);
        }
        for i in 0..4 {
            s.poses[k].q[i] = f32::from_bits(w[base + 3 + i]);
        }
    }
    s
}

/// The shared block. `seq` is a seqlock: odd while VIper VR writes `data`.
#[repr(C)]
pub struct ControllerBlock {
    pub magic: u64,
    pub abi: u32,
    pub size: u32,
    pub seq: AtomicU32,
    pub status: AtomicU32,
    /// Frames written.
    pub frames: AtomicU64,
    /// When `data` was last written (`viper_rt::sys::now_ms`).
    pub updated_ms: AtomicU64,
    /// Written by the add-on: the last time it wanted controllers (`viper_rt::sys::now_ms`).
    pub requested_ms: AtomicU64,
    pub data: [AtomicU32; DATA_WORDS],
}

impl ControllerBlock {
    pub fn new() -> Self {
        Self {
            magic: BLOCK_MAGIC,
            abi: BLOCK_ABI,
            size: core::mem::size_of::<Self>() as u32,
            seq: AtomicU32::new(0),
            status: AtomicU32::new(S_IDLE),
            frames: AtomicU64::new(0),
            updated_ms: AtomicU64::new(0),
            requested_ms: AtomicU64::new(0),
            data: [const { AtomicU32::new(0) }; DATA_WORDS],
        }
    }

    /// Writes one snapshot (single writer: the Present thread).
    pub fn write(&self, s: &Snapshot, now_ms: u64) {
        let w = encode(s);
        self.seq.fetch_add(1, Ordering::AcqRel);
        fence(Ordering::Release);
        for (slot, v) in self.data.iter().zip(w) {
            slot.store(v, Ordering::Relaxed);
        }
        self.seq.fetch_add(1, Ordering::Release);
        self.updated_ms.store(now_ms, Ordering::Release);
        self.frames.fetch_add(1, Ordering::Relaxed);
    }

    /// Reads a consistent snapshot (any thread); `None` if a write kept overlapping. The add-on's
    /// copy of this is what runs; this one is tested here.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn read(&self) -> Option<Snapshot> {
        for _ in 0..8 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                core::hint::spin_loop();
                continue;
            }
            let mut w = [0u32; DATA_WORDS];
            for (dst, slot) in w.iter_mut().zip(self.data.iter()) {
                *dst = slot.load(Ordering::Relaxed);
            }
            fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == s1 {
                return Some(decode(&w));
            }
        }
        None
    }

    /// Whether an add-on asked for controllers within `window_ms`.
    pub fn wanted(&self, now_ms: u64, window_ms: u64) -> bool {
        let r = self.requested_ms.load(Ordering::Acquire);
        r != 0 && now_ms.saturating_sub(r) <= window_ms
    }
}

/// How long one `motion.attach` (or heartbeat) keeps the controllers synced.
pub const WANT_WINDOW_MS: u64 = 5_000;

/// The process-wide block, allocated on the first `motion.attach` (0 until then).
static BLOCK: AtomicUsize = AtomicUsize::new(0);

/// The block, if an add-on ever asked for one.
pub fn block() -> Option<&'static ControllerBlock> {
    let p = BLOCK.load(Ordering::Acquire);
    // SAFETY: set once from a leaked Box below and never freed.
    (p != 0).then(|| unsafe { &*(p as *const ControllerBlock) })
}

/// Allocates the block if needed, marks it wanted and returns its address (the `motion.attach`
/// export).
pub fn attach(now_ms: u64) -> usize {
    let mut p = BLOCK.load(Ordering::Acquire);
    if p == 0 {
        let fresh = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(ControllerBlock::new())) as usize;
        match BLOCK.compare_exchange(0, fresh, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => p = fresh,
            Err(existing) => {
                // SAFETY: ours, never published.
                unsafe { drop(alloc::boxed::Box::from_raw(fresh as *mut ControllerBlock)) };
                p = existing;
            }
        }
    }
    // SAFETY: as in `block`.
    unsafe { &*(p as *const ControllerBlock) }.requested_ms.store(now_ms.max(1), Ordering::Release);
    p
}

/// Whether the Present thread should sync controllers this frame.
pub fn wanted(now_ms: u64) -> bool {
    block().is_some_and(|b| b.wanted(now_ms, WANT_WINDOW_MS))
}

// --- OpenXR actions (Windows only) -------------------------------------------------------------------

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub use imp::XrControllers;

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod imp {
    use super::*;
    use crate::openxr::win_xr::{get_xr_proc, PfnXrGetInstanceProcAddr, XrSpaceLocation};
    use crate::openxr::{XrPosef, XR_TYPE_SPACE_LOCATION};
    use alloc::string::String;
    use alloc::vec::Vec;
    use core::ffi::c_void;

    const XR_NULL_HANDLE: u64 = 0;
    const XR_NULL_PATH: u64 = 0;
    const XR_SUCCESS: i32 = 0;

    const XR_TYPE_ACTION_STATE_BOOLEAN: i32 = 23;
    const XR_TYPE_ACTION_STATE_FLOAT: i32 = 24;
    const XR_TYPE_ACTION_STATE_VECTOR2F: i32 = 25;
    const XR_TYPE_ACTION_SET_CREATE_INFO: i32 = 28;
    const XR_TYPE_ACTION_CREATE_INFO: i32 = 29;
    const XR_TYPE_ACTION_SPACE_CREATE_INFO: i32 = 38;
    const XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING: i32 = 51;
    const XR_TYPE_ACTION_STATE_GET_INFO: i32 = 58;
    const XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO: i32 = 60;
    const XR_TYPE_ACTIONS_SYNC_INFO: i32 = 61;

    const XR_ACTION_TYPE_BOOLEAN_INPUT: i32 = 1;
    const XR_ACTION_TYPE_FLOAT_INPUT: i32 = 2;
    const XR_ACTION_TYPE_VECTOR2F_INPUT: i32 = 3;
    const XR_ACTION_TYPE_POSE_INPUT: i32 = 4;

    const LOC_ORIENTATION_VALID: u64 = 0x1;
    const LOC_POSITION_VALID: u64 = 0x2;

    #[repr(C)]
    struct XrActionSetCreateInfo {
        ty: i32,
        next: *const c_void,
        action_set_name: [u8; 64],
        localized_action_set_name: [u8; 128],
        priority: u32,
    }

    #[repr(C)]
    struct XrActionCreateInfo {
        ty: i32,
        next: *const c_void,
        action_name: [u8; 64],
        action_type: i32,
        count_subaction_paths: u32,
        subaction_paths: *const u64,
        localized_action_name: [u8; 128],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct XrActionSuggestedBinding {
        action: u64,
        binding: u64,
    }

    #[repr(C)]
    struct XrInteractionProfileSuggestedBinding {
        ty: i32,
        next: *const c_void,
        interaction_profile: u64,
        count_suggested_bindings: u32,
        suggested_bindings: *const XrActionSuggestedBinding,
    }

    #[repr(C)]
    struct XrSessionActionSetsAttachInfo {
        ty: i32,
        next: *const c_void,
        count_action_sets: u32,
        action_sets: *const u64,
    }

    #[repr(C)]
    struct XrActiveActionSet {
        action_set: u64,
        subaction_path: u64,
    }

    #[repr(C)]
    struct XrActionsSyncInfo {
        ty: i32,
        next: *const c_void,
        count_active_action_sets: u32,
        active_action_sets: *const XrActiveActionSet,
    }

    #[repr(C)]
    struct XrActionStateGetInfo {
        ty: i32,
        next: *const c_void,
        action: u64,
        subaction_path: u64,
    }

    #[repr(C)]
    struct XrActionStateBoolean {
        ty: i32,
        next: *mut c_void,
        current_state: u32,
        changed_since_last_sync: u32,
        last_change_time: i64,
        is_active: u32,
    }

    #[repr(C)]
    struct XrActionStateFloat {
        ty: i32,
        next: *mut c_void,
        current_state: f32,
        changed_since_last_sync: u32,
        last_change_time: i64,
        is_active: u32,
    }

    #[repr(C)]
    struct XrActionStateVector2f {
        ty: i32,
        next: *mut c_void,
        x: f32,
        y: f32,
        changed_since_last_sync: u32,
        last_change_time: i64,
        is_active: u32,
    }

    #[repr(C)]
    struct XrActionSpaceCreateInfo {
        ty: i32,
        next: *const c_void,
        action: u64,
        subaction_path: u64,
        pose_in_action_space: XrPosef,
    }

    type PfnStringToPath = unsafe extern "system" fn(u64, *const u8, *mut u64) -> i32;
    type PfnCreateActionSet = unsafe extern "system" fn(u64, *const XrActionSetCreateInfo, *mut u64) -> i32;
    type PfnDestroyActionSet = unsafe extern "system" fn(u64) -> i32;
    type PfnCreateAction = unsafe extern "system" fn(u64, *const XrActionCreateInfo, *mut u64) -> i32;
    type PfnSuggest = unsafe extern "system" fn(u64, *const XrInteractionProfileSuggestedBinding) -> i32;
    type PfnAttach = unsafe extern "system" fn(u64, *const XrSessionActionSetsAttachInfo) -> i32;
    type PfnSync = unsafe extern "system" fn(u64, *const XrActionsSyncInfo) -> i32;
    type PfnGetBool = unsafe extern "system" fn(u64, *const XrActionStateGetInfo, *mut XrActionStateBoolean) -> i32;
    type PfnGetFloat = unsafe extern "system" fn(u64, *const XrActionStateGetInfo, *mut XrActionStateFloat) -> i32;
    type PfnGetVec2 = unsafe extern "system" fn(u64, *const XrActionStateGetInfo, *mut XrActionStateVector2f) -> i32;
    type PfnCreateActionSpace = unsafe extern "system" fn(u64, *const XrActionSpaceCreateInfo, *mut u64) -> i32;
    type PfnLocateSpace = unsafe extern "system" fn(u64, u64, i64, *mut XrSpaceLocation) -> i32;
    type PfnDestroySpace = unsafe extern "system" fn(u64) -> i32;

    struct Fns {
        string_to_path: PfnStringToPath,
        create_action_set: PfnCreateActionSet,
        destroy_action_set: PfnDestroyActionSet,
        create_action: PfnCreateAction,
        suggest: PfnSuggest,
        attach: PfnAttach,
        sync: PfnSync,
        get_bool: PfnGetBool,
        get_float: PfnGetFloat,
        get_vec2: PfnGetVec2,
        create_action_space: PfnCreateActionSpace,
        locate_space: PfnLocateSpace,
        destroy_space: PfnDestroySpace,
    }

    /// Per-hand actions (subaction paths left, right).
    struct Actions {
        grip_pose: u64,
        aim_pose: u64,
        trigger: u64,
        squeeze: u64,
        stick: u64,
        stick_click: u64,
        a: u64,
        b: u64,
        x: u64,
        y: u64,
        menu: u64,
    }

    /// The controllers' action set on VIper VR's session. Created on the Present thread when an
    /// add-on first wants it; spaces die with the session, the set with the instance.
    pub struct XrControllers {
        f: Fns,
        set: u64,
        act: Actions,
        hands: [u64; 2],
        /// grip left, aim left, grip right, aim right.
        spaces: [u64; 4],
    }

    fn name<const N: usize>(s: &str) -> [u8; N] {
        let mut b = [0u8; N];
        let n = s.len().min(N - 1);
        b[..n].copy_from_slice(&s.as_bytes()[..n]);
        b
    }

    impl XrControllers {
        /// Creates the action set, suggests Touch bindings and attaches it to `session`.
        ///
        /// # Safety
        /// `instance` / `session` are live handles of the runtime behind `gipa`.
        pub unsafe fn create(gipa: PfnXrGetInstanceProcAddr, instance: u64, session: u64) -> Result<Self, String> {
            macro_rules! load {
                ($sym:literal) => {
                    match get_xr_proc(gipa, instance, concat!($sym, "\0").as_bytes()) {
                        Some(p) => core::mem::transmute(p),
                        None => return Err(String::from(concat!("no_", $sym))),
                    }
                };
            }
            let f = Fns {
                string_to_path: load!("xrStringToPath"),
                create_action_set: load!("xrCreateActionSet"),
                destroy_action_set: load!("xrDestroyActionSet"),
                create_action: load!("xrCreateAction"),
                suggest: load!("xrSuggestInteractionProfileBindings"),
                attach: load!("xrAttachSessionActionSets"),
                sync: load!("xrSyncActions"),
                get_bool: load!("xrGetActionStateBoolean"),
                get_float: load!("xrGetActionStateFloat"),
                get_vec2: load!("xrGetActionStateVector2f"),
                create_action_space: load!("xrCreateActionSpace"),
                locate_space: load!("xrLocateSpace"),
                destroy_space: load!("xrDestroySpace"),
            };
            let path = |s: &str| -> Result<u64, String> {
                let z = alloc::format!("{s}\0");
                let mut p = XR_NULL_PATH;
                let r = (f.string_to_path)(instance, z.as_ptr(), &mut p);
                if r < 0 || p == XR_NULL_PATH {
                    return Err(alloc::format!("path {s} ({r})"));
                }
                Ok(p)
            };
            let hands = [path("/user/hand/left")?, path("/user/hand/right")?];

            let ci = XrActionSetCreateInfo {
                ty: XR_TYPE_ACTION_SET_CREATE_INFO,
                next: core::ptr::null(),
                action_set_name: name("viper_vr_motion"),
                localized_action_set_name: name("VIper VR Motion Controls"),
                priority: 0,
            };
            let mut set = XR_NULL_HANDLE;
            let r = (f.create_action_set)(instance, &ci, &mut set);
            if r < 0 {
                return Err(alloc::format!("xrCreateActionSet ({r})"));
            }
            let fail = |msg: String| -> Result<Self, String> {
                let _ = (f.destroy_action_set)(set);
                Err(msg)
            };
            let mk = |id: &str, label: &str, ty: i32| -> Result<u64, String> {
                let ci = XrActionCreateInfo {
                    ty: XR_TYPE_ACTION_CREATE_INFO,
                    next: core::ptr::null(),
                    action_name: name(id),
                    action_type: ty,
                    count_subaction_paths: 2,
                    subaction_paths: hands.as_ptr(),
                    localized_action_name: name(label),
                };
                let mut a = XR_NULL_HANDLE;
                let r = (f.create_action)(set, &ci, &mut a);
                if r < 0 {
                    return Err(alloc::format!("xrCreateAction {id} ({r})"));
                }
                Ok(a)
            };
            let act = match (|| -> Result<Actions, String> {
                Ok(Actions {
                    grip_pose: mk("grip_pose", "Grip pose", XR_ACTION_TYPE_POSE_INPUT)?,
                    aim_pose: mk("aim_pose", "Aim pose", XR_ACTION_TYPE_POSE_INPUT)?,
                    trigger: mk("trigger", "Trigger", XR_ACTION_TYPE_FLOAT_INPUT)?,
                    squeeze: mk("squeeze", "Grip", XR_ACTION_TYPE_FLOAT_INPUT)?,
                    stick: mk("thumbstick", "Thumbstick", XR_ACTION_TYPE_VECTOR2F_INPUT)?,
                    stick_click: mk("thumbstick_click", "Thumbstick click", XR_ACTION_TYPE_BOOLEAN_INPUT)?,
                    a: mk("button_a", "A", XR_ACTION_TYPE_BOOLEAN_INPUT)?,
                    b: mk("button_b", "B", XR_ACTION_TYPE_BOOLEAN_INPUT)?,
                    x: mk("button_x", "X", XR_ACTION_TYPE_BOOLEAN_INPUT)?,
                    y: mk("button_y", "Y", XR_ACTION_TYPE_BOOLEAN_INPUT)?,
                    menu: mk("button_menu", "Menu", XR_ACTION_TYPE_BOOLEAN_INPUT)?,
                })
            })() {
                Ok(a) => a,
                Err(e) => return fail(e),
            };

            // Oculus Touch (Quest 1/2/3/Pro, Rift S) bindings.
            let touch: [(u64, &str); 17] = [
                (act.grip_pose, "/user/hand/left/input/grip/pose"),
                (act.grip_pose, "/user/hand/right/input/grip/pose"),
                (act.aim_pose, "/user/hand/left/input/aim/pose"),
                (act.aim_pose, "/user/hand/right/input/aim/pose"),
                (act.trigger, "/user/hand/left/input/trigger/value"),
                (act.trigger, "/user/hand/right/input/trigger/value"),
                (act.squeeze, "/user/hand/left/input/squeeze/value"),
                (act.squeeze, "/user/hand/right/input/squeeze/value"),
                (act.stick, "/user/hand/left/input/thumbstick"),
                (act.stick, "/user/hand/right/input/thumbstick"),
                (act.stick_click, "/user/hand/left/input/thumbstick/click"),
                (act.stick_click, "/user/hand/right/input/thumbstick/click"),
                (act.x, "/user/hand/left/input/x/click"),
                (act.y, "/user/hand/left/input/y/click"),
                (act.menu, "/user/hand/left/input/menu/click"),
                (act.a, "/user/hand/right/input/a/click"),
                (act.b, "/user/hand/right/input/b/click"),
            ];
            let mut binds: Vec<XrActionSuggestedBinding> = Vec::new();
            for (a, p) in touch.iter() {
                match path(p) {
                    Ok(b) => binds.push(XrActionSuggestedBinding { action: *a, binding: b }),
                    Err(e) => return fail(e),
                }
            }
            let profile = match path("/interaction_profiles/oculus/touch_controller") {
                Ok(p) => p,
                Err(e) => return fail(e),
            };
            let sb = XrInteractionProfileSuggestedBinding {
                ty: XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING,
                next: core::ptr::null(),
                interaction_profile: profile,
                count_suggested_bindings: binds.len() as u32,
                suggested_bindings: binds.as_ptr(),
            };
            let r = (f.suggest)(instance, &sb);
            if r < 0 {
                return fail(alloc::format!("xrSuggestInteractionProfileBindings ({r})"));
            }

            // Quest 3 Meta Touch Plus native interaction profile (best-effort; requires
            // XR_META_touch_controller_plus or OpenXR 1.1; Oculus Touch above remains fallback).
            if let Ok(plus_profile) = path("/interaction_profiles/meta/touch_controller_plus") {
                let sb_plus = XrInteractionProfileSuggestedBinding {
                    ty: XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING,
                    next: core::ptr::null(),
                    interaction_profile: plus_profile,
                    count_suggested_bindings: binds.len() as u32,
                    suggested_bindings: binds.as_ptr(),
                };
                let _ = (f.suggest)(instance, &sb_plus);
            }

            let ai = XrSessionActionSetsAttachInfo {
                ty: XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO,
                next: core::ptr::null(),
                count_action_sets: 1,
                action_sets: &set,
            };
            let r = (f.attach)(session, &ai);
            if r < 0 {
                return fail(alloc::format!("xrAttachSessionActionSets ({r})"));
            }

            let mut spaces = [XR_NULL_HANDLE; 4];
            for (i, (a, hand)) in [(act.grip_pose, 0), (act.aim_pose, 0), (act.grip_pose, 1), (act.aim_pose, 1)]
                .into_iter()
                .enumerate()
            {
                let ci = XrActionSpaceCreateInfo {
                    ty: XR_TYPE_ACTION_SPACE_CREATE_INFO,
                    next: core::ptr::null(),
                    action: a,
                    subaction_path: hands[hand],
                    pose_in_action_space: XrPosef::IDENTITY,
                };
                // A space that fails stays null; that pose is just never valid.
                let _ = (f.create_action_space)(session, &ci, &mut spaces[i]);
            }
            Ok(Self { f, set, act, hands, spaces })
        }

        unsafe fn get_bool(&self, session: u64, action: u64, hand: usize) -> (bool, bool) {
            let gi = XrActionStateGetInfo {
                ty: XR_TYPE_ACTION_STATE_GET_INFO,
                next: core::ptr::null(),
                action,
                subaction_path: self.hands[hand],
            };
            let mut st = XrActionStateBoolean {
                ty: XR_TYPE_ACTION_STATE_BOOLEAN,
                next: core::ptr::null_mut(),
                current_state: 0,
                changed_since_last_sync: 0,
                last_change_time: 0,
                is_active: 0,
            };
            if (self.f.get_bool)(session, &gi, &mut st) < 0 {
                return (false, false);
            }
            (st.is_active != 0 && st.current_state != 0, st.is_active != 0)
        }

        unsafe fn get_float(&self, session: u64, action: u64, hand: usize) -> (f32, bool) {
            let gi = XrActionStateGetInfo {
                ty: XR_TYPE_ACTION_STATE_GET_INFO,
                next: core::ptr::null(),
                action,
                subaction_path: self.hands[hand],
            };
            let mut st = XrActionStateFloat {
                ty: XR_TYPE_ACTION_STATE_FLOAT,
                next: core::ptr::null_mut(),
                current_state: 0.0,
                changed_since_last_sync: 0,
                last_change_time: 0,
                is_active: 0,
            };
            if (self.f.get_float)(session, &gi, &mut st) < 0 || st.is_active == 0 {
                return (0.0, false);
            }
            (st.current_state, true)
        }

        unsafe fn get_vec2(&self, session: u64, action: u64, hand: usize) -> (f32, f32) {
            let gi = XrActionStateGetInfo {
                ty: XR_TYPE_ACTION_STATE_GET_INFO,
                next: core::ptr::null(),
                action,
                subaction_path: self.hands[hand],
            };
            let mut st = XrActionStateVector2f {
                ty: XR_TYPE_ACTION_STATE_VECTOR2F,
                next: core::ptr::null_mut(),
                x: 0.0,
                y: 0.0,
                changed_since_last_sync: 0,
                last_change_time: 0,
                is_active: 0,
            };
            if (self.f.get_vec2)(session, &gi, &mut st) < 0 || st.is_active == 0 {
                return (0.0, 0.0);
            }
            (st.x, st.y)
        }

        unsafe fn locate(&self, space: u64, base: u64, time: i64) -> Option<Pose> {
            if space == XR_NULL_HANDLE {
                return None;
            }
            let mut loc = XrSpaceLocation {
                ty: XR_TYPE_SPACE_LOCATION,
                next: core::ptr::null_mut(),
                location_flags: 0,
                pose: XrPosef::IDENTITY,
            };
            if (self.f.locate_space)(space, base, time, &mut loc) < 0 {
                return None;
            }
            let need = LOC_ORIENTATION_VALID | LOC_POSITION_VALID;
            if loc.location_flags & need != need {
                return None;
            }
            let o = loc.pose.orientation;
            let p = loc.pose.position;
            Some(Pose { p: [p.x, p.y, p.z], q: [o.x, o.y, o.z, o.w] })
        }

        /// Syncs the actions and reads every input; poses in `base` at `time`.
        ///
        /// # Safety
        /// `session` / `base` are the live handles this set was attached to / created on.
        pub unsafe fn sample(&self, session: u64, base: u64, time: i64, head: Option<Pose>) -> Snapshot {
            let active = XrActiveActionSet { action_set: self.set, subaction_path: XR_NULL_PATH };
            let si = XrActionsSyncInfo {
                ty: XR_TYPE_ACTIONS_SYNC_INFO,
                next: core::ptr::null(),
                count_active_action_sets: 1,
                active_action_sets: &active,
            };
            let mut s = Snapshot::default();
            let r = (self.f.sync)(session, &si);
            if r < 0 {
                return s;
            }
            if r == XR_SUCCESS {
                s.valid |= V_FOCUSED;
            }
            if let Some(h) = head {
                s.valid |= V_HEAD;
                s.poses[P_HEAD] = h;
            }
            let (lt, l_on) = self.get_float(session, self.act.trigger, 0);
            let (rt, r_on) = self.get_float(session, self.act.trigger, 1);
            if l_on {
                s.valid |= V_LEFT_ACTIVE;
            }
            if r_on {
                s.valid |= V_RIGHT_ACTIVE;
            }
            s.axes[AX_LEFT_TRIGGER] = lt;
            s.axes[AX_RIGHT_TRIGGER] = rt;
            s.axes[AX_LEFT_GRIP] = self.get_float(session, self.act.squeeze, 0).0;
            s.axes[AX_RIGHT_GRIP] = self.get_float(session, self.act.squeeze, 1).0;
            let (lx, ly) = self.get_vec2(session, self.act.stick, 0);
            let (rx, ry) = self.get_vec2(session, self.act.stick, 1);
            s.axes[AX_LEFT_X] = lx;
            s.axes[AX_LEFT_Y] = ly;
            s.axes[AX_RIGHT_X] = rx;
            s.axes[AX_RIGHT_Y] = ry;
            let bits = [
                (self.act.a, 1, B_A),
                (self.act.b, 1, B_B),
                (self.act.x, 0, B_X),
                (self.act.y, 0, B_Y),
                (self.act.menu, 0, B_MENU),
                (self.act.stick_click, 0, B_LEFT_STICK),
                (self.act.stick_click, 1, B_RIGHT_STICK),
            ];
            for (a, hand, bit) in bits {
                if self.get_bool(session, a, hand).0 {
                    s.buttons |= bit;
                }
            }
            let slots = [(V_LEFT_GRIP, P_LEFT_GRIP), (V_LEFT_AIM, P_LEFT_AIM), (V_RIGHT_GRIP, P_RIGHT_GRIP), (V_RIGHT_AIM, P_RIGHT_AIM)];
            for (i, (v, p)) in slots.into_iter().enumerate() {
                if let Some(pose) = self.locate(self.spaces[i], base, time) {
                    s.valid |= v;
                    s.poses[p] = pose;
                }
            }
            s
        }

        /// Destroys the spaces and the set (call before the session is destroyed).
        ///
        /// # Safety
        /// Handles not used afterwards.
        pub unsafe fn destroy(&mut self) {
            for s in self.spaces.iter_mut() {
                if *s != XR_NULL_HANDLE {
                    let _ = (self.f.destroy_space)(*s);
                    *s = XR_NULL_HANDLE;
                }
            }
            if self.set != XR_NULL_HANDLE {
                let _ = (self.f.destroy_action_set)(self.set);
                self.set = XR_NULL_HANDLE;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_roundtrip() {
        let mut s = Snapshot { valid: V_HEAD | V_RIGHT_AIM | V_FOCUSED, buttons: B_A | B_MENU, ..Snapshot::default() };
        s.axes = [0.1, -0.2, 0.3, -0.4, 0.5, 0.6, 0.7, 1.0];
        s.poses[P_RIGHT_AIM] = Pose { p: [0.2, -0.3, -0.4], q: [0.0, 0.7071, 0.0, 0.7071] };
        let back = decode(&encode(&s));
        assert_eq!(back, s);
    }

    #[test]
    fn block_write_read_and_heartbeat() {
        let b = ControllerBlock::new();
        assert_eq!(b.magic, BLOCK_MAGIC);
        assert_eq!(b.size as usize, core::mem::size_of::<ControllerBlock>());
        assert!(!b.wanted(1000, WANT_WINDOW_MS));
        b.requested_ms.store(1000, Ordering::Release);
        assert!(b.wanted(1000 + WANT_WINDOW_MS, WANT_WINDOW_MS));
        assert!(!b.wanted(1001 + WANT_WINDOW_MS, WANT_WINDOW_MS));
        let s = Snapshot { valid: V_LEFT_GRIP, buttons: B_X, ..Snapshot::default() };
        b.write(&s, 42);
        assert_eq!(b.read(), Some(s));
        assert_eq!(b.updated_ms.load(Ordering::Acquire), 42);
        assert_eq!(b.seq.load(Ordering::Acquire) & 1, 0);
    }

    #[test]
    fn abi_layout_is_fixed() {
        // The add-on reads this layout: header 48 bytes, then DATA_WORDS u32.
        assert_eq!(DATA_WORDS, 45);
        assert_eq!(core::mem::size_of::<ControllerBlock>(), 48 + DATA_WORDS * 4 + 4);
        assert_eq!(core::mem::offset_of!(ControllerBlock, requested_ms), 40);
        assert_eq!(core::mem::offset_of!(ControllerBlock, data), 48);
    }
}
