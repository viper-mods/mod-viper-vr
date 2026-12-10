//! HUD Inset: pulls the game's HUD in from the picture's edges with the game's own Safe Zone.
//!
//! The game lays out its HUD (minimap, notifications, help text, subtitles) inside a safe-zone
//! rectangle `0.5 ± size / 2` of the screen. The two sizes (width, height) are floats in the
//! game's current frame-settings block. The in-game Display slider offers 0.93 to 1.0; the HUD
//! itself accepts down to 0.70 (it ignores anything smaller), which is up to 15% in from each edge.
//! This works the same under every runtime (Darner, LarpCity, VIctory): it is the game's own
//! layout, nothing is drawn or copied.
//!
//! The HUD only re-lays out when the settings manager announces a change, so the value is never
//! written in place: a copy of the current block with the new sizes goes to the manager's own
//! `set`, the call the game's settings pages make. Nothing is written unless the manager, its
//! vtable, the block getter, the set thunk, the safe-zone getter and the safe-zone group's vtable
//! all match the measured game build, and no other change is pending.

/// The smallest size the game's HUD accepts (its own check, 0.7f).
pub const MIN_SIZE: f32 = 0.70;
/// Values closer than this count as equal (the HUD itself ignores changes under 0.001).
pub const SAME_EPS: f32 = 0.002;

/// The safe-zone sizes (1.0 = the whole picture).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SafeZone {
    pub x: f32,
    pub y: f32,
}

impl SafeZone {
    pub const fn square(size: f32) -> Self {
        Self { x: size, y: size }
    }

    pub fn valid(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && (0.5..=1.0).contains(&self.x) && (0.5..=1.0).contains(&self.y)
    }

    pub fn same_as(self, other: SafeZone) -> bool {
        libm::fabsf(self.x - other.x) < SAME_EPS && libm::fabsf(self.y - other.y) < SAME_EPS
    }

    /// The text kept in the mod's store: `"x,y"`.
    pub fn to_store(self) -> alloc::string::String {
        alloc::format!("{:.4},{:.4}", self.x, self.y)
    }

    pub fn from_store(s: &str) -> Option<Self> {
        let (a, b) = s.trim().split_once(',')?;
        let z = SafeZone { x: a.trim().parse().ok()?, y: b.trim().parse().ok()? };
        z.valid().then_some(z)
    }
}

/// What a [`request`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The manager took the new block (it commits it within a frame or two).
    Queued,
    /// The game already has these sizes.
    Same,
    /// Another settings change is pending; try again later.
    Busy,
    /// The game build, the manager or the block did not match: nothing was written.
    Unavailable,
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod imp {
    use super::*;
    use alloc::vec;
    use core::sync::atomic::{AtomicU8, Ordering};
    use viper_rt::hooks;

    /// `g_SettingsHost`: a pointer; the settings manager is at host + 8.
    const HOST_RVA: usize = 0x0AAD_3CE0;
    /// The settings manager's vtable (`update` +0x18, `needs_update` +0x20, `set` +0x40,
    /// current block getter +0x48).
    const MGR_VTABLE_RVA: usize = 0x0619_4CC0;
    const SLOT_SET: usize = 0x40;
    const SLOT_BLOCK: usize = 0x48;
    /// `lea rax, [rcx+848h]; ret`: the current block is the manager + 0x848.
    const BLOCK_GETTER_RVA: usize = 0x0507_3A10;
    const BLOCK_GETTER_SIG: [u8; 8] = [0x48, 0x8D, 0x81, 0x48, 0x08, 0x00, 0x00, 0xC3];
    /// `frame_settings_mgr_set(manager, block) -> bool` (a jmp thunk).
    const SET_RVA: usize = 0x0224_27F0;
    const SET_SIG: [u8; 5] = [0xE9, 0xFB, 0x23, 0x00, 0x00];
    /// The game's safe-zone getter: reads the width at block + 0x2CC and the height at + 0x2D0.
    const GET_SIZE_RVA: usize = 0x009C_FD50;
    const GET_SIZE_HEAD: [u8; 9] = [0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x05];
    /// From byte 0x0D: `mov rdi, rcx; mov rsi, rdx; mov rcx, [rax+8]; mov rax, [rcx];
    /// call [rax+48h]; vmovss xmm0, [rax+2CCh]; vmovss xmm1, [rax+2D0h]`.
    const GET_SIZE_TAIL: [u8; 32] = [
        0x48, 0x89, 0xCF, 0x48, 0x89, 0xD6, 0x48, 0x8B, 0x48, 0x08, 0x48, 0x8B, 0x01, 0xFF, 0x50, 0x48,
        0xC5, 0xFA, 0x10, 0x80, 0xCC, 0x02, 0x00, 0x00, 0xC5, 0xFA, 0x10, 0x88, 0xD0, 0x02, 0x00, 0x00,
    ];
    /// The safe-zone settings group's vtable, at block + 0x2B8.
    const GROUP_VTABLE_RVA: usize = 0x0655_6BF8;

    const BLOCK_AT: usize = 0x848;
    const BLOCK_SIZE: usize = 0x6F8;
    const GROUP_AT: usize = 0x2B8;
    const X_AT: usize = 0x2CC;
    const Y_AT: usize = 0x2D0;
    const PENDING_FLAG_AT: usize = 0x2488;
    const RESTART_FLAG_AT: usize = 0x248B;

    const USER_MIN: usize = 0x1_0000;
    const USER_MAX: usize = 0x7FFF_FFFF_FFFF;

    /// 0 unchecked, 1 code matches, 2 it does not (never retried).
    static CODE: AtomicU8 = AtomicU8::new(0);

    type SetFn = unsafe extern "C" fn(*mut u8, *const u8) -> bool;

    fn user(p: usize) -> bool {
        (USER_MIN..=USER_MAX).contains(&p) && p % 8 == 0
    }

    fn code_ok(base: usize) -> bool {
        match CODE.load(Ordering::Acquire) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        let size = hooks::game_size();
        let inside = |rva: usize, n: usize| size == 0 || rva + n <= size;
        let ok = inside(GET_SIZE_RVA, 0x2D)
            && inside(BLOCK_GETTER_RVA, 8)
            && inside(SET_RVA, 5)
            // SAFETY: inside the mapped game image (checked against its size above).
            && unsafe {
                let at = |rva: usize, n: usize| core::slice::from_raw_parts((base + rva) as *const u8, n);
                at(BLOCK_GETTER_RVA, 8) == BLOCK_GETTER_SIG
                    && at(SET_RVA, 5) == SET_SIG
                    && at(GET_SIZE_RVA, 9) == GET_SIZE_HEAD
                    && &at(GET_SIZE_RVA, 0x2D)[0x0D..0x2D] == GET_SIZE_TAIL
            };
        CODE.store(if ok { 1 } else { 2 }, Ordering::Release);
        if !ok {
            viper::log!("viper-vr[hud-inset]: game code differs from the measured build; HUD Inset stays off");
        }
        ok
    }

    /// The settings manager, its current block and the set function, all checked.
    fn manager() -> Option<(usize, usize, SetFn)> {
        let base = hooks::game_base();
        if base == 0 || !code_ok(base) {
            return None;
        }
        // SAFETY: reads of the game's own globals and objects, each pointer range-checked before
        // it is followed; the vtable must be the settings manager's.
        unsafe {
            let host = core::ptr::read_volatile((base + HOST_RVA) as *const usize);
            if !user(host) {
                return None;
            }
            let mgr = core::ptr::read_volatile((host + 8) as *const usize);
            if !user(mgr) {
                return None;
            }
            let vt = core::ptr::read_volatile(mgr as *const usize);
            if vt != base + MGR_VTABLE_RVA {
                return None;
            }
            let set = core::ptr::read_volatile((vt + SLOT_SET) as *const usize);
            let get = core::ptr::read_volatile((vt + SLOT_BLOCK) as *const usize);
            if set != base + SET_RVA || get != base + BLOCK_GETTER_RVA {
                return None;
            }
            let block = mgr + BLOCK_AT;
            let group_vt = core::ptr::read_volatile((block + GROUP_AT) as *const usize);
            if group_vt != base + GROUP_VTABLE_RVA {
                return None;
            }
            Some((mgr, block, core::mem::transmute::<usize, SetFn>(set)))
        }
    }

    pub fn read() -> Option<SafeZone> {
        let (_, block, _) = manager()?;
        // SAFETY: the checked current block.
        let z = unsafe {
            SafeZone {
                x: core::ptr::read_volatile((block + X_AT) as *const f32),
                y: core::ptr::read_volatile((block + Y_AT) as *const f32),
            }
        };
        z.valid().then_some(z)
    }

    pub fn request(want: SafeZone) -> Outcome {
        if !want.valid() || want.x < MIN_SIZE || want.y < MIN_SIZE {
            return Outcome::Unavailable;
        }
        let Some((mgr, block, set)) = manager() else { return Outcome::Unavailable };
        // SAFETY: the checked manager and block; the copy is ours, aligned like the game's
        // blocks; `set` copies it (it keeps no pointer to it).
        unsafe {
            let busy = core::ptr::read_volatile((mgr + PENDING_FLAG_AT) as *const u8) != 0
                || core::ptr::read_volatile((mgr + RESTART_FLAG_AT) as *const u8) != 0;
            if busy {
                return Outcome::Busy;
            }
            let now = SafeZone {
                x: core::ptr::read_volatile((block + X_AT) as *const f32),
                y: core::ptr::read_volatile((block + Y_AT) as *const f32),
            };
            if now.same_as(want) {
                return Outcome::Same;
            }
            let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
            let p = copy.as_mut_ptr().cast::<u8>();
            core::ptr::copy_nonoverlapping(block as *const u8, p, BLOCK_SIZE);
            core::ptr::write_unaligned(p.add(X_AT).cast::<f32>(), want.x);
            core::ptr::write_unaligned(p.add(Y_AT).cast::<f32>(), want.y);
            let _ = set(mgr as *mut u8, p);
            drop(copy);
        }
        Outcome::Queued
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub use imp::{read, request};

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub fn read() -> Option<SafeZone> {
    None
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
pub fn request(_: SafeZone) -> Outcome {
    Outcome::Unavailable
}

/// What the HUD Inset wants now, from the VR state and the menu choice: `Some(size)` to pull the
/// HUD in, `None` to give the player's own value back.
pub fn wanted(vr_on: bool, inset: Option<f32>) -> Option<SafeZone> {
    match (vr_on, inset) {
        (true, Some(s)) => Some(SafeZone::square(s.max(MIN_SIZE).min(1.0))),
        _ => None,
    }
}

/// One step of the HUD Inset, run about once a second while the player is in the world.
/// `saved` is the player's own value (kept in the mod's store while ours is in place).
/// Returns the new `saved` and what to ask the game for (if anything).
pub fn step(want: Option<SafeZone>, now: SafeZone, saved: Option<SafeZone>) -> (Option<SafeZone>, Option<SafeZone>) {
    match (want, saved) {
        // Ours wanted: remember the player's own first.
        (Some(w), None) => (Some(now), (!now.same_as(w)).then_some(w)),
        (Some(w), Some(s)) => (Some(s), (!now.same_as(w)).then_some(w)),
        // Back to the player's: done once the game has it.
        (None, Some(s)) if now.same_as(s) => (None, None),
        (None, Some(s)) => (Some(s), Some(s)),
        (None, None) => (None, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_round_trip_and_bounds() {
        let z = SafeZone { x: 0.95, y: 0.9 };
        assert_eq!(SafeZone::from_store(&z.to_store()), Some(z));
        assert_eq!(SafeZone::from_store("1.2,1"), None);
        assert_eq!(SafeZone::from_store("nan,1"), None);
        assert_eq!(SafeZone::from_store("junk"), None);
    }

    #[test]
    fn wanted_only_with_vr_on_and_never_below_the_game_floor() {
        assert_eq!(wanted(false, Some(0.75)), None);
        assert_eq!(wanted(true, None), None);
        assert_eq!(wanted(true, Some(0.5)), Some(SafeZone::square(MIN_SIZE)));
        assert_eq!(wanted(true, Some(0.8)), Some(SafeZone::square(0.8)));
    }

    #[test]
    fn step_saves_the_players_value_then_gives_it_back() {
        let own = SafeZone::square(1.0);
        let ours = SafeZone::square(0.75);
        // VR on: the player's value is saved, ours asked for.
        assert_eq!(step(Some(ours), own, None), (Some(own), Some(ours)));
        // Ours in place: nothing to do, the saved value stays.
        assert_eq!(step(Some(ours), ours, Some(own)), (Some(own), None));
        // VR off: ask for the player's value until the game has it, then forget it.
        assert_eq!(step(None, ours, Some(own)), (Some(own), Some(own)));
        assert_eq!(step(None, own, Some(own)), (None, None));
        // After a crash the game may start with ours: the saved value is kept and given back.
        assert_eq!(step(None, ours, Some(own)), (Some(own), Some(own)));
        // Nothing saved, nothing wanted: hands off.
        assert_eq!(step(None, ours, None), (None, None));
    }
}
