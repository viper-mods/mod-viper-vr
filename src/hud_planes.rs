//! HUD layer: finding the runtime's two present planes in its display composite.
//!
//! Some runtimes (measured: Darner) do not hand the game a finished picture. They keep the scene
//! (plane 0, no HUD) and the interface (plane 1, premultiplied alpha) apart and blend them in one
//! fullscreen pass right before Present: `final = hud.rgb + scene.rgb * (1 - hud.a)`. That pass
//! is one command list:
//!
//! ```text
//! BARRIER backbuffer PRESENT -> RENDER_TARGET
//! draw 3 (fullscreen triangle reads both planes)
//! BARRIER backbuffer RENDER_TARGET -> COPY_DEST
//! BARRIER plane0 PIXEL_SHADER_RESOURCE -> RENDER_TARGET
//! BARRIER plane1 PIXEL_SHADER_RESOURCE -> RENDER_TARGET
//! ```
//!
//! So in the list that moves a swapchain buffer out of PRESENT, the later shader-resource ->
//! render-target transitions of wide 2D textures are the planes, in plane order. This module is
//! the pure part of that (no D3D12 calls), so it can be tested with synthetic barrier sequences.

pub const RS_COMMON_PRESENT: u32 = 0;
pub const RS_RENDER_TARGET: u32 = 0x4;
pub const RS_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
pub const RS_PIXEL_SHADER_RESOURCE: u32 = 0x80;
const RS_SHADER_RESOURCE_MASK: u32 = RS_NON_PIXEL_SHADER_RESOURCE | RS_PIXEL_SHADER_RESOURCE;
pub const ALL_SUBRESOURCES: u32 = 0xFFFF_FFFF;
pub const RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;

/// Planes are at least this big (smaller shader-resource targets are never a present plane).
pub const PLANE_MIN_WIDTH: u32 = 1280;
pub const PLANE_MIN_HEIGHT: u32 = 720;
pub const PLANE_MAX_DIM: u32 = 8192;

/// Without a captured composite for this many Presents in a row, the HUD layer counts as not
/// available (another runtime, or the runtime stopped compositing) and the old path takes over.
pub const NO_COMPOSITE_FALLBACK_FRAMES: u32 = 60;

/// One transition barrier, as the hook sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    pub resource: usize,
    pub subresource: u32,
    pub before: u32,
    pub after: u32,
}

/// The parts of `D3D12_RESOURCE_DESC` that decide whether a texture can be a plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TexDesc {
    pub dimension: u32,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_count: u32,
}

/// What the mod's own copy of a plane must match exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PlaneDesc {
    pub format: u32,
    pub width: u32,
    pub height: u32,
}

impl PlaneDesc {
    /// Packs into one `u64` for an atomic (`0` = none).
    pub fn pack(self) -> u64 {
        ((self.format as u64 & 0xFFFF) << 48)
            | ((self.width as u64 & 0xFF_FFFF) << 24)
            | (self.height as u64 & 0xFF_FFFF)
    }

    pub fn unpack(v: u64) -> Option<Self> {
        if v == 0 {
            return None;
        }
        Some(Self {
            format: (v >> 48) as u32,
            width: ((v >> 24) & 0xFF_FFFF) as u32,
            height: (v & 0xFF_FFFF) as u32,
        })
    }
}

/// 4-byte-per-pixel formats a plane may have (8-bit RGBA/BGRA and 10:10:10:2). Anything else is
/// not treated as a plane.
pub fn plane_format_ok(fmt: u32) -> bool {
    matches!(fmt, 24 | 27 | 28 | 29 | 87 | 90 | 91)
}

/// Validates a texture as a possible plane.
pub fn plane_desc(t: &TexDesc) -> Option<PlaneDesc> {
    if t.dimension != RESOURCE_DIMENSION_TEXTURE2D
        || t.sample_count > 1
        || t.depth_or_array_size > 1
        || !plane_format_ok(t.format)
    {
        return None;
    }
    let w = u32::try_from(t.width).ok()?;
    let h = t.height;
    if !(PLANE_MIN_WIDTH..=PLANE_MAX_DIM).contains(&w)
        || !(PLANE_MIN_HEIGHT..=PLANE_MAX_DIM).contains(&h)
    {
        return None;
    }
    Some(PlaneDesc {
        format: t.format,
        width: w,
        height: h,
    })
}

/// A swapchain buffer leaving PRESENT for RENDER_TARGET (the composite starts).
pub fn is_present_to_rt(t: &Transition) -> bool {
    t.before == RS_COMMON_PRESENT && t.after & RS_RENDER_TARGET != 0
}

/// A texture going from shader-resource (only) back to render target, whole or subresource 0.
pub fn is_plane_release(t: &Transition) -> bool {
    t.before & RS_SHADER_RESOURCE_MASK != 0
        && t.before & !RS_SHADER_RESOURCE_MASK == 0
        && t.after == RS_RENDER_TARGET
        && (t.subresource == ALL_SUBRESOURCES || t.subresource == 0)
}

/// Lock-free prefilter for the hook: can this batch change the scan? (A swapchain buffer leaving
/// PRESENT for RENDER_TARGET anywhere, or, in the list being scanned, any swapchain buffer
/// transition or a plane-like release.) Everything else is forwarded untouched.
pub fn batch_relevant(
    list: usize,
    scan_list: usize,
    batch: impl Iterator<Item = Transition>,
    mut is_backbuffer: impl FnMut(usize) -> bool,
) -> bool {
    let in_scan = list != 0 && list == scan_list;
    for t in batch {
        let bb = is_backbuffer(t.resource);
        if bb && (is_present_to_rt(&t) || in_scan) {
            return true;
        }
        if in_scan && is_plane_release(&t) {
            return true;
        }
    }
    false
}

/// Scan state: the command list that started a composite, how many planes it released since,
/// and whether the swapchain buffer has left RENDER_TARGET in it (the composite is done).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ScanState {
    pub list: usize,
    pub bb_left_rt: bool,
    pub next_plane: u32,
}

/// A plane found in a barrier batch: its index (0 = first released) and position in the batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoundPlane {
    pub plane: u32,
    pub batch_index: usize,
    pub resource: usize,
    pub desc: PlaneDesc,
}

/// What one batch added to the scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ScanOut {
    pub planes: [Option<FoundPlane>; 2],
    /// The whole signature is complete in this list: buffer PRESENT -> RT, two plane releases,
    /// buffer leaving RT. Only confirmed composites count towards creating the mod's textures.
    pub confirmed: bool,
}

/// Feeds one `ResourceBarrier` batch of `list` through the scan, barrier by barrier. The Darner
/// signature, inside one list: a swapchain buffer PRESENT -> RENDER_TARGET, then (in a later
/// batch, after the composite draw) two wide 2D textures shader-resource -> RENDER_TARGET, and
/// the buffer leaving RENDER_TARGET (measured: right after the planes). Planes are reported as
/// they are released (the copy has to be recorded before that barrier runs); `confirmed` comes
/// once the whole signature is there. Anything else yields nothing.
pub fn scan_batch(
    state: &mut ScanState,
    list: usize,
    batch: &[Transition],
    mut is_backbuffer: impl FnMut(usize) -> bool,
    mut desc_of: impl FnMut(usize) -> Option<PlaneDesc>,
) -> ScanOut {
    let mut out = ScanOut::default();
    if list == 0 {
        return out;
    }
    let mut n = 0usize;
    let mut started_here = false;
    for (i, t) in batch.iter().enumerate() {
        let bb = is_backbuffer(t.resource);
        if bb && is_present_to_rt(t) {
            *state = ScanState {
                list,
                bb_left_rt: false,
                next_plane: 0,
            };
            out = ScanOut::default();
            n = 0;
            started_here = true;
            continue;
        }
        if state.list != list {
            continue;
        }
        if bb {
            if t.before & RS_RENDER_TARGET != 0 && t.after & RS_RENDER_TARGET == 0 {
                state.bb_left_rt = true;
            }
        } else if !started_here && state.next_plane < 2 && is_plane_release(t) {
            if let Some(desc) = desc_of(t.resource) {
                out.planes[n] = Some(FoundPlane {
                    plane: state.next_plane,
                    batch_index: i,
                    resource: t.resource,
                    desc,
                });
                n += 1;
                state.next_plane += 1;
            }
        }
        if state.next_plane >= 2 && state.bb_left_rt {
            out.confirmed = true;
            // Done with this composite: a reused list pointer must not match next frame.
            *state = ScanState::default();
            break;
        }
    }
    out
}

fn aspect_close(a: (u32, u32), b: (u32, u32)) -> bool {
    if a.1 == 0 || b.1 == 0 {
        return false;
    }
    let (ra, rb) = (a.0 as f32 / a.1 as f32, b.0 as f32 / b.1 as f32);
    (ra - rb).abs() <= rb * 0.02
}

/// Final check on a pair of planes before the mod ever copies them: both full-frame pictures
/// with the swapchain's aspect, the scene no bigger than the HUD, and not the same texture size
/// and format as something that could not be a scene (both 4-byte formats is already checked).
pub fn validate_pair(scene: PlaneDesc, hud: PlaneDesc, backbuffer: (u32, u32)) -> bool {
    aspect_close((scene.width, scene.height), backbuffer)
        && aspect_close((hud.width, hud.height), backbuffer)
        && scene.width <= hud.width
        && scene.height <= hud.height
}

/// Which captured plane is the scene and which the HUD: `(scene, hud)` plane indices. Plane
/// order decides (0 = scene), except when only plane 1 has the backbuffer's size: the scene is
/// the plane the size of the picture, the HUD is often drawn at a higher resolution.
pub fn assign_roles(p0: PlaneDesc, p1: PlaneDesc, backbuffer: (u32, u32)) -> (usize, usize) {
    let is_bb = |p: PlaneDesc| (p.width, p.height) == backbuffer;
    if is_bb(p1) && !is_bb(p0) {
        (1, 0)
    } else {
        (0, 1)
    }
}

/// Which path the eyes use, frame by frame, and when to log a switch.
#[derive(Clone, Copy, Debug, Default)]
pub struct PathTracker {
    misses: u32,
    active: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathEvent {
    None,
    /// First captured composite (or the first after a fallback).
    Activated,
    /// No composite for `NO_COMPOSITE_FALLBACK_FRAMES` Presents.
    FellBack,
}

impl PathTracker {
    pub const fn new() -> Self {
        Self {
            misses: 0,
            active: false,
        }
    }

    pub fn on_present(&mut self, captured_this_frame: bool) -> PathEvent {
        if captured_this_frame {
            self.misses = 0;
            if !self.active {
                self.active = true;
                return PathEvent::Activated;
            }
            return PathEvent::None;
        }
        self.misses = self.misses.saturating_add(1);
        if self.active && self.misses >= NO_COMPOSITE_FALLBACK_FRAMES {
            self.active = false;
            return PathEvent::FellBack;
        }
        PathEvent::None
    }

    /// The HUD layer is the current path (the Peek panels stay off).
    pub fn active(&self) -> bool {
        self.active
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BB: usize = 0xB0;
    const BB2: usize = 0xB1;
    const SCENE: usize = 0x100;
    const HUD: usize = 0x200;
    const OTHER: usize = 0x300;
    const LIST: usize = 0x1000;
    const LIST2: usize = 0x2000;

    fn t(resource: usize, before: u32, after: u32) -> Transition {
        Transition {
            resource,
            subresource: ALL_SUBRESOURCES,
            before,
            after,
        }
    }

    fn desc(res: usize) -> Option<PlaneDesc> {
        match res {
            SCENE => Some(PlaneDesc {
                format: 28,
                width: 1920,
                height: 1080,
            }),
            HUD => Some(PlaneDesc {
                format: 28,
                width: 3840,
                height: 2160,
            }),
            _ => None,
        }
    }

    std::thread_local! {
        static CONFIRMED: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
    }

    fn confirmed() -> u32 {
        CONFIRMED.with(|c| c.replace(0))
    }

    fn is_bb(res: usize) -> bool {
        res == BB || res == BB2
    }

    /// Like the hook: the prefilter first (with the scan's list), then the scan.
    fn feed(state: &mut ScanState, seq: &[(usize, &[Transition])]) -> Vec<FoundPlane> {
        let mut found = Vec::new();
        for (list, batch) in seq {
            if !batch_relevant(*list, state.list, batch.iter().copied(), is_bb) {
                continue;
            }
            let o = scan_batch(state, *list, batch, is_bb, desc);
            for p in o.planes.into_iter().flatten() {
                found.push(p);
            }
            if o.confirmed {
                CONFIRMED.with(|c| c.set(c.get() + 1));
            }
        }
        found
    }

    /// The sequence measured on Darner (2026-12-10 Diagnose log), one barrier per call.
    #[test]
    fn darner_composite_finds_scene_then_hud() {
        let mut s = ScanState::default();
        confirmed();
        let found = feed(
            &mut s,
            &[
                (LIST, &[t(BB, RS_COMMON_PRESENT, RS_RENDER_TARGET)]),
                (
                    LIST,
                    &[t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)],
                ),
                (LIST, &[t(HUD, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)]),
                (LIST, &[t(BB, RS_RENDER_TARGET, 0x400)]),
                (LIST, &[t(BB, 0x400, RS_COMMON_PRESENT)]),
            ],
        );
        assert_eq!(found.len(), 2);
        assert_eq!((found[0].plane, found[0].resource), (0, SCENE));
        assert_eq!((found[1].plane, found[1].resource), (1, HUD));
        assert_eq!(found[1].desc.width, 3840);
        assert_eq!(confirmed(), 1);
        assert_eq!(s, ScanState::default(), "scan resets once confirmed");
    }

    /// The buffer leaving RT before the planes (one batch) is the same signature.
    #[test]
    fn buffer_leaving_rt_first_also_confirms() {
        let mut s = ScanState::default();
        confirmed();
        let found = feed(
            &mut s,
            &[
                (LIST, &[t(BB, RS_COMMON_PRESENT, RS_RENDER_TARGET)]),
                (LIST, &[t(BB, RS_RENDER_TARGET, 0x400)]),
                (
                    LIST,
                    &[t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)],
                ),
                (LIST, &[t(HUD, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)]),
            ],
        );
        assert_eq!(found.len(), 2);
        assert_eq!(confirmed(), 1);
    }

    #[test]
    fn both_planes_in_one_batch() {
        let mut s = ScanState::default();
        let found = feed(
            &mut s,
            &[
                (LIST, &[t(BB, RS_COMMON_PRESENT, RS_RENDER_TARGET)]),
                (
                    LIST,
                    &[
                        t(BB, RS_RENDER_TARGET, 0x400),
                        t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET),
                        t(
                            HUD,
                            RS_PIXEL_SHADER_RESOURCE | RS_NON_PIXEL_SHADER_RESOURCE,
                            RS_RENDER_TARGET,
                        ),
                    ],
                ),
            ],
        );
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].batch_index, 1);
        assert_eq!(found[1].batch_index, 2);
    }

    #[test]
    fn no_composite_without_backbuffer_leaving_present() {
        let mut s = ScanState::default();
        // A normal render list: shader-resource -> RT of the same wide textures, no swapchain.
        let found = feed(
            &mut s,
            &[
                (LIST, &[t(OTHER, RS_COMMON_PRESENT, RS_RENDER_TARGET)]),
                (
                    LIST,
                    &[t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)],
                ),
                (LIST, &[t(HUD, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)]),
            ],
        );
        assert!(found.is_empty());
    }

    #[test]
    fn planes_in_another_list_are_ignored() {
        let mut s = ScanState::default();
        let found = feed(
            &mut s,
            &[
                (LIST, &[t(BB, RS_COMMON_PRESENT, RS_RENDER_TARGET)]),
                (LIST, &[t(BB, RS_RENDER_TARGET, 0x400)]),
                (
                    LIST2,
                    &[t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)],
                ),
                (LIST2, &[t(HUD, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)]),
            ],
        );
        assert!(found.is_empty());
        assert_eq!(s.list, LIST);
    }

    #[test]
    fn composite_start_batch_yields_no_planes() {
        let mut s = ScanState::default();
        let found = feed(
            &mut s,
            &[(
                LIST,
                &[
                    t(BB, RS_COMMON_PRESENT, RS_RENDER_TARGET),
                    t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET),
                ],
            )],
        );
        assert!(found.is_empty());
        assert_eq!(
            s,
            ScanState {
                list: LIST,
                bb_left_rt: false,
                next_plane: 0
            }
        );
        assert_eq!(confirmed(), 0);
    }

    /// Two wide releases without the buffer ever leaving RT in that list never confirm, so the
    /// mod would never create its textures for them.
    #[test]
    fn planes_without_the_buffer_leaving_rt_never_confirm() {
        let mut s = ScanState::default();
        confirmed();
        let found = feed(
            &mut s,
            &[
                (LIST, &[t(BB, RS_COMMON_PRESENT, RS_RENDER_TARGET)]),
                (
                    LIST,
                    &[t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)],
                ),
                (LIST, &[t(HUD, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)]),
                (LIST2, &[t(BB, RS_RENDER_TARGET, RS_COMMON_PRESENT)]),
            ],
        );
        assert_eq!(found.len(), 2);
        assert_eq!(confirmed(), 0);
    }

    /// A LARP-like frame end: the runtime copies its picture into the swapchain buffer and draws
    /// an overlay on it, with ordinary wide render targets released around it. No planes.
    #[test]
    fn copy_then_overlay_frame_end_yields_nothing() {
        let mut s = ScanState::default();
        let found = feed(
            &mut s,
            &[
                (
                    LIST,
                    &[t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)],
                ),
                (LIST, &[t(BB, RS_COMMON_PRESENT, 0x400)]),
                (LIST, &[t(HUD, RS_RENDER_TARGET, 0x800)]),
                (LIST, &[t(BB, 0x400, RS_RENDER_TARGET)]),
                (LIST, &[t(HUD, 0x800, RS_RENDER_TARGET)]),
                (LIST, &[t(BB, RS_RENDER_TARGET, RS_COMMON_PRESENT)]),
                (
                    LIST,
                    &[t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)],
                ),
            ],
        );
        assert!(
            found.is_empty(),
            "PRESENT -> COPY_DEST is not the composite start"
        );
        assert_eq!(confirmed(), 0);
    }

    #[test]
    fn prefilter_keeps_the_composite_steps_and_drops_the_rest() {
        let ts = |v: &[Transition]| v.to_vec().into_iter();
        // Composite start, from any list.
        assert!(batch_relevant(
            LIST,
            0,
            ts(&[t(BB, RS_COMMON_PRESENT, RS_RENDER_TARGET)]),
            is_bb
        ));
        // The buffer leaving RT counts only in the scanned list.
        assert!(batch_relevant(
            LIST,
            LIST,
            ts(&[t(BB, RS_RENDER_TARGET, 0x400)]),
            is_bb
        ));
        assert!(!batch_relevant(
            LIST2,
            LIST,
            ts(&[t(BB, RS_RENDER_TARGET, 0x400)]),
            is_bb
        ));
        // Plane-like releases only in the scanned list.
        assert!(batch_relevant(
            LIST,
            LIST,
            ts(&[t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)]),
            is_bb
        ));
        assert!(!batch_relevant(
            LIST,
            0,
            ts(&[t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)]),
            is_bb
        ));
        // Ordinary barriers never pass.
        assert!(!batch_relevant(
            LIST,
            LIST,
            ts(&[t(OTHER, RS_RENDER_TARGET, RS_PIXEL_SHADER_RESOURCE)]),
            is_bb
        ));
    }

    #[test]
    fn pair_validation() {
        let bb = (1920, 1080);
        let scene = PlaneDesc {
            format: 28,
            width: 1920,
            height: 1080,
        };
        let hud = PlaneDesc {
            format: 28,
            width: 3840,
            height: 2160,
        };
        assert!(validate_pair(scene, hud, bb));
        assert!(validate_pair(scene, scene, bb));
        assert!(validate_pair(
            PlaneDesc {
                width: 1280,
                height: 720,
                ..scene
            },
            hud,
            (2560, 1440)
        ));
        assert!(!validate_pair(hud, scene, bb), "scene bigger than the HUD");
        assert!(
            !validate_pair(
                scene,
                PlaneDesc {
                    width: 2048,
                    height: 2048,
                    ..hud
                },
                bb
            ),
            "square"
        );
        assert!(
            !validate_pair(
                PlaneDesc {
                    width: 1920,
                    height: 1200,
                    ..scene
                },
                hud,
                bb
            ),
            "16:10"
        );
    }

    #[test]
    fn small_mixed_state_and_subresource_barriers_are_not_planes() {
        let mut s = ScanState::default();
        let small = 0x400usize;
        let found = feed(
            &mut s,
            &[
                (LIST, &[t(BB2, RS_COMMON_PRESENT, RS_RENDER_TARGET)]),
                (LIST, &[t(BB2, RS_RENDER_TARGET, 0x400)]),
                // Too small (desc_of returns None for unknown resources).
                (
                    LIST,
                    &[t(small, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)],
                ),
                // Mixed source state (copy source + shader resource).
                (
                    LIST,
                    &[t(SCENE, RS_PIXEL_SHADER_RESOURCE | 0x800, RS_RENDER_TARGET)],
                ),
                // Not to render target.
                (LIST, &[t(SCENE, RS_PIXEL_SHADER_RESOURCE, 0x400)]),
                // A mip other than 0.
                (
                    LIST,
                    &[Transition {
                        resource: SCENE,
                        subresource: 3,
                        before: RS_PIXEL_SHADER_RESOURCE,
                        after: RS_RENDER_TARGET,
                    }],
                ),
            ],
        );
        assert!(found.is_empty());
        assert_eq!(s.next_plane, 0);
    }

    #[test]
    fn a_third_wide_release_is_ignored() {
        let mut s = ScanState::default();
        let found = feed(
            &mut s,
            &[
                (LIST, &[t(BB, RS_COMMON_PRESENT, RS_RENDER_TARGET)]),
                (LIST, &[t(BB, RS_RENDER_TARGET, 0x400)]),
                (
                    LIST,
                    &[
                        t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET),
                        t(HUD, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET),
                        t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET),
                    ],
                ),
                (LIST, &[t(HUD, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)]),
            ],
        );
        assert_eq!(found.len(), 2);
    }

    #[test]
    fn each_frame_rearms_on_the_next_composite() {
        let mut s = ScanState::default();
        let frame: [(usize, &[Transition]); 4] = [
            (LIST, &[t(BB, RS_COMMON_PRESENT, RS_RENDER_TARGET)]),
            (LIST, &[t(BB, RS_RENDER_TARGET, 0x400)]),
            (
                LIST,
                &[t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)],
            ),
            (LIST, &[t(HUD, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)]),
        ];
        assert_eq!(feed(&mut s, &frame).len(), 2);
        // Same list pointer reused for normal work next frame: nothing until a new composite.
        assert!(feed(&mut s, &frame[1..]).is_empty());
        let frame2: [(usize, &[Transition]); 4] = [
            (LIST2, &[t(BB2, RS_COMMON_PRESENT, RS_RENDER_TARGET)]),
            (LIST2, &[t(BB2, RS_RENDER_TARGET, 0x400)]),
            (
                LIST2,
                &[t(SCENE, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)],
            ),
            (LIST2, &[t(HUD, RS_PIXEL_SHADER_RESOURCE, RS_RENDER_TARGET)]),
        ];
        assert_eq!(feed(&mut s, &frame2).len(), 2);
    }

    #[test]
    fn plane_desc_validation() {
        let good = TexDesc {
            dimension: RESOURCE_DIMENSION_TEXTURE2D,
            width: 3840,
            height: 2160,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
        };
        assert_eq!(
            plane_desc(&good),
            Some(PlaneDesc {
                format: 28,
                width: 3840,
                height: 2160
            })
        );
        assert!(
            plane_desc(&TexDesc {
                dimension: 4,
                ..good
            })
            .is_none(),
            "3D texture"
        );
        assert!(
            plane_desc(&TexDesc {
                sample_count: 4,
                ..good
            })
            .is_none(),
            "MSAA"
        );
        assert!(
            plane_desc(&TexDesc {
                depth_or_array_size: 2,
                ..good
            })
            .is_none(),
            "array"
        );
        assert!(
            plane_desc(&TexDesc { format: 10, ..good }).is_none(),
            "FP16"
        );
        assert!(
            plane_desc(&TexDesc { format: 40, ..good }).is_none(),
            "depth"
        );
        assert!(
            plane_desc(&TexDesc {
                width: 1024,
                ..good
            })
            .is_none(),
            "small"
        );
        assert!(
            plane_desc(&TexDesc {
                width: 1 << 33,
                ..good
            })
            .is_none(),
            "huge"
        );
        assert!(
            plane_desc(&TexDesc { format: 87, ..good }).is_some(),
            "BGRA8"
        );
    }

    #[test]
    fn pack_roundtrip() {
        let p = PlaneDesc {
            format: 91,
            width: 3840,
            height: 2160,
        };
        assert_eq!(PlaneDesc::unpack(p.pack()), Some(p));
        assert_eq!(PlaneDesc::unpack(0), None);
    }

    #[test]
    fn roles_follow_order_with_backbuffer_size_tiebreak() {
        let scene = PlaneDesc {
            format: 28,
            width: 1920,
            height: 1080,
        };
        let hud = PlaneDesc {
            format: 28,
            width: 3840,
            height: 2160,
        };
        assert_eq!(assign_roles(scene, hud, (1920, 1080)), (0, 1));
        assert_eq!(assign_roles(hud, scene, (1920, 1080)), (1, 0));
        assert_eq!(assign_roles(scene, scene, (1920, 1080)), (0, 1));
        assert_eq!(assign_roles(hud, hud, (1920, 1080)), (0, 1));
    }

    #[test]
    fn path_falls_back_after_60_missed_frames() {
        let mut p = PathTracker::default();
        assert!(!p.active());
        for _ in 0..200 {
            assert_eq!(
                p.on_present(false),
                PathEvent::None,
                "never detected: no events"
            );
        }
        assert_eq!(p.on_present(true), PathEvent::Activated);
        assert!(p.active());
        for _ in 0..NO_COMPOSITE_FALLBACK_FRAMES - 1 {
            assert_eq!(p.on_present(false), PathEvent::None);
            assert!(
                p.active(),
                "a few missed frames do not bring the panels back"
            );
        }
        assert_eq!(p.on_present(false), PathEvent::FellBack);
        assert!(!p.active());
        assert_eq!(p.on_present(true), PathEvent::Activated);
    }
}
