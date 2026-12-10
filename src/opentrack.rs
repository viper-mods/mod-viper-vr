//! Non-blocking OpenTrack UDP head-tracking receiver (`127.0.0.1:4242`).
//!
//! Resolves `LoadLibraryW` and `GetProcAddress` from `kernelbase.dll`/`kernel32.dll` via PEB
//! (`viper_rt::win32::resolve_proc`), loads `ws2_32.dll` dynamically (zero static Windows imports),
//! and binds a non-blocking IPv4 UDP socket on `127.0.0.1:4242`.
//!
//! OpenTrack wire format: 48 bytes, 6 little-endian IEEE-754 `f64` values:
//! `[x_cm, y_cm, z_cm, yaw_deg, pitch_deg, roll_deg]`.

use viper_rt::math::{wrap_angle, Rotation, Vec3};

/// Standard OpenTrack / FreeTrack-over-UDP port.
pub const OPENTRACK_PORT: u16 = 4242;
/// Packet length in bytes (6 × f64).
pub const PACKET_LEN: usize = 48;
/// Consider the headset tracker disconnected if no packet arrives within this window.
pub const CONNECTED_TIMEOUT_MS: u64 = 1500;
/// Maximum 6DOF positional head lean magnitude per axis (metres) to prevent clipping out of cockpits.
pub const MAX_LEAN_METERS: f32 = 0.45;
/// Maximum datagrams drained per tick so we always track the freshest pose without latency buildup.
const MAX_DRAIN_PER_TICK: usize = 32;

/// Raw decoded 6DOF pose from an OpenTrack UDP datagram.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RawPose {
    /// Lateral head shift in metres (+right).
    pub x_m: f32,
    /// Vertical head shift in metres (+up).
    pub y_m: f32,
    /// Depth head shift in metres (+forward, negated from OpenTrack +Z backward).
    pub z_m: f32,
    /// Yaw in radians (+left / CCW in GTA convention, negated from OpenTrack +yaw right).
    pub yaw_rad: f32,
    /// Pitch in radians (+up).
    pub pitch_rad: f32,
    /// Roll in radians (+right-side down).
    pub roll_rad: f32,
}

/// Processed head-tracking delta relative to the recentered neutral pose.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeadPose {
    /// Local positional lean in metres: `x` right, `y` forward, `z` up.
    pub lean_local: Vec3,
    /// Angular delta in radians (pitch, roll, yaw).
    pub rotation: Rotation,
}

/// Parses a 48-byte OpenTrack UDP payload (`6 × f64` little-endian) into a [`RawPose`].
/// Returns `None` if the slice is shorter than 48 bytes or contains any non-finite value.
pub fn parse_opentrack_packet(buf: &[u8]) -> Option<RawPose> {
    if buf.len() < PACKET_LEN {
        return None;
    }
    let read_f64 = |idx: usize| -> Option<f64> {
        let off = idx * 8;
        let bytes: [u8; 8] = buf[off..off + 8].try_into().ok()?;
        let v = f64::from_le_bytes(bytes);
        v.is_finite().then_some(v)
    };
    let x_cm = read_f64(0)?;
    let y_cm = read_f64(1)?;
    let z_cm = read_f64(2)?;
    let yaw_deg = read_f64(3)?;
    let pitch_deg = read_f64(4)?;
    let roll_deg = read_f64(5)?;

    Some(RawPose {
        x_m: (x_cm * 0.01) as f32,
        y_m: (y_cm * 0.01) as f32,
        z_m: (-z_cm * 0.01) as f32,
        yaw_rad: wrap_angle((-yaw_deg).to_radians() as f32),
        pitch_rad: (pitch_deg.to_radians() as f32).clamp(-1.52, 1.52),
        roll_rad: (roll_deg.to_radians() as f32).clamp(-1.52, 1.52),
    })
}

/// Computes the recentered, sensitivity-scaled [`HeadPose`] from `current` and `zero`.
pub fn relative_pose(current: RawPose, zero: RawPose, sensitivity: f32, enable_lean: bool) -> HeadPose {
    let sens = if sensitivity.is_finite() {
        sensitivity.clamp(0.5, 2.0)
    } else {
        1.0
    };

    let dyaw = wrap_angle(current.yaw_rad - zero.yaw_rad) * sens;
    let dpitch = ((current.pitch_rad - zero.pitch_rad) * sens).clamp(-1.48, 1.48);
    let droll = ((current.roll_rad - zero.roll_rad) * sens).clamp(-1.20, 1.20);

    let lean_local = if enable_lean {
        let dx = (current.x_m - zero.x_m).clamp(-MAX_LEAN_METERS, MAX_LEAN_METERS);
        let dy = (current.z_m - zero.z_m).clamp(-MAX_LEAN_METERS, MAX_LEAN_METERS);
        let dz = (current.y_m - zero.y_m).clamp(-MAX_LEAN_METERS, MAX_LEAN_METERS);
        Vec3::new(dx, dy, dz)
    } else {
        Vec3::ZERO
    };

    HeadPose {
        lean_local,
        rotation: Rotation {
            pitch: dpitch,
            roll: droll,
            yaw: wrap_angle(dyaw),
        },
    }
}

/// Connection state summary for the in-game VR menu.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackerStatus {
    Disabled,
    BindFailed,
    Waiting,
    Connected,
}

#[allow(dead_code)]
impl TrackerStatus {
    pub fn label(self) -> &'static str {
        match self {
            TrackerStatus::Disabled => "Disabled",
            TrackerStatus::BindFailed => "Socket Error",
            TrackerStatus::Waiting => "Waiting :4242",
            TrackerStatus::Connected => "Connected",
        }
    }
}

/// Live OpenTrack UDP receiver state.
pub struct OpenTrackReceiver {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    winsock: Option<win_udp::UdpSocket>,
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    open_stub: bool,
    bind_failed: bool,
    has_packet: bool,
    latest: RawPose,
    zero: RawPose,
    last_packet_ms: u64,
    packet_count: u64,
}

impl Default for OpenTrackReceiver {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenTrackReceiver {
    pub fn new() -> Self {
        Self {
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            winsock: None,
            #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
            open_stub: false,
            bind_failed: false,
            has_packet: false,
            latest: RawPose::default(),
            zero: RawPose::default(),
            last_packet_ms: 0,
            packet_count: 0,
        }
    }

    pub fn is_open(&self) -> bool {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            self.winsock.is_some()
        }
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        {
            self.open_stub
        }
    }

    /// Opens and binds the non-blocking UDP listener on `127.0.0.1:4242` if not already open.
    pub fn ensure_open(&mut self) -> bool {
        if self.is_open() {
            return true;
        }
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            match win_udp::UdpSocket::bind_loopback(OPENTRACK_PORT) {
                Some(sock) => {
                    self.winsock = Some(sock);
                    self.bind_failed = false;
                    true
                }
                None => {
                    self.bind_failed = true;
                    false
                }
            }
        }
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        {
            self.open_stub = true;
            self.bind_failed = false;
            true
        }
    }

    /// Closes the UDP socket cleanly (called on disable or `on_unload`).
    pub fn close(&mut self) {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            if let Some(mut sock) = self.winsock.take() {
                sock.close();
            }
        }
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        {
            self.open_stub = false;
        }
        self.bind_failed = false;
        self.has_packet = false;
        self.last_packet_ms = 0;
    }

    /// Drains pending UDP packets (non-blocking) and updates the latest pose.
    pub fn poll(&mut self, now_ms: u64) {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            let Some(sock) = self.winsock.as_ref() else {
                return;
            };
            let mut buf = [0u8; 128];
            let mut got_any = false;
            for _ in 0..MAX_DRAIN_PER_TICK {
                let n = sock.try_recv(&mut buf);
                if n <= 0 {
                    break;
                }
                let len = n as usize;
                if let Some(pose) = parse_opentrack_packet(&buf[..len]) {
                    if !self.has_packet {
                        // Auto-zero initial heading/position on first packet so the view starts centered.
                        self.zero = pose;
                    }
                    self.latest = pose;
                    self.has_packet = true;
                    self.packet_count = self.packet_count.wrapping_add(1);
                    got_any = true;
                }
            }
            if got_any {
                self.last_packet_ms = now_ms;
            }
        }
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        {
            let _ = now_ms;
        }
    }

    /// Captures the current headset pose as the new recentered neutral origin.
    pub fn recenter(&mut self) {
        if self.has_packet {
            self.zero = self.latest;
        }
    }

    /// Returns whether a valid OpenTrack packet arrived recently.
    pub fn is_connected(&self, now_ms: u64) -> bool {
        self.is_open()
            && self.has_packet
            && now_ms.saturating_sub(self.last_packet_ms) <= CONNECTED_TIMEOUT_MS
    }

    /// Returns the human-readable tracker status for the menu.
    #[allow(dead_code)]
    pub fn status(&self, enabled: bool, now_ms: u64) -> TrackerStatus {
        if !enabled {
            TrackerStatus::Disabled
        } else if self.bind_failed {
            TrackerStatus::BindFailed
        } else if self.is_connected(now_ms) {
            TrackerStatus::Connected
        } else {
            TrackerStatus::Waiting
        }
    }

    /// Returns the current processed head-tracking delta if connected, else `None`.
    pub fn current_pose(&self, now_ms: u64, sensitivity: f32, enable_lean: bool) -> Option<HeadPose> {
        if !self.is_connected(now_ms) {
            return None;
        }
        Some(relative_pose(self.latest, self.zero, sensitivity, enable_lean))
    }
}

impl Drop for OpenTrackReceiver {
    fn drop(&mut self) {
        self.close();
    }
}

// --- Windows x64 PEB-resolved Winsock2 UDP backend -------------------------------------------------

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod win_udp {
    use core::ffi::c_void;
    use viper_rt::win32;

    const AF_INET: i32 = 2;
    const SOCK_DGRAM: i32 = 2;
    const IPPROTO_UDP: i32 = 17;
    const INVALID_SOCKET: usize = !0usize;
    const FIONBIO: i32 = 0x8004_667Eu32 as i32;
    const SOL_SOCKET: i32 = 0xFFFF;
    const SO_REUSEADDR: i32 = 0x0004;

    #[repr(C)]
    struct SockAddrIn {
        sin_family: u16,
        sin_port: u16,
        sin_addr: u32,
        sin_zero: [u8; 8],
    }

    type LoadLibraryWFn = unsafe extern "system" fn(*const u16) -> *const u8;
    type GetProcAddressFn = unsafe extern "system" fn(*const u8, *const u8) -> *const c_void;

    type WsaStartupFn = unsafe extern "system" fn(u16, *mut u8) -> i32;
    type WsaCleanupFn = unsafe extern "system" fn() -> i32;
    type SocketFn = unsafe extern "system" fn(i32, i32, i32) -> usize;
    type BindFn = unsafe extern "system" fn(usize, *const SockAddrIn, i32) -> i32;
    type IoctlSocketFn = unsafe extern "system" fn(usize, i32, *mut u32) -> i32;
    type SetSockOptFn = unsafe extern "system" fn(usize, i32, i32, *const u8, i32) -> i32;
    type RecvFromFn = unsafe extern "system" fn(usize, *mut u8, i32, i32, *mut u8, *mut i32) -> i32;
    type CloseSocketFn = unsafe extern "system" fn(usize) -> i32;

    struct Ws2Api {
        wsa_startup: WsaStartupFn,
        wsa_cleanup: WsaCleanupFn,
        socket: SocketFn,
        bind: BindFn,
        ioctlsocket: IoctlSocketFn,
        setsockopt: SetSockOptFn,
        recvfrom: RecvFromFn,
        closesocket: CloseSocketFn,
    }

    unsafe fn resolve_ws2_sym(
        ws2_base: *const u8,
        get_proc: Option<GetProcAddressFn>,
        name_cstr: &[u8],
        name_str: &str,
    ) -> Option<*const c_void> {
        if let Some(gpa) = get_proc {
            let p = gpa(ws2_base, name_cstr.as_ptr());
            if !p.is_null() {
                return Some(p);
            }
        }
        win32::find_export(ws2_base, name_str)
    }

    unsafe fn resolve_ws2() -> Option<Ws2Api> {
        let load_lib_ptr = win32::resolve_proc("kernel32.dll", "LoadLibraryW")
            .or_else(|| win32::resolve_proc("kernelbase.dll", "LoadLibraryW"))?;
        let load_library_w: LoadLibraryWFn = core::mem::transmute(load_lib_ptr);

        let get_proc: Option<GetProcAddressFn> = win32::resolve_proc("kernel32.dll", "GetProcAddress")
            .or_else(|| win32::resolve_proc("kernelbase.dll", "GetProcAddress"))
            .map(|p| core::mem::transmute(p));

        // UTF-16LE "ws2_32.dll\0"
        const WS2_WIDE: [u16; 11] = [
            b'w' as u16,
            b's' as u16,
            b'2' as u16,
            b'_' as u16,
            b'3' as u16,
            b'2' as u16,
            b'.' as u16,
            b'd' as u16,
            b'l' as u16,
            b'l' as u16,
            0,
        ];

        let ws2_base = win32::find_module("ws2_32.dll").unwrap_or_else(|| load_library_w(WS2_WIDE.as_ptr()));
        if ws2_base.is_null() {
            return None;
        }

        let wsa_startup = resolve_ws2_sym(ws2_base, get_proc, b"WSAStartup\0", "WSAStartup")?;
        let wsa_cleanup = resolve_ws2_sym(ws2_base, get_proc, b"WSACleanup\0", "WSACleanup")?;
        let socket = resolve_ws2_sym(ws2_base, get_proc, b"socket\0", "socket")?;
        let bind = resolve_ws2_sym(ws2_base, get_proc, b"bind\0", "bind")?;
        let ioctlsocket = resolve_ws2_sym(ws2_base, get_proc, b"ioctlsocket\0", "ioctlsocket")?;
        let setsockopt = resolve_ws2_sym(ws2_base, get_proc, b"setsockopt\0", "setsockopt")?;
        let recvfrom = resolve_ws2_sym(ws2_base, get_proc, b"recvfrom\0", "recvfrom")?;
        let closesocket = resolve_ws2_sym(ws2_base, get_proc, b"closesocket\0", "closesocket")?;

        Some(Ws2Api {
            wsa_startup: core::mem::transmute(wsa_startup),
            wsa_cleanup: core::mem::transmute(wsa_cleanup),
            socket: core::mem::transmute(socket),
            bind: core::mem::transmute(bind),
            ioctlsocket: core::mem::transmute(ioctlsocket),
            setsockopt: core::mem::transmute(setsockopt),
            recvfrom: core::mem::transmute(recvfrom),
            closesocket: core::mem::transmute(closesocket),
        })
    }

    pub struct UdpSocket {
        api: Ws2Api,
        sock: usize,
        wsa_started: bool,
    }

    impl UdpSocket {
        pub fn bind_loopback(port: u16) -> Option<Self> {
            unsafe {
                let api = resolve_ws2()?;
                // WSADATA is 408 bytes on x64 Windows; reserve 512 bytes for headroom.
                let mut wsa_data = [0u8; 512];
                if (api.wsa_startup)(0x0202, wsa_data.as_mut_ptr()) != 0 {
                    return None;
                }

                let sock = (api.socket)(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
                if sock == INVALID_SOCKET {
                    let _ = (api.wsa_cleanup)();
                    return None;
                }

                let reuse: u32 = 1;
                let _ = (api.setsockopt)(
                    sock,
                    SOL_SOCKET,
                    SO_REUSEADDR,
                    (&reuse as *const u32) as *const u8,
                    core::mem::size_of::<u32>() as i32,
                );

                let mut nonblocking: u32 = 1;
                if (api.ioctlsocket)(sock, FIONBIO, &mut nonblocking) != 0 {
                    let _ = (api.closesocket)(sock);
                    let _ = (api.wsa_cleanup)();
                    return None;
                }

                let addr = SockAddrIn {
                    sin_family: AF_INET as u16,
                    sin_port: port.to_be(),
                    sin_addr: u32::from_ne_bytes([127, 0, 0, 1]),
                    sin_zero: [0u8; 8],
                };
                if (api.bind)(sock, &addr, core::mem::size_of::<SockAddrIn>() as i32) != 0 {
                    let _ = (api.closesocket)(sock);
                    let _ = (api.wsa_cleanup)();
                    return None;
                }

                Some(Self {
                    api,
                    sock,
                    wsa_started: true,
                })
            }
        }

        pub fn try_recv(&self, buf: &mut [u8]) -> i32 {
            if self.sock == INVALID_SOCKET {
                return -1;
            }
            unsafe {
                (self.api.recvfrom)(
                    self.sock,
                    buf.as_mut_ptr(),
                    buf.len() as i32,
                    0,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                )
            }
        }

        pub fn close(&mut self) {
            if self.sock != INVALID_SOCKET {
                unsafe {
                    let _ = (self.api.closesocket)(self.sock);
                }
                self.sock = INVALID_SOCKET;
            }
            if self.wsa_started {
                unsafe {
                    let _ = (self.api.wsa_cleanup)();
                }
                self.wsa_started = false;
            }
        }
    }
}
