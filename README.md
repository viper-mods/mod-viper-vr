# VIper VR (OpenXR)

True OpenXR D3D12 VR for GTA VI (VDXR / Quest / SteamVR)! v0.3.5: new Invert Pitch and Invert Yaw toggles in the mod menu (saved) for headsets where head look feels reversed. v0.3.4: Native First-Person now switches the game's own first-person view directly (no simulated key presses) and adds an adjustable VR First-Person FOV (85-125 deg, default 108 deg). Plus 60-90 Hz Present-locked 6DoF head tracking, adjustable 3D Depth Scale (0.5x-3.0x) & IPD (58-76mm), per-eye render-pose OpenXR ATW + Half-Rate Lockstep / Mono Crisp anti-blur modes, and automatic GTA VI motion-blur/DoF suppression.

Motion controllers (Quest / Touch, hand-aimed guns) live in a separate add-on,
[VIper VR Motion Controls](https://github.com/viper-mods/mod-viper-vr-motion), so this mod stays
purely Xbox / PlayStation controller based. VIper VR only exposes its OpenXR session to it
(`motion.attach`, see `src/motion_input.rs`) and behaves exactly as before without it.

A [VIper](https://github.com/viper-community/viper) mod for GTA VI. Install it from the mod store
in the VIper launcher.

## Building

```sh
rustup target add x86_64-pc-windows-msvc
cargo build --release --locked
```

The DLL is `target/x86_64-pc-windows-msvc/release/viper_vr.dll`.

## Releasing

Bump `version` in `Cargo.toml`, add a `## v<version>` section to `CHANGELOG.md`, and merge the
change into `main` through a pull request. GitHub Actions builds and attests the DLL, and the
VIper marketplace publishes it after its checks. See
[docs/mod-repos.md](https://github.com/viper-community/viper/blob/main/docs/mod-repos.md).

Don't edit `.github/` or `CODEOWNERS`: they come from the VIper template.

## License

GPL-3.0-or-later. See `LICENSE`.

## Credits

- **bobinson** (`@sirbobinson`, [Discord](https://discord.com/users/733819417489702973)) — original VR Challenge request & extensive headset testing
