# Changelog

## v0.3.8

- **Head camera on scooters and motorbikes.** In first person on a scooter, motorbike, bicycle,
  quad or open boat, the game puts the camera at chest height. The mod now raises it to the
  rider's eyes (it reads the head bone each frame and lifts only the part of the gap that is more
  than 8 cm). Closed cars, where the camera is already at eye level, are not changed. New menu
  rows: **Head Camera on Bikes** (on by default) and **Bike Eye Height** (-0.10 to +0.10 m).
- **The whole UI can be seen.** New **Screen View**: the full game picture (pause menu, map, phone
  and the HUD in the corners) on a flat screen 2 m in front of you, upright and placed where you
  are looking. Head look pauses while it is up. Turn it on from the menu, or bind the new
  `screen_view` action in Key Bindings. This menu shows on the screen too while it is open (row
  **VR Menu on Screen**, turn it off to see depth and IPD changes live). **Screen Size**: Small,
  Medium or Large (45°, 60°, 75° wide). Recenter also moves the screen in front of you.
- **No more zoomed-in picture.** New **Image Size: True Size (1:1)** (default): the game picture is
  shown at the angle the game rendered it with, so head turns match 1:1 and nothing is magnified.
  Scopes and zoomed cameras (under 30°) still fill the view. **Fill Headset** gives the old look.
- Built on VIper framework 8711262f.
- Thanks to bobinson for the reports. The Screen View and 1:1 image-size ideas follow LarpCity VR
  (larp-vr by egalitechnology, GPL-3.0-or-later), which has "3D Screen" theater sizes and native
  1:1 angular FOV. Ideas only; no code was copied.

## v0.3.7

- **Fix: no more crash when the menu opens.** The previous release was built on a VIper menu change (text that shrinks to fit) that made the game crash with a "device removed" error whenever this mod's menu opened. The menu is back to the VIper 0.2.24 one; your keys and settings are kept (VIper 8711262f).

## v0.3.6

- Built on VIper framework 9d713180: menu text that is too long now shrinks, then ends in "…".
- No change to what the mod does or to its keys.

## v0.3.5

- Repository created from the VIper monorepo (`mods/examples/viper-vr`). Same behaviour as the
  store's v0.3.5.
