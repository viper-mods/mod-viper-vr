# Changelog

## v0.3.19

- **Fixed: double presses in mod menus.** With several mods installed, one tap of an arrow key,
  Enter, the D-pad or A / Cross could count twice (moving two rows, or selecting and then closing
  the menu). Built on VIper 08494111, which stops the controller copy that older mods needed from
  being read a second time; one updated mod with a menu fixes it for every mod menu.

## v0.3.18

- **New controller chord: View + D-pad down** (hold it, 600 ms) opens the mod menus, instead of L3 + R3, which also is the game's focus mode. Change it with `pad_menu_chord` under `[viper]` in this mod's settings (for example `"L3+R3"` for the old one), and `pad_menu_hold_ms` for the hold time. Every mod uses the same chord. Arrow keys and controller buttons count once in menus. New: `game_language` under `[viper]` runs the game in any of its 13 languages, Japanese included (VIper 3b3fe10f).

## v0.3.17

- **Comfort Screen: the whole picture on a smaller part of your view.** New menu row
  **Comfort Screen** (Off / 90% / 80% / 70%, default Off). It fits the whole game picture,
  aspect kept, into that share of your headset's view, centred, with black around it, like a
  big screen in front of you. The picture's corners, and with them a HUD that is part of the
  picture (LarpCity), come inside the comfortable view. Use it with **HUD Inset** (70% inset
  plus an 80-90% Comfort Screen puts the minimap and the top-right corner well inside the
  view). The picture no longer turns exactly 1:1 with your head, which some people find less
  comfortable: start at 90%. With True Size the picture is only ever made smaller, never
  larger. Both eyes get the same angles, so the 3D depth does not change.
- **HUD Distance** (1.0 / 1.5 / 2.5 / 4.0 m, default 1.5 m as before): how far away the HUD
  Layer (Darner) and the HUD Panels float. They keep the same size in your view (HUD Size),
  only the depth your eyes focus on changes; the headset draws each eye's view of it, so the
  stereo depth is right at every distance. Farther is easier on the eyes.
- **HUD Placement: Follow Slowly.** The HUD follows your head a little behind it, so small
  head movements no longer shake it; a real turn brings it along at once. Follow Head and
  Fixed Ahead are unchanged.
- Not done, on purpose: squeezing only the outer band of the picture (a non-uniform shrink)
  would keep the centre 1:1 but bend the picture's edges as you turn your head, a known cause
  of motion sickness, so it is not offered. On LarpCity the HUD cannot be moved on its own (it
  is drawn into the finished picture), so Comfort Screen and HUD Inset are the way there.
- Thanks to bobinson for the feedback.

## v0.3.16

- **HUD Inset: the game's HUD comes in from the edges, on every runtime.** With True Size the
  minimap, notifications, help text and subtitles sat at the corners of the picture, outside the
  comfortable view. The new menu row **HUD Inset** uses the game's own Safe Zone (the setting the
  game's Display menu offers from 93% to 100%) and sets it to **75%** while VR is on, so the game
  lays out its HUD 12.5% in from each edge. Choices: Game / 90% / 80% / 75% (default) / 70%
  (70% is the smallest the game itself accepts). Nothing is drawn, copied or captured: it is the
  game's own layout, so it works the same on LarpCity, Darner and VIctory.
- Your own Safe Zone comes back when VR is turned off, when you pick Game, when the mod unloads,
  and at the next start if the game closed while VR was on (the mod keeps your value in its own
  settings until the game has it again). Measured: the change does not go into the game's
  settings file.
- The change goes through the game's settings manager, the same call the game's settings pages
  make, so the HUD re-lays itself out at once. The mod touches nothing unless the game build,
  the settings manager and the safe-zone setting all match what was measured, and it waits while
  another settings change is pending.
- Thanks to bobinson for the feedback on the HUD. The settings-manager entry point follows
  LarpCity (GPL-3.0-or-later), which changes the title's settings the same way. Ideas only; no
  code was copied.

## v0.3.15

- **Controller menus work alongside every other mod**: **L3 + R3** opens the newest mod's "VIper Mods" picker even when older mods are installed, and while any mod menu is open the game gets no controller or menu-key input at all (B no longer punches, D-pad up no longer opens the phone) until you let go of the buttons. Native DualSense under every runtime, LARP included (VIper 707533a1).

## v0.3.14

- **Controller menus**: this mod's menu now works with a controller, a native DualSense included. Press **L3 + R3** to open it (with several mods, pick it in the "VIper Mods" list); the D-pad or left stick moves, A / Cross selects, B / Circle goes back, LB / RB change pages, and L3 + R3 closes it. `[viper] pad_menu = false` in its settings turns this off (VIper aa18256e).

## v0.3.13

- **Smooth again on runtimes without a HUD plane (LARP, and others).** 0.3.11 kept looking for
  the HUD plane after it had given up and gone back to the HUD Panels, and the HUD Layer: Diagnose
  left its draw and copy hooks on every game command list after it finished. Now, when no HUD
  plane shows up in the first 60 frames, the mod stops looking and takes its hook off the game's
  barriers, so that path costs what 0.3.9 did. It looks again only when the game's swapchain or the
  HUD Layer setting changes, or a Diagnose starts. Diagnose removes its extra hooks when it ends,
  and HUD Layer Off takes the barrier hook out too. Darner, where the HUD plane is found, is
  unchanged.
- The mod log gets one timing line every 10 seconds (`viper-vr[perf]`: presents per second, frame
  interval, the mod's own time per frame, headset frames, submits per frame, which hooks are in),
  so slowdowns can be compared between runtimes and versions.
- LARP: the HUD Layer cannot work there. LARP draws the HUD into the finished picture with one draw
  of the game's own, so there is no separate HUD picture to take. LARP keeps the HUD Panels.

## v0.3.12

- **Hooks for motion-controller add-ons.** VIper VR can now share its OpenXR session with the
  separate VIper VR Motion Controls add-on (Quest / Touch controllers, hand-aimed guns), so the
  game never opens a second session. VIper VR itself stays an Xbox / PlayStation controller mod:
  without the add-on nothing changes. Only when the add-on asks does VIper VR create an action
  set for the hand controllers and pass their state on (export `motion.attach`).

## v0.3.11

- **HUD Layer (experimental, needs a headset check).** On runtimes that keep the HUD apart from
  the picture, the mod now takes the two layers before they are blended: your eyes get the 3D
  picture without any HUD, and the HUD (minimap, help text, money, subtitles, menus, fades) floats
  in front of you as one see-through layer, with only the HUD's own pixels visible. HUD Size sets
  its width and HUD Placement (Follow Head / Fixed Ahead) where it stays. Measured on Darner: the
  captured layers blend back into the game's picture exactly. Not yet seen in a headset, so please
  tell us how it looks.
- New menu row **HUD Layer**: **Auto** (default) uses the HUD layer when the runtime has one;
  **Off** keeps the 0.3.10 behaviour. If no HUD layer shows up for 60 frames (other runtimes:
  LarpCity, VIctory and ReVIctory have not been measured yet), the mod keeps the picture as before
  and the HUD Panels (Peek / Always / Off) work as in 0.3.10. The mod only touches a frame when
  the runtime's whole end-of-frame pattern matches what was measured on Darner, ten frames in a
  row; anything else is left exactly as it was. The mod log says which path is active.
- **Diagnose**, for runtimes we could not measure: off by default, runs only when you pick it in
  the HUD Layer row (or set `vr.hud_layer = diagnose` in the mod's settings). For a few seconds it
  writes how the runtime draws the end of its frame (texture sizes, formats, the order of the
  GPU state changes, draw counts) to the mod log, then goes back to Auto. Diagnose writes a text
  log only; no screenshots or images are ever taken or uploaded. You decide whether to send the
  log.
- Cost: two GPU copies per frame (the two layers), recorded in the runtime's own command list,
  plus the HUD copy next to the eye copies. No extra waits.
- Thanks to bobinson for testing in a headset and for the feedback on the diagnose.

## v0.3.10

- **The HUD panels no longer cover your view.** In 0.3.9 the four HUD panels were always on, even
  when the game had faded its HUD out, and each one was a solid copy of that part of the picture
  (scene and all), so they hid a large part of the view. The new menu row **HUD Panels** replaces
  **HUD in View**:
  - **Peek** (default): the panels show for 6 seconds when you ask the game for its HUD with its
    own show-HUD button (D-pad Down, `INPUT_HUD_SPECIAL`), or press the new `hud_peek` action
    (unbound; bind it in Key Bindings). The rest of the time the view is clear.
  - **Always**: the 0.3.9 behaviour.
  - **Off**: no panels.
  The 0.3.9 setting is not carried over, so everyone starts on Peek. HUD Size, HUD Placement,
  Screen View and True Size are unchanged. While no panels are shown, the mod no longer copies the
  picture for them, which saves one full-frame copy per frame.
- Not in this release: showing only the HUD's own pixels (with the scene see-through around them).
  The mod only sees the finished picture, where the HUD is already blended into the scene. Getting
  the HUD on its own means catching the game's interface layer before it is blended, inside the
  D3D12 command lists, and that step is named differently under each runtime; it needs testing on
  a PC with the game before it can ship.
- Thanks to bobinson for testing 0.3.9 in a headset and for the screenshots. The idea of taking the
  interface before the game blends it follows LarpCity VR (larp-vr by egalitechnology,
  GPL-3.0-or-later). Ideas only; no code was copied.

## v0.3.9

- **HUD in View.** In normal play (not Screen View) the minimap, notifications, help text and
  tips, money / weapon / wanted level and subtitles are now shown as panels inside your view, so
  you no longer have to look at the edges of the picture (where the headset could not show them).
  The 3D scene keeps its True Size; the panels are copies of those parts of the game picture,
  laid out like the game's own HUD but closer to the centre. The weapon wheel is in the middle
  of the picture and was already visible. New menu rows: **HUD in View** (on by default),
  **HUD Size** (Small 45°, Medium 55°, Large 65° wide; larger is easier to read) and
  **HUD Placement** (Follow Head, or Fixed Ahead, which Recenter moves to where you look).
  Screen View is unchanged.
- Head Camera on Bikes is unchanged.
- Thanks to bobinson for the report. LarpCity VR (larp-vr by egalitechnology,
  GPL-3.0-or-later) draws the HUD separately from the scene inside its own D3D12 layer; this
  mod only sees the finished picture, so it shows the HUD parts of that picture as panels
  instead. Ideas only; no code was copied.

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
