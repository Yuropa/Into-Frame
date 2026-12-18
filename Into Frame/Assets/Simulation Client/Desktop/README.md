# Bundle test bed (desktop)

Walk or fly round a scene bundle with its physics, and switch bundles, without a headset.
Uncompiled when written (no Unity on the machine it was written on).

## Run it

1. Open `Assets/Scenes/BundleTest.unity` and press Play. It holds one object, `Bundle Test`
   (`BundleTestBootstrap`), which creates the `BundleSceneLoader` (physics on), a camera with
   `DesktopFlyController`, and the overlay (`BundleTestOverlay`), then loads **Start Bundle**
   (the published Paris by default). The bundle brings its own sun; the scene needs no light.
2. The camera starts at the bundle's capture camera (position, heading, field of view), as
   the web viewer does, in walk mode: it keeps the capture camera's height above the terrain.

## Controls (F1 shows them in the game)

| | keyboard / mouse | gamepad |
|---|---|---|
| move (within 2.5 m of the start: **Roam Radius M** on the camera, 0 for no limit) | WASD | left stick |
| look | arrow keys, right-drag or middle-drag, or C to capture the mouse (Esc frees it) | right stick |
| up / down (walking: eye height) | E or Space / Q or Ctrl | A / B |
| fast | Shift; mouse wheel scales the speed | left stick press |
| walk / fly | F | right stick press |
| reset to capture camera; photo / walk FOV | R; V | |
| push, poke the water | left click (at the crosshair when captured) | right trigger |
| grab and carry | hold right click on it | left trigger |
| throw a rock / harder | T / Shift+T | Y / left stick pressed + Y |
| wind slower / faster, turn | `[` `]`, `,` `.` | D-pad |
| gust, calm / restore | G, H | right / left shoulder |
| scene picker | Tab | Start: next scene |
| the original picture over the scene | P | |
| sound off / on | M | |
| help | F1 | Select |

The controls are drawn in the website's style (`SiteGui.cs`), each with its key beside it; the key
lights while it is pressed. The bar at the top has **Scenes**, **Reset boats** (B; shown when the water
moves boats: each goes back to its moorings or the start of its course), **Original** (the photograph the scene
was made from, laid over it from where it was taken, with a slider to fade it), **Sound** with its
volume, and **Help**. The wind's card is at the bottom left: drag the dial's arrow to where the wind
should blow (up is the way you face), the slider for its speed, then **Gust** and **Calm**.
The keys work the same controls. While the mouse is captured (C) they show but do not answer it; Esc frees it.
Help also shows walk / fly and the physics version and counts.

## A local bundle

Tab opens the picker. Type a folder path (the directory holding `manifest.json`, e.g.
`C:\...\Into-Frame\docs\viewer\scenes\paris` or a `scratch/phys/bundles/<slug>` folder) or a
URL, and press Load. When the repo's `docs/viewer/scenes` is next to the Unity project, a tick
box loads the seven scenes from there instead of GitHub Pages. To start on a local bundle, set
**Start Bundle** on `Bundle Test`. **Dynamic Below Kg** (e.g. 500) loosens light objects
the scene's physics says nothing about (what it calls fixed stays fixed); **Physics Debug** shows the wind and water maps.

## Builds

The bundle shaders are found by name, so a player build needs them in Always Included
Shaders. `Desktop/Editor/BundleShaderIncluder.cs` adds them before every build (or now:
menu **Into Frame > Include Bundle Shaders In Builds**). `BundleTest` is in the build's scene
list after `SampleScene`; untick SampleScene (or move BundleTest to the top) for a desktop build.
