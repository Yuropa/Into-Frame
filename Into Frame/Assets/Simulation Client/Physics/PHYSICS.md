# Bundle physics in Unity

A dynamic wind field, plants that answer it, a water height field with floating boats, and
rigid bodies, all read from a bundle's `physics` section (`docs/viewer/FORMAT.md`, "physics").
The numbers and the reference implementation are in `server/physics/` (numpy); the compute
shaders here run the same steps. **None of this C# or HLSL has been compiled or run**: it
was written on a machine without Unity. Expect to fix small things on first import; the list
under "If it does not compile" says where they are most likely.

## Turn it on

1. Use a bundle that has a physics section. The published bundles do not yet; these local
   copies do (one per scene): `scratch/phys/bundles/<slug>/` (paris, mount-rainier, shark-fin,
   iceland, irises, san-francisco, impressionist-paris). To add one to any bundle:
   `cd server && python -m physics.bundle <bundle dir> --run ../output/<run id>`.
   New exports get one automatically (`scripts/export-web-scene.py`, `--no-physics` to skip).
2. On the `BundleSceneLoader`, set **Bundle Url** to that folder's full path, keep **Physics**
   ticked, and tick **Physics Debug** for the first runs.
3. Play. The console should print one `[BundlePhysics] wind 128x128 at 1.56 m, N sway
   slice(s), water ...` line. A warning instead means a fallback is in use (see below).

Nothing else needs wiring: the compute shaders load from `Resources/IntoFramePhysics/`, and
the loader creates `BundlePhysics`, `WindGrid` and `WaterGrid` on the bundle's root.

## What to look at first

Start with **Paris** (wind shadows behind the hotel block and trees, a river, five boats) and
**Mount Rainier** (a meadow of flowers and firs, no water).

1. **The maps** (Game view, top left, with Physics Debug on). Left: wind speed from above;
   gust patches should drift downwind and leave dark wakes behind buildings. Right: the
   water's height; rings should spread from the boats and V wakes follow the two under way.
2. **Raise the wind.** Select `wind grid` under the bundle's root and set **Speed Scale** to
   3-5. The scenes' own winds are gentle (0.8-2.4 m/s). Trees and flowers should lean harder
   as a gust patch reaches them and swing back after it, each kind at its own rhythm.
   **Direction Offset Deg** turns the wind; **Sway Gain** scales the lean alone.
3. **Gizmos** (Scene view, or Game view with Gizmos on): cyan arrows are the wind near the
   camera (length = one second of travel); red lines are full mass-spring skeletons on a few
   nearby plants, stepped in the same wind. The instanced plants themselves bend by a cheaper
   stand-in (below), so the red skeleton and the plant under it should move alike.
4. **Boats.** They should sit at their draft, heave and tilt a little on the water under
   them, and the water's mesh should rise and fall (`water grid` > **Displacement** scales it).
5. **Rigid bodies.** No bundle marks anything dynamic yet. Set **Dynamic Below Kg** on the
   loader to 500 before loading: benches, bollards and small rocks become `Rigidbody`s with
   the bundle's mass and friction. They start asleep; push one, or raise the wind
   (`IFWindForce` > **Gain**), or drop one in the river (`IFBuoyancy`).

## What is simulated, and what stands in

| Piece | Where | How |
|---|---|---|
| Wind | `WindGrid` + `WindSim.compute` | 128 x 128 cells over the near 200 m (1.56 m), 30 steps a second: forcing toward base wind x travelling gusts, advection, drag in crowns, solid cells, pressure projection (40 Jacobi sweeps). A log profile gives the speed at a height. |
| Plant sway (instanced) | same compute, `Sway` kernel; `PhysicsCommon.hlsl` `IF_SwayField` | One damped oscillator per wind cell and per kind of plant: its skeleton's first bending mode (frequency, damping, lean per wind speed). The vertex shader bends an instance by its cell's value. Plants in one cell move together but for a per-instance factor. |
| Full skeletons | `SkeletonSim` | The mass-spring integrator itself. Used by the debug view, and by `WindSway.ApplySkeleton` for rigged meshes on the websocket path (nothing calls that yet). |
| Water | `WaterGrid` + `WaterSim.compute` | 256 x 256 cells over the water (1.1-1.6 m), 60 steps a second: virtual-pipe shallow water, wind stress, open edges, a sea's swell, drift with a river's current. It adds to the analytic surface of `Water.shader` (ripples, photographed texture), it does not replace it. |
| Boats | `WaterGrid` bodies (CPU) | Heave, pitch and roll from the water columns under the hull; position along the course stays the bundle's. The hull's weight presses on the grid, which makes the wake. |
| Rigid bodies | `BundlePhysics`, `IFWindForce`, `IFBuoyancy` | Unity's own solver with the bundle's mass, friction and bounce; box colliders (capsules for trunks); wind drag and buoyancy as forces. |

Limits worth knowing before judging it:
- The grids are read back to the CPU a frame late for boats, buoyancy and wind forces.
- Shallow water has no breaking waves or spray, and a wave shorter than about four cells is lost.
- Sway parameters are priors tuned to each scene's existing sway until the video fits arrive
  (`"source": "prior"` in physics.json's `sway.slices`).
- Fixed colliders are made only within 60 m of the capture point (600 at most).
- The bundle's grass is not drawn by this loader, so it does not sway here.

## Fallbacks (each logs one warning)

- No compute shader support, or the `.compute` files not found: the wind is the analytic gust
  pattern on the CPU, plants keep the old sway, the water keeps its analytic surface.
- A grid file missing: wind runs without obstacles; water physics is skipped.
- `physics.json` missing or unreadable: the bundle plays exactly as before.

## If it does not compile

The most likely places, in order:
1. `PhysicsMaterial` (`BundlePhysics.cs`): Unity 6's name; before 6 it was `PhysicMaterial`.
2. `Texture2D.SetPixelData(float[], 0)` and `AsyncGPUReadback.Request(rt, 0,
   TextureFormat.RGBAFloat, cb)` in the two grid components.
3. `Matrix4x4.GetPosition()` (`BundlePhysics.cs`, `BundleSceneLoader.cs`).
4. HLSL: `SAMPLE_TEXTURE2D_ARRAY_LOD` in `PhysicsCommon.hlsl`; typed loads in the compute
   files (`Texture2D<float4>` read with `tex[int2]`, written through `RWTexture2D<float4>`).
5. `Shader.Find("IntoFrame/Physics/DebugField")` returns null in a build unless the shader is in
   Always Included Shaders; the debug maps then draw raw.

To rule the physics out when something else breaks: untick **Physics** on the loader. Every
shader path then takes its old branch (`_IF_WindRect.w` and `_IF_WaterRect.w` stay 0).

## Checking it against the reference

`scripts/physics-preview.py paris --seconds 30` films the numpy reference from above
(`scratch/phys/preview/paris.mp4`): wind speed and skeleton tips on the left, water height
and boats on the right. The Unity maps should look like it. `server/physics/tests/` holds the
checks the reference passes (stability over 60 s, water volume conserved, wave speed, a gust
front's travel time, wind shadow, a skeleton's natural frequency).
