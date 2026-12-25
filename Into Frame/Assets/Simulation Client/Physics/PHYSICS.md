# Bundle physics in Unity

A dynamic wind field, plants that answer it, a water height field with floating boats, and
rigid bodies, all read from a bundle's `physics` section (`docs/viewer/FORMAT.md`, "physics").
The numbers and the reference implementation are in `server/physics/` (numpy); the compute
shaders here run the same steps. **None of this C# or HLSL has been compiled or run**: it
was written on a machine without Unity. Expect to fix small things on first import; the list
under "If it does not compile" says where they are most likely.

## Turn it on

**Quickest:** open `Assets/Scenes/BundleTest.unity` and press Play: a desktop camera, the
physics and its controls, a scene picker (Tab) and a help page (F1). See
`../Desktop/README.md`. The steps below are for a loader in a scene of your own.

1. Use a bundle that has a physics section. The published bundles carry version 1 (wind and
   water, no per-object blocks); version 2 adds the blocks. Local copies (one per scene): `scratch/phys/bundles/<slug>/` (paris, mount-rainier, shark-fin,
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
2. **Raise the wind, then watch a gust cross the trees.** Select `wind grid` under the
   bundle's root. The scenes' own winds are gentle (Paris 2.4 m/s, Mount Rainier 0.8 m/s), and
   at those speeds very little moves, as outdoors. Set **Speed Scale** so the wind is 5-10 m/s
   (Paris: 2-4; Mount Rainier: 6-10) and **Gust Scale** to 2. Stand where you can see a row of
   trees along the wind (Paris: the quay trees) and look for, in this order:
   - a bright patch on the wind map reaching a tree, and that tree's **boughs** swinging out
     and back a moment later while the next tree downwind is still quiet, then the next: the
     front should take about (distance / wind speed) seconds from tree to tree;
   - within one crown, the windward side moving before the lee side, and the outer boughs
     moving more than the ones near the trunk (the crown must not move as one rigid piece);
   - **leaves** shimmering all the time, harder inside the gust;
   - the **trunk** hardly moving: 1-4 cm at its top in 5 m/s, 10-15 cm in 10 m/s. That is
     right for a 15 m tree; the boughs' ends move about 12 cm in 5 m/s and 45 cm in 10 m/s.
   On Mount Rainier the flowers lean as a wave that runs across the meadow with each gust.
   **Crown Gain** and **Flutter Gain** (new) scale the boughs and the leaves alone, **Sway
   Gain** the whole lean, **Direction Offset Deg** turns the wind. If the physical motion is
   too subtle to judge at first, set Crown Gain to 4 and bring it back down afterwards.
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

## Grass

The loader now draws the bundle's grass field (`grass.bin`, FORMAT "grass.bin"), which it did
not before: one instance per tuft (`Graphics.RenderMeshInstanced` in chunks of 1023, each
chunk culled by its own bounds), a template of blades per tuft size, the tuft's colour per
instance, shader `IntoFrame/Bundle/Grass` (`Shaders/Bundle/Grass.shader`). Uncompiled, like
the rest.

- **Wind.** Each blade bends about its own root through `IF_SwayField`, on the sway slice
  named by `manifest.grass.sway` (`grass_field`): the same single-mode response the flowers
  use, so a gust should run through the grass and the flowers together. With the physics off,
  or for tufts outside the wind grid, it is the analytic sway. The console line
  `[BundleSceneLoader] grass: ... bent by the wind field (slice N)` says which.
- **What to look at.** Mount Rainier at Speed Scale 6-10: the meadow grass should lean in
  waves that follow the bright patches of the wind map. If the grass is still while the
  flowers move, the slice was not found (the line says `analytic sway`).
- **Loader fields.** `Draw Grass` (on), `Grass Max Triangles` (2,000,000: the nearest tufts
  are drawn up to this; lower it for a headset, the web viewer uses 500,000 there), `Grass
  Shader` (leave empty in the editor; it is found by name).
- **Builds.** Add `IntoFrame/Bundle/Grass` to Always Included Shaders (or assign it on the
  loader), as for the other bundle shaders.
- **If the grass is one flat colour or black:** the per-instance colour array
  (`_TuftColor`, a `MaterialPropertyBlock` on `RenderParams.matProps`) did not reach the
  shader; that is the first thing to check in the Frame Debugger.

## What is simulated, and what stands in

| Piece | Where | How |
|---|---|---|
| Wind | `WindGrid` + `WindSim.compute` | 128 x 128 cells over the near 200 m (1.56 m), 30 steps a second: forcing toward base wind x travelling gusts, advection, drag in crowns, solid cells, pressure projection (40 Jacobi sweeps). A log profile gives the speed at a height. |
| Plant levels | same compute and shader function; `server/physics/plant.py` | A plant with a crown moves as three levels: the **trunk** mode below (slow, small), the **crown** (a second oscillator per wind cell and kind at the boughs' own frequency, in layers `slices..2 slices - 1` of the sway texture, driven by the wind and by frozen turbulence carried with it) and the leaves' **flutter** (per vertex, no state). A vertex takes the crown's swing by its height over the crown's base and its distance from the stem's axis, and samples the crown layer a little way out along its bough, so a gust is seen passing through a crown. Flowers, grass and saplings have no crown level. |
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
- The bundle's grass is not drawn by this loader, so it does not sway here (the reference
  moves it: `scripts/physics-sideview.py`).
- A large tree's skeleton is its trunk only; the boughs are the crown level, not nodes. Bough
  nodes on a heavy stem no longer blow the integrator up (each bend is held to what a substep
  can carry), but they are still off in the fitted skeletons.
- A crowned plant reads the wind a crown's radius upwind of itself (the arriving air), so its
  own leaves' drag is not counted against it twice. Buildings and other trees still shelter
  it: most of Paris's quay trees stand in the hotel's and each other's lee and move far less
  than an exposed tree. Turn the wind (**Direction Offset Deg**) to see the shelter move.
- Crown and flutter sizes are class priors (3% of a bough's length and 2.5 cm at 5 m/s), scaled
  between a half and double where a clip of the plant was kept. They are not measurements.
- The wind is projected to the gust pattern's own divergence, not to zero: fronts keep their
  strength, and a strong gust can now pile up a little in front of a wall.

## Object blocks, user controls (9 Dec, uncompiled)

A bundle whose `physics.json` is version 2 carries a **physics block** per model
(`objects`; FORMAT "Object blocks"): kind, mass, centre of mass, friction, bounce, drag, wind
area, buoyancy and, for things that bend or hang, a skeleton, each number with its source.
Unity's own engine runs them; only the wind field and the water surface are ours.

| File | What it does |
|---|---|
| `IFPhysicsBlock.cs` | Reads a block: a value, and its source for the Inspector. |
| `IFPhysicsObject.cs` | `kind: rigid` -> `Rigidbody` (mass, centre of mass), collider by the block's word (box, sphere, capsule, convex hull), `PhysicsMaterial` (static and dynamic friction, bounciness). `IFWindForce` takes the block's `cd` and `area_m2` and now resists falls too, so there is a terminal speed. In water: `IFBuoyancy` + `IFWaterSplash`. |
| `IFJointSkeleton.cs` | `kind: skeleton` -> a `Rigidbody` per bone and a `ConfigurableJoint` per joint (slerp drive = the block's spring and damper, swing limit), pins to the world, gravity where the block says so, wind drag per bone. `Bind()` skins the mesh to the bones at run time. A `moored` floater gets a `SpringJoint` tether. |
| `IFWindController.cs` | The user's wind: speed, direction, a gust. Drives `WindGrid.speedScale` and `directionOffsetDeg`, so plants, water, skeletons and rigid bodies all follow. |
| `WaterRipples.cs` + `Resources/IntoFramePhysics/Ripples.compute` | The fine waves (4 cm cells over 20 m inside 16 cm over 80 m) wherever something touches the water; `scripts/test-ripples.py` checks them against the exact solution. |
| `IFBody.cs` | What every loose thing gets, whatever it is: air, water, plants. PhysX does gravity, contacts, friction and bounce. Also material densities and bounce. |
| `IFFloatingBody.cs` | The solid side of a boat: PhysX collides with it, and each contact's impulse goes back to the water grid's body at true size. |
| `IFPlantTouch.cs` | A passing body's momentum, handed to the plants it goes through; each answers in the shader by its own mass, frequency and damping. |
| `IFPlantBreak.cs` | Plants failing in a strong wind, one by one by chance: some snap (the top becomes a loose body), some go over. Numbers from each block's `failure`, else usual ones for soft stems and wood. |
| `IFRock.cs` | The shape and surface of a thrown rock; nothing about how it behaves. |
| `IFInteractor.cs` | Push, grab and throw; a click on the water presses the surface and leaves a ring. |
| `IFWaterSplash.cs` | Spray (Unity particles) and a hard press on the water grid when a body goes in. |

`BundlePhysics` adds the controller and the interactor to the bundle's root (**User Controls**
on the component turns them off) and decides per model: a `rigid` block with at most
**Max Dynamic Instances** instances becomes objects with `IFPhysicsObject`; a `skeleton`
block that the wind grid does not already bend (a flag, a hanging lamp, a rope, a lone mast)
with at most **Max Jointed Instances** becomes bones and joints; plants in their hundreds keep
the wind grid's sway slices. Floating movers take their mass and damping from their block.

**Controls** (new Input System, `Keyboard.current` / `Mouse.current` / `Gamepad.current`):

| | Keyboard and mouse | Gamepad |
|---|---|---|
| Wind slower / faster | `[` / `]` | D-pad down / up |
| Turn the wind | `,` / `.` | D-pad left / right |
| A gust | `G` | right shoulder |
| Calm / restore | `H` | left shoulder |
| Push a body, or poke the water | left click | right trigger (screen centre) |
| Grab and carry (under 150 kg) | hold right click | hold left trigger |
| throw a rock / harder | `T` / `Shift+T` | Y / left stick pressed + Y |

**A bundle to test with:** `scratch/phys2/bundle/paris-scratch/` (the from-scratch Paris build
with blocks from the agent; `physics.json` version 2). To add blocks to any bundle:
`cd server && python -m physics.bundle <bundle dir> --run ../output/<run id> [--blocks
<physics_objects.json>]`; without `--blocks` it uses the run's `Physics Blocks/` stage output,
else class priors.

**What to look at, in order:**
1. The console line `[BundlePhysics] ...` still prints; `Dynamic Count` and `Jointed Count` on
   the component say how many bodies and skeletons were made. Paris has no loose bodies of its
   own (the agent called its benches fixed); set **Dynamic Below Kg** to 500 on the loader to
   free the benches and bollards, which then use the older `bodies` numbers.
2. **Wind.** Hold `]`: the HUD line at the bottom left shows the speed and its Beaufort name.
   Trees should lean further and the river roughen. `G`: the gust should arrive at the trees
   nearest upwind first and travel down the quay, not hit everything at once. `,` `.` turn it;
   the wind shadows behind buildings should swing round.
3. **Water.** Click the river: a ring spreads from the click and the nearest boat rocks as it
   passes. Hold and drag: a wake. `Shift+T` at the water: a splash, a ring, and the stone sinks.
4. **Bodies.** `T` at the paving: the stone bounces (restitution 0.25 of its own material) and
   rolls. Push a freed bench with a click; carry a bollard with right click; drop it in the
   river.
5. **An Inspector check.** Select a made body: `IFPhysicsObject` lists mass, friction, bounce,
   drag coefficient, `terminalMs`, `slidesAtMs`, and under **Sources** where each came from
   (`llm (0.50)`, `prior (0.30)`, `probe:drop_bounce:... (0.60)`).

**Most likely not to compile or to behave wrongly:**
- `PhysicsMaterialCombine` / `PhysicsMaterial` (Unity 6 names; `PhysicMaterialCombine` before).
- `Rigidbody.linearDamping` / `angularDamping` / `linearVelocity` (Unity 6; `drag`,
  `angularDrag`, `velocity` before). The existing files already use the Unity 6 names.
- `IFJointSkeleton`: the joint's axes. Bones are built with local +Y along the bone and the
  joint's default axes; if a cantilever twists instead of bending, set `cj.axis = Vector3.right`
  and `cj.secondaryAxis = Vector3.forward` after creating it. `Bind()` replaces each
  `MeshRenderer` with a `SkinnedMeshRenderer`; a shader that bends in the vertex stage
  (`_SwaySlice`) must have that off for a jointed model (the loader sends such models through
  `MakeDynamic`, which never sets a sway slice).
- Model-frame positions in a block are GL; `IFPhysicsBlock.ToUnity` negates x. If a centre of
  mass or a flag's bones come out mirrored, that sign is the one to flip.
- `IFWaterSplash`: `Shader.Find("Universal Render Pipeline/Particles/Unlit")` is null in a
  build unless the shader is included; the spray then draws with the fallback or not at all.
- The poke and the splash borrow `WaterGrid` body slots (8 at most, boats included): with
  eight boats in a scene neither will show. Raise `WaterGrid.MaxBodies` and the body arrays in
  `WaterSim.compute` together.

**Where the numbers come from** (server side, for reference): `server/physics/blocks.py` fills
each block from class priors and physical scaling, one agent call corrects them and poses
questions, and probes (`server/physics/probes/`, `scripts/physics-probe.py`) answer the
questions with generated clips. A clip sets ratios (bounce heights), poses (the furthest
lean) and thresholds (it slides or it does not), never anything in seconds: the calibration of
9 Dec (16 clips of a dropped ball and a pendulum of known size) found the video model keeps no
clock. Its falls were parabolas in 3 of 8 clips, at 1.5 to 2.3 clip seconds per real second,
and a pendulum three times as long swung only 1.35 times slower where physics says 1.73. So
frequencies stay with physical scaling and damping with the agent.

## Plants against the wind speed (25 Dec, uncompiled)

A plant's stiffness and damping can now change with the wind. The curve comes from a **wind
ladder** of clips (`server/physics/probes/sweep.py`, probe `wind_sweep`, chosen for every rooted
plant by its kind). The same first frame and the same seed are used at about 2, 5, 9, 14 and 20 m/s,
and only the wind named in the prompt changes. Its steady lean at each rung gives lean ~ v^n.
n = 2 is a linear spring in drag. A plant that streamlines leans less than that in a strong
wind, so n < 2: it is effectively stiffer. The ladder is refused, and nothing changes, unless
the lean rises with the wind across the rungs for most seeds. The video gives only the
curve's shape. The level stays the block's own: `freq_hz`, and the slice's `ampRad` at `windMs`.

| Where | What |
|---|---|
| block `skeleton.wind_curve` | `{"v": {"ref_ms", "ms": [...], "stiffness_scale": [...] (1 at ref_ms), "damping_ratio": [...], "damping_src", "exponent", "fail_ms" or "survives_ms"}, "src": "probe:wind_sweep:<id>", "conf"}` |
| `sway.slices[].windCurve` and `skeletons[<key>].windCurve` | `{"ms", "stiffness", "damping", "atMs"}`: factors, both 1 at the slice's own `windMs` (`server/physics/bundle.py slice_curve`) |
| `WindSim.compute` `Sway` | Per layer, `CurveAt(layer, |u|)` from `_SwayCurve` (an 8 x 2S float texture, read with `Load`; breakpoint count in `_SliceB.w`). It does three things: target lean / stiffness, omega x sqrt(stiffness), and zeta x damping. A kind's crown layer takes the same curve. `server/physics/wind.py` and `plant.py` (`curve_at`) do the same. |
| `SkeletonSim` | It reads the spec's `windCurve`. Each `Step` sets k = k0 x stiffness(|u at the tip|) and d = d0 x sqrt(stiffness) x damping. `CurveNow` shows the factors in use. |
| `IFPlantBreak` | `fail_ms` (between the last rung it stood and the first it went down on) replaces `failure.wind_ms` where the curve's conf is at least as high. `survives_ms` (it stood through every rung) is a floor under it. |

All of this uses textures and plain CPU arithmetic, with no readback and no structured buffers, so it can run on WebGPU.
Without a curve, a slice keeps the old v^2 law exactly: the factors are (1, 1).
`IFJointSkeleton` (the few jointed models) does not follow the curve yet.

## Soft ground (20 Dec, uncompiled)

`IFGround.cs` on the terrain's collider deforms the ground under every contact of every
Rigidbody: a thrown rock, a bench knocked over, anything later. The bundle's `physics.ground`
(FORMAT.md) says what each cell round the viewer is made of and gives each material its numbers;
one contact-pressure model turns them into a dent (`server/physics/ground.py` has it with its
sources). Resting or sliding bodies press to the depth where the ground carries their weight
(trails as they roll); impacts press until the plastic work takes the energy the bounce does not
return. The pushed volume heaps round the dent, the grains slump to their angle of repose, a
wet ground may flow back. Rock and paving carry no deformation and stay as they were.

- The physics: contact modification (`Physics.ContactModifyEvent`) lowers each terrain contact
  by the dent under it, so a body settles into its dent, and gives it that ground's bounce and
  friction. Only the terrain collider has modifiable contacts.
- The look: `_IF_GroundDent` (RGHalf, 3 cm cells over 24 m round the capture point; height and
  packed-surface darkening), uploaded from the CPU at most 20 times a second while it changes
  (never read back). `GroundDent.hlsl` shades the terrain and its photographed overlays by the
  dent's own normal under the scene's sun and sky; the mesh is not moved (its triangles are
  far wider than a stone's dent).
- Reset (Home) reloads the bundle and the dents go with it.
- To check: throw rocks (the interactor) onto a beach or meadow: a dent with a rim where each
  lands, a furrow where it rolls, the rock sitting in it; none on rock or paving. The console
  says `[IFGround] 512x512 cells ... N% of it soft` when it is on.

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
4. HLSL: the global arrays `float4 _IF_SliceCrown[16]` / `_IF_SliceCrownB[16]` in
   `PhysicsCommon.hlsl` (set with `Shader.SetGlobalVectorArray`; if the SRP batcher objects,
   they are per-frame globals and belong outside `UnityPerMaterial`, where they are), the
   `(int)` slice index into them, and `_SliceB[32]` / `Turbulence()` in `WindSim.compute`.
   `SAMPLE_TEXTURE2D_ARRAY_LOD` in `PhysicsCommon.hlsl`; typed loads in the compute
   files (`Texture2D<float4>` read with `tex[int2]`, written through `RWTexture2D<float4>`).
5. `IFGround.cs`: `Physics.ContactModifyEvent` / `ContactModifyEventCCD` with
   `NativeArray<ModifiableContactPair>` (`GetPoint`, `GetSeparation`, `SetSeparation`,
   `SetBounciness`, `SetStaticFriction`, `SetDynamicFriction`) and `Collider.hasModifiableContacts`;
   `Collision.GetContacts(List<ContactPoint>)`; `Texture2D.SetPixelData(ushort[], 0)` on RGHalf.
6. `Shader.Find("IntoFrame/Physics/DebugField")` returns null in a build unless the shader is in
   Always Included Shaders; the debug maps then draw raw.

To rule the physics out when something else breaks: untick **Physics** on the loader. Every
shader path then takes its old branch (`_IF_WindRect.w` and `_IF_WaterRect.w` stay 0).

## Checking it against the reference

`scripts/physics-sideview.py --wind 5` films a row of trees, flowers and grass from the side as
gusts pass (`scratch/phys/preview/dyn3/sideview_5ms.mp4`, and `_10ms`), with the trunk, bough
and leaf displacements of the middle tree printed each frame: what the Unity trees should do.
`scripts/physics-preview.py paris --seconds 30` films the numpy reference from above
(`scratch/phys/preview/paris.mp4`): wind speed and skeleton tips on the left, water height
and boats on the right. The Unity maps should look like it. `server/physics/tests/` holds the
checks the reference passes (stability over 60 s, water volume conserved, wave speed, a gust
front's travel time, wind shadow, a skeleton's natural frequency).
