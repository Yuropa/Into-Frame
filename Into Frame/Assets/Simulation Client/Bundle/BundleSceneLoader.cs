using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

/// <summary>
/// Loads a scene bundle -- the one scene description the web viewer (docs/viewer/viewer.js)
/// and render-scene.py also draw (docs/viewer/FORMAT.md) -- and plays its motion the way the
/// viewer does: the sky, env.glb by role, the animated water, the placed models (instanced,
/// swaying in the wind), the boats on their courses with their wakes, the light.
///
/// The shading is shared, not re-made: Shaders/Bundle/BundleCommon.hlsl holds FORMAT's
/// formulas (sky lookup, lighting, sway) and WaterCommon.hlsl is docs/viewer/water.glsl
/// translated by scripts/sync-unity-shaders.py. This component only sets them up.
///
/// A bundle is a folder or URL: a published one
/// (https://yuropa.github.io/Into-Frame/viewer/scenes/paris/), docs/viewer/scenes/&lt;slug&gt;
/// in the repo, or one the server hands over (SceneClient's SCENE_BUNDLE message).
/// </summary>
public class BundleSceneLoader : MonoBehaviour
{
    [Header("Bundle")]
    [Tooltip("Folder path or URL of the bundle (the directory holding manifest.json).")]
    public string bundleUrl = "https://yuropa.github.io/Into-Frame/viewer/scenes/paris/";
    public bool loadOnStart = false;

    [Header("Shaders (assign, or add them to Always Included Shaders for a build)")]
    public Shader surfaceShader;
    public Shader waterShader;
    public Shader skyShader;
    public Shader grassShader;

    [Header("Grass (FORMAT \"grass.bin\")")]
    [Tooltip("Draw the bundle's grass field: a tuft per instance, bent by the wind field when the physics runs.")]
    public bool drawGrass = true;
    [Tooltip("The nearest tufts are drawn up to this many triangles (the web viewer: 3,000,000 on a screen, 500,000 in a headset).")]
    public int grassMaxTriangles = 2000000;

    [Header("Placement")]
    [Tooltip("Where the capture point should land: this transform's position when the bundle loads " +
             "(e.g. the XR camera). Empty: (0, standingEyeHeight, 0).")]
    public Transform viewer;
    public float standingEyeHeight = 1.6f;
    [Tooltip("Hidden while a bundle is shown (e.g. the websocket scene's root), shown again on Unload.")]
    public GameObject[] hideWhileLoaded;

    [Header("Motion")]
    public bool animate = true;
    public float timeScale = 1f;

    [Header("Physics (FORMAT \"physics\"; see Physics/PHYSICS.md)")]
    [Tooltip("Build the bundle's physics when it carries one: the wind field, the plants' sway response, " +
             "the water's height field with its boats, colliders and rigid bodies. Off: the bundle plays as before.")]
    public bool physics = true;
    [Tooltip("Statics lighter than this many kg become dynamic rigid bodies (0: only those the bundle marks dynamic). " +
             "Try 500 to push benches and bollards about.")]
    public float dynamicBelowKg = 0f;
    [Tooltip("Show the wind and water maps in the Game view and wind arrows and skeletons as Gizmos.")]
    public bool physicsDebug = false;

    [Header("Look")]
    [Tooltip("FORMAT.md and render-scene light the terrain overlays (they are not marked unlit); the web " +
             "viewer draws them unlit. Tick to match the viewer.")]
    public bool overlaysUnlit = false;

    public bool Loaded => _root != null;
    /// <summary>The loaded bundle's physics (null without one, or with `physics` off).</summary>
    public BundlePhysics Physics => _physics;
    /// <summary>The loaded (or loading) bundle's parsed manifest.json, or null. Set as soon as the
    /// manifest is read, before the rest of the bundle arrives (a camera can take its pose from it).</summary>
    public object Manifest { get; private set; }
    /// <summary>The bundle's root (the capture point sits at Root.position + the GL camera position, x negated), or null.</summary>
    public Transform Root => _root != null ? _root.transform : null;
    /// <summary>True from Load until the whole scene is in place (or the load fails or is dropped).</summary>
    public bool Loading { get; private set; }
    /// <summary>How much of the bundle has arrived, 0..1, by the size its manifest gives.</summary>
    public float Progress => _bytesTotal > 0f ? Mathf.Clamp01((_bytesDone + (_request != null ? _request.downloadedBytes : 0UL)) / _bytesTotal) : 0f;
    public event Action<string> OnLoaded;
    public event Action<string> OnFailed;

    // ── state ──────────────────────────────────────────────────────────────────
    class Batch
    {
        public Mesh mesh; public Material material; public Matrix4x4[][] chunks; public Bounds bounds;
        public ShadowCastingMode cast; public bool receive;     // the sun's shadow map (lighting.glsl)
    }
    class GrassChunk
    {
        public Mesh mesh; public Matrix4x4[] matrices; public MaterialPropertyBlock props; public Bounds bounds;
    }
    class Mover
    {
        public Transform holder;
        public Vector3 basePos;       // GL frame
        public Vector3 baseRotRad;    // GL frame, three's 'YXZ' order
        public object motion;
        public int index;             // its place in instances.json's movers (physics.json names bodies by it)
        public List<Vector2> path;    // GL x, z
        public List<float> cum;
    }

    GameObject _root;
    readonly List<Batch> _batches = new();
    readonly List<Mover> _movers = new();
    readonly List<GrassChunk> _grass = new();
    Material _grassMaterial;
    readonly HashSet<UnityEngine.Object> _owned = new();
    // The terrain detail (FORMAT "terrain.detail", docs/viewer/terrain.glsl): texture, period, gain.
    Texture2D _detailTex;
    float _detailPeriod = 4f, _detailGain = 1f;
    Material _previousSkybox;
    float _previousShadowDistance = -1f;
    Light _previousSun;
    bool _hidden;
    float _time;
    int _loadToken;
    float _bytesDone, _bytesTotal;
    UnityWebRequest _request;      // the download under way
    BundlePhysics _physics;

    static readonly int IdTime = Shader.PropertyToID("_IF_Time"), IdWind = Shader.PropertyToID("_IF_Wind"),
        IdRoot = Shader.PropertyToID("_IF_RootOffset"), IdSunDir = Shader.PropertyToID("_IF_SunDir"),
        IdSunRad = Shader.PropertyToID("_IF_SunRadiance"), IdAmbient = Shader.PropertyToID("_IF_Ambient"),
        IdExposure = Shader.PropertyToID("_IF_Exposure"), IdSunDirGL = Shader.PropertyToID("_IF_SunDirGL"),
        IdSunRaw = Shader.PropertyToID("_IF_SunColourRaw"), IdSurf = Shader.PropertyToID("_IF_Surf"),
        IdBoatA = Shader.PropertyToID("_IF_BoatA"), IdBoatB = Shader.PropertyToID("_IF_BoatB"),
        IdTone = Shader.PropertyToID("_IF_Tone"), IdHaze = Shader.PropertyToID("_IF_Haze"),
        IdGradeR = Shader.PropertyToID("_IF_GradeR"), IdGradeG = Shader.PropertyToID("_IF_GradeG"), IdGradeB = Shader.PropertyToID("_IF_GradeB"),
        IdSkyZen = Shader.PropertyToID("_IF_SkyZen"), IdSkyHor = Shader.PropertyToID("_IF_SkyHor"),
        IdLightMap = Shader.PropertyToID("_IF_LightMap"), IdLmRect = Shader.PropertyToID("_IF_LmRect");

    void Start()
    {
        if (loadOnStart && !string.IsNullOrEmpty(bundleUrl)) Load(bundleUrl);
    }

    void OnDestroy() => Unload();

    // ── public API ─────────────────────────────────────────────────────────────
    public void Load(string url)
    {
        bundleUrl = url;
        Loading = true;
        _bytesDone = _bytesTotal = 0f;
        StartCoroutine(LoadRoutine(url, ++_loadToken));
    }

    public void Unload()
    {
        _loadToken++;
        Loading = false;
        if (_root != null) Destroy(_root);
        _root = null;
        Manifest = null;
        foreach (var o in _owned) if (o != null) Destroy(o);
        _owned.Clear();
        _batches.Clear();
        _movers.Clear();
        _grass.Clear();
        _grassMaterial = null;   // in _owned, destroyed above
        _physics = null;      // a component on the root, destroyed with it
        if (_previousSkybox != null) RenderSettings.skybox = _previousSkybox;
        _previousSkybox = null;
        if (_previousShadowDistance >= 0f && GraphicsSettings.currentRenderPipeline is UniversalRenderPipelineAsset urp)
            urp.shadowDistance = _previousShadowDistance;
        _previousShadowDistance = -1f;
        RenderSettings.sun = _previousSun;
        _previousSun = null;
        if (_hidden && hideWhileLoaded != null) foreach (var g in hideWhileLoaded) if (g != null) g.SetActive(true);
        _hidden = false;
    }

    // ── loading ────────────────────────────────────────────────────────────────
    static string Join(string baseUrl, string rel)
    {
        if (rel.Contains("://")) return rel;
        return baseUrl.EndsWith("/") ? baseUrl + rel : baseUrl + "/" + rel;
    }

    static string AsUrl(string pathOrUrl)
    {
        if (pathOrUrl.Contains("://")) return pathOrUrl;
        return new Uri(Path.GetFullPath(pathOrUrl)).AbsoluteUri;   // file:///...
    }

    IEnumerator Fetch(string url, Action<byte[]> done)
    {
        using var req = UnityWebRequest.Get(url);
        _request = req;
        yield return req.SendWebRequest();
        if (_request == req) _request = null;      // a newer load may have its own by now
        if (req.result != UnityWebRequest.Result.Success) throw new IOException($"{url}: {req.error}");
        byte[] data = req.downloadHandler.data;
        _bytesDone += data != null ? data.Length : 0;
        done(data);
    }

    // A download that may fail without failing the load (the physics files).
    IEnumerator FetchSoft(string url, Action<byte[]> done)
    {
        var fetch = Fetch(url, done);
        while (true)
        {
            object c;
            bool failed = false;
            try { if (!fetch.MoveNext()) break; c = fetch.Current; }
            catch (Exception e) { Debug.LogWarning($"[BundleSceneLoader] {e.Message}"); failed = true; c = null; }
            if (failed) yield break;
            yield return c;
        }
    }

    // Runs Steps with its nested coroutines flattened onto one stack, so an exception anywhere
    // in them (a failed download, a bad file) is caught here, reported once, and nothing
    // half-built stays.
    IEnumerator LoadRoutine(string url, int token)
    {
        string baseUrl = AsUrl(url);
        if (!baseUrl.EndsWith("/")) baseUrl += "/";
        var stack = new Stack<IEnumerator>();
        stack.Push(Steps(baseUrl, token));
        while (stack.Count > 0)
        {
            object cur = null;
            bool moved;
            try
            {
                moved = stack.Peek().MoveNext();
                if (moved) cur = stack.Peek().Current;
            }
            catch (Exception e)
            {
                Debug.LogError($"[BundleSceneLoader] {baseUrl}: {e.Message}\n{e.StackTrace}");
                if (token == _loadToken) Unload();
                OnFailed?.Invoke(e.Message);
                yield break;
            }
            if (!moved) { stack.Pop(); continue; }
            if (cur is IEnumerator nested) { stack.Push(nested); continue; }
            yield return cur;
        }
    }

    IEnumerator Steps(string baseUrl, int token)
    {
        byte[] bytes = null;
        yield return Fetch(baseUrl + "manifest.json", b => bytes = b);
        var manifest = BundleJson.Parse(System.Text.Encoding.UTF8.GetString(bytes));
        if (token != _loadToken) yield break;

        Unload();
        _loadToken = token;   // Unload bumped it; this load is still the current one
        Loading = true;
        _bytesTotal = BundleJson.F(manifest, "bytes", 0f);
        _root = new GameObject($"Bundle {BundleJson.S(manifest, "name", "scene")}");
        Manifest = manifest;
        _time = 0f;
        if (hideWhileLoaded != null) foreach (var g in hideWhileLoaded) if (g != null) g.SetActive(false);
        _hidden = true;

        var surface = surfaceShader != null ? surfaceShader : Shader.Find("IntoFrame/Bundle/Surface");
        var water = waterShader != null ? waterShader : Shader.Find("IntoFrame/Bundle/Water");
        var skyS = skyShader != null ? skyShader : Shader.Find("IntoFrame/Bundle/Sky");
        if (surface == null || water == null || skyS == null)
            throw new InvalidOperationException("the IntoFrame/Bundle shaders are missing (assign them on the loader or add them to Always Included Shaders)");

        PlaceRoot(BundleJson.Obj(manifest, "camera"));
        SetLightAndMotion(manifest);

        // The physics (FORMAT "physics"), before anything is placed: it decides which statics
        // are rigid bodies and which sway slice each plant bends by. Any failure here leaves
        // the bundle playing as it did without one.
        var physEntry = BundleJson.Obj(manifest, "physics");
        if (physics && physEntry != null)
        {
            byte[] pj = null, windBin = null, waterBin = null, groundBin = null;
            yield return FetchSoft(baseUrl + BundleJson.S(physEntry, "file", "physics.json"), b => pj = b);
            if (token != _loadToken) yield break;
            object phys = null;
            if (pj != null)
            {
                try { phys = BundleJson.Parse(System.Text.Encoding.UTF8.GetString(pj)); }
                catch (Exception e) { Debug.LogWarning($"[BundleSceneLoader] physics.json: {e.Message}"); }
            }
            if (phys != null)
            {
                string wf = BundleJson.S(BundleJson.Obj(phys, "wind"), "file");
                string qf = BundleJson.S(BundleJson.Obj(phys, "water"), "file");
                if (wf != null) yield return FetchSoft(baseUrl + wf, b => windBin = b);
                if (qf != null) yield return FetchSoft(baseUrl + qf, b => waterBin = b);
                string gf = BundleJson.S(BundleJson.Obj(phys, "ground"), "file");
                if (gf != null) yield return FetchSoft(baseUrl + gf, b => groundBin = b);
                if (token != _loadToken) yield break;
                try { _physics = BundlePhysics.Build(_root, phys, windBin, waterBin, dynamicBelowKg, physicsDebug, groundBin); }
                catch (Exception e) { Debug.LogWarning($"[BundleSceneLoader] physics not built: {e.Message}\n{e.StackTrace}"); _physics = null; }
            }
        }

        // Sky first: most of the view.
        var skyInfo = BundleJson.Obj(manifest, "sky");
        yield return Fetch(baseUrl + BundleJson.S(skyInfo, "image", "sky.jpg"), b => bytes = b);
        if (token != _loadToken) yield break;   // a newer Load took over
        var skyTex = new Texture2D(2, 2, TextureFormat.RGBA32, false, false) { name = "sky" };
        skyTex.LoadImage(bytes, true);
        skyTex.wrapModeU = TextureWrapMode.Repeat;
        skyTex.wrapModeV = TextureWrapMode.Clamp;
        skyTex.filterMode = FilterMode.Bilinear;
        var skyMat = new Material(skyS) { name = "Bundle Sky" };
        skyMat.SetTexture("_MainTex", skyTex);
        skyMat.SetFloat("_YawRad", BundleJson.F(skyInfo, "yawDeg", 0f) * Mathf.Deg2Rad);
        skyMat.SetFloat("_DriftRadS", BundleJson.F(skyInfo, "driftDegS", 0f) * Mathf.Deg2Rad);
        _owned.Add(skyTex); _owned.Add(skyMat);
        skyMat.SetFloat("_ConeOn", 0f);
        var cone = BundleJson.Obj(skyInfo, "cone");
        var rect = cone != null ? BundleJson.Floats(cone, "rect") : null;
        if (cone != null && rect != null && rect.Length == 4 && BundleJson.S(cone, "image") != null)
        {
            // The photographed sky at the photograph's resolution (FORMAT "sky.cone").
            byte[] coneBytes = null;
            yield return Fetch(baseUrl + BundleJson.S(cone, "image"), b => coneBytes = b);
            if (token != _loadToken) yield break;
            var coneTex = new Texture2D(2, 2, TextureFormat.RGBA32, false, false) { name = "sky cone" };
            if (coneBytes != null && coneTex.LoadImage(coneBytes, true))
            {
                coneTex.wrapMode = TextureWrapMode.Clamp;
                coneTex.filterMode = FilterMode.Bilinear;
                skyMat.SetTexture("_ConeTex", coneTex);
                skyMat.SetVector("_ConeRect", new Vector4(rect[0], rect[1], rect[2], rect[3]));
                skyMat.SetFloat("_ConeOn", 1f);
            }
            _owned.Add(coneTex);
        }
        _previousSkybox = RenderSettings.skybox;
        RenderSettings.skybox = skyMat;

        var cam = Camera.main;
        if (cam != null) cam.farClipPlane = Mathf.Max(cam.farClipPlane, BundleJson.F(BundleJson.Obj(manifest, "camera"), "far", 6000f));

        // The terrain detail, before the environment that uses it.
        _detailTex = null;
        var td = BundleJson.Obj(BundleJson.Obj(manifest, "terrain"), "detail");
        if (td != null && BundleJson.S(td, "image") != null)
        {
            byte[] db = null;
            yield return Fetch(baseUrl + BundleJson.S(td, "image"), b => db = b);
            if (token != _loadToken) yield break;
            var dt = new Texture2D(2, 2, TextureFormat.RGBA32, true, true) { name = "terrain detail" };   // linear: data
            if (db != null && dt.LoadImage(db, false))
            {
                dt.wrapMode = TextureWrapMode.Repeat;
                dt.filterMode = FilterMode.Trilinear;
                dt.anisoLevel = 16;
                dt.Apply(true, true);
                _owned.Add(dt);
                _detailTex = dt;
                _detailPeriod = BundleJson.F(td, "periodM", 4f);
                _detailGain = BundleJson.F(td, "gain", 1f);
            }
        }

        // The ground's baked sun and sky for the plants (FORMAT light.lightMap).
        Shader.SetGlobalVector(IdLmRect, Vector4.zero);
        var lmInfo = BundleJson.Obj(BundleJson.Obj(manifest, "light"), "lightMap");
        var lmRect = lmInfo != null ? BundleJson.Floats(lmInfo, "rect") : null;
        if (lmInfo != null && lmRect != null && lmRect.Length == 4 && BundleJson.S(lmInfo, "image") != null)
        {
            byte[] lb = null;
            yield return Fetch(baseUrl + BundleJson.S(lmInfo, "image"), b => lb = b);
            if (token != _loadToken) yield break;
            var lm = new Texture2D(2, 2, TextureFormat.RGBA32, false, true) { name = "light map" };   // data: linear
            if (lb != null && lm.LoadImage(lb, true))
            {
                lm.wrapMode = TextureWrapMode.Clamp;
                lm.filterMode = FilterMode.Bilinear;
                Shader.SetGlobalTexture(IdLightMap, lm);
                Shader.SetGlobalVector(IdLmRect, new Vector4(lmRect[0], lmRect[1], lmRect[2], lmRect[3]));
            }
            _owned.Add(lm);
        }

        // The environment, by role.
        yield return Fetch(baseUrl + BundleJson.S(manifest, "env", "env.glb"), b => bytes = b);
        if (token != _loadToken) yield break;   // a newer Load took over
        BuildEnv(BundleGlb.Parse(bytes, "env.glb"), surface);
        yield return null;

        // The water.
        string waterRel = BundleJson.S(manifest, "water");
        if (!string.IsNullOrEmpty(waterRel))
        {
            yield return Fetch(baseUrl + waterRel, b => bytes = b);
            if (token != _loadToken) yield break;   // a newer Load took over
            var wglb = BundleGlb.Parse(bytes, waterRel);
            // The photographed cone at the photograph's resolution (FORMAT "waterCone").
            Texture2D wcone = null;
            float[] wrect = null;
            var wc = BundleJson.Obj(manifest, "waterCone");
            if (wc != null && BundleJson.S(wc, "image") != null && (wrect = BundleJson.Floats(wc, "rect")) != null && wrect.Length == 4)
            {
                byte[] cb = null;
                yield return Fetch(baseUrl + BundleJson.S(wc, "image"), b => cb = b);
                if (token != _loadToken) yield break;
                wcone = new Texture2D(2, 2, TextureFormat.RGBA32, true, false) { name = "water cone" };
                if (cb != null && wcone.LoadImage(cb, false))
                {
                    wcone.wrapMode = TextureWrapMode.Clamp;
                    wcone.filterMode = FilterMode.Trilinear;
                    wcone.anisoLevel = 16;
                    wcone.Apply(true, true);
                    _owned.Add(wcone);
                }
                else wcone = null;
            }
            BuildWater(wglb, water, BundleJson.S(BundleJson.Obj(BundleJson.Obj(manifest, "motion"), "water"), "kind", "river"), wcone, wrect);
            yield return null;
        }

        // Models and their placements.
        yield return Fetch(baseUrl + BundleJson.S(manifest, "instances", "instances.json"), b => bytes = b);
        if (token != _loadToken) yield break;   // a newer Load took over
        var instances = BundleJson.Parse(System.Text.Encoding.UTF8.GetString(bytes));
        var statics = BundleJson.Obj(instances, "static") ?? new Dictionary<string, object>();
        var movers = BundleJson.Arr(instances, "movers") ?? new List<object>();
        var keys = new HashSet<string>(statics.Keys);
        foreach (var mv in movers) keys.Add(BundleJson.S(mv, "key"));
        var modelPaths = BundleJson.Obj(manifest, "models") ?? new Dictionary<string, object>();
        var models = new Dictionary<string, BundleGlb>();
        foreach (var key in keys)
        {
            if (key == null || !(modelPaths.TryGetValue(key, out var rel) && rel is string relPath))
            {
                Debug.LogWarning($"[BundleSceneLoader] model {key} missing from the manifest");
                continue;
            }
            byte[] mb = null;
            bool ok = true;
            var fetch = Fetch(baseUrl + relPath, b => mb = b);
            while (true)
            {
                object c;
                try { if (!fetch.MoveNext()) break; c = fetch.Current; }
                catch (Exception e) { Debug.LogWarning($"[BundleSceneLoader] {e.Message}"); ok = false; break; }
                yield return c;
            }
            if (!ok || mb == null) continue;
            models[key] = BundleGlb.Parse(mb, relPath);
            if (token != _loadToken) yield break;
        }
        var veg = BundleJson.Obj(BundleJson.Obj(manifest, "motion"), "vegetation") ?? new Dictionary<string, object>();
        float gust = BundleJson.F(BundleJson.Obj(BundleJson.Obj(manifest, "motion"), "wind"), "gustiness", 0.4f);
        PlaceStatic(models, statics, veg, gust, surface);
        PlaceMovers(models, movers, surface);
        IFSound.Attach(_root, manifest, baseUrl, i => _movers.Find(m => m.index == i)?.holder);

        // The grass field (FORMAT "grass.bin"). A failure leaves the scene without grass.
        var grassInfo = BundleJson.Obj(manifest, "grass");
        string grassRel = grassInfo != null ? BundleJson.S(grassInfo, "file") : null;
        if (drawGrass && !string.IsNullOrEmpty(grassRel))
        {
            byte[] gb = null;
            yield return FetchSoft(baseUrl + grassRel, b => gb = b);
            if (token != _loadToken) yield break;
            if (gb != null)
            {
                try { BuildGrass(gb, grassInfo, veg, gust, BundleJson.Floats(BundleJson.Obj(manifest, "camera"), "position")); }
                catch (Exception e) { Debug.LogWarning($"[BundleSceneLoader] grass not built: {e.Message}\n{e.StackTrace}"); _grass.Clear(); }
            }
        }

        Debug.Log($"[BundleSceneLoader] loaded {BundleJson.S(manifest, "name")} (round {BundleJson.S(manifest, "round")}): " +
                  $"{_batches.Count} instanced batches, {_movers.Count} movers");
        Loading = false;
        OnLoaded?.Invoke(BundleJson.S(manifest, "name"));
    }

    void PlaceRoot(Dictionary<string, object> camera)
    {
        var p = BundleJson.Floats(camera, "position") ?? new float[] { 0f, 1.7f, 0f };
        var capU = BundleGlb.ToUnity(new Vector3(p[0], p[1], p[2]));
        Vector3 target = viewer != null ? viewer.position : new Vector3(0f, standingEyeHeight, 0f);
        _root.transform.position = target - capU;
        _root.transform.rotation = Quaternion.identity;   // the shaders assume a translated root
    }

    // ── light and motion globals (FORMAT "light", "motion"; as viewer.js setupMotion/addLights) ──
    void SetLightAndMotion(object manifest)
    {
        var L = BundleJson.Obj(manifest, "light");
        var sd = BundleJson.Floats(L, "sunDir") ?? new float[] { 0.4f, 0.8f, 0.3f };
        var sunGL = new Vector3(sd[0], sd[1], sd[2]).normalized;
        var sc = BundleJson.Floats(L, "sunColor") ?? new float[] { 1f, 0.97f, 0.92f };
        float si = BundleJson.F(L, "sunIntensity", 2.2f);
        var amb = BundleJson.Floats(L, "ambient") ?? new float[] { 0.3f, 0.32f, 0.36f };
        float exposure = BundleJson.F(L, "exposure", 1f);
        if (exposure <= 0f) exposure = 1f;
        var sunU = BundleGlb.ToUnity(sunGL);
        Shader.SetGlobalVector(IdSunDir, sunU);
        Shader.SetGlobalVector(IdSunDirGL, sunGL);
        // As render-scene (and viewer.js): the colour is linear light as given, not decoded from sRGB.
        Shader.SetGlobalVector(IdSunRad, new Vector4(sc[0] * si, sc[1] * si, sc[2] * si, 0f));
        Shader.SetGlobalVector(IdSunRaw, new Vector4(sc[0], sc[1], sc[2], 0f));
        Shader.SetGlobalVector(IdAmbient, new Vector4(amb[0], amb[1], amb[2], 0f));
        Shader.SetGlobalFloat(IdExposure, exposure);

        // The scene light (docs/viewer/lighting.glsl; FORMAT light.shadowTone, haze,
        // shadowRadiusM): the shade's tone and the air as globals, and a URP main light that casts
        // the sun's shadow map round the viewer, as the web viewer's fitted one does. The bundle
        // shaders take only its shadow from it; their light is the globals above.
        var tone = BundleJson.Floats(L, "shadowTone");
        Shader.SetGlobalVector(IdTone, tone != null ? new Vector4(tone[0], tone[1], tone[2], 0f) : new Vector4(1f, 1f, 1f, 0f));
        var hz = BundleJson.Obj(L, "haze");
        var hc = BundleJson.Floats(hz, "color") ?? new float[] { 0.8f, 0.85f, 0.9f };
        Shader.SetGlobalVector(IdHaze, new Vector4(hc[0], hc[1], hc[2], BundleJson.F(hz, "scaleM", 1e9f)));
        // FORMAT light.grade (lighting.glsl if_grade): the photograph's colours on the lit surfaces, by rows.
        var grade = BundleJson.Arr(L, "grade");
        float[][] rows = { new[] { 1f, 0f, 0f }, new[] { 0f, 1f, 0f }, new[] { 0f, 0f, 1f } };
        if (grade != null && grade.Count == 3)
            for (int k = 0; k < 3; k++)
            {
                var row = BundleJson.Floats(grade[k], null);
                if (row != null && row.Length == 3) rows[k] = row;
            }
        Shader.SetGlobalVector(IdGradeR, new Vector4(rows[0][0], rows[0][1], rows[0][2], 0f));
        Shader.SetGlobalVector(IdGradeG, new Vector4(rows[1][0], rows[1][1], rows[1][2], 0f));
        Shader.SetGlobalVector(IdGradeB, new Vector4(rows[2][0], rows[2][1], rows[2][2], 0f));
        var sz = BundleJson.Floats(L, "skyZenith") ?? new float[] { 0.25f, 0.35f, 0.55f };
        var sh = BundleJson.Floats(L, "skyHorizon") ?? new float[] { 0.6f, 0.65f, 0.7f };
        Shader.SetGlobalVector(IdSkyZen, new Vector4(sz[0], sz[1], sz[2], 0f));
        Shader.SetGlobalVector(IdSkyHor, new Vector4(sh[0], sh[1], sh[2], 0f));
        var sunGo = new GameObject("sun");
        sunGo.transform.SetParent(_root.transform, false);
        sunGo.transform.rotation = Quaternion.LookRotation(-sunU);
        var sun = sunGo.AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.color = new Color(sc[0], sc[1], sc[2]);
        sun.intensity = 1f;
        sun.shadows = tone != null ? LightShadows.Soft : LightShadows.None;
        sun.shadowStrength = 1f;
        if (_previousSun == null) _previousSun = RenderSettings.sun;
        RenderSettings.sun = sun;
        if (tone != null && GraphicsSettings.currentRenderPipeline is UniversalRenderPipelineAsset urp)
        {
            if (_previousShadowDistance < 0f) _previousShadowDistance = urp.shadowDistance;
            urp.shadowDistance = 1.5f * BundleJson.F(L, "shadowRadiusM", 60f);
        }

        var motion = BundleJson.Obj(manifest, "motion");
        var w = BundleJson.Obj(motion, "wind");
        var wd = BundleJson.Floats(w, "dir") ?? new float[] { 0f, 1f };
        var dir = new Vector2(wd[0], wd[1]);
        if (dir.sqrMagnitude < 1e-9f) dir = new Vector2(0f, 1f);
        dir.Normalize();
        float speed = BundleJson.F(w, "speedMs", 0f);
        Shader.SetGlobalVector(IdWind, new Vector4(dir.x, dir.y, Mathf.Max(speed > 0f ? speed : 2f, 0.5f), 25f));
        var wa = BundleJson.Obj(motion, "water");
        float ws = BundleJson.F(wa, "waveSpeedMs", 0f), sp = BundleJson.F(wa, "swellPeriodS", 0f);
        Shader.SetGlobalVector(IdSurf, new Vector4(ws > 0f ? ws : 3f, sp > 0f ? sp : 10f, 0f, 0f));
        Shader.SetGlobalMatrix(IdBoatA, Matrix4x4.zero);
        Shader.SetGlobalMatrix(IdBoatB, Matrix4x4.zero);
        Shader.SetGlobalFloat(IdTime, 0f);
        Shader.SetGlobalVector(IdRoot, _root.transform.position);
    }

    // ── materials (as viewer.js prepareEnv / fixObjectMaterial) ─────────────────
    Material NewSurface(Shader shader, BundleGlb glb, BundleGlb.MaterialSpec spec, bool mips, string name)
    {
        var m = new Material(shader) { name = name, enableInstancing = true };
        var tex = glb.Texture(spec.textureIndex, mips, spec.foliage && !spec.unlit);
        if (tex != null) { m.SetTexture("_BaseMap", tex); _owned.Add(tex); }
        var occ = spec.unlit ? null : glb.Texture(spec.occlusionIndex, mips, true);
        if (occ != null) { m.SetTexture("_OcclusionMap", occ); m.EnableKeyword("_IF_OCCLUSION"); _owned.Add(occ); }
        // glTF's factor is linear; Unity converts a Color property from sRGB in a linear project.
        m.SetColor("_BaseColor", spec.baseColorFactor.gamma);
        _owned.Add(m);
        return m;
    }

    static void SetCutoff(Material m, float cutoff)
    {
        m.SetFloat("_Cutoff", cutoff);
        if (cutoff > 0f) m.EnableKeyword("_ALPHATEST_ON"); else m.DisableKeyword("_ALPHATEST_ON");
    }

    static void SetCull(Material m, bool doubleSided) =>
        m.SetFloat("_Cull", (float)(doubleSided ? CullMode.Off : CullMode.Back));

    void BuildEnv(BundleGlb glb, Shader shader)
    {
        var parent = new GameObject("env").transform;
        parent.SetParent(_root.transform, false);
        foreach (var p in glb.pieces)
        {
            string role = BundleJson.S(p.extras, "role", "formation");
            bool unlit = BundleJson.B(p.extras, "unlit") || p.material.unlit;
            var m = NewSurface(shader, glb, p.material, true, $"{role} {p.name}");
            if (role == "terrainOverlay")
            {
                // Drawn after the terrain it duplicates, blended by COLOR_0's alpha, no depth
                // write, pulled forward by a polygon offset (FORMAT "env.glb").
                int order = Mathf.Max(1, BundleJson.I(p.extras, "overlayOrder", 1));
                m.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha);
                m.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
                m.SetFloat("_ZWrite", 0f);
                m.SetFloat("_OffsetFactor", -1f);
                m.SetFloat("_OffsetUnits", -4f * order);
                m.EnableKeyword("_IF_VERTEX_COLOR");
                SetCull(m, true);
                if (unlit || overlaysUnlit) m.EnableKeyword("_IF_UNLIT");
                m.renderQueue = (int)RenderQueue.GeometryLast - 40 + order;   // after the opaque ground
            }
            else if (unlit || role == "backdrop" || role == "treeline" || role == "waterApron")
            {
                // Photographed light; the bundle's cutoff keeps a backdrop's soft lower edge.
                m.EnableKeyword("_IF_UNLIT");
                SetCutoff(m, role == "waterApron" ? 0f : (p.material.alphaCutoff > 0f && p.material.alphaMode == "MASK" ? p.material.alphaCutoff : 0.5f));
                SetCull(m, true);
            }
            else
            {
                // terrain, wall, formation: lit, front faces (the viewer draws them FrontSide).
                if (p.material.alphaMode == "MASK") SetCutoff(m, p.material.alphaCutoff);
                if (p.material.foliage) { m.EnableKeyword("_IF_FOLIAGE"); SetCull(m, true); }
                else SetCull(m, false);
            }
            // The scene light (lighting.glsl): the shade it takes and the air over it, as the bundle
            // says (render-scene's per-primitive mode); the baked _LIGHT when the mesh carries it.
            bool lit = !m.IsKeywordEnabled("_IF_UNLIT");
            bool ground = role == "terrain" || role == "terrainOverlay" || role == "wall" || role == "formation";
            m.SetFloat("_IFShade", lit ? BundleJson.F(p.extras, "shade", ground ? 1f : 0f) : 0f);
            m.SetFloat("_IFHazed", lit && BundleJson.B(p.extras, "hazed", role == "terrain") ? 1f : 0f);
            m.SetFloat("_IFDent", role == "terrain" || role == "terrainOverlay" ? 1f : 0f);   // the ground's dents (GroundDent.hlsl)
            if (p.mesh.HasVertexAttribute(VertexAttribute.TexCoord3)) m.EnableKeyword("_IF_LIGHT_ATTR");
            // The terrain detail (terrain.glsl): 1 the base terrain, 2 an overlay drawn from a photograph.
            int detailMode = BundleJson.I(p.extras, "detail", 0);
            if (detailMode > 0 && lit && _detailTex != null && p.mesh.HasVertexAttribute(VertexAttribute.TexCoord4))
            {
                m.SetTexture("_DetailMap", _detailTex);
                m.SetVector("_Detail", new Vector4(detailMode, _detailPeriod, _detailGain, 0f));
                m.EnableKeyword("_IF_DETAIL");
            }
            // The ground's own shadows are baked (_LIGHT); the shadow map is the objects' alone.
            Spawn(parent, p.name, p.mesh, m, role, ShadowCastingMode.Off, lit);
        }
    }

    GameObject Spawn(Transform parent, string name, Mesh mesh, Material m, string tag = null,
                     ShadowCastingMode cast = ShadowCastingMode.Off, bool receive = false)
    {
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        go.AddComponent<MeshFilter>().sharedMesh = mesh;
        var r = go.AddComponent<MeshRenderer>();
        r.sharedMaterial = m;
        r.shadowCastingMode = cast;
        r.receiveShadows = receive;
        _owned.Add(mesh);
        if (tag == "terrain")
        {
            go.AddComponent<MeshCollider>().sharedMesh = mesh;   // to stand and teleport on
            if (_physics != null) _physics.GroundUnder(go);       // soft ground takes dents (IFGround)
        }
        return go;
    }

    void BuildWater(BundleGlb glb, Shader shader, string kind, Texture2D cone = null, float[] coneRect = null)
    {
        var parent = new GameObject("water").transform;
        parent.SetParent(_root.transform, false);
        bool made = false;
        foreach (var p in glb.pieces)
        {
            var m = new Material(shader) { name = $"water {p.name}" };
            var tex = glb.Texture(p.material.textureIndex, true);
            if (tex != null) { m.SetTexture("_BaseMap", tex); _owned.Add(tex); }
            string k = BundleJson.S(p.extras, "kind", kind);
            m.SetFloat("_IsSea", k == "sea" ? 1f : 0f);
            m.SetFloat("_ConeOn", cone != null ? 1f : 0f);
            if (cone != null)
            {
                m.SetTexture("_ConeTex", cone);
                m.SetVector("_ConeRect", new Vector4(coneRect[0], coneRect[1], coneRect[2], coneRect[3]));
            }
            m.SetFloat("_IFShade", BundleJson.F(p.extras, "shade", 0.5f));   // a boat's shadow on it
            _owned.Add(m);
            Spawn(parent, p.name, p.mesh, m, null, ShadowCastingMode.Off, true);
            // The same water under the shore, for the simulation to bring up over it.
            var shore = !made && _physics != null && _physics.Water != null ? _physics.Water.ShoreMesh() : null;
            if (shore == null) continue;
            made = true;
            var ms = new Material(m) { name = "water shore", renderQueue = (int)RenderQueue.Transparent - 10 };
            ms.SetFloat("_Shore", 1f);
            ms.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha);
            ms.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
            ms.SetFloat("_ZWrite", 0f);
            _owned.Add(ms);
            Spawn(parent, "shore", shore, ms, null, ShadowCastingMode.Off, true);
        }
    }

    // The viewer's object materials (fixObjectMaterial): a cutout (MASK, or a card) is
    // double-sided, mipmapped and cut at the bundle's 0.02, as render-scene draws it (a far
    // leaf's alpha averaged down in the small mips stays as full as it is near); the rest
    // keep their glTF sidedness.
    Material ObjectMaterial(Shader shader, BundleGlb glb, BundleGlb.MaterialSpec spec, string name)
    {
        bool cutout = spec.alphaMode == "MASK" || spec.alphaMode == "BLEND" || BundleJson.B(spec.extras, "card");
        var m = NewSurface(shader, glb, spec, true, name);
        if (spec.unlit) m.EnableKeyword("_IF_UNLIT");
        if (spec.foliage) m.EnableKeyword("_IF_FOLIAGE");
        if (cutout)
        {
            SetCutoff(m, spec.alphaMode == "MASK" && spec.alphaCutoff > 0f ? spec.alphaCutoff : 0.02f);
            SetCull(m, true);
        }
        else SetCull(m, spec.doubleSided);
        return m;
    }

    void PlaceStatic(Dictionary<string, BundleGlb> models, Dictionary<string, object> statics,
                     Dictionary<string, object> veg, float gust, Shader shader)
    {
        var rootM = _root.transform.localToWorldMatrix;
        foreach (var kv in statics)
        {
            if (!models.TryGetValue(kv.Key, out var glb)) continue;
            var mats = BundleJson.Arr(kv.Value, "matrices");
            if (mats == null || mats.Count == 0) continue;
            var world = new Matrix4x4[mats.Count];
            for (int i = 0; i < mats.Count; i++) world[i] = rootM * BundleGlb.ToUnity(BundleJson.Floats(mats[i], null));
            string swayKey = BundleJson.S(kv.Value, "sway");
            float shade = BundleJson.F(kv.Value, "shade", 0f);
            bool hazed = BundleJson.B(kv.Value, "hazed", true);
            var cast = BundleJson.B(kv.Value, "castShadow", true) && !BundleJson.B(kv.Value, "billboard") && !kv.Key.EndsWith("_card")
                ? ShadowCastingMode.On : ShadowCastingMode.Off;
            var sway = swayKey != null ? BundleJson.Obj(veg, swayKey) : null;
            // Physics: a model the bundle (or dynamicBelowKg) makes a rigid body is placed as
            // objects, not a batch; the rest get fixed colliders near the capture point, and a
            // plant the sway response slice it bends by.
            int swaySlice = _physics != null && sway != null ? _physics.SwaySlice(kv.Key) : -1;
            if (_physics != null)
            {
                Bounds lb = glb.pieces.Count > 0 ? glb.pieces[0].mesh.bounds : new Bounds();
                for (int pi = 1; pi < glb.pieces.Count; pi++) lb.Encapsulate(glb.pieces[pi].mesh.bounds);
                if (_physics.WantsObjects(kv.Key, world.Length, sway != null))
                {
                    var objMats = new Material[glb.pieces.Count];
                    for (int pi = 0; pi < objMats.Length; pi++)
                    {
                        objMats[pi] = ObjectMaterial(shader, glb, glb.pieces[pi].material, $"{kv.Key} {glb.pieces[pi].name}");
                        if (!objMats[pi].IsKeywordEnabled("_IF_UNLIT")) { objMats[pi].SetFloat("_IFShade", shade); objMats[pi].SetFloat("_IFHazed", hazed ? 1f : 0f); }
                    }
                    foreach (var w in world)
                    {
                        var holder = new GameObject(kv.Key);
                        holder.transform.SetParent(_root.transform, false);
                        holder.transform.SetPositionAndRotation(w.GetPosition(), w.rotation);
                        holder.transform.localScale = w.lossyScale;
                        for (int pi = 0; pi < glb.pieces.Count; pi++)
                            Spawn(holder.transform, glb.pieces[pi].name, glb.pieces[pi].mesh, objMats[pi], null, cast, shade > 0f);
                        _physics.MakeDynamic(kv.Key, holder, lb);
                    }
                    continue;
                }
                var solid = new List<Mesh>();
                foreach (var p in glb.pieces) solid.Add(p.mesh);
                _physics.AddStaticColliders(kv.Key, lb, solid, world, _root.transform.position);
                _physics.NoteSwayInstances(kv.Key, swaySlice, world, _root.transform.position);
            }
            Bounds plant = glb.pieces.Count > 0 ? glb.pieces[0].mesh.bounds : new Bounds();
            foreach (var p in glb.pieces) plant.Encapsulate(p.mesh.bounds);
            bool breaks = _physics != null && sway != null;       // a plant the wind can break (IFPlantBreak)
            int firstBatch = _batches.Count;
            foreach (var p in glb.pieces)
            {
                var m = ObjectMaterial(shader, glb, p.material, $"{kv.Key} {p.name}");
                m.SetFloat("_SwaySlice", swaySlice);
                if (sway != null)
                {
                    m.EnableKeyword("_IF_SWAY");
                    m.SetVector("_Sway", new Vector4(BundleJson.F(sway, "amplitudeRad", 0.05f), BundleJson.F(sway, "frequencyHz", 0.5f),
                                                     Mathf.Max(BundleJson.F(sway, "heightM", 1f), 0.05f), gust));
                }
                if (!m.IsKeywordEnabled("_IF_UNLIT"))
                {
                    m.SetFloat("_IFShade", shade); m.SetFloat("_IFHazed", hazed ? 1f : 0f);
                    if (BundleJson.B(kv.Value, "lightMapped", shade > 0f)) m.EnableKeyword("_IF_LIGHT_MAP");    // a small plant: the ground's light where it stands (a large model takes the cast shade alone)
                }
                _owned.Add(p.mesh);
                AddBatch(p.mesh, m, world, BundleJson.F(sway, "amplitudeRad", 0f) * Mathf.Max(BundleJson.F(sway, "heightM", 1f), 1f)
                         + (breaks ? plant.size.y * Mathf.Abs(world[0].lossyScale.y) : 0f),        // room to fall over in
                         cast, shade > 0f);
            }
            if (breaks)
            {
                var parts = new List<IFPlantBreak.Part>();
                for (int bi = firstBatch; bi < _batches.Count; bi++)
                    parts.Add(new IFPlantBreak.Part { mesh = _batches[bi].mesh, material = _batches[bi].material, chunks = _batches[bi].chunks, cast = _batches[bi].cast, receive = _batches[bi].receive });
                _physics.Breaks.Register(kv.Key, plant, world, parts);
            }
        }
    }

    // ── grass (FORMAT "grass.bin"; as viewer.js grassTemplate / addGrass) ────────────────────
    // One tuft's blades in the tuft's own units (height 1): each blade a strip of `seg` quads.
    // uv0.x: the blade's shade at that height, linear (0.6 at the root to 1.3 at the tip);
    // uv1: the blade's root x, z, the vertex's height above it, the blade's height.
    static Mesh GrassTemplate(int blades, int seg, float width, uint seed)
    {
        uint r = seed;
        float Rnd() { unchecked { r = r * 1664525u + 1013904223u; } return (float)(r / 4294967296.0); }
        var P = new List<Vector3>(); var N = new List<Vector3>();
        var U0 = new List<Vector2>(); var U1 = new List<Vector4>(); var I = new List<int>();
        for (int b = 0; b < blades; b++)
        {
            float a = Rnd() * 2f * Mathf.PI;
            float fx = Mathf.Cos(a), fz = Mathf.Sin(a), sx = -fz, sz = fx;
            float rr = Rnd() * 0.08f;
            float rx = fx * rr, rz = fz * rr;
            float lean = 0.1f + 0.35f * Rnd(), bh = 0.6f + 0.4f * Rnd();
            float w = width / 0.4f * (0.7f + 0.6f * Rnd());
            int b0 = P.Count;
            for (int k = 0; k <= seg; k++)
            {
                float t = (float)k / seg;
                float cx = rx + fx * lean * t * t, cy = t * bh, cz = rz + fz * lean * t * t;
                float hw = 0.5f * w * (1f - 0.85f * t);
                float g = Mathf.Pow(0.6f + 0.7f * t, 2.2f);
                P.Add(new Vector3(cx - sx * hw, cy, cz - sz * hw));
                P.Add(new Vector3(cx + sx * hw, cy, cz + sz * hw));
                for (int j = 0; j < 2; j++)
                {
                    N.Add(Vector3.up); U0.Add(new Vector2(g, 0f)); U1.Add(new Vector4(rx, rz, t * bh, bh));
                }
            }
            for (int k = 0; k < seg; k++)
            {
                int i0 = b0 + 2 * k;
                I.Add(i0); I.Add(i0 + 2); I.Add(i0 + 1); I.Add(i0 + 1); I.Add(i0 + 2); I.Add(i0 + 3);
            }
        }
        var mesh = new Mesh { name = $"grass tuft x{blades}" };
        mesh.SetVertices(P);
        mesh.SetNormals(N);
        mesh.SetUVs(0, U0);
        mesh.SetUVs(1, U1);
        mesh.SetTriangles(I, 0);
        mesh.RecalculateBounds();
        return mesh;
    }

    // The tufts of grass.bin, nearest the capture point first (the file's order), up to the
    // triangle budget; a tuft the file marks near has `bladesNear` blades, the others
    // `bladesFar`. If the budget cuts the field short, the last tufts shrink into the ground.
    void BuildGrass(byte[] bin, Dictionary<string, object> g, Dictionary<string, object> veg, float gust, float[] camGL)
    {
        int n = Mathf.Min(BundleJson.I(g, "count", 0), bin.Length / 20);
        if (n <= 0) return;
        var shader = grassShader != null ? grassShader : Shader.Find("IntoFrame/Bundle/Grass");
        if (shader == null)
        {
            Debug.LogWarning("[BundleSceneLoader] grass not drawn: the IntoFrame/Bundle/Grass shader is missing (assign it on the loader)");
            return;
        }
        int seg = Mathf.Max(BundleJson.I(g, "segments", 4), 1);
        int bladesNear = Mathf.Max(BundleJson.I(g, "bladesNear", 7), 1);
        int bladesFar = Mathf.Max(BundleJson.I(g, "bladesFar", 3), 1);
        float width = BundleJson.F(g, "bladeWidthM", 0.012f);
        string swayKey = BundleJson.S(g, "sway");
        var sway = swayKey != null ? BundleJson.Obj(veg, swayKey) : null;
        int slice = _physics != null && swayKey != null ? _physics.SwaySliceOfKind(swayKey) : -1;

        var mat = new Material(shader) { name = "Bundle Grass", enableInstancing = true };
        mat.SetVector("_Sway", new Vector4(sway != null ? BundleJson.F(sway, "amplitudeRad", 0.18f) : 0f,
                                           sway != null ? BundleJson.F(sway, "frequencyHz", 1.4f) : 0f, 1f, gust));
        mat.SetFloat("_SwaySlice", slice);
        var meshNear = GrassTemplate(bladesNear, seg, width, 7u);
        var meshFar = GrassTemplate(bladesFar, seg, width, 11u);
        _owned.Add(mat); _owned.Add(meshNear); _owned.Add(meshFar);
        _grassMaterial = mat;

        var rootM = _root.transform.localToWorldMatrix;
        Vector3 camU = rootM.MultiplyPoint3x4(BundleGlb.ToUnity(camGL != null && camGL.Length >= 3
            ? new Vector3(camGL[0], camGL[1], camGL[2]) : Vector3.zero));
        var nearM = new List<Matrix4x4>(); var nearC = new List<Vector4>();
        var farM = new List<Matrix4x4>(); var farC = new List<Vector4>();
        long used = 0;
        float maxDist = 0f;
        bool cut = false;
        int colours = 16 * n;
        for (int i = 0; i < n; i++)
        {
            bool near = bin[colours + 4 * i + 3] > 127;
            int tris = (near ? bladesNear : bladesFar) * seg * 2;
            if (used + tris > grassMaxTriangles) { cut = true; break; }
            used += tris;
            float x = BitConverter.ToSingle(bin, 16 * i), y = BitConverter.ToSingle(bin, 16 * i + 4);
            float z = BitConverter.ToSingle(bin, 16 * i + 8), h = Mathf.Max(BitConverter.ToSingle(bin, 16 * i + 12), 0.04f);
            Vector3 pos = rootM.MultiplyPoint3x4(BundleGlb.ToUnity(new Vector3(x, y, z)));
            float yaw = Mathf.Repeat(Mathf.Sin(i * 12.9898f) * 43758.5453f, 1f) * 360f;
            var m = Matrix4x4.TRS(pos, Quaternion.Euler(0f, yaw, 0f), new Vector3(h, h, h));
            // The tuft's colour (sRGB bytes) times render-scene's jitter (0.85..1.15), linear.
            float jit = 0.85f + 0.3f * Mathf.Repeat(Mathf.Sin(i * 78.233f) * 43758.5453f, 1f);
            Color lin = new Color(bin[colours + 4 * i] / 255f, bin[colours + 4 * i + 1] / 255f, bin[colours + 4 * i + 2] / 255f, 1f).linear;
            var col = new Vector4(lin.r * jit, lin.g * jit, lin.b * jit, 1f);
            if (near) { nearM.Add(m); nearC.Add(col); } else { farM.Add(m); farC.Add(col); }
            maxDist = Mathf.Max(maxDist, new Vector2(pos.x - camU.x, pos.z - camU.z).magnitude);
        }
        mat.SetVector("_GrassFade", new Vector4(camU.x, 0f, camU.z, cut ? Mathf.Max(maxDist, 1f) : 1e6f));
        AddGrassChunks(meshNear, nearM, nearC);
        AddGrassChunks(meshFar, farM, farC);
        Debug.Log($"[BundleSceneLoader] grass: {nearM.Count + farM.Count} of {n} tufts, {used} triangles, " +
                  (slice >= 0 ? $"bent by the wind field (slice {slice})" : "analytic sway") +
                  (cut ? $", cut at {maxDist:F0} m by the triangle budget" : ""));
    }

    void AddGrassChunks(Mesh mesh, List<Matrix4x4> world, List<Vector4> colour)
    {
        const int N = 1023;   // Graphics.RenderMeshInstanced's limit per call for a plain matrix array
        for (int s = 0; s < world.Count; s += N)
        {
            int c = Mathf.Min(N, world.Count - s);
            var ms = new Matrix4x4[c];
            var cs = new Vector4[c];
            world.CopyTo(s, ms, 0, c);
            colour.CopyTo(s, cs, 0, c);
            var b = new Bounds(ms[0].GetPosition(), Vector3.zero);
            for (int i = 1; i < c; i++) b.Encapsulate(ms[i].GetPosition());
            b.Expand(6f);     // the tallest tuft and its bend, either way
            var props = new MaterialPropertyBlock();
            props.SetVectorArray("_TuftColor", cs);
            _grass.Add(new GrassChunk { mesh = mesh, matrices = ms, props = props, bounds = b });
        }
    }

    void AddBatch(Mesh mesh, Material m, Matrix4x4[] world, float swayMargin,
                  ShadowCastingMode cast = ShadowCastingMode.Off, bool receive = false)
    {
        var b = new Bounds(world[0].MultiplyPoint3x4(mesh.bounds.center), Vector3.zero);
        foreach (var w in world)
        {
            var mb = mesh.bounds;
            for (int c = 0; c < 8; c++)
                b.Encapsulate(w.MultiplyPoint3x4(mb.center + Vector3.Scale(mb.extents, new Vector3((c & 1) == 0 ? -1 : 1, (c & 2) == 0 ? -1 : 1, (c & 4) == 0 ? -1 : 1))));
        }
        b.Expand(2f * swayMargin + 1f);
        const int N = 1023;   // Graphics.RenderMeshInstanced's limit per call for a plain matrix array
        var chunks = new List<Matrix4x4[]>();
        for (int s = 0; s < world.Length; s += N)
        {
            var c = new Matrix4x4[Mathf.Min(N, world.Length - s)];
            Array.Copy(world, s, c, 0, c.Length);
            chunks.Add(c);
        }
        _batches.Add(new Batch { mesh = mesh, material = m, chunks = chunks.ToArray(), bounds = b, cast = cast, receive = receive });
    }

    void PlaceMovers(Dictionary<string, BundleGlb> models, List<object> movers, Shader shader)
    {
        var parent = new GameObject("movers").transform;
        parent.SetParent(_root.transform, false);
        var cache = new Dictionary<string, Material[]>();
        int moverIndex = -1;
        foreach (var mv in movers)
        {
            moverIndex++;
            string key = BundleJson.S(mv, "key");
            if (key == null || !models.TryGetValue(key, out var glb)) continue;
            if (!cache.TryGetValue(key, out var mats))
            {
                mats = new Material[glb.pieces.Count];
                for (int i = 0; i < mats.Length; i++)
                {
                    mats[i] = ObjectMaterial(shader, glb, glb.pieces[i].material, $"{key} {glb.pieces[i].name}");
                    if (!mats[i].IsKeywordEnabled("_IF_UNLIT")) mats[i].SetFloat("_IFHazed", 1f);   // the air over a boat
                }
                cache[key] = mats;
            }
            var holder = new GameObject(key).transform;
            holder.SetParent(parent, false);
            for (int i = 0; i < glb.pieces.Count; i++)
                Spawn(holder, glb.pieces[i].name, glb.pieces[i].mesh, mats[i], null, ShadowCastingMode.On, false);
            var b = BundleJson.Obj(mv, "base");
            var pos = BundleJson.Floats(b, "position") ?? new float[3];
            var rot = BundleJson.Floats(b, "rotationDeg") ?? new float[3];
            var scl = BundleJson.Floats(b, "scale") ?? new float[] { 1f, 1f, 1f };
            holder.localScale = new Vector3(scl[0], scl[1], scl[2]);   // a mirror leaves a scale as it is
            var motion = BundleJson.Obj(mv, "motion") ?? new Dictionary<string, object>();
            var m = new Mover
            {
                holder = holder,
                basePos = new Vector3(pos[0], pos[1], pos[2]),
                baseRotRad = new Vector3(rot[0], rot[1], rot[2]) * Mathf.Deg2Rad,
                motion = motion,
                index = moverIndex,
            };
            var path = BundleJson.Arr(motion, "path");
            if (BundleJson.S(motion, "type") == "floating_underway" && path != null && path.Count >= 2)
            {
                m.path = new List<Vector2>();
                m.cum = new List<float> { 0f };
                foreach (var q in path)
                {
                    var xz = BundleJson.Floats(q, null);
                    m.path.Add(new Vector2(xz[0], xz[1]));
                }
                for (int i = 1; i < m.path.Count; i++) m.cum.Add(m.cum[i - 1] + Vector2.Distance(m.path[i], m.path[i - 1]));
            }
            _movers.Add(m);
            if (_physics != null) _physics.MakeSolid(moverIndex, key, holder);
        }
        PoseMovers(0f);
    }

    // ── per frame ──────────────────────────────────────────────────────────────
    void Update()
    {
        if (_root == null) return;
        if (animate) _time += Time.deltaTime * timeScale;
        float t = animate ? _time : 0f;
        Shader.SetGlobalFloat(IdTime, t);
        Shader.SetGlobalVector(IdRoot, _root.transform.position);
        PoseMovers(t);
        foreach (var b in _batches)
        {
            var rp = new RenderParams(b.material)
            {
                worldBounds = b.bounds,
                shadowCastingMode = b.cast,
                receiveShadows = b.receive,
                layer = _root.layer,
            };
            foreach (var c in b.chunks) Graphics.RenderMeshInstanced(rp, b.mesh, 0, c);
        }
        if (drawGrass && _grassMaterial != null)
        {
            foreach (var gc in _grass)
            {
                var rp = new RenderParams(_grassMaterial)
                {
                    worldBounds = gc.bounds,
                    shadowCastingMode = ShadowCastingMode.Off,
                    receiveShadows = true,
                    layer = _root.layer,
                    matProps = gc.props,
                };
                Graphics.RenderMeshInstanced(rp, gc.mesh, 0, gc.matrices);
            }
        }
    }

    // FORMAT "Movers" / viewer.js poseMovers: the course sailed once, then again after a 20 s
    // pause; the bob; up to four boats underway feed the water's wakes (row i = boat i).
    void PoseMovers(float t)
    {
        var A = Matrix4x4.zero;
        var B = Matrix4x4.zero;
        int wakes = 0;
        foreach (var mv in _movers)
        {
            float x = mv.basePos.x, z = mv.basePos.z, yaw = mv.baseRotRad.y;
            float heading = float.NaN;      // the hull's heading where a course gives it (GL, radians)
            bool visible = true;
            // With the water simulated a boat moves as a hull does (IFBoat), keeping to its course or
            // its moorings; without it, the course is sailed exactly, as in the web viewer.
            var boat = _physics != null ? _physics.Sail(mv.index, mv.path, mv.cum, BundleJson.F(mv.motion, "speedMs", 0f),
                                                        mv.basePos, mv.baseRotRad.y, animate ? Time.deltaTime * timeScale : 0f) : null;
            if (boat != null)
            {
                x = boat.Position.x; z = boat.Position.y;
                visible = boat.Visible;
                yaw += boat.Heading - boat.RestHeading;
                heading = boat.Heading;
                if (mv.path != null)
                {
                    yaw = heading + BundleJson.F(mv.motion, "yawOffsetDeg", 0f) * Mathf.Deg2Rad;
                    if (visible && wakes < 4)
                    {
                        float len = BundleJson.F(mv.motion, "lengthM", 0f), beam = BundleJson.F(mv.motion, "beamM", 0f);
                        A.SetRow(wakes, new Vector4(x, z, Mathf.Sin(heading), Mathf.Cos(heading)));
                        B.SetRow(wakes, new Vector4(len > 0f ? len : 10f, beam > 0f ? beam : 3f, Mathf.Max(boat.Velocity.magnitude, 0.1f), 1f));
                        wakes++;
                    }
                }
            }
            else if (mv.path != null)
            {
                float L = mv.cum[mv.cum.Count - 1];
                float spd = BundleJson.F(mv.motion, "speedMs", 0f);
                if (spd <= 0f) spd = 2f;
                float lap = L / spd + 20f;
                float d = Mathf.Min(spd * Mathf.Repeat(t, lap), L);
                visible = d < L;
                int i = 0;
                while (i < mv.cum.Count - 2 && mv.cum[i + 1] < d) i++;
                float seg = Mathf.Max(mv.cum[i + 1] - mv.cum[i], 1e-6f);
                float f = (d - mv.cum[i]) / seg;
                Vector2 a = mv.path[i], c = mv.path[i + 1];
                x = a.x + f * (c.x - a.x);
                z = a.y + f * (c.y - a.y);
                heading = Mathf.Atan2(c.x - a.x, c.y - a.y);
                yaw = heading + BundleJson.F(mv.motion, "yawOffsetDeg", 0f) * Mathf.Deg2Rad;
                if (visible && wakes < 4)
                {
                    float hl = Vector2.Distance(a, c);
                    if (hl <= 0f) hl = 1f;
                    float len = BundleJson.F(mv.motion, "lengthM", 0f), beam = BundleJson.F(mv.motion, "beamM", 0f);
                    A.SetRow(wakes, new Vector4(x, z, (c.x - a.x) / hl, (c.y - a.y) / hl));
                    B.SetRow(wakes, new Vector4(len > 0f ? len : 10f, beam > 0f ? beam : 3f, spd, 1f));
                    wakes++;
                }
            }
            var bob = BundleJson.Obj(mv.motion, "bob");
            float period = BundleJson.F(bob, "periodS", 0f);
            float w = 2f * Mathf.PI / Mathf.Max(period > 0f ? period : 3f, 0.5f);
            float ph = BundleJson.F(bob, "phase", 0f);
            float y = mv.basePos.y + BundleJson.F(bob, "heaveM", 0f) * Mathf.Sin(w * t + ph);
            float rx = mv.baseRotRad.x + BundleJson.F(bob, "pitchDeg", 0f) * Mathf.Deg2Rad * Mathf.Sin(0.8f * w * t + ph + 0.4f);
            float rz = mv.baseRotRad.z + BundleJson.F(bob, "rollDeg", 0f) * Mathf.Deg2Rad * Mathf.Sin(w * t + ph + 1.3f);
            // GL pose T * Ry * Rx * Rz mirrored: S Ry(a) S = Ry(-a), S Rx(b) S = Rx(b), S Rz(c) S = Rz(-c);
            // Unity's Euler applies z, x, y -- the same Ry * Rx * Rz.
            // With the water simulated (FORMAT "physics"), the hull's heave and tilt come from the
            // water under it in place of the bob: it rides the waves and its own wake.
            if (_physics != null && _physics.FloatPose(mv.index, x, z, yaw, heading, visible, out float floatDy, out Quaternion tilt))
            {
                mv.holder.localPosition = BundleGlb.ToUnity(new Vector3(x, mv.basePos.y + floatDy, z));
                mv.holder.localRotation = tilt * Quaternion.Euler(mv.baseRotRad.x * Mathf.Rad2Deg, -yaw * Mathf.Rad2Deg, -mv.baseRotRad.z * Mathf.Rad2Deg);
                if (mv.holder.gameObject.activeSelf != visible) mv.holder.gameObject.SetActive(visible);
                continue;
            }
            mv.holder.localPosition = BundleGlb.ToUnity(new Vector3(x, y, z));
            mv.holder.localRotation = Quaternion.Euler(rx * Mathf.Rad2Deg, -yaw * Mathf.Rad2Deg, -rz * Mathf.Rad2Deg);
            if (mv.holder.gameObject.activeSelf != visible) mv.holder.gameObject.SetActive(visible);
        }
        Shader.SetGlobalMatrix(IdBoatA, A);
        Shader.SetGlobalMatrix(IdBoatB, B);
    }
}
