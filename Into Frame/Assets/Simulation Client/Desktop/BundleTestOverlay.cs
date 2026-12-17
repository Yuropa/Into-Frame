using System.IO;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// The test bed's on-screen overlay (IMGUI): a scene picker (Tab) with the published bundles
/// and a field for a local folder or URL, a controls help page (F1), and a status line (top
/// right) with the bundle, the walk / fly mode, the wind and the physics version.
/// While a bundle loads, a cover with a spinner and how much has arrived hides the half-built
/// scene, and the controls wait; it fades once everything is in place.
/// Gamepad: Start loads the next published bundle, Select shows the help.
/// </summary>
public class BundleTestOverlay : MonoBehaviour
{
    public BundleSceneLoader loader;
    public DesktopFlyController rig;

    public string publishedBase = "https://yuropa.github.io/Into-Frame/viewer/scenes/";
    public string[] slugs = { "paris", "impressionist-paris", "irises", "mount-rainier", "san-francisco", "shark-fin", "iceland" };
    public bool showStatus = true;

    bool _picker, _help;
    bool _useRepoCopy;
    string _custom = "";
    string _current = "";
    string _state = "";        // loading / loaded / failed
    string _repoScenes;        // <repo>/docs/viewer/scenes when it is on this disk, else null
    Vector2 _scroll;
    GUIStyle _box, _helpStyle;

    float _cover;              // 1: the scene is hidden, 0: shown
    int _settle;               // frames still to wait once loaded (the first ones compile shaders)
    bool _blocked;
    GUIStyle _coverText;

    void Awake()
    {
        try
        {
            // Application.dataPath is <repo>/Into Frame/Assets in the Editor.
            string d = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "docs", "viewer", "scenes"));
            if (Directory.Exists(d)) _repoScenes = d;
        }
        catch (System.Exception) { _repoScenes = null; }
    }

    void OnEnable()
    {
        if (loader != null) { loader.OnLoaded += Loaded; loader.OnFailed += Failed; }
    }

    void Start()
    {
        // The bootstrap sets `loader` after AddComponent (OnEnable ran before that).
        if (loader != null) { loader.OnLoaded -= Loaded; loader.OnFailed -= Failed; loader.OnLoaded += Loaded; loader.OnFailed += Failed; }
    }

    void OnDisable()
    {
        if (loader != null) { loader.OnLoaded -= Loaded; loader.OnFailed -= Failed; }
    }

    void Loaded(string name) { _state = $"loaded {name}"; }
    void Failed(string error) { _state = $"FAILED: {error}"; }

    /// <summary>Unloads the current bundle and loads another (a folder path or a URL).</summary>
    public void LoadBundle(string pathOrUrl)
    {
        if (loader == null || string.IsNullOrWhiteSpace(pathOrUrl)) return;
        pathOrUrl = pathOrUrl.Trim();
        _current = pathOrUrl;
        _state = "loading...";
        _cover = 1f; _settle = 3;
        loader.Unload();           // drop the old one now, not when the new manifest arrives
        loader.Load(pathOrUrl);
        SetPicker(false);
    }

    string SlugSource(string slug)
    {
        if (_useRepoCopy && _repoScenes != null) return Path.Combine(_repoScenes, slug);
        return publishedBase.TrimEnd('/') + "/" + slug + "/";
    }

    void SetPicker(bool on)
    {
        _picker = on;
        if (on && rig != null) rig.SetCaptured(false);
        BlockInput(on || _cover >= 1f);
    }

    // The walk, and the bundle's own controls (on its root, made during the load), which read the
    // same keys and clicks: off while picking and while the scene is hidden.
    void BlockInput(bool on)
    {
        _blocked = on;
        if (rig != null) rig.inputBlocked = on;
        var root = loader != null ? loader.Root : null;
        if (root != null)
        {
            var hand = root.GetComponent<IFInteractor>();
            if (hand != null) hand.enabled = !on;
            var wind = root.GetComponent<IFWindController>();
            if (wind != null) wind.enabled = !on;
        }
    }

    void Update()
    {
        if (loader != null && loader.Loading) { _cover = 1f; _settle = 3; }
        else if (_cover > 0f && _settle > 0) _settle--;
        else _cover = Mathf.Max(_cover - Mathf.Min(Time.unscaledDeltaTime, 0.05f) / 0.5f, 0f);
        bool block = _picker || _cover >= 1f;
        if (block || _blocked) BlockInput(block);
        var kb = Keyboard.current; var pad = Gamepad.current;
        if (kb != null)
        {
            if (kb.tabKey.wasPressedThisFrame) SetPicker(!_picker);
            if (kb.f1Key.wasPressedThisFrame) _help = !_help;
        }
        if (pad != null)
        {
            if (pad.selectButton.wasPressedThisFrame) _help = !_help;
            if (pad.startButton.wasPressedThisFrame) LoadNext();
        }
    }

    void LoadNext()
    {
        if (slugs == null || slugs.Length == 0) return;
        int at = -1;
        for (int i = 0; i < slugs.Length; i++)
            if (_current == SlugSource(slugs[i])) { at = i; break; }
        LoadBundle(SlugSource(slugs[(at + 1) % slugs.Length]));
    }

    // ── drawing ───────────────────────────────────────────────────────────────
    void OnGUI()
    {
        if (_box == null)
        {
            _box = new GUIStyle(GUI.skin.box) { alignment = TextAnchor.UpperLeft, wordWrap = true, richText = false };
            _box.normal.textColor = Color.white;
            _helpStyle = new GUIStyle(_box) { fontSize = 13, padding = new RectOffset(14, 14, 12, 12) };
        }
        if (_cover > 0f) DrawCover();
        if (showStatus && _cover < 1f) DrawStatus();
        if (_picker) DrawPicker();
        if (_help && !_picker) DrawHelp();
        if (rig != null && rig.Captured && !_picker && _cover <= 0f)
        {
            // a crosshair: the interactor's ray goes through the screen's centre with the mouse captured
            float cx = Screen.width * 0.5f, cy = Screen.height * 0.5f;
            GUI.Label(new Rect(cx - 6f, cy - 11f, 20f, 20f), "+");
        }
    }

    void DrawCover()
    {
        _coverText ??= new GUIStyle(GUI.skin.label) { alignment = TextAnchor.MiddleCenter, fontSize = 18 };
        Color was = GUI.color;
        GUI.color = new Color(0.05f, 0.06f, 0.08f, _cover);
        GUI.DrawTexture(new Rect(0f, 0f, Screen.width, Screen.height), Texture2D.whiteTexture);
        float cx = Screen.width * 0.5f, cy = Screen.height * 0.5f;
        // twelve dots round a circle, the brightest one running round it once a second
        const int dots = 12;
        float head = Time.unscaledTime * dots % dots;
        for (int i = 0; i < dots; i++)
        {
            float behind = (head - i + dots) % dots / dots, a = i * 2f * Mathf.PI / dots;
            GUI.color = new Color(1f, 1f, 1f, _cover * Mathf.Lerp(1f, 0.12f, behind));
            GUI.DrawTexture(new Rect(cx + Mathf.Sin(a) * 26f - 3f, cy - 40f - Mathf.Cos(a) * 26f - 3f, 6f, 6f), Texture2D.whiteTexture);
        }
        GUI.color = new Color(1f, 1f, 1f, _cover);
        string name = loader != null && loader.Manifest != null ? BundleJson.S(loader.Manifest, "name", "scene") : "scene";
        float got = loader != null ? loader.Progress : 0f;
        string how = loader != null && loader.Loading && got > 0f && got < 0.995f ? $"   {got * 100f:F0}%" : "";
        GUI.Label(new Rect(cx - 300f, cy + 10f, 600f, 30f), $"Loading {name}{how}", _coverText);
        GUI.color = was;
    }

    void DrawStatus()
    {
        string name = loader != null && loader.Manifest != null ? BundleJson.S(loader.Manifest, "name", "scene") : "(no bundle)";
        string mode = rig == null ? "" : rig.walk ? (rig.HasGround ? $"walk, eye {rig.EyeAboveM:F1} m above ground" : "walk (no ground found: flying)") : "fly";
        string speed = rig != null && Mathf.Abs(rig.SpeedScale - 1f) > 0.01f ? $"  speed x{rig.SpeedScale:F2}" : "";
        string lines = $"{name}   {_state}\n{mode}{speed}\n{PhysicsLine()}\n{WindLine()}\nTab: scenes    F1: controls";
        var size = new Vector2(380f, 96f);
        GUI.Box(new Rect(Screen.width - size.x - 10f, 10f, size.x, size.y), lines, _box);
    }

    string PhysicsLine()
    {
        if (loader == null || loader.Manifest == null) return "physics: -";
        var entry = BundleJson.Obj(loader.Manifest, "physics");
        if (entry == null) return "physics: none in this bundle";
        int version = BundleJson.I(entry, "version", 1);
        var bp = loader.Physics;
        if (!loader.physics) return $"physics: version {version} (off on the loader)";
        if (bp == null) return $"physics: version {version} (not built yet, or failed: see the console)";
        string water = bp.Water != null ? $", water {bp.Water.bodies.Count} floating" : "";
        return $"physics: version {version}, {bp.DynamicCount} dynamic, {bp.ColliderCount} colliders{water}";
    }

    string WindLine()
    {
        var root = loader != null ? loader.Root : null;
        var wc = root != null ? root.GetComponent<IFWindController>() : null;
        if (wc == null) return "wind: -";
        // The wind's heading relative to the camera's (0 = blowing away from you, + to the right).
        string rel = "";
        var dirGL = BundleJson.Floats(BundleJson.Obj(BundleJson.Obj(loader.Manifest, "motion"), "wind"), "dir");
        if (dirGL != null && dirGL.Length >= 2 && rig != null)
        {
            Vector3 w = BundleGlb.ToUnity(new Vector3(dirGL[0], 0f, dirGL[1]));
            // WindGrid turns the bundle's wind by directionOffsetDeg; the sense of the turn is
            // WindGrid's, so this is shown as the bundle's heading and the offset separately.
            float windYaw = Mathf.Atan2(w.x, w.z) * Mathf.Rad2Deg;
            float rd = Mathf.DeltaAngle(rig.transform.eulerAngles.y, windYaw);
            rel = $", bundle's wind {rd:+0;-0} deg from your view";
        }
        return $"wind {wc.CurrentSpeedMs:F1} m/s{(wc.Gusting ? " GUST" : "")}, turned {wc.directionOffsetDeg:+0;-0} deg{rel}";
    }

    void DrawPicker()
    {
        float w = 460f, h = 140f + 28f * slugs.Length + (_repoScenes != null ? 26f : 0f);
        var r = new Rect((Screen.width - w) * 0.5f, (Screen.height - h) * 0.5f, w, h);
        GUILayout.BeginArea(r, GUI.skin.window);
        GUILayout.Label("Load a scene bundle (Tab closes)");
        if (_repoScenes != null)
            _useRepoCopy = GUILayout.Toggle(_useRepoCopy, " use the repo's copy (docs/viewer/scenes) instead of GitHub Pages");
        foreach (var slug in slugs)
        {
            string src = SlugSource(slug);
            if (GUILayout.Button(src == _current ? $"{slug}  (current)" : slug, GUILayout.Height(24f))) LoadBundle(src);
        }
        GUILayout.Space(6f);
        GUILayout.Label("Folder path or URL (the directory holding manifest.json):");
        GUI.SetNextControlName("bundlePath");
        _custom = GUILayout.TextField(_custom ?? "", GUILayout.Height(22f));
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("Load", GUILayout.Height(24f))) LoadBundle(_custom);
        if (GUILayout.Button("Reload current", GUILayout.Height(24f))) LoadBundle(_current);
        if (GUILayout.Button("Unload", GUILayout.Height(24f))) { loader.Unload(); _current = ""; _state = "unloaded"; }
        GUILayout.EndHorizontal();
        GUILayout.EndArea();
    }

    const string HelpText =
        "MOVE (DesktopFlyController)\n" +
        "  WASD ..................... move, within 2.5 m of the start   pad: left stick\n" +
        "  arrow keys / right-drag .. look (middle-drag too)            pad: right stick\n" +
        "  C ........................ capture mouse to look (Esc frees it)\n" +
        "  E or Space / Q or Ctrl ... up / down (walking: eye height)   pad: A / B\n" +
        "  Shift .................... fast; mouse wheel scales speed   pad: left stick press\n" +
        "  F ........................ walk (follow the ground) / fly   pad: right stick press\n" +
        "  R ........................ back to the capture camera;  V photo / walk field of view\n" +
        "\n" +
        "HAND (IFInteractor; with the mouse captured it acts at the crosshair)\n" +
        "  left click ............... push a body, boat or plant / poke the water   pad: right trigger\n" +
        "  hold right click on it ... grab and carry a loose body    pad: left trigger\n" +
        "  T / Shift+T .............. throw a rock / throw it harder   pad: Y / left stick pressed + Y\n" +
        "\n" +
        "WIND (IFWindController)\n" +
        "  [ / ] .................... slower / faster                pad: D-pad down / up\n" +
        "  , / . .................... turn the wind                  pad: D-pad left / right\n" +
        "  G ........................ a gust                         pad: right shoulder\n" +
        "  H ........................ calm / restore                 pad: left shoulder\n" +
        "\n" +
        "SCENES\n" +
        "  Tab ...................... scene picker (published bundles, or a folder / URL)\n" +
        "  F1 ....................... this help                      pad: Select;  Start: next scene";

    void DrawHelp()
    {
        float w = 640f, h = 440f;
        var r = new Rect((Screen.width - w) * 0.5f, (Screen.height - h) * 0.5f, w, h);
        GUI.Box(r, HelpText, _helpStyle);
    }
}
