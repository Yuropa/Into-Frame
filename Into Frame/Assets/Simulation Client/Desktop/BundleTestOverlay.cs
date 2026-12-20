using System.IO;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// The test bed's on-screen controls, drawn by SiteGui in the website's look: a bar with the
/// scenes (Tab), the original picture (PhotoOverlay, P), the sound (M) and the help (F1), and the
/// wind's card: a dial whose arrow points where the wind goes as the viewer faces now, a slider for
/// its speed, a gust and calm. Every control wears its key, which lights while it is pressed.
/// While a bundle loads, a cover with a spinner and how much has arrived hides the half-built
/// scene, and the controls wait; it fades once everything is in place.
/// Gamepad: Start loads the next published bundle, Select shows the help.
/// </summary>
public class BundleTestOverlay : MonoBehaviour
{
    public BundleSceneLoader loader;
    public DesktopFlyController rig;

    public string publishedBase = "https://yuropa.github.io/Into-Frame/viewer/scenes/";
    // The three published scenes, then the latest round's test builds of them; the other bundles stay on disk
    // (impressionist-paris, irises, san-francisco, iceland).
    public string[] slugs = { "paris", "shark-fin", "mount-rainier", "paris-test", "shark-fin-test", "mount-rainier-test" };

    bool _picker, _help, _onUi;
    bool _useRepoCopy;
    string _custom = "";
    string _current = "";
    string _state = "";        // loading / loaded / failed
    string _repoScenes;        // <repo>/docs/viewer/scenes when it is on this disk, else null

    PhotoOverlay _photo;
    float _cover;              // 1: the scene is hidden, 0: shown
    int _settle;               // frames still to wait once loaded (the first ones compile shaders)
    bool _blocked;
    bool _dialHeld;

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
        _photo = GetComponent<PhotoOverlay>();
        if (_photo == null) _photo = gameObject.AddComponent<PhotoOverlay>();
        _photo.loader = loader; _photo.rig = rig;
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
        bool settling = _cover > 0f && WaterGrid.Active != null && WaterGrid.Active.Settling;
        if (loader != null && (loader.Loading || settling)) { _cover = 1f; _settle = 3; }
        else if (_cover > 0f && _settle > 0) _settle--;
        else _cover = Mathf.Max(_cover - Mathf.Min(Time.unscaledDeltaTime, 0.05f) / 0.5f, 0f);
        bool block = _picker || _cover >= 1f;
        if (block || _blocked) BlockInput(block);
        TrackPointer();
        var kb = Keyboard.current; var pad = Gamepad.current;
        if (kb != null)
        {
            if (kb.tabKey.wasPressedThisFrame) SetPicker(!_picker);
            if (kb.f1Key.wasPressedThisFrame) _help = !_help;
            if (kb.mKey.wasPressedThisFrame && !_picker) IFSound.Muted = !IFSound.Muted;
            if (kb.pKey.wasPressedThisFrame && !_picker && _cover < 1f) _photo.Show(!_photo.Shown);
            if (kb.homeKey.wasPressedThisFrame && !_picker) ResetScene();
        }
        if (pad != null)
        {
            if (pad.selectButton.wasPressedThisFrame) _help = !_help;
            if (pad.startButton.wasPressedThisFrame) LoadNext();
        }
    }

    // A press belongs to what it began on until every button is up: a slider dragged off its panel
    // does not poke the scene, and a look begun in the scene does not stop at a button.
    void TrackPointer()
    {
        var mouse = Mouse.current;
        if (mouse == null) return;
        bool held = mouse.leftButton.isPressed || mouse.rightButton.isPressed;
        bool began = mouse.leftButton.wasPressedThisFrame || mouse.rightButton.wasPressedThisFrame;
        if (!held || began)
        {
            bool free = rig == null || !rig.Captured;
            _onUi = free && _cover < 1f && SiteGui.Covers(mouse.position.ReadValue());
        }
        var hand = loader != null && loader.Root != null ? loader.Root.GetComponent<IFInteractor>() : null;
        if (hand != null) hand.pointerOnUi = _onUi;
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
    const float BarH = 48f, Pad = 12f;

    void OnGUI()
    {
        // with the mouse captured there is no pointer (Esc frees it): the controls show and do not answer
        bool free = rig == null || !rig.Captured;
        SiteGui.Begin(free && _cover < 1f);
        if (_cover < 1f)
        {
            DrawBar();
            if (!_picker && !_help) DrawWind();
            if (!_picker && !_help && _cover <= 0f) SiteGui.Aim();
            if (_state.StartsWith("FAILED") && !_picker) DrawFailure();
        }
        if (_cover > 0f) DrawCover();
        if (_picker) DrawPicker();
        else if (_help && _cover < 1f) DrawHelp();
        SiteGui.End();
    }

    void DrawBar()
    {
        float W = SiteGui.Width;
        var bar = new Rect(0f, 0f, W, BarH);
        SiteGui.Bar(bar);
        float x = 16f;
        x += SiteGui.Text(new Rect(x, 0f, 200f, BarH), "Into Frame", 16, true) + 8f;
        x += SiteGui.Text(new Rect(x, 0f, 20f, BarH), "/", 14, false, SiteGui.Rule) + 8f;
        SiteGui.Text(new Rect(x, 0f, 300f, BarH), SceneName(), 14, false, SiteGui.Muted);

        float y = 9f, h = 30f;
        x = W - 16f;
        var r = Right(ref x, SiteGui.ButtonWidth("Help", "F1"), y, h);
        if (SiteGui.Button(r, "Help", "F1", Key.F1, _help)) _help = !_help;
        r = Right(ref x, 84f, y, h);
        IFSound.Volume = SiteGui.Slider(r, IFSound.Volume, 0f, 1f, 11, IFSound.Muted);
        r = Right(ref x, SiteGui.ButtonWidth("Sound", "M"), y, h);
        if (SiteGui.Button(r, "Sound", "M", Key.M, !IFSound.Muted)) IFSound.Muted = !IFSound.Muted;
        r = Right(ref x, SiteGui.ButtonWidth("Original", "P"), y, h);
        if (SiteGui.Button(r, "Original", "P", Key.P, _photo.Shown)) _photo.Show(!_photo.Shown);
        var under = new Rect(r.x, BarH + 8f, 190f, 38f);
        r = Right(ref x, SiteGui.ButtonWidth("Scenes", "Tab"), y, h);
        if (SiteGui.Button(r, "Scenes", "Tab", Key.Tab, _picker)) SetPicker(!_picker);
        if (_current != "")
        {
            r = Right(ref x, SiteGui.ButtonWidth("Reset", "Home"), y, h);
            if (SiteGui.Button(r, "Reset", "Home", Key.Home)) ResetScene();     // not F5: in a browser that reloads the page
        }

        if (!_photo.Shown || _picker || _help) return;
        SiteGui.Card(under);
        if (_photo.Note != "") SiteGui.Text(new Rect(under.x + 12f, under.y, under.width - 24f, under.height), _photo.Note, 13, false, SiteGui.Muted);
        else
        {
            float tw = SiteGui.Text(new Rect(under.x + 12f, under.y, 60f, under.height), "Fade", 13, false, SiteGui.Muted);
            _photo.opacity = SiteGui.Slider(new Rect(under.x + 22f + tw, under.y, under.width - 34f - tw, under.height), _photo.opacity, 0f, 1f, 12);
        }
    }

    static Rect Right(ref float x, float w, float y, float h)
    {
        x -= w;
        var r = new Rect(x, y, w, h);
        x -= 6f;
        return r;
    }

    string SceneName()
    {
        if (loader == null || loader.Manifest == null) return "no scene";
        return BundleJson.S(loader.Manifest, "title", null) ?? Pretty(BundleJson.S(loader.Manifest, "name", "scene"));
    }

    static string Pretty(string slug) =>
        System.Globalization.CultureInfo.InvariantCulture.TextInfo.ToTitleCase(slug.Replace('-', ' '));

    // The wind's card, bottom left: the dial, the speed beside it, then a gust and calm.
    void DrawWind()
    {
        var root = loader != null ? loader.Root : null;
        var wind = root != null ? root.GetComponent<IFWindController>() : null;
        if (wind == null) return;
        wind.showHud = false;                                  // this card says it
        var breaks = loader.Physics != null ? loader.Physics.Breaks : null;
        bool broken = breaks != null && breaks.BrokenCount > 0;
        float w = 316f, h = broken ? 224f : 186f;
        var card = new Rect(16f, SiteGui.Height - 16f - h, w, h);
        SiteGui.Card(card);
        float x = card.x + 16f, y = card.y + 12f;
        SiteGui.Text(new Rect(x, y, 80f, 20f), "Wind", 15, true);
        SiteGui.Text(new Rect(x, y, w - 32f, 20f), wind.Gusting ? "gust" : IFWindController.Beaufort(wind.CurrentSpeedMs), 13, false,
                     wind.Gusting ? SiteGui.Accent : SiteGui.Muted, TextAnchor.MiddleRight);

        // the dial: up is the way the viewer faces
        var dial = new Rect(x, y + 28f, 84f, 84f);
        float yaw = WindYaw() - (rig != null ? rig.transform.eulerAngles.y : 0f);
        float to = SiteGui.Dial(dial, yaw + wind.directionOffsetDeg, 21, ref _dialHeld);
        if (_dialHeld) wind.directionOffsetDeg = Mathf.DeltaAngle(0f, to - yaw);

        float sx = dial.xMax + 20f, sw = card.xMax - 16f - sx;
        float nw = SiteGui.Text(new Rect(sx, dial.y, sw, 30f), wind.CurrentSpeedMs.ToString("F1"), 24, true);
        SiteGui.Text(new Rect(sx + nw + 5f, dial.y + 4f, 40f, 26f), "m/s", 13, false, SiteGui.Muted);
        float was = wind.speedMs, now = SiteGui.Slider(new Rect(sx, dial.y + 32f, sw, 24f), was, 0f, 28f, 22);
        if (!Mathf.Approximately(now, was)) wind.SetSpeed(now);
        float ky = dial.y + 62f, kx = sx;
        kx += SiteGui.Cap(kx, ky, "[", Key.LeftBracket) + 4f;
        kx += SiteGui.Cap(kx, ky, "]", Key.RightBracket) + 6f;
        kx += SiteGui.Text(new Rect(kx, ky, 60f, 18f), "speed", 12, false, SiteGui.Muted) + 12f;
        kx += SiteGui.Cap(kx, ky, ",", Key.Comma) + 4f;
        kx += SiteGui.Cap(kx, ky, ".", Key.Period) + 6f;
        SiteGui.Text(new Rect(kx, ky, 60f, 18f), "turn", 12, false, SiteGui.Muted);

        float by = dial.yMax + 14f, half = (w - 32f - 8f) * 0.5f;
        if (SiteGui.Button(new Rect(x, by, half, 32f), "Gust", "G", Key.G, wind.Gusting, true)) wind.Gust();
        if (SiteGui.Button(new Rect(x + half + 8f, by, half, 32f), wind.Calmed ? "Restore" : "Calm", "H", Key.H, wind.Calmed)) wind.ToggleCalm();
        if (broken && SiteGui.Button(new Rect(x, by + 38f, w - 32f, 30f), $"Regrow {breaks.BrokenCount} broken plants")) breaks.Regrow();
    }

    // The bundle's wind in Unity's yaw (WindGrid turns GL +x toward +z by the user's offset, which is
    // clockwise from above in Unity's mirrored frame, as yaw is).
    float WindYaw()
    {
        var dir = BundleJson.Floats(BundleJson.Obj(BundleJson.Obj(loader.Manifest, "motion"), "wind"), "dir");
        if (dir == null || dir.Length < 2) return 0f;
        Vector3 w = BundleGlb.ToUnity(new Vector3(dir[0], 0f, dir[1]));
        return Mathf.Atan2(w.x, w.z) * Mathf.Rad2Deg;
    }

    void DrawCover()
    {
        SiteGui.Fill(new Rect(0f, 0f, SiteGui.Width, SiteGui.Height), SiteGui.Fade(SiteGui.Behind, _cover));
        float cx = SiteGui.Width * 0.5f, cy = SiteGui.Height * 0.5f;
        // twelve dots round a circle, the brightest one running round it once a second
        const int dots = 12;
        float head = Time.unscaledTime * dots % dots;
        for (int i = 0; i < dots; i++)
        {
            float behind = (head - i + dots) % dots / dots, a = i * 2f * Mathf.PI / dots;
            SiteGui.Fill(new Rect(cx + Mathf.Sin(a) * 24f - 3f, cy - 44f - Mathf.Cos(a) * 24f - 3f, 6f, 6f),
                         SiteGui.Fade(SiteGui.Accent, _cover * Mathf.Lerp(1f, 0.15f, behind)), 3f);
        }
        float got = loader != null && loader.Loading ? loader.Progress : 1f;
        SiteGui.Text(new Rect(cx - 300f, cy, 600f, 26f), $"Loading {SceneName()}", 15, false, SiteGui.Fade(SiteGui.Ink, _cover), TextAnchor.MiddleCenter);
        SiteGui.Fill(new Rect(cx - 160f, cy + 36f, 320f, 3f), SiteGui.Fade(Color.white, 0.18f * _cover), 1.5f);
        SiteGui.Fill(new Rect(cx - 160f, cy + 36f, 320f * Mathf.Clamp01(got), 3f), SiteGui.Fade(SiteGui.Accent, _cover), 1.5f);
    }

    void DrawFailure()
    {
        var r = new Rect((SiteGui.Width - 460f) * 0.5f, SiteGui.Height * 0.4f, 460f, 92f);
        SiteGui.Card(r);
        SiteGui.Text(new Rect(r.x + 16f, r.y + 12f, 428f, 22f), "The scene did not load", 15, true, SiteGui.Error);
        SiteGui.Wrapped(new Rect(r.x + 16f, r.y + 36f, 428f, 48f), _state.Substring(7).Trim(), 13, SiteGui.Muted);
    }

    void DrawPicker()
    {
        bool repo = _repoScenes != null;
        float w = 420f, h = 196f + 36f * slugs.Length + (repo ? 38f : 0f);
        var r = new Rect((SiteGui.Width - w) * 0.5f, Mathf.Max((SiteGui.Height - h) * 0.5f, BarH + 8f), w, h);
        SiteGui.Card(r);
        float x = r.x + 16f, y = r.y + 14f, iw = w - 32f;
        SiteGui.Text(new Rect(x, y, iw, 22f), "Scenes", 16, true);
        SiteGui.Cap(r.xMax - 16f - SiteGui.CapWidth("Tab"), y + 2f, "Tab", Key.Tab);
        y += 34f;
        foreach (var slug in slugs)
        {
            string src = SlugSource(slug);
            if (SiteGui.Button(new Rect(x, y, iw, 32f), Pretty(slug), null, Key.None, src == _current)) LoadBundle(src);
            y += 36f;
        }
        if (repo)
        {
            if (SiteGui.Button(new Rect(x, y, iw, 32f), _useRepoCopy ? "From this computer's copy" : "From the website", null, Key.None, _useRepoCopy)) _useRepoCopy = !_useRepoCopy;
            y += 38f;
        }
        y += 8f;
        SiteGui.Text(new Rect(x, y, iw, 18f), "Or a folder or address that holds a manifest.json", 13, false, SiteGui.Muted);
        y += 24f;
        _custom = SiteGui.Field(new Rect(x, y, iw, 30f), _custom ?? "");
        y += 38f;
        float third = (iw - 16f) / 3f;
        if (SiteGui.Button(new Rect(x, y, third, 32f), "Load", null, Key.None, false, true)) LoadBundle(_custom);
        if (SiteGui.Button(new Rect(x + third + 8f, y, third, 32f), "Reload")) LoadBundle(_current);
        if (SiteGui.Button(new Rect(x + 2f * (third + 8f), y, third, 32f), "Unload")) { loader.Unload(); _current = ""; _state = "unloaded"; }
    }

    // what the keys and the pad do: a heading has no keys
    static readonly string[][] Help =
    {
        new[] { "Look and move" },
        new[] { "W A S D", "move, within 2.5 m of the start", "left stick" },
        new[] { "Right drag", "look round (or the arrow keys)", "right stick" },
        new[] { "C", "hold the mouse to look; Esc lets go", "" },
        new[] { "E Q", "eye height up, down", "A, B" },
        new[] { "Shift", "faster; the wheel sets the speed", "left stick press" },
        new[] { "F", "walk or fly", "right stick press" },
        new[] { "R V", "back to the start; the photo's zoom", "" },
        new[] { "Touch" },
        new[] { "Click", "push, or poke the water", "right trigger" },
        new[] { "Right hold", "pick up a loose thing", "left trigger" },
        new[] { "T", "throw a rock; with Shift, harder", "Y" },
        new[] { "Home", "reset: the scene as it was when it opened", "" },
        new[] { "Wind" },
        new[] { "[ ]", "slower, faster", "D-pad down, up" },
        new[] { ", .", "turn it", "D-pad left, right" },
        new[] { "G H", "a gust; calm", "shoulders" },
    };

    /// <summary>The scene as it was when it opened: the same bundle loaded again, so every boat,
    /// loose object, plant, the water, the wind and the view start over; thrown rocks are gone.</summary>
    public void ResetScene()
    {
        if (_current == "" || (loader != null && loader.Loading)) return;
        IFRock.ClearThrown();
        LoadBundle(_current);
    }

    void DrawHelp()
    {
        float w = 560f, h = 122f;
        foreach (var row in Help) h += row.Length == 1 ? 34f : 25f;
        var r = new Rect((SiteGui.Width - w) * 0.5f, Mathf.Max((SiteGui.Height - h) * 0.5f, BarH + 8f), w, h);
        SiteGui.Card(r);
        float x = r.x + 18f, y = r.y + 14f;
        SiteGui.Text(new Rect(x, y, 200f, 22f), "Help", 16, true);
        SiteGui.Text(new Rect(x, y, w - 36f, 22f), "Gamepad", 12, false, SiteGui.Muted, TextAnchor.MiddleRight);
        y += 24f;
        foreach (var row in Help)
        {
            if (row.Length == 1)
            {
                SiteGui.Text(new Rect(x, y + 8f, 200f, 22f), row[0], 13, true, SiteGui.Accent);
                y += 34f;
                continue;
            }
            float kx = x;
            // single keys each get a cap, a phrase ("Right drag") gets one
            string[] caps = System.Array.TrueForAll(row[0].Split(' '), c => c.Length == 1) ? row[0].Split(' ') : new[] { row[0] };
            foreach (var c in caps) kx += SiteGui.Cap(kx, y + 2f, c, Key.None) + 4f;
            SiteGui.Text(new Rect(x + 120f, y, 280f, 22f), row[1], 13);
            SiteGui.Text(new Rect(x, y, w - 36f, 22f), row[2], 12, false, SiteGui.Muted, TextAnchor.MiddleRight);
            y += 25f;
        }
        SiteGui.Fill(new Rect(x, y + 10f, w - 36f, 1f), SiteGui.Rule);
        SiteGui.Wrapped(new Rect(x, y + 18f, w - 36f, 44f), $"{ModeLine()}.  {PhysicsLine()}", 12, SiteGui.Muted);
    }

    string ModeLine()
    {
        if (rig == null) return "";
        string mode = !rig.walk ? "Flying" : rig.HasGround ? $"Walking, eye {rig.EyeAboveM:F1} m above the ground" : "No ground found here: flying";
        return Mathf.Abs(rig.SpeedScale - 1f) > 0.01f ? $"{mode}, speed x{rig.SpeedScale:F2}" : mode;
    }

    string PhysicsLine()
    {
        if (loader == null || loader.Manifest == null) return "";
        var entry = BundleJson.Obj(loader.Manifest, "physics");
        if (entry == null) return "This scene has no physics";
        var bp = loader.Physics;
        if (!loader.physics) return "Physics is off on the loader";
        if (bp == null) return "The physics is not built (see the Console)";
        string water = bp.Water != null ? $", {bp.Water.bodies.Count} afloat" : "";
        return $"Physics {BundleJson.I(entry, "version", 1)}: {bp.DynamicCount} loose, {bp.ColliderCount} solid{water}";
    }
}
