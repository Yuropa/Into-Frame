using UnityEngine;

/// <summary>
/// The desktop test bed for scene bundles (Scenes/BundleTest.unity): on Play it makes sure there
/// is a BundleSceneLoader (physics and its user controls on), a desktop camera with the walk/fly
/// controller, and the scene picker / help overlay, then loads the start bundle. Everything is
/// created in code, so the scene holds this one component and nothing else. See README.md beside
/// this file.
/// </summary>
[DefaultExecutionOrder(-100)]
public class BundleTestBootstrap : MonoBehaviour
{
    [Tooltip("Folder path or URL of the bundle loaded on Play (empty: load nothing; pick one with Tab).")]
    public string startBundle = "https://yuropa.github.io/Into-Frame/viewer/scenes/paris/";
    public bool loadOnPlay = true;

    [Header("Loader settings (applied to the loader on Play)")]
    public bool physics = true;
    [Tooltip("Statics lighter than this many kg (benches, bins, small rocks) become rigid bodies you can push; 0: only what the bundle marks rigid.")]
    public float dynamicBelowKg = 500f;
    public bool physicsDebug = false;

    [Header("Shaders (optional: found by name when empty)")]
    public Shader surfaceShader;
    public Shader waterShader;
    public Shader skyShader;
    public Shader grassShader;

    public BundleSceneLoader Loader { get; private set; }
    public DesktopFlyController Rig { get; private set; }

    void Awake()
    {
        // The loader: the scene's own if it has one, else a new one.
        Loader = FindFirstObjectByType<BundleSceneLoader>();
        if (Loader == null) Loader = new GameObject("Bundle Loader").AddComponent<BundleSceneLoader>();
        Loader.loadOnStart = false;       // this component loads it, after the camera exists
        Loader.physics = physics;
        Loader.dynamicBelowKg = dynamicBelowKg;
        Loader.physicsDebug = physicsDebug;
        // BundlePhysics.userControls defaults to true: the wind controller and the interactor are
        // added to the bundle's root by BundlePhysics.Build.

        if (surfaceShader != null) Loader.surfaceShader = surfaceShader;
        if (waterShader != null) Loader.waterShader = waterShader;
        if (skyShader != null) Loader.skyShader = skyShader;
        if (grassShader != null) Loader.grassShader = grassShader;
        Loader.surfaceShader = FindShader(Loader.surfaceShader, "IntoFrame/Bundle/Surface", true);
        Loader.waterShader = FindShader(Loader.waterShader, "IntoFrame/Bundle/Water", true);
        Loader.skyShader = FindShader(Loader.skyShader, "IntoFrame/Bundle/Sky", true);
        Loader.grassShader = FindShader(Loader.grassShader, "IntoFrame/Bundle/Grass", false);
        if (physicsDebug && Shader.Find("IntoFrame/Physics/DebugField") == null)
            Debug.LogWarning("[BundleTest] shader IntoFrame/Physics/DebugField not found: the debug maps are drawn without their colour ramp.");

        // The camera: the scene's main camera if there is one, else a new one.
        var cam = Camera.main;
        if (cam == null)
        {
            var go = new GameObject("Desktop Camera");
            go.tag = "MainCamera";
            cam = go.AddComponent<Camera>();
            go.AddComponent<AudioListener>();
            cam.clearFlags = CameraClearFlags.Skybox;
            cam.nearClipPlane = 0.05f;
            cam.farClipPlane = 6000f;
            go.transform.position = new Vector3(0f, Loader.standingEyeHeight, 0f);
        }
        Rig = cam.GetComponent<DesktopFlyController>();
        if (Rig == null) Rig = cam.gameObject.AddComponent<DesktopFlyController>();
        Rig.loader = Loader;

        var overlay = GetComponent<BundleTestOverlay>();
        if (overlay == null) overlay = gameObject.AddComponent<BundleTestOverlay>();
        overlay.loader = Loader;
        overlay.rig = Rig;

        // IMGUI (the overlay) needs no EventSystem; none is created.
    }

    void Start()
    {
        OnTheWeb();
        if (loadOnPlay && !string.IsNullOrEmpty(startBundle))
        {
            var overlay = GetComponent<BundleTestOverlay>();
            if (overlay != null) overlay.LoadBundle(startBundle);
            else Loader.Load(startBundle);
        }
    }

    /// <summary>In a Web player (the project site's unity/ page): the scenes come from the site's
    /// own viewer/scenes/ beside the page, and a link ending #shark-fin opens that scene.</summary>
    void OnTheWeb()
    {
        if (Application.platform != RuntimePlatform.WebGLPlayer || string.IsNullOrEmpty(Application.absoluteURL)) return;
        try
        {
            var page = new System.Uri(Application.absoluteURL);
            string scenes = new System.Uri(page, "../viewer/scenes/").AbsoluteUri;
            var overlay = GetComponent<BundleTestOverlay>();
            if (overlay != null) overlay.publishedBase = scenes;
            string slug = page.Fragment.TrimStart('#').Trim().ToLowerInvariant();
            if (!System.Text.RegularExpressions.Regex.IsMatch(slug, "^[a-z0-9-]{1,64}$"))
                slug = overlay != null && overlay.slugs != null && overlay.slugs.Length > 0 ? overlay.slugs[0] : "paris";
            startBundle = scenes + slug + "/";
        }
        catch (System.Exception e) { Debug.LogWarning($"[BundleTest] page address not read ({e.Message}); loading {startBundle}"); }
    }

    static Shader FindShader(Shader current, string name, bool required)
    {
        if (current != null) return current;
        var s = Shader.Find(name);
        if (s == null)
        {
            string msg = $"[BundleTest] shader \"{name}\" not found. In the Editor it should be found by name; in a build it must be " +
                         "in Project Settings > Graphics > Always Included Shaders (Desktop/Editor/BundleShaderIncluder adds it before each build), " +
                         "or assign it on the BundleTestBootstrap.";
            if (required) Debug.LogError(msg); else Debug.LogWarning(msg + " (grass is skipped without it)");
        }
        return s;
    }
}
