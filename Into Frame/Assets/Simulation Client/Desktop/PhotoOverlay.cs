using System;
using System.Collections;
using System.IO;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.Rendering;

/// <summary>
/// The photograph (or painting) a scene was made from, laid over the scene where it was taken:
/// same direction, same field of view, so from the start position it falls on what was built
/// from it. It stays there as the viewer looks round, and can be faded to compare the two.
/// The picture is the manifest's "photo" if it names one, else the website's
/// media/&lt;slug&gt;/photo.jpg beside the viewer. Fetched the first time it is asked for.
/// UNCOMPILED: written without Unity.
/// </summary>
public class PhotoOverlay : MonoBehaviour
{
    public BundleSceneLoader loader;
    public DesktopFlyController rig;
    [Range(0f, 1f)] public float opacity = 1f;

    public bool Shown { get; private set; }
    /// <summary>Empty, or why there is no picture to show (yet).</summary>
    public string Note { get; private set; } = "";

    const float AheadM = 0.4f;          // held this close to the eye, so nothing stands before it
    object _manifest;                   // the scene the picture belongs to
    Texture2D _photo;
    GameObject _sheet;
    Material _material;
    float _shade;
    int _request;

    public void Show(bool on)
    {
        if (on == Shown) return;
        Shown = on;
        if (!on || loader == null || loader.Manifest == null) return;
        if (rig != null) rig.ResetView();             // to where it was taken
        if (!ReferenceEquals(_manifest, loader.Manifest)) StartCoroutine(Fetch(loader.Manifest, ++_request));
    }

    IEnumerator Fetch(object manifest, int request)
    {
        Drop();
        _manifest = manifest;
        Note = "Loading the picture...";
        string url = null;
        try { url = Address(manifest); }
        catch (Exception e) { Debug.LogWarning($"[PhotoOverlay] {e.Message}"); }
        if (url == null) { Note = "No picture for this scene."; yield break; }
        using var req = UnityWebRequestTexture.GetTexture(url);
        yield return req.SendWebRequest();
        if (request != _request) yield break;         // another scene was loaded meanwhile
        if (req.result != UnityWebRequest.Result.Success)
        {
            Note = "No picture for this scene.";
            Debug.LogWarning($"[PhotoOverlay] {url}: {req.error}");
            yield break;
        }
        _photo = DownloadHandlerTexture.GetContent(req);
        _photo.wrapMode = TextureWrapMode.Clamp;
        Note = "";
    }

    // <site>/viewer/scenes/<slug>/ holds the bundle, <site>/media/<slug>/photo.jpg the picture
    string Address(object manifest)
    {
        string bundle = loader.bundleUrl;
        if (!bundle.Contains("://")) bundle = new Uri(Path.GetFullPath(bundle)).AbsoluteUri;
        var root = new Uri(bundle.TrimEnd('/') + "/");
        string named = BundleJson.S(manifest, "photo");
        string slug = BundleJson.S(manifest, "slug") ?? root.Segments[root.Segments.Length - 1].Trim('/');
        return new Uri(root, string.IsNullOrEmpty(named) ? $"../../../media/{slug}/photo.jpg" : named).AbsoluteUri;
    }

    void LateUpdate()
    {
        object now = loader != null ? loader.Manifest : null;
        if (_manifest != null && !ReferenceEquals(now, _manifest)) { _request++; Drop(); Shown = false; }
        bool want = Shown && _photo != null;
        _shade = Mathf.MoveTowards(_shade, want ? 1f : 0f, Time.unscaledDeltaTime / 0.3f);
        var cam = Camera.main;
        if (_photo == null || cam == null || _shade <= 0f || opacity <= 0.001f) { if (_sheet != null) _sheet.SetActive(false); return; }
        if (_sheet == null && !Make()) return;
        _sheet.SetActive(true);

        // as far round the eye as the photograph reached, the way the photograph looked
        var c = BundleJson.Obj(_manifest, "camera");
        var f = BundleJson.Floats(c, "forward"); var u = BundleJson.Floats(c, "up");
        Vector3 fwd = f != null && f.Length >= 3 ? BundleGlb.ToUnity(new Vector3(f[0], f[1], f[2])) : Vector3.forward;
        Vector3 up = u != null && u.Length >= 3 ? BundleGlb.ToUnity(new Vector3(u[0], u[1], u[2])) : Vector3.up;
        float high = 2f * AheadM * Mathf.Tan(0.5f * Mathf.Deg2Rad * Mathf.Clamp(BundleJson.F(c, "fovYDeg", 60f), 1f, 170f));
        float wide = high * BundleJson.F(c, "aspect", (float)_photo.width / Mathf.Max(_photo.height, 1));
        _sheet.transform.SetPositionAndRotation(cam.transform.position + fwd.normalized * AheadM, Quaternion.LookRotation(fwd, up));
        _sheet.transform.localScale = new Vector3(wide, high, 1f);
        _material.SetColor("_BaseColor", new Color(1f, 1f, 1f, opacity * _shade));
    }

    bool Make()
    {
        var shader = Shader.Find("Universal Render Pipeline/Unlit");
        if (shader == null) { Note = "The shader for the picture is missing."; return false; }
        _material = new Material(shader) { name = "photo", renderQueue = (int)RenderQueue.Overlay };
        _material.SetOverrideTag("RenderType", "Transparent");
        _material.SetTexture("_BaseMap", _photo);
        _material.SetFloat("_Surface", 1f);
        _material.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha);
        _material.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
        _material.SetFloat("_ZWrite", 0f);
        _material.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
        _sheet = GameObject.CreatePrimitive(PrimitiveType.Quad);
        _sheet.name = "photo overlay";
        var solid = _sheet.GetComponent<Collider>();
        solid.enabled = false;                        // a throw or a step must not meet it
        Destroy(solid);
        var r = _sheet.GetComponent<MeshRenderer>();
        r.sharedMaterial = _material;
        r.shadowCastingMode = ShadowCastingMode.Off;
        r.receiveShadows = false;
        return true;
    }

    void Drop()
    {
        if (_sheet != null) Destroy(_sheet);
        if (_material != null) Destroy(_material);
        if (_photo != null) Destroy(_photo);
        _sheet = null; _material = null; _photo = null; _manifest = null;
        _shade = 0f; Note = "";
    }

    void OnDestroy() => Drop();
}
