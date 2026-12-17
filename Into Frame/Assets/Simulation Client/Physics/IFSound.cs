using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Networking;
using Random = UnityEngine.Random;

/// <summary>
/// A bundle's sounds (docs/viewer/FORMAT.md "sounds"; sounds.json and its Ogg files): a quiet bed
/// of ambience round the listener, emitters that sit on the scene's objects and go with them, and
/// what is struck, splashed and broken, chosen by the materials that meet and as loud as the
/// energy says. BundleSceneLoader attaches one to the bundle's root; without the file, silence.
///
/// Loudness: every sound has a level in dB at 1 m. It falls by 20 dB per tenfold distance here,
/// not in the AudioSource, whose own rolloff is flat and only places the sound. What arrives is
/// then squeezed (`squeeze`): speakers cannot hold both a breeze of 30 dB and a crack of 95.
/// UNCOMPILED: written without Unity.
/// </summary>
public class IFSound : MonoBehaviour
{
    public static IFSound Active { get; private set; }
    /// <summary>The user's volume and mute; they outlive the bundle.</summary>
    public static float Volume = 0.8f;
    public static bool Muted;

    [Tooltip("The share of the real difference in loudness, in dB, that is played.")]
    [Range(0.2f, 1f)] public float squeeze = 0.5f;
    [Tooltip("Below this level at the ear (dB) a hit is not played.")]
    public float thresholdDb = 12f;
    public int maxVoices = 24;

    const float SoundMs = 343f;
    static readonly string[] Classes = { "stone", "metal", "wood", "glass", "earth", "gravel", "plant" };

    class Sound
    {
        public string id, role, driver, mode, striker, struck, stuff, what;
        public float level, reference, upto, every, audible;
        public AudioClip[] clips;
        public Vector3[] points;                      // relative to the root, Unity frame
        public bool nearest;
        public List<int> movers;
    }
    class Voice { public AudioSource source; public float level, until; }       // a hit under way
    class Emitter
    {
        public Sound sound; public AudioSource source; public int mover = -1; public Vector3 point;
        public bool still = true, heard;
        public float drive = -60f, next, top; public Vector3 was;
    }

    readonly List<Sound> _hits = new List<Sound>();
    readonly List<Emitter> _emitters = new List<Emitter>();
    readonly List<Voice> _voices = new List<Voice>();
    readonly Dictionary<string, string> _materials = new Dictionary<string, string>();
    readonly List<AudioClip> _owned = new List<AudioClip>();
    Func<int, Transform> _mover;
    string _ground = "earth";
    float _full = 80f, _ownWind = -1f;
    int _started; float _startedAt;
    AnimationCurve _flat;

    /// <summary>Reads the manifest's sounds, if it has any, and brings them in while the scene plays.
    /// `mover` gives the shown transform of the mover with this index in instances.json.</summary>
    public static void Attach(GameObject root, object manifest, string baseUrl, Func<int, Transform> mover)
    {
        string file = BundleJson.S(BundleJson.Obj(manifest, "sounds"), "file");
        if (root == null || string.IsNullOrEmpty(file)) return;
        var s = root.AddComponent<IFSound>();
        s._mover = mover;
        Active = s;
        s.StartCoroutine(s.Fetch(baseUrl.EndsWith("/") ? baseUrl : baseUrl + "/", file));
    }

    // ── loading ───────────────────────────────────────────────────────────────
    IEnumerator Fetch(string baseUrl, string file)
    {
        object doc = null;
        using (var req = UnityWebRequest.Get(baseUrl + file))
        {
            yield return req.SendWebRequest();
            if (req.result != UnityWebRequest.Result.Success) { Debug.LogWarning($"[IFSound] {file}: {req.error}"); yield break; }
            try { doc = BundleJson.Parse(req.downloadHandler.text); }
            catch (Exception e) { Debug.LogWarning($"[IFSound] {file}: {e.Message}"); yield break; }
        }
        _ground = BundleJson.S(doc, "ground", "earth");
        _full = BundleJson.F(doc, "full_scale_db", 80f);
        var mats = BundleJson.Obj(doc, "materials");
        if (mats != null) foreach (var kv in mats) _materials[kv.Key] = kv.Value as string;
        EnsureListener();
        _flat = AnimationCurve.Constant(0f, 1f, 1f);
        int missing = 0, count = 0;
        foreach (var o in BundleJson.Arr(doc, "sounds") ?? new List<object>())
        {
            var s = Read(o);
            var clips = new List<AudioClip>();
            foreach (var f in BundleJson.Arr(o, "files") ?? new List<object>())
            {
                string rel = BundleJson.S(f, "file");
                if (rel == null) continue;
                using var req = UnityWebRequestMultimedia.GetAudioClip(baseUrl + rel, AudioType.OGGVORBIS);
                yield return req.SendWebRequest();
                AudioClip clip = null;
                if (req.result == UnityWebRequest.Result.Success)
                {
                    try { clip = DownloadHandlerAudioClip.GetContent(req); }
                    catch (Exception e) { Debug.LogWarning($"[IFSound] {rel}: {e.Message}"); }
                }
                if (clip == null) { missing++; continue; }
                clip.name = rel;
                clips.Add(clip); _owned.Add(clip); count++;
            }
            if (clips.Count == 0) continue;
            s.clips = clips.ToArray();
            if (s.role == "ambience" || s.role == "emitter") Place(s); else _hits.Add(s);
        }
        Debug.Log($"[IFSound] {count} clip(s), {_emitters.Count} source(s) in the scene, {_hits.Count} kinds of hit{(missing > 0 ? $"; {missing} clip(s) did not load" : "")}");
    }

    static Sound Read(object o)
    {
        var s = new Sound
        {
            id = BundleJson.S(o, "id", ""), role = BundleJson.S(o, "role", ""), driver = BundleJson.S(o, "driven_by", "constant"), mode = BundleJson.S(o, "mode", "loop"),
            striker = BundleJson.S(o, "striker"), struck = BundleJson.S(o, "struck"), stuff = BundleJson.S(o, "stuff"), what = BundleJson.S(o, "event"),
            level = BundleJson.F(o, "level_db", 50f), reference = Mathf.Max(BundleJson.F(o, "reference_j", 10f), 1e-3f), upto = BundleJson.F(o, "upto_j", float.PositiveInfinity),
            every = BundleJson.F(o, "every_s", 30f), audible = Mathf.Max(BundleJson.F(o, "audible_m", 60f), 1f), nearest = BundleJson.S(o, "place") == "nearest",
        };
        var pts = new List<Vector3>();
        foreach (var p in BundleJson.Arr(o, "points") ?? new List<object>())
        {
            var v = BundleJson.Floats(p, null);
            if (v != null && v.Length >= 3) pts.Add(BundleGlb.ToUnity(new Vector3(v[0], v[1], v[2])));
        }
        s.points = pts.ToArray();
        s.movers = new List<int>();
        foreach (var f in BundleJson.Floats(o, "movers") ?? new float[0]) s.movers.Add(Mathf.RoundToInt(f));
        return s;
    }

    void EnsureListener()
    {
        if (FindAnyObjectByType<AudioListener>() != null) return;
        if (Camera.main != null) Camera.main.gameObject.AddComponent<AudioListener>();
    }

    AudioSource Source(string name, bool inSpace)
    {
        var go = new GameObject(name);
        go.transform.SetParent(transform, false);
        var a = go.AddComponent<AudioSource>();
        a.playOnAwake = false;
        a.volume = 0f;
        a.dopplerLevel = 0f;                            // what is moved here can jump
        a.spatialBlend = inSpace ? 1f : 0f;
        a.rolloffMode = AudioRolloffMode.Custom;        // the distance is in the volume already
        a.maxDistance = 10000f;
        a.SetCustomCurve(AudioSourceCurveType.CustomRolloff, _flat);
        return a;
    }

    void Place(Sound s)
    {
        void Add(int mover, Vector3 point)
        {
            var e = new Emitter { sound = s, mover = mover, point = point, source = Source("sound " + s.id, s.role == "emitter") };
            if (s.mode == "loop")
            {
                e.source.clip = s.clips[Random.Range(0, s.clips.Length)];
                e.source.loop = true;
                e.source.Play();
                e.source.time = Random.value * 0.95f * e.source.clip.length;       // two of a kind do not beat together
            }
            else e.next = Time.time + Random.value * s.every;
            _emitters.Add(e);
        }
        if (s.role == "ambience") { Add(-1, Vector3.zero); return; }
        foreach (int m in s.movers) Add(m, Vector3.zero);
        if (s.points.Length == 0) return;
        if (s.nearest) Add(-1, Vector3.zero);
        else foreach (var p in s.points) Add(-1, p);
    }

    // ── loudness ──────────────────────────────────────────────────────────────
    float Gain(float levelAtEar) => Muted ? 0f : Volume * Mathf.Min(Mathf.Pow(10f, (levelAtEar - _full) * squeeze / 20f), 1f);

    static float Far(float d) => 20f * Mathf.Log10(Mathf.Max(d, 1f));

    void Update()
    {
        var cam = Camera.main;
        if (cam == null) return;
        Vector3 ear = cam.transform.position;
        float dt = Mathf.Max(Time.deltaTime, 1e-4f);
        for (int i = 0; i < _emitters.Count; i++) Play(_emitters[i], ear, dt);
        foreach (var v in _voices)
            if (v.source.isPlaying) v.source.volume = Gain(v.level);
    }

    void Play(Emitter e, Vector3 ear, float dt)
    {
        var s = e.sound;
        Vector3 at = ear;
        float d = 1f, want;
        if (s.role == "emitter")
        {
            if (e.mover >= 0)
            {
                var t = _mover != null ? _mover(e.mover) : null;
                if (t == null || !t.gameObject.activeInHierarchy) { e.source.volume = 0f; e.still = true; e.drive = -60f; return; }
                at = t.position;
                d = Vector3.Distance(at, ear);
            }
            else if (s.nearest)
            {
                // one wide thing: from its nearest part, as wide as the rest of it lies round the listener
                Vector3 mean = Vector3.zero; float sum = 0f; d = float.PositiveInfinity;
                foreach (var p in s.points)
                {
                    Vector3 to = transform.position + p - ear;
                    float r = Mathf.Max(to.magnitude, 0.5f), w = 1f / (r * r);
                    mean += to * (w / r); sum += w; d = Mathf.Min(d, r);
                }
                mean /= Mathf.Max(sum, 1e-9f);
                at = ear + (mean.sqrMagnitude > 1e-6f ? mean.normalized : Vector3.down) * d;
                e.source.spread = 180f * Mathf.Clamp01(1f - mean.magnitude);
            }
            else { at = transform.position + e.point; d = Vector3.Distance(at, ear); }
        }
        want = Drive(e, at, dt);
        // a gust is heard to rise and fall, not to switch
        e.drive = Mathf.Lerp(e.drive, want, 1f - Mathf.Exp(-dt / 0.35f));
        float level = s.level + e.drive - (s.role == "emitter" ? Far(d) : 0f);
        float edge = s.role == "emitter" ? 1f - Mathf.SmoothStep(0f, 1f, (d / s.audible - 0.7f) / 0.3f) : 1f;
        e.source.transform.position = at;
        e.source.volume = e.drive < -50f ? 0f : Gain(level) * edge;
        if (s.mode == "loop" || Time.time < e.next) return;
        e.next = Time.time - s.every * Mathf.Log(Mathf.Max(Random.value, 1e-3f)) + 1f;
        if (edge <= 0f || e.drive < -50f) return;
        e.source.clip = s.clips[Random.Range(0, s.clips.Length)];
        e.source.pitch = Random.Range(0.95f, 1.05f);
        e.source.Play();
    }

    // dB over the level the scene was given, for what makes this sound
    float Drive(Emitter e, Vector3 at, float dt)
    {
        switch (e.sound.driver)
        {
            case "wind":
            case "water":
                var wind = WindGrid.Active;
                if (wind == null || !wind.Ready) return 0f;
                if (_ownWind < 0f) _ownWind = Mathf.Max(wind.BaseSpeed, 1f);        // the scene's own, before the user has touched it
                float u = Mathf.Max(wind.SampleVelocity(at, false).magnitude, 0.05f) / _ownWind;
                // the noise of wind goes with about the fourth power of its speed, and levels off;
                // water never falls silent in a calm: it only gets rougher
                return e.sound.driver == "wind" ? Mathf.Clamp(40f * Mathf.Log10(u), -40f, 32f) : Mathf.Clamp(20f * Mathf.Log10(u), -4f, 18f);
            case "speed":
                float v = e.still ? 0f : Vector3.Distance(at, e.was) / dt;
                e.was = at; e.still = false;
                if (v > 30f) return e.drive;                                        // put back to the start of its course
                e.top = Mathf.Max(e.top, v);
                if (v < 0.15f) return -60f;
                float share = Mathf.Clamp01(v / Mathf.Max(e.top, 0.3f));
                e.source.pitch = Mathf.Lerp(e.source.pitch, Mathf.Lerp(0.85f, 1f, share), dt);
                return Mathf.Lerp(-10f, 0f, share);
            default: return 0f;
        }
    }

    // ── hits ──────────────────────────────────────────────────────────────────
    /// <summary>What a collider sounds like when struck: its physics material names the model
    /// ("bundle KEY", "block KEY") or the stuff itself ("rock"); bare fixed ground is the ground.</summary>
    string ClassOf(Collider c)
    {
        if (c == null) return "none";
        var pm = c.sharedMaterial;
        string cls;
        string name = pm != null ? pm.name.Replace(" (Instance)", "") : "";
        foreach (var lead in new[] { "bundle ", "block " })
            if (name.StartsWith(lead) && _materials.TryGetValue(name.Substring(lead.Length), out cls)) return cls;
        for (var t = c.transform; t != null && t != transform; t = t.parent)
        {
            string n = t.name.StartsWith("snapped ") ? t.name.Substring(8) : t.name;
            if (_materials.TryGetValue(n, out cls)) return cls;
        }
        if (name.Contains("rock")) return "stone";
        foreach (var k in Classes) if (name.Contains(k)) return k;
        return pm == null && c.attachedRigidbody == null ? _ground : "none";
    }

    /// <summary>Two things met with this much energy (J). `massKg`: the loose one's, for its pitch.</summary>
    public void Impact(Collider a, Collider b, Vector3 at, float energyJ, float massKg)
    {
        string p = ClassOf(a), q = ClassOf(b);
        Sound best = null;
        foreach (var s in _hits)
        {
            if (s.role != "impact") continue;
            if (s.striker == p && s.struck == q) { best = s; break; }
            if (s.striker == q && s.struck == p) best = s;
        }
        if (best == null || energyJ <= 0f) return;
        // the larger the thing, the lower it sounds: gently, since the clip has a size of its own
        float pitch = Mathf.Clamp(Mathf.Pow(Mathf.Max(massKg, 0.05f) / 2f, -0.11f), 0.75f, 1.35f);
        Hit(best, at, best.level + 10f * Mathf.Log10(energyJ / best.reference), pitch);
    }

    public void Splash(Vector3 at, float energyJ)
    {
        Sound best = null;
        foreach (var s in _hits)
        {
            if (s.role != "splash") continue;
            best = s;
            if (energyJ <= s.upto) break;
        }
        if (best != null && energyJ > 0f) Hit(best, at, best.level + 10f * Mathf.Log10(energyJ / best.reference), 1f);
    }

    /// <summary>A plant of wood, or a soft stem, broke: what = "snap" or "fall".</summary>
    public void Break(Vector3 at, bool woody, string what, float tallM)
    {
        string stuff = woody ? "wood" : "stem";
        foreach (var s in _hits)
            if (s.role == "break" && s.stuff == stuff && s.what == what)
            {
                float size = Mathf.Max(tallM, 0.1f) / (woody ? 8f : 0.4f);
                Hit(s, at, s.level + 10f * Mathf.Log10(size), Mathf.Clamp(Mathf.Pow(size, -0.2f), 0.75f, 1.4f));
                return;
            }
    }

    void Hit(Sound s, Vector3 at, float level, float pitch)
    {
        var cam = Camera.main;
        if (cam == null) return;
        float d = Vector3.Distance(cam.transform.position, at), ear = level - Far(d);
        if (ear < thresholdDb) return;
        // a field of stems going at once is a rustle, not a thousand voices
        if (Time.time - _startedAt > 0.1f) { _startedAt = Time.time; _started = 0; }
        if (_started >= 6) return;
        Voice v = null;
        foreach (var o in _voices) if (Time.time >= o.until) { v = o; break; }
        if (v == null && _voices.Count < maxVoices) _voices.Add(v = new Voice { source = Source("hit", true) });
        if (v == null)
        {
            foreach (var o in _voices) if (v == null || o.level < v.level) v = o;
            if (v.level >= ear) return;                  // all the others are louder
            v.source.Stop();
        }
        _started++;
        v.level = ear;
        v.source.clip = s.clips[Random.Range(0, s.clips.Length)];
        v.source.pitch = pitch * Random.Range(0.94f, 1.06f);
        v.source.transform.position = at;
        v.source.volume = Gain(ear);
        float delay = d / SoundMs;                        // seen before it is heard
        v.until = Time.time + delay + v.source.clip.length / v.source.pitch;
        v.source.PlayDelayed(delay);
    }

    void OnDestroy()
    {
        if (Active == this) Active = null;
        foreach (var c in _owned) if (c != null) Destroy(c);
    }
}
