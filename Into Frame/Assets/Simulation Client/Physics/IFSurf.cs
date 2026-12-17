using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Waves crashing: where the water grid meets a face that stands out of it (a cliff, a rock, a
/// wall), water coming up fast is thrown into the air, up and back off it, at a few times the
/// speed it rose with; and where a wave falls over in the shallows its lip throws a low spray
/// ahead. Both are found from the bed and the simulated surface, so any shore does it, and both
/// are as big as the wave is. UNCOMPILED: written without Unity.
/// </summary>
public class IFSurf : MonoBehaviour
{
    [Tooltip("Water coming up a face slower than this only laps at it (m/s).")]
    public float minRise = 0.6f;
    [Range(0f, 4f)] public float sprayGain = 1f;
    [Tooltip("Clouds of spray a frame, at most.")]
    public int budget = 120;
    const float JetRatio = 3f, MaxRise = 4f;

    struct Cell { public int cell; public Vector2 at, away; public float deep, quiet; }
    readonly List<Cell> _faces = new List<Cell>(), _shallows = new List<Cell>();
    WaterGrid _water;
    float[] _wasFace, _wasShallow;
    float _wasAt;
    int _seen = -1;

    public void Init(WaterGrid water)
    {
        _water = water;
        water.RockFaces(0.8f, (cell, at, away) => _faces.Add(new Cell { cell = cell, at = at, away = away }));
        if (water.HasShore) water.Shallows(2.5f, (cell, at, deep) => _shallows.Add(new Cell { cell = cell, at = at, deep = deep }));
        _wasFace = new float[_faces.Count];
        _wasShallow = new float[_shallows.Count];
    }

    void Update()
    {
        if (_water == null || !_water.simulate || _water.Settling || _water.SurfaceFrame == _seen) return;
        float dt = Time.time - _wasAt;
        bool first = _seen < 0 || dt > 0.25f || dt <= 1e-4f;
        _seen = _water.SurfaceFrame; _wasAt = Time.time;
        int left = budget;
        Faces(dt, first, ref left);
        Lips(dt, first, ref left);
    }

    static Vector3 ToWorld(Vector2 gl) => new Vector3(-gl.x, 0f, gl.y);
    static float Falls(float up) => 2f * up / Mathf.Abs(Physics.gravity.y);

    void Faces(float dt, bool first, ref int left)
    {
        if (_faces.Count == 0) return;
        int start = Random.Range(0, _faces.Count);            // the budget is shared out from a random start
        for (int n = 0; n < _faces.Count; n++)
        {
            int i = (start + n) % _faces.Count;
            var f = _faces[i];
            float eta = _water.EtaAt(f.cell), rise = first ? 0f : (eta - _wasFace[i]) / dt;
            _wasFace[i] = eta;
            // what runs at the face is stopped by it, and goes up too
            rise += 0.5f * Mathf.Max(-Vector2.Dot(_water.FlowAt(f.cell), f.away), 0f) * (rise > 0f ? 1f : 0f);
            if (rise < minRise || eta < 0.05f || Time.time < f.quiet || left <= 0) continue;
            rise = Mathf.Min(rise, MaxRise);
            float width = _water.CellSize, jet = JetRatio * rise;
            int count = Mathf.Min(Mathf.RoundToInt((1f + 2f * rise) * sprayGain), left);
            left -= count;
            f.quiet = Time.time + Random.Range(0.12f, 0.4f);
            _faces[i] = f;
            Vector3 p = _water.GLToWorld(f.at, _water.LevelGL + eta), back = ToWorld(f.away), along = new Vector3(-back.z, 0f, back.x);
            for (int k = 0; k < count; k++)
            {
                float v = jet * Random.Range(0.35f, 1f);
                IFWaterSplash.Burst(p + along * (Random.Range(-0.5f, 0.5f) * width),
                                    Vector3.up * v + back * (v * Random.Range(0.05f, 0.3f)) + along * (v * Random.Range(-0.2f, 0.2f)),
                                    Random.Range(0.5f, 1.1f) * (0.5f + 0.5f * rise), Falls(v), Random.Range(0.3f, 0.65f));
            }
        }
    }

    void Lips(float dt, bool first, ref int left)
    {
        if (_shallows.Count == 0) return;
        int start = Random.Range(0, _shallows.Count);
        for (int n = 0; n < _shallows.Count; n++)
        {
            int i = (start + n) % _shallows.Count;
            var f = _shallows[i];
            float eta = _water.EtaAt(f.cell), rise = first ? 0f : (eta - _wasShallow[i]) / dt;
            _wasShallow[i] = eta;
            // the front of a wave that stands over half its depth: it is falling over here
            if (rise < 0.7f || eta < 0.25f || eta < 0.45f * f.deep || Time.time < f.quiet || left <= 0) continue;
            left--;
            f.quiet = Time.time + Random.Range(0.3f, 0.8f);
            _shallows[i] = f;
            Vector3 run = ToWorld(_water.FlowAt(f.cell));
            float up = Random.Range(0.8f, 2f) * Mathf.Sqrt(eta) * 1.5f;
            IFWaterSplash.Burst(_water.GLToWorld(f.at, _water.LevelGL + eta) + new Vector3(Random.Range(-0.5f, 0.5f), 0f, Random.Range(-0.5f, 0.5f)) * _water.CellSize,
                                Vector3.up * up + run * Random.Range(1f, 1.6f), Random.Range(0.6f, 1.2f) * (0.5f + eta) * Mathf.Sqrt(Mathf.Max(sprayGain, 0f)), Falls(up) + 0.3f, Random.Range(0.25f, 0.5f));
        }
    }
}
