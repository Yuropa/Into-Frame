using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Waves crashing on rock: wherever the water grid meets a face that stands out of it, water
/// coming up fast is thrown into the air. A face stops the wave, and the jet leaves at a few times
/// the speed the water rose with (about 3 on a steep face), up and back off the rock. The faces
/// are found from the bed, so every rock, wall or cliff at the water's edge does it.
/// UNCOMPILED: written without Unity.
/// </summary>
public class IFSurf : MonoBehaviour
{
    [Tooltip("Water coming up a face slower than this only laps at it (m/s).")]
    public float minRise = 0.6f;
    [Range(0f, 4f)] public float sprayGain = 1f;
    const float JetRatio = 3f, MaxRise = 4f;

    struct Face { public int cell; public Vector2 at, away; public float quiet; }
    readonly List<Face> _faces = new List<Face>();
    WaterGrid _water;
    float[] _was;
    float _wasAt;
    int _seen = -1;

    public void Init(WaterGrid water)
    {
        _water = water;
        water.RockFaces(0.8f, (cell, at, away) => _faces.Add(new Face { cell = cell, at = at, away = away }));
        _was = new float[_faces.Count];
    }

    void Update()
    {
        if (_water == null || _faces.Count == 0 || !_water.simulate || _water.SurfaceFrame == _seen) return;
        float dt = Time.time - _wasAt;
        bool first = _seen < 0 || dt > 0.25f || dt <= 1e-4f;
        _seen = _water.SurfaceFrame; _wasAt = Time.time;
        int budget = 300;                                     // particles a frame, shared out from a random start
        int start = Random.Range(0, _faces.Count);
        for (int n = 0; n < _faces.Count; n++)
        {
            int i = (start + n) % _faces.Count;
            var f = _faces[i];
            float eta = _water.EtaAt(f.cell), rise = first ? 0f : (eta - _was[i]) / dt;
            _was[i] = eta;
            if (rise < minRise || eta < 0.05f || Time.time < f.quiet || budget <= 0) continue;
            rise = Mathf.Min(rise, MaxRise);
            float width = _water.CellSize, jet = JetRatio * rise;
            int count = Mathf.Min(Mathf.RoundToInt(6f * rise * rise * width * sprayGain), 40, budget);
            budget -= count;
            f.quiet = Time.time + Random.Range(0.1f, 0.35f);
            _faces[i] = f;
            Vector3 p = _water.GLToWorld(f.at, _water.LevelGL + eta), back = new Vector3(-f.away.x, 0f, f.away.y), along = new Vector3(-back.z, 0f, back.x);
            for (int k = 0; k < count; k++)
            {
                float v = jet * Random.Range(0.3f, 1f);
                IFWaterSplash.Drop(p + along * (Random.Range(-0.5f, 0.5f) * width),
                                   Vector3.up * v + back * (v * Random.Range(0.05f, 0.35f)) + along * (v * Random.Range(-0.2f, 0.2f)),
                                   Random.Range(0.03f, 0.14f), 2f * v / Mathf.Abs(Physics.gravity.y), Random.Range(0.25f, 0.55f));
            }
        }
    }
}
