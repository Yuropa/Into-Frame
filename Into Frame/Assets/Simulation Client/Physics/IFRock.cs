using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// A rock to throw: a ball cut by random planes into facets (so it is convex, and its collider
/// is its own shape), squashed, flat shaded, with a speckled grey-brown surface. A few shapes
/// are made once and shared. UNCOMPILED: written without Unity.
/// </summary>
public static class IFRock
{
    const int Shapes = 5;
    static readonly Mesh[] _meshes = new Mesh[Shapes];
    static readonly float[] _volumes = new float[Shapes];      // at radius 1
    static Material _material;
    static readonly System.Collections.Generic.List<GameObject> _thrown = new System.Collections.Generic.List<GameObject>();

    /// <summary>Every rock thrown so far that is still about, gone (a reset of the scene).</summary>
    public static void ClearThrown()
    {
        foreach (var go in _thrown) if (go != null) Object.Destroy(go);
        _thrown.Clear();
    }
    static MaterialPropertyBlock _tint;

    /// <summary>A rock of about this radius (m): mesh, renderer and convex collider, no Rigidbody.</summary>
    public static GameObject Make(float radiusM, out float volumeM3)
    {
        int k = Random.Range(0, Shapes);
        if (_meshes[k] == null) { _meshes[k] = BuildMesh(1000 + 37 * k); _volumes[k] = IFBody.Volume(_meshes[k]); }
        volumeM3 = _volumes[k] * radiusM * radiusM * radiusM;
        var go = new GameObject("thrown rock");
        _thrown.RemoveAll(g => g == null);
        _thrown.Add(go);
        go.transform.localScale = Vector3.one * radiusM;
        go.transform.rotation = Random.rotation;
        go.AddComponent<MeshFilter>().sharedMesh = _meshes[k];
        var r = go.AddComponent<MeshRenderer>();
        r.sharedMaterial = SharedMaterial();
        if (_tint == null) _tint = new MaterialPropertyBlock();
        float v = Random.Range(0.75f, 1.1f);
        _tint.SetColor("_BaseColor", new Color(v, v * 0.97f, v * 0.92f, 1f));
        r.SetPropertyBlock(_tint);
        var c = go.AddComponent<MeshCollider>();
        c.sharedMesh = _meshes[k];
        c.convex = true;
        return go;
    }

    static Material SharedMaterial()
    {
        if (_material != null) return _material;
        var rp = GraphicsSettings.currentRenderPipeline;
        var basis = rp != null ? rp.defaultMaterial : null;
        _material = basis != null ? new Material(basis) : new Material(Shader.Find("Universal Render Pipeline/Lit"));
        _material.name = "rock";
        const int n = 64;
        var tex = new Texture2D(n, n, TextureFormat.RGBA32, true) { name = "rock", wrapMode = TextureWrapMode.Repeat };
        var rnd = new System.Random(5);
        var px = new Color[n * n];
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
            {
                float blotch = Mathf.PerlinNoise(x * 0.09f, y * 0.09f), grain = (float)rnd.NextDouble();
                float g = 0.30f + 0.22f * blotch + 0.14f * (grain - 0.5f) + (grain > 0.96f ? 0.15f : 0f);
                px[y * n + x] = new Color(g * 1.03f, g, g * 0.93f, 1f);
            }
        tex.SetPixels(px);
        tex.Apply(true, true);
        _material.SetTexture("_BaseMap", tex);
        _material.SetFloat("_Smoothness", 0.12f);
        _material.SetFloat("_Metallic", 0f);
        return _material;
    }

    static Mesh BuildMesh(int seed)
    {
        var rnd = new System.Random(seed);
        float R(float a, float b) => a + (b - a) * (float)rnd.NextDouble();

        // an octahedron's faces, each split into steps x steps triangles and pushed out to the ball
        const int steps = 5;
        var cuts = new Vector4[11];
        for (int i = 0; i < cuts.Length; i++)
        {
            Vector3 n;
            do n = new Vector3(R(-1f, 1f), R(-1f, 1f), R(-1f, 1f)); while (n.sqrMagnitude < 0.05f || n.sqrMagnitude > 1f);
            n.Normalize();
            cuts[i] = new Vector4(n.x, n.y, n.z, R(0.62f, 0.88f));
        }
        var squash = new Vector3(R(1.1f, 1.3f), R(0.75f, 0.95f), R(0.9f, 1.1f));

        Vector3 Shape(Vector3 p)
        {
            p.Normalize();
            foreach (var c in cuts)           // what sticks out past a cut lies on it
            {
                var n = new Vector3(c.x, c.y, c.z);
                float over = Vector3.Dot(p, n) - c.w;
                if (over > 0f) p *= c.w / (over + c.w);
            }
            return Vector3.Scale(p, squash);
        }

        var v = new System.Collections.Generic.List<Vector3>();
        var nrm = new System.Collections.Generic.List<Vector3>();
        var uv = new System.Collections.Generic.List<Vector2>();
        void Tri(Vector3 a, Vector3 b, Vector3 c)
        {
            a = Shape(a); b = Shape(b); c = Shape(c);
            Vector3 n = Vector3.Cross(b - a, c - a);
            if (n.sqrMagnitude < 1e-12f) return;
            if (Vector3.Dot(n, a + b + c) < 0f) { (b, c) = (c, b); n = -n; }   // Unity: clockwise from outside, normal = cross
            n.Normalize();
            // the surface laid on each facet from the side it faces most
            float ax = Mathf.Abs(n.x), ay = Mathf.Abs(n.y), az = Mathf.Abs(n.z);
            foreach (var p in new[] { a, b, c })
            {
                v.Add(p); nrm.Add(n);
                uv.Add(0.5f * (ax >= ay && ax >= az ? new Vector2(p.y, p.z) : ay >= az ? new Vector2(p.x, p.z) : new Vector2(p.x, p.y)));
            }
        }
        for (int o = 0; o < 8; o++)
        {
            var X = new Vector3((o & 1) == 0 ? 1f : -1f, 0f, 0f);
            var Y = new Vector3(0f, (o & 2) == 0 ? 1f : -1f, 0f);
            var Z = new Vector3(0f, 0f, (o & 4) == 0 ? 1f : -1f);
            Vector3 At(int i, int j) => (X * (steps - i - j) + Y * i + Z * j) / steps;
            for (int i = 0; i < steps; i++)
                for (int j = 0; j < steps - i; j++)
                {
                    Tri(At(i, j), At(i + 1, j), At(i, j + 1));
                    if (i + j < steps - 1) Tri(At(i + 1, j), At(i + 1, j + 1), At(i, j + 1));
                }
        }
        var idx = new int[v.Count];
        for (int i = 0; i < idx.Length; i++) idx[i] = i;
        var mesh = new Mesh { name = $"rock {seed}" };
        mesh.SetVertices(v);
        mesh.SetNormals(nrm);
        mesh.SetUVs(0, uv);
        mesh.SetTriangles(idx, 0, true);
        mesh.RecalculateBounds();
        return mesh;
    }
}
