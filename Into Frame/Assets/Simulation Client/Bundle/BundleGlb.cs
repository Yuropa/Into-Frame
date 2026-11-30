using System;
using System.Collections.Generic;
using System.Text;
using UnityEngine;

/// <summary>
/// Reads the GLBs of a scene bundle (docs/viewer/FORMAT.md) into Unity meshes, mirrored from
/// the bundle's GL frame into Unity's (x negated, triangles rewound, v flipped), each node's
/// matrix baked into its mesh. Unlike glTFast it keeps what the bundle puts beside the standard
/// attributes: node extras (role, overlayOrder, kind), material extras (foliage), and the
/// water's _CURRENT / _SHORE / _SWELL (into UV1 and UV2, where Bundle/Water.shader reads them).
/// The bundle uses a small subset of glTF (one triangle primitive per mesh, float / uint32 /
/// normalized ubyte accessors, embedded PNG / JPEG); anything else is reported, not guessed.
/// </summary>
public class BundleGlb
{
    public class Piece
    {
        public string name;
        public Dictionary<string, object> extras;   // node extras (may be empty)
        public Mesh mesh;
        public MaterialSpec material;
    }

    public class MaterialSpec
    {
        public int textureIndex = -1;
        public int occlusionIndex = -1;   // glTF occlusionTexture (R): darkens the ambient light only
        public Color baseColorFactor = Color.white;
        public string alphaMode = "OPAQUE";
        public float alphaCutoff = 0.5f;
        public bool doubleSided;
        public bool unlit;
        public bool foliage;
        public Dictionary<string, object> extras;
    }

    public readonly List<Piece> pieces = new();
    readonly Dictionary<string, object> _json;
    readonly byte[] _bin;
    readonly Dictionary<(int, bool, bool), Texture2D> _textures = new();

    // ── frame ──────────────────────────────────────────────────────────────────
    static readonly Matrix4x4 Mirror = Matrix4x4.Scale(new Vector3(-1f, 1f, 1f));

    /// <summary>A GL-frame matrix (16 floats, column-major) in Unity's frame: S M S.</summary>
    public static Matrix4x4 ToUnity(float[] m)
    {
        var g = new Matrix4x4();
        for (int c = 0; c < 4; c++)
            for (int r = 0; r < 4; r++)
                g[r, c] = m[c * 4 + r];
        return Mirror * g * Mirror;
    }

    public static Vector3 ToUnity(Vector3 gl) => new Vector3(-gl.x, gl.y, gl.z);

    // ── parsing ────────────────────────────────────────────────────────────────
    public static BundleGlb Parse(byte[] glb, string label)
    {
        if (glb.Length < 20 || BitConverter.ToUInt32(glb, 0) != 0x46546C67)
            throw new FormatException($"{label}: not a GLB");
        int jsonLen = (int)BitConverter.ToUInt32(glb, 12);
        if (BitConverter.ToUInt32(glb, 16) != 0x4E4F534A) throw new FormatException($"{label}: first chunk is not JSON");
        string text = Encoding.UTF8.GetString(glb, 20, jsonLen);
        byte[] bin = null;
        int at = 20 + jsonLen;
        if (at + 8 <= glb.Length && BitConverter.ToUInt32(glb, at + 4) == 0x004E4942)
        {
            int binLen = (int)BitConverter.ToUInt32(glb, at);
            bin = new byte[binLen];
            Buffer.BlockCopy(glb, at + 8, bin, 0, binLen);
        }
        var g = new BundleGlb(BundleJson.Parse(text) as Dictionary<string, object>, bin);
        g.ReadNodes(label);
        return g;
    }

    BundleGlb(Dictionary<string, object> json, byte[] bin) { _json = json; _bin = bin; }

    void ReadNodes(string label)
    {
        var nodes = BundleJson.Arr(_json, "nodes") ?? new List<object>();
        var meshes = BundleJson.Arr(_json, "meshes");
        // Only the scene's root nodes and their children, with their matrices composed.
        var scenes = BundleJson.Arr(_json, "scenes");
        var roots = new List<int>();
        var sceneNodes = scenes != null && scenes.Count > 0 ? BundleJson.Arr(scenes[BundleJson.I(_json, "scene", 0)], "nodes") : null;
        if (sceneNodes != null) foreach (var n in sceneNodes) roots.Add((int)(double)n);
        else for (int k = 0; k < nodes.Count; k++) roots.Add(k);
        foreach (int r in roots) Walk(nodes, meshes, r, Matrix4x4.identity, label);
    }

    void Walk(List<object> nodes, List<object> meshes, int index, Matrix4x4 parentGL, string label)
    {
        var node = nodes[index];
        Matrix4x4 local = Matrix4x4.identity;
        var m = BundleJson.Floats(node, "matrix");
        if (m != null && m.Length == 16)
        {
            for (int c = 0; c < 4; c++)
                for (int r = 0; r < 4; r++)
                    local[r, c] = m[c * 4 + r];
        }
        else
        {
            var t = BundleJson.Floats(node, "translation");
            var q = BundleJson.Floats(node, "rotation");
            var s = BundleJson.Floats(node, "scale");
            // glTF's quaternion is right-handed GL; as a matrix of numbers it is the same.
            var rot = q != null ? Matrix4x4.Rotate(new Quaternion(q[0], q[1], q[2], q[3])) : Matrix4x4.identity;
            local = Matrix4x4.Translate(t != null ? new Vector3(t[0], t[1], t[2]) : Vector3.zero) * rot
                  * Matrix4x4.Scale(s != null ? new Vector3(s[0], s[1], s[2]) : Vector3.one);
        }
        var world = parentGL * local;
        if (BundleJson.Has(node, "mesh"))
        {
            var prims = BundleJson.Arr(meshes[BundleJson.I(node, "mesh", 0)], "primitives");
            string name = BundleJson.S(node, "name", $"node{index}");
            for (int p = 0; p < prims.Count; p++)
            {
                var prim = prims[p];
                if (BundleJson.I(prim, "mode", 4) != 4) { Debug.LogWarning($"[BundleGlb] {label}/{name}: not triangles, skipped"); continue; }
                pieces.Add(new Piece
                {
                    name = prims.Count > 1 ? $"{name}_{p}" : name,
                    extras = BundleJson.Obj(node, "extras") ?? new Dictionary<string, object>(),
                    mesh = BuildMesh(prim, world, $"{label}/{name}"),
                    material = ReadMaterial(BundleJson.I(prim, "material", -1)),
                });
            }
        }
        var children = BundleJson.Arr(node, "children");
        if (children != null) foreach (var c in children) Walk(nodes, meshes, (int)(double)c, world, label);
    }

    Mesh BuildMesh(object prim, Matrix4x4 nodeGL, string label)
    {
        var attrs = BundleJson.Obj(prim, "attributes");
        var pos = ReadFloats(BundleJson.I(attrs, "POSITION", -1), 3, label);
        int n = pos.Length / 3;
        // Unity frame: S * M_gl * v; normals by M's inverse transpose, then S.
        var mU = Mirror * nodeGL;
        var nU = Mirror * nodeGL.inverse.transpose;
        var v = new Vector3[n];
        for (int k = 0; k < n; k++) v[k] = mU.MultiplyPoint3x4(new Vector3(pos[3 * k], pos[3 * k + 1], pos[3 * k + 2]));
        var mesh = new Mesh { name = label };
        mesh.indexFormat = n > 65535 ? UnityEngine.Rendering.IndexFormat.UInt32 : UnityEngine.Rendering.IndexFormat.UInt16;
        mesh.SetVertices(v);

        if (attrs.ContainsKey("NORMAL"))
        {
            var nr = ReadFloats(BundleJson.I(attrs, "NORMAL", -1), 3, label);
            var nn = new Vector3[n];
            for (int k = 0; k < n; k++) nn[k] = nU.MultiplyVector(new Vector3(nr[3 * k], nr[3 * k + 1], nr[3 * k + 2])).normalized;
            mesh.SetNormals(nn);
        }
        if (attrs.ContainsKey("TEXCOORD_0"))
        {
            var t = ReadFloats(BundleJson.I(attrs, "TEXCOORD_0", -1), 2, label);
            var uv = new Vector2[n];
            for (int k = 0; k < n; k++) uv[k] = new Vector2(t[2 * k], 1f - t[2 * k + 1]);   // glTF v runs down
            mesh.SetUVs(0, uv);
        }
        if (attrs.ContainsKey("COLOR_0"))
        {
            int acc = BundleJson.I(attrs, "COLOR_0", -1);
            string type = BundleJson.S(Accessor(acc), "type");
            var c = ReadFloats(acc, type == "VEC3" ? 3 : 4, label);
            int w = type == "VEC3" ? 3 : 4;
            var col = new Color[n];
            for (int k = 0; k < n; k++) col[k] = new Color(c[w * k], c[w * k + 1], c[w * k + 2], w == 4 ? c[w * k + 3] : 1f);
            mesh.SetColors(col);
        }
        // The water's own attributes (FORMAT "water.glb"), kept in the bundle's GL frame: the
        // shader runs water.glsl in that frame. Absent: still water, far from shore.
        if (attrs.ContainsKey("_CURRENT") || attrs.ContainsKey("_SHORE") || attrs.ContainsKey("_SWELL"))
        {
            var cur = attrs.ContainsKey("_CURRENT") ? ReadFloats(BundleJson.I(attrs, "_CURRENT", -1), 2, label) : null;
            var sh = attrs.ContainsKey("_SHORE") ? ReadFloats(BundleJson.I(attrs, "_SHORE", -1), 1, label) : null;
            var sw = attrs.ContainsKey("_SWELL") ? ReadFloats(BundleJson.I(attrs, "_SWELL", -1), 2, label) : null;
            var uv1 = new Vector2[n];
            var uv2 = new Vector4[n];
            for (int k = 0; k < n; k++)
            {
                uv1[k] = cur != null ? new Vector2(cur[2 * k], cur[2 * k + 1]) : Vector2.zero;
                uv2[k] = new Vector4(sh != null ? sh[k] : 400f, sw != null ? sw[2 * k] : 0f, sw != null ? sw[2 * k + 1] : 0f, 0f);
            }
            mesh.SetUVs(1, uv1);
            mesh.SetUVs(2, uv2);
        }

        // The scene light baked per vertex (FORMAT "_LIGHT": sun seen, sky seen, photo), in UV3,
        // where Bundle/Surface.shader reads it (lighting.glsl).
        if (attrs.ContainsKey("_LIGHT"))
        {
            var lt = ReadFloats(BundleJson.I(attrs, "_LIGHT", -1), 3, label);
            var uv3 = new Vector3[n];
            for (int k = 0; k < n; k++) uv3[k] = new Vector3(lt[3 * k], lt[3 * k + 1], lt[3 * k + 2]);
            mesh.SetUVs(3, uv3);
        }

        // The terrain detail's layer weights (FORMAT "_DETAILW"), in UV4, where
        // Bundle/Surface.shader reads them (terrain.glsl).
        if (attrs.ContainsKey("_DETAILW"))
        {
            var dw = ReadFloats(BundleJson.I(attrs, "_DETAILW", -1), 4, label);   // VEC4 normalized bytes, w unused
            var uv4 = new Vector3[n];
            for (int k = 0; k < n; k++) uv4[k] = new Vector3(dw[4 * k], dw[4 * k + 1], dw[4 * k + 2]);
            mesh.SetUVs(4, uv4);
        }

        int[] idx;
        if (BundleJson.Has(prim, "indices")) idx = ReadIndices(BundleJson.I(prim, "indices", -1), label);
        else { idx = new int[n]; for (int k = 0; k < n; k++) idx[k] = k; }
        // The mirror turns the winding; turn it back (and again if the node's matrix mirrors).
        bool flip = nodeGL.determinant > 0f;
        if (flip)
            for (int k = 0; k + 2 < idx.Length; k += 3) (idx[k + 1], idx[k + 2]) = (idx[k + 2], idx[k + 1]);
        mesh.SetTriangles(idx, 0, true);
        if (!attrs.ContainsKey("NORMAL")) mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        return mesh;
    }

    MaterialSpec ReadMaterial(int index)
    {
        var spec = new MaterialSpec();
        if (index < 0) return spec;
        var m = BundleJson.Arr(_json, "materials")[index];
        var pbr = BundleJson.Obj(m, "pbrMetallicRoughness");
        var f = BundleJson.Floats(pbr, "baseColorFactor");
        if (f != null && f.Length == 4) spec.baseColorFactor = new Color(f[0], f[1], f[2], f[3]);   // linear, as glTF
        var tex = BundleJson.Obj(pbr, "baseColorTexture");
        if (tex != null) spec.textureIndex = BundleJson.I(tex, "index", -1);
        var occ = BundleJson.Obj(m, "occlusionTexture");
        if (occ != null) spec.occlusionIndex = BundleJson.I(occ, "index", -1);
        spec.alphaMode = BundleJson.S(m, "alphaMode", "OPAQUE");
        spec.alphaCutoff = BundleJson.F(m, "alphaCutoff", 0.5f);
        spec.doubleSided = BundleJson.B(m, "doubleSided");
        spec.unlit = BundleJson.Has(BundleJson.Obj(m, "extensions"), "KHR_materials_unlit");
        spec.extras = BundleJson.Obj(m, "extras") ?? new Dictionary<string, object>();
        spec.foliage = BundleJson.B(spec.extras, "foliage");
        return spec;
    }

    /// <summary>The texture behind a material's base colour (sRGB), made once per mip choice.
    /// Wrap from the glTF sampler; mipmapped with trilinear and 16x anisotropy unless
    /// <paramref name="mips"/> is false. <paramref name="linear"/>: sampled as stored, with no sRGB
    /// decode in the sampler (an occlusion map; foliage, which the shader decodes after
    /// filtering, as render-scene does).</summary>
    public Texture2D Texture(int index, bool mips, bool linear = false)
    {
        if (index < 0) return null;
        if (_textures.TryGetValue((index, mips, linear), out var cached)) return cached;
        var t = BundleJson.Arr(_json, "textures")[index];
        var img = BundleJson.Arr(_json, "images")[BundleJson.I(t, "source", 0)];
        if (!BundleJson.Has(img, "bufferView")) throw new FormatException("image without a bufferView (external images are not part of the bundle format)");
        var bytes = View(BundleJson.I(img, "bufferView", 0));
        var tex = new Texture2D(2, 2, TextureFormat.RGBA32, mips, linear) { name = $"tex{index}" };
        if (!tex.LoadImage(bytes, false)) throw new FormatException($"image {index}: not a PNG or JPEG");
        var wrap = TextureWrapMode.Repeat;
        if (BundleJson.Has(t, "sampler"))
        {
            var smp = BundleJson.Arr(_json, "samplers")[BundleJson.I(t, "sampler", 0)];
            wrap = Wrap(BundleJson.I(smp, "wrapS", 10497));
            tex.wrapModeV = Wrap(BundleJson.I(smp, "wrapT", 10497));
            tex.wrapModeU = wrap;
        }
        else tex.wrapMode = wrap;
        tex.filterMode = mips ? FilterMode.Trilinear : FilterMode.Bilinear;
        tex.anisoLevel = mips ? 16 : 1;   // the viewer's max anisotropy: ground, water and backdrops at grazing angles
        tex.Apply(mips, true);    // build the mips from the full image; free the CPU copy
        _textures[(index, mips, linear)] = tex;
        return tex;
    }

    static TextureWrapMode Wrap(int gl) =>
        gl == 33071 ? TextureWrapMode.Clamp : gl == 33648 ? TextureWrapMode.Mirror : TextureWrapMode.Repeat;

    // ── accessors ──────────────────────────────────────────────────────────────
    object Accessor(int i) => BundleJson.Arr(_json, "accessors")[i];

    byte[] View(int i)
    {
        var bv = BundleJson.Arr(_json, "bufferViews")[i];
        int off = BundleJson.I(bv, "byteOffset", 0), len = BundleJson.I(bv, "byteLength", 0);
        var r = new byte[len];
        Buffer.BlockCopy(_bin, off, r, 0, len);
        return r;
    }

    static int Components(string type) => type switch
    {
        "SCALAR" => 1, "VEC2" => 2, "VEC3" => 3, "VEC4" => 4, "MAT4" => 16,
        _ => throw new FormatException($"accessor type {type}"),
    };

    float[] ReadFloats(int index, int want, string label)
    {
        if (index < 0) throw new FormatException($"{label}: missing accessor");
        var a = Accessor(index);
        int count = BundleJson.I(a, "count", 0);
        int comps = Components(BundleJson.S(a, "type"));
        int ct = BundleJson.I(a, "componentType", 5126);
        bool norm = BundleJson.B(a, "normalized");
        if (comps != want) throw new FormatException($"{label}: accessor {index} has {comps} components, {want} expected");
        var bv = BundleJson.Arr(_json, "bufferViews")[BundleJson.I(a, "bufferView", 0)];
        int size = ct == 5126 || ct == 5125 ? 4 : ct == 5123 || ct == 5122 ? 2 : 1;
        int stride = BundleJson.I(bv, "byteStride", comps * size);
        int start = BundleJson.I(bv, "byteOffset", 0) + BundleJson.I(a, "byteOffset", 0);
        var r = new float[count * comps];
        for (int k = 0; k < count; k++)
            for (int c = 0; c < comps; c++)
            {
                int o = start + k * stride + c * size;
                r[k * comps + c] = ct switch
                {
                    5126 => BitConverter.ToSingle(_bin, o),
                    5121 => norm ? _bin[o] / 255f : _bin[o],
                    5123 => norm ? BitConverter.ToUInt16(_bin, o) / 65535f : BitConverter.ToUInt16(_bin, o),
                    5120 => norm ? Mathf.Max((sbyte)_bin[o] / 127f, -1f) : (sbyte)_bin[o],
                    5122 => norm ? Mathf.Max(BitConverter.ToInt16(_bin, o) / 32767f, -1f) : BitConverter.ToInt16(_bin, o),
                    _ => throw new FormatException($"{label}: componentType {ct}"),
                };
            }
        return r;
    }

    int[] ReadIndices(int index, string label)
    {
        var a = Accessor(index);
        int count = BundleJson.I(a, "count", 0);
        int ct = BundleJson.I(a, "componentType", 5125);
        var bv = BundleJson.Arr(_json, "bufferViews")[BundleJson.I(a, "bufferView", 0)];
        int start = BundleJson.I(bv, "byteOffset", 0) + BundleJson.I(a, "byteOffset", 0);
        var r = new int[count];
        for (int k = 0; k < count; k++)
            r[k] = ct switch
            {
                5125 => (int)BitConverter.ToUInt32(_bin, start + 4 * k),
                5123 => BitConverter.ToUInt16(_bin, start + 2 * k),
                5121 => _bin[start + k],
                _ => throw new FormatException($"{label}: index componentType {ct}"),
            };
        return r;
    }
}
