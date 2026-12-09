using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Reads one object's physics block from a bundle's physics section ("objects", FORMAT
/// "physics.objects"; written by server/physics/blocks.py). Every number in a block is
/// {"v": value, "src": where it came from, "conf": 0-1}; these helpers return the value and,
/// where asked, the source, so a component can show in the Inspector what a number rests on
/// (prior, llm, scaling, physics, probe:&lt;id&gt;).
/// Positions in a block are in the model's own frame as the bundle's GLB has it (GL); Unity's
/// is that with x negated (the same turn WindGrid and WaterGrid make).
/// UNCOMPILED: written without Unity. See PHYSICS.md "Object blocks".
/// </summary>
public static class IFPhysicsBlock
{
    public static object Slot(object block, params string[] path)
    {
        object o = block;
        foreach (var p in path) { o = BundleJson.Get(o, p); if (o == null) return null; }
        return o;
    }

    public static bool Has(object block, params string[] path) => BundleJson.Get(Slot(block, path), "v") != null;

    public static float F(object block, float def, params string[] path)
    {
        var s = Slot(block, path);
        return s == null ? def : BundleJson.F(s, "v", def);
    }

    public static string S(object block, string def, params string[] path)
    {
        var s = Slot(block, path);
        return s == null ? def : BundleJson.S(s, "v", def);
    }

    public static string Source(object block, params string[] path)
    {
        var s = Slot(block, path);
        return s == null ? "" : $"{BundleJson.S(s, "src", "?")} ({BundleJson.F(s, "conf", 0f):F2})";
    }

    public static Vector3 V3(object block, Vector3 def, params string[] path)
    {
        var s = Slot(block, path);
        var f = s == null ? null : BundleJson.Floats(s, "v");
        return f != null && f.Length >= 3 ? ToUnity(new Vector3(f[0], f[1], f[2])) : def;
    }

    /// <summary>A GL model-frame point in Unity's model frame.</summary>
    public static Vector3 ToUnity(Vector3 gl) => new Vector3(-gl.x, gl.y, gl.z);

    public static Vector3 Point(object o, string key)
    {
        var f = BundleJson.Floats(o, key);
        return f != null && f.Length >= 3 ? ToUnity(new Vector3(f[0], f[1], f[2])) : Vector3.zero;
    }

    public static string Kind(object block) => BundleJson.S(block, "kind", "static");
    public static string Archetype(object block) => BundleJson.S(BundleJson.Obj(block, "skeleton"), "archetype", "");
}
