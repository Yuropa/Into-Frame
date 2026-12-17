using UnityEngine;

/// <summary>
/// What every loose thing in a scene is subject to, whatever it is. PhysX has gravity, contacts,
/// friction and bounce; this adds the air (IFWindForce), the water (IFBuoyancy, IFWaterSplash)
/// the plants it goes through (IFPlantTouch) and the sound of its knocks (IFSoundBody). Give a thing a collider and a Rigidbody with
/// its mass, then call Attach. UNCOMPILED: written without Unity.
/// </summary>
public static class IFBody
{
    /// <summary>volumeM3: the solid volume, which is what floats or sinks it (0: not known).</summary>
    public static IFWindForce Attach(GameObject go, float volumeM3, bool hasWater)
    {
        var wind = go.AddComponent<IFWindForce>();
        wind.verticalDrag = true;
        go.AddComponent<IFPlantTouch>();
        go.AddComponent<IFSoundBody>();
        if (hasWater)
        {
            go.AddComponent<IFBuoyancy>().volumeM3 = volumeM3;
            go.AddComponent<IFWaterSplash>();
        }
        return wind;
    }

    /// <summary>A solid's density (kg/m3) and the bounce of a hard knock against it, from the
    /// name of its material in the physics block. False: a name it does not know.</summary>
    public static bool Material(string name, out float density, out float restitution)
    {
        density = 0f; restitution = 0f;
        if (string.IsNullOrEmpty(name)) return false;
        string s = name.ToLowerInvariant();
        bool Has(params string[] words) { foreach (var w in words) if (s.Contains(w)) return true; return false; }
        if (Has("timber", "wood")) { density = Has("iron", "steel") ? 1000f : 600f; restitution = 0.35f; return true; }
        if (Has("sandstone", "mudstone")) { density = 2300f; restitution = 0.3f; return true; }
        if (Has("stone", "masonry", "basalt", "granite", "concrete", "brick", "paving", "cobble", "rock")) { density = 2600f; restitution = 0.4f; return true; }
        if (Has("iron", "steel", "metal", "zinc", "bronze")) { density = 7600f; restitution = 0.45f; return true; }
        return false;
    }

    /// <summary>The volume a closed mesh encloses, in its own units cubed.</summary>
    public static float Volume(Mesh mesh)
    {
        var v = mesh.vertices; var t = mesh.triangles;
        float sum = 0f;
        for (int i = 0; i + 2 < t.Length; i += 3) sum += Vector3.Dot(v[t[i]], Vector3.Cross(v[t[i + 1]], v[t[i + 2]]));
        return Mathf.Abs(sum) / 6f;
    }
}
