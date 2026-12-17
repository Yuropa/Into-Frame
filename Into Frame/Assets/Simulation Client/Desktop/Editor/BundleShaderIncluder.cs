#if UNITY_EDITOR
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEngine;

/// <summary>
/// The bundle shaders are created from code (Shader.Find), so a player build drops them unless
/// they are in Project Settings > Graphics > Always Included Shaders. This adds them there
/// before every build (and from the menu: Into Frame > Include Bundle Shaders In Builds),
/// finding them by name, so no shader GUID has to be written by hand.
/// </summary>
public class BundleShaderIncluder : IPreprocessBuildWithReport
{
    static readonly string[] Names =
    {
        "IntoFrame/Bundle/Surface", "IntoFrame/Bundle/Water", "IntoFrame/Bundle/Sky",
        "IntoFrame/Bundle/Grass", "IntoFrame/Physics/DebugField",
        "Universal Render Pipeline/Unlit",        // PhotoOverlay
    };

    public int callbackOrder => 0;

    public void OnPreprocessBuild(BuildReport report) => Include();

    [MenuItem("Into Frame/Include Bundle Shaders In Builds")]
    public static void Include()
    {
        var settings = AssetDatabase.LoadAssetAtPath<Object>("ProjectSettings/GraphicsSettings.asset");
        if (settings == null) { Debug.LogWarning("[BundleShaderIncluder] ProjectSettings/GraphicsSettings.asset not found"); return; }
        var so = new SerializedObject(settings);
        var list = so.FindProperty("m_AlwaysIncludedShaders");
        if (list == null || !list.isArray) { Debug.LogWarning("[BundleShaderIncluder] m_AlwaysIncludedShaders not found"); return; }

        int added = 0;
        foreach (var name in Names)
        {
            var shader = FindByName(name);
            if (shader == null) { Debug.LogWarning($"[BundleShaderIncluder] shader {name} not found in the project"); continue; }
            bool present = false;
            for (int i = 0; i < list.arraySize; i++)
                if (list.GetArrayElementAtIndex(i).objectReferenceValue == shader) { present = true; break; }
            if (present) continue;
            int at = list.arraySize;
            list.InsertArrayElementAtIndex(at);
            list.GetArrayElementAtIndex(at).objectReferenceValue = shader;
            added++;
        }
        if (added > 0)
        {
            so.ApplyModifiedProperties();
            AssetDatabase.SaveAssets();
            Debug.Log($"[BundleShaderIncluder] added {added} bundle shader(s) to Always Included Shaders");
        }
    }

    static Shader FindByName(string name)
    {
        var s = Shader.Find(name);
        if (s != null) return s;
        foreach (var guid in AssetDatabase.FindAssets("t:Shader"))
        {
            var sh = AssetDatabase.LoadAssetAtPath<Shader>(AssetDatabase.GUIDToAssetPath(guid));
            if (sh != null && sh.name == name) return sh;
        }
        return null;
    }
}
#endif
