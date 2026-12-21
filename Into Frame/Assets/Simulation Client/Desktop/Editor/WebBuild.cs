#if UNITY_EDITOR
using System.IO;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// Into Frame > Build For The Website: the desktop test bed (Scenes/BundleTest.unity) as a Web
/// player on WebGPU, written to <repo>/docs/unity/, the project site's folder for it. The scenes
/// are not in the build: the page loads them from the site's viewer/scenes/ beside it, so the
/// build stays small. GitHub Pages sends no Content-Encoding header, so the files are compressed
/// with the decompression fallback (the loader unpacks them itself). Needs the Web Build Support
/// module. Then commit docs/unity/ and push.
/// </summary>
public static class WebBuild
{
    const string Scene = "Assets/Scenes/BundleTest.unity";

    [MenuItem("Into Frame/Build For The Website (WebGPU)")]
    public static void Build()
    {
        if (!BuildPipeline.IsBuildTargetSupported(BuildTargetGroup.WebGL, BuildTarget.WebGL))
        {
            Debug.LogError("[WebBuild] This editor has no Web Build Support module. Unity Hub > Installs > "
                + Application.unityVersion + " > Manage > Add modules > Web Build Support, then restart the editor.");
            return;
        }
        string outDir = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "docs", "unity"));
        PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.WebGL, false);
        PlayerSettings.SetGraphicsAPIs(BuildTarget.WebGL, new[] { GraphicsDeviceType.WebGPU });
        PlayerSettings.WebGL.compressionFormat = WebGLCompressionFormat.Brotli;
        PlayerSettings.WebGL.decompressionFallback = true;
        PlayerSettings.WebGL.maximumMemorySize = 4096;      // a scene's textures and meshes, decoded
        PlayerSettings.WebGL.dataCaching = true;
        PlayerSettings.WebGL.exceptionSupport = WebGLExceptionSupport.ExplicitlyThrownExceptionsOnly;
        BundleShaderIncluder.Include();

        var options = new BuildPlayerOptions
        {
            scenes = new[] { Scene },
            locationPathName = outDir,
            target = BuildTarget.WebGL,
            options = BuildOptions.None,
        };
        var report = BuildPipeline.BuildPlayer(options);
        var s = report.summary;
        if (s.result == UnityEditor.Build.Reporting.BuildResult.Succeeded)
            Debug.Log($"[WebBuild] built {outDir} ({s.totalSize / (1024f * 1024f):F1} MB). Commit docs/unity/ and push; it is served at <site>/unity/ (add #shark-fin etc. for a scene).");
        else
            Debug.LogError($"[WebBuild] {s.result}: {s.totalErrors} error(s); see the Console.");
    }
}
#endif
