using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;

namespace SpatialLive.LiveAsk.Editor
{
    // Batch build of a dev app that installs beside the main one:
    //   Unity -batchmode -quit -projectPath unity -buildTarget Android -executeMethod SpatialLive.LiveAsk.Editor.LiveAskBuild.BuildDev -logFile -
    // Writes unity/Builds/SpatialLive-dev.apk as com.spatiallive.app.dev ("SpatialLive Dev"); the project's own ID and name are
    // put back afterwards, so ProjectSettings stays unchanged.
    public static class LiveAskBuild
    {
        const string DevId = "com.spatiallive.app.dev", DevName = "SpatialLive Dev";

        [MenuItem("SpatialLive/Build Dev APK")]
        public static void BuildDev()
        {
            string id = PlayerSettings.GetApplicationIdentifier(UnityEditor.Build.NamedBuildTarget.Android);
            string name = PlayerSettings.productName;
            var scenes = EditorBuildSettings.scenes.Where(s => s.enabled).Select(s => s.path).ToArray();
            if (scenes.Length == 0) scenes = new[] { "Assets/Scenes/CaptureDemo.unity" };
            string output = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "Builds", "SpatialLive-dev.apk"));
            Directory.CreateDirectory(Path.GetDirectoryName(output));
            BuildReport report;
            try
            {
                PlayerSettings.SetApplicationIdentifier(UnityEditor.Build.NamedBuildTarget.Android, DevId);
                PlayerSettings.productName = DevName;
                EditorUserBuildSettings.buildAppBundle = false;
                report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
                {
                    scenes = scenes, locationPathName = output, target = BuildTarget.Android, options = BuildOptions.None,
                });
            }
            finally
            {
                PlayerSettings.SetApplicationIdentifier(UnityEditor.Build.NamedBuildTarget.Android, id);
                PlayerSettings.productName = name;
                AssetDatabase.SaveAssets();
            }
            Debug.Log($"SpatialLive live ask: build {report.summary.result}: {output}, {report.summary.totalErrors} errors, {report.summary.totalTime}");
            if (Application.isBatchMode) EditorApplication.Exit(report.summary.result == BuildResult.Succeeded ? 0 : 1);
        }
    }
}
