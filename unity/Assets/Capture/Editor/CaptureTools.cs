using System;
using System.Text;
using TMPro;
using UnityEditor;
using UnityEngine;
using UnityEngine.TextCore.LowLevel;
using UnityEngine.XR.OpenXR;
using UnityEngine.XR.OpenXR.Features.Meta;

namespace SpatialLive.Capture.Editor
{
    public static class CaptureTools
    {
        [MenuItem("SpatialLive/Enable Android RGB Camera Capture")]
        public static void EnableCameraCapture()
        {
            var settings = OpenXRSettings.GetSettingsForBuildTargetGroup(BuildTargetGroup.Android);
            var feature = settings != null ? settings.GetFeature<ARCameraFeature>() : null;
            if (feature == null)
            {
                Debug.LogError("Android Meta Quest Camera feature was not found. Check XR Plug-in Management.");
                return;
            }
            Undo.RecordObject(feature, "Enable camera image support");
            feature.enabled = true;
            feature.cameraImageSupportEnabled = true;
            EditorUtility.SetDirty(feature);
            AssetDatabase.SaveAssets();
            Debug.Log("Android camera image support enabled. Rebuild for the permission declarations to take effect.");
        }

        const string SimulateMenu = "SpatialLive/Simulate Quest in Editor";
        const string BundledMenu = "SpatialLive/Bundled Answers in Editor";

        [MenuItem(SimulateMenu, false, 100)]
        static void ToggleSimulateQuest() => QuestSimulation.Enabled = !QuestSimulation.Enabled;

        [MenuItem(SimulateMenu, true)]
        static bool ToggleSimulateQuestCheck()
        {
            Menu.SetChecked(SimulateMenu, QuestSimulation.Enabled);
            return !EditorApplication.isPlaying;
        }

        [MenuItem(BundledMenu, false, 101)]
        static void ToggleBundledAnswers() => QuestSimulation.BundledAnswers = !QuestSimulation.BundledAnswers;

        [MenuItem(BundledMenu, true)]
        static bool ToggleBundledAnswersCheck()
        {
            Menu.SetChecked(BundledMenu, QuestSimulation.BundledAnswers);
            return !EditorApplication.isPlaying;
        }

        [MenuItem("SpatialLive/Build UI Fonts")]
        public static void BuildUIFonts()
        {
            BuildFont("Assets/Capture/Fonts/Inter-Regular.ttf", UiStyle.BodyFontPath);
            BuildFont("Assets/Capture/Fonts/Outfit-SemiBold.ttf", UiStyle.TitleFontPath);
        }

        // Build a font that is missing (a fresh checkout adds a TTF before anyone has run the menu item).
        [InitializeOnLoadMethod]
        static void BuildMissingFonts()
        {
            // Code can reload during Play mode; then set up once Play stops.
            EditorApplication.playModeStateChanged -= SetUpAfterPlay;
            EditorApplication.playModeStateChanged += SetUpAfterPlay;
            EditorApplication.delayCall += SetUp;
        }

        static void SetUpAfterPlay(PlayModeStateChange change)
        {
            if (change == PlayModeStateChange.EnteredEditMode) EditorApplication.delayCall += SetUp;
        }

        static void SetUp()
        {
            {
                if (EditorApplication.isPlayingOrWillChangePlaymode) return;
                if (AssetDatabase.LoadAssetAtPath<TMP_FontAsset>("Assets/Resources/" + UiStyle.TitleFontPath + ".asset") == null)
                    BuildFont("Assets/Capture/Fonts/Outfit-SemiBold.ttf", UiStyle.TitleFontPath);
                EnableHandMenuGesture();
                SaveUiAssets();
            }
        }

        // The Quest build cannot load package assets by path: keep references to them in Resources.
        static void SaveUiAssets()
        {
            string path = "Assets/Resources/" + UiAssets.ResourcePath + ".asset";
            var existing = AssetDatabase.LoadAssetAtPath<UiAssets>(path);
            if (existing != null && existing.click != null) return;
            var assets = UiAssets.FromPackages();
            if (assets.click == null) { Debug.LogWarning("MRTK click sound not found at " + UiAssets.ClickPath); return; }
            System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(path));
            AssetDatabase.DeleteAsset(path);
            AssetDatabase.CreateAsset(assets, path);
            AssetDatabase.SaveAssets();
            Debug.Log("Saved " + path);
        }

        // PanelSummon reads Meta's left-hand menu gesture, which needs the Meta Hand Tracking Aim feature on Android.
        [MenuItem("SpatialLive/Enable Hand Menu Gesture")]
        public static void EnableHandMenuGesture()
        {
            var settings = OpenXRSettings.GetSettingsForBuildTargetGroup(BuildTargetGroup.Android);
            var feature = settings != null ? settings.GetFeature<UnityEngine.XR.Hands.OpenXR.MetaHandTrackingAim>() : null;
            if (feature == null) { Debug.LogWarning("Meta Hand Tracking Aim feature not found for Android."); return; }
            if (feature.enabled) return;
            feature.enabled = true;
            EditorUtility.SetDirty(feature);
            AssetDatabase.SaveAssets();
            Debug.Log("Enabled OpenXR feature Meta Hand Tracking Aim (Android) for the hand menu gesture.");
        }

        static void BuildFont(string ttfPath, string resourcePath)
        {
            var source = AssetDatabase.LoadAssetAtPath<Font>(ttfPath);
            if (source == null) { Debug.LogError(ttfPath + " is missing."); return; }
            // Dynamic SDF atlas: TMP rasterizes glyphs from the TTF at runtime and keeps the saved asset empty.
            var asset = TMP_FontAsset.CreateFontAsset(source, 90, 9, GlyphRenderMode.SDFAA, 1024, 1024);
            asset.name = System.IO.Path.GetFileName(resourcePath);
            string path = "Assets/Resources/" + resourcePath + ".asset";
            System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(path));
            AssetDatabase.DeleteAsset(path);
            AssetDatabase.CreateAsset(asset, path);
            asset.atlasTextures[0].name = asset.name + " Atlas";
            asset.material.name = asset.name + " Material";
            AssetDatabase.AddObjectToAsset(asset.atlasTextures[0], asset);
            AssetDatabase.AddObjectToAsset(asset.material, asset);
            EditorUtility.SetDirty(asset);
            AssetDatabase.SaveAssets();
            Debug.Log("Built " + path);
        }

        [MenuItem("SpatialLive/Open Capture Demo")]
        public static void OpenDemo()
        {
            if (UnityEditor.SceneManagement.EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/CaptureDemo.unity");
        }

        [MenuItem("SpatialLive/Check Example and Request Contract")]
        public static void CheckExampleAndRequestContract()
        {
            var json = Resources.Load<TextAsset>(RecordedFrameSource.ExampleResponsePath);
            if (json == null) throw new InvalidOperationException("Example response did not import.");
            var response = ResponseParser.Parse(json.text);
            Require(response.instances.Length == 6, "Expected six detections in the chair fixture.");
            var frame = RecordedFrameSource.LoadExample("verification-session");
            Require(!frame.Metadata.camera_pose_valid && !frame.Metadata.intrinsics_valid &&
                !frame.Metadata.timestamp_valid, "Recorded example must not fabricate camera calibration.");
            var form = SegmentationClient.BuildForm(frame, " chair ", "verification-request");
            Require(form.Count == 4 && form[0].sectionName == "image" &&
                form[0].fileName == "capture.jpg" && form[0].sectionData.Length == frame.Jpeg.Length,
                "The upload must include the original JPEG bytes.");
            Require(Encoding.UTF8.GetString(form[1].sectionData) == "chair", "Prompt was not trimmed.");
            Require(Encoding.UTF8.GetString(form[2].sectionData) == "verification-request", "Request ID missing.");
            var metadata = JsonUtility.FromJson<CaptureMetadata>(Encoding.UTF8.GetString(form[3].sectionData));
            Require(metadata.capture_id == frame.Metadata.capture_id && metadata.session_id == "verification-session",
                "The request lost its capture/session identity.");
            foreach (var input in new[] {
                new SegmentationPrompt { kind = "point", point_px = new[] { 10, 20 } },
                new SegmentationPrompt { kind = "polygon", polygon_xy = new[] { 10, 10, 40, 10, 20, 40 } },
                SegmentationPrompt.FromCorners(new[] { 40, 50 }, new[] { 10, 20 }) })
            {
                var spatialForm = SegmentationClient.BuildForm(frame, input, "spatial-verification");
                Require(spatialForm.Count == 4 && spatialForm[1].sectionName == "segmentation_prompt",
                    "Spatial mock request lost its proposed prompt field.");
                var decodedInput = JsonUtility.FromJson<SegmentationPrompt>(Encoding.UTF8.GetString(spatialForm[1].sectionData));
                Require(decodedInput.kind == input.kind && decodedInput.IsValid(frame.Metadata.image_width, frame.Metadata.image_height),
                    "Spatial input did not survive serialization.");
            }
            var texture = new Texture2D(2, 2);
            try
            {
                Require(texture.LoadImage(frame.Jpeg) && texture.width == response.image_width &&
                    texture.height == response.image_height, "Captured fixture dimensions differ from the response.");
                Require(texture.LoadImage(Convert.FromBase64String(response.annotated_jpg_b64)) &&
                    texture.width == response.image_width && texture.height == response.image_height,
                    "Annotated image does not match the response dimensions.");
                Require(texture.LoadImage(Convert.FromBase64String(response.label_png_b64)) &&
                    texture.width == response.image_width && texture.height == response.image_height,
                    "Label image does not match the response dimensions.");
            }
            finally { UnityEngine.Object.DestroyImmediate(texture); }

            // Empty detections are a valid result, while duplicate IDs and server errors are not.
            var originalInstances = response.instances;
            response.instances = new DetectionInstance[0];
            Require(ResponseParser.Parse(JsonUtility.ToJson(response)).instances.Length == 0,
                "Zero detections must be accepted.");
            response.instances = new[] { originalInstances[0], originalInstances[0] };
            ExpectRejected(JsonUtility.ToJson(response));
            response.instances = originalInstances;
            response.error_code = "INFERENCE_FAILED";
            response.error_message = "Verification error";
            ExpectRejected(JsonUtility.ToJson(response));
            Debug.Log("Checks passed: response decoding, image dimensions, capture validity, multipart upload, empty results, duplicate IDs, and server errors.");
        }

        static void Require(bool valid, string message)
        {
            if (!valid) throw new InvalidOperationException(message);
        }

        static void ExpectRejected(string json)
        {
            try { ResponseParser.Parse(json); }
            catch (FormatException) { return; }
            throw new InvalidOperationException("An invalid response was accepted.");
        }
    }
}
