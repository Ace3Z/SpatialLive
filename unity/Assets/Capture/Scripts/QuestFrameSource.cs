using System;
using System.Collections;
using UnityEngine;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;
using UnityEngine.XR.OpenXR;
using UnityEngine.XR.OpenXR.Features.Meta;
using UnityEngine.XR.Management;
#if UNITY_ANDROID && !UNITY_EDITOR
using UnityEngine.Android;
#endif

namespace SpatialLive.Capture
{
    public sealed class QuestFrameSource : FrameCaptureSource
    {
        [Tooltip("Optional AR Foundation camera manager for the current Meta OpenXR capture provider.")]
        public ARCameraManager cameraManager;
        [Range(1, 100)] public int jpegQuality = 90;
        [Min(1)] public float acquisitionTimeoutSeconds = 10;
        [Min(1)] public float conversionTimeoutSeconds = 10;
        [Tooltip("Restart the camera stream after the app was paused at least this long (headset sleep).")]
        [Min(1)] public float restartAfterPauseSeconds = 20;
        const string CameraPermission = "horizonos.permission.HEADSET_CAMERA";
        DateTime? pausedAtUtc;
        bool ownsManager;
        bool cameraStartedWithPermission;
        GameObject ownedSession;
        XRCpuImage? activeImage;
        XRCpuImage.AsyncConversion? activeConversion;

        public bool ReadyToCapture { get; private set; }
        public bool Initializing { get; private set; }
        public string StartupStatus { get; private set; } = "Starting camera...";
        public event Action StartupChanged;

        IEnumerator Start() { HeadPoseHistory.Ensure(); yield return InitializeCamera(); }

        public void RetryStartup()
        {
            if (!Initializing) StartCoroutine(InitializeCamera());
        }

        // Headset sleep closes the Android camera device (Camera2 error 4, about a minute after the
        // headset is taken off) while the provider still reports running, so no frame ever arrives
        // again. Restarting the provider after that hung the app on resume: stopping the camera
        // manager once the device was already closed never returns. Stopping the manager on pause
        // instead tears down the passthrough layer, and on resume the runtime refuses a new one
        // (XR_ERROR_FEATURE_ALREADY_CREATED_PASSTHROUGH_FB), so the room stays black. So on pause only the camera device is closed
        // (the provider's own native call, as its Stop does) and reopened on resume; the manager, and with it the
        // passthrough layer, keeps running.
        bool stoppedForPause;
#if UNITY_ANDROID && !UNITY_EDITOR
        [System.Runtime.InteropServices.DllImport("libUnityARFoundationMeta")]
        static extern bool UnityMetaQuest_InitializeCamera();
        [System.Runtime.InteropServices.DllImport("libUnityARFoundationMeta")]
        static extern void UnityMetaQuest_ReleaseCamera();
#endif

        void OnApplicationPause(bool paused)
        {
            if (paused)
            {
                pausedAtUtc = DateTime.UtcNow;
                if (ownsManager && cameraManager != null && cameraManager.enabled && ReadyToCapture && !Initializing)
                {
                    Debug.Log("SpatialLive camera device closed for the pause (passthrough kept).");
                    ReadyToCapture = false;
#if UNITY_ANDROID && !UNITY_EDITOR
                    UnityMetaQuest_ReleaseCamera();
#endif
                    stoppedForPause = true;
                }
                return;
            }
            var pausedFor = pausedAtUtc.HasValue ? DateTime.UtcNow - pausedAtUtc.Value : TimeSpan.Zero;
            pausedAtUtc = null;
            if (stoppedForPause)
            {
                Debug.Log($"SpatialLive camera reopen after a {pausedFor.TotalSeconds:F0} s pause (device closed on pause).");
                if (!Initializing) StartCoroutine(ReopenAfterPause());
                return;
            }
            if (pausedFor.TotalSeconds < restartAfterPauseSeconds || !ReadyToCapture || Initializing) return;
            Debug.Log($"SpatialLive camera restart after a {pausedFor.TotalSeconds:F0} s pause.");
            ReadyToCapture = false;
            RetryStartup();
        }

        // Passthrough is our camera manager: while it is off the room is black behind the UI. A restart after a pause
        // gives up when the headset is not yet worn again within the timeouts (it was lying on the table), which left it
        // off for good. So whenever the app is active again and the manager is still off, start it again.
        float nextRestart;

        // The image stream can stall while the provider still reports running (no new image for many seconds, so live
        // tracking would freeze). While someone keeps asking for live images, StallSeconds without a new one restarts
        // the camera.
        const float StallSeconds = 2f;
        float lastGrabAskedAt = float.NegativeInfinity, lastNewImageAt;

        void NoteGrabAsked()
        {
            float now = Time.realtimeSinceStartup;
            if (now - lastGrabAskedAt > 1) lastNewImageAt = now; // asking again after a break: start the clock now
            lastGrabAskedAt = now;
        }

        void WatchForStall()
        {
            float now = Time.realtimeSinceStartup;
            if (!ReadyToCapture || Initializing || stoppedForPause || now - lastGrabAskedAt > 1 || now - lastNewImageAt < StallSeconds) return;
            if (!Application.isFocused || !OpenXRUtility.IsSessionFocused) return;
            Debug.LogWarning($"SpatialLive camera stream stalled: no new image for {now - lastNewImageAt:F1} s, restarting the camera.");
            lastNewImageAt = now;
            ReadyToCapture = false;
            RetryStartup();
        }

        void Update()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            WatchForStall();
            if (!ownsManager || cameraManager == null || cameraManager.enabled || Initializing || stoppedForPause) return;
            if (!Application.isFocused || !OpenXRUtility.IsSessionFocused || Time.realtimeSinceStartup < nextRestart) return;
            nextRestart = Time.realtimeSinceStartup + 5;
            Debug.Log("SpatialLive camera was left off (passthrough black): starting it again.");
            RetryStartup();
#endif
        }

        // The camera device again, once the app is in front: the manager never stopped, so only the images need to
        // come back. Waits as long as the headset lies on the table. If no image arrives, the full startup runs.
        IEnumerator ReopenAfterPause()
        {
            Initializing = true;
            bool reopened = false;
            try
            {
#if UNITY_ANDROID && !UNITY_EDITOR
                SetStartupStatus("Waiting for this app to become active in the headset...");
                while (!Application.isFocused || !OpenXRUtility.IsSessionFocused) yield return null;
                if (!UnityMetaQuest_InitializeCamera()) Debug.LogWarning("SpatialLive camera reopen: the provider could not open the camera.");
                var subsystem = cameraManager != null ? cameraManager.subsystem as MetaOpenXRCameraSubsystem : null;
                float deadline = Time.realtimeSinceStartup + acquisitionTimeoutSeconds;
                while (subsystem != null && subsystem.running && Time.realtimeSinceStartup < deadline)
                {
                    if (subsystem.TryAcquireLatestCpuImage(out var probe)) { probe.Dispose(); reopened = true; break; }
                    yield return null;
                }
                if (reopened)
                {
                    Debug.Log("SpatialLive camera reopened after the pause: " + AcquisitionDiagnostics(cameraManager));
                    ReadyToCapture = true;
                    SetStartupStatus("Point at Shoot, then pinch or press trigger. Capture starts after 3–2–1.");
                }
                else Debug.LogWarning("SpatialLive camera reopen gave no image; running the full startup.");
#else
                reopened = true;
                yield return null;
#endif
            }
            finally
            {
                stoppedForPause = false;
                Initializing = false;
                StartupChanged?.Invoke();
            }
            if (!reopened) RetryStartup();
        }

        void SetStartupStatus(string message)
        {
            StartupStatus = message;
            Debug.Log("SpatialLive camera status: " + message);
            StartupChanged?.Invoke();
        }

        IEnumerator InitializeCamera()
        {
            Initializing = true;
            ReadyToCapture = false;
            try
            {
#if UNITY_ANDROID && !UNITY_EDITOR
                Debug.Log("SpatialLive camera startup v2 (wait for OpenXR focus)");
                SetStartupStatus("Starting mixed reality...");
                float deadline = Time.realtimeSinceStartup + acquisitionTimeoutSeconds;
                while (LoadedCameraSubsystem() == null && Time.realtimeSinceStartup < deadline) yield return null;
                var feature = OpenXRSettings.Instance != null ? OpenXRSettings.Instance.GetFeature<ARCameraFeature>() : null;
                if (feature == null || !feature.enabled)
                { SetStartupStatus("Passthrough support is disabled. Enable the Android Camera feature, then rebuild."); yield break; }
                if (LoadedCameraSubsystem() == null)
                { SetStartupStatus("OpenXR camera subsystem did not load. Check the Android XR settings."); yield break; }
                // Android activity focus can precede immersive OpenXR focus. The native
                // RGB provider opens its cameras as soon as ARCameraManager is enabled.
                // Wait before adding it, especially when permission was already granted.
                SetStartupStatus("Waiting for this app to become active in the headset...");
                float initialFocusDeadline = Time.realtimeSinceStartup + acquisitionTimeoutSeconds;
                while ((!Application.isFocused || !OpenXRUtility.IsSessionFocused) &&
                    Time.realtimeSinceStartup < initialFocusDeadline) yield return null;
                if (!Application.isFocused || !OpenXRUtility.IsSessionFocused)
                { SetStartupStatus("Return to this app in the headset, then Retry setup (waiting for VR focus)."); yield break; }
                // Passthrough display does not require permission to read RGB pixels.
                // Start it first, even if the user denies image access.
                bool managerAlreadyOwned = ownsManager;
                string displayError = null;
                try { displayError = PreparePassthrough(); }
                catch (Exception exception) { displayError = exception.Message; Debug.LogException(exception); }
                if (displayError != null) { SetStartupStatus(displayError); yield break; }
                if (!feature.cameraImageSupportEnabled)
                { SetStartupStatus("Passthrough is enabled; RGB capture support is disabled. Enable Android RGB Camera Capture and rebuild."); yield break; }
                // Ask once during startup, never as a side effect of pressing Take picture.
                if (!Permission.HasUserAuthorizedPermission(CameraPermission))
                {
                    SetStartupStatus("Allow camera access in the headset permission dialog.");
                    bool denied = false;
                    var callbacks = new PermissionCallbacks();
                    callbacks.PermissionDenied += _ => denied = true;
                    Permission.RequestUserPermission(CameraPermission, callbacks);
                    float permissionDeadline = Time.realtimeSinceStartup + 30;
                    while (!Permission.HasUserAuthorizedPermission(CameraPermission) && !denied &&
                        Time.realtimeSinceStartup < permissionDeadline) yield return null;
                    if (!Permission.HasUserAuthorizedPermission(CameraPermission))
                    { SetStartupStatus("Camera permission not granted. Allow it in app permissions, then Retry setup."); yield break; }
                }
                SetStartupStatus("Finishing camera setup...");
                float focusDeadline = Time.realtimeSinceStartup + acquisitionTimeoutSeconds;
                while ((!Application.isFocused || !OpenXRUtility.IsSessionFocused) &&
                    Time.realtimeSinceStartup < focusDeadline) yield return null;
                if (!Application.isFocused || !OpenXRUtility.IsSessionFocused)
                { SetStartupStatus("Return to this app in the headset, then Retry setup."); yield break; }
                if (ownsManager && (!cameraStartedWithPermission || managerAlreadyOwned))
                {
                    // The Meta provider checks image permission in Start. Restart only
                    // our manager after a new grant (or an explicit setup retry).
                    cameraManager.enabled = false;
                    yield return null;
                    cameraManager.enabled = true;
                    cameraStartedWithPermission = true;
                }
                float managerDeadline = Time.realtimeSinceStartup + acquisitionTimeoutSeconds;
                while (cameraManager.enabled && (cameraManager.subsystem == null || !cameraManager.subsystem.running) &&
                    Time.realtimeSinceStartup < managerDeadline) yield return null;
                if (cameraManager.subsystem == null || !cameraManager.subsystem.running)
                { SetStartupStatus("Camera manager could not start. " + AcquisitionDiagnostics(cameraManager)); yield break; }
                // A running passthrough provider does not prove RGB image access works.
                SetStartupStatus("Room view ready. Checking the camera image stream...");
                var imageSubsystem = cameraManager.subsystem as MetaOpenXRCameraSubsystem;
                bool imageReady = false;
                float imageDeadline = Time.realtimeSinceStartup + acquisitionTimeoutSeconds;
                while (imageSubsystem != null && Time.realtimeSinceStartup < imageDeadline)
                {
                    if (imageSubsystem.TryAcquireLatestCpuImage(out var probe))
                    {
                        probe.Dispose();
                        imageReady = true;
                        Debug.Log("SpatialLive startup RGB stream ready: " + AcquisitionDiagnostics(cameraManager));
                        break;
                    }
                    yield return null;
                }
                if (!imageReady)
                {
                    string diagnostic = AcquisitionDiagnostics(cameraManager);
                    Debug.LogError("SpatialLive startup RGB stream unavailable: " + diagnostic);
                    SetStartupStatus("Room view works, but camera images are unavailable. " + diagnostic + ". Retry setup or use the example.");
                    yield break;
                }
                ReadyToCapture = true;
                SetStartupStatus("Point at Shoot, then pinch or press trigger. Capture starts after 3–2–1.");
#else
                ReadyToCapture = true;
                SetStartupStatus("Editor preview: Shoot loads the recorded chair capture after 3–2–1.");
                yield break;
#endif
            }
            finally { Initializing = false; StartupChanged?.Invoke(); }
        }

#if UNITY_ANDROID && !UNITY_EDITOR
        static XRCameraSubsystem LoadedCameraSubsystem()
        {
            var loader = XRGeneralSettings.Instance != null && XRGeneralSettings.Instance.Manager != null
                ? XRGeneralSettings.Instance.Manager.activeLoader : null;
            return loader != null ? loader.GetLoadedSubsystem<XRCameraSubsystem>() : null;
        }

        string PreparePassthrough()
        {
            var camera = Camera.main;
            if (camera == null) return "No tracked Main Camera found.";
            // Quest still reports an opaque display while showing passthrough.
            // MRTK must not restore a VR skybox when that display is initialized.
            foreach (var settings in FindObjectsByType<MixedReality.Toolkit.CameraSettingsManager>(FindObjectsSortMode.None))
            {
                if (settings.gameObject.scene != gameObject.scene) continue;
                settings.OpaqueDisplay.ClearMode = CameraClearFlags.SolidColor;
                settings.OpaqueDisplay.ClearColor = Color.clear;
                settings.TransparentDisplay.ClearMode = CameraClearFlags.SolidColor;
                settings.TransparentDisplay.ClearColor = Color.clear;
            }
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = Color.clear;
            camera.allowHDR = false;
            if (FindFirstObjectByType<ARSession>(FindObjectsInactive.Include) == null)
            {
                ownedSession = new GameObject("AR Session");
                // Preserve the XR runtime's frame rate rather than requesting a camera frame rate.
                ownedSession.AddComponent<ARSession>().matchFrameRateRequested = false;
            }
            if (cameraManager == null)
            {
                cameraManager = camera.GetComponent<ARCameraManager>();
                if (cameraManager == null)
                {
                    cameraManager = camera.gameObject.AddComponent<ARCameraManager>();
                    ownsManager = true;
                    cameraStartedWithPermission = Permission.HasUserAuthorizedPermission(CameraPermission);
                }
            }
            return null;
        }

        static string AcquisitionDiagnostics(ARCameraManager manager)
        {
            var subsystem = manager != null ? manager.subsystem : null;
            return $"provider={subsystem?.GetType().Name ?? "missing"}, running={subsystem != null && subsystem.running}, " +
                $"headsetPermission={Permission.HasUserAuthorizedPermission(CameraPermission)}, androidCameraPermission={Permission.HasUserAuthorizedPermission(Permission.Camera)}, focus={Application.isFocused}, xrFocus={OpenXRUtility.IsSessionFocused}, ARSession={ARSession.state}";
        }
#endif

        public override IEnumerator Capture(string sessionId, Action<CapturedFrame> onSuccess,
            Action<string> onError)
        {
#if !UNITY_ANDROID || UNITY_EDITOR
            onError("Quest RGB capture requires an Android build on a supported headset. Use Capture example in the Editor.");
            yield break;
#else
            var feature = OpenXRSettings.Instance != null
                ? OpenXRSettings.Instance.GetFeature<ARCameraFeature>() : null;
            if (feature == null || !feature.enabled || !feature.cameraImageSupportEnabled)
            {
                onError("Enable Android OpenXR > Meta Quest: Camera (Passthrough) > Camera Image Support, then rebuild.");
                yield break;
            }
            if (!ReadyToCapture || !Permission.HasUserAuthorizedPermission(CameraPermission))
            {
                ReadyToCapture = false;
                SetStartupStatus("Camera access unavailable. Check app permissions, then Retry setup.");
                onError(StartupStatus);
                yield break;
            }

            // Capture reads the initialized image stream. It never changes the room view.
            if (!Application.isFocused || !OpenXRUtility.IsSessionFocused)
            { onError("Return to this app in the headset before taking a picture (VR focus required)."); yield break; }
            if (cameraManager == null || cameraManager.subsystem == null || !cameraManager.subsystem.running)
            { onError("The camera stream stopped. Use Retry setup before taking another picture."); yield break; }
            float deadline = Time.realtimeSinceStartup + acquisitionTimeoutSeconds;
            MetaOpenXRCameraSubsystem subsystem = null;
            XRCpuImage image = default;
            bool acquired = false;
            while (Time.realtimeSinceStartup < deadline)
            {
                subsystem = cameraManager.subsystem as MetaOpenXRCameraSubsystem;
                if (subsystem != null && subsystem.running && subsystem.TryAcquireLatestCpuImage(out image))
                { acquired = true; break; }
                yield return null;
            }
            if (!acquired)
            {
                string diagnostic = AcquisitionDiagnostics(cameraManager);
                Debug.LogError("SpatialLive camera acquisition timed out: " + diagnostic);
                // A stalled stream does not recover by itself; restart it for the next capture.
                ReadyToCapture = false;
                RetryStartup();
                onError("Camera acquisition timed out, so the camera is restarting. Shoot again when it is ready. " + diagnostic);
                yield break;
            }

            // Keep the image handle until conversion finishes; always release both native resources.
            Debug.Log($"SpatialLive acquired CPU frame: {image.width} x {image.height}, {image.format}, timestamp={image.timestamp}");
            activeImage = image;
            try
            {
                var metadata = Describe(image, subsystem, sessionId);
                var conversionParams = new XRCpuImage.ConversionParams
                {
                    inputRect = new RectInt(0, 0, image.width, image.height),
                    outputDimensions = image.dimensions,
                    outputFormat = TextureFormat.RGB24,
                    transformation = XRCpuImage.Transformation.MirrorX
                };
                XRCpuImage.AsyncConversion conversion;
                try { conversion = image.ConvertAsync(conversionParams); }
                catch (Exception exception) { onError("Camera conversion failed: " + exception.Message); yield break; }
                activeConversion = conversion;
                {
                    // Acquisition can consume its full deadline; conversion gets its own budget.
                    float conversionDeadline = Time.realtimeSinceStartup + conversionTimeoutSeconds;
                    // A newly queued request is Pending before it becomes Processing.
                    // Both states are unfinished; rejecting Pending disposed valid captures.
                    while (!conversion.status.IsDone() &&
                           Time.realtimeSinceStartup < conversionDeadline) yield return null;
                    if (conversion.status != XRCpuImage.AsyncConversionStatus.Ready)
                    {
                        string message = $"Camera conversion {conversion.status} after acquiring {image.width} x {image.height} ({image.format}).";
                        Debug.LogError("SpatialLive " + message);
                        onError(message + (conversion.status.IsDone()
                            ? " Check the headset runtime logs."
                            : $" Conversion timed out after {conversionTimeoutSeconds} seconds.")); yield break;
                    }
                    Texture2D texture = null;
                    CapturedFrame frame = null;
                    string error = null;
                    try
                    {
                        texture = new Texture2D(image.width, image.height, TextureFormat.RGB24, false);
                        texture.LoadRawTextureData(conversion.GetData<byte>());
                        texture.Apply();
                        frame = new CapturedFrame(texture.EncodeToJPG(jpegQuality), metadata);
                    }
                    catch (Exception exception) { error = exception.Message; }
                    finally { if (texture != null) Destroy(texture); }
                    if (error != null) onError("JPEG encoding failed: " + error);
                    else
                    {
                        Debug.Log($"SpatialLive camera JPEG ready: {image.width} x {image.height}, {frame.Jpeg.Length} bytes");
                        onSuccess(frame);
                    }
                }
            }
            finally { CancelCapture(); }
#endif
        }

#if UNITY_ANDROID && !UNITY_EDITOR
        // Camera model inputs of one acquired image: intrinsics, and the RGB pose from the head pose now.
        static bool loggedPoseTiming;
        static CaptureMetadata Describe(XRCpuImage image, MetaOpenXRCameraSubsystem subsystem, string sessionId)
        {
            bool intrinsicsValid = subsystem.TryGetIntrinsics(out var intrinsics);
            // RGB sensor pose = head pose when the image was taken x Camera2 lens pose (left camera). The image
            // timestamp is ns of the monotonic clock; HeadPoseHistory has the head over the last second. Without a
            // usable history (or a timestamp on another clock), the head pose now.
            var head = Camera.main;
            var cameraPose = default(Pose);
            var headPose = head != null ? new Pose(head.transform.position, head.transform.rotation) : default;
            double taken = image.timestamp * 1e-9, age = HeadPoseHistory.Monotonic - taken;
            bool atExposure = age > -0.05 && age < 0.5 && HeadPoseHistory.TryAt(taken, out headPose);
            if (!atExposure && head != null) headPose = new Pose(head.transform.position, head.transform.rotation);
            if (!loggedPoseTiming) { loggedPoseTiming = true; Debug.Log($"SpatialLive image pose: {(atExposure ? "head at exposure" : "head now")}, image age {age * 1000:F0} ms, display lead {HeadPoseHistory.DisplayLeadSeconds * 1000:F0} ms"); }
            bool poseValid = head != null && SpatialLive.Positioning.RgbCameraExtrinsics.TryGetWorldPose(
                SpatialLive.Positioning.RgbCameraExtrinsics.Eye.Left, headPose, out cameraPose);
            if (!poseValid) Debug.LogWarning("SpatialLive capture has no RGB camera pose: " + SpatialLive.Positioning.RgbCameraExtrinsics.LastError);
            return new CaptureMetadata
            {
                capture_id = Guid.NewGuid().ToString("N"), session_id = sessionId,
                source = "quest_meta_openxr", camera_id = "left_rgb",
                image_width = image.width, image_height = image.height,
                sampled_at_utc = DateTime.UtcNow.ToString("O"),
                timestamp_valid = true, sensor_timestamp_seconds = image.timestamp,
                timestamp_clock = "xr_cpu_image_provider",
                conversion = "native_to_unity_texture_mirror_x_then_jpeg",
                orientation_verified = false,
                intrinsics_valid = intrinsicsValid,
                focal_length_px = intrinsicsValid ? intrinsics.focalLength : Vector2.zero,
                principal_point_px = intrinsicsValid ? intrinsics.principalPoint : Vector2.zero,
                calibration_resolution = intrinsicsValid ? intrinsics.resolution : Vector2Int.zero,
                // The head pose at the image's exposure time (HeadPoseHistory), when there is one.
                camera_pose_valid = poseValid,
                camera_position_world = cameraPose.position,
                camera_rotation_world = poseValid ? cameraPose.rotation : Quaternion.identity,
                pose_reference = !poseValid ? "unavailable" : atExposure ? "unity_world_head_at_exposure_x_camera2_lens_pose_left" : "unity_world_head_at_acquisition_x_camera2_lens_pose_left",
                notes = "Intrinsics are native calibration values. The RGB pose combines the head pose at acquisition with Camera2 lens extrinsics; it and the orientation mapping still need headset validation."
            };
        }
#endif

        // Live tracking: the newest camera image as raw RGB24 rows, converted exactly as Capture
        // converts it (MirrorX, then Unity's bottom-up rows), so ImageConversion.EncodeArrayToJPG
        // gives the same picture as a capture. Never waits: no image newer than afterTimestamp, no frame.
        // `downscale` 2 halves width and height in the conversion itself; metadata stays that of the full image.
        public bool TryGrabRaw(string sessionId, double afterTimestamp, int downscale, out byte[] rgb, out CaptureMetadata metadata, out string error)
        {
            rgb = null; metadata = null; error = "";
#if !UNITY_ANDROID || UNITY_EDITOR
            error = "Live frames need the Quest build.";
            return false;
#else
            if (!ReadyToCapture || activeImage.HasValue) { error = ReadyToCapture ? "A capture is using the camera." : StartupStatus; return false; }
            var subsystem = cameraManager != null ? cameraManager.subsystem as MetaOpenXRCameraSubsystem : null;
            if (subsystem == null || !subsystem.running) { error = "The camera stream is not running."; return false; }
            NoteGrabAsked();
            if (!subsystem.TryAcquireLatestCpuImage(out var image)) { error = "No camera image yet."; return false; }
            using (image)
            {
                if (image.timestamp <= afterTimestamp) { error = "No new camera image yet."; return false; }
                lastNewImageAt = Time.realtimeSinceStartup;
                metadata = Describe(image, subsystem, sessionId);
                var conversionParams = new XRCpuImage.ConversionParams
                {
                    inputRect = new RectInt(0, 0, image.width, image.height),
                    outputDimensions = new Vector2Int(image.width / Mathf.Max(1, downscale), image.height / Mathf.Max(1, downscale)),
                    outputFormat = TextureFormat.RGB24,
                    transformation = XRCpuImage.Transformation.MirrorX
                };
                using var buffer = new Unity.Collections.NativeArray<byte>(image.GetConvertedDataSize(conversionParams),
                    Unity.Collections.Allocator.Temp, Unity.Collections.NativeArrayOptions.UninitializedMemory);
                image.Convert(conversionParams, buffer);
                rgb = buffer.ToArray();
            }
            return true;
#endif
        }

        // The newest camera image's timestamp, for measuring the camera's rate; false when there is none.
        public bool TryLatestTimestamp(out double timestamp)
        {
            timestamp = 0;
#if !UNITY_ANDROID || UNITY_EDITOR
            return false;
#else
            if (!ReadyToCapture || activeImage.HasValue) return false;
            var subsystem = cameraManager != null ? cameraManager.subsystem as MetaOpenXRCameraSubsystem : null;
            if (subsystem == null || !subsystem.running || !subsystem.TryAcquireLatestCpuImage(out var image)) return false;
            using (image) timestamp = image.timestamp;
            return true;
#endif
        }

        public void CancelCapture()
        {
            if (activeConversion.HasValue)
            {
                activeConversion.Value.Dispose();
                activeConversion = null;
            }
            if (activeImage.HasValue)
            {
                activeImage.Value.Dispose();
                activeImage = null;
            }
        }

        void OnDisable() { CancelCapture(); }

        void OnDestroy()
        {
            CancelCapture();
            if (ownsManager && cameraManager != null) Destroy(cameraManager);
            if (ownedSession != null) Destroy(ownedSession);
        }
    }
}
