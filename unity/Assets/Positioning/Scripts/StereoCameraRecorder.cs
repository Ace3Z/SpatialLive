using System;
using System.Runtime.InteropServices;
using UnityEngine;

namespace SpatialLive.Positioning
{
    // C# side of Plugins/Android/StereoRecorder.java: both Quest RGB cameras through Camera2, straight into hardware
    // HEVC encoders. Unity's Meta camera provider holds the same cameras for its CPU images, so
    // they are handed over: the provider's camera is released (passthrough keeps running) and initialised again after.
    public sealed class StereoCameraRecorder : IDisposable
    {
        [Serializable]
        public sealed class CameraStatus
        {
            public string label, camera_id, error;
            public bool capturing;
            public long captured, failed, lost, encoded, last_sensor_timestamp_ns;
            public double encoded_mb;
        }

        [Serializable]
        public sealed class Status
        {
            public string state = "idle", error = "";
            public bool released = true;
            public CameraStatus[] cameras = Array.Empty<CameraStatus>();
        }

        public const string CameraPermission = "android.permission.CAMERA";

#if UNITY_ANDROID && !UNITY_EDITOR
        // The Meta provider's own camera calls (com.unity.xr.meta-openxr, MetaOpenXRCameraSubsystem Start / Stop).
        // Stop() would also remove the passthrough layer; these two only close and reopen the Camera2 devices.
        [DllImport("libUnityARFoundationMeta")] static extern void UnityMetaQuest_ReleaseCamera();
        [DllImport("libUnityARFoundationMeta")] static extern bool UnityMetaQuest_InitializeCamera();
#endif

        AndroidJavaObject recorder;

        public static bool HasPermission()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            return UnityEngine.Android.Permission.HasUserAuthorizedPermission(CameraPermission);
#else
            return false;
#endif
        }

        public static void RequestPermission()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            UnityEngine.Android.Permission.RequestUserPermission(CameraPermission);
#endif
        }

        // Releases the provider's camera, then starts both cameras. Returns "" or an error.
        public string Start(string directory, int width, int height, int fps, int bitrate)
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            try
            {
                UnityMetaQuest_ReleaseCamera();
                if (recorder == null)
                {
                    using var player = new AndroidJavaClass("com.unity3d.player.UnityPlayer");
                    using var activity = player.GetStatic<AndroidJavaObject>("currentActivity");
                    recorder = new AndroidJavaObject("com.spatiallive.recording.StereoRecorder", activity);
                }
                string error = recorder.Call<string>("start", directory, width, height, fps, bitrate);
                if (error.Length > 0) RestoreProviderCamera();
                return error;
            }
            catch (Exception exception)
            {
                RestoreProviderCamera();
                return exception.Message;
            }
#else
            return "Stereo recording needs the Quest build.";
#endif
        }

        public void Stop() => recorder?.Call("stop");

        public Status Poll()
        {
            if (recorder == null) return new Status();
            try { return JsonUtility.FromJson<Status>(recorder.Call<string>("status")); }
            catch (Exception exception) { return new Status { state = "failed", error = exception.Message }; }
        }

        // Gives the cameras back to the Meta provider, for captures and live tracking. Call once Poll().released.
        public static bool RestoreProviderCamera()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            try { return UnityMetaQuest_InitializeCamera(); }
            catch (Exception exception) { Debug.LogWarning("SpatialLive scene recording: provider camera restore failed: " + exception.Message); return false; }
#else
            return false;
#endif
        }

        // Java's System.nanoTime (CLOCK_MONOTONIC on Android), to tie the camera timestamps to this app's clocks.
        public static long JavaNanoTime()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            using var system = new AndroidJavaClass("java.lang.System");
            return system.CallStatic<long>("nanoTime");
#else
            return 0;
#endif
        }

        public void Dispose()
        {
            recorder?.Dispose();
            recorder = null;
        }
    }
}
