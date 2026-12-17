using System;
using UnityEngine;

namespace SpatialLive.Positioning
{
    // Head-relative poses of the Quest RGB cameras, from Android Camera2 metadata.
    // The axis conversion follows Meta's Passthrough Camera API samples (PassthroughCameraUtils):
    // translation (x, y, -z); rotation (-x, -y, z, w) is camera-from-head, so it is inverted,
    // then a half turn about x so the camera looks along +z with +y up.
    public static class RgbCameraExtrinsics
    {
        public enum Eye { Left = 0, Right = 1 }
        const string PositionKey = "com.meta.extra_metadata.position";
        static readonly Quaternion HalfTurnX = new Quaternion(1, 0, 0, 0);
        static readonly Pose?[] headFromCamera = new Pose?[2];
        public static string LastError { get; private set; } = "";

        public static Pose ToUnity(float[] translation, float[] rotation)
        {
            // The conjugate inverts a unit quaternion without Unity's native Quaternion.Inverse.
            var headFromLens = new Quaternion(rotation[0], rotation[1], -rotation[2], rotation[3]);
            return new Pose(new Vector3(translation[0], translation[1], -translation[2]), headFromLens * HalfTurnX);
        }

        public static Pose? HeadFromCamera(Eye eye) => headFromCamera[(int)eye];

        public static Pose Compose(Pose head, Pose headFromLens) =>
            new Pose(head.position + head.rotation * headFromLens.position, head.rotation * headFromLens.rotation);

        public static bool TryGetWorldPose(Eye eye, Pose head, out Pose camera)
        {
            camera = default;
            if (!headFromCamera[(int)eye].HasValue) Load();
            if (!headFromCamera[(int)eye].HasValue) return false;
            camera = Compose(head, headFromCamera[(int)eye].Value);
            return true;
        }

        // Read after camera permission: Quest may hide its RGB cameras from Camera2 before that.
        static void Load()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            try
            {
                using var player = new AndroidJavaClass("com.unity3d.player.UnityPlayer");
                using var activity = player.GetStatic<AndroidJavaObject>("currentActivity");
                using var manager = activity.Call<AndroidJavaObject>("getSystemService", "camera");
                using var keys = new AndroidJavaClass("android.hardware.camera2.CameraCharacteristics");
                using var translationKey = keys.GetStatic<AndroidJavaObject>("LENS_POSE_TRANSLATION");
                using var rotationKey = keys.GetStatic<AndroidJavaObject>("LENS_POSE_ROTATION");
                using var classes = new AndroidJavaClass("java.lang.Class");
                using var integerType = classes.CallStatic<AndroidJavaObject>("forName", "java.lang.Integer");
                using var positionKey = new AndroidJavaObject("android.hardware.camera2.CameraCharacteristics$Key",
                    PositionKey, integerType);
                var ids = manager.Call<string[]>("getCameraIdList");
                LastError = $"No Meta RGB camera pose among {ids.Length} Camera2 devices.";
                foreach (var id in ids)
                {
                    using var characteristics = manager.Call<AndroidJavaObject>("getCameraCharacteristics", id);
                    using var position = characteristics.Call<AndroidJavaObject>("get", positionKey);
                    var translation = FloatArray(characteristics, translationKey);
                    var rotation = FloatArray(characteristics, rotationKey);
                    if (position == null || translation == null || translation.Length != 3 ||
                        rotation == null || rotation.Length != 4) continue;
                    int eye = position.Call<int>("intValue");
                    if (eye < 0 || eye >= headFromCamera.Length) continue;
                    var pose = ToUnity(translation, rotation);
                    headFromCamera[eye] = pose;
                    LastError = "";
                    Debug.Log($"SpatialLive positioning: RGB camera {(Eye)eye} (Camera2 id {id}): head offset {pose.position:F3} m, " +
                        $"forward {pose.rotation * Vector3.forward:F3}, up {pose.rotation * Vector3.up:F3}");
                }
            }
            catch (Exception exception)
            {
                LastError = "Camera2 metadata unavailable: " + exception.Message;
                Debug.LogWarning("SpatialLive positioning: " + LastError);
            }
#else
            LastError = "RGB camera poses need the Quest Android build.";
#endif
        }

#if UNITY_ANDROID && !UNITY_EDITOR
        static float[] FloatArray(AndroidJavaObject characteristics, AndroidJavaObject key)
        {
            using var value = characteristics.Call<AndroidJavaObject>("get", key);
            return value == null ? null : AndroidJNIHelper.ConvertFromJNIArray<float[]>(value.GetRawObject());
        }
#endif
    }
}
