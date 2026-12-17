using System;
using System.Collections;
using UnityEngine;

namespace SpatialLive.Capture
{
    // Editor stand-in for the Quest RGB camera: photographs the simulated room from the head pose,
    // without the app's own panels, like the passthrough camera would.
    public sealed class SimulatedFrameSource : FrameCaptureSource
    {
        public int width = 1280, height = 960;
        [Tooltip("Vertical field of view of the simulated RGB camera, in degrees.")]
        public float verticalFov = 62f;

        public override IEnumerator Capture(string sessionId, Action<CapturedFrame> onSuccess, Action<string> onError)
        {
            yield return new WaitForEndOfFrame();
            var head = Camera.main;
            if (head == null) { onError("Simulated capture needs a main camera."); yield break; }

            var target = RenderTexture.GetTemporary(width, height, 24, RenderTextureFormat.ARGB32);
            var shot = new GameObject("Simulated RGB camera").AddComponent<Camera>();
            var canvases = FindObjectsByType<Canvas>(FindObjectsSortMode.None);
            var hidden = new bool[canvases.Length];
            byte[] jpeg = null;
            string error = null;
            try
            {
                shot.transform.SetPositionAndRotation(head.transform.position, head.transform.rotation);
                shot.fieldOfView = verticalFov;
                shot.nearClipPlane = .05f;
                shot.clearFlags = CameraClearFlags.SolidColor;
                shot.backgroundColor = Color.black;
                shot.targetTexture = target;
                // The real camera never sees virtual UI, so hide the app's panels for this one render.
                for (int i = 0; i < canvases.Length; i++) { hidden[i] = canvases[i].enabled; canvases[i].enabled = false; }
                shot.Render();
                var previous = RenderTexture.active;
                RenderTexture.active = target;
                var image = new Texture2D(width, height, TextureFormat.RGB24, false);
                image.ReadPixels(new Rect(0, 0, width, height), 0, 0);
                image.Apply();
                RenderTexture.active = previous;
                jpeg = image.EncodeToJPG(90);
                Destroy(image);
            }
            catch (Exception exception) { error = "Simulated capture failed: " + exception.Message; }
            finally
            {
                for (int i = 0; i < canvases.Length; i++) if (canvases[i] != null) canvases[i].enabled = hidden[i];
                shot.targetTexture = null;
                Destroy(shot.gameObject);
                RenderTexture.ReleaseTemporary(target);
            }
            if (error != null) { onError(error); yield break; }

            float focal = height / 2f / Mathf.Tan(verticalFov * Mathf.Deg2Rad / 2f);
            onSuccess(new CapturedFrame(jpeg, new CaptureMetadata
            {
                capture_id = Guid.NewGuid().ToString("N"),
                session_id = sessionId,
                source = "editor_simulated_room",
                camera_id = "simulated",
                image_width = width,
                image_height = height,
                sampled_at_utc = DateTime.UtcNow.ToString("O"),
                timestamp_clock = "unavailable",
                conversion = "unity_render_jpeg",
                orientation_verified = true,
                intrinsics_valid = true,
                focal_length_px = new Vector2(focal, focal),
                principal_point_px = new Vector2(width / 2f, height / 2f),
                calibration_resolution = new Vector2Int(width, height),
                camera_pose_valid = true,
                camera_position_world = head.transform.position,
                camera_rotation_world = head.transform.rotation,
                pose_reference = "unity_world",
                notes = "Editor simulation: rendered from the simulated room, not a camera image."
            }));
        }
    }
}
