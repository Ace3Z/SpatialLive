using System;
using System.Collections;
using UnityEngine;

namespace SpatialLive.Capture
{
    public sealed class RecordedFrameSource : FrameCaptureSource
    {
        public const string ExampleImagePath = "Capture/Chair/request";
        public const string ExampleResponsePath = "Capture/Chair/response";

        public static CapturedFrame LoadExample(string sessionId)
        {
            // request.bytes preserves the original JPEG bytes rather than re-encoding a texture.
            var image = Resources.Load<TextAsset>(ExampleImagePath);
            var json = Resources.Load<TextAsset>(ExampleResponsePath);
            if (image == null || json == null)
                throw new InvalidOperationException("The bundled chair example is missing.");
            var response = ResponseParser.Parse(json.text);
            return new CapturedFrame(image.bytes, new CaptureMetadata
            {
                capture_id = Guid.NewGuid().ToString("N"),
                session_id = sessionId,
                source = "chair_example",
                camera_id = "unknown",
                image_width = response.image_width,
                image_height = response.image_height,
                sampled_at_utc = DateTime.UtcNow.ToString("O"),
                timestamp_clock = "unavailable",
                conversion = "original_jpeg",
                orientation_verified = true,
                pose_reference = "unavailable",
                notes = "Bundled fixture. No camera pose, intrinsics, depth, or sensor timestamp supplied. Not a tracking-session recording."
            });
        }

        public override IEnumerator Capture(string sessionId, Action<CapturedFrame> onSuccess,
            Action<string> onError)
        {
            CapturedFrame frame = null;
            string error = null;
            try { frame = LoadExample(sessionId); }
            catch (Exception exception) { error = exception.Message; }
            if (error != null) onError(error);
            else onSuccess(frame);
            yield break;
        }
    }
}
