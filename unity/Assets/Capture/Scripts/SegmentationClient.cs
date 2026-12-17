using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Networking;

namespace SpatialLive.Capture
{
    public enum InferenceTransport { BundledExample, Http }

    public sealed class SegmentationClient : MonoBehaviour
    {
        public InferenceTransport transport = InferenceTransport.BundledExample;
        [Tooltip("The server's POST /v1/segment. The GPU server is reached through the laptop: ssh -N -L 8000:127.0.0.1:8000 <server>, then adb reverse tcp:8000 tcp:8000. No request is sent in example mode.")]
        public string endpoint = "http://127.0.0.1:8000/v1/segment";
        // The endpoint as reached now: straight over Wi-Fi when tools/quest_link.sh says where (ServerAddress).
        public string Endpoint => ServerAddress.Rewrite(endpoint);
        [Min(1)] public int timeoutSeconds = 8;
        [Min(0)] public float mockDelaySeconds = 0.4f;
        UnityWebRequest activeRequest;
        [Serializable] sealed class BoxPromptWire { public string kind = "box"; public int[] box_xywh; }
        [Serializable] sealed class PointPromptWire { public string kind = "point"; public int[] point_px; }
        [Serializable] sealed class PolygonPromptWire { public string kind = "polygon"; public int[] polygon_xy; }

        public static List<IMultipartFormSection> BuildForm(CapturedFrame frame, string prompt, string requestId)
        {
            if (frame == null || string.IsNullOrWhiteSpace(prompt) || string.IsNullOrEmpty(requestId))
                throw new ArgumentException("A request needs a captured frame, prompt, and request ID.");
            // POST /v1/segment of the segmentation server (server/app.py): image, prompt and capture.
            // The server ignores request_id and assigns its own; capture comes back unchanged.
            return new List<IMultipartFormSection>
            {
                new MultipartFormFileSection("image", frame.Jpeg, "capture.jpg", "image/jpeg"),
                new MultipartFormDataSection("prompt", prompt.Trim()),
                new MultipartFormDataSection("request_id", requestId),
                new MultipartFormDataSection("capture", JsonUtility.ToJson(frame.Metadata))
            };
        }

        public IEnumerator Infer(CapturedFrame frame, string prompt, Action<InferenceResult> onSuccess,
            Action<string> onError)
        { return Infer(frame, SegmentationPrompt.FromText(prompt), onSuccess, onError); }

        public static List<IMultipartFormSection> BuildForm(CapturedFrame frame, SegmentationPrompt input, string requestId)
        {
            if (frame == null || input == null || !input.IsValid(frame.Metadata.image_width, frame.Metadata.image_height) || string.IsNullOrEmpty(requestId))
                throw new ArgumentException("A request needs a frame, valid segmentation input and request ID.");
            if (input.kind == "text") return BuildForm(frame, input.text, requestId);
            // The server segments the one object a point, box or traced area (polygon) picks, with SAM 3.
            return new List<IMultipartFormSection> {
                new MultipartFormFileSection("image", frame.Jpeg, "capture.jpg", "image/jpeg"),
                new MultipartFormDataSection("segmentation_prompt", input.kind == "box"
                    ? JsonUtility.ToJson(new BoxPromptWire { box_xywh = input.box_xywh })
                    : input.kind == "polygon" ? JsonUtility.ToJson(new PolygonPromptWire { polygon_xy = input.polygon_xy })
                    : JsonUtility.ToJson(new PointPromptWire { point_px = input.point_px })),
                new MultipartFormDataSection("request_id", requestId),
                new MultipartFormDataSection("capture", JsonUtility.ToJson(frame.Metadata))
            };
        }

        public IEnumerator Infer(CapturedFrame frame, SegmentationPrompt input, Action<InferenceResult> onSuccess,
            Action<string> onError)
        {
            if (frame == null || input == null || !input.IsValid(frame.Metadata.image_width, frame.Metadata.image_height))
            { onError("Capture a frame and complete the selected segmentation prompt first."); yield break; }
            input = input.Copy();
            string prompt = input.Describe();
            string requestId = Guid.NewGuid().ToString("N");
            var form = BuildForm(frame, input, requestId);
            if (transport == InferenceTransport.BundledExample)
            {
                yield return new WaitForSecondsRealtime(mockDelaySeconds);
                InferenceResult result = null;
                string error = null;
                try
                {
                    var asset = Resources.Load<TextAsset>(RecordedFrameSource.ExampleResponsePath);
                    if (asset == null) throw new InvalidOperationException("Bundled example response missing.");
                    result = new InferenceResult
                    {
                        Response = ResponseParser.Parse(asset.text), IsMock = true, SubmittedPrompt = prompt, SubmittedInput = input,
                        // Never attach cached chair predictions to a live frame or fabricated pose.
                        PredictionFrame = frame.Metadata.source == "chair_example"
                            ? frame : RecordedFrameSource.LoadExample(frame.Metadata.session_id)
                    };
                }
                catch (Exception exception) { error = exception.Message; }
                if (error != null) onError(error); else onSuccess(result);
                yield break;
            }
            string url = Endpoint;
            if (!Uri.TryCreate(url, UriKind.Absolute, out var uri) ||
                (uri.Scheme != "http" && uri.Scheme != "https") ||
                uri.Host.Equals("SERVER_HOST", StringComparison.OrdinalIgnoreCase))
            { onError("Set the server endpoint to a reachable HTTP(S) server address."); yield break; }
            using (var request = UnityWebRequest.Post(url, form))
            {
                activeRequest = request;
                request.timeout = timeoutSeconds;
                request.SetRequestHeader("Accept", "application/json");
                yield return request.SendWebRequest();
                activeRequest = null;
                if (request.result != UnityWebRequest.Result.Success)
                { onError($"Server request failed (HTTP {request.responseCode}): {request.error}"); yield break; }
                InferenceResult result = null;
                string error = null;
                try
                {
                    var response = ResponseParser.Parse(request.downloadHandler.text);
                    // The server assigns its own request_id and cleans the prompt ("The Chairs." is asked
                    // as "chair"), so the capture it echoes unchanged identifies the request.
                    if (response.capture != JsonUtility.ToJson(frame.Metadata) ||
                        response.image_width != frame.Metadata.image_width ||
                        response.image_height != frame.Metadata.image_height)
                        throw new FormatException("The server's response does not match this capture or its image dimensions.");
                    result = new InferenceResult { Response = response, PredictionFrame = frame, SubmittedPrompt = prompt, SubmittedInput = input };
                }
                catch (Exception exception) { error = exception.Message; }
                if (error != null) onError(error); else onSuccess(result);
            }
        }

        public void Cancel()
        {
            if (activeRequest != null)
            {
                activeRequest.Abort();
                activeRequest.Dispose();
                activeRequest = null;
            }
        }

        void OnDisable() { Cancel(); }
    }
}
