using System;
using System.Collections.Generic;
using UnityEngine;

namespace SpatialLive.Capture
{
    [Serializable]
    public sealed class CaptureMetadata
    {
        public string capture_id;
        public string session_id;
        public string source;
        public string camera_id;
        public int image_width;
        public int image_height;
        public string sampled_at_utc;
        public bool timestamp_valid;
        public double sensor_timestamp_seconds;
        public string timestamp_clock;
        public string pixel_origin = "top_left";
        public string conversion;
        public bool orientation_verified;
        public bool intrinsics_valid;
        public Vector2 focal_length_px;
        public Vector2 principal_point_px;
        public Vector2Int calibration_resolution;
        public bool camera_pose_valid;
        public Vector3 camera_position_world;
        public Quaternion camera_rotation_world;
        public string pose_reference;
        public string notes;
    }

    public sealed class CapturedFrame
    {
        public readonly byte[] Jpeg;
        public readonly CaptureMetadata Metadata;

        public CapturedFrame(byte[] jpeg, CaptureMetadata metadata)
        {
            if (jpeg == null || jpeg.Length == 0 || metadata == null)
                throw new ArgumentException("A capture needs JPEG bytes and metadata.");
            Jpeg = jpeg;
            Metadata = metadata;
        }
    }

    [Serializable]
    public sealed class DetectionInstance
    {
        public int instance_id;
        public string prompt;
        public float score;
        public int[] bbox_xywh;
        public int area_px;
        public int[] anchor_px;
        public float anchor_radius_px;
        public int[] samples_px;
        public string color;
        public string color_top2;
        public int[] color_rgb;
    }

    [Serializable]
    public sealed class InferenceTimings
    {
        public float decode, inference, postprocess, encode, total;
    }

    [Serializable]
    public sealed class InferenceResponse
    {
        public string api_version;
        public string request_id;
        public bool cached;
        public string method;
        public string config;
        public string model_version;
        public string prompt;
        public int image_width;
        public int image_height;
        public float score_thr;
        public float dedup_mask_iou;
        public DetectionInstance[] instances;
        public string annotated_jpg_b64;
        public string label_png_b64;
        public InferenceTimings timings_ms;
        // The current server example has capture: "". Keep its wire type unchanged.
        public string capture;
        public string error_code;
        public string error_message;
        // Visual QA (qwen3d backend): the answer to the question, with the instances it refers to. Empty from the
        // segmentation-only server; the chat history then shows a short summary instead.
        public string answer;
    }

    public sealed class InferenceResult
    {
        public InferenceResponse Response;
        public CapturedFrame PredictionFrame;
        public bool IsMock;
        public string SubmittedPrompt;
        public SegmentationPrompt SubmittedInput;
    }

    public static class ResponseParser
    {
        public static InferenceResponse Parse(string json)
        {
            if (string.IsNullOrWhiteSpace(json)) throw new FormatException("Empty server response.");
            var response = JsonUtility.FromJson<InferenceResponse>(json);
            if (response == null) throw new FormatException("Invalid server response.");
            if (!string.IsNullOrEmpty(response.error_code))
                throw new FormatException($"Server {response.error_code}: {response.error_message}");
            if (response.api_version != "1.0") throw new FormatException("Expected server api_version 1.0.");
            if (string.IsNullOrEmpty(response.request_id) || string.IsNullOrEmpty(response.prompt))
                throw new FormatException("Response is missing request_id or prompt.");
            if (response.image_width <= 0 || response.image_height <= 0 || response.instances == null)
                throw new FormatException("Response is missing image dimensions or instances.");
            if (string.IsNullOrEmpty(response.annotated_jpg_b64))
                throw new FormatException("Response is missing its annotated image.");
            var ids = new HashSet<int>();
            foreach (var instance in response.instances)
            {
                if (instance == null || instance.instance_id <= 0 || !ids.Add(instance.instance_id))
                    throw new FormatException("Instance identifiers must be positive and unique.");
                if (instance.bbox_xywh == null || instance.bbox_xywh.Length != 4 ||
                    instance.anchor_px == null || instance.anchor_px.Length != 2)
                    throw new FormatException("An instance is missing its bounding box or anchor pixel.");
                if (instance.anchor_px[0] < 0 || instance.anchor_px[0] >= response.image_width ||
                    instance.anchor_px[1] < 0 || instance.anchor_px[1] >= response.image_height)
                    throw new FormatException("An instance anchor lies outside the image.");
            }
            return response;
        }
    }
}
