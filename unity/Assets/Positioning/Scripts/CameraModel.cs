using UnityEngine;
using SpatialLive.Capture;

namespace SpatialLive.Positioning
{
    // How the uploaded JPEG relates to the native sensor image that the intrinsics describe.
    public enum ImageOrientation { Native, Rotate180, MirrorX, MirrorY }

    // Pinhole model of one captured frame; lens distortion is ignored.
    // Pixels follow the server: origin at the top-left pixel centre, x right, y down.
    // Camera space follows Unity: +x right, +y up, +z along the optical axis.
    // Pure math (no engine calls), so the standalone checks can run it outside Unity.
    public readonly struct CameraModel
    {
        public readonly int Width, Height;
        public readonly Vector2 FocalPx, PrincipalPx;
        public readonly Vector3 Position;
        public readonly Quaternion Rotation;
        public readonly ImageOrientation Orientation;

        public CameraModel(int width, int height, Vector2 focalPx, Vector2 principalPx,
            Vector3 position, Quaternion rotation, ImageOrientation orientation)
        {
            Width = width; Height = height;
            FocalPx = focalPx; PrincipalPx = principalPx;
            Position = position; Rotation = Normalize(rotation);
            Orientation = orientation;
        }

        public static bool TryCreate(CaptureMetadata metadata, ImageOrientation orientation,
            out CameraModel model, out string reason)
        {
            model = default;
            if (metadata == null) { reason = "The selection has no capture metadata."; return false; }
            if (metadata.image_width <= 0 || metadata.image_height <= 0)
            { reason = "The capture has no image size."; return false; }
            if (!metadata.intrinsics_valid || metadata.focal_length_px.x <= 0 || metadata.focal_length_px.y <= 0)
            { reason = "The capture has no camera intrinsics."; return false; }
            if (!metadata.camera_pose_valid) { reason = "The capture has no camera pose."; return false; }
            // Intrinsics belong to the calibration resolution. Scale them to the uploaded
            // image, keeping pixel centres aligned.
            var calibration = metadata.calibration_resolution;
            float sx = calibration.x > 0 ? (float)metadata.image_width / calibration.x : 1;
            float sy = calibration.y > 0 ? (float)metadata.image_height / calibration.y : 1;
            var focal = new Vector2(metadata.focal_length_px.x * sx, metadata.focal_length_px.y * sy);
            var principal = new Vector2((metadata.principal_point_px.x + 0.5f) * sx - 0.5f,
                (metadata.principal_point_px.y + 0.5f) * sy - 0.5f);
            model = new CameraModel(metadata.image_width, metadata.image_height, focal, principal,
                metadata.camera_position_world, metadata.camera_rotation_world, orientation);
            reason = "";
            return true;
        }

        // A viewer-centred stand-in for captures without calibration, used for previews only.
        public static CameraModel Nominal(int width, int height, Vector3 position, Quaternion rotation,
            float verticalFovDegrees)
        {
            float focal = 0.5f * height / Mathf.Tan(0.5f * verticalFovDegrees * Mathf.Deg2Rad);
            return new CameraModel(width, height, new Vector2(focal, focal),
                new Vector2((width - 1) * 0.5f, (height - 1) * 0.5f), position, rotation, ImageOrientation.Native);
        }

        // The same calibration seen from another pose, e.g. after an anchor correction.
        public CameraModel WithPose(Pose pose) =>
            new CameraModel(Width, Height, FocalPx, PrincipalPx, pose.position, pose.rotation, Orientation);

        // Every orientation is its own inverse, so this maps both ways.
        public Vector2 ToNative(Vector2 pixel)
        {
            float right = Width - 1, bottom = Height - 1;
            switch (Orientation)
            {
                case ImageOrientation.Rotate180: return new Vector2(right - pixel.x, bottom - pixel.y);
                case ImageOrientation.MirrorX: return new Vector2(right - pixel.x, pixel.y);
                case ImageOrientation.MirrorY: return new Vector2(pixel.x, bottom - pixel.y);
                default: return pixel;
            }
        }

        // Camera-space direction with z = 1, so direction * depth is the point at that depth.
        public Vector3 CameraDirection(Vector2 pixel)
        {
            var native = ToNative(pixel);
            return new Vector3((native.x - PrincipalPx.x) / FocalPx.x, -(native.y - PrincipalPx.y) / FocalPx.y, 1);
        }

        public Ray WorldRay(Vector2 pixel) => new Ray(Position, Rotation * CameraDirection(pixel));

        public Vector3 WorldPointAtDepth(Vector2 pixel, float depth) =>
            Position + Rotation * (CameraDirection(pixel) * depth);

        // Distance along the optical axis, not along the ray.
        public float DepthOf(Vector3 world) => Vector3.Dot(world - Position, Rotation * Vector3.forward);

        public bool TryProject(Vector3 world, out Vector2 pixel)
        {
            var local = Conjugate(Rotation) * (world - Position);
            if (local.z <= 1e-4f) { pixel = default; return false; }
            pixel = ToNative(new Vector2(PrincipalPx.x + FocalPx.x * local.x / local.z,
                PrincipalPx.y - FocalPx.y * local.y / local.z));
            return pixel.x >= -0.5f && pixel.x <= Width - 0.5f && pixel.y >= -0.5f && pixel.y <= Height - 0.5f;
        }

        // Metres covered by one pixel at the given depth.
        public Vector2 MetresPerPixel(float depth) => new Vector2(depth / FocalPx.x, depth / FocalPx.y);

        static Quaternion Conjugate(Quaternion q) => new Quaternion(-q.x, -q.y, -q.z, q.w);

        static Quaternion Normalize(Quaternion q)
        {
            float length = Mathf.Sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
            return length < 1e-6f ? new Quaternion(0, 0, 0, 1)
                : new Quaternion(q.x / length, q.y / length, q.z / length, q.w / length);
        }
    }
}
