using System;
using UnityEngine;

namespace SpatialLive.Positioning
{
    // One frame of Meta environment depth, copied to the CPU when a photo is captured.
    // Values are view-space depth in metres along the depth camera's forward axis; NaN marks
    // pixels without depth. Row 0 is texture v = 0, the bottom of the depth image.
    // The depth camera follows Unity: +x right, +y up, +z forward. Its pose is passed in,
    // so a capture anchor can carry it through tracking corrections.
    // Pure math (no engine calls), so the standalone checks can run it outside Unity.
    public sealed class DepthSnapshot
    {
        public readonly int Width, Height;
        // Tangents of the half-angles of the depth frustum, all positive.
        public readonly float TanLeft, TanRight, TanUp, TanDown;
        readonly float[] metres;

        public DepthSnapshot(int width, int height, float[] metres, float tanLeft, float tanRight, float tanUp, float tanDown)
        {
            if (width <= 0 || height <= 0 || metres == null || metres.Length != width * height)
                throw new ArgumentException("Depth size does not match its data.");
            Width = width; Height = height; this.metres = metres;
            TanLeft = tanLeft; TanRight = tanRight; TanUp = tanUp; TanDown = tanDown;
        }

        // Meta stores [0, 1] depth from an OpenGL-style projection, as AR Foundation's
        // occlusion shaders read it (Utils.hlsl). An infinite far plane uses the limit form.
        public static float LinearDepth(float stored, float near, float far)
        {
            if (!(stored > 0 && stored < 1)) return float.NaN;
            float ndc = stored * 2 - 1;
            float scale, offset;
            if (far < near || float.IsInfinity(far)) { scale = -2 * near; offset = -1; }
            else { scale = -2 * far * near / (far - near); offset = -(far + near) / (far - near); }
            float depth = scale / (ndc + offset);
            return depth > 0 && !float.IsInfinity(depth) ? depth : float.NaN;
        }

        // The raw values, rows bottom-up; shared, so read only.
        public float[] Values => metres;

        public float ValidFraction
        {
            get
            {
                int valid = 0;
                foreach (float value in metres) if (!float.IsNaN(value)) valid++;
                return (float)valid / metres.Length;
            }
        }

        // For headset checks: the same depth with its rows in the opposite order.
        public DepthSnapshot FlippedRows()
        {
            var flipped = new float[metres.Length];
            for (int row = 0; row < Height; row++)
                Array.Copy(metres, row * Width, flipped, (Height - 1 - row) * Width, Width);
            return new DepthSnapshot(Width, Height, flipped, TanLeft, TanRight, TanUp, TanDown);
        }

        // Texture coordinates (v = 0 at the bottom) and view depth of a world point.
        public bool TryProject(Pose camera, Vector3 world, out Vector2 uv, out float depth)
        {
            var local = Conjugate(camera.rotation) * (world - camera.position);
            depth = local.z;
            uv = default;
            if (depth <= 1e-4f) return false;
            uv = new Vector2((local.x / depth + TanLeft) / (TanLeft + TanRight),
                (local.y / depth + TanDown) / (TanUp + TanDown));
            return uv.x >= 0 && uv.x <= 1 && uv.y >= 0 && uv.y <= 1;
        }

        // Nearest texel, so depth edges are not blended into points between surfaces.
        public float Sample(Vector2 uv)
        {
            int column = Mathf.Clamp((int)(uv.x * Width), 0, Width - 1);
            int row = Mathf.Clamp((int)(uv.y * Height), 0, Height - 1);
            return metres[row * Width + column];
        }

        // Distance along the ray to the first surface the depth map records, or null.
        // Marches in fixed steps and interpolates the crossing between the last two.
        public float? Raycast(Pose camera, Ray ray, float minDistance = 0.1f, float maxDistance = 6, float step = 0.01f)
        {
            float previousGap = float.NaN, previousDistance = 0;
            for (float distance = minDistance; distance <= maxDistance; distance += step)
            {
                float gap = float.NaN;
                if (TryProject(camera, ray.GetPoint(distance), out var uv, out float depth))
                {
                    float surface = Sample(uv);
                    if (!float.IsNaN(surface)) gap = depth - surface;
                }
                if (gap >= 0)
                    return float.IsNaN(previousGap) ? distance
                        : previousDistance + (distance - previousDistance) * -previousGap / (gap - previousGap);
                previousGap = gap;
                previousDistance = distance;
            }
            return null;
        }

        // The world point one texel recorded; false where it has no depth.
        public bool TryTexelPoint(Pose camera, int column, int row, out Vector3 world)
        {
            float depth = metres[row * Width + column];
            world = default;
            if (float.IsNaN(depth)) return false;
            float tanX = (column + 0.5f) / Width * (TanLeft + TanRight) - TanLeft;
            float tanY = (row + 0.5f) / Height * (TanUp + TanDown) - TanDown;
            world = camera.position + camera.rotation * (new Vector3(tanX, tanY, 1) * depth);
            return true;
        }

        // The depth as the photo camera sees it: each depth texel becomes a world point, which
        // is projected into the photo and kept if nearest (z-buffer). Values are depth along the
        // photo's optical axis; NaN where nothing projects. Row 0 is the top row, like the
        // photo's pixels. Each point fills 2 x 2 output pixels to close sampling gaps.
        public float[] InPhotoView(Pose depthCamera, CameraModel photo, int width, int height)
        {
            var result = new float[width * height];
            for (int i = 0; i < result.Length; i++) result[i] = float.NaN;
            float scaleX = (float)width / photo.Width, scaleY = (float)height / photo.Height;
            for (int row = 0; row < Height; row++)
                for (int column = 0; column < Width; column++)
                {
                    if (!TryTexelPoint(depthCamera, column, row, out var world) || !photo.TryProject(world, out var pixel)) continue;
                    float along = photo.DepthOf(world);
                    int x = (int)((pixel.x + 0.5f) * scaleX), y = (int)((pixel.y + 0.5f) * scaleY);
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++)
                        {
                            int px = x + dx, py = y + dy;
                            if (px < 0 || px >= width || py < 0 || py >= height) continue;
                            int index = py * width + px;
                            if (float.IsNaN(result[index]) || along < result[index]) result[index] = along;
                        }
                }
            return result;
        }

        // Depth as colour: red near, then yellow, green and cyan, to blue at maxMetres and
        // beyond; the missing colour where there is no depth. Keeps the input's row order.
        public static Color32[] Colorize(float[] metres, float maxMetres, byte alpha, Color32 missing)
        {
            var stops = new[] { new Color32(255, 0, 0, alpha), new Color32(255, 255, 0, alpha), new Color32(0, 255, 0, alpha),
                new Color32(0, 255, 255, alpha), new Color32(0, 0, 255, alpha) };
            var pixels = new Color32[metres.Length];
            for (int i = 0; i < metres.Length; i++)
            {
                if (float.IsNaN(metres[i])) { pixels[i] = missing; continue; }
                float t = Mathf.Clamp01(metres[i] / maxMetres) * (stops.Length - 1);
                int stop = Mathf.Min((int)t, stops.Length - 2);
                pixels[i] = Color32.Lerp(stops[stop], stops[stop + 1], t - stop);
            }
            return pixels;
        }

        static Quaternion Conjugate(Quaternion q) => new Quaternion(-q.x, -q.y, -q.z, q.w);
    }
}
