using System;
using System.Collections.Generic;
using UnityEngine;

namespace SpatialLive.Positioning
{
    // One instance of the server's label PNG. Rows run top-down, like the photo's pixels; the
    // label image may have a different size from the uploaded photo.
    public sealed class InstanceMask
    {
        public readonly int Width, Height, Id;
        readonly byte[] labels;

        public InstanceMask(byte[] labelsTopDown, int width, int height, int id)
        {
            if (width <= 0 || height <= 0 || labelsTopDown == null || labelsTopDown.Length != width * height)
                throw new ArgumentException("Label size does not match its data.");
            labels = labelsTopDown; Width = width; Height = height; Id = id;
        }

        // A photo pixel is inside when it and the four label pixels erodePx away all belong to
        // the instance, so a mask edge that bleeds onto the background is left out.
        public bool Contains(Vector2 photoPixel, int photoWidth, int photoHeight, int erodePx)
        {
            int x = (int)((photoPixel.x + 0.5f) * Width / photoWidth), y = (int)((photoPixel.y + 0.5f) * Height / photoHeight);
            return Is(x, y) && Is(x - erodePx, y) && Is(x + erodePx, y) && Is(x, y - erodePx) && Is(x, y + erodePx);
        }

        bool Is(int x, int y) => x >= 0 && x < Width && y >= 0 && y < Height && labels[y * Width + x] == Id;
    }

    // An upright box: turned about world +y only, since furniture stands on the floor.
    public readonly struct YawBox
    {
        public readonly Vector3 Center, Size;
        public readonly float YawRadians;

        public YawBox(Vector3 center, Vector3 size, float yawRadians)
        {
            Center = center; Size = size; YawRadians = yawRadians;
        }

        public Quaternion Rotation => new Quaternion(0, Mathf.Sin(YawRadians / 2), 0, Mathf.Cos(YawRadians / 2));

        // Size as width, height, depth for a viewer looking along viewDirection: width is the
        // footprint side across the view. The fitted x and z follow the footprint, not the viewer.
        public Vector3 SizeAcross(Vector3 viewDirection)
        {
            var flat = new Vector3(viewDirection.x, 0, viewDirection.z).normalized;
            bool xAcross = Mathf.Abs(Vector3.Dot(Rotation * Vector3.right, flat)) <= Mathf.Abs(Vector3.Dot(Rotation * Vector3.forward, flat));
            return xAcross ? Size : new Vector3(Size.z, Size.y, Size.x);
        }

        // Bit 0 picks +x, bit 1 +y, bit 2 +z in the box's own axes.
        public Vector3 Corner(int index) => Center + Rotation * new Vector3(
            (index & 1) != 0 ? Size.x / 2 : -Size.x / 2,
            (index & 2) != 0 ? Size.y / 2 : -Size.y / 2,
            (index & 4) != 0 ? Size.z / 2 : -Size.z / 2);

        // The 12 edges as corner index pairs.
        public static readonly int[] Edges = { 0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 1, 3, 4, 6, 5, 7, 0, 4, 1, 5, 2, 6, 3, 7 };
    }

    // The part of the captured depth that the selected mask covers: world points, and a
    // triangle mesh between neighbouring texels that lie on the same surface.
    // Pure math (no engine calls), so the standalone checks can run it outside Unity.
    public sealed class ObjectSurface
    {
        public readonly List<Vector3> Points = new List<Vector3>();
        public readonly List<int> Triangles = new List<int>();

        // A triangle spans one surface while its corners differ in depth by less than this.
        const float EdgeJumpMetres = 0.04f, EdgeJumpPerMetre = 0.04f;

        public static ObjectSurface Build(DepthSnapshot depth, Pose depthCamera, CameraModel photo, InstanceMask mask, int erodePx)
        {
            var surface = new ObjectSurface();
            var index = new int[depth.Width * depth.Height];
            var along = new List<float>();
            for (int row = 0; row < depth.Height; row++)
                for (int column = 0; column < depth.Width; column++)
                {
                    int texel = row * depth.Width + column;
                    index[texel] = -1;
                    if (!depth.TryTexelPoint(depthCamera, column, row, out var world) ||
                        !photo.TryProject(world, out var pixel) ||
                        !mask.Contains(pixel, photo.Width, photo.Height, erodePx)) continue;
                    index[texel] = along.Count;
                    along.Add(photo.DepthOf(world));
                    surface.Points.Add(world);
                }
            if (along.Count == 0) return surface;

            // Background seen through gaps in the mask sits far behind the object: drop depths
            // outside Tukey's fences, widened a little for thin objects.
            var sorted = new List<float>(along);
            sorted.Sort();
            float q1 = Percentile(sorted, 0.25f), q3 = Percentile(sorted, 0.75f), spread = 1.5f * (q3 - q1) + 0.1f;
            float low = q1 - spread, high = q3 + spread;
            var kept = new List<Vector3>();
            var keptAlong = new List<float>();
            for (int texel = 0; texel < index.Length; texel++)
            {
                if (index[texel] < 0) continue;
                float value = along[index[texel]];
                if (value < low || value > high) { index[texel] = -1; continue; }
                kept.Add(surface.Points[index[texel]]);
                keptAlong.Add(value);
                index[texel] = kept.Count - 1;
            }
            surface.Points.Clear();
            surface.Points.AddRange(kept);

            // Two triangles per 2 x 2 texel cell, wound clockwise as the camera sees them.
            for (int row = 0; row + 1 < depth.Height; row++)
                for (int column = 0; column + 1 < depth.Width; column++)
                {
                    int a = index[row * depth.Width + column], b = index[row * depth.Width + column + 1];
                    int c = index[(row + 1) * depth.Width + column], d = index[(row + 1) * depth.Width + column + 1];
                    surface.AddTriangle(a, c, b, keptAlong);
                    surface.AddTriangle(b, c, d, keptAlong);
                }
            return surface;
        }

        void AddTriangle(int a, int b, int c, List<float> along)
        {
            if (a < 0 || b < 0 || c < 0) return;
            float near = Math.Min(along[a], Math.Min(along[b], along[c]));
            float far = Math.Max(along[a], Math.Max(along[b], along[c]));
            if (far - near > EdgeJumpMetres + EdgeJumpPerMetre * near) return;
            Triangles.Add(a); Triangles.Add(b); Triangles.Add(c);
        }

        // Sorted values; linear between ranks.
        public static float Percentile(List<float> sorted, float fraction)
        {
            float rank = fraction * (sorted.Count - 1);
            int below = (int)rank;
            if (below + 1 >= sorted.Count) return sorted[sorted.Count - 1];
            return sorted[below] + (sorted[below + 1] - sorted[below]) * (rank - below);
        }
    }

    // The smallest upright box around the points. Seen from above, the points form the
    // object's footprint; the yaw where a rectangle hugs that footprint with the least area
    // lines the box up with the object's sides, even when only one or two faces were seen.
    // Extents use the 2nd to 98th percentile, so a few stray points cannot stretch the box.
    public static class BoxFitter
    {
        const float Trim = 0.02f;

        public static bool TryFit(List<Vector3> points, out YawBox box, int minPoints = 30, int maxPoints = 2000)
        {
            box = default;
            if (points == null || points.Count < minPoints) return false;
            int stride = Math.Max(1, (points.Count + maxPoints - 1) / maxPoints);
            var sample = new List<Vector3>();
            for (int i = 0; i < points.Count; i += stride) sample.Add(points[i]);

            var u = new List<float>(sample.Count);
            var v = new List<float>(sample.Count);
            float bestArea = float.MaxValue, bestYaw = 0;
            Vector2 bestMin = default, bestMax = default;
            // A rectangle turned by 90 degrees is the same rectangle, so a quarter turn covers all.
            for (int degree = 0; degree < 90; degree++)
            {
                float yaw = degree * Mathf.Deg2Rad, cos = Mathf.Cos(yaw), sin = Mathf.Sin(yaw);
                u.Clear(); v.Clear();
                // Coordinates along the box's x axis (cos, 0, -sin) and z axis (sin, 0, cos).
                foreach (var point in sample)
                {
                    u.Add(cos * point.x - sin * point.z);
                    v.Add(sin * point.x + cos * point.z);
                }
                u.Sort(); v.Sort();
                var min = new Vector2(ObjectSurface.Percentile(u, Trim), ObjectSurface.Percentile(v, Trim));
                var max = new Vector2(ObjectSurface.Percentile(u, 1 - Trim), ObjectSurface.Percentile(v, 1 - Trim));
                float area = (max.x - min.x) * (max.y - min.y);
                if (area < bestArea) { bestArea = area; bestYaw = yaw; bestMin = min; bestMax = max; }
            }

            var heights = new List<float>(sample.Count);
            foreach (var point in sample) heights.Add(point.y);
            heights.Sort();
            float bottom = ObjectSurface.Percentile(heights, Trim), top = ObjectSurface.Percentile(heights, 1 - Trim);
            float c = Mathf.Cos(bestYaw), s = Mathf.Sin(bestYaw);
            var mid = (bestMin + bestMax) / 2;
            var center = new Vector3(c * mid.x + s * mid.y, (bottom + top) / 2, -s * mid.x + c * mid.y);
            box = new YawBox(center, new Vector3(bestMax.x - bestMin.x, top - bottom, bestMax.y - bestMin.y), bestYaw);
            return true;
        }
    }
}
