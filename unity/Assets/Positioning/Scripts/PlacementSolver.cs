using System;
using System.Collections.Generic;
using UnityEngine;
using SpatialLive.Capture;

namespace SpatialLive.Positioning
{
    public readonly struct Placement
    {
        public readonly bool Measured;
        public readonly Vector3 Point;
        public readonly float Depth;
        public readonly int Hits, Rays;
        // Bounding box extent at the measured depth; zero when unknown.
        public readonly Vector2 VisibleSizeMetres;

        public Placement(bool measured, Vector3 point, float depth, int hits, int rays, Vector2 visibleSizeMetres)
        {
            Measured = measured; Point = point; Depth = depth;
            Hits = hits; Rays = rays; VisibleSizeMetres = visibleSizeMetres;
        }
    }

    // Turns one instance's anchor and sample pixels into a visible-surface point.
    public static class PlacementSolver
    {
        // Anchor first: it is the mask pixel farthest from the border, so the least likely
        // to hit the background. The server's samples add support for the median depth.
        public static List<Vector2> MeasurementPixels(DetectionInstance instance)
        {
            var pixels = new List<Vector2> { Anchor(instance) };
            var samples = instance.samples_px;
            if (samples != null)
                for (int i = 0; i + 1 < samples.Length; i += 2) pixels.Add(new Vector2(samples[i], samples[i + 1]));
            return pixels;
        }

        public static Vector2 Anchor(DetectionInstance instance) => new Vector2(instance.anchor_px[0], instance.anchor_px[1]);

        // raycast returns the distance along a world ray to the first surface, or null.
        // The point lies on the anchor ray at the median depth of all hits.
        public static Placement Solve(CameraModel camera, DetectionInstance instance,
            Func<Ray, float?> raycast, int minHits)
        {
            var pixels = MeasurementPixels(instance);
            var depths = new List<float>(pixels.Count);
            foreach (var pixel in pixels)
            {
                var ray = camera.WorldRay(pixel);
                float? distance = raycast(ray);
                if (!distance.HasValue || distance.Value <= 0) continue;
                float depth = camera.DepthOf(ray.GetPoint(distance.Value));
                if (depth > 0) depths.Add(depth);
            }
            if (depths.Count < Math.Min(minHits, pixels.Count))
                return new Placement(false, default, 0, depths.Count, pixels.Count, Vector2.zero);
            float median = Median(depths);
            var size = Vector2.zero;
            if (instance.bbox_xywh != null && instance.bbox_xywh.Length == 4)
            {
                var metres = camera.MetresPerPixel(median);
                size = new Vector2(instance.bbox_xywh[2] * metres.x, instance.bbox_xywh[3] * metres.y);
            }
            return new Placement(true, camera.WorldPointAtDepth(pixels[0], median), median,
                depths.Count, pixels.Count, size);
        }

        public static float Median(List<float> values)
        {
            var sorted = new List<float>(values);
            sorted.Sort();
            int middle = sorted.Count / 2;
            return sorted.Count % 2 == 1 ? sorted[middle] : 0.5f * (sorted[middle - 1] + sorted[middle]);
        }

        // A stand-in instance for headset tests: the user's Point prompt on the live frame,
        // with a small ring of samples around it.
        public static DetectionInstance PointTestInstance(int[] pointPx, int width, int height, int ringRadiusPx)
        {
            var samples = new List<int>();
            for (int i = 0; i < 8; i++)
            {
                double angle = i * Math.PI / 4;
                samples.Add(Mathf.Clamp(pointPx[0] + (int)Math.Round(ringRadiusPx * Math.Cos(angle)), 0, width - 1));
                samples.Add(Mathf.Clamp(pointPx[1] + (int)Math.Round(ringRadiusPx * Math.Sin(angle)), 0, height - 1));
            }
            return new DetectionInstance
            {
                instance_id = 0, prompt = "point test", anchor_px = new[] { pointPx[0], pointPx[1] },
                anchor_radius_px = ringRadiusPx, samples_px = samples.ToArray()
            };
        }
    }
}
