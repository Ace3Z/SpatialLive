using System;

namespace SpatialLive.Capture
{
    public enum SegmentationPromptMode { Text, Box, Point, Area }

    [Serializable]
    public sealed class SegmentationPrompt
    {
        public string kind;
        public string text;
        public int[] box_xywh;
        public int[] point_px;
        public int[] polygon_xy;

        public static SegmentationPrompt FromText(string value) => new SegmentationPrompt { kind = "text", text = value?.Trim() };

        public bool IsValid(int width, int height)
        {
            if (width <= 0 || height <= 0) return false;
            if (kind == "text") return !string.IsNullOrWhiteSpace(text);
            if (kind == "point") return point_px != null && point_px.Length == 2 &&
                point_px[0] >= 0 && point_px[0] < width && point_px[1] >= 0 && point_px[1] < height;
            if (kind == "polygon")
            {
                if (polygon_xy == null || polygon_xy.Length < 6 || polygon_xy.Length > 2048 || polygon_xy.Length % 2 != 0) return false;
                long area = 0;
                for (int i = 0, j = polygon_xy.Length - 2; i < polygon_xy.Length; j = i, i += 2)
                {
                    if (polygon_xy[i] < 0 || polygon_xy[i] >= width || polygon_xy[i + 1] < 0 || polygon_xy[i + 1] >= height) return false;
                    area += (long)polygon_xy[j] * polygon_xy[i + 1] - (long)polygon_xy[i] * polygon_xy[j + 1];
                }
                return area != 0;
            }
            return kind == "box" && box_xywh != null && box_xywh.Length == 4 &&
                box_xywh[0] >= 0 && box_xywh[1] >= 0 && box_xywh[2] > 0 && box_xywh[3] > 0 &&
                (long)box_xywh[0] + box_xywh[2] <= width && (long)box_xywh[1] + box_xywh[3] <= height;
        }

        public static int[] ImagePixel(double u, double v, int width, int height)
        {
            if (width <= 0 || height <= 0 || double.IsNaN(u) || double.IsNaN(v) || u < 0 || u > 1 || v < 0 || v > 1)
                throw new ArgumentException("Choose a point inside the captured image.");
            return new[] { Math.Min((int)(u * width), width - 1), Math.Min((int)((1 - v) * height), height - 1) };
        }

        public static SegmentationPrompt FromCorners(int[] first, int[] second) => new SegmentationPrompt {
            kind = "box", box_xywh = new[] { Math.Min(first[0], second[0]), Math.Min(first[1], second[1]),
                Math.Abs(first[0] - second[0]) + 1, Math.Abs(first[1] - second[1]) + 1 }
        };

        public SegmentationPrompt Copy() => new SegmentationPrompt { kind = kind, text = text,
            box_xywh = box_xywh == null ? null : (int[])box_xywh.Clone(),
            point_px = point_px == null ? null : (int[])point_px.Clone(),
            polygon_xy = polygon_xy == null ? null : (int[])polygon_xy.Clone() };

        public string Describe() => kind == "text" ? text : kind == "box" ? "box prompt" : kind == "polygon" ? "drawn area prompt" : "point prompt";
    }
}
