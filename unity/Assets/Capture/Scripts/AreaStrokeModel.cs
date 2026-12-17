using System.Collections.Generic;

namespace SpatialLive.Capture
{
    // Retain the contour, rather than replacing it with an enclosing rectangle.
    public sealed class AreaStrokeModel
    {
        readonly List<int> vertices = new List<int>();
        int width, height;
        public void Begin(double u, double v, int imageWidth, int imageHeight)
        {
            vertices.Clear(); width = imageWidth; height = imageHeight; Add(u, v);
        }
        public void Add(double u, double v)
        {
            var pixel = SegmentationPrompt.ImagePixel(u, v, width, height);
            if (vertices.Count >= 2048 || (vertices.Count > 0 &&
                vertices[vertices.Count - 2] == pixel[0] && vertices[vertices.Count - 1] == pixel[1])) return;
            vertices.Add(pixel[0]); vertices.Add(pixel[1]);
        }
        public SegmentationPrompt Complete()
        {
            var prompt = new SegmentationPrompt { kind = "polygon", polygon_xy = vertices.ToArray() };
            vertices.Clear();
            return prompt.IsValid(width, height) ? prompt : null;
        }
        public void Cancel() => vertices.Clear();
        // Pixel-centre, even-odd fill. The last vertex connects to the first automatically.
        public static byte[] Rasterize(SegmentationPrompt prompt, int width, int height)
        {
            if (prompt == null || prompt.kind != "polygon" || !prompt.IsValid(width, height))
                throw new System.ArgumentException("A valid captured-image polygon is required.");
            var mask = new byte[checked(width * height)];
            var points = prompt.polygon_xy;
            var intersections = new List<double>();
            for (int y = 0; y < height; y++)
            {
                intersections.Clear(); double row = y + .5;
                for (int i = 0, j = points.Length - 2; i < points.Length; j = i, i += 2)
                {
                    if ((points[i + 1] > row) == (points[j + 1] > row)) continue;
                    intersections.Add(points[i] + (row - points[i + 1]) *
                        (points[j] - points[i]) / (points[j + 1] - (double)points[i + 1]));
                }
                intersections.Sort();
                for (int k = 0; k + 1 < intersections.Count; k += 2)
                {
                    int start = System.Math.Max(0, (int)System.Math.Ceiling(intersections[k] - .5));
                    int end = System.Math.Min(width, (int)System.Math.Ceiling(intersections[k + 1] - .5));
                    for (int x = start; x < end; x++) mask[y * width + x] = 255;
                }
            }
            return mask;
        }
    }
}
