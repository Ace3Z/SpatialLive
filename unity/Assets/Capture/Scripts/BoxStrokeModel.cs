namespace SpatialLive.Capture
{
    // An open stroke is enough: include every sampled pixel, not just its endpoints.
    public sealed class BoxStrokeModel
    {
        int width, height, minX, minY, maxX, maxY;
        public bool Active { get; private set; }
        public void Begin(double u, double v, int imageWidth, int imageHeight)
        {
            var pixel = SegmentationPrompt.ImagePixel(u, v, imageWidth, imageHeight);
            width = imageWidth; height = imageHeight;
            minX = maxX = pixel[0]; minY = maxY = pixel[1]; Active = true;
        }
        public void Add(double u, double v)
        {
            if (!Active) return;
            var pixel = SegmentationPrompt.ImagePixel(u, v, width, height);
            minX = System.Math.Min(minX, pixel[0]); maxX = System.Math.Max(maxX, pixel[0]);
            minY = System.Math.Min(minY, pixel[1]); maxY = System.Math.Max(maxY, pixel[1]);
        }
        public SegmentationPrompt Bounds => Active ? SegmentationPrompt.FromCorners(
            new[] { minX, minY }, new[] { maxX, maxY }) : null;
        public SegmentationPrompt Complete()
        {
            var result = Active && (minX != maxX || minY != maxY) ? Bounds : null;
            Active = false;
            return result;
        }
        public void Cancel() => Active = false;
    }
}
