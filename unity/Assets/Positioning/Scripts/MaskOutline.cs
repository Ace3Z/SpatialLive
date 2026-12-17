using UnityEngine;

namespace SpatialLive.Positioning
{
    // The glowing looks of live tracking, drawn from the tracked mask's real edge. Outline: a line `gap` pixels out
    // from the edge and `lineWidth` wide, so it follows the object's shape without covering it. Mask: the mask filled
    // see-through with a line on its edge. Both have soft edges (no stair-steps once filtered) and a halo fading
    // outward over `glow` pixels, and a faint one inside the gap. Pure logic on the label image (safe on a worker
    // thread): the distance of every pixel near the mask to the mask, by a 3-4 chamfer transform (Borgefors 1986,
    // within ~8% of the true distance), over the mask's box grown by the line and halo only.
    public static class MaskOutline
    {
        // Halo strength next to the line and inside the gap, as a share of the line's.
        const float HaloAlpha = .6f, GapGlowAlpha = .3f;

        // labels: the tracking answer's label image as texture rows (bottom-up), pixel value r = object id.
        // box: the mask's box (x, y, w, h), rows counted from the top. gap: pixels between the mask and the line.
        // glow: how far the halo reaches past the line, in pixels; fill: alpha inside the mask (0 for Outline).
        // Returns alpha in the same layout as labels: white on the line, fading out over the halo.
        public static Color32[] Glow(Color32[] labels, int width, int height, int id, int[] box, int gap, int lineWidth, int glow, byte fill)
        {
            var alpha = new Color32[labels.Length];
            if (box == null || box.Length < 4 || box[2] <= 0 || box[3] <= 0) return alpha;
            int reach = gap + lineWidth + glow + 2;
            int x0 = Mathf.Max(0, box[0] - reach), y0 = Mathf.Max(0, box[1] - reach);
            int x1 = Mathf.Min(width - 1, box[0] + box[2] - 1 + reach), y1 = Mathf.Min(height - 1, box[1] + box[3] - 1 + reach);
            int w = x1 - x0 + 1, h = y1 - y0 + 1;
            const int Far = int.MaxValue / 2;
            var d = new int[w * h];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    d[y * w + x] = labels[(height - 1 - (y0 + y)) * width + x0 + x].r == id ? 0 : Far;
            // Forward pass (top-left to bottom-right), then backward: straight steps cost 3, diagonal 4.
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int i = y * w + x, v = d[i];
                    if (v == 0) continue;
                    if (x > 0) v = Mathf.Min(v, d[i - 1] + 3);
                    if (y > 0)
                    {
                        v = Mathf.Min(v, d[i - w] + 3);
                        if (x > 0) v = Mathf.Min(v, d[i - w - 1] + 4);
                        if (x < w - 1) v = Mathf.Min(v, d[i - w + 1] + 4);
                    }
                    d[i] = v;
                }
            for (int y = h - 1; y >= 0; y--)
                for (int x = w - 1; x >= 0; x--)
                {
                    int i = y * w + x, v = d[i];
                    if (v == 0) continue;
                    if (x < w - 1) v = Mathf.Min(v, d[i + 1] + 3);
                    if (y < h - 1)
                    {
                        v = Mathf.Min(v, d[i + w] + 3);
                        if (x < w - 1) v = Mathf.Min(v, d[i + w + 1] + 4);
                        if (x > 0) v = Mathf.Min(v, d[i + w - 1] + 4);
                    }
                    d[i] = v;
                }
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int v = d[y * w + x];
                    float a = v == 0 ? fill / 255f : Profile(v / 3f, gap, lineWidth, glow);
                    if (a <= 0) continue;
                    alpha[(height - 1 - (y0 + y)) * width + x0 + x] = new Color32(255, 255, 255, (byte)Mathf.Clamp(Mathf.RoundToInt(a * 255), 0, 255));
                }
            return alpha;
        }

        // Alpha at `distance` pixels outside the mask: the line from gap to gap + lineWidth with 1-pixel soft edges,
        // with glow > 0 a halo after it, falling off over glow pixels, and a fainter one in the gap.
        public static float Profile(float distance, int gap, int lineWidth, int glow)
        {
            float t = distance - gap;  // from the line's inner edge
            float line = Mathf.Clamp01(t + 1) * Mathf.Clamp01(lineWidth + 1 - t);
            if (glow <= 0) return line;
            float past = t - lineWidth;
            float fade = 1 - past / glow;  // squared: bright near the line, a long soft tail, nothing at glow
            float halo = past <= 0 || past >= glow ? 0 : HaloAlpha * fade * fade;
            float inside = t >= 0 || gap <= 0 ? 0 : GapGlowAlpha * Mathf.Exp(1.5f * t / Mathf.Max(1, gap));
            return Mathf.Max(line, Mathf.Max(halo, inside));
        }
    }
}
