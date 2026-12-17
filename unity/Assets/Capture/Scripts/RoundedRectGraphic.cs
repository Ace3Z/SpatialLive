using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

namespace SpatialLive.Capture
{
    // A rounded rectangle (a pill when radius >= half the height) with an optional outline, without a sprite
    // asset. With a transparent fill it is just the outline, as for the box around a found object.
    [RequireComponent(typeof(CanvasRenderer))]
    public sealed class RoundedRectGraphic : MaskableGraphic
    {
        public float radius = 999;        // clamped to half the shorter side
        public float outline;             // outline width, 0 for none
        public Color outlineColour = new Color(1, 1, 1, .10f);
        public float sheen;               // 0..1: how much lighter the top is than the bottom (a soft gradient)
        const int CornerSegments = 10;
        static readonly List<Vector2> outer = new List<Vector2>(), inner = new List<Vector2>();

        public static RoundedRectGraphic Add(GameObject target, Color fill, float outlineWidth = 0, float cornerRadius = 999)
        {
            if (target.GetComponent<CanvasRenderer>() == null) target.AddComponent<CanvasRenderer>();
            var shape = target.AddComponent<RoundedRectGraphic>();
            shape.color = fill;
            shape.outline = outlineWidth;
            shape.radius = cornerRadius;
            shape.outlineColour = UiStyle.Hairline;
            shape.raycastTarget = false;
            return shape;
        }

        public void SetOutline(float width, Color colour)
        {
            outline = width;
            outlineColour = colour;
            SetVerticesDirty();
        }

        protected override void OnPopulateMesh(VertexHelper mesh)
        {
            mesh.Clear();
            var rect = rectTransform.rect;
            float r = Mathf.Min(radius, rect.width / 2, rect.height / 2);
            var innerRect = new Rect(rect.x + outline, rect.y + outline, rect.width - outline * 2, rect.height - outline * 2);
            if (color.a > 0) Fan(mesh, outline > 0 ? innerRect : rect, Mathf.Max(0, r - outline), color, sheen);
            if (outline > 0 && outlineColour.a > 0)
            {
                Contour(rect, r, outer);
                Contour(innerRect, Mathf.Max(0, r - outline), inner);
                int start = mesh.currentVertCount;
                for (int i = 0; i < outer.Count; i++)
                {
                    mesh.AddVert(outer[i], outlineColour, Vector2.zero);
                    mesh.AddVert(inner[i], outlineColour, Vector2.zero);
                }
                for (int i = 0; i < outer.Count; i++)
                {
                    int a = start + i * 2, b = start + (i + 1) % outer.Count * 2;
                    mesh.AddTriangle(a, b, a + 1);
                    mesh.AddTriangle(a + 1, b, b + 1);
                }
            }
        }

        static void Fan(VertexHelper mesh, Rect rect, float r, Color colour, float sheen)
        {
            Contour(rect, r, outer);
            int start = mesh.currentVertCount;
            Color At(float y)
            {
                var c = Color.Lerp(colour, Color.white, sheen * Mathf.InverseLerp(rect.yMin, rect.yMax, y));
                c.a = colour.a;
                return c;
            }
            mesh.AddVert(rect.center, At(rect.center.y), Vector2.zero);
            foreach (var point in outer) mesh.AddVert(point, At(point.y), Vector2.zero);
            for (int i = 0; i < outer.Count; i++)
                mesh.AddTriangle(start, start + 1 + (i + 1) % outer.Count, start + 1 + i);
        }

        // Points around the rounded rectangle, counter-clockwise from the top-right corner.
        static void Contour(Rect rect, float r, List<Vector2> points)
        {
            points.Clear();
            Vector2[] centres =
            {
                new Vector2(rect.xMax - r, rect.yMax - r), new Vector2(rect.xMin + r, rect.yMax - r),
                new Vector2(rect.xMin + r, rect.yMin + r), new Vector2(rect.xMax - r, rect.yMin + r),
            };
            for (int corner = 0; corner < 4; corner++)
                for (int i = 0; i <= CornerSegments; i++)
                {
                    float angle = (corner * 90 + i * 90f / CornerSegments) * Mathf.Deg2Rad;
                    points.Add(centres[corner] + new Vector2(Mathf.Cos(angle), Mathf.Sin(angle)) * r);
                }
        }
    }
}
