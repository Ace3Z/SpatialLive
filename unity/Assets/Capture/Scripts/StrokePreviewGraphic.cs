using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

namespace SpatialLive.Capture
{
    public sealed class StrokePreviewGraphic : MaskableGraphic
    {
        readonly List<Vector2> points = new List<Vector2>();
        public void Clear() { points.Clear(); SetVerticesDirty(); }
        public void Add(double u, double v)
        {
            var point = new Vector2((float)u, (float)v);
            // Limit rendering cost only; BoxStrokeModel still receives every sample.
            if (points.Count >= 1024) return;
            if (points.Count > 0 && (point - points[points.Count - 1]).sqrMagnitude < .000001f) return;
            points.Add(point); SetVerticesDirty();
        }
        protected override void OnPopulateMesh(VertexHelper mesh)
        {
            mesh.Clear();
            var rect = rectTransform.rect;
            for (int i = 1; i < points.Count; i++)
            {
                var a = rect.min + Vector2.Scale(points[i - 1], rect.size);
                var b = rect.min + Vector2.Scale(points[i], rect.size);
                var direction = b - a;
                if (direction.sqrMagnitude < .001f) continue;
                var normal = new Vector2(-direction.y, direction.x).normalized * 2f;
                int offset = mesh.currentVertCount;
                mesh.AddVert(a - normal, color, Vector2.zero); mesh.AddVert(a + normal, color, Vector2.zero);
                mesh.AddVert(b + normal, color, Vector2.zero); mesh.AddVert(b - normal, color, Vector2.zero);
                mesh.AddTriangle(offset, offset + 1, offset + 2); mesh.AddTriangle(offset, offset + 2, offset + 3);
            }
        }
    }
}
