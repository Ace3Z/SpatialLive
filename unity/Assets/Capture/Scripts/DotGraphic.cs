using UnityEngine;
using UnityEngine.UI;

namespace SpatialLive.Capture
{
    // A filled circle (or a ring, with thickness < 1) for canvases, without a sprite asset:
    // the logo dot, the shooting dot and the viewfinder's end point.
    [RequireComponent(typeof(CanvasRenderer))]
    public sealed class DotGraphic : MaskableGraphic
    {
        [Range(0.05f, 1)] public float thickness = 1;
        const int Segments = 40;

        public static DotGraphic Add(GameObject target, Color colour)
        {
            if (target.GetComponent<CanvasRenderer>() == null) target.AddComponent<CanvasRenderer>();
            var dot = target.AddComponent<DotGraphic>();
            dot.color = colour;
            dot.raycastTarget = false;
            return dot;
        }

        protected override void OnPopulateMesh(VertexHelper mesh)
        {
            mesh.Clear();
            var rect = rectTransform.rect;
            Vector2 centre = rect.center, radius = rect.size / 2;
            float inner = 1 - thickness;
            for (int i = 0; i <= Segments; i++)
            {
                float angle = i * Mathf.PI * 2 / Segments;
                var direction = new Vector2(Mathf.Cos(angle), Mathf.Sin(angle));
                mesh.AddVert(centre + Vector2.Scale(direction, radius), color, Vector2.zero);
                mesh.AddVert(centre + Vector2.Scale(direction, radius) * inner, color, Vector2.zero);
            }
            for (int i = 0; i < Segments; i++)
            {
                int a = i * 2;
                mesh.AddTriangle(a, a + 2, a + 1);
                mesh.AddTriangle(a + 1, a + 2, a + 3);
            }
        }
    }
}
