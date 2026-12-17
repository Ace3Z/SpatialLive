using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace SpatialLive.Capture
{
    // An arrow at the top right of the view, opposite the status tag and shortcuts (HeadUpDisplay), that points to where
    // an object was last seen while it is out of view: a navigation arrow head on a glass disc ringed in the selection
    // colour, nudging gently the way it points, and under it a pill with the object's name and how far it is. It
    // turns smoothly; behind the user it points sideways, the shorter way round. It fades in.
    public sealed class GuideArrow : MonoBehaviour
    {
        // Right: its centre, right of the line of sight at 1 m, clear of the tag even when that grows to its widest.
        const float Distance = 1.0f, Top = .193f, Right = .30f, FollowSpeed = 9f, TurnSpeed = 10f, FadeSeconds = .25f;
        const float Width = 260, Height = 168, Disc = 96, PillHeight = 44, Nudge = 5, NudgeHz = 1.2f;

        Canvas canvas;
        CanvasGroup group;
        RectTransform disc, arrow, pill;
        TextMeshProUGUI label;
        float angle, shownAt;
        bool shown;
        string labelFor;

        public static GuideArrow Create()
        {
            var guide = new GameObject("SpatialLive guide arrow").AddComponent<GuideArrow>();
            guide.Build();
            return guide;
        }

        void Build()
        {
            canvas = SpatialUi.WorldCanvas("SpatialLive guide arrow", new Vector2(Width, Height), interactive: false);
            canvas.transform.SetParent(transform, false);
            group = canvas.gameObject.AddComponent<CanvasGroup>();
            group.interactable = group.blocksRaycasts = false;

            disc = SpatialUi.Rect("Disc", canvas.transform, new Vector2(.5f, 1), new Vector2(.5f, 1));
            disc.sizeDelta = new Vector2(Disc, Disc);
            disc.anchoredPosition = new Vector2(0, -Disc / 2 - 2);
            RoundedRectGraphic.Add(disc.gameObject, UiStyle.Glass, 1.5f, 999).raycastTarget = false;
            var ring = SpatialUi.Rect("Ring", disc, Vector2.zero, Vector2.one);
            Add<RingGraphic>(ring.gameObject, UiStyle.Select);
            arrow = SpatialUi.Rect("Arrow", disc, new Vector2(.5f, .5f), new Vector2(.5f, .5f));
            arrow.sizeDelta = new Vector2(Disc * .46f, Disc * .52f);
            Add<ArrowGraphic>(arrow.gameObject, UiStyle.Select);

            pill = SpatialUi.Rect("Label", canvas.transform, new Vector2(.5f, 0), new Vector2(.5f, 0));
            pill.pivot = new Vector2(.5f, 0);
            pill.sizeDelta = new Vector2(160, PillHeight);
            RoundedRectGraphic.Add(pill.gameObject, UiStyle.Glass, 1.5f, PillHeight / 2).raycastTarget = false;
            label = SpatialUi.Label("Text", pill, "", 19, UiStyle.Ink, TextAlignmentOptions.Center, title: true);
            label.textWrappingMode = TextWrappingModes.NoWrap;
            label.overflowMode = TextOverflowModes.Ellipsis;
            label.richText = true;
            label.rectTransform.offsetMin = new Vector2(18, 0);
            label.rectTransform.offsetMax = new Vector2(-18, 0);

            canvas.gameObject.SetActive(false);
        }

        static T Add<T>(GameObject go, Color colour) where T : MaskableGraphic
        {
            go.AddComponent<CanvasRenderer>(); // a graphic made in code, of a nested class, gets none by itself
            var graphic = go.AddComponent<T>();
            graphic.color = colour;
            graphic.raycastTarget = false;
            return graphic;
        }

        // Point to target from now on, with the object's name and distance under the arrow.
        public void Point(Vector3 target, string name, float metres)
        {
            var head = Camera.main;
            if (head == null || canvas == null) return;
            var local = head.transform.InverseTransformPoint(target);
            // Behind: sideways, towards the nearer side (a little up so it does not read as "down").
            Vector2 direction = local.z > 0 ? new Vector2(local.x, local.y) : new Vector2(local.x >= 0 ? 1 : -1, .15f);
            if (direction.sqrMagnitude < 1e-6f) direction = Vector2.up;
            direction.Normalize();
            float goal = -Mathf.Atan2(direction.x, direction.y) * Mathf.Rad2Deg; // the arrow points up at 0
            if (!shown)
            {
                angle = goal;
                shownAt = Time.unscaledTime;
                Place(head.transform, 1);
                canvas.gameObject.SetActive(true);
                shown = true;
            }
            angle = Mathf.LerpAngle(angle, goal, 1 - Mathf.Exp(-TurnSpeed * Time.unscaledDeltaTime));
            arrow.localRotation = Quaternion.Euler(0, 0, angle);
            // A gentle nudge the way it points, so it reads as "go this way".
            float push = Nudge * (.5f + .5f * Mathf.Sin(Time.unscaledTime * NudgeHz * 2 * Mathf.PI));
            float a = angle * Mathf.Deg2Rad;
            arrow.anchoredPosition = new Vector2(-Mathf.Sin(a), Mathf.Cos(a)) * push;
            group.alpha = Mathf.Clamp01((Time.unscaledTime - shownAt) / FadeSeconds);

            string text = $"{name}  <color=#FFFFFF99>{metres:0.0} m</color>";
            if (text != labelFor)
            {
                labelFor = text;
                label.text = text;
                pill.sizeDelta = new Vector2(Mathf.Clamp(label.GetPreferredValues(text).x + 36, 110, Width), PillHeight);
            }
        }

        public void Hide()
        {
            if (!shown) return;
            shown = false;
            if (canvas != null) canvas.gameObject.SetActive(false);
        }

        void LateUpdate()
        {
            if (!shown || canvas == null) return;
            var head = Camera.main;
            if (head != null) Place(head.transform, 1 - Mathf.Exp(-FollowSpeed * Time.unscaledDeltaTime));
        }

        void Place(Transform head, float lerp)
        {
            // Its top edge level with the tags' top.
            float up = Top - Height / 2 * UiStyle.MetresPerPixel;
            var goal = head.position + head.forward * Distance + head.right * Right + head.up * up;
            var facing = Quaternion.LookRotation(goal - head.position, head.up);
            var t = canvas.transform;
            t.SetPositionAndRotation(Vector3.Lerp(t.position, goal, lerp), Quaternion.Slerp(t.rotation, facing, lerp));
        }

        void OnDestroy() { if (canvas != null) Destroy(canvas.gameObject); }

        // A navigation arrow head pointing up: a tip, two wings and a notch at the back, over a soft shadow.
        sealed class ArrowGraphic : MaskableGraphic
        {
            protected override void OnPopulateMesh(VertexHelper vh)
            {
                vh.Clear();
                var r = GetPixelAdjustedRect();
                Head(vh, r, new Vector2(0, -2.5f), 1.08f, new Color(0, 0, 0, .35f));
                Head(vh, r, Vector2.zero, 1, color);
            }

            static void Head(VertexHelper vh, Rect r, Vector2 offset, float scale, Color c)
            {
                var centre = r.center + offset;
                float w = r.width / 2 * scale, h = r.height / 2 * scale;
                int i = vh.currentVertCount;
                vh.AddVert(centre + new Vector2(0, h), c, Vector2.zero);         // tip
                vh.AddVert(centre + new Vector2(-w, -h), c, Vector2.zero);       // left wing
                vh.AddVert(centre + new Vector2(0, -h * .42f), c, Vector2.zero); // notch
                vh.AddVert(centre + new Vector2(w, -h), c, Vector2.zero);        // right wing
                vh.AddTriangle(i, i + 1, i + 2);
                vh.AddTriangle(i, i + 2, i + 3);
            }
        }

        // A thin ring just inside the disc's edge, in the selection colour.
        sealed class RingGraphic : MaskableGraphic
        {
            protected override void OnPopulateMesh(VertexHelper vh)
            {
                vh.Clear();
                var r = GetPixelAdjustedRect();
                float outer = Mathf.Min(r.width, r.height) / 2 - 3, inner = outer - 3;
                var c = color;
                c.a *= .7f;
                const int steps = 48;
                for (int k = 0; k <= steps; k++)
                {
                    float a = k * 2 * Mathf.PI / steps;
                    var d = new Vector2(Mathf.Cos(a), Mathf.Sin(a));
                    vh.AddVert(r.center + d * inner, c, Vector2.zero);
                    vh.AddVert(r.center + d * outer, c, Vector2.zero);
                }
                for (int k = 0; k < steps; k++)
                {
                    int j = k * 2;
                    vh.AddTriangle(j, j + 1, j + 3);
                    vh.AddTriangle(j, j + 3, j + 2);
                }
            }
        }
    }
}
