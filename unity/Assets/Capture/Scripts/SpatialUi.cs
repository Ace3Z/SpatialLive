using TMPro;
using UnityEngine;
using UnityEngine.UI;
using UnityEngine.XR.Interaction.Toolkit.UI;

namespace SpatialLive.Capture
{
    // Building blocks for the in-room UI: world-space canvases, glass panels, labels and the click sound.
    // Sizes are in millimetres (1 canvas unit = 1 mm).
    public static class SpatialUi
    {
        static AudioSource clickSource;

        public static Canvas WorldCanvas(string name, Vector2 sizeMm, bool interactive)
        {
            var root = new GameObject(name, typeof(RectTransform), typeof(Canvas));
            var canvas = root.GetComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvas.worldCamera = Camera.main;
            var rect = (RectTransform)root.transform;
            rect.sizeDelta = sizeMm;
            rect.localScale = Vector3.one * UiStyle.MetresPerPixel;
            if (interactive)
            {
                root.AddComponent<TrackedDeviceGraphicRaycaster>();
                // Editor simulation: a mouse or trackpad click works as a pinch.
                if (Application.isEditor && QuestSimulation.Enabled) root.AddComponent<GraphicRaycaster>();
            }
            return canvas;
        }

        public static RectTransform Rect(string name, Transform parent, Vector2 anchorMin, Vector2 anchorMax,
            Vector2 offsetMin = default, Vector2 offsetMax = default)
        {
            var rect = (RectTransform)new GameObject(name, typeof(RectTransform)).transform;
            rect.SetParent(parent, false);
            rect.anchorMin = anchorMin;
            rect.anchorMax = anchorMax;
            rect.offsetMin = offsetMin;
            rect.offsetMax = offsetMax;
            return rect;
        }

        // A rounded glass panel with a hairline outline.
        public static RoundedRectGraphic Glass(string name, Transform parent, Vector2 anchorMin, Vector2 anchorMax,
            float radius = 24, Color? colour = null)
        {
            var rect = Rect(name, parent, anchorMin, anchorMax);
            var glass = RoundedRectGraphic.Add(rect.gameObject, colour ?? UiStyle.Glass, 1.5f, radius);
            glass.sheen = .07f;
            return glass;
        }

        // Makes a floating panel movable: a pinch on its glass background, or on a grab bar (a short pill just under
        // its bottom edge), carries it along the hand ray (WindowDragHandle). Buttons keep their own pinches.
        public static void Movable(Canvas canvas, Graphic background)
        {
            var target = (RectTransform)canvas.transform;
            background.gameObject.AddComponent<WindowDragHandle>().Target = target;
            var bar = Rect("Grab bar", canvas.transform, new Vector2(.5f, 0), new Vector2(.5f, 0));
            bar.pivot = new Vector2(.5f, 1);
            bar.sizeDelta = new Vector2(120, 12);
            bar.anchoredPosition = new Vector2(0, -16);
            var pill = RoundedRectGraphic.Add(bar.gameObject, new Color(1, 1, 1, .55f));
            pill.raycastTarget = true;
            // A taller invisible strip around the pill, so it is easy to hit with a hand ray.
            var hit = Rect("Grab area", bar, Vector2.zero, Vector2.one, new Vector2(-40, -18), new Vector2(40, 18));
            var area = hit.gameObject.AddComponent<Image>();
            area.color = Color.clear;
            hit.gameObject.AddComponent<WindowDragHandle>().Target = target;
            bar.gameObject.AddComponent<WindowDragHandle>().Target = target;
        }

        // A plain rectangle (dims, bars).
        public static Image Panel(string name, Transform parent, Color colour, Vector2 anchorMin, Vector2 anchorMax,
            Vector2 offsetMin = default, Vector2 offsetMax = default)
        {
            var image = Rect(name, parent, anchorMin, anchorMax, offsetMin, offsetMax).gameObject.AddComponent<Image>();
            image.color = colour;
            image.raycastTarget = false;
            return image;
        }

        public static TextMeshProUGUI Label(string name, Transform parent, string text, float sizeMm, Color colour,
            TextAlignmentOptions alignment, bool title = false)
        {
            var label = Rect(name, parent, Vector2.zero, Vector2.one).gameObject.AddComponent<TextMeshProUGUI>();
            label.font = title ? UiStyle.TitleFont : UiStyle.BodyFont;
            label.fontSize = sizeMm;
            label.color = colour;
            label.alignment = alignment;
            label.text = text;
            label.richText = false;
            label.raycastTarget = false;
            label.textWrappingMode = TextWrappingModes.Normal;
            label.overflowMode = TextOverflowModes.Ellipsis;
            return label;
        }

        // Upright, a little below the eyes, in the direction the user faces.
        public static Pose InFront(float distance, float drop)
        {
            var head = Camera.main;
            if (head == null) return new Pose(Vector3.forward * distance, Quaternion.identity);
            var forward = Vector3.ProjectOnPlane(head.transform.forward, Vector3.up);
            if (forward.sqrMagnitude < 1e-4f) forward = Vector3.ProjectOnPlane(head.transform.up, Vector3.up);
            forward.Normalize();
            var position = head.transform.position + forward * Mathf.Max(distance, UiStyle.NearestUiDistance) + Vector3.down * drop;
            var facing = position - head.transform.position;
            facing.y = 0;
            return new Pose(position, Quaternion.LookRotation(facing.sqrMagnitude > 1e-6f ? facing : forward, Vector3.up));
        }

        // Does the ray pass over the rect, or within margin (metres) of it? A pinch that just misses a button then
        // does not fall through to the room.
        public static bool Over(RectTransform rect, Ray ray, float margin)
        {
            var plane = new Plane(rect.forward, rect.position);
            if (!plane.Raycast(ray, out float along)) return false;
            var local = rect.InverseTransformPoint(ray.GetPoint(along));
            var r = rect.rect;
            float pad = margin / Mathf.Max(1e-6f, rect.lossyScale.x);
            return local.x >= r.xMin - pad && local.x <= r.xMax + pad && local.y >= r.yMin - pad && local.y <= r.yMax + pad;
        }

        // A soft click on every press, from the user's head.
        public static void Click()
        {
            var clip = UiAssets.Instance != null ? UiAssets.Instance.click : null;
            var head = Camera.main;
            if (clip == null || head == null) return;
            if (clickSource == null)
            {
                clickSource = head.gameObject.AddComponent<AudioSource>();
                clickSource.playOnAwake = false;
                clickSource.spatialBlend = 0;
                clickSource.volume = .45f;
            }
            clickSource.PlayOneShot(clip);
        }
    }
}
