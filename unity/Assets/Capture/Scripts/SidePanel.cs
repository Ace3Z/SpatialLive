using TMPro;
using UnityEngine;

namespace SpatialLive.Capture
{
    // A panel opened from the palm menu (Chat, Past objects, History, the tutorial), in front of the user. Only one is
    // open at a time, so nothing is ever stacked behind anything.
    public abstract class SidePanel : MonoBehaviour
    {
        public const float Distance = .75f;
        protected Canvas canvas;
        protected Vector2 size;
        public bool IsOpen => canvas != null && canvas.gameObject.activeSelf;
        static SidePanel open;
        public static SidePanel Current => open != null && open.IsOpen ? open : null;

        // Does the ray pass over the panel, or within margin (metres) of it?
        public bool Near(Ray ray, float margin) => IsOpen && SpatialUi.Over((RectTransform)canvas.transform, ray, margin);

        protected void BuildFrame(string name, Vector2 sizeMm, string title)
        {
            size = sizeMm;
            canvas = SpatialUi.WorldCanvas(name, sizeMm, interactive: true);
            var background = SpatialUi.Glass("Background", canvas.transform, Vector2.zero, Vector2.one, 30);
            background.raycastTarget = true;
            SpatialUi.Movable(canvas, background);
            var heading = SpatialUi.Label("Title", canvas.transform, title, 24, UiStyle.Ink, TextAlignmentOptions.MidlineLeft, title: true);
            Place(heading.rectTransform, 26, 22, sizeMm.x - 120, 40);
            var close = UiButton.Create("×", canvas.transform, new Vector2(40, 40), 26, Close, 20);
            Place((RectTransform)close.transform, sizeMm.x - 62, 22, 40, 40);
            canvas.gameObject.SetActive(false);
        }

        protected static void Place(RectTransform rect, float left, float top, float width, float height)
        {
            rect.anchorMin = rect.anchorMax = new Vector2(0, 1);
            rect.pivot = new Vector2(0, 1);
            rect.anchoredPosition = new Vector2(left, -top);
            rect.sizeDelta = new Vector2(width, height);
        }

        public virtual void Open()
        {
            if (open != null && open != this) open.Close();
            open = this;
            var pose = SpatialUi.InFront(Distance, .14f);
            canvas.transform.SetPositionAndRotation(pose.position, pose.rotation);
            canvas.gameObject.SetActive(true);
        }

        public virtual void Close()
        {
            if (canvas != null) canvas.gameObject.SetActive(false);
            if (open == this) open = null;
        }

        protected virtual void OnDestroy() { if (canvas != null) Destroy(canvas.gameObject); }
    }
}
