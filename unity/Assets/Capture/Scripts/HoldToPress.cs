using System;
using UnityEngine;
using UnityEngine.EventSystems;

namespace SpatialLive.Capture
{
    // A button that acts only after being held down: a fill grows across it while the fingertip stays on it, and
    // lifting or sliding off before it is full cancels. For buttons that remove things (Clear all, Clear history).
    public sealed class HoldToPress : MonoBehaviour, IPointerDownHandler, IPointerUpHandler, IPointerExitHandler
    {
        UiButton button;
        RectTransform fill;
        float seconds, progress;
        bool down;
        Action done;

        // radius: the button's corner radius (mm), so the fill has the same shape.
        public void Init(UiButton target, float holdSeconds, float radius, Action onDone)
        {
            button = target;
            seconds = holdSeconds;
            done = onDone;
            fill = SpatialUi.Rect("Hold fill", transform, Vector2.zero, new Vector2(0, 1));
            fill.SetSiblingIndex(0); // behind the label
            RoundedRectGraphic.Add(fill.gameObject, new Color(UiStyle.Record.r, UiStyle.Record.g, UiStyle.Record.b, .55f), 0, radius);
        }

        public void OnPointerDown(PointerEventData eventData) { if (button.Interactable) down = true; }
        public void OnPointerUp(PointerEventData eventData) => Cancel();
        public void OnPointerExit(PointerEventData eventData) => Cancel();
        void OnDisable() => Cancel();

        void Cancel() { down = false; progress = 0; Show(); }

        void Update()
        {
            if (!down) return;
            progress += Time.unscaledDeltaTime / seconds;
            if (progress >= 1)
            {
                down = false; // lift and press again to do it again
                progress = 0;
                SpatialUi.Click();
                done();
            }
            Show();
        }

        void Show() { if (fill != null) fill.anchorMax = new Vector2(progress, 1); }
    }
}
