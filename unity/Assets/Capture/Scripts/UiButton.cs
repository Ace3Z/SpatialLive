using System;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;

namespace SpatialLive.Capture
{
    // A soft, rounded button for the in-room UI. Hand rays, controllers and poke reach it through the canvas's
    // TrackedDeviceGraphicRaycaster, the editor mouse through its GraphicRaycaster. It brightens on hover,
    // dips on press and clicks; a selected button (the current mode) is light with dark text.
    public sealed class UiButton : MonoBehaviour, IPointerEnterHandler, IPointerExitHandler, IPointerDownHandler,
        IPointerUpHandler, IPointerClickHandler
    {
        public RoundedRectGraphic Background { get; private set; }
        public TextMeshProUGUI Label { get; private set; }
        public Action Clicked;
        public Color RestColour = UiStyle.Fill, HoverColour = UiStyle.FillHover, PressedColour = UiStyle.FillPressed;
        public Color TextColour = UiStyle.Ink;

        bool hovered, pressed, selected, interactable = true;
        float scale = 1, targetScale = 1;

        public bool Interactable
        {
            get => interactable;
            set { interactable = value; Refresh(); }
        }

        // Lit as if a pointer were over it: a fingertip close in front of it (PalmMenu), which sends no pointer events.
        public bool Hovered
        {
            get => hovered;
            set { if (hovered != value) { hovered = value; Refresh(); } }
        }

        public bool Selected
        {
            get => selected;
            set { selected = value; Refresh(); }
        }

        public static UiButton Create(string text, Transform parent, Vector2 sizeMm, float fontMm, Action onClick,
            float radius = 14)
        {
            var rect = SpatialUi.Rect(text, parent, new Vector2(.5f, .5f), new Vector2(.5f, .5f));
            rect.sizeDelta = sizeMm;
            var button = rect.gameObject.AddComponent<UiButton>();
            button.Background = RoundedRectGraphic.Add(rect.gameObject, UiStyle.Fill, 1.2f, radius);
            button.Background.raycastTarget = true; // the button catches the pointer, its text does not
            var layout = rect.gameObject.AddComponent<UnityEngine.UI.LayoutElement>();
            layout.minWidth = layout.preferredWidth = sizeMm.x;
            layout.minHeight = layout.preferredHeight = sizeMm.y;
            button.Label = SpatialUi.Label("Text", rect, text, fontMm, UiStyle.Ink, TextAlignmentOptions.Center);
            button.Label.textWrappingMode = TextWrappingModes.NoWrap;
            button.Label.rectTransform.offsetMin = new Vector2(10, 0);
            button.Label.rectTransform.offsetMax = new Vector2(-10, 0);
            button.Clicked = onClick;
            button.Refresh();
            return button;
        }

        public void SetText(string text) { if (Label != null && Label.text != text) Label.text = text; }

        public void OnPointerEnter(PointerEventData eventData) { hovered = true; Refresh(); }
        public void OnPointerExit(PointerEventData eventData) { hovered = false; pressed = false; Refresh(); }
        public void OnPointerDown(PointerEventData eventData) { pressed = true; Refresh(); }
        public void OnPointerUp(PointerEventData eventData) { pressed = false; Refresh(); }

        public void OnPointerClick(PointerEventData eventData)
        {
            if (Application.isEditor && QuestSimulation.Enabled)
                Debug.Log($"Quest simulation: pressed {name}{(interactable ? "" : " (disabled)")}");
            if (!interactable) return;
            SpatialUi.Click();
            Clicked?.Invoke();
        }

        void Refresh()
        {
            if (Background == null) return;
            Color fill = selected ? UiStyle.Ink : pressed ? PressedColour : hovered ? HoverColour : RestColour;
            if (!interactable) fill.a *= .4f;
            Background.color = fill;
            Background.SetOutline(Background.outline, selected ? new Color(1, 1, 1, 0) : hovered && interactable
                ? new Color(1, 1, 1, .35f) : UiStyle.Hairline);
            if (Label != null)
            {
                var text = selected ? UiStyle.InkOnLight : TextColour;
                if (!interactable) text.a = .4f;
                Label.color = text;
            }
            targetScale = pressed && interactable ? .96f : 1;
        }

        void Update()
        {
            if (Mathf.Approximately(scale, targetScale)) return;
            scale = Mathf.MoveTowards(scale, targetScale, Time.unscaledDeltaTime * .6f);
            transform.localScale = Vector3.one * scale;
        }
    }
}
