using System;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

namespace SpatialLive.Capture
{
    // Text mode: a small field in front of the user for a name or a question. On the Quest selecting it brings up
    // the system keyboard; Ask (or Enter) sends it like a spoken one.
    public sealed class TextPromptPanel : MonoBehaviour
    {
        const float Distance = .6f;
        public event Action<string> Submitted;
        Canvas canvas;
        TMP_InputField field;

        void Awake()
        {
            float font = 20;
            canvas = SpatialUi.WorldCanvas("Type a name or question", new Vector2(520, 156), interactive: true);
            SpatialUi.Glass("Background", canvas.transform, Vector2.zero, Vector2.one, 26).raycastTarget = true;
            var title = SpatialUi.Label("Title", canvas.transform, "Name an object or ask a question", font, UiStyle.InkMuted,
                TextAlignmentOptions.MidlineLeft);
            title.rectTransform.anchorMin = new Vector2(0, 1);
            title.rectTransform.offsetMin = new Vector2(24, -54);
            title.rectTransform.offsetMax = new Vector2(-70, -14);

            var box = SpatialUi.Rect("Field", canvas.transform, new Vector2(0, 0), new Vector2(1, 0), new Vector2(20, 20), new Vector2(-150, 84));
            var background = RoundedRectGraphic.Add(box.gameObject, new Color(1, 1, 1, .10f), 1.2f, 16);
            background.raycastTarget = true;
            var viewport = SpatialUi.Rect("Viewport", box, Vector2.zero, Vector2.one, new Vector2(16, 4), new Vector2(-16, -4));
            viewport.gameObject.AddComponent<RectMask2D>();
            var text = SpatialUi.Label("Text", viewport, "", font + 2, UiStyle.Ink, TextAlignmentOptions.MidlineLeft);
            text.textWrappingMode = TextWrappingModes.NoWrap;
            var placeholder = SpatialUi.Label("Placeholder", viewport, "chair, or “which chair is closer to the door?”", font,
                UiStyle.InkMuted, TextAlignmentOptions.MidlineLeft);
            placeholder.textWrappingMode = TextWrappingModes.NoWrap;
            field = box.gameObject.AddComponent<TMP_InputField>();
            field.textViewport = viewport;
            field.textComponent = text;
            field.placeholder = placeholder;
            field.fontAsset = UiStyle.BodyFont;
            field.pointSize = font + 2;
            field.lineType = TMP_InputField.LineType.SingleLine;
            field.targetGraphic = background;
            field.onSubmit.AddListener(_ => Submit());

            var ask = UiButton.Create("Ask", canvas.transform, new Vector2(110, 64), font, Submit, 16);
            var rect = (RectTransform)ask.transform;
            rect.anchorMin = rect.anchorMax = new Vector2(1, 0);
            rect.pivot = new Vector2(1, 0);
            rect.anchoredPosition = new Vector2(-20, 20);
            ask.RestColour = UiStyle.Select;
            ask.HoverColour = Color.Lerp(UiStyle.Select, Color.white, .25f);
            ask.TextColour = UiStyle.InkOnLight;
            ask.Interactable = true;
            var close = UiButton.Create("×", canvas.transform, new Vector2(44, 44), 24, Close, 22);
            var closeRect = (RectTransform)close.transform;
            closeRect.anchorMin = closeRect.anchorMax = new Vector2(1, 1);
            closeRect.pivot = new Vector2(1, 1);
            closeRect.anchoredPosition = new Vector2(-12, -10);
            canvas.gameObject.SetActive(false);
        }

        void OnDestroy() { if (canvas != null) Destroy(canvas.gameObject); }

        public bool IsOpen => canvas != null && canvas.gameObject.activeSelf;

        public void Open()
        {
            var pose = SpatialUi.InFront(Distance, .05f);
            canvas.transform.SetPositionAndRotation(pose.position, pose.rotation);
            canvas.gameObject.SetActive(true);
            field.text = "";
            field.Select();
            field.ActivateInputField();
        }

        public void Close()
        {
            if (canvas == null || !canvas.gameObject.activeSelf) return;
            if (EventSystem.current != null && EventSystem.current.currentSelectedGameObject == field.gameObject)
                EventSystem.current.SetSelectedGameObject(null);
            canvas.gameObject.SetActive(false);
        }

        void Submit()
        {
            string words = field.text.Trim();
            if (words.Length == 0) return;
            Close();
            Submitted?.Invoke(words);
        }
    }
}
