using System;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace SpatialLive.Capture
{
    // History, opened from the menu in the menu's place: every segmentation task and visual question of this
    // session, newest first. A row shows the masks on the photo, what was found or asked, and the visual answer.
    // Pinching a row closes History and brings that task back into the room (Reopen). Clear history, held for
    // HoldSeconds, empties it.
    public sealed class HistoryPanel : SidePanel
    {
        const float Width = 760, Height = 640, RowHeight = 112, Pad = 22, Thumb = 136;
        const float ClearWidth = 190, ClearHeight = 40, HoldSeconds = 1f;

        public HistoryLog Log;
        public Action<HistoryLog.Task> Reopen;
        RectTransform content;
        ScrollRect scroll;
        TextMeshProUGUI empty;
        UiButton clear;

        void Awake()
        {
            BuildFrame("SpatialLive history", new Vector2(Width, Height), "History");
            var view = SpatialUi.Rect("List", canvas.transform, new Vector2(0, 1), new Vector2(0, 1));
            Place(view, Pad, 78, Width - Pad * 2, Height - 78 - Pad);
            RoundedRectGraphic.Add(view.gameObject, new Color(0, 0, 0, 0), 0, 0).raycastTarget = true; // scroll by dragging anywhere
            var viewport = SpatialUi.Rect("Viewport", view, Vector2.zero, Vector2.one);
            viewport.gameObject.AddComponent<RectMask2D>();
            content = SpatialUi.Rect("Content", viewport, new Vector2(0, 1), new Vector2(1, 1));
            content.pivot = new Vector2(.5f, 1);
            scroll = view.gameObject.AddComponent<ScrollRect>();
            scroll.viewport = viewport;
            scroll.content = content;
            scroll.horizontal = false;
            scroll.movementType = ScrollRect.MovementType.Clamped;
            scroll.scrollSensitivity = 30;
            empty = SpatialUi.Label("Empty", canvas.transform,
                "Nothing yet.\nPinch an object, draw around one, or hold the pinch and ask a question.", 19,
                UiStyle.InkMuted, TextAlignmentOptions.Center);
            Place(empty.rectTransform, Pad, 240, Width - Pad * 2, 140);
            // Beside the close button; quiet until held, so a brush of the finger cannot empty it.
            clear = UiButton.Create("Clear history", canvas.transform, new Vector2(ClearWidth, ClearHeight), 16, null, ClearHeight / 2);
            clear.TextColour = UiStyle.InkMuted;
            Place((RectTransform)clear.transform, Width - 62 - 12 - ClearWidth, 22, ClearWidth, ClearHeight);
            clear.gameObject.AddComponent<HoldToPress>().Init(clear, HoldSeconds, ClearHeight / 2, () => Log?.Clear());
        }

        void Start() { if (Log != null) Log.Changed += OnChanged; }

        protected override void OnDestroy()
        {
            if (Log != null) Log.Changed -= OnChanged;
            base.OnDestroy();
        }

        public override void Open()
        {
            base.Open();
            Build();
            scroll.verticalNormalizedPosition = 1; // newest at the top
        }

        void OnChanged() { if (IsOpen) Build(); }

        void Build()
        {
            for (int i = content.childCount - 1; i >= 0; i--) Destroy(content.GetChild(i).gameObject);
            var tasks = Log != null ? Log.Tasks : null;
            int count = tasks?.Count ?? 0;
            empty.gameObject.SetActive(count == 0);
            clear.Interactable = count > 0;
            float width = Width - Pad * 2, y = 0;
            for (int i = 0; i < count; i++)
            {
                Row(tasks[i], width, y);
                y += RowHeight + 10;
            }
            content.sizeDelta = new Vector2(0, y);
        }

        void Row(HistoryLog.Task task, float width, float top)
        {
            var row = UiButton.Create("", content, new Vector2(width, RowHeight), 16, () => Reopen?.Invoke(task), 18);
            row.name = "Task " + task.Title;
            Place((RectTransform)row.transform, 0, top, width, RowHeight);
            const float inner = 12;
            float textLeft = inner + Thumb + 16, textWidth = width - textLeft - inner;

            var picture = Log.PictureOf(task);
            var frame = SpatialUi.Rect("Thumbnail", row.transform, new Vector2(0, 1), new Vector2(0, 1));
            Place(frame, inner, inner, Thumb, RowHeight - inner * 2);
            RoundedRectGraphic.Add(frame.gameObject, new Color(0, 0, 0, .3f), 0, 10);
            if (picture != null)
            {
                var image = SpatialUi.Rect("Masks", frame, Vector2.zero, Vector2.one).gameObject.AddComponent<RawImage>();
                image.texture = picture;
                image.raycastTarget = false;
                var fit = image.gameObject.AddComponent<AspectRatioFitter>();
                fit.aspectMode = AspectRatioFitter.AspectMode.FitInParent;
                fit.aspectRatio = (float)picture.width / picture.height;
            }

            string how = task.IsQuestion ? "Question" : task.kind == "point" ? "Pointed at" : task.kind == "box" ? "Box" : "Area";
            string found = task.found == 0 ? "nothing found" : task.found == 1 ? "1 found"
                : $"{task.found} found";
            var title = SpatialUi.Label("Title", row.transform, task.IsQuestion ? "“" + task.Title + "”" : task.Title, 20,
                UiStyle.Ink, TextAlignmentOptions.TopLeft, title: !task.IsQuestion);
            title.textWrappingMode = TextWrappingModes.NoWrap;
            Place(title.rectTransform, textLeft, inner + 2, textWidth, 28);
            var meta = SpatialUi.Label("Meta", row.transform, $"{how}  ·  {found}  ·  {task.time}" + (task.mock ? "  ·  example" : ""),
                14, UiStyle.InkMuted, TextAlignmentOptions.TopLeft);
            Place(meta.rectTransform, textLeft, inner + 34, textWidth, 20);
            if (!string.IsNullOrEmpty(task.answer))
            {
                var answer = SpatialUi.Label("Answer", row.transform, task.answer, 16, UiStyle.Ink, TextAlignmentOptions.TopLeft);
                answer.overflowMode = TextOverflowModes.Ellipsis;
                Place(answer.rectTransform, textLeft, inner + 58, textWidth, RowHeight - inner * 2 - 58);
            }
        }
    }
}
