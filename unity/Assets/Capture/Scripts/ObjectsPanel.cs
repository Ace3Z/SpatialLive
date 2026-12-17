using System.Collections.Generic;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

namespace SpatialLive.Capture
{
    // Objects, opened from the menu in the menu's place: the objects marked so far (the last
    // RoomGrounding.MaxRemembered), the most recently seen first, each with when it was last seen and how far away.
    // The search field at the top narrows the list to names like what is typed ("chai" finds the chair). Pinching
    // a row, or Enter with a match, goes back to that object: an arrow at the top of the view leads to where it was
    // last seen, its mask from memory shows over it, and live tracking follows it again once it is in view. Enter
    // with no match looks for it in the room. × on a row deletes that object.
    public sealed class ObjectsPanel : SidePanel
    {
        const float Width = 600, Height = 700, Pad = 24, Top = 78, FieldHeight = 60, RowHeight = 78, Gap = 8;
        const float RefreshSeconds = 1;

        public RoomGrounding Grounding;
        TMP_InputField field;
        TextMeshProUGUI placeholder, empty, hint;
        VirtualKeyboard keyboard;
        RectTransform content;
        ScrollRect scroll;
        readonly List<(RoomGrounding.PastObject past, TextMeshProUGUI meta)> rows = new List<(RoomGrounding.PastObject, TextMeshProUGUI)>();
        string listedFor;
        int listedCount = -1;
        float refreshedAt;

        void Awake()
        {
            BuildFrame("SpatialLive objects", new Vector2(Width, Height), "Past objects");
            BuildField();
            hint = SpatialUi.Label("Hint", canvas.transform, "", 14, UiStyle.InkMuted, TextAlignmentOptions.TopLeft);
            Place(hint.rectTransform, Pad + 4, Top + FieldHeight + 8, Width - Pad * 2, 20);
            float listTop = Top + FieldHeight + 36;
            var view = SpatialUi.Rect("List", canvas.transform, new Vector2(0, 1), new Vector2(0, 1));
            Place(view, Pad, listTop, Width - Pad * 2, Height - listTop - Pad);
            RoundedRectGraphic.Add(view.gameObject, new Color(0, 0, 0, 0), 0, 0).raycastTarget = true;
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
            empty = SpatialUi.Label("Empty", canvas.transform, "", 18, UiStyle.InkMuted, TextAlignmentOptions.Center);
            Place(empty.rectTransform, Pad, listTop + 120, Width - Pad * 2, 120);
        }

        void BuildField()
        {
            const float font = 19;
            var box = SpatialUi.Rect("Search", canvas.transform, new Vector2(0, 1), new Vector2(0, 1));
            Place(box, Pad, Top, Width - Pad * 2, FieldHeight);
            var background = RoundedRectGraphic.Add(box.gameObject, new Color(1, 1, 1, .10f), 1.2f, 16);
            background.raycastTarget = true;
            var viewport = SpatialUi.Rect("Viewport", box, Vector2.zero, Vector2.one, new Vector2(16, 4), new Vector2(-16, -4));
            viewport.gameObject.AddComponent<RectMask2D>();
            var text = SpatialUi.Label("Text", viewport, "", font, UiStyle.Ink, TextAlignmentOptions.MidlineLeft);
            text.textWrappingMode = TextWrappingModes.NoWrap;
            placeholder = SpatialUi.Label("Placeholder", viewport, "Search past objects", font - 2, UiStyle.InkMuted, TextAlignmentOptions.MidlineLeft);
            placeholder.textWrappingMode = TextWrappingModes.NoWrap;
            field = box.gameObject.AddComponent<TMP_InputField>();
            field.textViewport = viewport;
            field.textComponent = text;
            field.placeholder = placeholder;
            field.fontAsset = UiStyle.BodyFont;
            field.pointSize = font;
            field.lineType = TMP_InputField.LineType.SingleLine;
            field.targetGraphic = background;
            field.onSubmit.AddListener(_ => Submit());
            // Our keyboard, as in Chat (ChatPanel): it opens near the hands when the field is touched or pinched.
            field.shouldHideSoftKeyboard = true;
            field.onSelect.AddListener(_ => keyboard.Open());
            field.onValueChanged.AddListener(_ => { keyboard.Echo(field.text, placeholder.text); Build(); });
            keyboard = gameObject.AddComponent<VirtualKeyboard>();
            keyboard.Build();
            keyboard.Typed += letters => { field.text += letters; field.caretPosition = field.text.Length; };
            keyboard.Backspace += () => { if (field.text.Length > 0) field.text = field.text.Substring(0, field.text.Length - 1); };
            keyboard.Enter += Submit;
            keyboard.Hide += () => { keyboard.Close(); Deselect(); };
        }

        // Enter: the best match, else look for it in the room.
        void Submit()
        {
            string words = field.text.Trim();
            if (words.Length == 0 || Grounding == null) return;
            var best = Grounding.Recall(words, out float score);
            field.text = "";
            Close();
            if (best != null && score >= ObjectNameMatch.Suggest) Grounding.GoTo(best);
            else Grounding.LookFor(words);
        }

        void Deselect()
        {
            if (field != null && EventSystem.current != null && EventSystem.current.currentSelectedGameObject == field.gameObject)
                EventSystem.current.SetSelectedGameObject(null);
        }

        public override void Open()
        {
            base.Open();
            keyboard.Close();
            field.text = "";
            listedFor = null;
            Build();
            scroll.verticalNormalizedPosition = 1;
        }

        public override void Close()
        {
            if (keyboard != null) keyboard.Close();
            Deselect();
            base.Close();
        }

        void Update()
        {
            if (!IsOpen || Grounding == null || Time.unscaledTime - refreshedAt < RefreshSeconds) return;
            refreshedAt = Time.unscaledTime;
            if (Grounding.Count != listedCount) { listedFor = null; Build(); return; }
            // Only the times and distances change.
            var now = new Dictionary<object, RoomGrounding.PastObject>();
            foreach (var p in Grounding.PastObjects()) now[p.Key] = p;
            foreach (var (past, meta) in rows)
                if (now.TryGetValue(past.Key, out var fresh)) meta.text = Meta(fresh);
        }

        void Build()
        {
            if (content == null || Grounding == null) return;
            string query = field != null ? field.text.Trim() : "";
            if (query == listedFor && Grounding.Count == listedCount) return;
            listedFor = query;
            listedCount = Grounding.Count;
            for (int i = content.childCount - 1; i >= 0; i--) Destroy(content.GetChild(i).gameObject);
            rows.Clear();
            var all = Grounding.PastObjects();
            var shown = new List<(RoomGrounding.PastObject past, float score)>();
            foreach (var past in all)
            {
                float score = query.Length == 0 ? 1 : ObjectNameMatch.Score(query, past.Name);
                if (score >= ObjectNameMatch.Listed) shown.Add((past, score));
            }
            // Searching: the closest names first (the newest seen among equals); else newest seen first, as listed.
            if (query.Length > 0) shown.Sort((a, b) => b.score != a.score ? b.score.CompareTo(a.score) : b.past.SeenAt.CompareTo(a.past.SeenAt));
            float width = Width - Pad * 2, y = 0;
            for (int i = 0; i < shown.Count; i++)
            {
                Row(shown[i].past, width, y, best: query.Length > 0 && i == 0 && shown[i].score >= ObjectNameMatch.Suggest);
                y += RowHeight + Gap;
            }
            content.sizeDelta = new Vector2(0, y);
            empty.gameObject.SetActive(shown.Count == 0);
            empty.text = all.Count == 0 ? "Nothing marked yet.\nPinch an object, or ask where something is."
                : $"No past object like “{query}”.\nPress Enter to look for it in the room.";
            hint.text = all.Count == 0 ? "" : query.Length == 0
                ? $"{all.Count} of the last {RoomGrounding.MaxRemembered}, most recently seen first. Pinch one to go back to it."
                : shown.Count > 0 && shown[0].score >= ObjectNameMatch.Suggest ? "Enter goes to the first one." : "Enter looks for it in the room.";
        }

        void Row(RoomGrounding.PastObject past, float width, float top, bool best)
        {
            var row = UiButton.Create("", content, new Vector2(width, RowHeight), 16, () => { Close(); Grounding.GoTo(past); }, 16);
            row.name = "Object " + past.Name;
            Place((RectTransform)row.transform, 0, top, width, RowHeight);
            row.Interactable = true;
            if (best) row.RestColour = Color.Lerp(UiStyle.Fill, UiStyle.Select, .25f);
            var dot = SpatialUi.Rect("Dot", row.transform, new Vector2(0, 1), new Vector2(0, 1));
            Place(dot, 18, RowHeight / 2 - 7, 14, 14);
            RoundedRectGraphic.Add(dot.gameObject, past.Focused ? UiStyle.Select : new Color(1, 1, 1, .35f), 0, 999);
            const float delete = 52;
            var name = SpatialUi.Label("Name", row.transform, Capitalise(past.Name), 21, UiStyle.Ink, TextAlignmentOptions.TopLeft, title: true);
            name.textWrappingMode = TextWrappingModes.NoWrap;
            Place(name.rectTransform, 46, 12, width - 64 - delete, 28);
            var meta = SpatialUi.Label("Meta", row.transform, Meta(past), 15, UiStyle.InkMuted, TextAlignmentOptions.TopLeft);
            Place(meta.rectTransform, 46, 44, width - 64 - delete, 22);
            // Delete: its own button on top of the row, so its pinch does not also go back to the object.
            var remove = UiButton.Create("×", row.transform, new Vector2(delete, delete), 26, () => { Grounding.Forget(past); listedFor = null; Build(); }, 14);
            Place((RectTransform)remove.transform, width - delete - 13, (RowHeight - delete) / 2, delete, delete);
            remove.RestColour = new Color(1, 1, 1, .06f);
            remove.HoverColour = new Color(UiStyle.Record.r, UiStyle.Record.g, UiStyle.Record.b, .55f);
            remove.Interactable = true;
            remove.name = "Delete " + past.Name;
            rows.Add((past, meta));
        }

        static string Meta(RoomGrounding.PastObject past)
        {
            string when = RoomGrounding.When(past.InView, past.SeenAt);
            var head = Camera.main;
            string far = head != null ? $"  ·  {Vector3.Distance(head.transform.position, past.At):0.0} m away" : "";
            return when + far + (past.Focused ? "  ·  focused" : "");
        }

        static string Capitalise(string text) => string.IsNullOrEmpty(text) ? "" : char.ToUpper(text[0]) + text.Substring(1);

        protected override void OnDestroy()
        {
            if (keyboard != null) keyboard.Close();
            base.OnDestroy();
        }
    }
}
