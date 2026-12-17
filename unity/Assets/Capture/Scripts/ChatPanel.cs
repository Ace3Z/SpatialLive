using System.Text;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;

namespace SpatialLive.Capture
{
    // Chat, opened from the menu in the menu's place: every question asked this session and its answer, newest at
    // the bottom, as many as fit. A question whose "it" was replaced shows the question as sent ("Asked as …"), and
    // an answer that marked an object names it in the selection colour. Questions are typed in the field at the
    // bottom (our keyboard opens near the hands when it is touched or pinched) or asked by holding the pinch; the field's
    // placeholder says what "it" means right now.
    public sealed class ChatPanel : SidePanel
    {
        const float Width = 560, Height = 640, Pad = 26, Top = 78, Footer = 64, AskWidth = 104;
        const string Muted = "#9AA4B0", Select = "#5AC8FA";

        public RoomGrounding Grounding;
        TextMeshProUGUI thread, placeholder;
        TMP_InputField field;
        VirtualKeyboard keyboard;

        void Awake()
        {
            BuildFrame("SpatialLive chat", new Vector2(Width, Height), "Ask");
            thread = SpatialUi.Label("Thread", canvas.transform, "", 19, UiStyle.Ink, TextAlignmentOptions.BottomLeft);
            thread.lineSpacing = 6;
            thread.richText = true;
            // Object names in the thread are links: pinching one goes back to that object (as Past objects does).
            thread.raycastTarget = true;
            var links = thread.gameObject.AddComponent<TextLinks>();
            links.Text = thread;
            links.Clicked = id =>
            {
                if (Grounding == null || !int.TryParse(id, out int index) || index < 0 || index >= Grounding.Thread.Count) return;
                Close();
                Grounding.GoTo(Grounding.Thread[index]);
            };
            thread.overflowMode = TextOverflowModes.Truncate;
            Place(thread.rectTransform, Pad, Top, Width - Pad * 2, ThreadHeight);
            BuildField();
        }

        static float ThreadHeight => Height - Top - Footer - Pad - 14;

        void BuildField()
        {
            const float font = 19;
            var box = SpatialUi.Rect("Field", canvas.transform, new Vector2(0, 1), new Vector2(0, 1));
            Place(box, Pad, Height - Pad - Footer, Width - Pad * 2 - AskWidth - 10, Footer);
            var background = RoundedRectGraphic.Add(box.gameObject, new Color(1, 1, 1, .10f), 1.2f, 16);
            background.raycastTarget = true;
            var viewport = SpatialUi.Rect("Viewport", box, Vector2.zero, Vector2.one, new Vector2(16, 4), new Vector2(-16, -4));
            viewport.gameObject.AddComponent<RectMask2D>();
            var text = SpatialUi.Label("Text", viewport, "", font, UiStyle.Ink, TextAlignmentOptions.MidlineLeft);
            text.textWrappingMode = TextWrappingModes.NoWrap;
            placeholder = SpatialUi.Label("Placeholder", viewport, "", font - 2, UiStyle.InkMuted, TextAlignmentOptions.MidlineLeft);
            placeholder.textWrappingMode = TextWrappingModes.NoWrap;
            placeholder.overflowMode = TextOverflowModes.Ellipsis;
            field = box.gameObject.AddComponent<TMP_InputField>();
            field.textViewport = viewport;
            field.textComponent = text;
            field.placeholder = placeholder;
            field.fontAsset = UiStyle.BodyFont;
            field.pointSize = font;
            field.lineType = TMP_InputField.LineType.SingleLine;
            field.targetGraphic = background;
            field.onSubmit.AddListener(_ => Submit());
            // Our keyboard opens in reach of the hands when the field is touched or pinched (the Android one never
            // shows). It comes back in front by itself when the user turns away, and on the next touch of the field
            // (the field is deselected by Hide, Ask and ray presses on keys). It echoes the text, since this panel may
            // be far away.
            field.shouldHideSoftKeyboard = true;
            field.onSelect.AddListener(_ => keyboard.Open());
            field.onValueChanged.AddListener(_ => EchoField());
            keyboard = gameObject.AddComponent<VirtualKeyboard>();
            keyboard.Build();
            keyboard.Typed += letters => { field.text += letters; field.caretPosition = field.text.Length; };
            keyboard.Backspace += () => { if (field.text.Length > 0) field.text = field.text.Substring(0, field.text.Length - 1); };
            keyboard.Enter += Submit;
            keyboard.Hide += () => { keyboard.Close(); Deselect(); };
            var ask = UiButton.Create("Ask", canvas.transform, new Vector2(AskWidth, Footer), font, Submit, 16);
            Place((RectTransform)ask.transform, Width - Pad - AskWidth, Height - Pad - Footer, AskWidth, Footer);
            ask.RestColour = UiStyle.Select;
            ask.HoverColour = Color.Lerp(UiStyle.Select, Color.white, .25f);
            ask.TextColour = UiStyle.InkOnLight;
            ask.Interactable = true;
        }

        void Submit()
        {
            string words = field.text.Trim();
            if (words.Length == 0 || Grounding == null) return;
            if (Grounding.Waiting) return; // the HUD says "still looking"; keep the text
            field.text = "";
            keyboard.Close(); // asked: the keyboard goes until the field is touched again
            Deselect();
            Grounding.Ask(words, null);
        }

        // A field that stays selected gets no new onSelect, so the next touch would not bring the keyboard back.
        void Deselect()
        {
            if (field != null && EventSystem.current != null && EventSystem.current.currentSelectedGameObject == field.gameObject)
                EventSystem.current.SetSelectedGameObject(null);
        }

        void Start() { if (Grounding != null) Grounding.ThreadChanged += Refresh; }

        protected override void OnDestroy()
        {
            if (Grounding != null) Grounding.ThreadChanged -= Refresh;
            base.OnDestroy();
        }

        public override void Open()
        {
            base.Open();
            keyboard.Close();
            Refresh();
        }

        public override void Close()
        {
            if (keyboard != null) keyboard.Close();
            Deselect();
            base.Close();
        }

        void EchoField() => keyboard.Echo(field.text, placeholder.text);

        void Update()
        {
            // "it" changes when objects are found or cleared, without a new line in the thread.
            if (IsOpen) RefreshAbout();
        }

        void Refresh()
        {
            if (!IsOpen || Grounding == null) return;
            var lines = Grounding.Thread;
            if (lines.Count == 0)
            {
                thread.alignment = TextAlignmentOptions.Center;
                thread.text = $"<color={Muted}>Nothing asked yet.\nType below, or hold the pinch and speak.\n“where's the kettle?”, “what's on the desk?”</color>";
                RefreshAbout();
                return;
            }
            thread.alignment = TextAlignmentOptions.BottomLeft;
            // Newest last; drop the oldest until the rest fits.
            string text = "";
            for (int i = lines.Count - 1; i >= 0; i--)
            {
                string candidate = Entry(lines[i], i) + (text.Length > 0 ? "\n\n" + text : "");
                if (text.Length > 0 && thread.GetPreferredValues(candidate, Width - Pad * 2, 0).y > ThreadHeight) break;
                text = candidate;
            }
            thread.text = text;
            RefreshAbout();
        }

        void RefreshAbout()
        {
            string it = Grounding != null ? Grounding.About : "";
            string want = string.IsNullOrEmpty(it) ? "Ask about the room…" : $"Ask about the room… (“it” = {The(it)})";
            if (placeholder.text == want) return;
            placeholder.text = want;
            EchoField();
        }

        static string Entry(RoomGrounding.Line line, int index)
        {
            var b = new StringBuilder();
            b.Append("<align=right>").Append(Plain(line.Question.Trim())).Append("</align>\n");
            if (line.Pending) { b.Append($"<color={Muted}>…</color>"); return b.ToString(); }
            b.Append(Plain(line.Answer));
            if (!string.IsNullOrEmpty(line.Found))
                b.Append($"  <link=\"{index}\"><color={Select}><u>{Plain(Capitalise(line.Found))}</u> ›</color></link>");
            if (!string.IsNullOrEmpty(line.Asked))
                b.Append($"\n<size=75%><color={Muted}>Asked as “{Plain(line.Asked.Trim())}”</color></size>");
            return b.ToString();
        }

        // Spoken text is shown as typed, never read as TMP tags.
        static string Plain(string text) => "<noparse>" + (text ?? "").Replace("</noparse>", "") + "</noparse>";
        static string Capitalise(string s) => string.IsNullOrEmpty(s) ? s : char.ToUpperInvariant(s[0]) + s.Substring(1);
        static string The(string noun)
        {
            if ((noun + " ").StartsWith("my ", System.StringComparison.OrdinalIgnoreCase)) return "your " + noun.Substring(2).TrimStart();
            foreach (var lead in new[] { "the ", "a ", "an ", "my ", "your ", "our ", "his ", "her ", "their ", "this ", "that " })
                if ((noun + " ").StartsWith(lead, System.StringComparison.OrdinalIgnoreCase)) return noun;
            return "the " + noun;
        }
    }
}
