using TMPro;
using UnityEngine;

namespace SpatialLive.Capture
{
    // How to use SpatialLive on one page: each gesture on one line, with Replay the tour (GuidedTour, which teaches by
    // doing) and Close. "How to use" in the palm menu opens it. The editor simulation (mouse and keyboard, M for the
    // menu) has its own wording where the gesture differs.
    public sealed class TutorialPanel : SidePanel
    {
        // mm: the page's width, the left column (what) and the gap to the right one (how), the rows' spacing.
        const float Width = 620, Left = 30, NameWidth = 190, ColumnGap = 14, RowGap = 12, Top = 80, ButtonHeight = 52;
        const float Unbounded = 10000; // a height no row reaches, for measuring wrapped text

        public System.Action ReplayTour;

        struct Row { public string Name, Quest, Editor; } // Editor: null when the same as Quest

        static readonly Row[] Rows =
        {
            new Row { Name = "Open the menu", Quest = "Left palm towards you, pinch. Again to close.", Editor = "Press M. Again to close." },
            new Row { Name = "Mark an object", Quest = "Point at it and pinch, quickly.", Editor = "Click it." },
            new Row { Name = "Find or ask", Quest = "Hold the pinch till the ring fills, speak, let go. You can name several objects at once (“the plant and the keyboard”).",
                Editor = "The editor cannot listen: G asks “where's the box?”, H asks “what's next to it?”." },
            new Row { Name = "See the answers", Quest = "Menu › Chat. “It” means the last thing found." },
            // Goes with the Track toggle, like step 5 of GuidedTour.
            new Row { Name = "Follow several", Quest = $"Menu › Track: up to {SpatialLive.Positioning.LiveTracking.MaxObjects}." },
            new Row { Name = "Change the look", Quest = "Menu › Look: Brackets, Halo, Mask, Outline." },
            new Row { Name = "Out of view?", Quest = "Follow the arrow to it." },
            new Row { Name = "Past objects", Quest = "Menu › Past objects. Pinch one to go back to it.", Editor = "Menu › Past objects. Click one to go back to it." },
            new Row { Name = "Remove one", Quest = "Remove on its card. Hold Clear all to remove every one.",
                Editor = "Remove on its card. Hold the mouse on Clear all to remove every one." },
            new Row { Name = "Start the map over", Quest = "Menu › Reset map forgets the room seen so far." },
        };

        void Awake()
        {
            // Built tall, then cut to the rows' height (the glass, the grab bar and the buttons follow).
            BuildFrame("SpatialLive how to use", new Vector2(Width, 1000), "How to use");
            bool simulated = Application.isEditor && QuestSimulation.Enabled;
            float textWidth = Width - Left * 2 - NameWidth - ColumnGap, y = Top;
            foreach (var row in Rows)
            {
                var name = SpatialUi.Label(row.Name, canvas.transform, row.Name, 18, UiStyle.Ink, TextAlignmentOptions.TopLeft, title: true);
                string how = simulated && row.Editor != null ? row.Editor : row.Quest;
                var text = SpatialUi.Label(row.Name + " how", canvas.transform, how, 17, UiStyle.InkMuted, TextAlignmentOptions.TopLeft);
                // Each row as tall as its longer side, so a wrapped line never runs into the next row.
                float height = Mathf.Ceil(Mathf.Max(name.GetPreferredValues(row.Name, NameWidth, Unbounded).y,
                    text.GetPreferredValues(how, textWidth, Unbounded).y));
                Place(name.rectTransform, Left, y, NameWidth, height);
                Place(text.rectTransform, Left + NameWidth + ColumnGap, y, textWidth, height);
                y += height + RowGap;
            }
            y += 10;
            var replay = UiButton.Create("Replay the tour", canvas.transform, new Vector2(220, ButtonHeight), 19, Replay, 16);
            Place((RectTransform)replay.transform, Left - 4, y, 220, ButtonHeight);
            replay.RestColour = UiStyle.Select;
            replay.HoverColour = Color.Lerp(UiStyle.Select, Color.white, .25f);
            replay.TextColour = UiStyle.InkOnLight;
            replay.Interactable = true; // refreshes the new colours
            var close = UiButton.Create("Close", canvas.transform, new Vector2(130, ButtonHeight), 19, Close, 16);
            Place((RectTransform)close.transform, Width - Left + 4 - 130, y, 130, ButtonHeight);
            size = new Vector2(Width, y + ButtonHeight + 26);
            ((RectTransform)canvas.transform).sizeDelta = size;
        }

        void Replay()
        {
            Close();
            ReplayTour?.Invoke();
        }
    }
}
