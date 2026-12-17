using System;
using TMPro;
using UnityEngine;

namespace SpatialLive.Capture
{
    // Our own keyboard for typed questions: the Android keyboard never shows in an immersive OpenXR app ("Timeout
    // while waiting for keyboard to become visible") and Meta's system keyboard needs their SDK. Keys are UiButtons,
    // so a fingertip (FingerTouch), a hand ray pinch and the editor mouse all type. Lower case only: the model does not
    // care about case.
    // It has its own canvas where hands type, not under the panel that opened it: close, below the eyes, leaning back
    // like a propped-up laptop keyboard, in the direction the user faces. It stays put while typing and comes back in
    // front only when the user has turned or walked away from it. A line on top echoes the text being typed, because
    // the field itself may be far away.
    public sealed class VirtualKeyboard : MonoBehaviour
    {
        const float Key = 48, Gap = 6, Pad = 14, EchoHeight = 40;
        static readonly string[] Rows = { "qwertyuiop", "asdfghjkl'", "zxcvbnm,.?" };

        // Comfort: within easy reach of the hands. Ahead and Drop are from the eyes, along the facing direction
        // and straight down; Lean is how far the keyboard leans back from upright (90 = flat on a table).
        public const float Ahead = .38f, Drop = .28f, Lean = 52;
        const float TurnedAway = 45, TooFar = .70f, TooNear = .15f, AwaySeconds = .6f;

        public event Action<string> Typed;
        public event Action Backspace, Enter, Hide;
        Canvas canvas;
        TextMeshProUGUI echo;
        string text = "", hint = "";
        float awayFor;

        public static float Width => Pad * 2 + Rows[0].Length * Key + (Rows[0].Length - 1) * Gap;
        public static float Height => Pad * 2 + EchoHeight + Gap + 4 * Key + 3 * Gap;
        public bool IsOpen => canvas != null && canvas.gameObject.activeSelf;

        // Does the ray pass over the keyboard, or within margin (metres) of it?
        public bool Near(Ray ray, float margin) => IsOpen && SpatialUi.Over((RectTransform)canvas.transform, ray, margin);

        public void Build()
        {
            canvas = SpatialUi.WorldCanvas("SpatialLive keyboard", new Vector2(Width, Height), interactive: true);
            var frame = (RectTransform)canvas.transform;
            // Pinches on the gaps stay on the keyboard instead of reaching the room.
            SpatialUi.Glass("Background", frame, Vector2.zero, Vector2.one, 22).raycastTarget = true;

            var line = SpatialUi.Rect("Echo", frame, new Vector2(0, 1), new Vector2(0, 1));
            Place(line, Pad, Pad, Width - Pad * 2, EchoHeight);
            RoundedRectGraphic.Add(line.gameObject, new Color(1, 1, 1, .06f), 1.2f, 12);
            echo = SpatialUi.Label("Text", line, "", 20, UiStyle.Ink, TextAlignmentOptions.MidlineLeft);
            echo.textWrappingMode = TextWrappingModes.NoWrap;
            echo.overflowMode = TextOverflowModes.Truncate;
            echo.rectTransform.offsetMin = new Vector2(14, 0);
            echo.rectTransform.offsetMax = new Vector2(-14, 0);

            float top = Pad + EchoHeight + Gap;
            for (int row = 0; row < Rows.Length; row++)
            {
                string keys = Rows[row];
                for (int i = 0; i < keys.Length; i++)
                {
                    string letter = keys[i].ToString();
                    AddKey(frame, letter, Pad + i * (Key + Gap), top + row * (Key + Gap), Key, () => Typed?.Invoke(letter));
                }
            }
            float y = top + 3 * (Key + Gap), hide = 90, back = 90, enter = 110;
            float space = Width - Pad * 2 - hide - back - enter - Gap * 3;
            AddKey(frame, "Hide", Pad, y, hide, () => Hide?.Invoke(), 16);
            AddKey(frame, "space", Pad + hide + Gap, y, space, () => Typed?.Invoke(" "), 16);
            AddKey(frame, "Delete", Pad + hide + space + Gap * 2, y, back, () => Backspace?.Invoke(), 16);
            var ask = AddKey(frame, "Ask", Pad + hide + space + back + Gap * 3, y, enter, () => Enter?.Invoke(), 18);
            ask.RestColour = UiStyle.Select;
            ask.HoverColour = Color.Lerp(UiStyle.Select, Color.white, .25f);
            ask.TextColour = UiStyle.InkOnLight;
            ask.Interactable = true;
            canvas.gameObject.SetActive(false);
        }

        // Opens it (or brings it back) in reach, in front of where the user faces now.
        public void Open()
        {
            if (canvas == null) return;
            var pose = InReach();
            canvas.transform.SetPositionAndRotation(pose.position, pose.rotation);
            canvas.gameObject.SetActive(true);
            awayFor = 0;
            RefreshEcho();
        }

        public void Close() { if (canvas != null) canvas.gameObject.SetActive(false); }

        // What the echo line shows: the field's text with a caret, or the hint when it is empty.
        public void Echo(string fieldText, string emptyHint)
        {
            text = fieldText ?? "";
            hint = emptyHint ?? "";
            RefreshEcho();
        }

        void Update()
        {
            if (!IsOpen) return;
            // World-locked while typing; re-placed only after the user has turned or walked away for a moment.
            awayFor = OutOfReach() ? awayFor + Time.unscaledDeltaTime : 0;
            if (awayFor > AwaySeconds) Open();
            bool caret = Mathf.Repeat(Time.unscaledTime, 1) < .55f;
            if (text.Length > 0 && echo.text.EndsWith("|") != caret) RefreshEcho();
        }

        void RefreshEcho()
        {
            if (echo == null) return;
            if (text.Length == 0)
            {
                echo.color = UiStyle.InkMuted;
                echo.text = hint;
                return;
            }
            echo.color = UiStyle.Ink;
            bool caret = Mathf.Repeat(Time.unscaledTime, 1) < .55f;
            // Keep the end in view: drop letters from the start until it fits.
            float room = echo.rectTransform.rect.width;
            string shown = text;
            while (shown.Length > 1 && echo.GetPreferredValues("…" + shown + "|").x > room) shown = shown.Substring(1);
            if (shown.Length < text.Length) shown = "…" + shown;
            echo.text = shown + (caret ? "|" : "");
        }

        bool OutOfReach()
        {
            var head = Camera.main;
            if (head == null) return false;
            var to = canvas.transform.position - head.transform.position;
            to.y = 0;
            float distance = to.magnitude;
            if (distance > TooFar || distance < TooNear) return true;
            return Vector3.Angle(Facing(head.transform), to) > TurnedAway;
        }

        static Pose InReach()
        {
            var head = Camera.main;
            var eyes = head != null ? head.transform.position : Vector3.zero;
            var forward = head != null ? Facing(head.transform) : Vector3.forward;
            var position = eyes + forward * Ahead + Vector3.down * Drop;
            // A canvas faces along its forward (away from the reader). Leaning back by Lean: its top row tips away
            // from the user and its face turns up toward the eyes (Lean 0: upright, forward = facing; 90: flat, forward
            // = down). FingerTouch presses along this forward too.
            float lean = Lean * Mathf.Deg2Rad;
            var into = forward * Mathf.Cos(lean) + Vector3.down * Mathf.Sin(lean);
            var up = forward * Mathf.Sin(lean) + Vector3.up * Mathf.Cos(lean);
            return new Pose(position, Quaternion.LookRotation(into, up));
        }

        // The direction the user faces, level (yaw only).
        static Vector3 Facing(Transform head)
        {
            var forward = Vector3.ProjectOnPlane(head.forward, Vector3.up);
            if (forward.sqrMagnitude < 1e-4f) forward = Vector3.ProjectOnPlane(head.up, Vector3.up);
            return forward.sqrMagnitude < 1e-6f ? Vector3.forward : forward.normalized;
        }

        UiButton AddKey(RectTransform frame, string label, float left, float top, float width, Action pressed, float font = 21)
        {
            var key = UiButton.Create(label, frame, new Vector2(width, Key), font, pressed, 12);
            Place((RectTransform)key.transform, left, top, width, Key);
            return key;
        }

        static void Place(RectTransform rect, float left, float top, float width, float height)
        {
            rect.anchorMin = rect.anchorMax = new Vector2(0, 1);
            rect.pivot = new Vector2(0, 1);
            rect.anchoredPosition = new Vector2(left, -top);
            rect.sizeDelta = new Vector2(width, height);
        }

        void OnDestroy() { if (canvas != null) Destroy(canvas.gameObject); }
    }
}
