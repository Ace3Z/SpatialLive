using System;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;

namespace SpatialLive.Capture
{
    // Things that follow the head closely, so they are always in the same place in the view:
    //   status tag  top left: the red dot, SpatialLive and what the app is doing (Ready, Listening, Finding…),
    //               with a MOCK chip when the answers are the bundled example. Status only: pinching it does nothing
    //               (the menu is on the left palm, PalmMenu).
    //   hint line   low in the view, on a glass pill: what to do next, or for a few seconds a short message. The
    //               standing tip (how to pinch and ask, SetHint's tip) shows for TipSeconds at start and fades; it
    //               comes back only after IdleSeconds without anything else shown. Other hints (status, drawing
    //               steps) stay while they apply.
    //   last answer under the hint line, sized as if at AnswerDistance (nearer than the tag's Distance), so it reads
    //               larger: the last question and its answer, until the next (SetLastAnswer).
    //               Pinching it opens Chat (LastAnswerPinched), where the whole thread is.
    // And once, at start, a big centred line (Announce) saying how to open the menu, after the opening (IntroSequence),
    // which hides the tag and the hint line (TagReveal, HintReveal) until its red dot lands where the tag's dot is.
    // Asking is only point-and-pinch or hold-to-speak for now, so there is no mode picker.
    // All of it is drawn Near the eyes, scaled to the angular size and place it would have at Distance (the tag) or
    // AnswerDistance (the hint line and last answer). The headset cannot hide it behind real things, so it sits nearer
    // than almost anything but the hands, which keeps it from looking behind a desk or an object in the hand.
    public sealed class HeadUpDisplay : MonoBehaviour
    {
        const float Distance = 1.0f, FollowSpeed = 9f, Below = .40f; // metres below the line of sight at 1 m (~22°)
        // The tag's top left corner: left of and above the line of sight at 1 m (about 14° left, 11° up). It grows to
        // the right to fit what it says, wraps onto a second line past StateMaxWidth, and past two lines ends with
        // "…", so nothing it is given can spill out of it.
        // TagScale: a little larger than the other text, to read at a glance.
        const float TagLeft = .25f, TagUp = .193f, TagScale = 1.2f;
        const float AnswerGap = .08f, AnswerDistance = .8f;
        // Where everything is drawn (m), and the tip's timing.
        const float Near = .45f, TipSeconds = 20, IdleSeconds = 180, HintFadeSeconds = .6f;
        // A message stays at least this long, longer when it is long (about 12 characters a second to read).
        const float MessageSeconds = 6, ReadCharsPerSecond = 12;
        const float TagHeight = 46, TagHeightTwoLines = 70, StateLeft = 152, StateMaxWidth = 260, PadRight = 18,
            MockWidth = 54, MockGap = 10;

        public event Action LastAnswerPinched;

        // 0..1, set by IntroSequence: the tag grows out of its dot to the right (0 hidden, 1 full width), the hint
        // line fades in. Both 1 when there is no opening.
        public float TagReveal = 1, HintReveal = 1;
        // Where the tag's red dot is now, and its size in metres (the opening's dot flies here).
        public Vector3 TagDotPosition => dot.rectTransform.position;
        public Quaternion TagRotation => statusTag.transform.rotation;
        public float TagDotSize => 12 * statusTag.transform.lossyScale.x;
        CanvasGroup tagGroup, hintGroup;
        float tagWidth = TagHeight, tagHeight = TagHeight;

        Canvas canvas, banner, statusTag, lastCanvas;
        TextMeshProUGUI line, bannerText, tagState, lastText;
        RoundedRectGraphic lastBackground;
        string lastAnswer = "";
        RectTransform mockChip;
        DotGraphic dot;
        string hint = "", message, tagText, shownText;
        bool hintIsTip;
        float visibleUntil = float.PositiveInfinity, lastActivity = float.NegativeInfinity, tipShownAt = -1, hintAlpha = 1;
        RectTransform hintPill;
        bool tagMock;
        float messageUntil, bannerUntil = -1, bannerFrom;
        bool placed, live;

        void Awake()
        {
            canvas = SpatialUi.WorldCanvas("SpatialLive hint", new Vector2(760, 60), interactive: false);
            line = Text("Hint", canvas.transform, UiStyle.MinFontSize(Distance) + 1, UiStyle.Ink);
            line.outlineWidth = 0;  // on glass, no edge needed
            Place(line.rectTransform, 30, 44);
            // The glass pill behind it, sized to the text (ShowHint), as the tag and the last answer have.
            hintPill = SpatialUi.Glass("Background", canvas.transform, new Vector2(.5f, 1), new Vector2(.5f, 1), 22).rectTransform;
            hintPill.pivot = new Vector2(.5f, 1);
            hintPill.anchoredPosition = new Vector2(0, 2);
            hintPill.SetAsFirstSibling();
            hintGroup = canvas.gameObject.AddComponent<CanvasGroup>();

            banner = SpatialUi.WorldCanvas("SpatialLive start line", new Vector2(900, 120), interactive: false);
            bannerText = Text("Text", banner.transform, 44, UiStyle.Ink, title: true);
            bannerText.textWrappingMode = TextWrappingModes.Normal;
            banner.gameObject.SetActive(false);

            BuildTag();
            BuildLastAnswer();
            statusTag.transform.localScale *= TagScale;
            // Drawn at Near, and smaller by as much, so each looks as big as at its own distance.
            statusTag.transform.localScale *= Near / Distance;
            canvas.transform.localScale *= Near / AnswerDistance;
            lastCanvas.transform.localScale *= Near / AnswerDistance;
        }

        // Under the hint line: the last answer, faint, on faint glass, until the next one.
        void BuildLastAnswer()
        {
            lastCanvas = SpatialUi.WorldCanvas("SpatialLive last answer", new Vector2(820, 2 * AnswerLine + 12), interactive: true);
            lastBackground = SpatialUi.Glass("Background", lastCanvas.transform, new Vector2(.5f, .5f), new Vector2(.5f, .5f), 999,
                new Color(UiStyle.Glass.r, UiStyle.Glass.g, UiStyle.Glass.b, UiStyle.Glass.a * .45f));
            lastBackground.raycastTarget = true;
            lastBackground.gameObject.AddComponent<PinchTarget>().Pinched = () => { SpatialUi.Click(); LastAnswerPinched?.Invoke(); };
            lastText = SpatialUi.Label("Text", lastCanvas.transform, "", UiStyle.MinFontSize(Distance), new Color(1, 1, 1, .9f), TextAlignmentOptions.Left);
            lastText.textWrappingMode = TextWrappingModes.NoWrap;
            lastText.lineSpacing = 8;
            // Centred on the glass and sized to the text each time (ShowLastAnswer): a label stretched over the whole
            // canvas put left-aligned lines at the canvas's far left, off the glass.
            lastText.rectTransform.anchorMin = lastText.rectTransform.anchorMax = new Vector2(.5f, .5f);
            lastText.overflowMode = TextOverflowModes.Ellipsis;
            lastText.richText = true;
            lastCanvas.gameObject.SetActive(false);
        }

        // The last question and its answer, one under the other, each led by its letter:
        //   Q  give me the red chair
        //   A  Here's the red chair.
        const float AnswerLine = 34;
        public void SetLastAnswer(string question, string answer)
        {
            if (string.IsNullOrEmpty(answer)) return;
            string q = (question ?? "").Trim();
            const string letter = "<color=#5AC8FA><b>{0}</b></color>  ";
            lastAnswer = (q.Length > 0 ? string.Format(letter, "Q") + $"<color=#FFFFFFB0>{q}</color>\n" : "") + string.Format(letter, "A") + answer.Trim();
            lastText.text = lastAnswer;
        }

        void ShowLastAnswer()
        {
            // Not while a message is up (it usually is this answer), nor before the first answer.
            bool shown = lastAnswer.Length > 0 && message == null && HintReveal >= 1;
            if (lastCanvas.gameObject.activeSelf != shown) lastCanvas.gameObject.SetActive(shown);
            if (!shown) return;
            float width = Mathf.Min(lastText.preferredWidth, 820 - 40);
            int lines = lastAnswer.Contains("\n") ? 2 : 1;
            lastBackground.rectTransform.sizeDelta = new Vector2(width + 36, lines * AnswerLine + 8);
            lastText.rectTransform.sizeDelta = new Vector2(width, lines * AnswerLine);
        }

        // Red dot · SpatialLive · state, on a glass pill; the MOCK chip at the right end.
        void BuildTag()
        {
            statusTag = SpatialUi.WorldCanvas("SpatialLive status", new Vector2(StateLeft + PadRight, TagHeight), interactive: true);
            ((RectTransform)statusTag.transform).pivot = new Vector2(0, 1); // grows right and down from its corner
            tagGroup = statusTag.gameObject.AddComponent<CanvasGroup>();
            statusTag.gameObject.AddComponent<UnityEngine.UI.RectMask2D>(); // the text appears as the pill grows
            var background = SpatialUi.Glass("Background", statusTag.transform, Vector2.zero, Vector2.one, TagHeight / 2);
            background.raycastTarget = true; // a pinch on the tag lands on it and does nothing, instead of marking the room

            var dotRect = SpatialUi.Rect("Live dot", statusTag.transform, new Vector2(0, .5f), new Vector2(0, .5f));
            dotRect.sizeDelta = new Vector2(12, 12);
            dotRect.anchoredPosition = new Vector2(22, 0);
            dot = DotGraphic.Add(dotRect.gameObject, UiStyle.Record);

            var name = SpatialUi.Label("Name", statusTag.transform, "SpatialLive", 20, UiStyle.Ink, TextAlignmentOptions.MidlineLeft, title: true);
            Row(name.rectTransform, 36, 116);
            tagState = SpatialUi.Label("State", statusTag.transform, "", UiStyle.MinFontSize(Distance), UiStyle.InkMuted, TextAlignmentOptions.MidlineLeft);
            tagState.overflowMode = TextOverflowModes.Ellipsis;
            tagState.maxVisibleLines = 2;
            Row(tagState.rectTransform, StateLeft, 0);

            mockChip = SpatialUi.Rect("Mock", statusTag.transform, new Vector2(1, .5f), new Vector2(1, .5f));
            mockChip.pivot = new Vector2(1, .5f);
            mockChip.sizeDelta = new Vector2(54, 24);
            mockChip.anchoredPosition = new Vector2(-12, 0);
            RoundedRectGraphic.Add(mockChip.gameObject, UiStyle.Attention);
            SpatialUi.Label("Text", mockChip, "MOCK", 13, UiStyle.InkOnLight, TextAlignmentOptions.Center);
            mockChip.gameObject.SetActive(false);
        }

        static void Row(RectTransform rect, float left, float width)
        {
            rect.anchorMin = rect.anchorMax = new Vector2(0, .5f);
            rect.pivot = new Vector2(0, .5f);
            rect.anchoredPosition = new Vector2(left, 0);
            rect.sizeDelta = new Vector2(width, TagHeight);
        }

        // White text with a soft dark edge, so it reads on a bright room without a panel behind it.
        static TextMeshProUGUI Text(string name, Transform parent, float size, Color colour, bool title = false)
        {
            var text = SpatialUi.Label(name, parent, "", size, colour, TextAlignmentOptions.Center, title);
            text.textWrappingMode = TextWrappingModes.NoWrap;
            text.overflowMode = TextOverflowModes.Overflow;
            // The fonts' SDF margin is 10% of the glyph size; a wider outline draws blocks around the letters.
            text.outlineWidth = .08f;
            text.outlineColor = new Color32(0, 0, 0, 170);
            return text;
        }

        static void Place(RectTransform rect, float y, float height)
        {
            rect.anchorMin = new Vector2(0, 1);
            rect.anchorMax = new Vector2(1, 1);
            rect.pivot = new Vector2(.5f, 1);
            rect.anchoredPosition = new Vector2(0, -y + 30);
            rect.sizeDelta = new Vector2(0, height);
        }

        void OnDestroy()
        {
            if (canvas != null) Destroy(canvas.gameObject);
            if (banner != null) Destroy(banner.gameObject);
            if (statusTag != null) Destroy(statusTag.gameObject);
            if (lastCanvas != null) Destroy(lastCanvas.gameObject);
        }

        // tip: the standing how-to (it fades, ShowHint); anything else is status and stays while it applies.
        public void SetHint(string text, bool tip = false) { hint = text ?? ""; hintIsTip = tip; }

        // What the tag says; live pulses the red dot (listening, counting down).
        public void SetStatus(string state, bool isLive, bool mock)
        {
            live = isLive;
            state ??= "";
            if (state == tagText && mock == tagMock) return;
            tagText = state;
            tagMock = mock;
            tagState.text = state;
            mockChip.gameObject.SetActive(mock);

            // One line if it fits in StateMaxWidth, else two lines of that width.
            tagState.textWrappingMode = TextWrappingModes.NoWrap;
            float width = tagState.GetPreferredValues(state).x;
            bool twoLines = width > StateMaxWidth;
            width = Mathf.Min(Mathf.Ceil(width) + 2, StateMaxWidth);
            tagState.textWrappingMode = twoLines ? TextWrappingModes.Normal : TextWrappingModes.NoWrap;
            float height = twoLines ? TagHeightTwoLines : TagHeight;
            tagState.rectTransform.sizeDelta = new Vector2(width, height - 10);
            tagWidth = StateLeft + width + PadRight + (mock ? MockWidth + MockGap : 0);
            tagHeight = height;
            SizeTag();
        }

        // While revealing, a circle around the dot that stretches right to the full pill.
        void SizeTag()
        {
            float grow = Mathf.SmoothStep(0, 1, TagReveal);
            float width = Mathf.Lerp(TagHeight, tagWidth, grow);
            ((RectTransform)statusTag.transform).sizeDelta = new Vector2(width, Mathf.Lerp(TagHeight, tagHeight, grow));
        }

        // A message for a few seconds instead of the hint.
        public void Flash(string text, float seconds = 3f)
        {
            message = text;
            // Waits ("Looking for …", 60 s) keep theirs; short ones get time to be read.
            seconds = Mathf.Max(seconds, MessageSeconds, (text ?? "").Length / ReadCharsPerSecond);
            messageUntil = Time.unscaledTime + seconds;
        }

        // A big line in the middle of the view, for a few seconds or until Dismiss.
        public void Announce(string text, float seconds)
        {
            bannerText.text = text;
            bannerFrom = Time.unscaledTime;
            bannerUntil = bannerFrom + seconds;
            var pose = SpatialUi.InFront(1.2f, 0);
            banner.transform.SetPositionAndRotation(pose.position, pose.rotation);
            banner.gameObject.SetActive(true);
        }

        public void Dismiss() { if (bannerUntil > Time.unscaledTime) bannerUntil = Time.unscaledTime + .3f; }

        void LateUpdate()
        {
            if (banner == null || line == null) return; // scripts reloaded during Play
            if (message != null && Time.unscaledTime > messageUntil) message = null;
            ShowHint();
            if (banner.gameObject.activeSelf)
            {
                float t = Time.unscaledTime;
                bannerText.alpha = Mathf.Clamp01((t - bannerFrom) / .4f) * Mathf.Clamp01((bannerUntil - t) / .3f);
                if (t > bannerUntil) banner.gameObject.SetActive(false);
            }
            var c = UiStyle.Record;
            c.a = live ? .55f + .45f * Mathf.Abs(Mathf.Sin(Time.unscaledTime * 4)) : 1;
            dot.color = c;
            tagGroup.alpha = TagReveal > 0 ? 1 : 0;
            tagGroup.blocksRaycasts = TagReveal >= 1;
            hintGroup.alpha = HintReveal * hintAlpha;
            SizeTag();
            ShowLastAnswer();

            var head = Camera.main;
            if (head == null) return;
            float lerp = placed ? 1 - Mathf.Exp(-FollowSpeed * Time.deltaTime) : 1;
            placed = true;
            // All at Near, at the angles they would have at Distance; the hint line and last answer are larger (sized
            // for AnswerDistance).
            Follow(canvas.transform, head.transform, 0, -Below * Near / Distance, lerp, Near);
            Follow(statusTag.transform, head.transform, -TagLeft * Near / Distance, TagUp * Near / Distance, lerp, Near);
            if (lastCanvas.gameObject.activeSelf) Follow(lastCanvas.transform, head.transform, 0, (-Below - AnswerGap) * Near / Distance, lerp, Near);
        }

        // The hint line: a message while it lasts, else the hint. Status hints and messages show while they apply; the
        // standing tip shows for TipSeconds at start, or after IdleSeconds with nothing else shown, then fades.
        void ShowHint()
        {
            float now = Time.unscaledTime;
            string current = message ?? hint;
            bool tip = message == null && hintIsTip;
            if (current != shownText)
            {
                shownText = current;
                line.text = current;
                float width = string.IsNullOrEmpty(current) ? 0 : line.GetPreferredValues(current).x;
                hintPill.sizeDelta = new Vector2(width + 44, 48);
                hintPill.gameObject.SetActive(width > 0);
                if (!tip) { lastActivity = now; visibleUntil = float.PositiveInfinity; }
                else if (tipShownAt < 0 || now - lastActivity > IdleSeconds) { tipShownAt = now; visibleUntil = now + TipSeconds; }
                else visibleUntil = now;  // the user knows it: it stays faded
            }
            // Idle long enough: the tip once more.
            if (tip && now > visibleUntil && now - lastActivity > IdleSeconds && now - tipShownAt > IdleSeconds)
            {
                tipShownAt = now;
                visibleUntil = now + TipSeconds;
            }
            hintAlpha = Mathf.MoveTowards(hintAlpha, now < visibleUntil ? 1 : 0, Time.unscaledDeltaTime / HintFadeSeconds);
        }

        // Does the ray pass over the tag or the last answer, or within margin (metres) of them?
        public bool NearHud(Ray ray, float margin) =>
            SpatialUi.Over((RectTransform)statusTag.transform, ray, margin)
            || lastCanvas.gameObject.activeSelf && SpatialUi.Over((RectTransform)lastCanvas.transform, ray, margin);

        // A point fixed in the head's frame (right, up, at Distance ahead), reached with a little smoothing.
        static void Follow(Transform target, Transform head, float right, float up, float lerp, float ahead = Distance)
        {
            var goal = head.position + head.forward * ahead + head.right * right + head.up * up;
            var facing = Quaternion.LookRotation(goal - head.position, head.up);
            target.SetPositionAndRotation(Vector3.Lerp(target.position, goal, lerp), Quaternion.Slerp(target.rotation, facing, lerp));
        }

        // A pinch on a plain graphic.
        sealed class PinchTarget : MonoBehaviour, IPointerClickHandler
        {
            public Action Pinched;
            public void OnPointerClick(PointerEventData eventData) => Pinched?.Invoke();
        }
    }
}
