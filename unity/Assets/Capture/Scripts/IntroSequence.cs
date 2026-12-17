using System;
using TMPro;
using UnityEngine;

namespace SpatialLive.Capture
{
    // The opening: about 4.6 s while the camera starts (the mark holds long enough for the name to be read).
    //   0.0  0.9 m ahead, the SpatialLive mark draws itself: three white corner brackets grow from their corners,
    //        the red dot pops in at the top right, "SpatialLive" fades in inside them.
    //   3.2  the brackets slide outward, as if framing the room, and fade with the wordmark.
    //   3.8  the red dot flies to the top left of the view, onto the status tag's dot (eased, 0.6 s).
    //   4.4  the tag's glass pill grows out of the dot to the right; the hint line fades in. Finished.
    // White, not cyan: cyan means "this object", and the white brand brackets are what the cyan ones are learned
    // against. The mark follows the head (smoothed, like the status tag), 0.9 m ahead, so it stays in view however the
    // user looks around while the camera starts. Skip() ends it at once (the menu opening, say).
    public sealed class IntroSequence : MonoBehaviour
    {
        // Closer than the design's 1.2 m, and it follows the head like the status tag (smoothed), so it is always
        // in front while the camera starts.
        const float Distance = 0.9f, FollowSpeed = 9f;
        // The frame is wide enough to hold the wordmark inside it, like the brackets around an object.
        const float BoxWidth = 300, BoxHeight = 130, Arm = 40, Stroke = 6, Edge = 2, DotSize = 18, CanvasSize = 400;
        const float DrawEnd = .5f, DotFrom = .5f, DotEnd = .65f, WordFrom = .5f, WordEnd = .9f,
            OpenFrom = 3.2f, OpenEnd = 3.8f, FlyEnd = 4.4f, RevealEnd = 4.8f, HintEnd = 4.9f;
        // How far the brackets slide out: their corners end about 30° apart at Distance.
        const float Spread = 250;

        public HeadUpDisplay Hud;
        public event Action Finished;

        Canvas mark, flyer;
        RectTransform[] corners;
        RectTransform[] arms;
        CanvasGroup markGroup;
        TextMeshProUGUI word;
        RectTransform flyerDot;
        float started = -1;
        Vector3 flyFrom;
        bool done;

        public bool Playing => started >= 0 && !done;

        public void Play()
        {
            if (Hud == null) { Finish(); return; }
            Build();
            var pose = SpatialUi.InFront(Distance, 0);
            mark.transform.SetPositionAndRotation(pose.position, pose.rotation);
            Hud.TagReveal = 0;
            Hud.HintReveal = 0;
            started = Time.unscaledTime;
            Step(0);
        }

        public void Skip() { if (Playing) Finish(); }

        void Build()
        {
            mark = SpatialUi.WorldCanvas("SpatialLive opening", new Vector2(CanvasSize * 2, CanvasSize), interactive: false);
            markGroup = mark.gameObject.AddComponent<CanvasGroup>();
            // Three corners with brackets (top left, bottom left, bottom right); the dot takes the top right.
            var signs = new[] { new Vector2(-1, 1), new Vector2(-1, -1), new Vector2(1, -1) };
            corners = new RectTransform[signs.Length];
            arms = new RectTransform[signs.Length * 4];
            for (int i = 0; i < signs.Length; i++)
            {
                var corner = SpatialUi.Rect("Corner", mark.transform, new Vector2(.5f, .5f), new Vector2(.5f, .5f));
                corner.sizeDelta = Vector2.zero;
                corner.localScale = new Vector3(-signs[i].x, -signs[i].y, 1); // arms grow inward from the corner
                corners[i] = corner;
                // Dark edge first, then white: thin white strokes vanish on a bright wall otherwise.
                arms[i * 4 + 0] = Bar(corner, true, new Color(0, 0, 0, .45f), Stroke + Edge * 2);
                arms[i * 4 + 1] = Bar(corner, false, new Color(0, 0, 0, .45f), Stroke + Edge * 2);
                arms[i * 4 + 2] = Bar(corner, true, UiStyle.Ink, Stroke);
                arms[i * 4 + 3] = Bar(corner, false, UiStyle.Ink, Stroke);
            }
            word = SpatialUi.Label("Wordmark", mark.transform, "SpatialLive", 42, UiStyle.Ink, TextAlignmentOptions.Center, title: true);
            word.textWrappingMode = TextWrappingModes.NoWrap;
            // Never wider than the frame, whatever the font's widths.
            word.enableAutoSizing = true;
            word.fontSizeMin = 24;
            word.fontSizeMax = 42;
            word.outlineWidth = .08f;
            word.outlineColor = new Color32(0, 0, 0, 170);
            var wordRect = word.rectTransform;
            wordRect.anchorMin = wordRect.anchorMax = new Vector2(.5f, .5f);
            wordRect.pivot = new Vector2(.5f, .5f);
            wordRect.sizeDelta = new Vector2(BoxWidth - 2 * Stroke, BoxHeight);
            wordRect.anchoredPosition = Vector2.zero;

            // The dot is its own canvas, so it can leave the mark and fly to the tag.
            flyer = SpatialUi.WorldCanvas("SpatialLive opening dot", new Vector2(DotSize, DotSize), interactive: false);
            flyerDot = SpatialUi.Rect("Dot", flyer.transform, Vector2.zero, Vector2.one);
            DotGraphic.Add(flyerDot.gameObject, UiStyle.Record);
        }

        // One arm of a bracket, from the corner along x (horizontal) or y; its length is set in Step.
        static RectTransform Bar(RectTransform corner, bool horizontal, Color colour, float thickness)
        {
            var bar = SpatialUi.Rect(horizontal ? "Across" : "Down", corner, new Vector2(.5f, .5f), new Vector2(.5f, .5f));
            bar.pivot = Vector2.zero;
            bool edge = thickness > Stroke;
            bar.anchoredPosition = edge ? new Vector2(-Edge, -Edge) : Vector2.zero;
            bar.sizeDelta = horizontal ? new Vector2(0, thickness) : new Vector2(thickness, 0);
            RoundedRectGraphic.Add(bar.gameObject, colour, 0, thickness / 2);
            return bar;
        }

        void LateUpdate()
        {
            if (!Playing) return;
            Step(Time.unscaledTime - started);
        }

        void Step(float t)
        {
            FollowHead(t > 0);
            // Brackets: grow, hold, then slide outward and fade.
            float grow = Ease(t / DrawEnd);
            float open = Ease((t - OpenFrom) / (OpenEnd - OpenFrom));
            // Both sides open to the same final half-width, so the frame ends square-ish around the view.
            var half = new Vector2(BoxWidth / 2 + open * (Spread - BoxWidth / 2), BoxHeight / 2 + open * (Spread * .7f - BoxHeight / 2));
            for (int i = 0; i < corners.Length; i++)
            {
                var sign = new Vector2(-corners[i].localScale.x, -corners[i].localScale.y);
                corners[i].anchoredPosition = Vector2.Scale(sign, half);
                for (int k = 0; k < 4; k++)
                {
                    var bar = arms[i * 4 + k];
                    bool horizontal = k % 2 == 0;
                    float length = Arm * grow + (k < 2 ? Edge * 2 : 0);
                    bar.sizeDelta = horizontal ? new Vector2(length, bar.sizeDelta.y) : new Vector2(bar.sizeDelta.x, length);
                }
            }
            markGroup.alpha = 1 - open;
            word.alpha = Ease((t - WordFrom) / (WordEnd - WordFrom)) * (1 - open);

            // The dot: pops in at the mark's top right corner (a small overshoot), waits, then flies to the tag.
            var head = Camera.main;
            float pop = Mathf.Clamp01((t - DotFrom) / (DotEnd - DotFrom));
            float popScale = Ease(pop) * (1 + .15f * Mathf.Sin(pop * Mathf.PI));
            float size = DotSize * UiStyle.MetresPerPixel;
            var home = mark.transform.TransformPoint(new Vector3(BoxWidth / 2, BoxHeight / 2, 0));
            if (t < OpenEnd)
            {
                flyFrom = home;
                Place(home, mark.transform.rotation, popScale);
            }
            else if (t < FlyEnd)
            {
                float fly = Ease((t - OpenEnd) / (FlyEnd - OpenEnd));
                var to = Hud.TagDotPosition;
                var rotation = head != null ? Quaternion.LookRotation(to - head.transform.position, head.transform.up) : Hud.TagRotation;
                float scale = Mathf.Lerp(1, Hud.TagDotSize / size, fly);
                Place(Vector3.Lerp(flyFrom, to, fly), Quaternion.Slerp(mark.transform.rotation, rotation, fly), scale);
            }
            else
            {
                flyer.gameObject.SetActive(false);
                Hud.TagReveal = Ease((t - FlyEnd) / (RevealEnd - FlyEnd));
            }
            Hud.HintReveal = Ease((t - FlyEnd) / (HintEnd - FlyEnd));
            if (t >= Mathf.Max(RevealEnd, HintEnd)) Finish();
        }

        // Straight ahead of the eyes at Distance, reached with the same smoothing as the status tag.
        void FollowHead(bool smooth)
        {
            var head = Camera.main;
            if (head == null) return;
            var goal = head.transform.position + head.transform.forward * Distance;
            var facing = Quaternion.LookRotation(goal - head.transform.position, head.transform.up);
            float lerp = smooth ? 1 - Mathf.Exp(-FollowSpeed * Time.unscaledDeltaTime) : 1;
            mark.transform.SetPositionAndRotation(Vector3.Lerp(mark.transform.position, goal, lerp), Quaternion.Slerp(mark.transform.rotation, facing, lerp));
        }

        void Place(Vector3 position, Quaternion rotation, float scale)
        {
            flyer.transform.SetPositionAndRotation(position, rotation);
            flyerDot.localScale = new Vector3(scale, scale, 1);
        }

        static float Ease(float x) => Mathf.SmoothStep(0, 1, Mathf.Clamp01(x));

        void Finish()
        {
            if (done) return;
            done = true;
            if (Hud != null) { Hud.TagReveal = 1; Hud.HintReveal = 1; }
            Cleanup();
            Finished?.Invoke();
        }

        void Cleanup()
        {
            if (mark != null) Destroy(mark.gameObject);
            if (flyer != null) Destroy(flyer.gameObject);
            mark = flyer = null;
        }

        void OnDestroy() => Cleanup();
    }
}
