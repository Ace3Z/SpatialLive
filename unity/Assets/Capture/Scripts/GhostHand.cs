using UnityEngine;
using UnityEngine.UI;

namespace SpatialLive.Capture
{
    // A small looping drawing of the gesture a tour step asks for (GuidedTour), made of the UI's own dots and pills
    // rather than recorded hand motion, so it does not depend on hand tracking or on any asset:
    //   PalmPinch     a palm turns towards you, its thumb and index pinch, and a short menu appears beside it
    //   Pinch         thumb and index pinch quickly; the object above them lights up, as a marked one does
    //   HoldAndSpeak  they pinch and hold: the ring fills, turns green while listening (voice waves), then they let go
    // White fingertips on the card's glass; cyan only for "this object" and green only for listening, as in the room.
    // Coordinates are mm from the centre of its square (1 canvas unit = 1 mm).
    public sealed class GhostHand : MonoBehaviour
    {
        public enum Gesture { None, PalmPinch, Pinch, HoldAndSpeak }

        // One loop of each gesture (s).
        const float PalmLoop = 2.8f, PinchLoop = 2.2f, HoldLoop = 3.8f;
        const float TipSize = 14, FingerWidth = 9, RingSize = 44, ThingSize = 34;
        // PinchSelect's ring colours, so the drawing looks like what the user will see at their fingertip.
        static readonly Color RingTrack = new Color(0.2f, 0.22f, 0.26f, .9f);
        static readonly Color RingFill = new Color(0.92f, 0.96f, 1f);
        static readonly Color Listening = new Color(0.25f, 0.8f, 0.55f);
        static readonly Color Finger = new Color(1, 1, 1, .3f);
        static readonly Color Palm = new Color(1, 1, 1, .2f);

        RectTransform track, fill, thing, palm, thumbFinger, indexFinger, thumb, index;
        RectTransform[] waves, menuRows;
        DotGraphic trackDot, fillDot, thumbDot, indexDot;
        DotGraphic[] waveDots;
        RoundedRectGraphic thingShape, palmShape, thumbShape, indexShape;
        RoundedRectGraphic[] menuShapes;
        Gesture showing;
        float startedAt;

        // Which gesture loops; setting it starts the loop from its beginning.
        public Gesture Showing
        {
            get => showing;
            set
            {
                if (showing == value) return;
                showing = value;
                startedAt = Time.unscaledTime;
                Draw(0);
            }
        }

        // A square of size mm, centred in parent.
        public static GhostHand Create(Transform parent, float size)
        {
            var rect = SpatialUi.Rect("Ghost hand", parent, new Vector2(.5f, .5f), new Vector2(.5f, .5f));
            rect.sizeDelta = new Vector2(size, size);
            var hand = rect.gameObject.AddComponent<GhostHand>();
            hand.Build();
            return hand;
        }

        // Back to front, so the fingertips are drawn over everything.
        void Build()
        {
            track = Part("Ring track", RingSize, RingSize);
            trackDot = DotGraphic.Add(track.gameObject, RingTrack);
            fill = Part("Ring fill", RingSize, RingSize);
            fillDot = DotGraphic.Add(fill.gameObject, RingFill);
            waves = new RectTransform[2];
            waveDots = new DotGraphic[2];
            for (int i = 0; i < waves.Length; i++)
            {
                waves[i] = Part("Voice wave", RingSize, RingSize);
                waveDots[i] = DotGraphic.Add(waves[i].gameObject, Listening);
                waveDots[i].thickness = .08f; // a thin circle, not a disc
            }
            thing = Part("Object", ThingSize, ThingSize);
            thingShape = RoundedRectGraphic.Add(thing.gameObject, Color.clear, 2, 8);
            palm = Part("Palm", 40, 54);
            palmShape = RoundedRectGraphic.Add(palm.gameObject, Palm, 1.5f, 16);
            menuRows = new RectTransform[3];
            menuShapes = new RoundedRectGraphic[3];
            for (int i = 0; i < menuRows.Length; i++)
            {
                menuRows[i] = Part("Menu row", 38, 10);
                menuRows[i].anchoredPosition = new Vector2(30, 20 - i * 15);
                menuShapes[i] = RoundedRectGraphic.Add(menuRows[i].gameObject, UiStyle.Ink, 0, 5);
            }
            thumbFinger = Part("Thumb finger", FingerWidth, 10);
            thumbFinger.pivot = new Vector2(.5f, 0); // grows from its knuckle (Between)
            thumbShape = RoundedRectGraphic.Add(thumbFinger.gameObject, Finger, 0, FingerWidth / 2);
            indexFinger = Part("Index finger", FingerWidth, 10);
            indexFinger.pivot = new Vector2(.5f, 0);
            indexShape = RoundedRectGraphic.Add(indexFinger.gameObject, Finger, 0, FingerWidth / 2);
            thumb = Part("Thumb tip", TipSize, TipSize);
            thumbDot = DotGraphic.Add(thumb.gameObject, UiStyle.Ink);
            index = Part("Index tip", TipSize, TipSize);
            indexDot = DotGraphic.Add(index.gameObject, UiStyle.Ink);
            Draw(0);
        }

        RectTransform Part(string name, float width, float height)
        {
            var rect = SpatialUi.Rect(name, transform, new Vector2(.5f, .5f), new Vector2(.5f, .5f));
            rect.sizeDelta = new Vector2(width, height);
            return rect;
        }

        void Update()
        {
            if (showing != Gesture.None) Draw(Time.unscaledTime - startedAt);
        }

        void Draw(float time)
        {
            if (track == null) return; // not built yet
            bool palmPinch = showing == Gesture.PalmPinch, pinch = showing == Gesture.Pinch, hold = showing == Gesture.HoldAndSpeak;
            Show(track, hold);
            Show(fill, hold);
            foreach (var wave in waves) Show(wave, hold);
            Show(thing, pinch);
            Show(palm, palmPinch);
            foreach (var row in menuRows) Show(row, palmPinch);
            Show(thumbFinger, pinch || hold);
            Show(indexFinger, pinch || hold);
            Show(thumb, showing != Gesture.None);
            Show(index, showing != Gesture.None);
            if (palmPinch) DrawPalmPinch(time % PalmLoop);
            else if (pinch) DrawPinch(time % PinchLoop);
            else if (hold) DrawHold(time % HoldLoop);
        }

        // The palm turns towards you (it widens from edge-on), the fingertips above it pinch, the menu appears.
        void DrawPalmPinch(float t)
        {
            float shown = Ramp(t, 0, .2f) * (1 - Ramp(t, 2.4f, 2.8f));
            float turn = Ramp(t, 0, .6f);
            palm.anchoredPosition = new Vector2(-18, -10);
            palm.localScale = new Vector3(Mathf.Lerp(.15f, 1, turn), 1, 1);
            Tint(palmShape, Palm, shown);
            float closed = Ramp(t, .8f, 1f) - Ramp(t, 1.5f, 1.7f);
            var at = new Vector2(-18, 30);
            Tips(at, at + new Vector2(8, 14), at + new Vector2(-14, -2), closed, shown);
            float menu = Ramp(t, 1f, 1.3f) * (1 - Ramp(t, 2.3f, 2.7f));
            foreach (var row in menuShapes) Tint(row, UiStyle.Ink, menu * .85f);
        }

        // A quick pinch under an object, which lights up cyan as a marked object does.
        void DrawPinch(float t)
        {
            float shown = Ramp(t, 0, .2f) * (1 - Ramp(t, 1.9f, 2.2f));
            thing.anchoredPosition = new Vector2(-20, 24);
            float lit = Ramp(t, .72f, .85f) * (1 - Ramp(t, 1.6f, 1.9f));
            Tint(thingShape, UiStyle.SelectFill, lit);
            thingShape.SetOutline(2, Color.Lerp(new Color(1, 1, 1, .5f), UiStyle.Select, lit));
            float closed = Ramp(t, .6f, .72f) - Ramp(t, .85f, 1f);
            var at = new Vector2(14, -12);
            Hand(at, closed, shown);
        }

        // Pinch and hold: the ring fills, turns green and pulses while listening, with voice waves; then let go.
        void DrawHold(float t)
        {
            float shown = Ramp(t, 0, .2f) * (1 - Ramp(t, 3.4f, 3.8f));
            float ring = 1 - Ramp(t, 3f, 3.4f);
            var centre = new Vector2(-14, 16);
            track.anchoredPosition = fill.anchoredPosition = centre;
            Tint(trackDot, RingTrack, ring);
            bool listening = t > 1.45f && t < 2.9f;
            float filled = Ramp(t, .45f, 1.45f) * ring;
            float pulse = listening ? 1 + .08f * Mathf.Sin((t - 1.45f) * 8) : 1;
            fill.localScale = Vector3.one * Mathf.Max(.001f, filled * pulse);
            Tint(fillDot, listening ? Listening : RingFill, ring);
            for (int i = 0; i < waves.Length; i++)
            {
                waves[i].anchoredPosition = centre;
                float wave = listening ? Mathf.Repeat(t - 1.45f - i * .45f, .9f) / .9f : 0;
                bool started = listening && t - 1.45f >= i * .45f;
                waves[i].localScale = Vector3.one * (1 + wave * .7f);
                Tint(waveDots[i], Listening, started ? (1 - wave) * .8f : 0);
            }
            float closed = Ramp(t, .3f, .45f) - Ramp(t, 2.9f, 3.05f);
            var at = new Vector2(16, -14);
            Hand(at, closed, shown);
        }

        // Thumb and index from their knuckles, below and right of where they pinch (at).
        void Hand(Vector2 at, float closed, float shown)
        {
            var indexOpen = at + new Vector2(2, 18);
            var thumbOpen = at + new Vector2(-16, -6);
            Tips(at, indexOpen, thumbOpen, closed, shown);
            var knuckles = at + new Vector2(22, -32);
            Between(indexFinger, knuckles + new Vector2(2, 0), index.anchoredPosition);
            Between(thumbFinger, knuckles + new Vector2(-6, -4), thumb.anchoredPosition);
            Tint(indexShape, Finger, shown);
            Tint(thumbShape, Finger, shown);
        }

        // closed: 0 open (the tips apart), 1 pinched (together at at).
        void Tips(Vector2 at, Vector2 indexOpen, Vector2 thumbOpen, float closed, float shown)
        {
            index.anchoredPosition = Vector2.Lerp(indexOpen, at + new Vector2(2, 3), closed);
            thumb.anchoredPosition = Vector2.Lerp(thumbOpen, at + new Vector2(-3, -2), closed);
            Tint(indexDot, UiStyle.Ink, shown);
            Tint(thumbDot, UiStyle.Ink, shown);
        }

        // A pill from one point to another (its pivot is at its bottom centre).
        static void Between(RectTransform pill, Vector2 from, Vector2 to)
        {
            var along = to - from;
            pill.anchoredPosition = from;
            pill.sizeDelta = new Vector2(pill.sizeDelta.x, Mathf.Max(1, along.magnitude));
            pill.localRotation = Quaternion.Euler(0, 0, Mathf.Atan2(along.y, along.x) * Mathf.Rad2Deg - 90);
        }

        static void Tint(Graphic graphic, Color colour, float alpha)
        {
            colour.a *= Mathf.Clamp01(alpha);
            graphic.color = colour;
        }

        static void Show(RectTransform rect, bool shown)
        {
            if (rect.gameObject.activeSelf != shown) rect.gameObject.SetActive(shown);
        }

        // 0 before from, 1 after to, eased in between.
        static float Ramp(float t, float from, float to) => Mathf.SmoothStep(0, 1, Mathf.InverseLerp(from, to, t));
    }
}
