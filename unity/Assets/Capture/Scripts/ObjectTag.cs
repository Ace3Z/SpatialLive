using System;
using TMPro;
using UnityEngine;

namespace SpatialLive.Capture
{
    // A found object marked in the room: a rounded frame where it stands. A choice (several were found) also
    // gets a label button above the frame to pick it; a chosen object keeps a cyan frame under its card.
    public sealed class ObjectTag : MonoBehaviour
    {
        public struct Placement
        {
            public Vector3 Centre;      // world, metres
            public Quaternion Rotation; // the frame faces along the capture camera's view
            public Vector2 Size;        // metres
        }

        RoundedRectGraphic frame;
        Color baseFill;
        float bornAt;

        public static ObjectTag Create(Placement place, string label, bool choice, Action picked)
        {
            float distance = Camera.main != null ? Vector3.Distance(Camera.main.transform.position, place.Centre) : 1.5f;
            var size = new Vector2(Mathf.Max(place.Size.x, .06f), Mathf.Max(place.Size.y, .06f)) * 1000; // mm
            var canvas = SpatialUi.WorldCanvas(choice ? "Choice " + label : "Chosen object", size + new Vector2(0, 400), choice);
            canvas.transform.SetPositionAndRotation(place.Centre, place.Rotation);
            ((RectTransform)canvas.transform).pivot = new Vector2(.5f, size.y / 2 / (size.y + 400)); // pivot = frame centre
            var tag = canvas.gameObject.AddComponent<ObjectTag>();
            tag.bornAt = Time.unscaledTime;

            var frameRect = SpatialUi.Rect("Frame", canvas.transform, new Vector2(.5f, 0), new Vector2(.5f, 0));
            frameRect.pivot = new Vector2(.5f, 0);
            frameRect.sizeDelta = size;
            float line = Mathf.Clamp(distance * 3.5f, 3, 9);
            tag.frame = RoundedRectGraphic.Add(frameRect.gameObject, choice ? new Color(1, 1, 1, .06f) : UiStyle.SelectFill, line,
                Mathf.Min(size.x, size.y) * .12f);
            tag.frame.outlineColour = choice ? new Color(1, 1, 1, .85f) : UiStyle.Select;
            tag.baseFill = tag.frame.color;

            if (choice && label != null)
            {
                // Large enough to read and to pinch at the object's distance: about 1.4 degrees of text.
                float font = UiStyle.MinFontSize(distance) * 1.4f;
                var button = UiButton.Create(label, canvas.transform, new Vector2(0, font * 2.3f), font, picked, font * 1.15f);
                var rect = (RectTransform)button.transform;
                rect.anchorMin = rect.anchorMax = new Vector2(.5f, 0);
                rect.pivot = new Vector2(.5f, 0);
                rect.anchoredPosition = new Vector2(0, size.y + font * .6f);
                rect.sizeDelta = new Vector2(button.Label.GetPreferredValues(label).x + font * 2, font * 2.3f);
                button.RestColour = UiStyle.Glass;
                button.HoverColour = UiStyle.Select;
                button.Interactable = true;
                // Pinching the frame itself picks it too.
                tag.frame.raycastTarget = true;
                var frameButton = frameRect.gameObject.AddComponent<UiButton>();
                frameButton.Clicked = picked;
            }
            return tag;
        }

        // A short brighter flash: "this one is already marked".
        float pulseAt = float.NegativeInfinity;
        public void Pulse() => pulseAt = Time.unscaledTime;

        void Update()
        {
            float pulse = Mathf.Clamp01(1 - (Time.unscaledTime - pulseAt) / .8f);
            if (frame != null) frame.color = Color.Lerp(baseFill, new Color(1, 1, 1, .35f), pulse);
            // Fade in, so a set of labels appearing does not jump at the user.
            float t = Mathf.Clamp01((Time.unscaledTime - bornAt) / .25f);
            transform.localScale = Vector3.one * UiStyle.MetresPerPixel * Mathf.Lerp(.92f, 1, t);
        }
    }
}
