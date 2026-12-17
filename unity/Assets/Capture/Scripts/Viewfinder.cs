using System;
using System.Collections;
using TMPro;
using UnityEngine;

namespace SpatialLive.Capture
{
    // Shoot through a viewfinder: corner brackets show what the camera will take, the room outside is dimmed,
    // a red REC dot blinks and the count runs 3-2-1 in the middle, then a shutter flash marks the photo.
    // The brackets never move: the whole frame is the photo (no zoom). Head-locked, because the camera is.
    public sealed class Viewfinder : MonoBehaviour
    {
        const float Distance = 1.0f, BracketLength = 110, BracketThickness = 7, OutsideMm = 4000;

        public event Action CancelRequested;

        Canvas canvas;
        RectTransform frame;
        readonly RectTransform[] corners = new RectTransform[4];
        readonly UnityEngine.UI.Image[] bars = new UnityEngine.UI.Image[8];
        RectTransform[] dims = new RectTransform[4];
        TextMeshProUGUI caption, number;
        DotGraphic recDot;
        UnityEngine.UI.Image flash;
        GameObject cancelButton;
        Vector2 frameSize;

        void Awake()
        {
            canvas = SpatialUi.WorldCanvas("Viewfinder", new Vector2(OutsideMm, OutsideMm), interactive: true);
            canvas.sortingOrder = 10;
            var root = canvas.transform;
            frame = SpatialUi.Rect("Frame", root, new Vector2(.5f, .5f), new Vector2(.5f, .5f));
            // Four dim panels around the frame (a hole in the middle).
            string[] names = { "Dim top", "Dim bottom", "Dim left", "Dim right" };
            for (int i = 0; i < 4; i++)
                dims[i] = SpatialUi.Panel(names[i], root, UiStyle.Dim, new Vector2(.5f, .5f), new Vector2(.5f, .5f)).rectTransform;
            for (int c = 0; c < 4; c++)
            {
                corners[c] = SpatialUi.Rect("Corner " + c, frame, new Vector2(c % 2, c / 2), new Vector2(c % 2, c / 2));
                corners[c].sizeDelta = Vector2.zero;
                for (int b = 0; b < 2; b++)
                {
                    var bar = SpatialUi.Panel(b == 0 ? "Horizontal" : "Vertical", corners[c], UiStyle.Ink, Vector2.zero, Vector2.zero);
                    bar.rectTransform.pivot = new Vector2(c % 2, c / 2);
                    bar.rectTransform.anchoredPosition = Vector2.zero;
                    bar.rectTransform.sizeDelta = b == 0 ? new Vector2(BracketLength, BracketThickness)
                                                         : new Vector2(BracketThickness, BracketLength);
                    bars[c * 2 + b] = bar;
                }
            }
            var dotRect = SpatialUi.Rect("REC dot", frame, new Vector2(0, 1), new Vector2(0, 1));
            dotRect.sizeDelta = new Vector2(22, 22);
            dotRect.anchoredPosition = new Vector2(44, -44);
            recDot = DotGraphic.Add(dotRect.gameObject, UiStyle.Record);
            flash = SpatialUi.Panel("Shutter flash", frame, new Color(1, 1, 1, 0), Vector2.zero, Vector2.one);
            number = SpatialUi.Label("Count", frame, "", 90, UiStyle.Ink, TextAlignmentOptions.Center, title: true);
            var captionRect = SpatialUi.Rect("Caption", frame, new Vector2(0, 0), new Vector2(1, 0));
            captionRect.pivot = new Vector2(.5f, 1);
            captionRect.sizeDelta = new Vector2(0, 50);
            captionRect.anchoredPosition = new Vector2(0, -22);
            caption = SpatialUi.Label("Text", captionRect, "Hold your head still", UiStyle.MinFontSize(Distance) + 4,
                UiStyle.Ink, TextAlignmentOptions.Center);
            cancelButton = UiButton.Create("Cancel", frame, new Vector2(160, 52), UiStyle.MinFontSize(Distance),
                () => CancelRequested?.Invoke(), 26).gameObject;
            var cancelRect = (RectTransform)cancelButton.transform;
            cancelRect.anchorMin = cancelRect.anchorMax = new Vector2(.5f, 0);
            cancelRect.pivot = new Vector2(.5f, 1);
            cancelRect.anchoredPosition = new Vector2(0, -84);
            canvas.gameObject.SetActive(false);
        }

        void OnDestroy() { if (canvas != null) Destroy(canvas.gameObject); }

        // verticalFov and aspect of the camera that takes the photo.
        public void Show(float verticalFovDegrees, float aspect)
        {
            float height = 2 * Distance * Mathf.Tan(verticalFovDegrees * Mathf.Deg2Rad / 2) * 1000;
            frameSize = new Vector2(height * aspect, height);
            Layout(frameSize);
            flash.color = new Color(1, 1, 1, 0);
            number.text = "";
            canvas.gameObject.SetActive(true);
            Follow();
        }

        public void Hide() => canvas.gameObject.SetActive(false);

        // Called once per second of the countdown: 3, 2, 1. The brackets pulse once; they never move inward.
        public void SetCount(int count, int from)
        {
            number.text = count.ToString();
            StopAllCoroutines();
            StartCoroutine(Pulse());
        }

        // The photo is taken: a short white flash over the whole frame, then the viewfinder goes away.
        public void Shutter()
        {
            number.text = "";
            StopAllCoroutines();
            StartCoroutine(Flash());
        }

        IEnumerator Pulse()
        {
            for (float t = 0; t < 1; t += Time.unscaledDeltaTime / .35f)
            {
                var colour = Color.Lerp(UiStyle.Record, UiStyle.Ink, t);
                foreach (var bar in bars) bar.color = colour;
                yield return null;
            }
            foreach (var bar in bars) bar.color = UiStyle.Ink;
        }

        IEnumerator Flash()
        {
            for (float t = 0; t < 1; t += Time.unscaledDeltaTime / .4f)
            {
                flash.color = new Color(1, 1, 1, .65f * (1 - t));
                yield return null;
            }
            Hide();
        }

        void Update()
        {
            // The REC dot blinks while the viewfinder is up.
            if (canvas.gameObject.activeSelf) recDot.enabled = Mathf.Repeat(Time.unscaledTime, 1) < .6f;
        }

        // Brackets at the frame's corners; the dim covers everything outside the frame.
        void Layout(Vector2 size)
        {
            frame.sizeDelta = size;
            for (int c = 0; c < 4; c++)
            {
                var corner = new Vector2(c % 2 == 0 ? -1 : 1, c / 2 == 0 ? -1 : 1);
                corners[c].anchorMin = corners[c].anchorMax = new Vector2(.5f, .5f);
                corners[c].anchoredPosition = Vector2.Scale(corner, size / 2);
            }
            foreach (var bar in bars) bar.color = UiStyle.Ink;
            // The dim stays at the full frame, so the room inside stays clear.
            float w = size.x, h = size.y, outside = OutsideMm;
            Place(dims[0], new Vector2(0, (h + outside) / 4), new Vector2(outside, (outside - h) / 2));
            Place(dims[1], new Vector2(0, -(h + outside) / 4), new Vector2(outside, (outside - h) / 2));
            Place(dims[2], new Vector2(-(w + outside) / 4, 0), new Vector2((outside - w) / 2, h));
            Place(dims[3], new Vector2((w + outside) / 4, 0), new Vector2((outside - w) / 2, h));
        }

        static void Place(RectTransform rect, Vector2 centre, Vector2 size)
        {
            rect.anchoredPosition = centre;
            rect.sizeDelta = size;
        }

        void LateUpdate() { if (canvas.gameObject.activeSelf) Follow(); }

        void Follow()
        {
            var head = Camera.main;
            if (head == null) return;
            canvas.transform.SetPositionAndRotation(head.transform.position + head.transform.forward * Distance,
                head.transform.rotation);
        }
    }
}
