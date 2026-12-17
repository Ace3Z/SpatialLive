using System;
using System.Collections.Generic;
using MixedReality.Toolkit;
using MixedReality.Toolkit.Subsystems;
using UnityEngine;
using UnityEngine.UI;
using UnityEngine.XR;

namespace SpatialLive.Capture
{
    // The app's one menu: a short column of buttons. Meta's menu gesture (left palm towards you, pinch; M in the
    // editor) opens it in front of the user, where it stays; the gesture again closes it, or brings it back in front
    // when it is out of view or far. Turning the palm alone does not open it, so it does not pop up on its own.
    // The right index fingertip presses its buttons (FingerTouch), like a touch screen; hand rays do not reach it, so a
    // pinch can't press it by accident. Buttons named in StaysOpen (toggles) leave it open; the others close it. The
    // last button, set apart, has to be held for HoldSeconds (Clear all).
    public sealed class PalmMenu : MonoBehaviour
    {
        // Sizes in mm. Buttons at least ~3 cm tall, so a fingertip hits them.
        const float Width = 150, Height = 34, Gap = 6, ApartGap = 20, Font = 16;
        const float HoldSeconds = 1f;
        const float HoverFront = .03f, HoverBehind = .04f, HoverMargin = 4; // m in front / behind, mm around a button

        public event Action Shown;
        // Buttons that leave the menu open when pressed (toggles, pressed again and again), by their first text.
        public readonly HashSet<string> StaysOpen = new HashSet<string>();
        // Closer than this and in view, the gesture closes the menu; else it brings it in front.
        const float CloseWithin = 1.5f;
        public bool IsShown => canvas != null && canvas.gameObject.activeSelf;

        sealed class Row { public UiButton Button; public Func<string> Label; public Func<bool> Enabled; }
        readonly List<Row> rows = new List<Row>();
        Canvas canvas;
        float nextRefresh;

        public void Build((string text, Action run, Func<string> label)[] items, (string text, Action run, Func<bool> enabled) held)
        {
            float height = items.Length * (Height + Gap) - Gap + ApartGap + Height;
            // Not interactive: no hand ray reaches it, only the fingertip. The editor mouse still clicks it.
            canvas = SpatialUi.WorldCanvas("SpatialLive palm menu", new Vector2(Width, height), interactive: false);
            if (Application.isEditor && QuestSimulation.Enabled) canvas.gameObject.AddComponent<GraphicRaycaster>();
            ((RectTransform)canvas.transform).pivot = new Vector2(0, .5f); // its left edge is beside the hand
            float y = 0;
            foreach (var item in items)
            {
                var run = item.run;
                bool stays = StaysOpen.Contains(item.text);
                Add(item.text, () => { run(); if (!stays) Hide(); }, y, item.label, null);
                y += Height + Gap;
            }
            y += ApartGap - Gap;
            var clear = Add(held.text, null, y, null, held.enabled);
            // Quiet until held: a slip of the finger must not clear the room.
            clear.TextColour = UiStyle.InkMuted;
            clear.gameObject.AddComponent<HoldToPress>().Init(clear, HoldSeconds, Height / 2, () => { held.run(); Hide(); });
            canvas.gameObject.SetActive(false);
        }

        UiButton Add(string text, Action run, float top, Func<string> label, Func<bool> enabled)
        {
            var button = UiButton.Create(text, canvas.transform, new Vector2(Width, Height), Font, run, Height / 2);
            // Glass pills like the status tag: the plain button fill is nearly invisible on passthrough.
            button.RestColour = UiStyle.Glass;
            button.HoverColour = Color.Lerp(UiStyle.Glass, Color.white, .18f);
            button.PressedColour = Color.Lerp(UiStyle.Glass, Color.white, .32f);
            button.Label.font = UiStyle.TitleFont;
            button.Label.richText = true; // the count in "Past objects  3"
            var rect = (RectTransform)button.transform;
            rect.anchorMin = rect.anchorMax = new Vector2(0, 1);
            rect.pivot = new Vector2(0, 1);
            rect.anchoredPosition = new Vector2(0, -top);
            button.Interactable = true; // refreshes the new colours
            rows.Add(new Row { Button = button, Label = label, Enabled = enabled });
            return button;
        }

        // Meta's menu gesture (M in the editor): open it in front of the user; with it open, near and in view, close it.
        public void ShowInFront()
        {
            var head = Camera.main;
            if (IsShown && head != null)
            {
                var at = canvas.transform.position;
                var v = head.WorldToViewportPoint(at);
                bool inView = v.z > 0 && v.x > 0 && v.x < 1 && v.y > 0 && v.y < 1;
                if (inView && Vector3.Distance(head.transform.position, at) < CloseWithin) { Hide(); return; }
            }
            // A little low and to the left of the line of sight: the view stays open, the right hand reaches it.
            var pose = SpatialUi.InFront(.45f, .1f);
            canvas.transform.SetPositionAndRotation(pose.position + (head != null ? -head.transform.right * .08f : Vector3.zero), pose.rotation);
            if (!IsShown) Show();
        }

        void Show()
        {
            canvas.gameObject.SetActive(true);
            Refresh();
            Shown?.Invoke();
        }

        void Hide()
        {
            canvas.gameObject.SetActive(false);
        }

        // Does the ray pass over the menu, or within margin (metres) of it? Rays don't press it, so a pinch aimed
        // at it would otherwise mark the room behind it.
        public bool Near(Ray ray, float margin) => IsShown && SpatialUi.Over((RectTransform)canvas.transform, ray, margin);

        void Update()
        {
            if (canvas == null) return;
            if (!IsShown) return;
            var hands = XRSubsystemHelpers.HandsAggregator;
            float now = Time.unscaledTime;
            HoverUnderFingertip(hands);
            if (now >= nextRefresh) Refresh();
        }

        // FingerTouch only sends pointer events on contact; light the button the right fingertip is about to touch.
        void HoverUnderFingertip(IHandsAggregatorSubsystem hands)
        {
            HandJointPose tip = default;
            bool tracked = hands != null && hands.TryGetJoint(TrackedHandJoint.IndexTip, XRNode.RightHand, out tip);
            foreach (var row in rows)
            {
                var rect = (RectTransform)row.Button.transform;
                bool near = false;
                if (tracked)
                {
                    float depth = Vector3.Dot(tip.Position - rect.position, rect.forward); // negative: in front
                    var local = rect.InverseTransformPoint(tip.Position);
                    var area = rect.rect;
                    near = depth > -HoverFront && depth < HoverBehind
                           && local.x > area.xMin - HoverMargin && local.x < area.xMax + HoverMargin
                           && local.y > area.yMin - HoverMargin && local.y < area.yMax + HoverMargin;
                }
                if (near || !Application.isEditor) row.Button.Hovered = near; // the editor mouse hovers by itself
            }
        }

        void Refresh()
        {
            nextRefresh = Time.unscaledTime + .25f;
            foreach (var row in rows)
            {
                if (row.Label != null) row.Button.SetText(row.Label());
                if (row.Enabled != null) row.Button.Interactable = row.Enabled();
            }
        }

        void OnDestroy() { if (canvas != null) Destroy(canvas.gameObject); }
    }
}
