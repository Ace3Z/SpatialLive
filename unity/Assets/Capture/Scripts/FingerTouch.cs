using System.Collections.Generic;
using MixedReality.Toolkit;
using MixedReality.Toolkit.Subsystems;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;
using UnityEngine.XR;

namespace SpatialLive.Capture
{
    // Touch for the in-room UI: an index fingertip pushed into a button presses it, like a touch screen, and touching
    // a text field selects it (the Quest keyboard opens). The rig's poke does not reach our canvases, so this reads the
    // fingertip from the hand joints and tests it against every visible button and field. A press fires as the tip
    // crosses the button's plane; the finger has to come back out in front before it can press again.
    public sealed class FingerTouch : MonoBehaviour
    {
        const float PressAt = .004f;      // m in front of the plane that already counts as touching
        const float ThroughTo = .04f;      // m behind the plane that still counts (a fast push goes deep)
        const float ReleaseAt = .015f;     // m in front of the plane to let go
        const float EdgeMargin = 4;        // canvas units (mm) of slack around a button
        static readonly XRNode[] Hands = { XRNode.LeftHand, XRNode.RightHand };

        sealed class Hand { public bool Armed = true, HasLast; public Vector3 Last; public GameObject Down; public RectTransform DownRect; }
        readonly Dictionary<XRNode, Hand> hands = new Dictionary<XRNode, Hand>();
        readonly List<(GameObject go, RectTransform rect)> targets = new List<(GameObject, RectTransform)>();
        float refreshedAt = -1;

        void Update()
        {
            var aggregator = XRSubsystemHelpers.HandsAggregator;
            if (aggregator == null) return;
            if (Time.unscaledTime - refreshedAt > .3f) Refresh();
            foreach (var node in Hands)
            {
                if (!hands.TryGetValue(node, out var hand)) hands[node] = hand = new Hand();
                if (!aggregator.TryGetJoint(TrackedHandJoint.IndexTip, node, out HandJointPose tip)) { Release(hand); hand.Armed = true; hand.HasLast = false; continue; }
                Step(hand, tip.Position);
            }
        }

        void Refresh()
        {
            refreshedAt = Time.unscaledTime;
            targets.Clear();
            foreach (var button in FindObjectsByType<UiButton>(FindObjectsSortMode.None))
                targets.Add((button.gameObject, (RectTransform)button.transform));
            foreach (var field in FindObjectsByType<TMP_InputField>(FindObjectsSortMode.None))
                targets.Add((field.gameObject, (RectTransform)field.transform));
        }

        void Step(Hand hand, Vector3 tip)
        {
            var last = hand.Last;
            bool hadLast = hand.HasLast;
            hand.Last = tip;
            hand.HasLast = true;
            if (hand.Down != null)
            {
                // Held on a button: let go once the finger is back out in front, or slid off it. It presses again
                // only after touching nothing (Armed below).
                if (!hand.Down.activeInHierarchy || !Touching(hand.DownRect, tip, out _, ReleaseAt)) Release(hand);
                return;
            }
            RectTransform best = null;
            GameObject bestGo = null;
            float bestDepth = float.MaxValue;
            foreach (var (go, rect) in targets)
            {
                if (go == null || !go.activeInHierarchy) continue;
                if (!Touching(rect, tip, out float depth, PressAt)) continue;
                if (Mathf.Abs(depth) < bestDepth) { bestDepth = Mathf.Abs(depth); best = rect; bestGo = go; }
            }
            if (best == null) { hand.Armed = true; return; }
            if (!hand.Armed) return; // came in from the side or from behind: wait until it is out in front again
            hand.Armed = false;
            // Only a push from the front presses. A hand raised from below through a low, tilted panel (the keyboard)
            // crosses its plane from behind; so does a tip that appears already inside. Neither types.
            if (!hadLast || Vector3.Dot(last - best.position, best.forward) > 0) return;
            Press(hand, bestGo, best);
        }

        // depth: metres the tip is in front of (negative) or behind (positive) the plane. Touching: within the
        // rectangle (plus slack) and from `front` in front to ThroughTo behind; also inside every masking parent.
        static bool Touching(RectTransform rect, Vector3 tip, out float depth, float front)
        {
            depth = Vector3.Dot(tip - rect.position, rect.forward);
            if (depth < -front || depth > ThroughTo) return false;
            var local = rect.InverseTransformPoint(tip);
            var area = rect.rect;
            area.xMin -= EdgeMargin; area.yMin -= EdgeMargin; area.xMax += EdgeMargin; area.yMax += EdgeMargin;
            if (!area.Contains(new Vector2(local.x, local.y))) return false;
            for (var parent = rect.parent; parent != null; parent = parent.parent)
            {
                var mask = parent.GetComponent<RectMask2D>();
                if (mask == null || !mask.enabled) continue;
                var masked = (RectTransform)parent;
                var inMask = masked.InverseTransformPoint(tip);
                if (!masked.rect.Contains(new Vector2(inMask.x, inMask.y))) return false;
            }
            return true;
        }

        static void Press(Hand hand, GameObject go, RectTransform rect)
        {
            var data = new PointerEventData(EventSystem.current);
            var field = go.GetComponent<TMP_InputField>();
            if (field != null)
            {
                if (EventSystem.current != null) EventSystem.current.SetSelectedGameObject(go);
                field.Select();
                field.ActivateInputField();
                return;
            }
            hand.Down = go;
            hand.DownRect = rect;
            ExecuteEvents.Execute(go, data, ExecuteEvents.pointerEnterHandler);
            ExecuteEvents.Execute(go, data, ExecuteEvents.pointerDownHandler);
            // Like a touch screen: it fires on contact, so it feels instant.
            ExecuteEvents.Execute(go, data, ExecuteEvents.pointerClickHandler);
        }

        static void Release(Hand hand)
        {
            if (hand.Down == null) return;
            var data = new PointerEventData(EventSystem.current);
            ExecuteEvents.Execute(hand.Down, data, ExecuteEvents.pointerUpHandler);
            ExecuteEvents.Execute(hand.Down, data, ExecuteEvents.pointerExitHandler);
            hand.Down = null;
            hand.DownRect = null;
        }
    }
}
