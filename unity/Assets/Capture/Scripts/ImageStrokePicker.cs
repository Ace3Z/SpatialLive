using System;
using UnityEngine;
using UnityEngine.EventSystems;

namespace SpatialLive.Capture
{
    // MRTK UI select (held pinch) and a held mouse button use the same pointer path.
    public sealed class ImageStrokePicker : MonoBehaviour, IPointerDownHandler,
        IInitializePotentialDragHandler, IBeginDragHandler, IDragHandler, IEndDragHandler, IPointerUpHandler
    {
        public Func<bool> CanDraw;
        public Action<double, double> Started, Moved;
        public Action<bool> Ended;
        bool active;
        int pointerId;
        Vector2 lastRaw, filtered, lastEmitted, start;
        bool deliberateDrag;
        float lastTime;
        [Min(0)] public float smoothingSeconds = .08f;
        [Min(0)] public float deadZonePixels = 3f;
        [Min(1)] public float maxJumpPixels = 80f;
        [Min(0)] public float minimumDragPixels = 10f;
        public void OnInitializePotentialDrag(PointerEventData data) => data.useDragThreshold = false;
        public void OnPointerDown(PointerEventData data)
        {
            if (active || data.button != PointerEventData.InputButton.Left || CanDraw == null || !CanDraw()) return;
            if (!Position(data, out var point)) return;
            active = true; pointerId = data.pointerId;
            start = lastRaw = filtered = lastEmitted = point; lastTime = Time.unscaledTime;
            deliberateDrag = false;
            Started?.Invoke(point.x, point.y);
        }
        public void OnBeginDrag(PointerEventData data) => OnDrag(data);
        public void OnDrag(PointerEventData data)
        {
            if (!active || data.pointerId != pointerId || !Position(data, out var point)) return;
            var size = ((RectTransform)transform).rect.size;
            // Tracking jumps and leaving the image must not enlarge the box to an edge.
            if (Vector2.Scale(point - lastRaw, size).magnitude > maxJumpPixels) return;
            float elapsed = Mathf.Max(0, Time.unscaledTime - lastTime);
            lastTime = Time.unscaledTime; lastRaw = point;
            float weight = smoothingSeconds <= 0 ? 1 : 1 - Mathf.Exp(-elapsed / smoothingSeconds);
            filtered = Vector2.Lerp(filtered, point, weight);
            if (!deliberateDrag && Vector2.Scale(filtered - start, size).magnitude < minimumDragPixels) return;
            deliberateDrag = true;
            if (Vector2.Scale(filtered - lastEmitted, size).magnitude < deadZonePixels) return;
            lastEmitted = filtered;
            Moved?.Invoke(filtered.x, filtered.y);
        }
        public void OnPointerUp(PointerEventData data) => Finish(data);
        public void OnEndDrag(PointerEventData data) => Finish(data);
        void Finish(PointerEventData data)
        {
            if (!active || data.pointerId != pointerId) return;
            // Releasing pinch often moves the ray: keep the last held sample.
            active = false;
            Ended?.Invoke(!deliberateDrag);
        }
        public void Cancel()
        {
            if (!active) return;
            active = false;
            Ended?.Invoke(true);
        }
        void OnDisable() => Cancel();
        bool Position(PointerEventData data, out Vector2 normalized)
        {
            normalized = default;
            var target = (RectTransform)transform;
            if (!RectTransformUtility.ScreenPointToLocalPointInRectangle(target, data.position,
                data.pressEventCamera, out var local)) return false;
            var rect = target.rect;
            if (rect.width <= 0 || rect.height <= 0 || !rect.Contains(local)) return false;
            normalized = new Vector2(Mathf.Clamp01((local.x - rect.xMin) / rect.width),
                Mathf.Clamp01((local.y - rect.yMin) / rect.height));
            return true;
        }
    }
}
