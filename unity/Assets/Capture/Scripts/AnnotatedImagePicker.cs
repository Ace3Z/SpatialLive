using System;
using UnityEngine;
using UnityEngine.EventSystems;

namespace SpatialLive.Capture
{
    // Shared mouse/XR UI click path; this component is on the fitted RawImage,
    // so clicks on the viewport's letterboxing never count as image clicks.
    public sealed class AnnotatedImagePicker : MonoBehaviour, IPointerClickHandler
    {
        public Action<double, double> OnImagePoint;

        public void OnPointerClick(PointerEventData eventData)
        {
            if (eventData.button != PointerEventData.InputButton.Left || OnImagePoint == null) return;
            var transformRect = (RectTransform)transform;
            if (!RectTransformUtility.ScreenPointToLocalPointInRectangle(transformRect, eventData.position,
                eventData.pressEventCamera, out var point)) return;
            var rect = transformRect.rect;
            if (rect.width <= 0 || rect.height <= 0 || !rect.Contains(point)) return;
            OnImagePoint((point.x - rect.xMin) / rect.width, (point.y - rect.yMin) / rect.height);
        }
    }
}
