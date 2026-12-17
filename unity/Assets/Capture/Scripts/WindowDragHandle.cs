using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.XR;
using UnityEngine.XR.Interaction.Toolkit.Interactors;
using UnityEngine.XR.Interaction.Toolkit.UI;

namespace SpatialLive.Capture
{
    // UGUI events share MRTK's hand and controller UI rays. Only the title bar
    // owns this handler, so drawing on the image never moves the window.
    public sealed class WindowDragHandle : MonoBehaviour, IPointerDownHandler,
        IInitializePotentialDragHandler, IBeginDragHandler, IDragHandler, IEndDragHandler, IPointerUpHandler
    {
        public RectTransform Target;
        [Min(.1f)] public float minimumDistance = .65f;
        [Min(.1f)] public float maximumDistance = 3.5f;
        [Min(0)] public float pushPullGain = 2f;
        [Min(0)] public float thumbstickSpeed = .8f;
        [Min(0)] public float smoothingSeconds = .07f;
        bool active, world;
        int pointerId;
        Camera eventCamera;
        Camera viewer;
        PointerEventData pointer;
        Vector3 startPosition, startOrigin, startDirection, grabOffset;
        float grabDistance, depthOffset;
        XRNode? controllerNode;
        Vector2 startScreen;
        public void OnInitializePotentialDrag(PointerEventData data) => data.useDragThreshold = false;
        public void OnPointerDown(PointerEventData data)
        {
            if (active || Target == null || data.button != PointerEventData.InputButton.Left) return;
            var canvas = Target.GetComponent<Canvas>();
            world = canvas != null && canvas.renderMode == RenderMode.WorldSpace;
            eventCamera = data.pressEventCamera;
            viewer = canvas != null ? canvas.worldCamera : null;
            if (viewer == null) viewer = Camera.main;
            startPosition = Target.position; startScreen = data.position;
            if (world)
            {
                if (viewer == null || !TryRay(data, out var ray)) return;
                var plane = new Plane(Target.forward, startPosition);
                if (!plane.Raycast(ray, out grabDistance) || grabDistance <= 0 || grabDistance > 10) return;
                startOrigin = ray.origin; startDirection = ray.direction;
                // Keep the grabbed spot under the pointer as the panel turns.
                grabOffset = Quaternion.Inverse(Target.rotation) * (ray.GetPoint(grabDistance) - startPosition);
                depthOffset = 0;
                controllerNode = null;
                if (data is TrackedDeviceEventData tracked && tracked.interactor is IXRInteractor interactor)
                {
                    if (interactor.handedness == InteractorHandedness.Left) controllerNode = XRNode.LeftHand;
                    if (interactor.handedness == InteractorHandedness.Right) controllerNode = XRNode.RightHand;
                }
            }
            pointer = data; pointerId = data.pointerId; active = true;
        }
        public void OnBeginDrag(PointerEventData data) => OnDrag(data);
        public void OnDrag(PointerEventData data)
        {
            if (!active || data.pointerId != pointerId) return;
            pointer = data;
            if (!world) Target.position = startPosition + (Vector3)(data.position - startScreen);
        }

        void LateUpdate()
        {
            if (!active || !world || Target == null || viewer == null || !TryRay(pointer, out var ray)) return;
            // Only the controller holding the bar adjusts its distance.
            if (controllerNode.HasValue)
            {
                var device = InputDevices.GetDeviceAtXRNode(controllerNode.Value);
                if ((device.characteristics & InputDeviceCharacteristics.Controller) != 0 &&
                    device.TryGetFeatureValue(CommonUsages.primary2DAxis, out var stick) && Mathf.Abs(stick.y) > .2f)
                    depthOffset += stick.y * thumbstickSpeed * Time.unscaledDeltaTime;
            }
            float depth = grabDistance + depthOffset + Vector3.Dot(ray.origin - startOrigin, startDirection) * pushPullGain;
            float limitedDepth = Mathf.Clamp(depth, minimumDistance, maximumDistance);
            // Prevent thumbstick overshoot accumulating beyond the limits.
            depthOffset += limitedDepth - depth;
            var anchor = ray.GetPoint(limitedDepth);
            var facing = anchor - viewer.transform.position;
            facing.y = 0; // Keep text upright; turn toward the viewer only while held.
            var rotation = facing.sqrMagnitude > .001f ? Quaternion.LookRotation(facing, Vector3.up) : Target.rotation;
            var position = anchor - rotation * grabOffset;
            // Keep the panel itself comfortably away from the headset, not only the ray origin.
            var offset = position - viewer.transform.position;
            if (offset.sqrMagnitude < .000001f) return;
            float distance = Mathf.Clamp(offset.magnitude, minimumDistance, maximumDistance);
            position = viewer.transform.position + offset.normalized * distance;
            float weight = smoothingSeconds <= 0 ? 1 : 1 - Mathf.Exp(-Time.unscaledDeltaTime / smoothingSeconds);
            Target.SetPositionAndRotation(Vector3.Lerp(Target.position, position, weight),
                Quaternion.Slerp(Target.rotation, rotation, weight));
        }

        bool TryRay(PointerEventData data, out Ray ray)
        {
            ray = default;
            if (data is TrackedDeviceEventData tracked && tracked.rayPoints != null && tracked.rayPoints.Count >= 2)
            {
                var points = tracked.rayPoints;
                var direction = points[points.Count - 1] - points[0];
                if (direction.sqrMagnitude < .000001f) return false;
                ray = new Ray(points[0], direction.normalized);
                return true;
            }
            if (eventCamera == null) return false;
            ray = eventCamera.ScreenPointToRay(data.position);
            return true;
        }
        public void OnPointerUp(PointerEventData data) { if (data.pointerId == pointerId) active = false; }
        public void OnEndDrag(PointerEventData data) => OnPointerUp(data);
        void OnDisable() { active = false; pointer = null; }
    }
}
