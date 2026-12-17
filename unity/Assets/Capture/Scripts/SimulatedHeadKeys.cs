using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;

namespace SpatialLive.Capture
{
    // Editor simulation only: turn the head with J/L (left/right) and I/K (up/down), for laptops without a mouse,
    // where MRTK's right-button drag is awkward. Turns the rig, so MRTK's own simulated head pose is kept.
    public sealed class SimulatedHeadKeys : MonoBehaviour
    {
        public float degreesPerSecond = 80f;
        float pitch;

        void Update()
        {
            var keyboard = Keyboard.current;
            var head = Camera.main;
            if (keyboard == null || head == null) return;
            // Typing a prompt must not turn the head.
            var selected = EventSystem.current != null ? EventSystem.current.currentSelectedGameObject : null;
            if (selected != null && selected.GetComponent<TMP_InputField>() != null) return;
            Transform offset = head.transform.parent, rig = offset != null ? offset.parent : null;
            if (offset == null || rig == null) return;

            float step = degreesPerSecond * Time.unscaledDeltaTime;
            float yaw = (keyboard.lKey.isPressed ? step : 0) - (keyboard.jKey.isPressed ? step : 0);
            float tilt = (keyboard.kKey.isPressed ? step : 0) - (keyboard.iKey.isPressed ? step : 0);
            if (yaw != 0) rig.RotateAround(head.transform.position, Vector3.up, yaw);
            if (tilt != 0)
            {
                float next = Mathf.Clamp(pitch + tilt, -70f, 70f);
                offset.RotateAround(head.transform.position, head.transform.right, next - pitch);
                pitch = next;
            }
        }
    }
}
