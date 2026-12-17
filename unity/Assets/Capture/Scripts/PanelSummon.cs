using System;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.XR.Hands;

namespace SpatialLive.Capture
{
    // Brings the app's window back in front of the user, wherever they walked or looked:
    // - hands: Meta's menu gesture (look at the left palm, pinch the menu icon that appears),
    // - controllers: the menu button on the left controller,
    // - editor: the M key.
    public sealed class PanelSummon : MonoBehaviour
    {
        public event Action Summoned;

        InputAction menuButton;
        bool handMenuWasPressed;

        void OnEnable()
        {
            menuButton = new InputAction("Summon window", InputActionType.Button);
            menuButton.AddBinding("<XRController>{LeftHand}/{MenuButton}");
            if (Application.isEditor) menuButton.AddBinding("<Keyboard>/m");
            menuButton.performed += OnMenuButton;
            menuButton.Enable();
        }

        void OnDisable()
        {
            menuButton.performed -= OnMenuButton;
            menuButton.Dispose();
        }

        void OnMenuButton(InputAction.CallbackContext context)
        {
            // Typing an "m" into a prompt must not move the window.
            var selected = EventSystem.current != null ? EventSystem.current.currentSelectedGameObject : null;
            if (context.control.device is Keyboard && selected != null && selected.GetComponent<TMP_InputField>() != null) return;
            Summoned?.Invoke();
        }

        void Update()
        {
            // The hand menu gesture arrives as a flag on Meta's aim hand (OpenXR feature "Meta Hand Tracking Aim").
            var hand = MetaAimHand.left;
            bool pressed = hand != null && hand.added &&
                           ((ulong)hand.aimFlags.ReadValue() & (ulong)MetaAimFlags.MenuPressed) != 0;
            if (pressed && !handMenuWasPressed) Summoned?.Invoke();
            handMenuWasPressed = pressed;
        }
    }
}
