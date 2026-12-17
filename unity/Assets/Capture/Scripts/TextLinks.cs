using System;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;

namespace SpatialLive.Capture
{
    // Pinchable <link="id"> spans in a TextMesh Pro label (a click in the editor): Clicked gets the link's id.
    public sealed class TextLinks : MonoBehaviour, IPointerClickHandler
    {
        public TMP_Text Text;
        public Action<string> Clicked;

        public void OnPointerClick(PointerEventData eventData)
        {
            if (Text == null) return;
            var camera = eventData.pressEventCamera != null ? eventData.pressEventCamera : eventData.enterEventCamera;
            int link = TMP_TextUtilities.FindIntersectingLink(Text, eventData.position, camera);
            if (link < 0) return;
            SpatialUi.Click();
            Clicked?.Invoke(Text.textInfo.linkInfo[link].GetLinkID());
        }
    }
}
