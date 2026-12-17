using System;
using System.Collections;
using UnityEngine;

namespace SpatialLive.Capture
{
    // Adapt Meta's official passthrough camera sample/API here without changing HTTP or UI code.
    public abstract class FrameCaptureSource : MonoBehaviour
    {
        public abstract IEnumerator Capture(string sessionId, Action<CapturedFrame> onSuccess,
            Action<string> onError);
    }
}
