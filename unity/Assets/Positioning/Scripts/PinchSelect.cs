using System;
using System.Collections.Generic;
using MixedReality.Toolkit;
using MixedReality.Toolkit.Input;
using MixedReality.Toolkit.Subsystems;
using TMPro;
using UnityEngine;
using UnityEngine.Rendering;
using SpatialLive.Capture;

namespace SpatialLive.Positioning
{
    // Selecting with the hand, no window needed. Where a hand ray meets the real surface (live
    // depth), the ray looks the same as it does on a menu: MRTK's line ends there and MRTK's ring
    // sits on the spot (RoomPointer), so the pointer is one thing everywhere. A quick pinch there takes a photo and asks the server for the one object at
    // that pixel. Holding the pinch, anywhere, fills a ring at the fingertip; once it is full the
    // app listens, the words appear under the ring as they are heard, and on release the name goes
    // to the server as a text prompt. The match the hold aimed at gets a panel, or the best one if it
    // aimed at none; the others can be added from the capture window. A pulsing dot waits until
    // the panel appears; a failure shows a short note in its place instead. Pinches on the app's
    // window or on other interactables are left to them.
    public sealed class PinchSelect : MonoBehaviour
    {
        const float RayRefreshSeconds = 1, NoteSeconds = 3.5f, PendingTimeoutSeconds = 45;
        // A pinch held this long listens; the ring shows from RingDelaySeconds so a quick pinch
        // does not flash it.
        const float HoldSeconds = 0.9f, RingDelaySeconds = 0.15f, ReleaseSeconds = 0.1f;
        // While set (live ask), a hold's words are a question for it instead of an object's name;
        // it returns true when it took them.
        public static Func<string, Vector3, bool> AskHandler;
        // Pinch amount, 0 open to 1 closed, from which the fingers count as still pinching, and the firmer one a pinch
        // must reach to start: a relaxed hand reads about half a pinch, which started holds that listened.
        const float PinchedAbove = 0.5f, StartAbove = 0.9f;
        // A hand pinch starts only with the index fingertip this far inside the view (share of it on each side) and in
        // front: hand tracking goes on guessing a hand out of the cameras' view or on the lap, and those guesses pinched.
        const float ViewMargin = 0.08f;
        // The left palm towards the eyes is the menu pose (PalmMenu, Meta's menu gesture): its pinch is not for the room.
        const float MenuFacingAngle = 50;
        const float RingSize = 0.035f, FingertipReach = 0.06f;
        static readonly Color ReticleColour = new Color(0.92f, 0.96f, 1f);
        static readonly Color PendingColour = new Color(1f, 0.75f, 0.2f);
        // The marker material is opaque, so the track is a dark disc behind the fill.
        static readonly Color RingColour = new Color(0.2f, 0.22f, 0.26f);
        static readonly Color ListeningColour = new Color(0.25f, 0.8f, 0.55f);
        CaptureDemo demo;
        ObjectPositioning positioning;
        QuestVoiceInput voice;
        Transform pending, ringTrack, ringFill;
        Renderer ringFillRenderer;
        Canvas note;
        TextMeshProUGUI noteText;
        // The ray aiming at the room this frame and the surface point it meets (for RoomPointer).
        MRTKRayInteractor aimRay;
        Vector3 aimPoint;
        readonly Dictionary<MRTKRayInteractor, RoomPointer> pointers = new Dictionary<MRTKRayInteractor, RoomPointer>();

        // What the hand is doing, for the status tag; null when nothing.
        public string Activity =>
            awaitingVoice ? (voice != null && voice.Listening ? "Listening" : "Starting to listen")
            : pending != null && pending.gameObject.activeSelf ? "Measuring…"
            : null;
        float raysFoundAt = float.NegativeInfinity, pendingSince, noteUntil, heldSince, openSince;
        readonly List<MRTKRayInteractor> rays = new List<MRTKRayInteractor>();
        readonly HashSet<MRTKRayInteractor> pinching = new HashSet<MRTKRayInteractor>();
        // Rays whose pinch was refused (logged once per pinch), until the fingers open again.
        readonly HashSet<MRTKRayInteractor> refused = new HashSet<MRTKRayInteractor>();
        // The ray pinching, until it lets go. heldPoint is the surface it aimed at when the pinch
        // began, if any: a quick pinch selects there.
        MRTKRayInteractor held;
        Vector3? heldPoint;
        // Where the ring is: at the fingertip while the pinch is held, then where it was let go.
        Vector3 ringPoint;
        // True from the start of a hold's dictation until its words or its failure arrive.
        bool awaitingVoice;
        // A held pinch that moves draws (the in-room UI's Box and Area modes) instead of listening:
        // moving draws, holding still speaks.
        const float DragStartMetres = 0.03f;
        bool dragging;
        Vector3 holdStart;

        void Awake()
        {
            demo = GetComponent<CaptureDemo>();
            positioning = GetComponent<ObjectPositioning>();
            pending = MakeMarker("Pending Object", PrimitiveType.Sphere, Vector3.one * 0.03f, PendingColour);
            ringTrack = MakeMarker("Hold Ring", PrimitiveType.Cylinder, new Vector3(RingSize, 0.0005f, RingSize), RingColour);
            ringFill = MakeMarker("Hold Ring Fill", PrimitiveType.Cylinder, Vector3.zero, ReticleColour);
            ringFillRenderer = ringFill.GetComponent<Renderer>();
            MakeNote();
        }

        void Start()
        {
            // CaptureDemo adds the voice input in its own Awake.
            voice = GetComponent<QuestVoiceInput>();
            if (voice == null) return;
            voice.Transcribed += OnTranscribed;
            voice.Heard += OnHeard;
        }

        void OnEnable()
        {
            if (demo != null) demo.SelectionChanged += OnSelectionChanged;
            // After MRTK has drawn its line for the frame (it does so in onBeforeRender), cut it at the room.
            RenderPipelineManager.beginContextRendering += OnBeginRendering;
        }

        void OnDisable()
        {
            if (demo != null) demo.SelectionChanged -= OnSelectionChanged;
            RenderPipelineManager.beginContextRendering -= OnBeginRendering;
            aimRay = null;
            foreach (var pointer in pointers.Values) pointer.Hide();
            ShowRing(false);
            if (awaitingVoice && voice != null) voice.Cancel();
            awaitingVoice = false;
            held = null;
        }

        void OnDestroy()
        {
            if (voice != null) { voice.Transcribed -= OnTranscribed; voice.Heard -= OnHeard; }
            foreach (var part in new Component[] { pending, ringTrack, ringFill, note })
                if (part != null) Destroy(part.gameObject);
            foreach (var pointer in pointers.Values) pointer.Destroy();
        }

        Transform MakeMarker(string name, PrimitiveType shape, Vector3 scale, Color colour)
        {
            var marker = GameObject.CreatePrimitive(shape).transform;
            marker.name = name;
            Destroy(marker.GetComponent<Collider>());
            marker.localScale = scale;
            // Same URP Unlit material as the panel marker; the primitive's default is not in the build.
            var renderer = marker.GetComponent<Renderer>();
            var material = Resources.Load<Material>("PanelMarker");
            if (material != null) renderer.material = new Material(material) { color = colour };
            marker.gameObject.SetActive(false);
            return marker;
        }

        // The note by the hand ("Listening... say a name", the words as they are heard): a glass pill in the
        // app's fonts, like the rest of the in-room UI.
        void MakeNote()
        {
            note = SpatialUi.WorldCanvas("Pinch Note", new Vector2(560, 76), interactive: false);
            note.transform.localScale = Vector3.one * 0.0008f;
            SpatialUi.Glass("Background", note.transform, Vector2.zero, Vector2.one, 38);
            noteText = SpatialUi.Label("Text", note.transform, "", 24, UiStyle.Ink, TextAlignmentOptions.Center);
            noteText.rectTransform.offsetMin = new Vector2(24, 4);
            noteText.rectTransform.offsetMax = new Vector2(-24, -4);
            note.gameObject.SetActive(false);
        }

        void Update()
        {
            if (demo == null || positioning == null) return;
            FindRays();
            bool aimed = false;
            aimRay = null;
            foreach (var ray in rays)
            {
                if (ray == null) continue;
                // A pinch starts when the fingers close firmly, with the hand in view and not in the menu pose; it is
                // over for this purpose once they open again (StillPinched), so one pinch starts once.
                bool pinched = Pinching(ray, out bool firm);
                if (!pinched) { pinching.Remove(ray); refused.Remove(ray); }
                bool started = false;
                if (firm && !pinching.Contains(ray) && !refused.Contains(ray))
                {
                    string why = Refusal(ray);
                    if (why == null) started = pinching.Add(ray);
                    else { refused.Add(ray); Debug.Log($"SpatialLive positioning: pinch ignored ({ray.handedness}): {why}"); }
                }
                if (ray == held)
                {
                    // A hold ends once the fingers have stayed apart briefly, so one bad frame of
                    // hand tracking does not end it.
                    if (StillPinched(ray)) openSince = float.PositiveInfinity;
                    else if (float.IsPositiveInfinity(openSince)) openSince = Time.time;
                    else if (Time.time - openSince > ReleaseSeconds) Release();
                    if (held != null) ringPoint = Fingertip(ray);
                    if (held != null && !awaitingVoice) Drag(ray);
                    continue;
                }
                // The window and other interactables keep their own pinches.
                if (!ray.isActiveAndEnabled || !ray.isHoverActive || ray.hasHover || ray.hasSelection || ray.HasUIHover) continue;
                var origin = Origin(ray);
                Vector3? point = null;
                if (!aimed && held == null && positioning.TryHitSurface(new Ray(origin.position, origin.forward), out var hit))
                {
                    aimed = true;
                    point = hit;
                    aimRay = ray;
                    aimPoint = hit;
                }
                // A hold listens wherever the hand points, so a pinch need not aim at a surface.
                if (started && held == null) Press(ray, point);
            }
            // A hand that disappears mid-pinch counts as letting go.
            if (held != null && !rays.Contains(held)) Release();
            if (held != null && !awaitingVoice && !dragging && Time.time - heldSince > HoldSeconds
                && !(demo.RoomVoiceBlocked?.Invoke() ?? false)) Listen();
            if (!(aimed && held == null && !pending.gameObject.activeSelf)) aimRay = null;
            foreach (var pair in pointers) if (pair.Key != aimRay) pair.Value.Hide();
            if (aimRay != null)
            {
                if (!pointers.TryGetValue(aimRay, out var pointer)) pointers[aimRay] = pointer = new RoomPointer(aimRay);
                pointer.Show(aimPoint);
            }
            if (awaitingVoice && voice != null && !voice.Active)
            {
                // Dictation ended without words: its status says why. A pinch still held then
                // does nothing more.
                awaitingVoice = false;
                held = null;
                ShowRing(false);
                ShowNote(ringPoint, voice.Status);
            }
            if (!awaitingVoice) HideRay(null);
            UpdateRing();
            if (pending.gameObject.activeSelf)
            {
                pending.localScale = Vector3.one * (0.03f + 0.008f * Mathf.Sin(Time.time * 6));
                if (Time.time - pendingSince > PendingTimeoutSeconds) pending.gameObject.SetActive(false);
            }
            if (note.gameObject.activeSelf)
            {
                if (Time.time > noteUntil) note.gameObject.SetActive(false);
                else Face(note.transform);
            }
        }

        // While a hold listens, its hand ray's line and ring are hidden: the hand is talking, not pointing.
        MRTKRayInteractor hiddenRay;
        void HideRay(MRTKRayInteractor ray)
        {
            if (ray == hiddenRay) return;
            if (hiddenRay != null) ShowRayParts(hiddenRay, true);
            hiddenRay = ray;
            if (ray != null) ShowRayParts(ray, false);
        }

        static void ShowRayParts(MRTKRayInteractor ray, bool shown)
        {
            if (ray == null) return;
            foreach (var line in ray.GetComponentsInChildren<MRTKLineVisual>(true))
            {
                line.enabled = shown;
                var renderer = line.GetComponent<LineRenderer>();
                if (renderer != null) renderer.enabled = shown;
            }
            foreach (var reticle in ray.GetComponentsInChildren<MRTKRayReticleVisual>(true))
            {
                reticle.enabled = shown;
                if (reticle.Reticle != null) reticle.Reticle.SetActive(shown);
            }
        }

        // The rig creates hand interactors as hands appear, so look again now and then.
        void FindRays()
        {
            if (Time.time - raysFoundAt < RayRefreshSeconds) return;
            raysFoundAt = Time.time;
            rays.Clear();
            rays.AddRange(FindObjectsByType<MRTKRayInteractor>(FindObjectsSortMode.None));
        }

        // The ray's select flag cannot tell: in its StateChange mode it is on only in the frame the
        // pinch starts, unless the ray holds an interactable, so every pinch on the room ended at
        // once. Its select progress falls slowly after the fingers part, which made every pinch a
        // hold. The hand's own pinch, from the thumb and index tips, has neither problem; a
        // controller has no hand joints and uses its trigger.
        static bool StillPinched(MRTKRayInteractor ray)
        {
            var hands = XRSubsystemHelpers.HandsAggregator;
            if (hands != null && hands.TryGetPinchProgress(ray.handedness.ToXRNode(), out _, out _, out float amount))
                return amount >= PinchedAbove;
            return ray.isSelectActive || ray.SelectProgress >= PinchedAbove;
        }

        // Whether the fingers pinch (still, above PinchedAbove) and firmly enough to start (StartAbove). A controller has
        // no hand joints: its select is both.
        static bool Pinching(MRTKRayInteractor ray, out bool firm)
        {
            var hands = XRSubsystemHelpers.HandsAggregator;
            if (hands != null && hands.TryGetPinchProgress(ray.handedness.ToXRNode(), out _, out _, out float amount))
            {
                firm = amount >= StartAbove;
                return amount >= PinchedAbove;
            }
            firm = ray.isSelectActive;
            return ray.isSelectActive || ray.SelectProgress >= PinchedAbove;
        }

        // Why a hand's pinch may not start, or null: its fingertip out of view, or the left hand in the menu pose.
        static string Refusal(MRTKRayInteractor ray)
        {
            var hands = XRSubsystemHelpers.HandsAggregator;
            var head = Camera.main;
            var node = ray.handedness.ToXRNode();
            if (hands == null || head == null || !hands.TryGetJoint(TrackedHandJoint.IndexTip, node, out HandJointPose tip)) return null; // a controller
            var v = head.WorldToViewportPoint(tip.Position);
            if (v.z < 0.1f || v.x < ViewMargin || v.x > 1 - ViewMargin || v.y < ViewMargin || v.y > 1 - ViewMargin)
                return $"hand out of view (fingertip at {v.x:0.00}, {v.y:0.00}, {v.z:0.00} m)";
            if (node == UnityEngine.XR.XRNode.LeftHand && hands.TryGetJoint(TrackedHandJoint.Palm, node, out HandJointPose palm)
                && Vector3.Angle(-palm.Up, head.transform.position - palm.Position) < MenuFacingAngle)
                return "left palm towards the eyes (the menu gesture)";
            return null;
        }

        static Transform Origin(MRTKRayInteractor ray) => ray.rayOriginTransform != null ? ray.rayOriginTransform : ray.transform;

        // The hand ray starts at the hand; a little along it is just past the pinching fingers.
        static Vector3 Fingertip(MRTKRayInteractor ray)
        {
            var origin = Origin(ray);
            return origin.position + origin.forward * FingertipReach;
        }

        void Press(MRTKRayInteractor ray, Vector3? point)
        {
            var from = Origin(ray);
            if (demo.RoomPinchBlocked != null && demo.RoomPinchBlocked(new Ray(from.position, from.forward))) return;
            if (pending.gameObject.activeSelf || awaitingVoice) { ShowNote(point ?? Fingertip(ray), "Still measuring the last object..."); return; }
            held = ray;
            heldPoint = point;
            dragging = false;
            holdStart = Fingertip(ray);
            heldSince = Time.time;
            openSince = float.PositiveInfinity;
            ringPoint = Fingertip(ray);
        }

        // A quick pinch selects the object it aimed at; after a hold it ends the dictation.
        void Release()
        {
            Debug.Log($"SpatialLive positioning: pinch released after {Time.time - heldSince:0.00} s (listening: {awaitingVoice}, drawing: {dragging})");
            held = null;
            if (dragging)
            {
                dragging = false;
                ShowRing(false);
                demo.RoomDragEnd?.Invoke();
                return;
            }
            if (!awaitingVoice)
            {
                ShowRing(false);
                // The in-room UI's prompt modes (point, box, area, text) take the quick pinch when present.
                if (demo.RoomPinch != null && demo.RoomPinch(heldPoint)) return;
                if (heldPoint.HasValue) Select(heldPoint.Value);
                else ShowNote(ringPoint, "Point at an object and pinch, or hold the pinch to ask about the room.");
                return;
            }
            if (voice.Listening)
            {
                voice.StopListening();
                // Keep the words heard so far on screen while the last of them arrive.
                if (!note.gameObject.activeSelf || noteText.text.StartsWith("Listening")) ShowNote(ringPoint, "...", float.PositiveInfinity);
                return;
            }
            // The speech service had not started yet, so nothing was heard.
            awaitingVoice = false;
            voice.Cancel();
            ShowRing(false);
            ShowNote(ringPoint, "Keep pinching until it says Listening, then speak.");
        }

        // While a held pinch moves in a drawing mode, each surface point it aims at goes to the in-room UI.
        void Drag(MRTKRayInteractor ray)
        {
            if (demo.RoomDrag == null || !(demo.RoomDrawing?.Invoke() ?? false)) return;
            if (!dragging && Vector3.Distance(Fingertip(ray), holdStart) < DragStartMetres) return;
            var origin = Origin(ray);
            if (!positioning.TryHitSurface(new Ray(origin.position, origin.forward), out var hit)) return;
            if (!dragging && heldPoint.HasValue) demo.RoomDrag(heldPoint.Value);
            dragging = true;
            demo.RoomDrag(hit);
        }

        void Listen()
        {
            if (voice == null || voice.Active) { ShowNote(ringPoint, "Voice input is busy."); held = null; ShowRing(false); return; }
            awaitingVoice = true;
            HideRay(held);
            voice.Begin();
            ShowNote(ringPoint, "Listening… ask about the room, then let go.", float.PositiveInfinity);
        }

        void OnHeard(string text)
        {
            if (awaitingVoice) ShowNote(ringPoint, "“" + text + "”", float.PositiveInfinity);
        }

        void OnTranscribed(string text)
        {
            if (!awaitingVoice) return;
            awaitingVoice = false;
            // Dictation can end on its own while the pinch is still held.
            held = null;
            ShowRing(false);
            string name = Clean(text);
            if (name.Length == 0) { ShowNote(ringPoint, "Nothing heard. Try again."); return; }
            if (demo.RoomVoice != null && demo.RoomVoice(name, heldPoint)) { ShowNote(ringPoint, "“" + text.Trim() + "”"); return; }
            // heldPoint is still where the ray met a surface when the hold began, if it did.
            Select(ringPoint, name, heldPoint);
        }

        // "The red mug." becomes "red mug": the card shows the prompt as the object's name.
        static string Clean(string text)
        {
            string name = text.Trim().TrimEnd('.', '!', '?', ',').Trim();
            foreach (var article in new[] { "the ", "a ", "an " })
                if (name.StartsWith(article, System.StringComparison.OrdinalIgnoreCase)) { name = name.Substring(article.Length).Trim(); break; }
            return name.Length > 120 ? name.Substring(0, 120) : name;
        }

        // name null: a point prompt at the surface point `at`. Otherwise a text prompt over the
        // whole photo, and `at` is only where to show that it is working: of the matches, the one
        // the hold aimed at is selected, else the best, and the rest wait in the capture window.
        void Select(Vector3 at, string name = null, Vector3? aim = null)
        {
            if (pending.gameObject.activeSelf) { ShowNote(at, "Still measuring the last object..."); return; }
            int[] pixel = null;
            if (!demo.CaptureAndSegment(frame =>
                {
                    if (name != null)
                    {
                        if (aim.HasValue) pixel = PixelAt(frame, aim.Value);
                        return SegmentationPrompt.FromText(name);
                    }
                    pixel = PixelAt(frame, at);
                    return pixel == null ? null : new SegmentationPrompt { kind = "point", point_px = pixel };
                }, message =>
                {
                    pending.gameObject.SetActive(false);
                    ShowNote(at, message);
                }, () => pixel, more =>
                {
                    // The selection has just hidden the note, so this one stays.
                    if (name != null && more > 0)
                        ShowNote(at, $"{more} more {(more == 1 ? "match" : "matches")} for “{name}” in View capture.", NoteSeconds * 1.5f);
                }))
            {
                ShowNote(at, "The camera is not ready yet.");
                return;
            }
            pending.position = at;
            pending.gameObject.SetActive(true);
            pendingSince = Time.time;
            if (name != null) ShowNote(at, "Finding “" + name + "”...", PendingTimeoutSeconds);
            else note.gameObject.SetActive(false);
        }

        // The aimed point, projected into the photo through the camera pose recorded with it.
        int[] PixelAt(CapturedFrame frame, Vector3 point)
        {
            if (!CameraModel.TryCreate(frame.Metadata, positioning.orientation, out var camera, out string reason))
            { Debug.LogWarning("SpatialLive positioning: pinch: no camera model for this photo: " + reason); return null; }
            if (!camera.TryProject(point, out var pixel)) return null;
            int x = Mathf.Clamp(Mathf.RoundToInt(pixel.x), 0, camera.Width - 1);
            int y = Mathf.Clamp(Mathf.RoundToInt(pixel.y), 0, camera.Height - 1);
            Debug.Log($"SpatialLive positioning: pinch at {point:F3} -> pixel ({x}, {y}) in {frame.Metadata.capture_id}");
            return new[] { x, y };
        }

        // While the pinch is held the ring fills; full, it turns green and pulses while listening,
        // and stays where the pinch was let go until the words are in.
        void UpdateRing()
        {
            bool holding = held != null && !dragging && Time.time - heldSince > RingDelaySeconds;
            if (!holding && !awaitingVoice) { ShowRing(false); return; }
            ShowRing(true);
            float fill = awaitingVoice ? 1 + 0.12f * Mathf.Sin(Time.time * 8)
                : Mathf.InverseLerp(RingDelaySeconds, HoldSeconds, Time.time - heldSince);
            ringFill.localScale = new Vector3(RingSize * fill, 0.001f, RingSize * fill);
            ringFillRenderer.material.color = awaitingVoice ? ListeningColour : ReticleColour;
            var viewer = Camera.main;
            var toViewer = viewer != null ? (viewer.transform.position - ringPoint).normalized : Vector3.up;
            var facing = Quaternion.FromToRotation(Vector3.up, toViewer);
            // The fill sits a millimetre nearer the eyes so the two discs do not fight.
            ringTrack.SetPositionAndRotation(ringPoint, facing);
            ringFill.SetPositionAndRotation(ringPoint + toViewer * 0.001f, facing);
        }

        void ShowRing(bool show)
        {
            if (ringTrack != null) ringTrack.gameObject.SetActive(show);
            if (ringFill != null) ringFill.gameObject.SetActive(show);
        }

        void OnSelectionChanged(InstanceSelectionContext selection)
        {
            if (selection == null) return;
            pending.gameObject.SetActive(false);
            note.gameObject.SetActive(false);
        }

        void ShowNote(Vector3 point, string message, float seconds = NoteSeconds)
        {
            noteText.text = message;
            note.transform.position = point + Vector3.up * 0.08f;
            Face(note.transform);
            note.gameObject.SetActive(true);
            noteUntil = Time.time + seconds;
        }

        void OnBeginRendering(ScriptableRenderContext context, List<Camera> cameras)
        {
            if (aimRay != null && pointers.TryGetValue(aimRay, out var pointer)) pointer.EndLineAt(aimPoint);
        }

        // MRTK draws a hand ray's line and ring only where the ray meets a collider or a UI panel; the real room
        // is live depth with no colliders, so there the line ran on into the distance and there was no ring. This
        // gives the room the same look: a copy of the ray's own MRTK ring on the surface, and the ray's own line
        // cut at it with MRTK's "on a target" colours.
        sealed class RoomPointer
        {
            readonly MRTKRayInteractor ray;
            readonly MRTKLineVisual line;
            readonly LineRenderer lineRenderer;
            readonly GameObject ring;
            readonly IReticleVisual ringVisual;
            Vector3[] points = new Vector3[0];

            public RoomPointer(MRTKRayInteractor ray)
            {
                this.ray = ray;
                line = ray.GetComponentInChildren<MRTKLineVisual>(true);
                lineRenderer = line != null ? line.GetComponent<LineRenderer>() : null;
                var reticle = ray.GetComponentInChildren<MRTKRayReticleVisual>(true);
                if (reticle == null || reticle.Reticle == null) return;
                var source = reticle.Reticle;
                ring = UnityEngine.Object.Instantiate(source);
                ring.name = "Room Reticle";
                ring.transform.localScale = source.transform.lossyScale;
                ringVisual = ring.GetComponentInChildren<IReticleVisual>(true);
                ring.SetActive(false);
            }

            public void Show(Vector3 at)
            {
                if (ring == null) return;
                var head = Camera.main;
                var normal = head != null ? (head.transform.position - at).normalized : -Origin(ray).forward;
                ring.transform.SetPositionAndRotation(at, Quaternion.LookRotation(normal, Vector3.up));
                if (!ring.activeSelf) ring.SetActive(true);
                // Lets the ring shrink with the pinch, as it does on a button.
                ringVisual?.UpdateVisual(new ReticleVisualUpdateArgs(ray, at, normal));
            }

            public void Hide() { if (ring != null && ring.activeSelf) ring.SetActive(false); }

            public void EndLineAt(Vector3 end)
            {
                if (lineRenderer == null || !lineRenderer.enabled || lineRenderer.positionCount < 2) return;
                int count = lineRenderer.positionCount;
                if (points.Length != count) points = new Vector3[count];
                var start = lineRenderer.GetPosition(0);
                for (int i = 0; i < count; i++) points[i] = Vector3.Lerp(start, end, i / (count - 1f));
                lineRenderer.SetPositions(points);
                lineRenderer.colorGradient = line.ValidColorGradient;
            }

            public void Destroy() { if (ring != null) UnityEngine.Object.Destroy(ring); }
        }

        static void Face(Transform target)
        {
            var viewer = Camera.main;
            if (viewer == null) return;
            var facing = target.position - viewer.transform.position;
            facing.y = 0;
            if (facing.sqrMagnitude > 1e-6f) target.rotation = Quaternion.LookRotation(facing);
        }
    }
}
