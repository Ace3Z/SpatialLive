using System;
using System.Collections.Generic;
using SpatialLive.Positioning;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;

namespace SpatialLive.Capture
{
    // Asking about an object without a window, two ways only for now (PinchSelect hands both over through
    // CaptureDemo.RoomPinch / RoomVoice):
    //   point at an object and pinch       a point prompt on it (SAM 3 on a photo)
    //   hold the pinch and ask             3D grounding over what the headset has seen (RoomGrounding), never SAM 3
    //                                      on its own
    // The Box, Area and Text modes below are not reachable: there is no mode picker any more (no wheel under the
    // view, no X / Tab). Their code stays so a mode can come back by setting Current.
    // Everything found is selected in CaptureDemo; RoomGrounding then makes each a marked object like an asked one (brackets,
    // card, tracked live), or focuses the marked object it already is.
    // In the editor simulation a plain click on the room is a quick pinch.
    public sealed class RoomPrompting : MonoBehaviour
    {
        public enum Mode { Point, Box, Area, Text }
        const float CloseAreaMetres = .08f;
        const int MaxAreaPoints = 12;

        public Mode Current { get; private set; } = Mode.Point;
        public HeadUpDisplay Hud;
        public RoomGrounding Grounding;
        public bool Waiting => waiting;

        CaptureDemo demo;
        ObjectPositioning positioning;
        readonly List<Vector3> points = new List<Vector3>();
        readonly List<Transform> dots = new List<Transform>();
        LineRenderer outline;
        bool waiting;
        Material dotMaterial;
        TextPromptPanel textPanel;

        static bool Simulated => Application.isEditor && QuestSimulation.Enabled;

        void Awake()
        {
            demo = GetComponent<CaptureDemo>();
            positioning = GetComponent<ObjectPositioning>();
            // In the simulator MRTK also turns a plain click into a hand pinch on the room; this class handles the
            // click itself, so that echo (a moment later) is dropped — it reopened Text mode after clicking a button.
            demo.RoomPinch = point => Simulated && Time.unscaledTime - lastMousePress < 1f || OnPinch(point);
            demo.RoomVoice = OnVoice;
            demo.RoomDrawing = () => Current == Mode.Box || Current == Mode.Area;
            textPanel = gameObject.AddComponent<TextPromptPanel>();
            textPanel.Submitted += AskText;
            demo.RoomVoiceBlocked = () => points.Count > 0;
            demo.RoomDrag = OnDrag;
            demo.RoomDragEnd = OnDragEnd;
            demo.SelectionChanged += OnSelectionChanged;
            var material = Resources.Load<Material>("PanelMarker");
            if (material != null) dotMaterial = new Material(material) { color = UiStyle.Select };
            outline = new GameObject("Prompt outline").AddComponent<LineRenderer>();
            outline.sharedMaterial = dotMaterial;
            outline.widthMultiplier = .004f;
            outline.positionCount = 0;
        }

        void OnDestroy()
        {
            if (demo != null)
            {
                demo.RoomPinch = null;
                demo.RoomVoice = null;
                demo.RoomDrawing = demo.RoomVoiceBlocked = null;
                demo.RoomDrag = null;
                demo.RoomDragEnd = null;
                demo.SelectionChanged -= OnSelectionChanged;
            }
            ClearPoints();
            if (outline != null) Destroy(outline.gameObject);
        }

        // What to do now, for the hint line.
        public string Hint
        {
            get
            {
                switch (Current)
                {
                    case Mode.Text: return Act + " anywhere to type a name or a question";
                    case Mode.Box: return points.Count == 0 ? Drag + " from corner to corner" : Act + " the opposite corner";
                    case Mode.Area: return points.Count == 0 ? Drag + " around the object"
                        : points.Count < 3 ? Act + " more points around it" : Act + " the first dot to finish";
                    default: return IdleHint;
                }
            }
        }

        // The standing tip when nothing else is going on (the hint line fades it, HeadUpDisplay).
        public static string IdleHint => Simulated ? "Click an object" : "Pinch an object  ·  hold to ask about the room";

        static string Act => Simulated ? "Click" : "Pinch";
        static string Drag => Simulated ? "Drag" : "Pinch and drag";

        // ---- input ----

        // Editor simulation: a plain click is a quick pinch, a drag in Box or Area mode draws.
        bool mouseDown, mouseDragging;
        float lastMousePress = float.NegativeInfinity;
        Vector2 mouseFrom;
        Vector3? mousePoint;

        void Update()
        {
            if (!Simulated || Mouse.current == null) return;
            var position = Mouse.current.position.ReadValue();
            var button = Mouse.current.leftButton;
            if (button.wasPressedThisFrame)
            {
                // Space / Shift + click drive MRTK's simulated hands; a plain click is a pinch on the room.
                var keyboard = Keyboard.current;
                if (keyboard != null && (keyboard.spaceKey.isPressed || keyboard.leftShiftKey.isPressed)) return;
                lastMousePress = Time.unscaledTime;
                if (OverUi(position))
                {
                    Debug.Log("Quest simulation: click on UI: " + uiHits[0].gameObject.name + " in " + uiHits[0].gameObject.transform.root.name);
                    return;
                }
                mouseDown = true;
                mouseDragging = false;
                mouseFrom = position;
                mousePoint = RoomPoint(position, out string what);
                Debug.Log($"Quest simulation: click on the room at {what} ({Current} mode)");
                return;
            }
            if (!mouseDown) return;
            if (button.isPressed)
            {
                if (Current == Mode.Point || Current == Mode.Text || (!mouseDragging && Vector2.Distance(position, mouseFrom) < 8)) return;
                if (!mouseDragging && mousePoint.HasValue) OnDrag(mousePoint.Value);
                mouseDragging = true;
                if (RoomPoint(position, out _) is Vector3 point) OnDrag(point);
                return;
            }
            mouseDown = false;
            if (mouseDragging) OnDragEnd(); else OnPinch(mousePoint);
        }

        static Vector3? RoomPoint(Vector2 screen, out string what)
        {
            what = "nothing";
            var head = Camera.main;
            if (head == null || !Physics.Raycast(head.ScreenPointToRay(screen), out var hit, 20)) return null;
            what = hit.collider.name;
            return hit.point;
        }

        // ---- drawing by dragging ----

        bool drawing;

        void OnDrag(Vector3 point)
        {
            if (waiting) return;
            if (!drawing) { ClearPoints(); drawing = true; }
            if (Current == Mode.Box)
            {
                // The first point and the latest: two opposite corners.
                if (points.Count < 2) AddPoint(point);
                else { points[1] = point; dots[1].position = point; outline.SetPosition(1, point); }
                return;
            }
            if (points.Count == 0 || Vector3.Distance(points[points.Count - 1], point) > .02f) AddPoint(point, dot: points.Count == 0);
        }

        void OnDragEnd()
        {
            if (!drawing) return;
            drawing = false;
            if (Current == Mode.Box && points.Count == 2)
            {
                Vector3 a = points[0], b = points[1];
                Ask(frame => PixelAt(frame, a) is int[] pa && PixelAt(frame, b) is int[] pb
                    ? SegmentationPrompt.FromCorners(pa, pb) : null, "the box", (a + b) / 2);
            }
            else if (Current == Mode.Area && points.Count >= 3)
            {
                // A drawn path can have many points; the server needs only the outline's shape.
                var corners = Thin(points, 24);
                outline.loop = true;
                var centre = Vector3.zero;
                foreach (var corner in corners) centre += corner / corners.Count;
                Ask(frame => AreaPrompt(frame, corners), "the area", centre);
            }
            else { ClearPoints(); Hud?.Flash("Draw a bit larger", 2.5f); }
        }

        static List<Vector3> Thin(List<Vector3> path, int most)
        {
            if (path.Count <= most) return new List<Vector3>(path);
            var thinned = new List<Vector3>();
            for (int i = 0; i < most; i++) thinned.Add(path[i * path.Count / most]);
            return thinned;
        }

        static readonly List<RaycastResult> uiHits = new List<RaycastResult>();

        static bool OverUi(Vector2 position)
        {
            if (EventSystem.current == null) return false;
            uiHits.Clear();
            EventSystem.current.RaycastAll(new PointerEventData(EventSystem.current) { position = position }, uiHits);
            // The rig's physics raycaster also reports the room's walls and furniture: those are not UI.
            uiHits.RemoveAll(hit => hit.module is PhysicsRaycaster || hit.module is Physics2DRaycaster);
            return uiHits.Count > 0;
        }

        bool OnPinch(Vector3? point)
        {
            if (waiting) { Hud?.Flash("Still looking at the last one…"); return true; }
            if (Current == Mode.Text) { textPanel.Open(); return true; }
            if (!point.HasValue) { Hud?.Flash("Aim at an object, then " + Act.ToLower()); return true; }
            var at = point.Value;
            switch (Current)
            {
                case Mode.Point:
                    // A mock answer has no mask of this room; its object stands where the pinch aimed.
                    if (Grounding != null) Grounding.PinchedAt = at;
                    Ask(frame => PixelAt(frame, at) is int[] pixel ? new SegmentationPrompt { kind = "point", point_px = pixel } : null,
                        "that object", at);
                    break;
                case Mode.Box:
                    AddPoint(at);
                    if (points.Count == 2)
                    {
                        Vector3 a = points[0], b = points[1];
                        Ask(frame => PixelAt(frame, a) is int[] pa && PixelAt(frame, b) is int[] pb
                            ? SegmentationPrompt.FromCorners(pa, pb) : null, "the box", (a + b) / 2);
                    }
                    break;
                case Mode.Area:
                    if (points.Count >= 3 && Vector3.Distance(at, points[0]) < CloseAreaMetres || points.Count >= MaxAreaPoints)
                    {
                        var corners = new List<Vector3>(points);
                        var centre = Vector3.zero;
                        foreach (var corner in corners) centre += corner / corners.Count;
                        Ask(frame => AreaPrompt(frame, corners), "the area", centre);
                    }
                    else AddPoint(at);
                    break;
            }
            return true;
        }

        bool OnVoice(string question, Vector3? aim)
        {
            ClearPoints();
            if (Grounding == null) return false;
            Grounding.Ask(question, aim);
            return true;
        }

        void AskText(string words)
        {
            ClearPoints();
            Ask(frame => SegmentationPrompt.FromText(words), "“" + words + "”", null);
        }

        // ---- asking ----

        void Ask(Func<CapturedFrame, SegmentationPrompt> promptFor, string what, Vector3? aim)
        {
            int[] preferred = null;
            bool started = demo.CaptureAndSegment(frame =>
                {
                    if (aim.HasValue) preferred = PixelAt(frame, aim.Value);
                    return promptFor(frame);
                },
                message => { waiting = false; ClearPoints(); Hud?.Flash(message, 4); },
                () => preferred, null, Decide);
            if (!started) { Hud?.Flash("The camera is not ready yet"); ClearPoints(); return; }
            waiting = true;
            Hud?.Flash("Finding " + what + "…", 60);
        }

        int[] PixelAt(CapturedFrame frame, Vector3 point)
        {
            var orientation = positioning != null ? positioning.orientation : ImageOrientation.Native;
            if (!CameraModel.TryCreate(frame.Metadata, orientation, out var camera, out string reason))
            { Debug.LogWarning("Room prompt: no camera model for this photo: " + reason); return null; }
            if (!camera.TryProject(point, out var pixel)) return null;
            return new[] { Mathf.Clamp(Mathf.RoundToInt(pixel.x), 0, camera.Width - 1), Mathf.Clamp(Mathf.RoundToInt(pixel.y), 0, camera.Height - 1) };
        }

        SegmentationPrompt AreaPrompt(CapturedFrame frame, List<Vector3> corners)
        {
            var polygon = new List<int>();
            foreach (var corner in corners)
            {
                var pixel = PixelAt(frame, corner);
                if (pixel == null) return null;
                polygon.Add(pixel[0]);
                polygon.Add(pixel[1]);
            }
            return new SegmentationPrompt { kind = "polygon", polygon_xy = polygon.ToArray() };
        }

        // ---- answers ----

        // An answer: everything found is marked (no picking one). Pointing marks only the object under the pinch.
        // Pinching an object already marked only focuses it (RoomGrounding decides, once positioning has measured the pinch).
        // Marked tells History about each object.
        public event Action<InferenceResult, DetectionInstance> Marked;

        public void Decide(InferenceResult result, int preferredId)
        {
            waiting = false;
            ClearPoints();
            var targets = new List<DetectionInstance>();
            foreach (var instance in result.Response.instances)
                if (preferredId <= 0 || instance.instance_id == preferredId) targets.Add(instance);
            string kind = result.SubmittedInput == null ? "text" : result.SubmittedInput.kind;
            foreach (var instance in targets)
            {
                Marked?.Invoke(result, instance);
                demo.SelectInstanceId(instance.instance_id);
            }
            string name = ObjectNames.Of(targets.ToArray(), kind);
            Hud?.Flash(targets.Count == 0 ? "Nothing found"
                : targets.Count == 1 ? Capitalise(name) + " marked" : $"{targets.Count} {Plural(name)} marked", 3);
        }

        void OnSelectionChanged(InstanceSelectionContext selection) { if (selection != null) waiting = false; }

        static string Plural(string word) => word.EndsWith("s") ? word : word + "s";

        // ---- feedback while drawing ----

        void AddPoint(Vector3 at, bool dot = true)
        {
            points.Add(at);
            outline.positionCount = points.Count;
            outline.SetPositions(points.ToArray());
            outline.loop = false;
            if (dotMaterial == null || !dot) return;
            var marker = GameObject.CreatePrimitive(PrimitiveType.Sphere).transform;
            Destroy(marker.GetComponent<Collider>());
            marker.name = "Prompt point";
            marker.localScale = Vector3.one * .022f;
            marker.position = at;
            marker.GetComponent<Renderer>().sharedMaterial = dotMaterial;
            dots.Add(marker);
        }

        void ClearPoints()
        {
            points.Clear();
            foreach (var dot in dots) if (dot != null) Destroy(dot.gameObject);
            dots.Clear();
            if (outline != null) outline.positionCount = 0;
        }

        static string Capitalise(string text) =>
            string.IsNullOrEmpty(text) ? "Object" : char.ToUpper(text[0]) + text.Substring(1);
    }
}
