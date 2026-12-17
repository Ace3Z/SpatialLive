using System;
using System.Collections;
using System.Collections.Generic;
using Unity.XR.CoreUtils;
using UnityEngine;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;
using SpatialLive.Capture;
#if UNITY_ANDROID && !UNITY_EDITOR
using UnityEngine.Android;
#endif

namespace SpatialLive.Positioning
{
    // Places a property panel for each instance selected in the app: anchor and sample rays from
    // the capture's camera pose, marched through the depth recorded with that photo (live
    // Meta depth ray casts as a fallback), median depth, then a spatial anchor for the card.
    // Panels stay when the user moves on to another capture, so several objects can be
    // labelled in one session; Undo removes the panel its selection made, Clear panels all.
    // It attaches itself to the capture demo at runtime, so it needs no scene edits.
    // In the in-room UI (QuestUi) it makes no panels: RoomGrounding marks a pinched object like an asked one and
    // only asks this for the measure (Measure).
    public sealed class ObjectPositioning : MonoBehaviour
    {
        [Tooltip("How the uploaded JPEG relates to the native sensor image. Verify on the headset.")]
        public ImageOrientation orientation = ImageOrientation.Native;
        [Min(1)] public float depthTimeoutSeconds = 15;
        [Min(1)] public int minDepthHits = 3;
        [Tooltip("Depth used before measuring and for previews without a camera pose.")]
        [Min(0.3f)] public float previewDepth = 2;
        public float previewVerticalFov = 70;
        [Min(1)] public int pointTestRingPx = 6;
        [Tooltip("Label pixels dropped at the mask edge before its depth is drawn and boxed.")]
        [Min(0)] public int maskErodePx = 6;
        const string ScenePermission = "com.oculus.permission.USE_SCENE";
        const string Measuring = "Measuring...";
        // One per selected instance, keyed by capture, request and instance ID.
        sealed class PlacedObject
        {
            public string Key;
            public InstanceSelectionContext CreatedBy;
            public PropertyPanel Panel;
            public InstanceOverlay Overlay;
            public ARAnchor CardAnchor;
            public Coroutine Locating;
            public int Version;
            public bool Measured;
        }

        CaptureDemo demo;
        CaptureDepthRecorder recorder;
        Font font;
        ARRaycastManager raycasts;
        bool permissionRequested;
        int overlaysMade;
        // The server's label PNG for the latest response, decoded once for all of its instances.
        string labelsRequestId;
        byte[] labelsTopDown;
        int labelsWidth, labelsHeight;
        readonly List<PlacedObject> placed = new List<PlacedObject>();
        readonly List<ARRaycastHit> hits = new List<ARRaycastHit>();
        readonly List<string> rayDistances = new List<string>();

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void AttachToCaptureDemo()
        {
            var demo = FindFirstObjectByType<CaptureDemo>();
            if (demo != null && demo.GetComponent<ObjectPositioning>() == null) demo.gameObject.AddComponent<ObjectPositioning>();
        }

        void Awake()
        {
            demo = GetComponent<CaptureDemo>();
            recorder = GetComponent<CaptureDepthRecorder>();
            if (recorder == null) recorder = gameObject.AddComponent<CaptureDepthRecorder>();
            if (GetComponent<PinchSelect>() == null) gameObject.AddComponent<PinchSelect>();
            font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        }

        void OnEnable()
        {
            if (demo == null) return;
            demo.SelectionChanged += OnSelectionChanged;
            demo.SelectionUndone += OnSelectionUndone;
            demo.ClearPanelsRequested += ClearPanels;
            demo.ShowCardsChanged += ShowCards;
            ShowCards(demo.ShowCards);
        }

        void OnDisable()
        {
            if (demo == null) return;
            demo.SelectionChanged -= OnSelectionChanged;
            demo.SelectionUndone -= OnSelectionUndone;
            demo.ClearPanelsRequested -= ClearPanels;
            demo.ShowCardsChanged -= ShowCards;
        }

        static void ShowCards(bool show) => PropertyPanel.ShowCard = show;

        void OnDestroy() => ClearPanels();

        // The server names a point, box or area answer after the prompt kind unless words came with it,
        // so a spoken "box" is a name but a drawn box is not.
        static bool IsNamed(SegmentationPrompt input, string prompt) =>
            input == null || input.kind == "text" || prompt != (input.kind == "polygon" ? "area" : input.kind);

        static string KeyOf(InstanceSelectionContext selection) =>
            $"{selection.PredictionFrame.Metadata.capture_id}/{selection.Result.Response.request_id}/{selection.Instance.instance_id}";

        // A new instance gets its own panel. Selecting one that already has a panel retries it
        // only when it was not measured; a null selection (new capture or result) keeps them all.
        void OnSelectionChanged(InstanceSelectionContext selection)
        {
            if (selection == null) return;
            // The in-room UI marks a pinched object like an asked one (RoomGrounding, which measures it with
            // Measure below), so there is no still card of our own there.
            if (demo.InRoomUi) return;
            string key = KeyOf(selection);
            var item = placed.Find(candidate => candidate.Key == key);
            if (item == null)
            {
                item = new PlacedObject { Key = key, CreatedBy = selection, Panel = PropertyPanel.Create(font) };
                var created = item;
                item.Panel.RemoveRequested = () => demo.RemoveObject(created.CreatedBy);
                placed.Add(item);
                demo.SetPanelCount(placed.Count);
            }
            else if (item.Measured) return;
            if (item.Locating != null) StopCoroutine(item.Locating);
            item.Version++;
            RemoveCardAnchor(item);
            RemoveOverlay(item);
            item.Locating = StartCoroutine(Locate(item, selection));
        }

        // Re-selecting an instance makes a new context, so undoing that keeps the original panel.
        void OnSelectionUndone(InstanceSelectionContext undone)
        {
            var item = placed.Find(candidate => ReferenceEquals(candidate.CreatedBy, undone));
            if (item != null) Remove(item);
        }

        public void ClearPanels()
        {
            while (placed.Count > 0) Remove(placed[placed.Count - 1]);
        }

        void Remove(PlacedObject item)
        {
            if (item.Locating != null) StopCoroutine(item.Locating);
            item.Locating = null;
            item.Version++;
            RemoveCardAnchor(item);
            RemoveOverlay(item);
            if (item.Panel != null) Destroy(item.Panel.gameObject);
            placed.Remove(item);
            if (demo != null) demo.SetPanelCount(placed.Count);
        }

        IEnumerator Locate(PlacedObject item, InstanceSelectionContext selection)
        {
            var panel = item.Panel;
            var instance = selection.Instance;
            var frame = selection.PredictionFrame;
            bool pointTest = false;
            // Until the server is live, mock results describe the chair example, not this room.
            // A Point prompt on a real capture still gives a real pixel to measure.
            var input = selection.Result.SubmittedInput;
            var live = demo.CurrentFrame;
            if (selection.IsMock && input != null && input.kind == "point" && live != null &&
                live.Metadata.camera_pose_valid && input.IsValid(live.Metadata.image_width, live.Metadata.image_height))
            {
                instance = PlacementSolver.PointTestInstance(input.point_px, live.Metadata.image_width,
                    live.Metadata.image_height, pointTestRingPx);
                frame = live;
                pointTest = true;
            }
            panel.SetInstance(instance, selection.IsMock && !pointTest, pointTest || IsNamed(input, instance.prompt));
            var anchor = PlacementSolver.Anchor(instance);
            if (!CameraModel.TryCreate(frame.Metadata, orientation, out var camera, out string reason))
            {
                ShowPreview(panel, anchor, frame.Metadata, selection.IsMock
                    ? "Preview only: the mock example has no camera pose. Use Point on a real capture to test." : "Preview only: " + reason);
                yield break;
            }
            panel.SetPlacement(camera.WorldPointAtDepth(anchor, previewDepth), null, "Reading captured depth...", Measuring);
            string prefix = pointTest ? "Point test, " : "";
            // First choice: the depth recorded with the photo, through the capture anchor.
            var record = recorder.Find(frame.Metadata.capture_id);
            float recordDeadline = Time.realtimeSinceStartup + 3;
            while (record != null && record.Pending && Time.realtimeSinceStartup < recordDeadline) yield return null;
            if (record != null && record.Depth != null)
            {
                camera = camera.WithPose(record.RgbWorld);
                var depthPose = record.DepthWorld;
                LogCamera(frame.Metadata, camera, anchor);
                rayDistances.Clear();
                var captured = PlacementSolver.Solve(camera, instance, ray => CapturedDepth(record.Depth, depthPose, ray), minDepthHits);
                LogDepthCheck(record.Depth, depthPose, camera.WorldRay(anchor));
                if (captured.Measured)
                {
                    Place(item, instance, frame, captured, prefix + "captured depth");
                    // A mock's label PNG shows the chair example, not this capture.
                    if (!selection.IsMock) ShowShape(item, selection, camera, record.Depth, depthPose);
                    yield break;
                }
                Debug.LogWarning($"SpatialLive positioning: captured depth missed {instance.prompt}: {captured.Hits}/{captured.Rays} hits, " +
                    $"ray distances [{string.Join(", ", rayDistances)}]; trying live depth.");
            }
            else
            {
                LogCamera(frame.Metadata, camera, anchor);
                Debug.LogWarning($"SpatialLive positioning: no captured depth for {frame.Metadata.capture_id}: " +
                    (record == null ? "not recorded. " + recorder.Status : record.Pending ? "still reading." : record.Failure) + " Trying live depth.");
            }
            // Fallback: live depth, which only covers where the user is looking now.
            panel.SetStatus("Measuring live depth...", Measuring);
            float deadline = Time.realtimeSinceStartup + depthTimeoutSeconds;
            while (true)
            {
                string waiting;
                // Visitors see what they can act on; the ray counts stay in the dev status.
                bool raycasting = EnsureRaycasts(out waiting);
                string demoWaiting = waiting.StartsWith("Allow") ? waiting : Measuring;
                if (raycasting)
                {
                    rayDistances.Clear();
                    var placement = PlacementSolver.Solve(camera, instance, RaycastDepth, minDepthHits);
                    if (placement.Measured)
                    {
                        Place(item, instance, frame, placement, prefix + "live depth");
                        yield break;
                    }
                    waiting = $"Look toward the object to measure it ({placement.Hits} of {placement.Rays} rays hit).";
                    demoWaiting = "Look toward the object to measure it.";
                }
                if (Time.realtimeSinceStartup > deadline)
                {
                    panel.SetStatus("No depth found. " + waiting + " Select the object again to retry.",
                        "Couldn't measure it. Look toward the object and select it again.");
                    Debug.LogWarning($"SpatialLive positioning: depth timeout: {waiting} Ray distances [{string.Join(", ", rayDistances)}]");
                    yield break;
                }
                panel.SetStatus(waiting, demoWaiting);
                yield return new WaitForSeconds(0.2f);
            }
        }

        void Place(PlacedObject item, DetectionInstance instance, CapturedFrame frame, Placement placement, string source)
        {
            item.Measured = true;
            item.Panel.SetPlacement(placement.Point, placement,
                $"{char.ToUpper(source[0]) + source.Substring(1)}: {placement.Hits} of {placement.Rays} rays hit, depth {placement.Depth:0.00} m");
            Debug.Log($"SpatialLive positioning: placed {instance.prompt} #{instance.instance_id} at {placement.Point:F3} from {source}, " +
                $"depth {placement.Depth:F3} m, {placement.Hits}/{placement.Rays} hits, capture {frame.Metadata.capture_id}, " +
                $"ray distances [{string.Join(", ", rayDistances)}]");
            AnchorCard(item, placement.Point);
        }

        // What Measure found out about a pinched object, for the in-room UI's marked object (RoomGrounding).
        public sealed class Measurement
        {
            public bool HasCamera;
            // The photo's camera, at the pose its depth was recorded with when there is one.
            public CameraModel Camera;
            // The instance in the server's label PNG; null without one.
            public InstanceMask Mask;
            // The mask laid over depth (the points the box is fitted to), in world metres; without a mask or captured
            // depth, the live-depth hits through the server's sample pixels. Empty when nothing was measured.
            public readonly List<Vector3> Points = new List<Vector3>();
            public Placement? Placement;
            // The fitted upright box as width, height, depth across the photo's view (PropertyPanel.SetBoxSize).
            public Vector3? BoxSize;
            // The largest depth of Points along the photo's axis (the object's back), +infinity when unknown.
            public float Farthest = float.PositiveInfinity;
            // How it was measured, or why it was not: for the card's developer line and the log.
            public string Source = "";
        }

        // More points add little to finding the object again and cost every try (LiveAsk projects them all).
        const int MaxMeasuredPoints = 3000;

        // The same measuring as a pinched object's card (Locate, ShowShape), without a card: the depth recorded
        // with the photo first, live depth for a few seconds as the fallback.
        public IEnumerator Measure(InstanceSelectionContext selection, Action<Measurement> done)
        {
            var result = new Measurement();
            var instance = selection.Instance;
            var frame = selection.PredictionFrame;
            // A mock's label PNG and pixels describe the chair example, not this room.
            if (selection.IsMock) { result.Source = "mock answer, not measured"; done(result); yield break; }
            if (!CameraModel.TryCreate(frame.Metadata, orientation, out var camera, out string reason))
            { result.Source = "not measured: " + reason; done(result); yield break; }
            result.HasCamera = true;
            result.Camera = camera;
            result.Mask = LoadMask(selection.Result.Response, instance.instance_id);
            var hits = new List<Vector3>();
            var record = recorder.Find(frame.Metadata.capture_id);
            float recordDeadline = Time.realtimeSinceStartup + 3;
            while (record != null && record.Pending && Time.realtimeSinceStartup < recordDeadline) yield return null;
            if (record != null && record.Depth != null)
            {
                camera = camera.WithPose(record.RgbWorld);
                result.Camera = camera;
                var depthPose = record.DepthWorld;
                rayDistances.Clear();
                var placement = PlacementSolver.Solve(camera, instance, ray => Hit(ray, CapturedDepth(record.Depth, depthPose, ray), hits), minDepthHits);
                if (placement.Measured) result.Placement = placement;
                if (result.Mask != null)
                {
                    var surface = ObjectSurface.Build(record.Depth, depthPose, camera, result.Mask, maskErodePx);
                    int step = Mathf.Max(1, Mathf.CeilToInt(surface.Points.Count / (float)MaxMeasuredPoints));
                    for (int i = 0; i < surface.Points.Count; i += step) result.Points.Add(surface.Points[i]);
                    if (BoxFitter.TryFit(surface.Points, out var box)) result.BoxSize = box.SizeAcross(camera.Rotation * Vector3.forward);
                }
                if (result.Points.Count == 0 && placement.Measured) result.Points.AddRange(hits);
                result.Source = "captured depth";
            }
            float deadline = Time.realtimeSinceStartup + 3;
            while (result.Points.Count == 0 && Time.realtimeSinceStartup < deadline)
            {
                if (EnsureRaycasts(out _))
                {
                    hits.Clear();
                    rayDistances.Clear();
                    var placement = PlacementSolver.Solve(camera, instance, ray => Hit(ray, RaycastDepth(ray), hits), minDepthHits);
                    if (placement.Measured)
                    {
                        result.Placement = placement;
                        result.Points.AddRange(hits);
                        result.Source = "live depth";
                        break;
                    }
                }
                yield return new WaitForSeconds(0.2f);
            }
            if (result.Points.Count == 0) result.Source = "no depth found";
            else
            {
                result.Farthest = float.NegativeInfinity;
                foreach (var point in result.Points) result.Farthest = Mathf.Max(result.Farthest, camera.DepthOf(point));
            }
            Debug.Log($"SpatialLive positioning: measured {instance.prompt} #{instance.instance_id} from {result.Source}: {result.Points.Count} points, " +
                $"box {(result.BoxSize.HasValue ? result.BoxSize.Value.ToString("F2") : "none")}, " +
                $"surface point {(result.Placement.HasValue ? result.Placement.Value.Point.ToString("F3") : "none")}");
            done(result);
        }

        static float? Hit(Ray ray, float? distance, List<Vector3> hits)
        {
            if (distance.HasValue && distance.Value > 0) hits.Add(ray.GetPoint(distance.Value));
            return distance;
        }

        // The card's own anchor keeps it on the object; it replaces any earlier anchor of this card.
        async void AnchorCard(PlacedObject item, Vector3 point)
        {
            int version = ++item.Version;
            RemoveCardAnchor(item);
            var anchors = recorder.Anchors;
            if (anchors == null || anchors.subsystem == null || !anchors.subsystem.running)
            { Debug.Log("SpatialLive positioning: card not anchored: anchors are not running."); return; }
            var result = await anchors.TryAddAnchorAsync(new Pose(point, Quaternion.identity));
            if (!result.status.IsSuccess() || result.value == null)
            { Debug.LogWarning($"SpatialLive positioning: card not anchored: {result.status.statusCode}."); return; }
            if (version != item.Version || this == null || !placed.Contains(item)) { anchors.TryRemoveAnchor(result.value); return; }
            item.CardAnchor = result.value;
            item.Panel.AttachTo(item.CardAnchor.transform);
            if (item.Overlay != null) item.Overlay.AttachTo(item.CardAnchor.transform);
            Debug.Log($"SpatialLive positioning: card anchored {item.CardAnchor.trackableId} at {item.CardAnchor.transform.position:F3}");
        }

        void RemoveCardAnchor(PlacedObject item)
        {
            if (item.CardAnchor != null && recorder != null && recorder.Anchors != null) recorder.Anchors.TryRemoveAnchor(item.CardAnchor);
            item.CardAnchor = null;
        }

        // The captured depth inside the instance's mask, drawn as a skin, and the upright box
        // fitted to it. Needs the server's label PNG; without it the panel alone stays.
        void ShowShape(PlacedObject item, InstanceSelectionContext selection, CameraModel camera, DepthSnapshot depth, Pose depthPose)
        {
            RemoveOverlay(item);
            var mask = LoadMask(selection.Result.Response, selection.Instance.instance_id);
            if (mask == null) { Debug.LogWarning("SpatialLive positioning: no label mask in this response; showing the panel only."); return; }
            var surface = ObjectSurface.Build(depth, depthPose, camera, mask, maskErodePx);
            bool boxed = BoxFitter.TryFit(surface.Points, out var box);
            // Golden-ratio hues keep each object's colour apart from the previous ones.
            var colour = Color.HSVToRGB(overlaysMade++ * 0.618034f % 1, 0.7f, 1);
            item.Overlay = InstanceOverlay.Create(surface, boxed ? box : (YawBox?)null, colour);
            // The card's anchor request may already have finished; otherwise AnchorCard attaches the overlay.
            if (item.CardAnchor != null) item.Overlay.AttachTo(item.CardAnchor.transform);
            if (boxed) item.Panel.SetBoxSize(box.SizeAcross(camera.Rotation * Vector3.forward));
            Debug.Log($"SpatialLive positioning: shape {selection.Instance.prompt} #{selection.Instance.instance_id}: {surface.Points.Count} depth points, " +
                $"{surface.Triangles.Count / 3} triangles; " +
                (boxed ? $"box at {box.Center:F3}, size {box.Size:F3} m, yaw {box.YawRadians * Mathf.Rad2Deg:F0} deg" : "too few points for a box"));
        }

        InstanceMask LoadMask(InferenceResponse response, int instanceId)
        {
            if (string.IsNullOrEmpty(response.label_png_b64)) return null;
            if (labelsRequestId != response.request_id)
            {
                labelsRequestId = response.request_id;
                labelsTopDown = null;
                var texture = new Texture2D(2, 2, TextureFormat.RGBA32, false, true);
                try
                {
                    if (texture.LoadImage(Convert.FromBase64String(response.label_png_b64)))
                    {
                        int width = texture.width, height = texture.height;
                        var pixels = texture.GetPixels32();
                        // Texture rows run bottom-up; the mask's run top-down, like the photo.
                        var labels = new byte[pixels.Length];
                        for (int row = 0; row < height; row++)
                            for (int column = 0; column < width; column++)
                                labels[row * width + column] = pixels[(height - 1 - row) * width + column].r;
                        labelsTopDown = labels; labelsWidth = width; labelsHeight = height;
                    }
                }
                catch (FormatException exception) { Debug.LogWarning("SpatialLive positioning: label PNG unreadable: " + exception.Message); }
                finally { Destroy(texture); }
            }
            return labelsTopDown == null ? null : new InstanceMask(labelsTopDown, labelsWidth, labelsHeight, instanceId);
        }

        void RemoveOverlay(PlacedObject item)
        {
            if (item.Overlay != null) Destroy(item.Overlay.gameObject);
            item.Overlay = null;
        }

        float? CapturedDepth(DepthSnapshot depth, Pose depthPose, Ray ray)
        {
            float? distance = depth.Raycast(depthPose, ray);
            rayDistances.Add(distance.HasValue ? distance.Value.ToString("F2") : "miss");
            return distance;
        }

        // Compares the anchor ray against the same depth with rows flipped and against live depth.
        void LogDepthCheck(DepthSnapshot depth, Pose depthPose, Ray ray)
        {
            string Format(float? value) => value.HasValue ? value.Value.ToString("F2") : "miss";
            float? live = null;
            if (EnsureRaycasts(out _) && raycasts.Raycast(ray, hits, TrackableType.Depth) && hits.Count > 0) live = hits[0].distance;
            Debug.Log($"SpatialLive positioning: depth check, anchor ray: captured {Format(depth.Raycast(depthPose, ray))}, " +
                $"rows flipped {Format(depth.FlippedRows().Raycast(depthPose, ray))}, live now {Format(live)}");
        }

        void ShowPreview(PropertyPanel panel, Vector2 anchor, CaptureMetadata metadata, string message)
        {
            var viewer = Camera.main != null ? Camera.main.transform : transform;
            int width = Mathf.Max(1, metadata.image_width), height = Mathf.Max(1, metadata.image_height);
            var nominal = CameraModel.Nominal(width, height, viewer.position, viewer.rotation, previewVerticalFov);
            panel.SetPlacement(nominal.WorldPointAtDepth(anchor, previewDepth), null, message, "Position is approximate.");
        }

        // Meta depth ray casts need the scene permission before the manager starts.
        bool EnsureRaycasts(out string status)
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            if (!Permission.HasUserAuthorizedPermission(ScenePermission))
            {
                if (!permissionRequested) { permissionRequested = true; Permission.RequestUserPermission(ScenePermission); }
                status = "Allow spatial data access to measure distance.";
                return false;
            }
            if (raycasts == null)
            {
                var origin = FindFirstObjectByType<XROrigin>();
                if (origin == null) { status = "No XR Origin found for depth ray casts."; return false; }
                raycasts = origin.GetComponent<ARRaycastManager>();
                if (raycasts == null) raycasts = origin.gameObject.AddComponent<ARRaycastManager>();
                raycasts.enabled = true;
            }
            if (raycasts.subsystem == null || !raycasts.subsystem.running) { status = "Starting depth ray casts..."; return false; }
            status = "";
            return true;
#else
            status = "Depth ray casts need the Quest build.";
            return false;
#endif
        }

        float? RaycastDepth(Ray ray)
        {
            if (!raycasts.Raycast(ray, hits, TrackableType.Depth) || hits.Count == 0) { rayDistances.Add("miss"); return null; }
            rayDistances.Add(hits[0].distance.ToString("F2"));
            return hits[0].distance;
        }

        // Where a ray meets the real surfaces in live depth; false until depth ray casts run.
        public bool TryHitSurface(Ray ray, out Vector3 point)
        {
            point = default;
            // Editor simulation (QuestSimulation): no live depth, so hit the simulated room's colliders instead.
            if (Application.isEditor && QuestSimulation.Enabled)
            {
                if (!Physics.Raycast(ray, out var hit, 10f) || hit.collider.GetComponentInParent<Canvas>() != null) return false;
                point = hit.point;
                return true;
            }
            if (!EnsureRaycasts(out _) || !raycasts.Raycast(ray, hits, TrackableType.Depth) || hits.Count == 0) return false;
            point = hits[0].pose.position;
            return true;
        }

        void LogCamera(CaptureMetadata metadata, CameraModel camera, Vector2 anchor)
        {
            var lens = RgbCameraExtrinsics.HeadFromCamera(RgbCameraExtrinsics.Eye.Left);
            var forward = camera.Rotation * Vector3.forward;
            var ray = camera.WorldRay(anchor).direction;
            var viewer = Camera.main != null ? Camera.main.transform : null;
            Debug.Log($"SpatialLive positioning: camera: image {metadata.image_width}x{metadata.image_height}, calibration {metadata.calibration_resolution}, " +
                $"focal {metadata.focal_length_px:F1} -> {camera.FocalPx:F1}, principal {metadata.principal_point_px:F1} -> {camera.PrincipalPx:F1}; " +
                $"lens offset {(lens.HasValue ? lens.Value.position.ToString("F3") : "none")}, " +
                $"lens forward {(lens.HasValue ? (lens.Value.rotation * Vector3.forward).ToString("F3") : "none")}, " +
                $"lens up {(lens.HasValue ? (lens.Value.rotation * Vector3.up).ToString("F3") : "none")}; " +
                $"camera at {camera.Position:F3}, forward {forward:F3}, up {camera.Rotation * Vector3.up:F3}; " +
                $"anchor {anchor} ray {ray.normalized:F3} ({Vector3.Angle(forward, ray):F1} deg off axis); " +
                $"viewer now at {(viewer != null ? viewer.position.ToString("F3") : "none")}, " +
                $"forward {(viewer != null ? viewer.forward.ToString("F3") : "none")}");
        }
    }
}
