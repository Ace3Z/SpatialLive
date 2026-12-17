using System;
using System.Collections.Generic;
using Unity.XR.CoreUtils;
using Unity.XR.CoreUtils.Collections;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;
using SpatialLive.Capture;
#if UNITY_ANDROID && !UNITY_EDITOR
using UnityEngine.Android;
#endif

namespace SpatialLive.Positioning
{
    // Keeps what positioning needs from the moment of each capture: Meta's environment depth for
    // that frame, and an anchor at the RGB camera. Placement later uses the depth the photo
    // saw, wherever the user is looking, and the anchor carries both poses through tracking
    // corrections (recentre, relocalisation) while the server works.
    public sealed class CaptureDepthRecorder : MonoBehaviour
    {
        public sealed class Record
        {
            public string CaptureId;
            public bool Pending = true;
            public string Failure = "";
            public DepthSnapshot Depth;
            public ARAnchor Anchor;
            // The depth drawn over the photo; built the first time the capture is shown.
            internal Texture2D Overlay;
            // Relative to Anchor once it exists; world poses otherwise.
            internal Pose RgbCamera, DepthCamera;
            internal float RequestedAt;

            public Pose RgbWorld => ToWorld(RgbCamera);
            public Pose DepthWorld => ToWorld(DepthCamera);

            Pose ToWorld(Pose pose) => Anchor == null ? pose
                : new Pose(Anchor.transform.TransformPoint(pose.position), Anchor.transform.rotation * pose.rotation);
        }

        const string ScenePermission = "com.oculus.permission.USE_SCENE";
        const string LinearDepthKeyword = "XR_LINEAR_DEPTH";
        const int OverlayDownscale = 4;
        const float OverlayRangeMetres = 4;
        const float DepthFrameTimeoutSeconds = 2;
        static readonly int DepthArrayId = Shader.PropertyToID("_DepthArray");
        static readonly int SliceId = Shader.PropertyToID("_Slice");

        public ARAnchorManager Anchors { get; private set; }
        // Live tracking asks for a recent depth snapshot between captures; captures keep priority.
        public bool LiveDepthWanted { get; set; }
        // Scene recording wants every depth frame the readback keeps up with, independently of live tracking.
        public bool RecordingDepthWanted { get; set; }
        // Each live snapshot as it lands: depth, depth camera pose, the depth frame's own timestamp (ns, clock
        // as the provider gives it; null if none), and the monotonic clock (s) when the frame arrived.
        public event Action<DepthSnapshot, Pose, long?, double> LiveDepthRead;
        static double Monotonic => System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency;
        public DepthSnapshot LiveDepth { get; private set; }
        public Pose LiveDepthPose { get; private set; }
        public float LiveDepthAt { get; private set; } = float.NegativeInfinity;
        const float LiveDepthIntervalSeconds = 0.1f;
        bool liveReading;
        public string Status { get; private set; } = "Depth capture is starting.";
        CaptureDemo demo;
        QuestFrameSource quest;
        AROcclusionManager occlusion;
        Material copyMaterial;
        CapturedFrame lastFrame;
        Record waiting;
        bool permissionRequested;
        readonly List<Record> records = new List<Record>();

        void Awake()
        {
            demo = GetComponent<CaptureDemo>();
            quest = GetComponent<QuestFrameSource>();
            var shader = Resources.Load<Shader>("DepthSlice");
            if (shader != null) copyMaterial = new Material(shader);
            else Debug.LogWarning("SpatialLive positioning: depth copy shader is missing; captures will have no depth.");
        }

        void OnEnable() { if (demo != null) demo.CaptureShown += OnCaptureShown; }

        void OnDisable() { if (demo != null) demo.CaptureShown -= OnCaptureShown; }

        void OnDestroy()
        {
            if (occlusion != null) occlusion.frameReceived -= OnDepthFrame;
            foreach (var record in records)
            {
                RemoveAnchor(record);
                if (record.Overlay != null) Destroy(record.Overlay);
            }
            if (copyMaterial != null) Destroy(copyMaterial);
        }

        // The app shows an earlier capture again: give it back that capture's depth overlay.
        void OnCaptureShown(string captureId)
        {
            var record = Find(captureId);
            if (record != null && record.Depth != null) ShowInCapturePane(record);
        }

        public Record Find(string captureId) => records.Find(record => record.CaptureId == captureId);

        void Update()
        {
            EnsureDepth();
            var frame = demo != null ? demo.CurrentFrame : null;
            if (frame != null && !ReferenceEquals(frame, lastFrame))
            {
                lastFrame = frame;
                // A capture shown again from the history already has its record.
                if (frame.Metadata.camera_pose_valid && Find(frame.Metadata.capture_id) == null) Begin(frame.Metadata);
            }
            if (waiting != null && Time.realtimeSinceStartup - waiting.RequestedAt > DepthFrameTimeoutSeconds)
            {
                Finish(waiting, "No depth frame arrived after the capture. " + Status);
                waiting = null;
            }
        }

        // The photo's pose is known now; the depth copy happens on the next depth frame.
        void Begin(CaptureMetadata metadata)
        {
            if (waiting != null) Finish(waiting, "A newer capture replaced this one before its depth arrived.");
            var record = new Record
            {
                CaptureId = metadata.capture_id,
                RgbCamera = new Pose(metadata.camera_position_world, metadata.camera_rotation_world),
                RequestedAt = Time.realtimeSinceStartup
            };
            // Every capture keeps its depth, so any capture in the app's history can still be measured.
            records.Add(record);
            waiting = record;
        }

        void OnDepthFrame(AROcclusionFrameEventArgs frame)
        {
            bool live = waiting == null && (LiveDepthWanted || RecordingDepthWanted) && !liveReading &&
                (RecordingDepthWanted || Time.realtimeSinceStartup - LiveDepthAt >= LiveDepthIntervalSeconds);
            if ((waiting == null && !live) || copyMaterial == null || frame.externalTextures.Count == 0 ||
                !frame.TryGetPoses(out var poses) || !frame.TryGetFovs(out var fovs) ||
                !frame.TryGetNearFarPlanes(out var planes) || poses.Count == 0 || fovs.Count == 0) return;
            if (live)
            {
                liveReading = true;
                double arrived = Monotonic;
                long? stamp = frame.TryGetTimestamp(out long ns) ? ns : (long?)null;
                var liveTexture = frame.externalTextures[0].texture;
                var liveFov = fovs[0];
                var liveTarget = RenderTexture.GetTemporary(liveTexture.width, liveTexture.height, 0, RenderTextureFormat.RFloat);
                copyMaterial.SetTexture(DepthArrayId, liveTexture);
                copyMaterial.SetFloat(SliceId, 0);
                Graphics.Blit(null, liveTarget, copyMaterial);
                ReadLive(liveTarget, TrackingToWorld(poses[0]), stamp, arrived, planes, Contains(frame.shaderKeywords.enabledKeywords, LinearDepthKeyword),
                    Mathf.Tan(Mathf.Abs(liveFov.angleLeft)), Mathf.Tan(Mathf.Abs(liveFov.angleRight)),
                    Mathf.Tan(Mathf.Abs(liveFov.angleUp)), Mathf.Tan(Mathf.Abs(liveFov.angleDown)));
                return;
            }
            var record = waiting;
            waiting = null;
            // Slice 0 is the left eye, the same side as the RGB camera the app captures from.
            var texture = frame.externalTextures[0].texture;
            var fov = fovs[0];
            record.DepthCamera = TrackingToWorld(poses[0]);
            var target = RenderTexture.GetTemporary(texture.width, texture.height, 0, RenderTextureFormat.RFloat);
            copyMaterial.SetTexture(DepthArrayId, texture);
            copyMaterial.SetFloat(SliceId, 0);
            Graphics.Blit(null, target, copyMaterial);
            Read(record, target, planes, Contains(frame.shaderKeywords.enabledKeywords, LinearDepthKeyword),
                Mathf.Tan(Mathf.Abs(fov.angleLeft)), Mathf.Tan(Mathf.Abs(fov.angleRight)),
                Mathf.Tan(Mathf.Abs(fov.angleUp)), Mathf.Tan(Mathf.Abs(fov.angleDown)));
        }

        async void Read(Record record, RenderTexture target, XRNearFarPlanes planes, bool linear,
            float tanLeft, float tanRight, float tanUp, float tanDown)
        {
            int width = target.width, height = target.height;
            var readback = await AsyncGPUReadback.RequestAsync(target, 0, TextureFormat.RFloat);
            RenderTexture.ReleaseTemporary(target);
            if (readback.hasError) { Finish(record, "Reading the depth texture failed."); return; }
            var stored = readback.GetData<float>();
            var metres = new float[width * height];
            for (int i = 0; i < metres.Length; i++)
                metres[i] = linear ? (stored[i] > 0 ? stored[i] : float.NaN) : DepthSnapshot.LinearDepth(stored[i], planes.nearZ, planes.farZ);
            record.Depth = new DepthSnapshot(width, height, metres, tanLeft, tanRight, tanUp, tanDown);
            string anchorStatus = await AnchorRecord(record);
            Finish(record, "");
            ShowInCapturePane(record);
            var rgb = record.RgbWorld; var depth = record.DepthWorld;
            Debug.Log($"SpatialLive positioning: depth snapshot {record.CaptureId}: {width}x{height}, {record.Depth.ValidFraction:P0} valid, " +
                $"near {planes.nearZ:F2} far {planes.farZ:F1}, linear {linear}, " +
                $"fov tan L{tanLeft:F2} R{tanRight:F2} U{tanUp:F2} D{tanDown:F2}; " +
                $"depth camera at {depth.position:F3} forward {depth.rotation * Vector3.forward:F3}; " +
                $"RGB forward {rgb.rotation * Vector3.forward:F3} ({Vector3.Angle(rgb.rotation * Vector3.forward, depth.rotation * Vector3.forward):F1} deg apart); " +
                $"{anchorStatus}; {Time.realtimeSinceStartup - record.RequestedAt:F2} s after capture");
        }

        // Live tracking's depth: the newest snapshot in world space, replaced at most every LiveDepthIntervalSeconds.
        async void ReadLive(RenderTexture target, Pose depthCamera, long? stamp, double arrived, XRNearFarPlanes planes, bool linear,
            float tanLeft, float tanRight, float tanUp, float tanDown)
        {
            int width = target.width, height = target.height;
            try
            {
                var readback = await AsyncGPUReadback.RequestAsync(target, 0, TextureFormat.RFloat);
                if (readback.hasError) return;
                var stored = readback.GetData<float>();
                var metres = new float[width * height];
                for (int i = 0; i < metres.Length; i++)
                    metres[i] = linear ? (stored[i] > 0 ? stored[i] : float.NaN) : DepthSnapshot.LinearDepth(stored[i], planes.nearZ, planes.farZ);
                LiveDepth = new DepthSnapshot(width, height, metres, tanLeft, tanRight, tanUp, tanDown);
                LiveDepthPose = depthCamera;
                LiveDepthAt = Time.realtimeSinceStartup;
                LiveDepthRead?.Invoke(LiveDepth, depthCamera, stamp, arrived);
            }
            finally
            {
                RenderTexture.ReleaseTemporary(target);
                liveReading = false;
            }
        }

        // Re-expresses both poses relative to an anchor at the RGB camera.
        async Awaitable<string> AnchorRecord(Record record)
        {
            if (Anchors == null || Anchors.subsystem == null || !Anchors.subsystem.running) return "no capture anchor (anchors not running)";
            var rgb = record.RgbCamera;
            var result = await Anchors.TryAddAnchorAsync(rgb);
            if (!result.status.IsSuccess() || result.value == null) return $"no capture anchor ({result.status.statusCode})";
            if (!records.Contains(record)) { Anchors.TryRemoveAnchor(result.value); return "capture replaced"; }
            var anchor = result.value.transform;
            record.RgbCamera = Relative(anchor, rgb);
            record.DepthCamera = Relative(anchor, record.DepthCamera);
            record.Anchor = result.value;
            return "capture anchor " + result.value.trackableId;
        }

        // The app's capture pane lays this over the photo, so the alignment can be checked by eye.
        void ShowInCapturePane(Record record)
        {
            var frame = demo != null ? demo.CurrentFrame : null;
            if (frame == null || frame.Metadata.capture_id != record.CaptureId) return;
            if (record.Overlay != null) { demo.SetDepthOverlay(record.CaptureId, record.Overlay); return; }
            var positioning = GetComponent<ObjectPositioning>();
            var orientation = positioning != null ? positioning.orientation : ImageOrientation.Native;
            if (!CameraModel.TryCreate(frame.Metadata, orientation, out var photo, out _)) return;
            photo = photo.WithPose(record.RgbWorld);
            int width = Mathf.Max(1, photo.Width / OverlayDownscale), height = Mathf.Max(1, photo.Height / OverlayDownscale);
            var metres = record.Depth.InPhotoView(record.DepthWorld, photo, width, height);
            var colours = DepthSnapshot.Colorize(metres, OverlayRangeMetres, 170, new Color32(0, 0, 0, 0));
            // The photo's rows run top-down; a texture's run bottom-up.
            var rows = new Color32[colours.Length];
            for (int row = 0; row < height; row++) Array.Copy(colours, row * width, rows, (height - 1 - row) * width, width);
            record.Overlay = new Texture2D(width, height, TextureFormat.RGBA32, false)
            { filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
            record.Overlay.SetPixels32(rows);
            record.Overlay.Apply(false);
            demo.SetDepthOverlay(record.CaptureId, record.Overlay);
        }

        void Finish(Record record, string failure)
        {
            record.Pending = false;
            record.Failure = failure;
            if (failure.Length > 0) Debug.LogWarning($"SpatialLive positioning: depth snapshot {record.CaptureId} unavailable: {failure}");
        }

        void RemoveAnchor(Record record)
        {
            if (record.Anchor != null && Anchors != null) Anchors.TryRemoveAnchor(record.Anchor);
            record.Anchor = null;
        }

        // Depth poses are in tracking space, like the head pose before the rig's offsets.
        static Pose TrackingToWorld(Pose pose)
        {
            var space = Camera.main != null ? Camera.main.transform.parent : null;
            return space == null ? pose : new Pose(space.TransformPoint(pose.position), space.rotation * pose.rotation);
        }

        static Pose Relative(Transform anchor, Pose world)
        {
            var inverse = Quaternion.Inverse(anchor.rotation);
            return new Pose(inverse * (world.position - anchor.position), inverse * world.rotation);
        }

        static bool Contains(ReadOnlyList<string> keywords, string keyword)
        {
            if (keywords == null) return false;
            for (int i = 0; i < keywords.Count; i++) if (keywords[i] == keyword) return true;
            return false;
        }

        // Meta depth and anchors need the spatial data permission before their managers start.
        // Ask after the app's camera setup so the two permission dialogs never overlap.
        void EnsureDepth()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            if (occlusion != null && Anchors != null) return;
            if (quest != null && (quest.Initializing || !quest.ReadyToCapture)) { Status = "Waiting for camera setup."; return; }
            if (!Permission.HasUserAuthorizedPermission(ScenePermission))
            {
                if (!permissionRequested) { permissionRequested = true; Permission.RequestUserPermission(ScenePermission); }
                Status = "Spatial data permission is needed for depth.";
                return;
            }
            var camera = Camera.main;
            var origin = FindFirstObjectByType<XROrigin>();
            if (camera == null || origin == null) { Status = "No XR camera or origin for depth."; return; }
            if (occlusion == null)
            {
                occlusion = camera.GetComponent<AROcclusionManager>();
                if (occlusion == null) occlusion = camera.gameObject.AddComponent<AROcclusionManager>();
                occlusion.requestedEnvironmentDepthMode = EnvironmentDepthMode.Fastest;
                occlusion.frameReceived += OnDepthFrame;
            }
            if (Anchors == null)
            {
                Anchors = origin.GetComponent<ARAnchorManager>();
                if (Anchors == null) Anchors = origin.gameObject.AddComponent<ARAnchorManager>();
            }
            Status = "Depth capture ready.";
#else
            Status = "Depth capture needs the Quest build.";
#endif
        }
    }
}
