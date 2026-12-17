using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using SpatialLive.Capture;

namespace SpatialLive.Positioning
{
    // Live tracking of selected objects (ws /v1/track of the server, EdgeTAM).
    // Selecting a real instance starts a tracking session on that answer. Camera frames then
    // stream to the server, a few in flight, each with the RGB pose of its moment; each answer's
    // mask is laid over the newest depth snapshot from that pose and drawn as a skin in world
    // space. So the skin stays on the object while the head moves, and lags only when the object does.
    // With MultiTrack on, up to MaxObjects objects are followed in one session: Follow adds an object (or replaces the
    // one with the same cue) instead of starting over, and the oldest one is let go when it is full. Each object has
    // its own cue (RoomGrounding's mark of it, or one of ours), mask and loss timer.
    public sealed class LiveTracking : MonoBehaviour
    {
        // Mask2D: the mask as a picture on a plane at the object's distance (no depth mesh, cheap).
        // Skin3D: the mask laid over live depth as a mesh that follows the object's surface (the first object only).
        public enum LiveView { Mask2D, Skin3D }
        public LiveView view = LiveView.Mask2D;
        [Tooltip("Frames sent and not yet answered. 3 keeps ~30 fps over a ~80 ms tunnel.")]
        [Range(1, 6)] public int framesInFlight = 3;
        [Range(1, 100)] public int jpegQuality = 75;
        [Tooltip("Frames are sent at 1/sendDownscale of the camera's width and height; the server scales them back up.")]
        [Range(1, 4)] public int sendDownscale = 2;
        [Tooltip("JPEG encodes running at once, off the main thread.")]
        [Range(1, 4)] public int parallelEncodes = 2;
        [Tooltip("At most this many skin rebuilds per second; answers in between are skipped.")]
        [Min(1)] public float overlayPerSecond = 30;
        [Min(0)] public int maskErodePx = 4;
        [Tooltip("Outline look: the line's gap from the mask's edge and its width, in pixels of the tracking answer (half the camera's size).")]
        [Min(0)] public int outlineGapPx = 9;
        [Min(1)] public int outlineWidthPx = 4;
        [Tooltip("How far the glow around the Outline and Mask looks reaches past their line, in label pixels.")]
        [Min(0)] public int glowPx = 14;
        [Tooltip("How see-through the Mask look's fill is: 0 clear, 255 solid.")]
        [Range(0, 255)] public int maskFillAlpha = 90;
        [Tooltip("Share of each new depth the mask plane moves to: lower is steadier, higher follows faster.")]
        [Range(0.1f, 1)] public float depthFollow = .5f;
        public Color skinColour = new Color(0.1f, 0.85f, 1f);

        // Follow several objects at once (the menu's Track: button), up to MaxObjects: the server's real-time limit
        // (MAX_TRACKED of server/live.py: 3 objects answer in ~26 ms, 4 miss the frame time). On from the start while
        // it is being tried; the button goes back to one object.
        public static bool MultiTrack = true;
        public const int MaxObjects = 3;
        public static event Action MultiTrackChanged;
        public static void ToggleMultiTrack()
        {
            MultiTrack = !MultiTrack;
            Debug.Log($"SpatialLive tracking: menu: {(MultiTrack ? $"up to {MaxObjects} objects" : "one object at a time")}");
            MultiTrackChanged?.Invoke();
        }

        [Serializable] sealed class TrackObject { public int id; public bool present; public float score; public int area_px; public int[] bbox_xywh; }
        [Serializable] sealed class TrackTimings { public float decode, track, encode, total; }
        [Serializable]
        sealed class TrackMessage
        {
            public string type, label_png_b64, error_code, error_message;
            public int frame, image_width, image_height, id;
            public int[] ids, dropped;
            public TrackObject[] objects;
            public TrackTimings timings_ms;
        }

        // One followed object.
        sealed class Followed
        {
            public int Id;                 // its ID in the session (the start's instance_id, or one we chose for an add)
            public string RequestId;       // the /v1/segment answer it was outlined in
            public int InstanceId;
            public string Label = "";
            public Color Colour;
            public TrackCue OutsideCue;    // the owner's cue of it (RoomGrounding's mark), or null
            public TrackCue OwnCue;        // ours, when the owner gave none
            public TrackCue Cue => OutsideCue != null ? OutsideCue : OwnCue;
            public LiveMaskQuad MaskQuad, OutlineQuad;
            public float MaskDepth = 1.5f;
            public Vector3 LabelAnchor;
            public readonly AreaHistory Areas = new AreaHistory();
            public readonly DepthFilter Depths = new DepthFilter();
            public float PresentAt, AddedAt;
            public bool Sent;              // in the start message, or its add has been sent
            public bool Visible => MaskQuad != null && MaskQuad.gameObject.activeSelf || OutlineQuad != null && OutlineQuad.gameObject.activeSelf || Cue != null && Cue.Visible;
        }

        // One object's part of an answer, for the worker that builds its look.
        sealed class Part
        {
            public Followed Object;
            public int[] Box;
            public bool Good;
            public Color32[] Alpha;
            public float Along;
        }

        CaptureDemo demo;
        QuestFrameSource quest;
        SegmentationClient segmentation;
        CaptureDepthRecorder recorder;
        ObjectPositioning positioning;
        LiveTrackClient client;
        InstanceSelectionContext tracked;
        readonly List<Followed> objects = new List<Followed>();
        bool started;
        int encoding;
        uint nextFrame;
        double lastTimestamp;
        readonly Dictionary<uint, (CaptureMetadata metadata, float sentAt)> inFlight = new Dictionary<uint, (CaptureMetadata, float)>();
        // Encode time per frame, written by the encode tasks, read with the stats.
        readonly System.Collections.Concurrent.ConcurrentQueue<float> encodeMs = new System.Collections.Concurrent.ConcurrentQueue<float>();
        InstanceOverlay overlay;
        int statsGood;
        readonly Dictionary<string, int> statsBad = new Dictionary<string, int>();
        // Work for one answer, done on a worker; the action it returns runs on the main thread.
        Task<Action> building;
        float buildStartedAt;
        Texture2D labelTexture;
        float lastOverlayAt = float.NegativeInfinity;
        // Brackets drawn from an answer older than StaleSeconds are hidden, not left frozen in the air where the object
        // was (when the camera stalls). An object the tracker calls absent for AbsentSeconds in a row is given up, so
        // the owner (LiveAsk) finds it again from where it was last seen instead of nothing looking for it.
        const float StaleSeconds = .6f, AbsentSeconds = 3f;
        // An object not seen now keeps its marks where it was last seen, faded to this (DimLook).
        const float DimAlpha = .35f;
        // The newest frame's camera (the colour camera the tracker sees through), to tell whether an object is in its
        // view; and the margin (share of the image on each side) its whole last-seen box must be inside by.
        CameraModel latestCamera;
        bool hasCamera;
        const float CameraMargin = .03f;
        float lastAnswerAt;
        bool staleHidden;
        // Logged every StatsSeconds so a headset run can be judged from its log.
        const float StatsSeconds = 2;
        float statsSince;
        int statsAnswers, statsPresent;
        readonly List<float> statsRoundTrips = new List<float>();
        float statsTrackMs, statsServerMs, statsGrabMs, statsShowMs, statsBuildMs;
        int statsGrabs, statsShows, statsBuilds;
        // Gaps between the camera images grabbed; the smallest ones are the camera's own frame time.
        readonly List<float> statsCameraGaps = new List<float>();
        double lastCameraTimestamp;
        readonly List<float> statsCameraAges = new List<float>();
        static double CameraSeconds(double timestamp) => timestamp > 1e7 ? timestamp / 1e9 : timestamp;
        static double Monotonic => System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency;

        public string Status { get; private set; } = "";
        // A session is running (started by a selection or by Follow).
        public bool Tracking => client != null;
        // How many objects are followed now.
        public int FollowedCount => objects.Count;
        // The /v1/segment request_id the focused object (OutsideCue's, else the only one) is followed from; null otherwise.
        public string FollowedRequest => Focused?.RequestId;
        // The focused object's mask is on screen; LabelAnchor is the top centre of its box, in the world.
        public bool MaskVisible => Focused != null && Focused.Visible || overlay != null && overlay.gameObject.activeSelf;
        public Vector3 LabelAnchor => Focused != null ? Focused.LabelAnchor : Vector3.zero;
        // The cue of the object the next Follow is for (RoomGrounding's mark of the focused object), to move instead of
        // our own. Set before Follow; an object keeps the cue it was followed with.
        public TrackCue OutsideCue;
        // Each camera image sent for tracking (RGB24 rows as TryGrabRaw gives them, at 1/downscale), so other
        // components can use it instead of grabbing their own: the provider hands each image out once.
        public event Action<byte[], CaptureMetadata, int> FrameGrabbed;

        // Whether an object outlined in the answer `requestId` is followed (or about to be).
        public bool IsFollowing(string requestId) => requestId != null && objects.Exists(o => o.RequestId == requestId);
        // Whether the object with this cue (RoomGrounding's mark) is followed (or about to be).
        public bool Follows(TrackCue cue) => cue != null && objects.Exists(o => o.OutsideCue == cue);

        // Whether the tracker sees the object with this cue now (a present answer within StaleSeconds), whatever
        // look draws it; an object kept faded where it was last seen is followed but not seen.
        public bool Sees(TrackCue cue)
        {
            if (cue == null || staleHidden) return false;
            var o = objects.Find(x => x.OutsideCue == cue);
            return o != null && Time.realtimeSinceStartup - o.PresentAt < StaleSeconds;
        }
        // The /v1/segment answer the object with this cue is followed from, or null.
        public string RequestOf(TrackCue cue) => cue != null ? objects.Find(o => o.OutsideCue == cue)?.RequestId : null;

        Followed Focused
        {
            get
            {
                if (OutsideCue != null) { var mine = objects.Find(o => o.OutsideCue == OutsideCue); if (mine != null) return mine; }
                return objects.Count == 1 ? objects[0] : null;
            }
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void AttachToCaptureDemo()
        {
            var demo = FindFirstObjectByType<CaptureDemo>();
            if (demo != null && demo.GetComponent<LiveTracking>() == null) demo.gameObject.AddComponent<LiveTracking>();
        }

        void Awake()
        {
            demo = GetComponent<CaptureDemo>();
            quest = GetComponent<QuestFrameSource>();
            segmentation = GetComponent<SegmentationClient>();
        }

        void OnEnable()
        {
            MultiTrackChanged += OnMultiTrackChanged;
            if (demo == null) return;
            demo.SelectionChanged += OnSelectionChanged;
            demo.SelectionUndone += OnSelectionUndone;
            demo.ClearPanelsRequested += Stop;
        }

        void OnDisable()
        {
            MultiTrackChanged -= OnMultiTrackChanged;
            if (demo != null)
            {
                demo.SelectionChanged -= OnSelectionChanged;
                demo.SelectionUndone -= OnSelectionUndone;
                demo.ClearPanelsRequested -= Stop;
            }
            Stop();
        }

        void OnDestroy()
        {
            if (labelTexture != null) Destroy(labelTexture);
        }

        // Back to one object: keep the focused one (or the newest) and let the others go.
        void OnMultiTrackChanged()
        {
            if (MultiTrack || objects.Count <= 1) return;
            var keep = Focused ?? objects[objects.Count - 1];
            foreach (var o in objects.ToArray()) if (o != keep) Untrack(o, "one object at a time again");
        }

        // A null selection (a new capture) keeps following the object selected before.
        void OnSelectionChanged(InstanceSelectionContext selection)
        {
            if (selection == null || ReferenceEquals(selection, tracked)) return;
            // The in-room UI makes a selection a marked object (RoomGrounding), which is tracked through Follow.
            if (demo != null && demo.InRoomUi) return;
            // The bundled example is the chair, not this room, and has no request on a server.
            if (selection.IsMock || segmentation == null || segmentation.transport != InferenceTransport.Http) return;
            Begin(selection);
        }

        // Follows instance `instanceId` of the /v1/segment answer `requestId` (made by another component), drawn in
        // `colour`, with OutsideCue (if set) as its cue. One object at a time: it replaces what was followed. With
        // MultiTrack: it joins the running session, or replaces the object with the same cue; when MaxObjects are
        // followed the oldest other one is let go.
        // A forCue: follow it with that cue instead (an object found again while another one is focused).
        public void Follow(string requestId, int instanceId, string label, Color colour, TrackCue forCue = null)
        {
            var cue = forCue != null ? forCue : OutsideCue;
            if (!MultiTrack || client == null || client.Failure.Length > 0)
            {
                // OutsideCue stays the focused object's: an object found again in the background (forCue) starting
                // a session must not take its place, or the focused one, found next, replaced it (same cue).
                var focusedCue = OutsideCue;
                Stop();
                OutsideCue = forCue != null ? focusedCue : cue;
                skinColour = colour;
                StartSession(requestId, instanceId, label, colour, cue);
                return;
            }
            var same = cue != null ? objects.Find(o => o.OutsideCue == cue) : null;
            if (same == null && objects.Count >= MaxObjects)
            {
                Followed oldest = null;
                foreach (var o in objects) if (oldest == null || o.AddedAt < oldest.AddedAt) oldest = o;
                Untrack(oldest, $"room for {label} ({MaxObjects} at most)");
            }
            if (client == null) { StartSession(requestId, instanceId, label, colour, cue); return; } // the last one just went
            var added = same ?? new Followed { Id = FreeId(), OutsideCue = cue };
            added.RequestId = requestId;
            added.InstanceId = instanceId;
            added.Label = label;
            added.Colour = colour;
            added.AddedAt = added.PresentAt = Time.realtimeSinceStartup;
            added.Areas.Clear();
            added.Depths.Clear();
            added.Sent = false;
            if (same == null) objects.Add(added);
            if (started) SendAdd(added);
            SetStatus($"Adding {label} #{added.Id} to live tracking ({objects.Count} followed).");
        }

        // Stop following the object with this cue; the others go on.
        public void Untrack(TrackCue cue)
        {
            var o = cue != null ? objects.Find(x => x.OutsideCue == cue) : null;
            if (o != null) Untrack(o, "let go");
        }

        void Untrack(Followed o, string why)
        {
            Debug.Log($"SpatialLive tracking: {why}: no longer following {o.Label} #{o.Id}.");
            if (objects.Count == 1) { Stop(); return; }
            objects.Remove(o);
            if (o.Sent && client != null && started) _ = client.Remove(o.Id);
            RemoveLook(o);
        }

        int FreeId()
        {
            for (int id = 1; id <= 255; id++) if (!objects.Exists(o => o.Id == id)) return id;
            return 255;
        }

        void SendAdd(Followed o)
        {
            o.Sent = true;
            _ = client.Add(o.RequestId, o.InstanceId, o.Id);
        }

        void OnSelectionUndone(InstanceSelectionContext undone)
        {
            if (ReferenceEquals(undone, tracked)) Stop();
        }

        void Begin(InstanceSelectionContext selection)
        {
            Stop();
            tracked = selection;
            StartSession(selection.Result.Response.request_id, selection.Instance.instance_id, selection.Instance.prompt, skinColour, null);
        }

        void StartSession(string requestId, int instanceId, string label, Color colour, TrackCue cue)
        {
            if (recorder == null) recorder = GetComponent<CaptureDepthRecorder>();
            if (positioning == null) positioning = GetComponent<ObjectPositioning>();
            objects.Add(new Followed
            {
                Id = instanceId, RequestId = requestId, InstanceId = instanceId, Label = label, Colour = colour, OutsideCue = cue,
                AddedAt = Time.realtimeSinceStartup, PresentAt = Time.realtimeSinceStartup, Sent = true,
            });
            client = new LiveTrackClient();
            var uri = LiveTrackClient.TrackUri(segmentation.Endpoint);
            _ = client.Start(uri, requestId, new[] { instanceId });
            if (recorder != null) recorder.LiveDepthWanted = true;
            statsSince = Time.realtimeSinceStartup;
            if (quest.TryLatestTimestamp(out double cameraTimestamp))
                Debug.Log($"SpatialLive tracking: clocks: camera {cameraTimestamp:F3} s, monotonic {Monotonic:F3} s, realtime {Time.realtimeSinceStartupAsDouble:F3} s");
            SetStatus($"Starting live tracking of {label} #{instanceId} at {uri}.");
        }

        public void Stop()
        {
            client?.Dispose();
            client = null;
            tracked = null;
            started = false;
            inFlight.Clear();
            while (encodeMs.TryDequeue(out _)) { }
            lastTimestamp = 0;
            lastCameraTimestamp = 0;
            if (recorder != null) recorder.LiveDepthWanted = false;
            building = null;
            foreach (var o in objects) RemoveLook(o);
            objects.Clear();
            if (overlay != null) Destroy(overlay.gameObject);
            overlay = null;
        }

        void Update()
        {
            if (client == null) return;
            TrackMessage newest = null;
            CaptureMetadata newestFrame = null;
            while (client != null && client.TryReceive(out string json))
            {
                var message = JsonUtility.FromJson<TrackMessage>(json);
                float now = Time.realtimeSinceStartup;
                if (message.type == "started")
                {
                    started = true;
                    lastAnswerAt = now;
                    staleHidden = false;
                    foreach (var o in objects) { o.PresentAt = now; if (!o.Sent) SendAdd(o); }
                    SetStatus($"Live tracking {Names()}.");
                }
                else if (message.type == "added" || message.type == "removed") Listed(message);
                else if (message.type == "add_failed" || message.type == "remove_failed")
                {
                    Debug.LogWarning($"SpatialLive tracking: {message.type} #{message.id}: {message.error_code} {message.error_message}");
                    var failed = objects.Find(o => o.Id == message.id);
                    // A refused add: the owner sees it is not followed and finds it again.
                    if (message.type == "add_failed" && failed != null) Untrack(failed, "the server refused it");
                }
                else if (message.type == "error") { Fail($"Live tracking stopped: {message.error_code} {message.error_message}"); return; }
                else if (message.type == "frame" && inFlight.Remove((uint)message.frame, out var sent))
                {
                    Count(message, now - sent.sentAt);
                    newest = message;
                    newestFrame = sent.metadata;
                    lastAnswerAt = now;
                    foreach (var answered in message.objects ?? Array.Empty<TrackObject>())
                        if (answered.present) { var o = objects.Find(x => x.Id == answered.id); if (o != null) o.PresentAt = now; }
                }
            }
            if (client == null) return; // stopped meanwhile (the last object went)
            if (client.Failure.Length > 0) { Fail(client.Failure); return; }
            // Absence counts only while answers arrive: no answers at all is a stalled camera (hidden below).
            if (started && !staleHidden)
                foreach (var o in objects.ToArray())
                    if (Time.realtimeSinceStartup - o.PresentAt > AbsentSeconds && InCameraView(o))
                    {
                        Untrack(o, $"lost {o.Label}: the tracker has not seen it for {Time.realtimeSinceStartup - o.PresentAt:F1} s, finding it again");
                        if (client == null) return;
                    }
            float since = Time.realtimeSinceStartup - lastAnswerAt;
            if (started && since > StaleSeconds && !staleHidden)
            {
                Debug.Log($"SpatialLive tracking: no tracking answer for {since:F1} s: hiding the brackets until answers come again.");
                staleHidden = true;
                building = null;
                foreach (var o in objects) DimLook(o);
                if (overlay != null) overlay.gameObject.SetActive(false);
            }
            if (newest != null && staleHidden)
            {
                // Answers again after a gap: give the tracker AbsentSeconds from now.
                staleHidden = false;
                foreach (var o in objects) o.PresentAt = Mathf.Max(o.PresentAt, Time.realtimeSinceStartup);
            }
            if (newestFrame != null && CameraModel.TryCreate(newestFrame, positioning != null ? positioning.orientation : ImageOrientation.Native, out var newestCamera, out _))
                { latestCamera = newestCamera; hasCamera = true; }
            FinishSkin();
            if (newest != null && building == null && Time.realtimeSinceStartup - lastOverlayAt >= 1 / overlayPerSecond) Show(newest, newestFrame);
            SendNext();
            LogStats();
        }

        // The server's list after an add or remove. An object it dropped (it had no mask of it on the newest frame to
        // carry over) is given up here too, so its owner finds it again. One missing from the list because its own add
        // is still on the way is kept.
        void Listed(TrackMessage message)
        {
            var dropped = message.dropped ?? Array.Empty<int>();
            foreach (var o in objects.ToArray())
                if (Array.IndexOf(dropped, o.Id) >= 0)
                {
                    o.Sent = false;  // the server has let it go already: no remove for it
                    Untrack(o, "the server dropped it (no mask of it to carry over)");
                    if (client == null) return;
                }
            if (message.type == "added") { var o = objects.Find(x => x.Id == message.id); if (o != null) o.PresentAt = Time.realtimeSinceStartup; }
            SetStatus($"Live tracking {Names()}.");
        }

        string Names()
        {
            var names = new List<string>();
            foreach (var o in objects) names.Add($"{o.Label} #{o.Id}");
            return string.Join(", ", names);
        }

        // One camera image per call at most, encoded off the main thread; a capture keeps the camera meanwhile.
        void SendNext()
        {
            if (!started || Volatile.Read(ref encoding) >= parallelEncodes || inFlight.Count >= framesInFlight || demo.Busy) return;
            float grabStart = Time.realtimeSinceStartup;
            int downscale = sendDownscale;
            if (!quest.TryGrabRaw("live", lastTimestamp, downscale, out var rgb, out var metadata, out _)) return;
            statsGrabMs += (Time.realtimeSinceStartup - grabStart) * 1000;
            statsGrabs++;
            lastTimestamp = metadata.sensor_timestamp_seconds;
            FrameGrabbed?.Invoke(rgb, metadata, downscale);
            // The Quest's image timestamps are nanoseconds of the monotonic clock, despite the field's name.
            double cameraSeconds = CameraSeconds(metadata.sensor_timestamp_seconds);
            statsCameraAges.Add((float)((Monotonic - cameraSeconds) * 1000));
            if (lastCameraTimestamp > 0) statsCameraGaps.Add((float)((cameraSeconds - lastCameraTimestamp) * 1000));
            lastCameraTimestamp = cameraSeconds;
            uint number = nextFrame++;
            inFlight[number] = (metadata, Time.realtimeSinceStartup);
            Interlocked.Increment(ref encoding);
            var sender = client;
            var timings = encodeMs;
            int width = metadata.image_width / downscale, height = metadata.image_height / downscale, quality = jpegQuality;
            Task.Run(async () =>
            {
                bool counted = true;
                try
                {
                    var watch = System.Diagnostics.Stopwatch.StartNew();
                    var jpeg = ImageConversion.EncodeArrayToJPG(rgb, GraphicsFormat.R8G8B8_SRGB, (uint)width, (uint)height, 0, quality);
                    timings.Enqueue((float)watch.Elapsed.TotalMilliseconds);
                    Interlocked.Decrement(ref encoding);
                    counted = false;
                    await sender.SendFrame(number, jpeg);
                }
                catch (Exception exception) { sender.Failure = "Live frame failed: " + exception.Message; }
                finally { if (counted) Interlocked.Decrement(ref encoding); }
            });
        }

        // The looks: the label PNG is read here (Texture2D needs the main thread), each object's mask (or outline) and
        // depth are made on a worker, and a later Update shows them. One build at a time; answers that arrive meanwhile
        // are skipped, as the next one is newer anyway.
        void Show(TrackMessage message, CaptureMetadata frame)
        {
            lastOverlayAt = Time.realtimeSinceStartup;
            float showStart = Time.realtimeSinceStartup;
            try { StartSkin(message, frame); }
            finally { statsShowMs += (Time.realtimeSinceStartup - showStart) * 1000; statsShows++; }
        }

        void StartSkin(TrackMessage message, CaptureMetadata frame)
        {
            var answered = message.objects ?? Array.Empty<TrackObject>();
            var parts = new List<(Part part, TrackObject found)>();
            foreach (var o in objects)
            {
                var found = Array.Find(answered, candidate => candidate.id == o.Id);
                if (found == null || !found.present) { DimLook(o); continue; }
                parts.Add((new Part { Object = o, Box = found.bbox_xywh }, found));
            }
            if (parts.Count == 0) { building = null; if (overlay != null) overlay.gameObject.SetActive(false); return; }
            if (recorder == null || recorder.LiveDepth == null) { SetStatus("Live tracking is waiting for depth."); return; }
            if (!CameraModel.TryCreate(frame, positioning != null ? positioning.orientation : ImageOrientation.Native, out var camera, out string reason))
            { SetStatus("Live tracking cannot place the mask: " + reason); return; }
            if (!ReadLabels(message.label_png_b64, out var pixels, out int width, out int height)) return;
            // Only good answers say where an object is (TrackCue's last seen); the others still show it.
            var work = new List<Part>(parts.Count);
            foreach (var (part, found) in parts)
            {
                part.Good = TrackAnswers.Good(found.present, found.score, found.bbox_xywh, width, height, found.area_px, part.Object.Areas.Median, out string why);
                part.Object.Areas.Judged(found.area_px, part.Good, why);
                if (part.Good) statsGood++;
                else statsBad[why] = statsBad.TryGetValue(why, out int n) ? n + 1 : 1;
                work.Add(part);
            }
            var depth = recorder.LiveDepth;
            var depthPose = recorder.LiveDepthPose;
            int erode = maskErodePx;
            buildStartedAt = Time.realtimeSinceStartup;
            if (view == LiveView.Mask2D)
            {
                bool ring = TrackCue.Current == TrackCue.Style.Outline, fill = TrackCue.Current == TrackCue.Style.Mask;
                int gap = outlineGapPx, lineWidth = outlineWidthPx, glow = glowPx;
                byte fillAlpha = (byte)maskFillAlpha;
                building = Task.Run<Action>(() =>
                {
                    foreach (var part in work)
                    {
                        int id = part.Object.Id;
                        // Outline: a line out from the edge; Mask: a see-through fill with a line on its edge. Both glow.
                        if (ring) part.Alpha = MaskOutline.Glow(pixels, width, height, id, part.Box, gap, lineWidth, glow, 0);
                        else if (fill) part.Alpha = MaskOutline.Glow(pixels, width, height, id, part.Box, 0, 2, glow, fillAlpha);
                        part.Along = ObjectDepth(depth, depthPose, camera, pixels, width, height, id, part.Box);
                    }
                    return () => { foreach (var part in work) ShowMask(part, camera, width, height); };
                });
            }
            else
            {
                var first = work[0].Object;
                building = Task.Run<Action>(() =>
                {
                    var surface = ObjectSurface.Build(depth, depthPose, camera, new InstanceMask(TopDown(pixels, width, height), width, height, first.Id), erode);
                    return () => ShowSkin(surface, first.Colour);
                });
            }
        }

        // The object's distance along the frame camera's axis: the median of depth-map hits along
        // rays through a 5 x 5 grid of the box's pixels that the mask covers. NaN when none hit.
        // The grid covers the inner InnerShare of the box first: rays near a small object's edge pass it and hit
        // what is behind (a mouse can step 4-10 cm per answer). The whole box only when that hits nothing
        // (a thin or hollow object).
        const float InnerShare = .6f;
        static float ObjectDepth(DepthSnapshot depth, Pose depthPose, CameraModel camera, Color32[] pixels, int width, int height, int id, int[] box)
        {
            float inner = ObjectDepth(depth, depthPose, camera, pixels, width, height, id, box, InnerShare);
            return float.IsNaN(inner) ? ObjectDepth(depth, depthPose, camera, pixels, width, height, id, box, 1) : inner;
        }

        static float ObjectDepth(DepthSnapshot depth, Pose depthPose, CameraModel camera, Color32[] pixels, int width, int height, int id, int[] box, float share)
        {
            if (box == null || box.Length < 4 || box[2] <= 0 || box[3] <= 0) return float.NaN;
            var hits = new List<float>();
            float left = box[0] + box[2] * (1 - share) / 2, top = box[1] + box[3] * (1 - share) / 2, w = box[2] * share, h = box[3] * share;
            for (int gy = 0; gy < 5; gy++)
                for (int gx = 0; gx < 5; gx++)
                {
                    int x = (int)(left + (gx + 0.5f) * w / 5), y = (int)(top + (gy + 0.5f) * h / 5);
                    if (x < 0 || x >= width || y < 0 || y >= height || pixels[(height - 1 - y) * width + x].r != id) continue;
                    var photoPixel = new Vector2((x + 0.5f) * camera.Width / width - 0.5f, (y + 0.5f) * camera.Height / height - 0.5f);
                    var ray = camera.WorldRay(photoPixel);
                    var distance = depth.Raycast(depthPose, ray);
                    if (distance.HasValue) hits.Add(camera.DepthOf(ray.GetPoint(distance.Value)));
                }
            if (hits.Count == 0) return float.NaN;
            hits.Sort();
            return hits[hits.Count / 2];
        }

        void ShowMask(Part part, CameraModel camera, int width, int height)
        {
            var o = part.Object;
            if (!objects.Contains(o)) return; // let go while this was being built
            var box = part.Box;
            // A depth that jumps while the box stays put is the background through the mask, not the object.
            float along = o.Depths.Next(part.Along, box);
            // Eased, so the mask does not jump in size with each answer's depth.
            if (!float.IsNaN(along)) o.MaskDepth = o.Visible ? Mathf.Lerp(o.MaskDepth, along, depthFollow) : along;
            if (box != null && box.Length >= 4)
                o.LabelAnchor = camera.WorldPointAtDepth(new Vector2((box[0] + box[2] * 0.5f + 0.5f) * camera.Width / width - 0.5f,
                    (box[1] + 0.5f) * camera.Height / height - 0.5f), o.MaskDepth);
            if (TrackCue.Current != TrackCue.Style.Mask && box != null && box.Length >= 4)
            {
                // A loose cue around the mask's box instead of the mask (TrackCue).
                if (o.MaskQuad != null) o.MaskQuad.gameObject.SetActive(false);
                if (o.Cue == null) o.OwnCue = TrackCue.Create(o.Colour);
                Vector3 At(float x, float y) => camera.WorldPointAtDepth(new Vector2(x * camera.Width / width - 0.5f, y * camera.Height / height - 0.5f), o.MaskDepth);
                float left = box[0], top = box[1], right = box[0] + box[2], bottom = box[1] + box[3];
                o.Cue.Show(At(left, top), At(right, top), At(left, bottom), part.Good);
                if (TrackCue.Current == TrackCue.Style.Outline && part.Alpha != null)
                {
                    // The object's real edge, in the cue's colour; the cue itself draws nothing in this look.
                    if (o.OutlineQuad == null) o.OutlineQuad = LiveMaskQuad.Create(o.Cue.Colour);
                    o.OutlineQuad.Show(camera, o.MaskDepth, part.Alpha, width, height);
                }
                else if (o.OutlineQuad != null) o.OutlineQuad.gameObject.SetActive(false);
                return;
            }
            if (o.Cue != null) o.Cue.Hide();
            if (o.OutlineQuad != null) o.OutlineQuad.gameObject.SetActive(false);
            if (part.Alpha == null) return;
            if (o.MaskQuad == null) o.MaskQuad = LiveMaskQuad.Create(o.Colour);
            o.MaskQuad.Show(camera, o.MaskDepth, part.Alpha, width, height);
        }

        void ShowSkin(ObjectSurface surface, Color colour)
        {
            if (surface.Triangles.Count == 0) { if (overlay != null) overlay.gameObject.SetActive(false); return; }
            if (overlay != null && overlay.TryReplaceSkin(surface)) overlay.gameObject.SetActive(true);
            else
            {
                if (overlay != null) Destroy(overlay.gameObject);
                overlay = InstanceOverlay.Create(surface, null, colour);
            }
        }

        // Whether the tracker should see the object now: its whole last-seen box inside the colour camera's newest frame
        // (CameraMargin in from each edge). Only then is "absent" a loss; out of that view (looking away, or only at
        // the edge of the eyes' view, which is wider than the camera's), it is kept and the tracker's memory finds it
        // again when it comes back into view. Without a camera yet, the eyes' view decides (LastSeenInView).
        bool InCameraView(Followed o)
        {
            if (!hasCamera || o.Cue == null || !o.Cue.LastSeen.Known) return LastSeenInView(o);
            var seen = o.Cue.LastSeen;
            Vector3 right = latestCamera.Rotation * Vector3.right, up = latestCamera.Rotation * Vector3.up;
            float halfW = seen.Size.x / 2, halfH = seen.Size.y / 2;
            float mx = latestCamera.Width * CameraMargin, my = latestCamera.Height * CameraMargin;
            foreach (var corner in new[] { seen.Centre - right * halfW - up * halfH, seen.Centre + right * halfW - up * halfH,
                                           seen.Centre - right * halfW + up * halfH, seen.Centre + right * halfW + up * halfH })
            {
                if (latestCamera.DepthOf(corner) < .2f || !latestCamera.TryProject(corner, out var pixel)) return false;
                if (pixel.x < mx || pixel.x > latestCamera.Width - mx || pixel.y < my || pixel.y > latestCamera.Height - my) return false;
            }
            return true;
        }

        // The eyes' view: whether the place the object was last seen is in front of them.
        static bool LastSeenInView(Followed o)
        {
            var head = Camera.main;
            if (head == null || o.Cue == null || !o.Cue.LastSeen.Known) return true;
            var view = head.WorldToViewportPoint(o.Cue.LastSeen.Centre);
            return view.z > .2f && view.x > .15f && view.x < .85f && view.y > .15f && view.y < .85f;
        }

        void FinishSkin()
        {
            if (building == null || !building.IsCompleted) return;
            var task = building;
            building = null;
            statsBuildMs += (Time.realtimeSinceStartup - buildStartedAt) * 1000;
            statsBuilds++;
            if (task.IsFaulted) { Debug.LogWarning("SpatialLive tracking: skin build failed: " + task.Exception.GetBaseException().Message); return; }
            float applyStart = Time.realtimeSinceStartup;
            task.Result();
            statsShowMs += (Time.realtimeSinceStartup - applyStart) * 1000;
        }

        bool ReadLabels(string pngBase64, out Color32[] pixels, out int width, out int height)
        {
            pixels = null; width = height = 0;
            if (labelTexture == null) labelTexture = new Texture2D(2, 2, TextureFormat.RGBA32, false, true);
            try
            {
                if (!labelTexture.LoadImage(Convert.FromBase64String(pngBase64))) return false;
            }
            catch (FormatException) { return false; }
            width = labelTexture.width;
            height = labelTexture.height;
            pixels = labelTexture.GetPixels32();
            return true;
        }

        // Texture rows run bottom-up; the mask's run top-down, like the photo.
        static byte[] TopDown(Color32[] pixels, int width, int height)
        {
            var labels = new byte[pixels.Length];
            for (int row = 0; row < height; row++)
                for (int column = 0; column < width; column++)
                    labels[row * width + column] = pixels[(height - 1 - row) * width + column].r;
            return labels;
        }

        // Not seen in this answer: its marks stay where it was last seen, faded, until it is seen again.
        static void DimLook(Followed o)
        {
            if (o.MaskQuad != null) o.MaskQuad.Dim(DimAlpha);
            if (o.OutlineQuad != null) o.OutlineQuad.Dim(DimAlpha);
            if (o.Cue != null) { o.Cue.Dimmed = true; o.Cue.Hide(); }
        }

        // An object let go: our own pieces go; the owner's cue only hides (the owner decides what becomes of it).
        static void RemoveLook(Followed o)
        {
            if (o.MaskQuad != null) Destroy(o.MaskQuad.gameObject);
            if (o.OutlineQuad != null) Destroy(o.OutlineQuad.gameObject);
            if (o.OwnCue != null) Destroy(o.OwnCue.gameObject);
            o.MaskQuad = o.OutlineQuad = null;
            o.OwnCue = null;
            if (o.OutsideCue != null) o.OutsideCue.Hide();
        }

        void Fail(string message)
        {
            Debug.LogWarning("SpatialLive tracking: " + message);
            Stop();
            Status = message;
        }

        void SetStatus(string message)
        {
            if (message == Status) return;
            Status = message;
            Debug.Log("SpatialLive tracking: " + message);
        }

        void Count(TrackMessage message, float roundTrip)
        {
            statsAnswers++;
            statsRoundTrips.Add(roundTrip * 1000);
            statsTrackMs += message.timings_ms != null ? message.timings_ms.track : 0;
            statsServerMs += message.timings_ms != null ? message.timings_ms.total : 0;
            foreach (var found in message.objects ?? Array.Empty<TrackObject>())
                if (found.present) statsPresent++;
        }

        string Bad()
        {
            if (statsBad.Count == 0) return "none";
            var parts = new List<string>();
            foreach (var pair in statsBad) parts.Add($"{pair.Key} {pair.Value}");
            return string.Join(", ", parts);
        }

        static float Min(List<float> values)
        {
            float min = float.NaN;
            foreach (float value in values) if (float.IsNaN(min) || value < min) min = value;
            return min;
        }

        static float Median(List<float> values)
        {
            if (values.Count == 0) return float.NaN;
            values.Sort();
            return values[values.Count / 2];
        }

        void LogStats()
        {
            float elapsed = Time.realtimeSinceStartup - statsSince;
            if (elapsed < StatsSeconds) return;
            if (statsAnswers > 0)
            {
                statsRoundTrips.Sort();
                float encodeSum = 0; int encodes = 0;
                while (encodeMs.TryDequeue(out float ms)) { encodeSum += ms; encodes++; }
                int depthRejected = 0;
                foreach (var o in objects) { depthRejected += o.Depths.Rejected; o.Depths.Rejected = 0; }
                Debug.Log($"SpatialLive tracking: live: {objects.Count} objects, {statsAnswers / elapsed:F1} answers/s, frame to answer p50 {statsRoundTrips[statsRoundTrips.Count / 2]:F0} ms " +
                    $"max {statsRoundTrips[statsRoundTrips.Count - 1]:F0} ms (grab {statsGrabMs / Mathf.Max(1, statsGrabs):F1} ms, " +
                    $"encode {encodeSum / Mathf.Max(1, encodes):F1} ms, server {statsServerMs / statsAnswers:F1} ms of which track {statsTrackMs / statsAnswers:F1} ms), " +
                    $"skin main thread {statsShowMs / Mathf.Max(1, statsShows):F1} ms x{statsShows}, {view} {statsBuildMs / Mathf.Max(1, statsBuilds):F0} ms x{statsBuilds}, " +
                    $"camera gap between grabs min {Min(statsCameraGaps):F0} p50 {Median(statsCameraGaps):F0} ms, camera age at grab p50 {Median(statsCameraAges):F0} ms, " +
                    $"present {statsPresent} object answers in {statsAnswers}, good {statsGood} (bad: {Bad()}), depth jumps left out {depthRejected}, depth age {Time.realtimeSinceStartup - (recorder != null ? recorder.LiveDepthAt : 0):F2} s");
            }
            statsSince = Time.realtimeSinceStartup;
            statsAnswers = statsPresent = 0;
            statsTrackMs = statsServerMs = statsGrabMs = statsShowMs = statsBuildMs = 0;
            statsGrabs = statsShows = statsBuilds = 0;
            statsGood = 0;
            statsBad.Clear();
            statsCameraAges.Clear();
            statsCameraGaps.Clear();
            statsRoundTrips.Clear();
        }
    }
}
