using System;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.UI;
using TMPro;
using UnityEngine.XR.OpenXR;
using UnityEngine.XR.OpenXR.Features.Meta;
using SpatialLive.Capture;

namespace SpatialLive.Positioning
{
    // Records a complete walk-through for offline 3D scene models such as Qwen-3D (tools/quest_dataset.py exports it).
    // Independent streams, each with its own timestamps; pairing and frame selection happen later, on the laptop:
    //   Stereo mode (default): left/right.mp4 + *_capture.csv   both RGB cameras, every frame at 30 fps, hardware
    //                          HEVC via Camera2 (StereoCameraRecorder), with sensor timestamps; cameras.json and
    //                          unity_extrinsics.json for calibration
    //   JPEG modes: frames.jsonl + rgb/<n>.jpg   images the provider hands out and the CPU encoders keep up with
    //   depth.jsonl  + depth/<n>.bin   every Meta environment depth snapshot, with its own camera pose
    //   head.csv                       the head pose on every app frame, to re-time the RGB pose later
    //   events.csv                     start, stop, app pause/resume and boundary changes, on the monotonic clock
    // The boundary is hidden while recording (passthrough apps may), so walking past it does not pause the app.
    // depth/<n>.bin: float32 metres, little endian, row 0 = bottom, NaN = no depth.
    public sealed class SceneRecorder : MonoBehaviour
    {
        public enum Mode { StereoVideo, Jpeg }
        public Mode mode = Mode.StereoVideo;
        [Header("Stereo video")]
        [Min(1)] public int stereoWidth = 1280, stereoHeight = 1280;
        public int stereoFps = 30;
        [Tooltip("HEVC bit rate per camera (bits/s). 40 Mbit/s at 1280 x 1280 x 30 fps is ~1 bit per 1.2 pixels: visually lossless.")]
        public int stereoBitrate = 40_000_000;
        [Header("JPEG")]
        [Tooltip("Images are saved at 1/downscale of the camera's width and height (2: 640 x 640 on Quest 3).")]
        [Range(1, 4)] public int downscale = 2;
        [Range(1, 100)] public int jpegQuality = 90;
        [Tooltip("JPEG encodes and writes running at once, off the main thread. While all are busy no image is grabbed; gaps show in the image timestamps.")]
        [Range(1, 6)] public int parallelWrites = 3;

        [Serializable]
        sealed class FrameRecord
        {
            public int index;
            public string rgb;
            public int width, height;
            public CaptureMetadata capture;
            // Monotonic clock (s) when the image was grabbed; capture.sensor_timestamp_seconds is the image's
            // own timestamp (ns of the same monotonic clock on Quest 3, despite the name).
            public double grabbed_monotonic;
            // The head pose that capture.camera_*_world was computed from (head x lens extrinsics).
            public Vector3 head_position_world;
            public Quaternion head_rotation_world;
        }

        [Serializable]
        sealed class DepthRecord
        {
            public int index;
            public string depth;
            public int width, height;
            public float tan_left, tan_right, tan_up, tan_down;
            public Vector3 position_world;
            public Quaternion rotation_world;
            public bool timestamp_valid;
            public long timestamp_ns;  // the depth frame's own timestamp, clock as the provider gives it
            public double arrived_monotonic;  // when the frame reached the app
            public double read_monotonic;  // when its readback finished
        }

        CaptureDemo demo;
        QuestFrameSource quest;
        CaptureDepthRecorder depthRecorder;
        Button button, resolutionButton;
        TMP_Text buttonLabel, resolutionLabel;
        // Logged every StatsSeconds while recording, to measure what the headset sustains (adb logcat -s Unity | grep "scene recording").
        const float StatsSeconds = 2;
        float statsSince, statsGrabMs;
        int statsFrames, statsDepth, statsSkipped, statsGrabs;
        string directory;
        StereoCameraRecorder stereo;
        bool stereoClosing;
        float lastPollAt;
        StereoCameraRecorder.Status stereoStatus = new StereoCameraRecorder.Status();
        long statsCaptured;
        int nextFrame, nextDepth, writtenFrames, writtenDepth, skipped, pending;
        StreamWriter eventLog;
        float lastFlushAt;
        BoundaryVisibilityFeature boundary;
        float startedAt;
        double lastTimestamp;
        StreamWriter headLog;
        readonly object frameLock = new object(), depthLock = new object();
        volatile string writeFailure = "";
        static double Monotonic => System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency;

        // Not just != null: in the editor Unity can leave the unset private string as "", which read as a recording
        // that was never started and kept live ask from streaming.
        public bool Recording => !string.IsNullOrEmpty(directory);
        public string Status { get; private set; } = "";

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void AttachToCaptureDemo()
        {
            var demo = FindFirstObjectByType<CaptureDemo>();
            if (demo != null && demo.GetComponent<SceneRecorder>() == null) demo.gameObject.AddComponent<SceneRecorder>();
        }

        void Awake()
        {
            demo = GetComponent<CaptureDemo>();
            quest = GetComponent<QuestFrameSource>();
        }

        void OnDisable() { if (Recording) StopRecording(); }

        void Update()
        {
            if (button == null && demo != null)
            {
                // Right of Shoot, the same height.
                button = demo.AddLauncherButton("Record scene", 1.1f, 0, .9f, 1, Toggle);
                if (button != null) buttonLabel = button.GetComponentInChildren<TMP_Text>();
                // Below it: the saved image size, switchable while not recording.
                resolutionButton = demo.AddLauncherButton("", 1.1f, -.8f, .9f, .6f, ToggleResolution);
                if (resolutionButton != null) { resolutionLabel = resolutionButton.GetComponentInChildren<TMP_Text>(); ShowResolution(); }
            }
            if (!Recording) return;
            if (writeFailure.Length > 0) { string failure = writeFailure; StopRecording(); Status = failure; Debug.LogWarning("SpatialLive scene recording: " + failure); return; }
            LogHead();
            if (Time.realtimeSinceStartup - lastFlushAt >= 1) { headLog?.Flush(); eventLog?.Flush(); lastFlushAt = Time.realtimeSinceStartup; }
            if (mode == Mode.Jpeg) TryFrame();
            else if (!PollStereo()) return;
            LogStats();
            if (buttonLabel != null) buttonLabel.text = $"Stop ({FramesSoFar})";
        }

        // The app keeps recording through a pause (headset off, system menu); the camera may need a restart after a
        // long one (QuestFrameSource), and the gap shows in every stream's timestamps.
        void OnApplicationPause(bool paused)
        {
            if (!Recording) return;
            LogEvent(paused ? "pause" : "resume");
            headLog?.Flush(); eventLog?.Flush();
        }

        void OnApplicationFocus(bool focused) { if (Recording) LogEvent(focused ? "focus" : "unfocus"); }

        void LogEvent(string name, string detail = "")
        {
            eventLog?.WriteLine(string.Format(CultureInfo.InvariantCulture, "{0:F6},{1:F6},{2},{3}",
                Monotonic, Time.realtimeSinceStartupAsDouble, name, detail.Replace(',', ';')));
            Debug.Log($"SpatialLive scene recording: event {name} {detail}");
        }

        void SetBoundaryHidden(bool hidden)
        {
            if (boundary == null) boundary = OpenXRSettings.Instance != null ? OpenXRSettings.Instance.GetFeature<BoundaryVisibilityFeature>() : null;
            if (boundary == null || !boundary.enabled) { LogEvent("boundary", "feature unavailable"); return; }
            var result = boundary.TryRequestBoundaryVisibility(hidden ? XrBoundaryVisibility.VisibilitySuppressed : XrBoundaryVisibility.VisibilityNotSuppressed);
            LogEvent("boundary", $"requested {(hidden ? "hidden" : "shown")}: {(int)result} {result}, now {boundary.currentVisibility}");
        }

        long FramesSoFar => mode == Mode.Jpeg ? writtenFrames : stereoStatus.cameras.Length > 0 ? stereoStatus.cameras[0].captured : 0;

        // Stereo video -> JPEG 1/2 -> JPEG full -> stereo video.
        void ToggleResolution()
        {
            if (Recording || stereoClosing) return;
            if (mode == Mode.StereoVideo) { mode = Mode.Jpeg; downscale = 2; }
            else if (downscale == 2) downscale = 1;
            else mode = Mode.StereoVideo;
            ShowResolution();
        }

        void ShowResolution()
        {
            if (resolutionLabel != null) resolutionLabel.text = mode == Mode.StereoVideo ? "Stereo video" : downscale == 1 ? "JPEG full" : $"JPEG 1/{downscale}";
            if (resolutionButton != null) resolutionButton.interactable = !Recording && !stereoClosing;
            if (button != null) button.interactable = !stereoClosing;
        }

        // Every 0.5 s: the plugin's counts; a failed camera ends the recording. False when the recording stopped.
        bool PollStereo()
        {
            if (stereo == null || Time.realtimeSinceStartup - lastPollAt < 0.5f) return true;
            lastPollAt = Time.realtimeSinceStartup;
            stereoStatus = stereo.Poll();
            if (stereoStatus.state != "failed") return true;
            LogEvent("stereo_failed", stereoStatus.error);
            Status = "Stereo recording failed: " + stereoStatus.error;
            StopRecording();
            return false;
        }

        // Head-from-camera poses in Unity's convention (RgbCameraExtrinsics), and Camera2's raw values in cameras.json.
        void WriteUnityExtrinsics()
        {
            var json = new StringBuilder("{");
            foreach (var eye in new[] { RgbCameraExtrinsics.Eye.Left, RgbCameraExtrinsics.Eye.Right })
            {
                if (!RgbCameraExtrinsics.TryGetWorldPose(eye, new Pose(Vector3.zero, Quaternion.identity), out var pose)) continue;
                if (json.Length > 1) json.Append(',');
                json.Append(string.Format(CultureInfo.InvariantCulture,
                    "\"{0}\":{{\"head_from_camera_position\":[{1},{2},{3}],\"head_from_camera_rotation_xyzw\":[{4},{5},{6},{7}]}}",
                    eye.ToString().ToLowerInvariant(), pose.position.x, pose.position.y, pose.position.z,
                    pose.rotation.x, pose.rotation.y, pose.rotation.z, pose.rotation.w));
            }
            json.Append(",\"convention\":\"Unity: camera looks along +z, +y up; world = head pose x head_from_camera\"}");
            File.WriteAllText(Path.Combine(directory, "unity_extrinsics.json"), json.ToString());
        }

        void LogClocks(string when) =>
            LogEvent("clock", string.Format(CultureInfo.InvariantCulture, "{0} java_nanotime_ns {1} monotonic_s {2:F9}",
                when, StereoCameraRecorder.JavaNanoTime(), Monotonic));

        // After stop: waits until both cameras and files are closed, then gives the cameras back to the provider.
        System.Collections.IEnumerator CloseStereo(StereoCameraRecorder closing, string dir)
        {
            stereoClosing = true;
            ShowResolution();
            if (buttonLabel != null) buttonLabel.text = "Saving...";
            float deadline = Time.realtimeSinceStartup + 8;
            var final = closing.Poll();
            while (!final.released && Time.realtimeSinceStartup < deadline)
            {
                yield return new WaitForSecondsRealtime(0.2f);
                final = closing.Poll();
            }
            bool restored = StereoCameraRecorder.RestoreProviderCamera();
            File.WriteAllText(Path.Combine(dir, "stereo_status.json"), JsonUtility.ToJson(final, true));
            Debug.Log($"SpatialLive scene recording: stereo closed ({(final.released ? "released" : "NOT released after 8 s")}), provider camera restored {restored}: {JsonUtility.ToJson(final)}");
            closing.Dispose();
            stereoClosing = false;
            if (buttonLabel != null) buttonLabel.text = "Record scene";
            ShowResolution();
        }

        void LogStats()
        {
            float elapsed = Time.realtimeSinceStartup - statsSince;
            if (elapsed < StatsSeconds) return;
            int frames = Volatile.Read(ref writtenFrames), depth = Volatile.Read(ref writtenDepth);
            if (mode == Mode.StereoVideo)
            {
                var cams = stereoStatus.cameras;
                long captured = cams.Length > 0 ? cams[0].captured : 0;
                var summary = new StringBuilder();
                foreach (var c in cams) summary.Append($" {c.label}: {c.captured} captured, {c.encoded} encoded, {c.failed} failed, {c.lost} lost, {c.encoded_mb:F0} MB;");
                Debug.Log($"SpatialLive scene recording: stereo {stereoStatus.state}: {(captured - statsCaptured) / elapsed:F1} fps;{summary} {(depth - statsDepth) / elapsed:F1} depth/s, app {1 / Mathf.Max(Time.smoothDeltaTime, 1e-4f):F0} fps");
                statsCaptured = captured;
                statsSince = Time.realtimeSinceStartup;
                statsDepth = depth;
                return;
            }
            Debug.Log($"SpatialLive scene recording: recording 1/{downscale}: {(frames - statsFrames) / elapsed:F1} frames/s written, " +
                $"{(skipped - statsSkipped) / elapsed:F1}/s app frames with all writers busy, {(depth - statsDepth) / elapsed:F1} depth/s, " +
                $"grab {statsGrabMs / Mathf.Max(1, statsGrabs):F1} ms on the main thread, {Volatile.Read(ref pending)} writes pending, " +
                $"app {1 / Mathf.Max(Time.smoothDeltaTime, 1e-4f):F0} fps");
            statsSince = Time.realtimeSinceStartup;
            statsFrames = frames; statsDepth = depth; statsSkipped = skipped;
            statsGrabMs = 0; statsGrabs = 0;
        }

        void Toggle()
        {
            if (Recording) StopRecording();
            else StartRecording();
        }

        void StartRecording()
        {
            if (stereoClosing) return;
            if (mode == Mode.StereoVideo && !StereoCameraRecorder.HasPermission())
            {
                // Camera2 needs android.permission.CAMERA as well as the headset camera permission.
                StereoCameraRecorder.RequestPermission();
                Status = "Allow camera access, then press Record again.";
                if (buttonLabel != null) buttonLabel.text = "Allow camera, then again";
                return;
            }
            if (depthRecorder == null) depthRecorder = GetComponent<CaptureDepthRecorder>();
            string id = DateTime.UtcNow.ToString("yyyyMMdd-HHmmss");
            directory = Path.Combine(Application.persistentDataPath, "recordings", id);
            if (mode == Mode.Jpeg) Directory.CreateDirectory(Path.Combine(directory, "rgb"));
            Directory.CreateDirectory(Path.Combine(directory, "depth"));
            nextFrame = nextDepth = writtenFrames = writtenDepth = skipped = 0;
            Interlocked.Exchange(ref pending, 0);
            startedAt = Time.realtimeSinceStartup;
            lastTimestamp = 0;
            writeFailure = "";
            statsSince = startedAt;
            statsFrames = statsDepth = statsSkipped = statsGrabs = 0;
            statsGrabMs = 0;
            headLog = new StreamWriter(Path.Combine(directory, "head.csv"), false, new UTF8Encoding(false));
            headLog.WriteLine("monotonic,realtime,frame,px,py,pz,qx,qy,qz,qw");
            eventLog = new StreamWriter(Path.Combine(directory, "events.csv"), false, new UTF8Encoding(false));
            eventLog.WriteLine("monotonic,realtime,event,detail");
            LogEvent("start", mode == Mode.StereoVideo ? $"stereo video {stereoWidth}x{stereoHeight} @{stereoFps} {stereoBitrate} bps" : $"jpeg downscale {downscale}");
            SetBoundaryHidden(true);
            LogClocks("start");
            stereoStatus = new StereoCameraRecorder.Status();
            statsCaptured = 0;
            lastPollAt = 0;
            if (mode == Mode.StereoVideo)
            {
                WriteUnityExtrinsics();
                stereo = new StereoCameraRecorder();
                string error = stereo.Start(directory, stereoWidth, stereoHeight, stereoFps, stereoBitrate);
                if (error.Length > 0)
                {
                    LogEvent("stereo_failed", error);
                    stereo.Dispose();
                    stereo = null;
                    StopRecording();
                    Status = "Stereo recording could not start: " + error;
                    if (buttonLabel != null) buttonLabel.text = "Failed: see log";
                    Debug.LogWarning("SpatialLive scene recording: " + Status);
                    return;
                }
            }
            if (depthRecorder != null)
            {
                depthRecorder.RecordingDepthWanted = true;
                depthRecorder.LiveDepthRead += OnDepth;
            }
            Status = "Recording to " + directory;
            Debug.Log("SpatialLive scene recording: " + Status);
            ShowResolution();
        }

        void StopRecording()
        {
            if (depthRecorder != null)
            {
                depthRecorder.RecordingDepthWanted = false;
                depthRecorder.LiveDepthRead -= OnDepth;
            }
            LogClocks("stop");
            LogEvent("stop");
            SetBoundaryHidden(false);
            if (stereo != null)
            {
                stereo.Stop();
                // Disabled (app closing): the plugin still finishes its files on its own thread.
                if (isActiveAndEnabled) StartCoroutine(CloseStereo(stereo, directory));
                else stereo.Dispose();
                stereo = null;
            }
            headLog?.Dispose();
            headLog = null;
            eventLog?.Dispose();
            eventLog = null;
            float seconds = Time.realtimeSinceStartup - startedAt;
            if (mode == Mode.StereoVideo) Status = $"Recorded {FramesSoFar} stereo frames and {writtenDepth} depth snapshots in {seconds:F0} s to {directory}";
            else Status = $"Recorded {writtenFrames} frames ({writtenFrames / Mathf.Max(seconds, 1e-3f):F1}/s, {skipped} app frames with all writers busy" +
                $") and {writtenDepth} depth snapshots in {seconds:F0} s to {directory}";
            Debug.Log("SpatialLive scene recording: " + Status);
            directory = null;
            if (buttonLabel != null && !stereoClosing) buttonLabel.text = "Record scene";
            ShowResolution();
        }

        // Head pose as the app sees it this frame (Unity predicts it for display); the monotonic time is now.
        void LogHead()
        {
            var head = Camera.main;
            if (head == null || headLog == null) return;
            var p = head.transform.position; var q = head.transform.rotation;
            headLog.WriteLine(string.Format(CultureInfo.InvariantCulture, "{0:F6},{1:F6},{2},{3:F6},{4:F6},{5:F6},{6:F7},{7:F7},{8:F7},{9:F7}",
                Monotonic, Time.realtimeSinceStartupAsDouble, Time.frameCount, p.x, p.y, p.z, q.x, q.y, q.z, q.w));
        }

        // Every new camera image, as long as a writer is free; a capture keeps the camera meanwhile.
        void TryFrame()
        {
            // Writers busy: the image is left for the next app frame, or lost; gaps show in the image timestamps.
            // (Acquiring it just to look would use it up: the provider hands each image out once.)
            if (demo.Busy) return;
            if (Volatile.Read(ref pending) >= parallelWrites) { skipped++; return; }
            var head = Camera.main;
            float grabStart = Time.realtimeSinceStartup;
            if (!quest.TryGrabRaw("recording", lastTimestamp, downscale, out var rgb, out var metadata, out _)) return;
            statsGrabMs += (Time.realtimeSinceStartup - grabStart) * 1000;
            statsGrabs++;
            lastTimestamp = metadata.sensor_timestamp_seconds;
            int index = nextFrame++;
            int width = metadata.image_width / downscale, height = metadata.image_height / downscale;
            var record = new FrameRecord
            {
                index = index, rgb = $"rgb/{index:D6}.jpg", width = width, height = height,
                capture = metadata, grabbed_monotonic = Monotonic,
                head_position_world = head != null ? head.transform.position : Vector3.zero,
                head_rotation_world = head != null ? head.transform.rotation : Quaternion.identity,
            };
            string line = JsonUtility.ToJson(record);
            string root = directory;
            int quality = jpegQuality;
            Interlocked.Increment(ref pending);
            Task.Run(() =>
            {
                try
                {
                    var jpeg = ImageConversion.EncodeArrayToJPG(rgb, GraphicsFormat.R8G8B8_SRGB, (uint)width, (uint)height, 0, quality);
                    File.WriteAllBytes(Path.Combine(root, record.rgb), jpeg);
                    // Listed only once its file exists.
                    lock (frameLock) File.AppendAllText(Path.Combine(root, "frames.jsonl"), line + "\n");
                    Interlocked.Increment(ref writtenFrames);
                }
                catch (Exception exception) { writeFailure = "Recording stopped: " + exception.Message; }
                finally { Interlocked.Decrement(ref pending); }
            });
        }

        void OnDepth(DepthSnapshot depth, Pose pose, long? stamp, double arrived)
        {
            if (!Recording) return;
            int index = nextDepth++;
            var record = new DepthRecord
            {
                index = index, depth = $"depth/{index:D6}.bin", width = depth.Width, height = depth.Height,
                tan_left = depth.TanLeft, tan_right = depth.TanRight, tan_up = depth.TanUp, tan_down = depth.TanDown,
                position_world = pose.position, rotation_world = pose.rotation,
                timestamp_valid = stamp.HasValue, timestamp_ns = stamp ?? 0,
                arrived_monotonic = arrived, read_monotonic = Monotonic,
            };
            string line = JsonUtility.ToJson(record);
            var values = depth.Values;  // never modified after the snapshot is made
            string root = directory;
            Task.Run(() =>
            {
                try
                {
                    var bytes = new byte[values.Length * 4];
                    Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
                    File.WriteAllBytes(Path.Combine(root, record.depth), bytes);
                    lock (depthLock) File.AppendAllText(Path.Combine(root, "depth.jsonl"), line + "\n");
                    Interlocked.Increment(ref writtenDepth);
                }
                catch (Exception exception) { writeFailure = "Recording stopped: " + exception.Message; }
            });
        }
    }
}
