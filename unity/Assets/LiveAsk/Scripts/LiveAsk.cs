using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TMPro;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Networking;
using UnityEngine.UI;
using SpatialLive.Positioning;
using SpatialLive.Capture;

namespace SpatialLive.LiveAsk
{
    // Ask the room while you walk. While on, posed RGB frames and depth snapshots stream to the live ask server
    // (qwen3d_turbo/tools/live_ask.py on the GPU machine, reached at 127.0.0.1:8001 through adb reverse + ssh -L).
    // Holding a pinch (PinchSelect) or the Ask button records a spoken question; the server answers from what has
    // streamed so far: the answer is shown in a chat panel and spoken, and a found object's 3D points are drawn where
    // they are in the room, so they stay on it as you walk. The records are SceneRecorder's JPEG-mode records.
    // In the in-room UI (QuestUi) it works in the background instead: it streams on its own once the camera is ready
    // (retrying every few seconds while the server cannot be reached), shows no chat or buttons, says nothing, and
    // answers RoomGrounding's "where is" questions as its IGroundingSource (SAM 3 and Qwen-3D combined on the server).
    public sealed class LiveAsk : MonoBehaviour, IGroundingSource
    {
        public string server = "http://127.0.0.1:8001";
        // The server as reached now: straight over Wi-Fi when tools/quest_link.sh says where (ServerAddress).
        string Server => ServerAddress.Rewrite(server);
        [Tooltip("Seconds between frame uploads (at most one in flight).")]
        public float frameInterval = 0.4f;
        [Tooltip("Seconds between depth uploads (at most one in flight).")]
        public float depthInterval = 0.4f;
        [Range(1, 4)] public int downscale = 2;
        [Range(1, 100)] public int jpegQuality = 85;
        public int askTimeoutSeconds = 90;
        [Tooltip("While an object is tracked, frames for the server come from the tracker, at most this often (s).")]
        public float frameIntervalWhileTracking = 1f;
        [Tooltip("SAM 3 must cover at least this share of the answer's points in view to start following.")]
        [Range(0, 1)] public float minCoverage = 0.2f;
        [Tooltip("An answer not yet outlined is retried this often (s), for this long (s).")]
        public float retrySeconds = 1f, retryForSeconds = 30f;

        [Serializable]
        sealed class FrameRecord
        {
            public int index;
            public string rgb;
            public int width, height;
            public CaptureMetadata capture;
            public double grabbed_monotonic;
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
            public long timestamp_ns;
            public double arrived_monotonic;
            public double read_monotonic;
        }

        [Serializable]
        sealed class AskResponse
        {
            public string question, asked, kind, answer, raw, target, error, more_id;
            public float[] center, size;
            public int views, parts;
        }

        // One more object of a several-object question (/v1/live/more): not ready yet, or the object; the last one
        // carries the sentence for them all.
        [Serializable]
        sealed class MoreResponse
        {
            public bool ready, last, found;
            public string target, answer, raw, error;
            public float[] center;
        }

        // The newest ground answer: SAM 3 outlines it in a camera frame where the 3D points agree, then EdgeTAM follows it.
        sealed class Target
        {
            public string Label;
            public List<Vector3> Points;
            public Vector3 Center;
            public Color Colour;
            public float Since, NextTry;
            public string RequestId;  // the /v1/segment answer being followed, once found
            // Its colour, learned when it is first outlined (shared with RoomGrounding's object), and how many tries in
            // a row found nothing at the last seen spot while it was in view: from MissesBeforeNameSearch on, it is
            // taken to have moved and is looked for by name.
            public ObjectMerge.ObjectColour Look;
            public int Misses;
            public string LastNote = "";
            public TextMeshPro Tag;
            // Set for an object looked for in the background (FindAgain): it is tracked into this cue, quietly.
            public TrackCue Cue;
        }
        // Objects lost while not focused, looked for when the focused one does not need SAM 3 (LiveTracking.MultiTrack).
        readonly List<Target> others = new List<Target>();

        static readonly Color[] Colours = { new Color(1f, .2f, .85f), new Color(.15f, .85f, 1f), new Color(1f, .85f, .1f) };
        static double Monotonic => System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency;

        CaptureDemo demo;
        QuestFrameSource quest;
        CaptureDepthRecorder depthRecorder;
        SceneRecorder sceneRecorder;
        QuestVoiceInput voice;
        Button toggleButton, askButton;
        TMP_Text toggleLabel, askLabel;
        TMP_FontAsset font;
        LiveTracking tracking;
        ObjectPositioning positioning;
        SegmentationClient segmentation;

        bool streaming, resetting, asking, voiceMine;
        int framesSent, depthSent, frameIndex, depthIndex;
        float lastFrameAt, lastDepthAt;
        double lastTimestamp;
        bool frameInFlight, depthInFlight;
        string uploadError = "";
        // Newest depth snapshot from the readback, not yet sent.
        DepthRecord newestDepth;
        float[] newestValues;

        Canvas chat;
        RectTransform chatRect;
        TextMeshProUGUI chatText, statusText;
        readonly List<string> lines = new List<string>();
        Target target;
        bool segmenting;
        int colourNext;

        AndroidJavaObject tts;
        bool ttsReady;

        // Background mode: the in-room UI asks through IGroundingSource and shows the answers itself.
        bool Headless => demo != null && demo.InRoomUi;
        float nextConnectAt;
        public bool Mock => false;
        public string Problem { get; private set; } = "";
        public int FramesSent => framesSent;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void AttachToCaptureDemo()
        {
            var demo = FindFirstObjectByType<CaptureDemo>();
            if (demo != null && demo.GetComponent<LiveAsk>() == null) demo.gameObject.AddComponent<LiveAsk>();
        }

        void Awake()
        {
            demo = GetComponent<CaptureDemo>();
            quest = GetComponent<QuestFrameSource>();
            font = Resources.Load<TMP_FontAsset>(CaptureDemo.UiFontPath);
            segmentation = GetComponent<SegmentationClient>();
        }

        void Start()
        {
            depthRecorder = GetComponent<CaptureDepthRecorder>();
            sceneRecorder = GetComponent<SceneRecorder>();
            tracking = GetComponent<LiveTracking>();
            if (tracking != null) tracking.FrameGrabbed += OnTrackerFrame;
            if (demo != null) demo.ClearPanelsRequested += ForgetTarget;
            voice = GetComponent<QuestVoiceInput>();
            if (voice != null) { voice.Transcribed += OnVoiceText; voice.Heard += OnVoiceHeard; voice.Changed += OnVoiceChanged; }
            BuildChat();
            StartTts();
        }

        void OnDestroy()
        {
            if (PinchSelect.AskHandler == (Func<string, Vector3, bool>)OnAsk) PinchSelect.AskHandler = null;
            if (voice != null) { voice.Transcribed -= OnVoiceText; voice.Heard -= OnVoiceHeard; voice.Changed -= OnVoiceChanged; }
            if (depthRecorder != null) depthRecorder.LiveDepthRead -= OnDepth;
            if (tracking != null) tracking.FrameGrabbed -= OnTrackerFrame;
            if (demo != null) demo.ClearPanelsRequested -= ForgetTarget;
            if (target?.Tag != null) Destroy(target.Tag.gameObject);
            if (chat != null) Destroy(chat.gameObject);
            try { tts?.Call("shutdown"); } catch (Exception) { }
            tts?.Dispose();
        }

        void Update()
        {
            if (Headless && !streaming && !resetting && demo.CameraReady && Time.realtimeSinceStartup >= nextConnectAt)
            {
                nextConnectAt = Time.realtimeSinceStartup + 5;
                StartCoroutine(StartStreaming());
            }
            if (toggleButton == null && demo != null && !Headless)
            {
                // Left of Shoot, the same height; Ask below it.
                toggleButton = demo.AddLauncherButton("Ask live", -1.1f, 0, .9f, 1, Toggle);
                if (toggleButton != null) toggleLabel = toggleButton.GetComponentInChildren<TMP_Text>();
                askButton = demo.AddLauncherButton("Ask", -1.1f, -.8f, .9f, .6f, AskButton);
                if (askButton != null) askLabel = askButton.GetComponentInChildren<TMP_Text>();
                RefreshButtons();
            }
            if (streaming && sceneRecorder != null && sceneRecorder.Recording) { StopStreaming("Paused: scene recording uses the camera."); }
            if (streaming && !resetting)
            {
                if (depthRecorder != null) depthRecorder.LiveDepthWanted = true;  // live tracking may have switched it off
                TrySendFrame();
                TrySendDepth();
            }
            PlaceChat();
            UpdateTarget();
            UpdateStatus();
        }

        // ---------------------------------------------------------------- streaming

        void Toggle()
        {
            if (streaming) StopStreaming("Stopped. Answers use what was sent so far.");
            else StartCoroutine(StartStreaming());
        }

        IEnumerator StartStreaming()
        {
            if (sceneRecorder != null && sceneRecorder.Recording) { Say("system", "Stop the scene recording first."); yield break; }
            resetting = true;
            streaming = true;
            RefreshButtons();
            using (var request = UnityWebRequest.PostWwwForm(Server + "/v1/live/reset", ""))
            {
                request.timeout = 10;
                yield return request.SendWebRequest();
                if (request.result != UnityWebRequest.Result.Success)
                {
                    resetting = streaming = false;
                    RefreshButtons();
                    Problem = "Can't reach the server";
                    Say("system", "Can't reach the live server (" + request.error + "). Check the tunnel and adb reverse tcp:8001.");
                    yield break;
                }
            }
            framesSent = depthSent = frameIndex = depthIndex = 0;
            lastTimestamp = 0;
            uploadError = "";
            newestDepth = null;
            if (depthRecorder != null) { depthRecorder.LiveDepthRead -= OnDepth; depthRecorder.LiveDepthRead += OnDepth; }
            if (!Headless) PinchSelect.AskHandler = OnAsk;
            Problem = "";
            resetting = false;
            Say("system", "Streaming. Walk around, then hold a pinch and ask, e.g. “Is there a plant?” or “Show me the kettle.”");
            RefreshButtons();
        }

        // The menu's Reset map: the server forgets the walk so far (frames, depth, Qwen-3D's cached features) and the
        // map grows again from the next frame. Not streaming, it starts streaming, which resets as well.
        public void ResetMap(Action<string> done)
        {
            if (resetting) { done?.Invoke("Already resetting"); return; }
            if (!streaming) { StartCoroutine(StartStreaming()); done?.Invoke("Map reset: walk around to map the room again"); return; }
            StartCoroutine(ResetWhileStreaming(done));
        }

        IEnumerator ResetWhileStreaming(Action<string> done)
        {
            resetting = true;  // no new uploads; one already on its way would land in the new map
            RefreshButtons();
            float until = Time.realtimeSinceStartup + 3;
            while ((frameInFlight || depthInFlight) && Time.realtimeSinceStartup < until) yield return null;
            using (var request = UnityWebRequest.PostWwwForm(Server + "/v1/live/reset", ""))
            {
                request.timeout = 10;
                yield return request.SendWebRequest();
                resetting = false;
                RefreshButtons();
                if (request.result != UnityWebRequest.Result.Success)
                {
                    Debug.LogWarning("SpatialLive live ask: map reset failed: " + request.error);
                    done?.Invoke("Could not reset the map (" + request.error + ")");
                    yield break;
                }
            }
            Debug.Log($"SpatialLive live ask: map reset after {framesSent} frames, {depthSent} depth");
            framesSent = depthSent = frameIndex = depthIndex = 0;
            lastTimestamp = 0;
            newestDepth = null;
            Say("system", "Map reset. Walk around to map the room again.");
            done?.Invoke("Map reset: walk around to map the room again");
        }

        void StopStreaming(string message)
        {
            streaming = false;
            if (depthRecorder != null) { depthRecorder.LiveDepthRead -= OnDepth; depthRecorder.LiveDepthWanted = false; }
            // Questions still go to the server about the walk so far, so the handler stays.
            if (message != null) Say("system", message);
            RefreshButtons();
        }

        void TrySendFrame()
        {
            // While tracking, the tracker grabs the camera images and hands some on (OnTrackerFrame).
            if (tracking != null && tracking.Tracking) return;
            if (frameInFlight || segmenting || demo == null || demo.Busy || Time.realtimeSinceStartup - lastFrameAt < frameInterval) return;
            if (!quest.TryGrabRaw("live-ask", lastTimestamp, downscale, out var rgb, out var metadata, out _)) return;
            SendFrame(rgb, metadata, downscale);
        }

        void OnTrackerFrame(byte[] rgb, CaptureMetadata metadata, int scale)
        {
            if (!streaming || resetting || frameInFlight || Time.realtimeSinceStartup - lastFrameAt < frameIntervalWhileTracking) return;
            SendFrame(rgb, metadata, scale);
        }

        void SendFrame(byte[] rgb, CaptureMetadata metadata, int downscale)
        {
            lastFrameAt = Time.realtimeSinceStartup;
            lastTimestamp = metadata.sensor_timestamp_seconds;
            var head = Camera.main;
            int width = metadata.image_width / downscale, height = metadata.image_height / downscale;
            var record = new FrameRecord
            {
                index = frameIndex++, rgb = "", width = width, height = height, capture = metadata, grabbed_monotonic = Monotonic,
                head_position_world = head != null ? head.transform.position : Vector3.zero,
                head_rotation_world = head != null ? head.transform.rotation : Quaternion.identity,
            };
            string meta = JsonUtility.ToJson(record);
            int quality = jpegQuality;
            frameInFlight = true;
            Task.Run(() => ImageConversion.EncodeArrayToJPG(rgb, GraphicsFormat.R8G8B8_SRGB, (uint)width, (uint)height, 0, quality))
                .ContinueWith(task => MainThread(() =>
                {
                    if (task.IsFaulted) { frameInFlight = false; uploadError = task.Exception?.GetBaseException().Message; return; }
                    StartCoroutine(Upload("/v1/live/frame", meta, "image", task.Result, "frame.jpg", "image/jpeg", ok =>
                    {
                        frameInFlight = false;
                        if (ok) framesSent++;
                    }));
                }));
        }

        void OnDepth(DepthSnapshot depth, Pose pose, long? stamp, double arrived)
        {
            if (!streaming) return;
            newestDepth = new DepthRecord
            {
                index = depthIndex++, depth = "", width = depth.Width, height = depth.Height,
                tan_left = depth.TanLeft, tan_right = depth.TanRight, tan_up = depth.TanUp, tan_down = depth.TanDown,
                position_world = pose.position, rotation_world = pose.rotation,
                timestamp_valid = stamp.HasValue, timestamp_ns = stamp ?? 0, arrived_monotonic = arrived, read_monotonic = Monotonic,
            };
            newestValues = depth.Values;  // never modified after the snapshot is made
        }

        void TrySendDepth()
        {
            if (depthInFlight || newestDepth == null || Time.realtimeSinceStartup - lastDepthAt < depthInterval) return;
            var record = newestDepth;
            var values = newestValues;
            newestDepth = null;
            lastDepthAt = Time.realtimeSinceStartup;
            string meta = JsonUtility.ToJson(record);
            depthInFlight = true;
            Task.Run(() =>
            {
                var bytes = new byte[values.Length * 4];
                Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);  // little endian on Quest
                return bytes;
            }).ContinueWith(task => MainThread(() =>
            {
                if (task.IsFaulted) { depthInFlight = false; return; }
                StartCoroutine(Upload("/v1/live/depth", meta, "depth", task.Result, "depth.bin", "application/octet-stream", ok =>
                {
                    depthInFlight = false;
                    if (ok) depthSent++;
                }));
            }));
        }

        IEnumerator Upload(string path, string meta, string field, byte[] data, string file, string type, Action<bool> done)
        {
            var form = new List<IMultipartFormSection>
            {
                new MultipartFormDataSection("meta", meta),
                new MultipartFormFileSection(field, data, file, type),
            };
            using var request = UnityWebRequest.Post(Server + path, form);
            request.timeout = 10;
            yield return request.SendWebRequest();
            bool ok = request.result == UnityWebRequest.Result.Success;
            if (!ok)
            {
                uploadError = $"{path}: {request.error}";
                Debug.LogWarning("SpatialLive live ask: upload failed " + uploadError);
            }
            else uploadError = "";
            done(ok);
        }

        // ---------------------------------------------------------------- questions

        void AskButton()
        {
            if (voice == null) return;
            if (voice.Active)
            {
                if (voice.Listening) voice.StopListening();
                else { voice.Cancel(); voiceMine = false; }
                return;
            }
            voiceMine = true;
            voice.Begin();
        }

        void OnVoiceChanged()
        {
            if (voiceMine && voice != null && !voice.Active && !asking) { voiceMine = false; }
            RefreshButtons();
        }

        void OnVoiceHeard(string text) { if (voiceMine) SetStatus("“" + text + "”"); }

        void OnVoiceText(string text)
        {
            if (!voiceMine) return;
            voiceMine = false;
            OnAsk(text, Vector3.zero);
        }

        // A spoken question (PinchSelect's hold or the Ask button). True: taken.
        bool OnAsk(string question, Vector3 at)
        {
            question = question.Trim();
            if (question.Length == 0) return false;
            if (asking) { Say("system", "Still answering the last question."); return true; }
            StartCoroutine(Ask(question));
            return true;
        }

        IEnumerator Ask(string question)
        {
            asking = true;
            Say("you", question);
            SetStatus("Thinking...");
            RefreshButtons();
            float started = Time.realtimeSinceStartup;
            var form = new List<IMultipartFormSection> { new MultipartFormDataSection("question", question) };
            using (var request = UnityWebRequest.Post(Server + "/v1/live/ask", form))
            {
                request.timeout = askTimeoutSeconds;
                yield return request.SendWebRequest();
                asking = false;
                RefreshButtons();
                if (request.result != UnityWebRequest.Result.Success)
                {
                    Say("system", $"The live server did not answer ({request.error}).");
                    yield break;
                }
                string json = request.downloadHandler.text;
                AskResponse response;
                try { response = JsonUtility.FromJson<AskResponse>(json); }
                catch (Exception exception) { Say("system", "Unreadable answer: " + exception.Message); yield break; }
                if (!string.IsNullOrEmpty(response.error)) { Say("system", response.error); yield break; }
                float seconds = Time.realtimeSinceStartup - started;
                string answer = string.IsNullOrWhiteSpace(response.answer) ? response.raw : response.answer;
                Say("agent", $"{answer}  <size=70%><color=#8A96A8>({seconds:F1} s, {response.views} views)</color></size>");
                Speak(answer);
                Debug.Log($"SpatialLive live ask: ask \"{question}\" -> {response.kind} \"{answer}\" in {seconds:F1} s");
                if (response.kind == "ground")
                {
                    var points = ParsePoints(json);
                    if (points.Count > 0) SetTarget(points, response.center, string.IsNullOrEmpty(response.target) ? question : response.target);
                }
            }
        }

        // "points": [[x, y, z], ...] (JsonUtility cannot read nested arrays).
        static List<Vector3> ParsePoints(string json)
        {
            var points = new List<Vector3>();
            int key = json.IndexOf("\"points\"", StringComparison.Ordinal);
            if (key < 0) return points;
            int start = json.IndexOf('[', key);
            if (start < 0) return points;
            int depth = 0, end = start;
            for (; end < json.Length; end++)
            {
                if (json[end] == '[') depth++;
                else if (json[end] == ']' && --depth == 0) break;
            }
            var numbers = new List<float>(4096 * 3);
            var token = new StringBuilder();
            for (int i = start + 1; i < end; i++)
            {
                char c = json[i];
                if (char.IsDigit(c) || c == '-' || c == '.' || c == 'e' || c == 'E' || c == '+') token.Append(c);
                else if (token.Length > 0)
                {
                    numbers.Add(float.Parse(token.ToString(), NumberStyles.Float, CultureInfo.InvariantCulture));
                    token.Clear();
                }
            }
            for (int i = 0; i + 2 < numbers.Count; i += 3) points.Add(new Vector3(numbers[i], numbers[i + 1], numbers[i + 2]));
            return points;
        }

        // ---------------------------------------------------------------- RoomGrounding's questions

        // Any question about the room (mode=chat): a "where is" question comes back with the object's points, any other
        // with Qwen-3D's short answer. about: the object "it" means. Errors come back in the answer's error, with a short
        // line for the user in its answer.
        public void Ask(string question, string about, Vector3? aim, Action<GroundingAnswer> answered) =>
            StartCoroutine(AskToGround(question, about, answered));

        IEnumerator AskToGround(string question, string about, Action<GroundingAnswer> answered)
        {
            var result = new GroundingAnswer { question = question, target = GroundingAnswer.TargetOf(question) };
            float started = Time.realtimeSinceStartup;
            var form = new List<IMultipartFormSection>
            {
                new MultipartFormDataSection("question", question), new MultipartFormDataSection("mode", "chat"),
            };
            if (!string.IsNullOrEmpty(about)) form.Add(new MultipartFormDataSection("about", about));
            string moreId;
            using (var request = UnityWebRequest.Post(Server + "/v1/live/ask", form))
            {
                request.timeout = askTimeoutSeconds;
                yield return request.SendWebRequest();
                if (request.result != UnityWebRequest.Result.Success)
                {
                    Problem = "Can't reach the server";
                    result.error = request.error;
                    result.answer = "Can't reach the server. Try again in a moment";
                    answered(result);
                    yield break;
                }
                string json = request.downloadHandler.text;
                AskResponse response = null;
                try { response = JsonUtility.FromJson<AskResponse>(json); }
                catch (Exception exception) { result.error = exception.Message; }
                if (response != null)
                {
                    if (!string.IsNullOrEmpty(response.target)) result.target = response.target;
                    result.kind = response.kind ?? "";
                    result.asked = response.asked ?? "";
                    result.error = response.error;
                    // The server's own line when it has one (not enough seen yet, not a "where is" question).
                    result.answer = !string.IsNullOrEmpty(response.error) && string.IsNullOrEmpty(response.answer)
                        ? "Look around a little first, then ask again" : (response.answer ?? "").TrimEnd('.');
                    if (string.IsNullOrEmpty(response.error)) result.points = ParsePoints(json);
                    // Follow it live with EdgeTAM once it is in view (Outline: SAM 3 on the current frame, where the points agree).
                    if (result.points.Count > 0) SetTarget(result.points, response.center, result.target, result.colour);
                    Debug.Log($"SpatialLive live ask: {response.kind} \"{question}\"" + (string.IsNullOrEmpty(response.asked) ? "" : $" as \"{response.asked}\"") + $" -> {response.answer} {response.target}: {result.points.Count} points, {response.raw}, " +
                              $"{Time.realtimeSinceStartup - started:F1} s, {response.views} views" + (string.IsNullOrEmpty(response.more_id) ? "" : $", {response.parts} objects asked"));
                }
                if (response == null || string.IsNullOrEmpty(response.more_id) || !string.IsNullOrEmpty(response.error))
                {
                    answered(result);
                    yield break;
                }
                // Several objects asked: this first one now, then each of the others as the server finds it.
                moreId = response.more_id;
                result.several = result.more = true;
                answered(result);
            }
            yield return FetchMore(question, moreId, started, answered);
        }

        // The other objects of a several-object question, one by one from /v1/live/more, each answered as it comes.
        IEnumerator FetchMore(string question, string moreId, float started, Action<GroundingAnswer> answered)
        {
            for (int index = 0; ; )
            {
                var part = new GroundingAnswer { question = question, kind = "ground", several = true, more = true };
                string json = null;
                using (var request = UnityWebRequest.Get($"{Server}/v1/live/more/{moreId}?index={index}"))
                {
                    request.timeout = askTimeoutSeconds;
                    yield return request.SendWebRequest();
                    if (request.result == UnityWebRequest.Result.Success) json = request.downloadHandler.text;
                }
                MoreResponse more = null;
                try { if (json != null) more = JsonUtility.FromJson<MoreResponse>(json); } catch (Exception) { }
                if (more == null)
                {
                    // Lost the rest: end the question with what was marked.
                    part.more = false;
                    part.answer = "I couldn't get the other objects";
                    answered(part);
                    yield break;
                }
                if (!more.ready) { yield return new WaitForSecondsRealtime(.4f); continue; }
                part.target = more.target;
                if (more.found) part.points = ParsePoints(json);
                part.more = !more.last;
                if (more.last) part.answer = (more.answer ?? "").TrimEnd('.');
                if (part.points.Count > 0) SetTarget(part.points, more.center, part.target, part.colour);
                Debug.Log($"SpatialLive live ask: several \"{question}\" -> {more.target}: {(more.found ? part.points.Count + " points" : "not found")}" +
                          (more.last ? $", last: {more.answer}" : "") + $", raw: {more.raw}" + (string.IsNullOrEmpty(more.error) ? "" : $", error: {more.error}") + $", {Time.realtimeSinceStartup - started:F1} s");
                answered(part);
                if (more.last) yield break;
                index++;
            }
        }

        // ---------------------------------------------------------------- the answer's object

        // An object not at its last seen spot on this many in-view tries in a row has moved.
        const int MissesBeforeNameSearch = 2;
        // Raised with where a moved object was found (a surface point on it), so its owner can move it there.
        public event Action<TrackCue, Vector3> Relocated;

        public void FindAgain(TrackCue cue, GroundingAnswer answer)
        {
            others.RemoveAll(t => t.Cue == cue);
            if (cue == null || answer == null || answer.points == null || answer.points.Count == 0) return;
            others.Add(new Target
            {
                Label = answer.target, Points = answer.points, Center = Mean(answer.points), Cue = cue,
                Colour = Colours[colourNext++ % Colours.Length], Since = Time.realtimeSinceStartup, NextTry = 0,
                Look = answer.colour ?? new ObjectMerge.ObjectColour(),
            });
            Debug.Log($"SpatialLive live ask: refind {answer.target} in the background ({others.Count} looked for)");
        }

        // One background search at a time, when the focused one is not due, and only with room in the tracker
        // (a full tracker would let the oldest go for it).
        void UpdateOthers()
        {
            if (others.Count == 0) return;
            if (!LiveTracking.MultiTrack || tracking == null) { others.Clear(); return; }
            others.RemoveAll(t =>
            {
                if (!tracking.Follows(t.Cue)) return false;
                Debug.Log($"SpatialLive live ask: refind {t.Label}: found again in the background");
                return true;
            });
            if (segmenting || asking || tracking.FollowedCount >= LiveTracking.MaxObjects) return;
            if (target != null && !tracking.IsFollowing(target.RequestId) && Time.realtimeSinceStartup >= target.NextTry) return;
            foreach (var t in others)
            {
                if (Time.realtimeSinceStartup < t.NextTry) continue;
                bool long_ = Time.realtimeSinceStartup - t.Since > retryForSeconds;
                t.NextTry = Time.realtimeSinceStartup + (long_ ? retrySeconds * 3 : retrySeconds);
                StartCoroutine(Outline(t));
                return;
            }
        }

        // Start tracking t from instance `instance` of a /v1/segment answer: the focused one into OutsideCue, one
        // looked for in the background into its own cue (not when the tracker filled up meanwhile).
        void StartTracking(Target t, string requestId, int instance)
        {
            if (t.Cue != null && tracking.FollowedCount >= LiveTracking.MaxObjects) return;
            t.RequestId = requestId;
            t.LastNote = "following";
            tracking.Follow(requestId, instance, t.Label, t.Colour, t.Cue);
        }

        // A new ground answer replaces the old one: its tag sits at the 3D answer until SAM 3 outlines it in view.
        void SetTarget(List<Vector3> points, float[] center, string label, ObjectMerge.ObjectColour look = null)
        {
            if (target?.Tag != null) Destroy(target.Tag.gameObject);
            // One object at a time: the new target ends the old one's tracking. With LiveTracking.MultiTrack the old
            // one stays tracked (RoomGrounding keeps its marks) until the tracker lets it go.
            if (tracking != null && !LiveTracking.MultiTrack && tracking.FollowedRequest != null) tracking.Stop();
            var c = center != null && center.Length == 3 ? new Vector3(center[0], center[1], center[2]) : Mean(points);
            target = new Target
            {
                Label = label, Points = points, Center = c, Colour = Colours[colourNext++ % Colours.Length],
                Since = Time.realtimeSinceStartup, NextTry = 0, Look = look ?? new ObjectMerge.ObjectColour(),
            };
            if (Headless) return;  // the room UI's card names it
            target.Tag = MakeTag(label, target.Colour);
            target.Tag.transform.position = c;
        }

        // RoomGrounding picked another answer to track (or none).
        // A pinched object comes with its own outline (requestId, instanceId: the pinch's /v1/segment answer, from
        // a photo just taken), so it is tracked from that at once instead of being looked for again.
        public void Follow(GroundingAnswer answer)
        {
            if (answer == null || answer.points == null || answer.points.Count == 0) { ForgetTarget(); return; }
            SetTarget(answer.points, null, answer.target, answer.colour);
            if (string.IsNullOrEmpty(answer.requestId) || tracking == null) return;
            target.RequestId = answer.requestId;
            target.LastNote = "following";
            // Focused again while still tracked (LiveTracking.MultiTrack): it goes on from that outline.
            if (tracking.IsFollowing(answer.requestId)) { Debug.Log($"SpatialLive live ask: follow {target.Label}: tracked already"); return; }
            tracking.Follow(answer.requestId, answer.instanceId, target.Label, target.Colour);
            Debug.Log($"SpatialLive live ask: follow {target.Label}: tracking from the pinch's outline #{answer.instanceId} of {answer.requestId}");
        }

        // Clear all: no answer to follow any more.
        void ForgetTarget()
        {
            if (target?.Tag != null) Destroy(target.Tag.gameObject);
            // With LiveTracking.MultiTrack, RoomGrounding lets each removed object go itself.
            if (tracking != null && !LiveTracking.MultiTrack && tracking.FollowedRequest != null) tracking.Stop();
            target = null;
            others.Clear();
        }

        static Vector3 Mean(List<Vector3> points)
        {
            var sum = Vector3.zero;
            foreach (var p in points) sum += p;
            return sum / Mathf.Max(1, points.Count);
        }

        TextMeshPro MakeTag(string label, Color colour)
        {
            var go = new GameObject("Live Ask tag " + label);
            var text = go.AddComponent<TextMeshPro>();
            if (font != null) text.font = font;
            text.text = label;
            text.fontSize = 0.45f;
            text.alignment = TextAlignmentOptions.Bottom;
            text.color = colour;
            text.outlineWidth = 0.2f;
            text.outlineColor = new Color32(0, 0, 0, 255);
            text.rectTransform.sizeDelta = new Vector2(1.2f, 0.2f);
            return text;
        }

        void UpdateTarget()
        {
            UpdateOthers();
            if (target == null) return;
            bool followed = tracking != null && tracking.IsFollowing(target.RequestId);
            if (target.RequestId != null && !followed)
            {
                // The tracker stopped (lost, taken over by a selection, or failed): find it again.
                target.RequestId = null;
                target.Since = Time.realtimeSinceStartup;
            }
            // The tag: on top of the tracked mask while it shows, else at the 3D answer.
            if (target.Tag != null)
            {
                var at = followed && tracking.MaskVisible ? tracking.LabelAnchor + Vector3.up * 0.04f : target.Center;
                target.Tag.transform.position = at;
                var viewer = Camera.main;
                if (viewer != null)
                {
                    var facing = at - viewer.transform.position;
                    if (facing.sqrMagnitude > 1e-6f) target.Tag.transform.rotation = Quaternion.LookRotation(facing);
                }
            }
            if (followed || segmenting || asking || Time.realtimeSinceStartup < target.NextTry) return;
            // The followed object is looked for as long as it is followed: after retryForSeconds only less often, so
            // looking back at it later still finds it.
            bool long_ = Time.realtimeSinceStartup - target.Since > retryForSeconds;
            if (long_ && target.LastNote != "slow") Debug.Log($"SpatialLive live ask: outline {target.Label}: not found for {retryForSeconds:F0} s, still trying every {retrySeconds * 3:F0} s");
            if (long_) target.LastNote = "slow";
            target.NextTry = Time.realtimeSinceStartup + (long_ ? retrySeconds * 3 : retrySeconds);
            StartCoroutine(Outline(target));
        }

        void Note(Target t, string key, string text)
        {
            if (t.LastNote == key) return;
            if (t.Cue != null) { t.LastNote = key; return; }  // a background search says nothing
            t.LastNote = key;
            Say("system", text);
        }

        // One try: a full-size camera frame, SAM 3 on the answer's name, and the instance that covers most of the
        // answer's points projected into that frame (as the pipeline starts tracking: SAM 3's outline where the 3D answer agrees).
        IEnumerator Outline(Target t)
        {
            if (demo == null || demo.Busy || segmentation == null || tracking == null) { Debug.Log($"SpatialLive live ask: outline {t.Label}: skipped (busy or not set up)"); yield break; }
            // A view check first, from the head, so no frame is taken while the object is out of sight.
            var viewer = Camera.main;
            if (viewer != null)
            {
                var local = viewer.transform.InverseTransformPoint(t.Center);
                if (local.z <= 0.05f) { Note(t, "behind", $"The {t.Label} is behind you. Turn around and I'll outline it."); yield break; }
                float h = Mathf.Abs(local.x / local.z), v = Mathf.Abs(local.y / local.z);
                if (h > 0.75f || v > 0.75f) { Note(t, "out", $"The {t.Label} is out of view, to your {(local.x > 0 ? "right" : "left")}."); yield break; }
            }
            segmenting = true;
            try
            {
                // The tracker or the stream may have just taken the newest image (each is handed out once): wait a few
                // frames for the next instead of failing silently.
                byte[] rgb = null; CaptureMetadata metadata = null; string grabError = "";
                for (int tries = 0; tries < 10 && !quest.TryGrabRaw("live-ask-outline", 0, 1, out rgb, out metadata, out grabError); tries++) yield return null;
                if (rgb == null || metadata == null) { Debug.Log($"SpatialLive live ask: outline {t.Label}: no camera image ({grabError})"); yield break; }
                int width = metadata.image_width, height = metadata.image_height;
                var encode = Task.Run(() => ImageConversion.EncodeArrayToJPG(rgb, GraphicsFormat.R8G8B8_SRGB, (uint)width, (uint)height, 0, 90));
                while (!encode.IsCompleted) yield return null;
                if (encode.IsFaulted) yield break;
                if (!CameraModel.TryCreate(metadata, ImageOrientation.Native, out var camera, out _)) yield break;
                // The answer's points in this frame, before asking SAM 3.
                var pixels = new List<Vector2Int>();
                foreach (var p in t.Points)
                    if (camera.TryProject(p, out var px)) pixels.Add(new Vector2Int(Mathf.Clamp(Mathf.RoundToInt(px.x), 0, width - 1), Mathf.Clamp(Mathf.RoundToInt(px.y), 0, height - 1)));
                if (pixels.Count < Mathf.Max(8, t.Points.Count / 20)) { Note(t, "out", $"The {t.Label} is out of view. Look towards its tag."); yield break; }
                var frame = new CapturedFrame(encode.Result, metadata);
                // Finding it again: SAM 3 on the box the answer's 3D points cover in this frame (the 5th to 95th
                // percentile, grown 10%), not a search by name, which missed when the name was vague or the object
                // half in view. A name search is the fallback when the box is too small to mean anything. When the
                // box has found nothing there on MissesBeforeNameSearch tries in a row, the object has moved: a name
                // search over the whole frame, picked by colour (Moved below).
                bool moved = t.Misses >= MissesBeforeNameSearch;
                int[] box = null;
                bool byBox = !moved && PointsBox(pixels, width, height, out box);
                var form = byBox
                    ? SegmentationClient.BuildForm(frame, new SegmentationPrompt { kind = "box", box_xywh = box }, Guid.NewGuid().ToString("N"))
                    : SegmentationClient.BuildForm(frame, t.Label, Guid.NewGuid().ToString("N"));
                if (!byBox) form.Add(new MultipartFormDataSection("method", "sam3"));
                InferenceResponse response = null;
                string error = null;
                using (var request = UnityWebRequest.Post(segmentation.Endpoint, form))
                {
                    request.timeout = 15;
                    yield return request.SendWebRequest();
                    if (request.result != UnityWebRequest.Result.Success) error = request.error;
                    else
                    {
                        try { response = ResponseParser.Parse(request.downloadHandler.text); }
                        catch (Exception exception) { error = exception.Message; }
                    }
                }
                if (t != target && !others.Contains(t)) yield break;  // a newer answer came meanwhile, or no longer looked for
                if (response == null) { Note(t, "segment failed", $"SAM 3 is not reachable ({error})."); Debug.LogWarning("SpatialLive live ask: segment failed: " + error); yield break; }
                if (response.instances.Length == 0)
                {
                    if (moved) { t.Misses = 1; Debug.Log($"SpatialLive live ask: refind {t.Label}: name search: 0 candidates -> no match"); yield break; }
                    if (byBox) t.Misses++;
                    Debug.Log($"SpatialLive live ask: refind {t.Label}: nothing at last seen ({t.Misses} in a row)" + (t.Misses >= MissesBeforeNameSearch ? " -> name search next" : ""));
                    Note(t, "none", $"I can't make out the {t.Label} from here. Get a little closer.");
                    yield break;
                }
                if (moved) { Moved(t, response, camera); yield break; }
                var labels = new Texture2D(2, 2, TextureFormat.RGBA32, false, true);
                try
                {
                    if (!labels.LoadImage(Convert.FromBase64String(response.label_png_b64))) yield break;
                    int lw = labels.width, lh = labels.height;
                    var ids = labels.GetPixels32();
                    var counts = new Dictionary<int, int>();
                    foreach (var px in pixels)
                    {
                        int x = px.x * lw / width, y = px.y * lh / height;
                        int id = ids[(lh - 1 - y) * lw + x].r;  // texture rows run bottom-up
                        if (id > 0) counts[id] = counts.TryGetValue(id, out int n) ? n + 1 : 1;
                    }
                    int best = 0, bestCount = 0;
                    foreach (var pair in counts) if (pair.Value > bestCount) { best = pair.Key; bestCount = pair.Value; }
                    float coverage = (float)bestCount / pixels.Count;
                    Debug.Log($"SpatialLive live ask: outline {t.Label} ({(byBox ? "box " + string.Join(",", box) : "by name")}): {response.instances.Length} SAM 3 instances, {pixels.Count} points in view, best #{best} covers {coverage:P0}");
                    if (best == 0 || coverage < minCoverage)
                    {
                        if (byBox) t.Misses++;
                        Debug.Log($"SpatialLive live ask: refind {t.Label}: not at last seen (coverage {coverage:P0}, {t.Misses} in a row)" +
                                  (t.Misses >= MissesBeforeNameSearch ? " -> name search next" : ""));
                        Note(t, "disagree", $"I can't outline the {t.Label} clearly from here. Get a little closer.");
                        yield break;
                    }
                    t.Misses = 0;
                    if (!t.Look.Known)
                    {
                        t.Look.Learn(Array.Find(response.instances, i => i.instance_id == best));
                        Debug.Log($"SpatialLive live ask: colour of {t.Label}: {t.Look}");
                    }
                    StartTracking(t, response.request_id, best);
                }
                finally { Destroy(labels); }
            }
            finally { segmenting = false; }
        }

        // The object was not at its last seen spot: of SAM 3's instances by name in this frame, the likest in colour,
        // the nearest to last seen of those as alike (ObjectMerge.PickMoved). It is tracked from there and moved there.
        void Moved(Target t, InferenceResponse response, CameraModel camera)
        {
            if (positioning == null) positioning = GetComponent<ObjectPositioning>();
            var similarity = new List<float>();
            var distance = new List<float>();
            var places = new List<Vector3>();
            foreach (var instance in response.instances)
            {
                // Without a known colour (never outlined yet) only the distance can tell.
                similarity.Add(t.Look.Known ? ObjectMerge.ColourSimilarity(t.Look, ObjectMerge.ObjectColour.Of(instance)) : 1);
                var pixel = ObjectMerge.AnchorPixel(instance);
                var ray = camera.WorldRay(pixel);
                var at = positioning != null && positioning.TryHitSurface(ray, out var hit) ? hit : camera.WorldPointAtDepth(pixel, Mathf.Max(.3f, camera.DepthOf(t.Center)));
                places.Add(at);
                distance.Add(Vector3.Distance(at, t.Center));
            }
            int pick = ObjectMerge.PickMoved(similarity, distance);
            string listed = string.Join(", ", response.instances.Select((instance, i) => $"#{instance.instance_id} {instance.color} sim {similarity[i]:F2} {distance[i]:F2} m"));
            if (pick < 0)
            {
                // Back to the last seen spot next, then by name again.
                t.Misses = 1;
                Debug.Log($"SpatialLive live ask: refind {t.Label}: not at last seen -> name search: {response.instances.Length} candidates ({listed}) -> no match (colour {t.Look})");
                Note(t, "moved", $"I can't see the {t.Label} where it was.");
                return;
            }
            var chosen = response.instances[pick];
            Debug.Log($"SpatialLive live ask: refind {t.Label}: not at last seen -> name search: {response.instances.Length} candidates ({listed}) -> picked #{chosen.instance_id} " +
                      $"(colour sim {similarity[pick]:F2}, dist {distance[pick]:F2} m)");
            var shift = places[pick] - t.Center;
            var points = new List<Vector3>(t.Points.Count);
            foreach (var p in t.Points) points.Add(p + shift);
            t.Points = points;
            t.Center = places[pick];
            t.Misses = 0;
            StartTracking(t, response.request_id, chosen.instance_id);
            Relocated?.Invoke(t.Cue, places[pick]);
        }

        // The box (x, y, w, h) most of the projected points fall in, grown by 10%; false when it is too small to mean
        // anything (a few pixels).
        static bool PointsBox(List<Vector2Int> pixels, int width, int height, out int[] box)
        {
            box = null;
            if (pixels.Count < 8) return false;
            var xs = new List<int>(pixels.Count); var ys = new List<int>(pixels.Count);
            foreach (var p in pixels) { xs.Add(p.x); ys.Add(p.y); }
            xs.Sort(); ys.Sort();
            int lo = pixels.Count * 5 / 100, hi = pixels.Count * 95 / 100;
            float x0 = xs[lo], x1 = xs[Mathf.Min(hi, xs.Count - 1)], y0 = ys[lo], y1 = ys[Mathf.Min(hi, ys.Count - 1)];
            float padX = (x1 - x0) * .1f + 4, padY = (y1 - y0) * .1f + 4;
            int left = Mathf.Clamp(Mathf.RoundToInt(x0 - padX), 0, width - 1), top = Mathf.Clamp(Mathf.RoundToInt(y0 - padY), 0, height - 1);
            int right = Mathf.Clamp(Mathf.RoundToInt(x1 + padX), left + 1, width), bottom = Mathf.Clamp(Mathf.RoundToInt(y1 + padY), top + 1, height);
            if (right - left < 12 || bottom - top < 12) return false;
            box = new[] { left, top, right - left, bottom - top };
            return true;
        }

        // ---------------------------------------------------------------- chat panel

        void BuildChat()
        {
            var root = new GameObject("Live Ask Chat", typeof(RectTransform), typeof(Canvas));
            chat = root.GetComponent<Canvas>();
            chat.renderMode = RenderMode.WorldSpace;
            chatRect = (RectTransform)root.transform;
            chatRect.sizeDelta = new Vector2(560, 420);
            chatRect.localScale = Vector3.one * 0.001f;
            var background = new GameObject("Background", typeof(RectTransform), typeof(Image));
            background.transform.SetParent(root.transform, false);
            Stretch((RectTransform)background.transform);
            background.GetComponent<Image>().color = new Color(0.055f, 0.075f, 0.1f, 0.88f);
            chatText = MakeText(root.transform, "Chat", 24, new Vector2(18, 56), new Vector2(-18, -16));
            chatText.alignment = TextAlignmentOptions.BottomLeft;
            statusText = MakeText(root.transform, "Status", 19, new Vector2(18, 8), new Vector2(-18, 48));
            ((RectTransform)statusText.transform).anchorMax = new Vector2(1, 0);
            ((RectTransform)statusText.transform).offsetMax = new Vector2(-18, 48);
            statusText.color = new Color(.55f, .62f, .7f);
            root.SetActive(false);
        }

        TextMeshProUGUI MakeText(Transform parent, string name, float size, Vector2 offsetMin, Vector2 offsetMax)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(TextMeshProUGUI));
            go.transform.SetParent(parent, false);
            var rect = (RectTransform)go.transform;
            Stretch(rect);
            rect.offsetMin = offsetMin;
            rect.offsetMax = offsetMax;
            var text = go.GetComponent<TextMeshProUGUI>();
            if (font != null) text.font = font;
            text.fontSize = size;
            text.color = new Color(.93f, .93f, .9f);
            text.richText = true;
            text.overflowMode = TextOverflowModes.Truncate;
            text.raycastTarget = false;
            return text;
        }

        static void Stretch(RectTransform rect)
        {
            rect.anchorMin = Vector2.zero;
            rect.anchorMax = Vector2.one;
            rect.offsetMin = rect.offsetMax = Vector2.zero;
        }

        void Say(string who, string text)
        {
            if (Headless) { Debug.Log($"SpatialLive live ask: {who}: {text}"); return; }
            string line = who == "you" ? $"<color=#9CC8FF><b>You:</b></color> {text}"
                : who == "agent" ? $"<color=#FFB45C><b>Agent:</b></color> {text}"
                : $"<color=#8A96A8><i>{text}</i></color>";
            lines.Add(line);
            while (lines.Count > 6) lines.RemoveAt(0);
            if (chatText != null) chatText.text = string.Join("\n", lines);
            if (chat != null && !chat.gameObject.activeSelf) { chat.gameObject.SetActive(true); PlaceChat(true); }
        }

        string transientStatus = "";
        float transientUntil;

        void SetStatus(string text) { transientStatus = text; transientUntil = Time.realtimeSinceStartup + 8; }

        void UpdateStatus()
        {
            if (statusText == null || chat == null || !chat.gameObject.activeSelf) return;
            string s = asking ? "Thinking..." : Time.realtimeSinceStartup < transientUntil ? transientStatus : "";
            string stream = streaming ? $"streaming · {framesSent} frames, {depthSent} depth sent" : $"not streaming · {framesSent} frames sent";
            if (uploadError.Length > 0) stream += " · " + uploadError;
            statusText.text = s.Length > 0 ? s + "   ·   " + stream : stream;
        }

        // Loosely follows the gaze: ahead, a little right and below, re-placed when it drifts out of view.
        void PlaceChat(bool snap = false)
        {
            if (chat == null || !chat.gameObject.activeSelf) return;
            var viewer = Camera.main;
            if (viewer == null) return;
            var forward = viewer.transform.forward; forward.y = 0;
            if (forward.sqrMagnitude < 1e-4f) return;
            forward.Normalize();
            var right = Vector3.Cross(Vector3.up, forward);
            var target = viewer.transform.position + forward * 1.1f + right * 0.42f - Vector3.up * 0.18f;
            var current = chatRect.position;
            if (snap || Vector3.Distance(current, target) > 0.45f) chatRect.position = target;
            else chatRect.position = Vector3.Lerp(current, target, Time.deltaTime * 0.8f);
            var facing = chatRect.position - viewer.transform.position;
            facing.y = 0;
            if (facing.sqrMagnitude > 1e-6f) chatRect.rotation = Quaternion.LookRotation(facing);
        }

        void RefreshButtons()
        {
            if (toggleLabel != null) toggleLabel.text = resetting ? "Connecting..." : streaming ? "Stop live" : "Ask live";
            if (askLabel != null) askLabel.text = voice != null && voice.Active ? (voice.Listening ? "Done" : "...") : asking ? "Thinking" : "Ask";
            if (askButton != null) askButton.interactable = !asking;
        }

        // ---------------------------------------------------------------- speech out

        [UnityEngine.Scripting.Preserve]
        sealed class TtsInit : AndroidJavaProxy
        {
            readonly LiveAsk owner;
            public TtsInit(LiveAsk owner) : base("android.speech.tts.TextToSpeech$OnInitListener") { this.owner = owner; }
            [UnityEngine.Scripting.Preserve]
            public void onInit(int status)
            {
                owner.ttsReady = status == 0;
                Debug.Log("SpatialLive live ask: text to speech ready: " + owner.ttsReady);
            }
        }

        void StartTts()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            try
            {
                using var player = new AndroidJavaClass("com.unity3d.player.UnityPlayer");
                var activity = player.GetStatic<AndroidJavaObject>("currentActivity");
                tts = new AndroidJavaObject("android.speech.tts.TextToSpeech", activity, new TtsInit(this));
            }
            catch (Exception exception) { Debug.LogWarning("SpatialLive live ask: text to speech unavailable: " + exception.Message); }
#endif
        }

        // RoomGrounding's answers, read out (the headless room UI speaks through this). Meta's system text to speech is
        // switched off on our Quest (its engine logs "TTS disabled by MobileConfig" and rejects every request), so the
        // server speaks (POST /v1/live/say, Piper) and we play the WAV; the system voice only if the server fails.
        AudioSource answerVoice;

        public void Say(string text)
        {
            if (string.IsNullOrWhiteSpace(text)) return;
            StartCoroutine(SayFromServer(text));
        }

        IEnumerator SayFromServer(string text)
        {
            var form = new List<IMultipartFormSection> { new MultipartFormDataSection("text", text) };
            using (var request = UnityWebRequest.Post(Server + "/v1/live/say", form))
            {
                request.downloadHandler?.Dispose();
                request.downloadHandler = new DownloadHandlerAudioClip(Server + "/v1/live/say", AudioType.WAV);
                request.timeout = 10;
                yield return request.SendWebRequest();
                if (request.result != UnityWebRequest.Result.Success)
                {
                    Debug.LogWarning("SpatialLive live ask: say failed on the server: " + request.error + "; trying the system voice");
                    SpeakNow(text);
                    yield break;
                }
                var clip = DownloadHandlerAudioClip.GetContent(request);
                if (answerVoice == null)
                {
                    answerVoice = gameObject.AddComponent<AudioSource>();
                    answerVoice.playOnAwake = false;
                    answerVoice.spatialBlend = 0; // in the head, like a voice assistant
                }
                answerVoice.Stop();
                answerVoice.clip = clip;
                answerVoice.Play();
                Debug.Log($"SpatialLive live ask: say \"{text}\" ({clip.length:F1} s)");
            }
        }

        void Speak(string text)
        {
            if (Headless) return;
            SpeakNow(text);
        }

        void SpeakNow(string text)
        {
            if (tts == null || !ttsReady || string.IsNullOrWhiteSpace(text)) return;
            try { tts.Call<int>("speak", text, 0, null, "liveask"); }
            catch (Exception exception) { Debug.LogWarning("SpatialLive live ask: speak failed: " + exception.Message); }
        }

        // ---------------------------------------------------------------- main thread

        readonly System.Collections.Concurrent.ConcurrentQueue<Action> queued = new System.Collections.Concurrent.ConcurrentQueue<Action>();
        void MainThread(Action action) => queued.Enqueue(action);
        void LateUpdate() { while (queued.TryDequeue(out var action)) action(); }
    }
}
