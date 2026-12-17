using System;
using System.Collections;
using System.Collections.Concurrent;
using UnityEngine;
#if UNITY_ANDROID && !UNITY_EDITOR
using UnityEngine.Android;
using UnityEngine.XR.OpenXR;
#endif

namespace SpatialLive.Capture
{
    public sealed class QuestVoiceInput : MonoBehaviour
    {
        public bool Active { get; private set; }
        public bool Listening { get; private set; }
        public string Status { get; private set; } = "";
        public event Action Changed;
        public event Action<string> Transcribed;
        // The words recognised so far, while the user is still speaking.
        public event Action<string> Heard;
        readonly ConcurrentQueue<Action> callbacks = new ConcurrentQueue<Action>();
        int generation;
#if UNITY_ANDROID && !UNITY_EDITOR
        // Quest 3/3S system dictation, as used by Meta's current SI dictation path.
        // Keep the recognizer bound between phrases so its speech model stays warm.
        const string SpeechPackage = "com.oculus.systemintelligence";
        const string SpeechService = "com.oculus.systemintelligence.android.speech.OnDeviceRecognitionService";
        AndroidJavaObject activity, recognizer;
        RecognitionListener listener;
        string lastPartial = "";
        bool finishing, busyRetried;
        float listeningDeadline;
#endif

        public void Begin()
        {
            if (Active) return;
#if UNITY_ANDROID && !UNITY_EDITOR
            Debug.Log("SpatialLive voice system dictation v2");
            Active = true;
            lastPartial = "";
            finishing = busyRetried = false;
            Listening = false;
            SetStatus("Preparing voice input...");
            StartCoroutine(StartDictation(++generation));
#else
            SetStatus("Voice dictation is available in the Quest Android build. Type a prompt here.");
#endif
        }

        void SetStatus(string value)
        {
            Status = value;
            Debug.Log("SpatialLive voice status: " + value);
            Changed?.Invoke();
        }
        void Update() { while (callbacks.TryDequeue(out var callback)) callback(); }
        void Queue(int session, Action callback) => callbacks.Enqueue(() => { if (session == generation && Active) callback(); });

#if UNITY_ANDROID && !UNITY_EDITOR
        IEnumerator StartDictation(int session)
        {
            if (!Permission.HasUserAuthorizedPermission(Permission.Microphone))
            {
                SetStatus("Allow microphone access in the headset dialog.");
                bool denied = false;
                var permissionCallbacks = new PermissionCallbacks();
                permissionCallbacks.PermissionDenied += _ => denied = true;
                Permission.RequestUserPermission(Permission.Microphone, permissionCallbacks);
                float deadline = Time.realtimeSinceStartup + 30;
                while (!Permission.HasUserAuthorizedPermission(Permission.Microphone) && !denied &&
                    Time.realtimeSinceStartup < deadline) yield return null;
                if (!Permission.HasUserAuthorizedPermission(Permission.Microphone))
                { Fail("Microphone permission denied. You can still type a prompt."); yield break; }
            }
            float focusDeadline = Time.realtimeSinceStartup + 10;
            while ((!Application.isFocused || !OpenXRUtility.IsSessionFocused) &&
                Time.realtimeSinceStartup < focusDeadline) yield return null;
            if (!Application.isFocused || !OpenXRUtility.IsSessionFocused)
            { Fail("Return to the app, then try Voice again."); yield break; }

            try
            {
                if (activity == null)
                {
                    using var player = new AndroidJavaClass("com.unity3d.player.UnityPlayer");
                    activity = player.GetStatic<AndroidJavaObject>("currentActivity");
                }
                BeginNative(session, false);
            }
            catch (Exception exception)
            {
                Debug.LogException(exception);
                Fail("Voice input could not start. You can still type a prompt.");
                yield break;
            }
            float readyDeadline = Time.realtimeSinceStartup + 30;
            while (Active && session == generation)
            {
                if (finishing) yield break;
                if (Listening && Time.realtimeSinceStartup >= listeningDeadline)
                { StopListening(); yield break; }
                if (!Listening && Time.realtimeSinceStartup >= readyDeadline)
                { Fail("Speech service did not respond. Try Voice again."); yield break; }
                yield return null;
            }
        }

        // All Android speech lifecycle calls must run on Android's UI thread,
        // which is different from Unity's Update thread. Only Queue touches UI.
        void BeginNative(int session, bool recreate)
        {
            RunNative(session, () => {
                if (recreate) DestroyNative();
                using var speech = new AndroidJavaClass("android.speech.SpeechRecognizer");
                if (recognizer == null)
                {
                    using var component = new AndroidJavaObject("android.content.ComponentName", SpeechPackage, SpeechService);
                    using var intent = new AndroidJavaObject("android.content.Intent", "android.speech.RecognitionService");
                    using var namedIntent = intent.Call<AndroidJavaObject>("setComponent", component);
                    using var manager = activity.Call<AndroidJavaObject>("getPackageManager");
                    using var services = manager.Call<AndroidJavaObject>("queryIntentServices", intent, 0);
                    bool visible = services != null && services.Call<int>("size") > 0;
                    Debug.Log("SpatialLive voice system service visible=" + visible);
                    if (!visible)
                    {
                        Queue(session, () => Fail("Quest system speech service is missing. Check headset updates; typing still works."));
                        return;
                    }
                    recognizer = speech.CallStatic<AndroidJavaObject>("createSpeechRecognizer", activity, component);
                }
                listener = new RecognitionListener(this, session);
                recognizer.Call("setRecognitionListener", listener);
                using var request = MakeIntent();
                recognizer.Call("startListening", request);
                Debug.Log("SpatialLive voice: started Quest system dictation (en-US)");
            });
        }

        static AndroidJavaObject MakeIntent()
        {
            var request = new AndroidJavaObject("android.content.Intent", "android.speech.action.RECOGNIZE_SPEECH");
            using var model = request.Call<AndroidJavaObject>("putExtra", "android.speech.extra.LANGUAGE_MODEL", "free_form");
            using var language = request.Call<AndroidJavaObject>("putExtra", "android.speech.extra.LANGUAGE", "en-US");
            using var partial = request.Call<AndroidJavaObject>("putExtra", "android.speech.extra.PARTIAL_RESULTS", true);
            using var offline = request.Call<AndroidJavaObject>("putExtra", "android.speech.extra.PREFER_OFFLINE", true);
            return request;
        }

        void RunNative(int session, Action action)
        {
            activity.Call("runOnUiThread", new AndroidJavaRunnable(() => {
                try { action(); }
                catch (Exception exception)
                {
                    Debug.LogError("SpatialLive voice native error: " + exception.Message);
                    Debug.LogException(exception);
                    Queue(session, () => Fail("System speech could not start. Try Voice again or type your prompt."));
                }
            }));
        }

        void NativeReady()
        {
            if (finishing || Listening) return;
            Listening = true;
            listeningDeadline = Time.realtimeSinceStartup + 15;
            SetStatus("Listening... speak in English. Press Stop when done.");
        }
        void RecognitionError(int session, int code)
        {
            Debug.LogWarning("SpatialLive voice recognition error: " + code);
            // SI can leave a failed/busy binding behind. Recreate once, then stop.
            if ((code == 5 || code == 8) && !busyRetried && !finishing)
            {
                busyRetried = true;
                Listening = false;
                SetStatus("Restarting speech service...");
                StartCoroutine(Retry(session));
                return;
            }
            if (code == 13)
            {
                RunNative(session, () => {
                    using var request = MakeIntent();
                    recognizer.Call("triggerModelDownload", request);
                    Queue(session, () => Fail("English speech model download requested. Connect Wi-Fi, wait, then try Voice again."));
                });
                SetStatus("Requesting the English speech model...");
                return;
            }
            if (code == 6 || code == 7) { Complete(lastPartial); return; }
            Fail(code == 9 ? "Microphone access was denied. Allow it in app permissions."
                : code == 12 ? "English dictation is not supported by this speech service. Check headset updates."
                : "System speech failed (" + code + "). Try Voice again or type your prompt.");
        }
        IEnumerator Retry(int session)
        {
            yield return new WaitForSecondsRealtime(.6f);
            if (Active && !finishing && session == generation) BeginNative(session, true);
        }
        IEnumerator FinishAfterTail(int session)
        {
            // Quest SI can omit onResults after Stop. Allow its last partial to
            // arrive, then accept that recognized text and cancel the session.
            yield return new WaitForSecondsRealtime(.8f);
            if (Active && session == generation) Complete(lastPartial);
        }

        [UnityEngine.Scripting.Preserve]
        sealed class RecognitionListener : AndroidJavaProxy
        {
            readonly QuestVoiceInput owner;
            readonly int session;
            public RecognitionListener(QuestVoiceInput owner, int session) : base("android.speech.RecognitionListener")
            { this.owner = owner; this.session = session; }
            public override AndroidJavaObject Invoke(string method, AndroidJavaObject[] args)
            {
                if (method == "onReadyForSpeech" || method == "onBeginningOfSpeech") owner.Queue(session, owner.NativeReady);
                else if (method == "onError")
                {
                    int code = args != null && args.Length > 0 && args[0] != null ? args[0].Call<int>("intValue") : -1;
                    owner.Queue(session, () => owner.RecognitionError(session, code));
                }
                else if (method == "onResults" || method == "onPartialResults")
                {
                    string text = "";
                    if (args != null && args.Length > 0 && args[0] != null)
                    {
                        using var list = args[0].Call<AndroidJavaObject>("getStringArrayList", "results_recognition");
                        if (list != null && list.Call<int>("size") > 0) text = list.Call<string>("get", 0);
                    }
                    // Read Bundle while inside the native callback; only the
                    // copied string may travel to Unity's main thread.
                    string result = text;
                    if (method == "onResults") owner.Queue(session, () => owner.Complete(string.IsNullOrWhiteSpace(result) ? owner.lastPartial : result));
                    else owner.Queue(session, () => {
                        if (!string.IsNullOrWhiteSpace(result)) { owner.lastPartial = result; owner.NativeReady(); owner.Heard?.Invoke(result); }
                    });
                }
                // Ignore audio buffers, levels and unused/default interface events.
                return null;
            }
        }

        void CancelNative()
        {
            if (activity == null) return;
            try { RunNative(generation, () => { if (recognizer != null) recognizer.Call("cancel"); }); }
            catch (Exception exception) { Debug.LogException(exception); }
        }
        void DestroyNative()
        {
            if (recognizer == null) return;
            var old = recognizer;
            recognizer = null;
            try { try { old.Call("cancel"); } finally { old.Call("destroy"); } }
            finally { old.Dispose(); listener = null; }
        }
#endif

        void Complete(string text)
        {
            if (string.IsNullOrWhiteSpace(text)) { Fail("No speech recognized. Try Voice again."); return; }
            Cancel();
            SetStatus("Voice prompt ready. Review or edit before sending.");
            Transcribed?.Invoke(text.Trim());
        }

        public void StopListening()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            if (!Active || !Listening || finishing) return;
            finishing = true;
            Listening = false;
            SetStatus("Finishing voice input...");
            StartCoroutine(FinishAfterTail(generation));
#endif
        }
        void Fail(string message) { Cancel(); SetStatus(message); }
        public void Cancel()
        {
            bool wasActive = Active;
            ++generation;
            Active = Listening = false;
            StopAllCoroutines();
#if UNITY_ANDROID && !UNITY_EDITOR
            finishing = false;
            lastPartial = "";
            CancelNative();
#endif
            if (wasActive) Status = "Voice input cancelled. Your existing prompt is unchanged.";
            Changed?.Invoke();
        }
        void OnDisable() => Cancel();
        void OnDestroy()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            Cancel();
            if (activity == null) return;
            var oldActivity = activity;
            try
            {
                oldActivity.Call("runOnUiThread", new AndroidJavaRunnable(() => {
                    try { DestroyNative(); }
                    catch (Exception exception) { Debug.LogException(exception); }
                    finally { oldActivity.Dispose(); }
                }));
            }
            catch (Exception exception) { Debug.LogException(exception); oldActivity.Dispose(); }
#endif
        }
    }
}
