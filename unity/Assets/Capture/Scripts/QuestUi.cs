using UnityEngine;

namespace SpatialLive.Capture
{
    // The in-room UI around CaptureDemo. There is no window in the normal flow:
    //   at start    on the first launch the guided tour (GuidedTour: six steps, each done by doing it); after that one
    //               big line saying how to open the menu, which fades out
    //   palm menu   opened in front of the user by the left palm turned towards them and a pinch (PalmMenu): Chat,
    //               Past objects, History, Cards, Look, Track, Reset map, How to use and, set apart, Clear all (held
    //               for a second). Pressed with the right index fingertip. Remove is on the object cards. Panels open
    //               in front of the user, one at a time.
    //   prompting   point at an object and pinch, or hold the pinch and ask about the room (where something is:
    //               3D grounding, of up to three objects named in one question; anything else: a short answer, kept
    //               in Chat). Up to LiveTracking.MaxObjects objects are tracked at once (Track).
    //   status tag  top left, following the head: red dot, SpatialLive, what the app is doing (status only)
    //   hint line   low in the view, on glass: what to do next; the standing tip fades after a while
    //   viewfinder  the 3-2-1 Shoot, off for now (photos will be taken more subtly)
    // CaptureDemo adds it when its UI is in world space; the old window is still there for History > Open.
    [RequireComponent(typeof(CaptureDemo))]
    public sealed class QuestUi : MonoBehaviour
    {
        const float QuestRgbVerticalFov = 58f; // Quest 3 RGB camera, until a capture reports its intrinsics

        CaptureDemo demo;
        HeadUpDisplay hud;
        Viewfinder viewfinder;
        PalmMenu menu;
        RoomPrompting prompting;
        RoomGrounding grounding;
        HistoryLog log;
        HistoryPanel history;
        TutorialPanel tutorial;
        GuidedTour tour;
        ChatPanel chat;
        ObjectsPanel objects;
        CaptureMetadata lastMetadata;

        static string OpenMenuHint => Application.isEditor && QuestSimulation.Enabled
            ? "Press M to open the menu"
            : "Turn your left palm towards you and pinch for the menu";

        void Awake()
        {
            demo = GetComponent<CaptureDemo>();
            demo.InRoomUi = true;
            hud = gameObject.AddComponent<HeadUpDisplay>();
            viewfinder = gameObject.AddComponent<Viewfinder>();
            prompting = gameObject.AddComponent<RoomPrompting>();
            prompting.Hud = hud;
            grounding = gameObject.AddComponent<RoomGrounding>();
            grounding.Hud = hud;
            prompting.Grounding = grounding;
            log = gameObject.AddComponent<HistoryLog>();
            menu = gameObject.AddComponent<PalmMenu>();
            history = gameObject.AddComponent<HistoryPanel>();
            history.Log = log;
            history.Reopen = Reopen;
            tour = gameObject.AddComponent<GuidedTour>();
            tour.Init(menu, grounding, hud);
            tutorial = gameObject.AddComponent<TutorialPanel>();
            tutorial.ReplayTour = tour.Begin;
            if (!Application.isEditor) gameObject.AddComponent<FingerTouch>(); // touch buttons with a fingertip
            chat = gameObject.AddComponent<ChatPanel>();
            chat.Grounding = grounding;
            objects = gameObject.AddComponent<ObjectsPanel>();
            objects.Grounding = grounding;

            viewfinder.CancelRequested += demo.CancelCountdown;
            demo.CountdownStarted += OnCountdownStarted;
            demo.CountdownTick += viewfinder.SetCount;
            demo.CountdownEnded += OnCountdownEnded;
            demo.PhotoTaken += OnPhotoTaken;
            demo.ResultReceived += OnResult;
            prompting.Marked += log.MarkChosen;

            demo.RoomPinchBlocked = RoomPinchBlocked;
            hud.LastAnswerPinched += () => { if (!chat.IsOpen) chat.Open(); };
            menu.Shown += hud.Dismiss;
            // Toggles keep the menu open, to be pressed again; the rest open a panel or act, and close it.
            foreach (var name in new[] { "Cards: on", "Look", "Track" }) menu.StaysOpen.Add(name);
            menu.Build(new (string, System.Action, System.Func<string>)[]
            {
                ("Chat", ToggleChat, null),
                ("Past objects", ToggleObjects,
                    () => grounding.Count > 0 ? $"Past objects  <color=#5AC8FA>{grounding.Count}</color>" : "Past objects"),
                ("History", ToggleHistory, null),
                ("Cards: on", demo.ToggleCards, () => demo.ShowCards ? "Cards: on" : "Cards: off"),
                // For trying the tracking looks side by side on the headset (TrackCue).
                ("Look", SpatialLive.Positioning.TrackCue.Next, () => "Look: " + SpatialLive.Positioning.TrackCue.Name(SpatialLive.Positioning.TrackCue.Current)),
                // One tracked object (the focused one), or up to LiveTracking.MaxObjects: the ones focused before stay tracked.
                ("Track", SpatialLive.Positioning.LiveTracking.ToggleMultiTrack,
                    () => SpatialLive.Positioning.LiveTracking.MultiTrack ? $"Track: up to {SpatialLive.Positioning.LiveTracking.MaxObjects}" : "Track: 1 object"),
                ("Reset map", () => grounding.ResetMap(message => hud.Flash(message, 4)), null),
                ("How to use", ToggleTutorial, null),
            }, ("Clear all", demo.ClearPanels, () => demo.PanelCount + grounding.Count > 0));
            // Removing one object is on its card (Remove).
        }

        // A pinch that is not for the room: one that just misses the palm menu, the status tag, the last answer, the
        // tour's card, an open panel or its keyboard; and, while a panel is open, any pinch, which only closes the panel
        // (no marking, no listening), so a stray pinch beside a panel never marks the room.
        bool RoomPinchBlocked(Ray ray)
        {
            if (menu.Near(ray, .05f) || hud.NearHud(ray, .05f) || tour.Near(ray, .05f)) return true;
            foreach (var keyboard in GetComponents<VirtualKeyboard>()) if (keyboard.Near(ray, .05f)) return true;
            var panel = SidePanel.Current;
            if (panel == null) return false;
            if (!panel.Near(ray, .05f)) panel.Close();
            return true;
        }

        void Start()
        {
            // Meta's menu gesture (left palm towards you, pinch; M in the editor) opens and closes the menu.
            if (demo.Summon != null) demo.Summon.Summoned += menu.ShowInFront;
            // The opening (the mark forms, its dot becomes the status tag), then on the first launch the tour, else one
            // big line; the menu, and How to use in it, open when the user asks. The menu showing cuts the opening short.
            var intro = gameObject.AddComponent<IntroSequence>();
            intro.Hud = hud;
            intro.Finished += () =>
            {
                if (!GuidedTour.Seen) tour.Begin();
                else if (!menu.IsShown) hud.Announce(OpenMenuHint, 7);
            };
            menu.Shown += intro.Skip;
            intro.Play();
        }

        void OnDestroy()
        {
            if (demo == null) return;
            demo.CountdownStarted -= OnCountdownStarted;
            demo.CountdownTick -= viewfinder.SetCount;
            demo.CountdownEnded -= OnCountdownEnded;
            demo.PhotoTaken -= OnPhotoTaken;
            demo.ResultReceived -= OnResult;
            if (prompting != null) prompting.Marked -= log.MarkChosen;
            if (demo.Summon != null) demo.Summon.Summoned -= menu.ShowInFront;
        }

        void ToggleHistory() { if (history.IsOpen) history.Close(); else history.Open(); }
        void ToggleTutorial() { if (tutorial.IsOpen) tutorial.Close(); else tutorial.Open(); }
        void ToggleChat() { if (chat.IsOpen) chat.Close(); else chat.Open(); }
        void ToggleObjects() { if (objects.IsOpen) objects.Close(); else objects.Open(); }

        void OnPhotoTaken(CapturedFrame frame)
        {
            // Shoot is off for now; a plain photo is not a chat turn (it has no question).
            hud.Flash("Photo taken", 3);
        }

        void OnResult(InferenceResult result) => log.AddResult(result);
        // A History row: only that task in the room again — the objects it marked — and its visual answer under
        // the view.
        void Reopen(HistoryLog.Task task)
        {
            var result = log.ResultOf(task);
            history.Close();
            if (result == null)
            {
                hud.Flash("This one can't be shown again (its photo was not saved)", 4);
                return;
            }
            if (demo.Busy) { hud.Flash("Still busy, try again in a moment", 3); return; }
            // The marked objects stay: the task's object is matched to its marked one (and an arrow leads to it).
            grounding.KeepObjectsOnNextClear();
            demo.ClearPanels();
            demo.Restore(result, 0);
            if (task.marked.Count > 0) foreach (int id in task.marked) demo.SelectInstanceId(id);
            else prompting.Decide(result, 0);
            hud.Flash(!string.IsNullOrEmpty(task.answer) ? task.answer : task.Title + " shown again", 6);
        }

        void OnCountdownStarted(FrameCaptureSource source)
        {
            // The panels are not in the photo anyway, but they would cover what the user frames.
            history.Close();
            tutorial.Close();
            float fov = QuestRgbVerticalFov, aspect = 4f / 3f;
            if (source is SimulatedFrameSource simulated)
            {
                fov = simulated.verticalFov;
                aspect = (float)simulated.width / simulated.height;
            }
            else if (lastMetadata != null && lastMetadata.intrinsics_valid && lastMetadata.focal_length_px.y > 0)
            {
                float height = lastMetadata.calibration_resolution.y > 0 ? lastMetadata.calibration_resolution.y : lastMetadata.image_height;
                fov = 2 * Mathf.Atan(height / 2f / lastMetadata.focal_length_px.y) * Mathf.Rad2Deg;
                aspect = (float)lastMetadata.image_width / lastMetadata.image_height;
            }
            viewfinder.Show(fov, aspect);
        }

        void OnCountdownEnded(bool cancelled)
        {
            if (cancelled) viewfinder.Hide();
            else viewfinder.Shutter(); // the camera does not see virtual content, so the flash is not in the photo
        }

        void Update()
        {
            if (demo.CurrentFrame != null && demo.CurrentFrame.Metadata != lastMetadata
                && demo.CurrentFrame.Metadata.source != "chair_example")
                lastMetadata = demo.CurrentFrame.Metadata;
            string hint = Hint();
            hud.SetHint(hint, tip: hint == RoomPrompting.IdleHint);
            hud.SetStatus(Status(out bool live), live, demo.MockAnswers || grounding.Mock);
        }

        SpatialLive.Positioning.PinchSelect pinch;

        // What the status tag says: what is happening now first, then camera trouble, then what is in the room.
        string Status(out bool live)
        {
            live = false;
            if (pinch == null) pinch = GetComponent<SpatialLive.Positioning.PinchSelect>(); // added after the scene loads
            string activity = pinch != null ? pinch.Activity : null;
            if (demo.CountingDown) { live = true; return "Shooting"; }
            if (activity != null) { live = activity == "Listening"; return activity; }
            if (grounding.Waiting) return "Looking…";
            if (prompting.Waiting) return "Finding…";
            if (demo.Busy) return "Working…";
            if (demo.CameraStarting) return "Starting camera";
            if (!string.IsNullOrEmpty(grounding.Problem)) return grounding.Problem;
            if (demo.CaptureFailed || !demo.CameraReady) return "Camera off";
            int marked = demo.PanelCount + grounding.Count;
            if (marked > 0) return marked + " marked";
            return "Ready";
        }

        string Hint()
        {
            if (demo.CountingDown) return "Hold your head still";
            if (demo.CameraStarting) return "Starting the camera…";
            if (demo.Busy || prompting.Waiting) return "";
            if (demo.CaptureFailed || !demo.CameraReady) return "The camera is not available";
            return prompting.Hint;
        }
    }
}
