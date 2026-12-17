using System;
using SpatialLive.Positioning;
using TMPro;
using UnityEngine;

namespace SpatialLive.Capture
{
    // The guided first run: six short steps, about two minutes. Each step is one glass card beside the view: "Step 2 of
    // 6 · Mark an object", one sentence, a looping drawing of the gesture (GhostHand) and Skip, which ends the whole tour.
    // A step moves on by itself once the user has done the thing (the menu opened, an object marked, an answer came),
    // so the tour teaches by doing; the last one only says how to tidy up and ends with Got it, then "You're set".
    // It runs once by itself on the first launch (PlayerPrefs SeenKey); the How to use page (TutorialPanel) replays it.
    // The card hangs right of the line of sight, clear of the menu (low left), the status tag (top left) and what the
    // user points at, and follows the head lazily: it stays put while roughly where it should be, and glides back
    // when the user has turned away.
    public sealed class GuidedTour : MonoBehaviour
    {
        const string SeenKey = "SpatialLive.TourSeen";
        // The card in mm (1 canvas unit = 1 mm), and where it hangs: m ahead, right of and below the eyes.
        const float Width = 460, Height = 236, Pad = 24, GestureSize = 112, TextLeft = 150;
        const float Distance = 1f, Right = .26f, Drop = .02f;
        // It starts following once this many degrees off where it should be, and stops when nearly there.
        const float FollowBeyond = 25, SettleWithin = 2, FollowSpeed = 4, FollowFarther = .5f;
        // "Done" shows this long before the next step; "You're set" this long before the card goes.
        const float DoneSeconds = 1.2f, SetSeconds = 4f;

        // The steps, in order; the event handlers below check which one is on.
        const int OpenMenu = 0, MarkObject = 1, FindSomething = 2, AskRoom = 3, FollowSeveral = 4, TidyUp = 5;

        sealed class Step
        {
            public string Name;
            public Func<string> Sentence, Tip;
            public Func<bool> Check; // polled while the step is on, for a step no event finishes; else null
            public GhostHand.Gesture Gesture;
        }

        PalmMenu menu;
        RoomGrounding grounding;
        HeadUpDisplay hud;
        LiveTracking tracking;
        Step[] steps;
        Canvas canvas;
        TextMeshProUGUI header, sentence, tip;
        UiButton skip, gotIt;
        GhostHand hand;
        // The step on (-1: none; steps.Length: the closing "You're set"), since when it is done (-1: not yet), and
        // whether an object was marked since it began.
        int current = -1;
        float doneAt = -1, setAt;
        bool following;
        // How many objects were marked when the step began: step 5 needs a new one.
        int countAtStep;

        public bool Running => current >= 0;
        // The tour has run (or been skipped) once on this headset; it does not start by itself again.
        public static bool Seen => PlayerPrefs.GetInt(SeenKey, 0) == 1;
        static bool Simulated => Application.isEditor && QuestSimulation.Enabled;

        public void Init(PalmMenu palmMenu, RoomGrounding room, HeadUpDisplay display)
        {
            menu = palmMenu;
            grounding = room;
            hud = display;
            menu.Shown += OnMenuShown;
            grounding.ObjectMarked += OnObjectMarked;
            grounding.RoomAnswered += OnRoomAnswered;
            steps = new[]
            {
                new Step { Name = "Open the menu", Gesture = GhostHand.Gesture.PalmPinch,
                    Sentence = Say("Turn your left palm towards you and pinch.", "Press M to open the menu."),
                    Tip = Say("The menu then stays in front until the same gesture again.", "It stays in front until you press M again.") },
                new Step { Name = "Mark an object", Gesture = GhostHand.Gesture.Pinch,
                    Sentence = Say("Point at something and pinch, quickly.", "Click an object in the room."),
                    Tip = Say("Its outline follows it, with a card: name, distance and size.") },
                new Step { Name = "Find something", Gesture = GhostHand.Gesture.HoldAndSpeak,
                    Sentence = Say("Hold the pinch until the ring fills, say “where's my …”, then let go.",
                        "The editor cannot listen: press G to ask “where's the box?”."),
                    Tip = Say("If it's out of view, the arrow leads you to it.") },
                new Step { Name = "Ask about the room", Gesture = GhostHand.Gesture.HoldAndSpeak,
                    Sentence = Say("Hold and ask anything about the room, like “what's on the desk?”",
                        "Press H to ask “what's next to it?”."),
                    Tip = Say("“It” means the last thing found.") },
                new Step { Name = "Follow several", Gesture = GhostHand.Gesture.Pinch,
                    Sentence = FollowSeveralSentence, Check = FollowSeveralDone,
                    Tip = Say("Each one keeps its outline and card.") },
                new Step { Name = "Tidy up", Gesture = GhostHand.Gesture.None,
                    Sentence = Say("Past objects lists what you found. Remove takes one away; hold Clear all to start over."),
                    Tip = Say("") },
            };
            Build();
        }

        // The Quest's sentence, or the editor simulation's where it differs (mouse and keyboard).
        static Func<string> Say(string quest, string editor = null) => () => Simulated && editor != null ? editor : quest;

        // ---- Step 5, its wording and its check in this one place. The Track toggle may go (up to three tracked objects
        // would be the only mode); then the sentence is only the "mark a second object" part and the check drops
        // LiveTracking.MultiTrack.

        string FollowSeveralSentence()
        {
            string mark = Simulated ? "click a second object" : "mark a second object";
            return LiveTracking.MultiTrack ? char.ToUpper(mark[0]) + mark.Substring(1) + "."
                : $"In the menu, set Track to “up to {LiveTracking.MaxObjects}”, then {mark}.";
        }

        // Two objects followed at once, one of them newly marked during this step (the steps before may have left
        // two followed already, and pinching one of those again marks nothing new). Without live tracking (the
        // editor, or no tracking server) two marked objects stand in.
        bool FollowSeveralDone()
        {
            if (!LiveTracking.MultiTrack || grounding.Count <= countAtStep) return false;
            if (tracking == null) tracking = GetComponent<LiveTracking>(); // added after the scene loads
            int followed = tracking != null && tracking.Tracking ? tracking.FollowedCount : grounding.Count;
            return followed >= 2;
        }

        // ---- the card

        void Build()
        {
            canvas = SpatialUi.WorldCanvas("SpatialLive tour", new Vector2(Width, Height), interactive: true);
            var background = SpatialUi.Glass("Background", canvas.transform, Vector2.zero, Vector2.one, 28);
            background.raycastTarget = true; // a pinch on the card lands on it, not on the room behind it
            // The body font: the title font may lack the "·".
            header = SpatialUi.Label("Step", canvas.transform, "", 17, UiStyle.InkMuted, TextAlignmentOptions.MidlineLeft);
            header.richText = true; // the step count in the object colour
            Place(header.rectTransform, Pad, 16, Width - Pad * 2 - 100, 34);
            skip = UiButton.Create("Skip", canvas.transform, new Vector2(88, 34), 16, () => End(skipped: true), 17);
            Place((RectTransform)skip.transform, Width - Pad - 88, 16, 88, 34);

            var frame = SpatialUi.Rect("Gesture frame", canvas.transform, Vector2.zero, Vector2.zero);
            Place(frame, Pad, 62, GestureSize, GestureSize);
            RoundedRectGraphic.Add(frame.gameObject, new Color(0, 0, 0, .3f), 0, 18);
            hand = GhostHand.Create(frame, GestureSize);

            sentence = SpatialUi.Label("Sentence", canvas.transform, "", 20, UiStyle.Ink, TextAlignmentOptions.TopLeft);
            Place(sentence.rectTransform, TextLeft, 60, Width - TextLeft - Pad, 112);
            tip = SpatialUi.Label("Tip", canvas.transform, "", 16, UiStyle.InkMuted, TextAlignmentOptions.TopLeft);
            Place(tip.rectTransform, TextLeft, 178, Width - TextLeft - Pad, 44);
            gotIt = UiButton.Create("Got it", canvas.transform, new Vector2(120, 42), 18, Finish, 21);
            Place((RectTransform)gotIt.transform, Width - Pad - 120, Height - 20 - 42, 120, 42);
            gotIt.RestColour = UiStyle.Select;
            gotIt.HoverColour = Color.Lerp(UiStyle.Select, Color.white, .25f);
            gotIt.TextColour = UiStyle.InkOnLight;
            gotIt.Interactable = true; // refreshes the new colours
            canvas.gameObject.SetActive(false);
        }

        static void Place(RectTransform rect, float left, float top, float width, float height)
        {
            rect.anchorMin = rect.anchorMax = new Vector2(0, 1);
            rect.pivot = new Vector2(0, 1);
            rect.anchoredPosition = new Vector2(left, -top);
            rect.sizeDelta = new Vector2(width, height);
        }

        // From the first step, wherever it was (Replay the tour restarts it).
        public void Begin()
        {
            if (canvas == null) return;
            Debug.Log("SpatialLive tour: started");
            // Once: closing the app halfway does not bring it back by itself (How to use replays it).
            PlayerPrefs.SetInt(SeenKey, 1);
            PlayerPrefs.Save();
            var goal = Goal();
            canvas.transform.SetPositionAndRotation(goal.position, goal.rotation);
            following = false;
            canvas.gameObject.SetActive(true);
            Go(OpenMenu);
            // Opened already (during the opening, say): that step is done.
            if (menu.IsShown) Done();
        }

        void Go(int index)
        {
            current = index;
            doneAt = -1;
            countAtStep = grounding.Count;
            var step = steps[index];
            header.text = $"<color=#{ColorUtility.ToHtmlStringRGB(UiStyle.Select)}>Step {index + 1} of {steps.Length}</color>  ·  {step.Name}";
            sentence.color = UiStyle.Ink;
            SetText(sentence, step.Sentence());
            SetText(tip, step.Tip());
            hand.Showing = step.Gesture;
            skip.gameObject.SetActive(true);
            gotIt.gameObject.SetActive(index == TidyUp);
        }

        // The user did it: a moment of "Done", then the next step (Update).
        void Done()
        {
            if (current < 0 || current >= steps.Length || doneAt >= 0) return;
            Debug.Log($"SpatialLive tour: step {current + 1} done ({steps[current].Name})");
            doneAt = Time.unscaledTime;
            hand.Showing = GhostHand.Gesture.None;
            sentence.color = UiStyle.Select;
            SetText(sentence, "Done.");
            SetText(tip, "");
        }

        // Got it on the last step: "You're set" for a few seconds, then the card goes.
        void Finish()
        {
            Debug.Log("SpatialLive tour: finished");
            current = steps.Length;
            doneAt = -1;
            setAt = Time.unscaledTime;
            header.text = "You're set";
            sentence.color = UiStyle.Ink;
            SetText(sentence, "Replay any time: menu › How to use.");
            SetText(tip, "");
            hand.Showing = GhostHand.Gesture.None;
            skip.gameObject.SetActive(false);
            gotIt.gameObject.SetActive(false);
        }

        // Skip (the whole tour), or the end of "You're set".
        void End(bool skipped)
        {
            if (skipped)
            {
                Debug.Log($"SpatialLive tour: skipped at step {current + 1}");
                hud?.Flash("Replay the tour any time: menu › How to use", 5);
            }
            current = -1;
            doneAt = -1;
            hand.Showing = GhostHand.Gesture.None;
            canvas.gameObject.SetActive(false);
        }

        static void SetText(TextMeshProUGUI label, string text) { if (label.text != text) label.text = text; }

        void Update()
        {
            if (!Running) return;
            if (current >= steps.Length)
            {
                if (Time.unscaledTime - setAt > SetSeconds) End(skipped: false);
                return;
            }
            if (doneAt >= 0)
            {
                if (Time.unscaledTime - doneAt >= DoneSeconds) Go(current + 1);
                return;
            }
            var step = steps[current];
            SetText(sentence, step.Sentence()); // Track may have been switched since (step 5)
            if (step.Check != null && step.Check()) Done();
        }

        // ---- what finishes a step

        void OnMenuShown() { if (current == OpenMenu) Done(); }

        void OnObjectMarked(bool asked)
        {
            if (current == MarkObject && !asked || current == FindSomething && asked) Done();
        }

        void OnRoomAnswered() { if (current == AskRoom) Done(); }

        // ---- where the card hangs

        // Right of the line of sight, upright, facing the user.
        Pose Goal()
        {
            var pose = SpatialUi.InFront(Distance, Drop);
            var head = Camera.main;
            if (head == null) return pose;
            var position = pose.position + pose.rotation * Vector3.right * Right;
            var facing = position - head.transform.position;
            facing.y = 0;
            return new Pose(position, facing.sqrMagnitude > 1e-6f ? Quaternion.LookRotation(facing, Vector3.up) : pose.rotation);
        }

        void LateUpdate()
        {
            if (canvas == null || !canvas.gameObject.activeSelf) return;
            var head = Camera.main;
            if (head == null) return;
            var goal = Goal();
            var eye = head.transform.position;
            var at = canvas.transform.position;
            float off = Vector3.Angle(at - eye, goal.position - eye);
            if (off > FollowBeyond || Mathf.Abs(Vector3.Distance(at, eye) - Vector3.Distance(goal.position, eye)) > FollowFarther)
                following = true;
            if (!following) return;
            float lerp = 1 - Mathf.Exp(-FollowSpeed * Time.unscaledDeltaTime);
            canvas.transform.SetPositionAndRotation(Vector3.Lerp(at, goal.position, lerp), Quaternion.Slerp(canvas.transform.rotation, goal.rotation, lerp));
            if (off < SettleWithin) following = false;
        }

        // Does the ray pass over the card, or within margin (metres) of it? A pinch at Skip must not mark the room.
        public bool Near(Ray ray, float margin) =>
            canvas != null && canvas.gameObject.activeSelf && SpatialUi.Over((RectTransform)canvas.transform, ray, margin);

        void OnDestroy()
        {
            if (menu != null) menu.Shown -= OnMenuShown;
            if (grounding != null)
            {
                grounding.ObjectMarked -= OnObjectMarked;
                grounding.RoomAnswered -= OnRoomAnswered;
            }
            if (canvas != null) Destroy(canvas.gameObject);
        }
    }
}
