using System;
using System.Collections;
using System.Collections.Generic;
using SpatialLive.Positioning;
using UnityEngine;
using UnityEngine.InputSystem;

namespace SpatialLive.Capture
{
    // The objects marked in the room: one list with two ways in.
    //   ask     questions about the room, answered by our pipeline (live ask) from everything the
    //           headset has seen, not one photo. A "where is" question ("where's the box?", "the chair next to the
    //           desk") is 3D referring grounding; any other ("what's on the desk?", "how many chairs?") gets Qwen-3D's
    //           short answer, shown under the view and kept in the chat thread (ChatPanel)
    //   pinch   a pinched object (RoomPrompting, SAM 3 on a photo; CaptureDemo selects it), measured by ObjectPositioning (its mask laid
    //           over depth gives its points, size and distance) and tracked at once from the pinch's own outline.
    //           A pinch on an object already marked only focuses it (ObjectMerge.PinchedMarked), and so does asking
    //           for one (ObjectMerge.MatchAsked)
    // Either way the object gets the same glass card (name, distance, size, Remove) and loose corner brackets around
    // it (TrackCue). "it" in a question means the focused object, pinched or asked. Once live tracking follows
    // it (LiveAsk, EdgeTAM), the same brackets and the card move with it, and a glow trails it while it moves.
    // Nothing found: a short line under the view.
    // Answers come from a source: on the headset the live ask server (LiveAsk: SAM 3 and Qwen-3D over the streamed walk);
    // in the editor simulation, or with no live source, a stand-in (MockGroundingSource).
    public sealed class RoomGrounding : MonoBehaviour
    {
        public HeadUpDisplay Hud;
        public bool Waiting { get; private set; }
        public int Count => found.Count;
        public bool Mock => Source.Mock;
        // Why asking cannot work right now (e.g. the server is unreachable), or empty.
        public string Problem => Source.Problem;
        // The menu's Reset map: the marked objects stay where they are, only the room the answers come from is new.
        public void ResetMap(Action<string> done) => Source.ResetMap(done);
        // For the guided first run (GuidedTour), which moves on when the user has done each thing:
        //   ObjectMarked  an object got its card, or a marked one was focused again; asked: by a question, not a pinch
        //   RoomAnswered  a question about the room got a short answer (not a "where is")
        public event Action<bool> ObjectMarked;
        public event Action RoomAnswered;

        IGroundingSource source, mock;
        IGroundingSource Source
        {
            get
            {
                if (source != null) return source;
                if (!(Application.isEditor && QuestSimulation.Enabled))
                    foreach (var candidate in GetComponents<IGroundingSource>())
                        if (!candidate.Mock) return source = candidate; // added after the scene loads
                return mock;
            }
        }
        CaptureDemo demo;
        ObjectPositioning positioning;
        readonly List<Found> found = new List<Found>();
        // The newest answer from the server (not one restored from History): only its outline is fresh enough to
        // start tracking from.
        InferenceResult freshResult;
        // Where the last pinch aimed (RoomPrompting): a mock answer has no real mask, so its object stands there.
        public Vector3? PinchedAt;

        // Only the focused answer (the newest, or one picked with Track) has its brackets, full card and live tracking;
        // the others keep a minimized card (name + Track) where they were last seen. With LiveTracking.MultiTrack, the
        // ones still tracked keep their full card and marks too: they are followed, so there is nothing to Track.
        sealed class Found
        {
            public string Name;
            public GroundingAnswer Answer;
            public Vector3 Centre, Size; // where the answer's points were, and their box
            public PropertyPanel Card;
            public TrackCue Mark; // the brackets; the card hangs from its anchor
            // How far it has moved from the answer's points, as of the last time it was seen (kept when it is lost
            // or unfocused; while it is tracked, ShiftNow adds how far it moved since tracking began).
            public Vector3 Shift;
            // When it was last seen by a good tracking answer, or found (Time.realtimeSinceStartup).
            public float SeenAt;
            // Whether tracking followed it in the last frame, to notice when it is lost.
            public bool WasFollowed;
            // Lost while not focused (LiveTracking.MultiTrack): the source looks for it again (FindAgain).
            public bool Refinding;
            // Since when it is being looked for (focused, not tracked), and what its card says meanwhile.
            public float SearchSince;
            public string DevStatus = "", StatusShown;

            // Mark.LastSeen is this object's own: a tracked object is tracked into its own mark.
            public Vector3 ShiftNow(bool tracked) =>
                tracked && Mark.LastSeen.Known ? Shift + (Mark.LastSeen.Centre - Mark.LastSeen.Origin) : Shift;
        }
        Found focused;

        Vector3 ShiftNow(Found item) => item.ShiftNow(item == focused || Tracked(item));
        // Live tracking follows it now: the focused object, and with LiveTracking.MultiTrack the ones focused before it
        // too, until the tracker loses them or room is needed (LiveTracking.MaxObjects).
        bool Tracked(Found item) => tracking != null && tracking.Follows(item.Mark);
        // Tracked and seen by the tracker now (not only kept, faded, where it was last seen), in any look.
        bool InView(Found item) => tracking != null && tracking.Sees(item.Mark);

        // "in view now" or "seen 2 min ago", for Past objects and WhereIs alike.
        internal static string When(bool inView, float seenAt) =>
            inView ? "in view now" : $"seen {Ago(Time.realtimeSinceStartup - seenAt)} ago";
        // Where the object is now, as far as known: the answer's points' box centre, moved.
        Vector3 Now(Found item) => item.Centre + ShiftNow(item);

        // Its points where it is now.
        List<Vector3> PointsNow(Found item)
        {
            var shift = ShiftNow(item);
            var moved = new List<Vector3>(item.Answer.points.Count);
            foreach (var p in item.Answer.points) moved.Add(p + shift);
            return moved;
        }

        // Tracking of item ended (lost, or another object focused): keep where its good answers last put it, and
        // start its last seen afresh for the next tracking.
        void KeepLastSeen(Found item, string why)
        {
            var seen = item.Mark.LastSeen;
            if (seen.Known)
            {
                // Its last seen answers are from the tracking that just ended, whether or not it is still focused or
                // still followed at this moment.
                item.Shift = item.ShiftNow(tracked: true);
                item.SeenAt = seen.At;
                Debug.Log($"SpatialLive last seen {item.Name} ({why}): from {seen.Good} good answers, spread {seen.Spread * 100:F1} cm, " +
                          $"age {Time.realtimeSinceStartup - seen.At:F1} s, moved {item.Shift.magnitude * 100:F0} cm from where it was found");
            }
            else Debug.Log($"SpatialLive last seen {item.Name} ({why}): no good answers this time, keeps the place from {Time.realtimeSinceStartup - item.SeenAt:F0} s ago");
            seen.Clear();
        }

        // One question and its answer, for the chat thread. Asked: the question as sent, when "it" was replaced.
        public sealed class Line
        {
            public string Question, Answer = "", Asked = "", Found = "";
            public bool Pending = true;
            internal object Item; // the marked object it found (a Found), for going back to it from Chat
        }
        public readonly List<Line> Thread = new List<Line>();
        public event Action ThreadChanged;
        // What "it" means: the focused object (pinched or asked), which live tracking follows.
        public string About => focused != null ? focused.Name : "";
        Line asking;
        LiveTracking tracking;

        void Awake()
        {
            demo = GetComponent<CaptureDemo>();
            mock = gameObject.AddComponent<MockGroundingSource>();
            arrow = GuideArrow.Create();
            if (demo == null) return;
            demo.ClearPanelsRequested += ClearRequested;
            demo.SelectionChanged += OnSelectionChanged;
            demo.ResultReceived += OnResult;
        }

        void OnDestroy()
        {
            if (demo != null)
            {
                demo.ClearPanelsRequested -= ClearRequested;
                demo.SelectionChanged -= OnSelectionChanged;
                demo.ResultReceived -= OnResult;
            }
            if (relocatedFrom != null) relocatedFrom.Relocated -= OnRelocated;
            Clear();
            if (arrow != null) Destroy(arrow.gameObject);
            if (remembered != null) Destroy(remembered.gameObject);
        }

        // The editor cannot listen: G and H ask fixed questions.
        void Update()
        {
            WatchFocused();
            UpdateGuide();
            ShowRemembered();
            if (Application.isEditor && QuestSimulation.Enabled && Keyboard.current != null)
            {
                // Not while typing in a field (Chat's).
                var selected = UnityEngine.EventSystems.EventSystem.current != null ? UnityEngine.EventSystems.EventSystem.current.currentSelectedGameObject : null;
                if (selected != null && selected.GetComponent<TMPro.TMP_InputField>() != null) return;
                if (Keyboard.current.gKey.wasPressedThisFrame) Ask("Where's the box?", null);
                if (Keyboard.current.hKey.wasPressedThisFrame) Ask("What's next to it?", null);
            }
        }

        IGroundingSource relocatedFrom;

        // When tracking loses the focused object, keep where it was last seen and look for it again from there
        // (LiveAsk would otherwise look where its points were when it was focused).
        void WatchFocused()
        {
            // The live source is added after the scene loads, so its event is picked up when it appears.
            var source = Source;
            if (source != relocatedFrom)
            {
                if (relocatedFrom != null) relocatedFrom.Relocated -= OnRelocated;
                relocatedFrom = source;
                if (source != null) source.Relocated += OnRelocated;
            }
            if (tracking == null) tracking = GetComponent<LiveTracking>();
            // Objects tracked while not focused (LiveTracking.MultiTrack): when the tracker lets one go, it keeps its
            // last seen place, and its marks go until it is focused again.
            foreach (var item in found)
            {
                if (item == focused) continue;
                bool tracked = Tracked(item);
                if (item.WasFollowed && !tracked)
                {
                    // Lost (in the camera's view and not seen): its card and faded marks stay where it was last seen
                    // while it is looked for.
                    KeepLastSeen(item, "lost while not focused");
                    item.Mark.Place(Now(item), Mathf.Max(item.Size.x, item.Size.z), item.Size.y);
                    item.Mark.Dimmed = true;
                    FindAgain(item);
                }
                else if (!item.WasFollowed && tracked && item.Refinding)
                {
                    // Found again: its marks and full card are back, as for an object that was never lost.
                    item.Refinding = false;
                    item.Card.gameObject.SetActive(true);
                    item.Card.Minimized = false;
                    Debug.Log($"SpatialLive focus: {item.Name} found again while not focused");
                }
                item.WasFollowed = tracked;
            }
            if (focused == null) return;
            bool following = Tracked(focused);
            if (focused.WasFollowed && !following)
            {
                KeepLastSeen(focused, "lost");
                Source.Follow(Moved(focused, Now(focused), null));
            }
            focused.WasFollowed = following;
            ShowSearch(focused, following);
        }

        // How long the card says it is looking before it says when it was last seen instead (LiveAsk keeps looking,
        // only less often, after its retryForSeconds, also 30 s).
        const float LookingSeconds = 30;

        // The focused card while its object is not tracked: "Looking for the box…", then "Last seen 2 min ago".
        void ShowSearch(Found item, bool following)
        {
            float now = Time.realtimeSinceStartup;
            if (following) item.SearchSince = now;
            string text = following || Mock ? ""
                : now - item.SearchSince < LookingSeconds ? $"Looking for {The(item.Name)}…"
                : $"Last seen {Ago(now - item.SeenAt)} ago";
            if (text == item.StatusShown) return;
            item.StatusShown = text;
            item.Card.SetStatus(text.Length > 0 ? text : item.DevStatus, text);
        }

        static string Ago(float seconds) =>
            seconds < 90 ? $"{Mathf.Max(1, Mathf.RoundToInt(seconds))} s" : seconds < 5400 ? $"{Mathf.RoundToInt(seconds / 60)} min" : $"{Mathf.RoundToInt(seconds / 3600)} h";

        // The source found the focused object somewhere else: it is there now, and tracking starts afresh there.
        // cue: the mark of the object found elsewhere; null for the focused one.
        void OnRelocated(TrackCue cue, Vector3 at)
        {
            var item = cue == null ? focused : found.Find(f => f.Mark == cue);
            if (item == null) return;
            var before = Now(item);
            // at is on its surface, the points' centre is inside it: close enough to look for it there next time.
            item.Shift = at - item.Centre;
            item.Mark.LastSeen.Clear();
            item.SeenAt = Time.realtimeSinceStartup;
            Debug.Log($"SpatialLive {item.Name} moved while not followed: {Vector3.Distance(before, at) * 100:F0} cm from where it was last seen");
        }

        // With LiveTracking.MultiTrack, a lost object that is not focused is looked for again in the background, from
        // where it was last seen, and tracked into its own marks when found.
        void FindAgain(Found item)
        {
            if (!LiveTracking.MultiTrack) return;
            item.Refinding = true;
            Source.FindAgain(item.Mark, Moved(item, Now(item), null));
        }

        void StopFindingAgain(Found item)
        {
            if (!item.Refinding) return;
            item.Refinding = false;
            Source.FindAgain(item.Mark, null);
        }

        // aim: the surface the hand pointed at when the hold began, if any (the stand-in places its answer there).
        public void Ask(string question, Vector3? aim)
        {
            if (Waiting) { Hud?.Flash("Still looking, one moment", 3); return; }
            Waiting = true;
            string target = GroundingAnswer.TargetOf(question);
            Hud?.Flash(GroundingAnswer.IsWhere(question) && target.Length > 0 ? $"Looking for {The(target)}…" : "Thinking…", 60);
            asking = new Line { Question = question };
            Thread.Add(asking);
            ThreadChanged?.Invoke();
            Source.Ask(question, About, aim, Answered);
        }

        void Answered(GroundingAnswer answer)
        {
            string target = string.IsNullOrEmpty(answer.target) ? "object" : answer.target;
            if (answer.more)
            {
                // One of several, more to come: marked now, said all together with the last.
                if (string.IsNullOrEmpty(answer.error) && answer.points != null && answer.points.Count > 0)
                {
                    Show(answer, target);
                    GuideIfOutOfView(focused);
                    Hud?.Flash($"Found {The(target)}, looking for the rest…", 60);
                    if (asking != null && asking.Found == null) { asking.Found = target; asking.Item = focused; }
                    ObjectMarked?.Invoke(true);
                }
                return;
            }
            Waiting = false;
            string said;
            if (!string.IsNullOrEmpty(answer.error))
            {
                said = !string.IsNullOrEmpty(answer.answer) ? answer.answer : "Something went wrong. Try again";
                Hud?.Flash(said, 5);
            }
            else if (answer.points != null && answer.points.Count > 0)
            {
                Show(answer, target);
                // The user looked elsewhere while waiting: lead the way to it.
                if (focused != null && Camera.main != null && !InView(Camera.main, Now(focused))) Guide(focused);
                said = string.IsNullOrEmpty(answer.answer) ? $"Here's {The(target)}" : answer.answer;
                Hud?.Flash(said, 4);
                if (asking != null && (!answer.several || asking.Found == null)) { asking.Found = target; asking.Item = focused; }
                ObjectMarked?.Invoke(true);
            }
            else if (answer.several && !string.IsNullOrEmpty(answer.answer))
            {
                // The last of several had nothing to mark; the sentence says what was found and what not.
                said = answer.answer;
                Hud?.Flash(said, 6);
            }
            else if (answer.kind == "ground" || string.IsNullOrEmpty(answer.answer))
            {
                said = $"Couldn't find {The(target)}. Walk past it once, then ask again";
                Hud?.Flash(said, 5);
            }
            else
            {
                // A short answer: under the view with its question, so it is clear what it answers.
                said = answer.answer;
                Hud?.Flash($"“{answer.question.Trim()}”  ·  {said}", 6);
                RoomAnswered?.Invoke();
            }
            Source.Say(said);
            Hud?.SetLastAnswer(answer.question, said.TrimEnd('.') + ".");
            if (asking != null)
            {
                asking.Answer = said.TrimEnd('.') + ".";
                asking.Asked = answer.asked ?? "";
                asking.Pending = false;
                asking = null;
                ThreadChanged?.Invoke();
            }
        }

        // "the kettle", but "my phone" as it is.
        // The app is the one speaking, so the asker's "my bottle" is "your bottle" here.
        static string The(string noun)
        {
            if ((noun + " ").StartsWith("my ", StringComparison.OrdinalIgnoreCase)) return "your " + noun.Substring(2).TrimStart();
            foreach (var lead in new[] { "the ", "a ", "an ", "my ", "your ", "our ", "his ", "her ", "their ", "this ", "that " })
                if ((noun + " ").StartsWith(lead, StringComparison.OrdinalIgnoreCase)) return noun;
            return "the " + noun;
        }

        void Show(GroundingAnswer answer, string target)
        {
            // Asking for an object already marked focuses that one instead of adding a second card on it. An answer
            // holds one object today; MatchAsked takes several, so some could match and some be new.
            if (found.Count > 0)
            {
                var marked = new List<ObjectMerge.Asked>();
                foreach (var m in found) marked.Add(new ObjectMerge.Asked(PointsNow(m), m.Name));
                var match = ObjectMerge.MatchAsked(marked, new[] { new ObjectMerge.Asked(answer.points, target) }, out var overlaps);
                if (match[0] >= 0)
                {
                    var same = found[match[0]];
                    Debug.Log($"SpatialLive: {target} is already marked as #{match[0] + 1} {same.Name} (overlap {overlaps[0]:P0}): focusing it");
                    Refresh(same, answer);
                    Focus(same, follow: false);
                    GuideIfOutOfView(same);
                    return;
                }
                Debug.Log($"SpatialLive: {target} is new (no marked object of {found.Count} matches)");
            }
            var shape = GroundedShape.Of(answer.points);
            var item = new Found
            {
                Name = target, Answer = answer, Centre = shape.Centre, Size = shape.Size,
                Card = PropertyPanel.Create(null), Mark = TrackCue.Create(UiStyle.Select), SeenAt = Time.realtimeSinceStartup,
            };
            item.Mark.Place(shape.Centre, Mathf.Max(shape.Size.x, shape.Size.z), shape.Size.y);
            item.Card.SetInstance(new DetectionInstance { prompt = target }, answer.mock);
            var top = shape.Centre + Vector3.up * shape.Size.y / 2;
            item.DevStatus = $"{answer.points.Count} points";
            item.Card.SetPlacement(top, new Placement(true, top, 0, 0, 0, Vector2.zero), item.DevStatus, "");
            item.Card.SetBoxSize(shape.Size);
            item.Card.AttachTo(item.Mark.Anchor);
            item.Card.RemoveRequested = () => Remove(item);
            item.Card.FocusRequested = () => Focus(item, follow: true);
            Remember(item);
            // The source already follows a new answer live (LiveAsk outlines it once in view).
            Focus(item, follow: false);
            GuideIfOutOfView(item);
        }

        // An answer found out of view (behind the user, or to a side): the arrow leads to it until it has been in view
        // a moment. One in view needs no arrow.
        void GuideIfOutOfView(Found item)
        {
            var head = Camera.main;
            if (head == null || InView(head, Now(item))) return;
            Debug.Log($"SpatialLive guide: {item.Name} was found out of view, the arrow leads to it");
            Guide(item);
        }

        // A new answer on a marked object: it was just seen there. Its card, name and colour stay. The answer's points
        // replace the old ones when they are at least as many (a view as good or better), else the old points move to
        // where the answer puts the object.
        void Refresh(Found item, GroundingAnswer answer)
        {
            var shape = GroundedShape.Of(answer.points);
            if (item == focused) KeepLastSeen(item, "asked again");
            bool better = answer.points.Count >= item.Answer.points.Count;
            if (better)
            {
                answer.colour = item.Answer.colour; // the object's colour is learned once and shared by its answers
                item.Answer = answer;
                item.Centre = shape.Centre;
                item.Size = shape.Size;
                item.Shift = Vector3.zero;
                item.DevStatus = $"{answer.points.Count} points";
                item.StatusShown = null;
                var top = shape.Centre + Vector3.up * shape.Size.y / 2;
                item.Card.SetPlacement(top, new Placement(true, top, 0, 0, 0, Vector2.zero), item.DevStatus, "");
                item.Card.SetBoxSize(shape.Size);
            }
            else item.Shift = shape.Centre - item.Centre;
            item.SeenAt = Time.realtimeSinceStartup;
            item.Mark.LastSeen.Clear();
            item.Mark.Place(Now(item), Mathf.Max(item.Size.x, item.Size.z), item.Size.y);
            if (better) item.Card.AttachTo(item.Mark.Anchor); // SetPlacement let go of the anchor
        }

        // Make item the one with brackets, full card and live tracking; the one before shrinks to a minimized card.
        // outline: a fresh /v1/segment answer that shows it (a pinch's), to track from at once; else it is looked for.
        void Focus(Found item, bool follow, InstanceSelectionContext outline = null)
        {
            if (tracking == null) tracking = GetComponent<LiveTracking>();
            if (focused == item)
            {
                // Pinched again while focused: if tracking has lost it, the new outline starts it again.
                if (item != null && outline != null && !Tracked(item))
                {
                    KeepLastSeen(item, "pinched again");
                    Source.Follow(Moved(item, Now(item), outline));
                }
                return;
            }
            Debug.Log($"SpatialLive focus: {(item != null ? item.Name : "none")} (was {(focused != null ? focused.Name : "none")}), follow={follow}");
            if (focused != null && LiveTracking.MultiTrack && Tracked(focused))
            {
                // Still tracked: its marks and full card go on following it, as for the focused one. Its last seen
                // place stays live (Mark.LastSeen), so nothing is kept here. Lost later, WatchFocused hides them.
                var before = focused;
                focused = null;
                before.Mark.Persistent = false;
                Debug.Log($"SpatialLive focus: {before.Name} stays tracked while not focused ({tracking.FollowedCount} tracked)");
            }
            else if (focused != null)
            {
                var before = focused;
                KeepLastSeen(before, "unfocused");
                focused = null; // before is no longer tracked: Now(before) is its kept place
                before.Card.Minimized = true;
                // With one tracked object, only the focused object has a card in the room; the others are listed in
                // Past objects (palm menu), so no cards are left hanging where objects were. With LiveTracking.MultiTrack it
                // is looked for in the background (FindAgain below): its card and faded marks stay where it was last
                // seen meanwhile.
                if (!LiveTracking.MultiTrack) before.Card.gameObject.SetActive(false);
                before.Mark.Persistent = false;
                // The minimized card hangs where the object was last seen, not where the final answer put it.
                before.Mark.Place(Now(before), Mathf.Max(before.Size.x, before.Size.z), before.Size.y);
                before.Mark.Hide();
                before.Mark.Dimmed = LiveTracking.MultiTrack;
                before.WasFollowed = false;
                FindAgain(before);  // it was lost while focused: the search goes on in the background
            }
            focused = item;
            if (item == null)
            {
                if (tracking != null) tracking.OutsideCue = null;
                if (follow) Source.Follow(null);
                return;
            }
            StopFindingAgain(item);  // focused, the source looks for it as the focused one
            item.Card.gameObject.SetActive(true);
            item.Card.Minimized = false;
            item.Mark.Persistent = true;
            if (Tracked(item))
            {
                // Tracked already (it was focused before, LiveTracking.MultiTrack): it stays where tracking has it, and
                // the source follows it on from that outline instead of looking for it again.
                if (tracking != null) tracking.OutsideCue = item.Mark;
                item.WasFollowed = true;
                item.SearchSince = Time.realtimeSinceStartup;
                item.StatusShown = null;
                if (follow)
                {
                    var on = Moved(item, Now(item), null);
                    on.requestId = tracking.RequestOf(item.Mark);
                    Source.Follow(on);
                }
                return;
            }
            // Where it was last seen (tracking may have moved it since the answer).
            item.Mark.LastSeen.Clear();
            item.WasFollowed = false;
            var at = Now(item);
            item.Mark.Place(at, Mathf.Max(item.Size.x, item.Size.z), item.Size.y);
            // Live tracking moves these brackets.
            if (tracking != null) tracking.OutsideCue = item.Mark;
            item.SearchSince = Time.realtimeSinceStartup;
            item.StatusShown = null;
            if (follow) Source.Follow(Moved(item, at, outline));
        }

        // The item's answer with its points where it was last seen, and the outline to track from, if any.
        static GroundingAnswer Moved(Found item, Vector3 at, InstanceSelectionContext outline)
        {
            var moved = new GroundingAnswer { question = item.Answer.question, target = item.Answer.target, answer = item.Answer.answer, colour = item.Answer.colour };
            var shift = at - item.Centre;
            foreach (var p in item.Answer.points) moved.points.Add(p + shift);
            if (outline != null)
            {
                moved.requestId = outline.Result.Response.request_id;
                moved.instanceId = outline.Instance.instance_id;
            }
            return moved;
        }

        // ---------------------------------------------------------------- past objects

        // The marked objects are the memory: each keeps its card where it was last seen. The oldest seen goes first.
        public const int MaxRemembered = 20;

        // A marked object, for the Objects panel: newest seen first.
        public sealed class PastObject
        {
            public string Name;
            public Vector3 At;
            public float SeenAt;
            public bool Focused, InView;
            internal object Key;
        }

        GuideArrow arrow;
        // The object the arrow leads to, and since when it has been in view.
        Found guided;
        float inViewSince = -1;
        const float FoundAfterSeconds = 1.5f;

        void Remember(Found item)
        {
            found.Add(item);
            while (found.Count > MaxRemembered)
            {
                Found oldest = null;
                foreach (var f in found)
                    if (f != focused && f != item && (oldest == null || SeenAt(f) < SeenAt(oldest))) oldest = f;
                if (oldest == null) break;
                Debug.Log($"SpatialLive memory: forgetting {oldest.Name} (more than {MaxRemembered} objects)");
                Remove(oldest);
            }
        }

        float SeenAt(Found item) => item.WasFollowed ? Time.realtimeSinceStartup : item.SeenAt;

        public List<PastObject> PastObjects()
        {
            var list = new List<PastObject>(found.Count);
            foreach (var f in found)
                list.Add(new PastObject { Name = f.Name, At = Now(f), SeenAt = SeenAt(f), Focused = f == focused, InView = InView(f), Key = f });
            list.Sort((a, b) => b.SeenAt.CompareTo(a.SeenAt));
            return list;
        }

        // The past object most like what was said, and how alike (ObjectNameMatch), or null.
        public PastObject Recall(string said, out float score)
        {
            score = 0;
            PastObject best = null;
            foreach (var past in PastObjects())
            {
                float s = ObjectNameMatch.Score(said, past.Name);
                if (s > score) { score = s; best = past; }
            }
            return best;
        }

        // Back to a past object: it gets the brackets and full card at its last seen place, the arrow leads there,
        // and live tracking looks for it, to follow it again once it is in view.
        public void GoTo(PastObject past)
        {
            if (!(past?.Key is Found item) || !found.Contains(item)) return;
            Focus(item, follow: true);
            Guide(item);
            Hud?.Flash(WhereIs(item), 6);
        }

        // Deleted from the past objects: gone from the room and the list. The focused one is not replaced by another.
        public void Forget(PastObject past)
        {
            if (!(past?.Key is Found item) || !found.Contains(item)) return;
            Debug.Log($"SpatialLive memory: forgetting {item.Name} (deleted)");
            if (focused == item) Focus(null, follow: true);
            Remove(item);
        }

        // A Chat line's object, pinched in the thread: back to it as from the past objects. Deleted since: it is looked
        // for in the room again.
        public void GoTo(Line line)
        {
            if (line == null || string.IsNullOrEmpty(line.Found)) return;
            if (line.Item is Found item && found.Contains(item))
            {
                foreach (var past in PastObjects()) if (past.Key == (object)item) { GoTo(past); return; }
            }
            LookFor(line.Found);
        }

        // Not a past object: look for it in the room ("where's the …").
        public void LookFor(string thing) => Ask($"Where's the {ObjectNameMatch.Normalise(thing)}?", null);

        void Guide(Found item)
        {
            guided = item;
            inViewSince = -1;
        }

        // "Chair: seen 2 min ago, 3.1 m to your left"
        string WhereIs(Found item)
        {
            string when = When(InView(item), item.SeenAt);
            var head = Camera.main;
            if (head == null) return $"{Capitalise(item.Name)}: {when}";
            var at = Now(item);
            var local = head.transform.InverseTransformPoint(at);
            float angle = Mathf.Atan2(local.x, local.z) * Mathf.Rad2Deg;
            string side = Mathf.Abs(angle) < 30 ? "ahead" : Mathf.Abs(angle) > 135 ? "behind you" : angle > 0 ? "to your right" : "to your left";
            return $"{Capitalise(item.Name)}: {when}, {Vector3.Distance(head.transform.position, at):0.0} m {side}";
        }

        // The arrow leads to the guided object while it is out of view: one gone back to (Past objects, a Chat link,
        // History), or an answer that came while the user looked elsewhere. Not for an object the user is looking at
        // when it is found. It ends once the object has been in view a moment; the brackets and mask show it then.
        void UpdateGuide()
        {
            if (arrow == null) return;
            var head = Camera.main;
            if (guided == null || guided != focused || !found.Contains(guided) || head == null) { guided = null; arrow.Hide(); return; }
            var at = Now(guided);
            if (!InView(head, at))
            {
                inViewSince = -1;
                arrow.Point(at, Capitalise(guided.Name), Vector3.Distance(head.transform.position, at));
                return;
            }
            arrow.Hide();
            if (inViewSince < 0) inViewSince = Time.realtimeSinceStartup;
            else if (Time.realtimeSinceStartup - inViewSince > FoundAfterSeconds)
            {
                Debug.Log($"SpatialLive guide: {guided.Name} is in view");
                guided = null;
            }
        }

        static bool InView(Camera head, Vector3 at)
        {
            var v = head.WorldToViewportPoint(at);
            return v.z > .1f && v.x > .1f && v.x < .9f && v.y > .1f && v.y < .9f;
        }

        // ---------------------------------------------------------------- pinched objects

        void OnResult(InferenceResult result) => freshResult = result;

        // A pinched object was selected (RoomPrompting.Decide, or History showing a task again): positioning measures it,
        // then it becomes a marked object, or focuses the marked one it is.
        void OnSelectionChanged(InstanceSelectionContext selection)
        {
            if (selection == null) return;
            if (positioning == null) positioning = GetComponent<ObjectPositioning>(); // added after the scene loads
            // History's tasks are old photos: their outline is not where the object is now, so those are looked for.
            bool fresh = ReferenceEquals(selection.Result, freshResult) && !selection.IsMock;
            var aim = PinchedAt;
            if (positioning == null) { Pinched(selection, new ObjectPositioning.Measurement(), fresh, aim); return; }
            StartCoroutine(positioning.Measure(selection, measured => Pinched(selection, measured, fresh, aim)));
        }

        void Pinched(InstanceSelectionContext selection, ObjectPositioning.Measurement measured, bool fresh, Vector3? aim)
        {
            var instance = selection.Instance;
            string kind = selection.Result.SubmittedInput == null ? "text" : selection.Result.SubmittedInput.kind;
            bool named = ObjectNames.Named(instance.prompt, kind) != null;
            string name = ObjectNames.Of(instance, kind);
            var points = measured.Points;
            // A mock answer is the chair example, not this room: its object stands where the pinch aimed.
            if (points.Count == 0 && selection.IsMock && aim.HasValue)
                points = MockGroundingSource.Cube(aim.Value + Vector3.up * .1f, .2f, instance.instance_id);
            if (points.Count == 0)
            {
                Hud?.Flash($"Couldn't measure the {name}. Look at it and pinch again", 5);
                return;
            }
            // Already marked: the pinch's mask covers most of a marked object's points in the photo.
            if (measured.HasCamera && measured.Mask != null && found.Count > 0)
            {
                var camera = measured.Camera;
                var mask = measured.Mask;
                var marked = new List<IList<Vector3>>();
                foreach (var item in found) marked.Add(PointsNow(item));
                int index = ObjectMerge.PinchedMarked(camera, marked, pixel => mask.Contains(pixel, camera.Width, camera.Height, 0), measured.Farthest);
                if (index >= 0)
                {
                    var same = found[index];
                    Debug.Log($"SpatialLive pinch on {name} is the marked {same.Name}: focusing it");
                    Hud?.Flash(Capitalise(same.Name) + " is already marked", 3);
                    Focus(same, follow: true, fresh ? selection : null);
                    if (!fresh) Guide(same);
                    ObjectMarked?.Invoke(false);
                    return;
                }
            }
            var answer = new GroundingAnswer { target = name, points = points, mock = selection.IsMock, colour = ObjectMerge.ObjectColour.Of(instance) };
            var shape = GroundedShape.Of(points);
            // A few live-depth hits can make a flat or tiny shape; the brackets still need some size.
            var size = Vector3.Max(shape.Size, Vector3.one * .05f);
            var added = new Found
            {
                Name = name, Answer = answer, Centre = shape.Centre, Size = size,
                Card = PropertyPanel.Create(null), Mark = TrackCue.Create(UiStyle.Select), SeenAt = Time.realtimeSinceStartup,
            };
            added.Mark.Place(shape.Centre, Mathf.Max(size.x, size.z), size.y);
            added.Card.SetInstance(instance, selection.IsMock, named);
            // The card hangs over the object as an asked one's does; its size and developer line are positioning's measure.
            var top = shape.Centre + Vector3.up * size.y / 2;
            var surface = measured.Placement;
            added.DevStatus = surface.HasValue
                ? $"{Capitalise(measured.Source)}: {surface.Value.Hits} of {surface.Value.Rays} rays hit, depth {surface.Value.Depth:0.00} m, {points.Count} points"
                : $"{Capitalise(measured.Source)}, {points.Count} points";
            added.Card.SetPlacement(top, new Placement(true, top, surface?.Depth ?? 0, surface?.Hits ?? 0, surface?.Rays ?? 0,
                    surface?.VisibleSizeMetres ?? Vector2.zero), added.DevStatus, "");
            if (measured.BoxSize.HasValue) added.Card.SetBoxSize(measured.BoxSize.Value);
            else if (points.Count >= 30) added.Card.SetBoxSize(shape.Size);
            added.Card.AttachTo(added.Mark.Anchor);
            added.Card.RemoveRequested = () => Remove(added);
            added.Card.FocusRequested = () => Focus(added, follow: true);
            Remember(added);
            Focus(added, follow: true, fresh ? selection : null);
            if (!fresh && !selection.IsMock) Guide(added); // shown again from History: lead the way to it
            ObjectMarked?.Invoke(false);
        }

        // The focused object's mask from memory: its points where it was last seen, projected into the current view
        // and filled in, drawn see-through over it whenever it is in view and live tracking draws no mask of its own
        // (before tracking finds it again, or when it cannot). Works from any viewpoint, unlike a photo's mask.
        const float RememberedOpacity = .45f, RememberedEvery = .05f;
        const int RememberedWidth = 192;
        LiveMaskQuad remembered;
        Color32[] rememberedPixels;
        float rememberedAt;

        void ShowRemembered()
        {
            // Live tracking follows it (and draws its mask): WatchFocused keeps WasFollowed.
            bool live = focused != null && focused.WasFollowed;
            var head = Camera.main;
            if (focused == null || live || head == null || focused.Answer.points.Count == 0) { HideRemembered(); return; }
            if (Time.realtimeSinceStartup - rememberedAt < RememberedEvery) return;
            rememberedAt = Time.realtimeSinceStartup;
            int width = RememberedWidth, height = Mathf.Max(1, Mathf.RoundToInt(width / Mathf.Max(.1f, head.aspect)));
            var camera = CameraModel.Nominal(width, height, head.transform.position, head.transform.rotation, head.fieldOfView);
            float depth = camera.DepthOf(Now(focused));
            if (!(depth > .1f)) { HideRemembered(); return; }
            var points = PointsNow(focused);
            // Each point a dot about as wide as the gap between points on screen, so they join into one shape.
            float across = Mathf.Max(focused.Size.x, Mathf.Max(focused.Size.y, focused.Size.z));
            float pixelsAcross = across / depth * camera.FocalPx.y;
            int radius = Mathf.Clamp(Mathf.CeilToInt(.6f * pixelsAcross / Mathf.Sqrt(points.Count)), 1, 8);
            if (rememberedPixels == null || rememberedPixels.Length != width * height) rememberedPixels = new Color32[width * height];
            else System.Array.Clear(rememberedPixels, 0, rememberedPixels.Length);
            // The texture says how see-through the mask is (LiveMaskQuad draws its colour opaque).
            var on = new Color32(255, 255, 255, (byte)(255 * RememberedOpacity));
            int inView = 0;
            foreach (var p in points)
            {
                if (camera.DepthOf(p) < .05f || !camera.TryProject(p, out var pixel)) continue;
                int cx = Mathf.RoundToInt(pixel.x), cy = height - 1 - Mathf.RoundToInt(pixel.y); // texture rows bottom-up
                if (cx < -radius || cy < -radius || cx >= width + radius || cy >= height + radius) continue;
                inView++;
                for (int y = Mathf.Max(0, cy - radius); y <= Mathf.Min(height - 1, cy + radius); y++)
                    for (int x = Mathf.Max(0, cx - radius); x <= Mathf.Min(width - 1, cx + radius); x++)
                        if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= radius * radius) rememberedPixels[y * width + x] = on;
            }
            if (inView == 0) { HideRemembered(); return; }
            if (remembered == null)
            {
                remembered = LiveMaskQuad.Create(UiStyle.Select);
            }
            remembered.Show(camera, depth, rememberedPixels, width, height);
        }

        void HideRemembered()
        {
            if (remembered != null && remembered.gameObject.activeSelf) remembered.gameObject.SetActive(false);
        }

        static string Capitalise(string text) => string.IsNullOrEmpty(text) ? "" : char.ToUpper(text[0]) + text.Substring(1);

        void Remove(Found item)
        {
            if (focused == item)
            {
                // The next newest takes over, so something is still followed.
                Found next = null;
                for (int i = found.Count - 1; i >= 0; i--) if (found[i] != item) { next = found[i]; break; }
                Focus(next, follow: true);
            }
            StopFindingAgain(item);
            if (item.Card != null) Destroy(item.Card.gameObject);
            if (tracking != null && item.Mark != null && tracking.Follows(item.Mark)) tracking.Untrack(item.Mark);
            if (tracking != null && item.Mark != null && tracking.OutsideCue == item.Mark) tracking.OutsideCue = null;
            if (item.Mark != null) Destroy(item.Mark.gameObject);
            found.Remove(item);
            if (guided == item) guided = null;
        }

        // History shows a task again: it clears the panels first, but the marked objects are the memory and stay.
        bool keepOnClear;
        public void KeepObjectsOnNextClear() => keepOnClear = true;

        void ClearRequested()
        {
            if (keepOnClear) { keepOnClear = false; return; }
            Clear();
        }

        public void Clear()
        {
            // Nothing takes over: everything goes (LiveAsk forgets its target on the same Clear).
            Focus(null, follow: false);
            foreach (var item in found.ToArray()) Remove(item);
        }
    }

    // What the pipeline answers (POST /v1/live/ask of the live ask server), points in Unity world metres.
    public sealed class GroundingAnswer
    {
        public string question, answer, target, error, asked = "", kind = "";
        public List<Vector3> points = new List<Vector3>();
        public bool mock;
        // One object of a question asking for several ("the plant and the keyboard"): the source answers once per
        // object, more set on all but the last; the last one's answer is the sentence for all of them, and it may
        // have no points (the last asked for was not found).
        public bool several, more;
        // Only for following: the /v1/segment answer and instance that outline the object in a photo just taken (a
        // pinch's), so tracking starts from them instead of looking for the object again. Empty otherwise.
        public string requestId = "";
        public int instanceId;
        // The object's colour, shared by all its answers: set from a pinch's instance, or learned by the source when
        // it first outlines the object; used to tell it from others of its name when it has moved.
        public ObjectMerge.ObjectColour colour = new ObjectMerge.ObjectColour();

        // A "where is" question, as the server reads it (only for the line shown while waiting).
        public static bool IsWhere(string question)
        {
            string text = (question ?? "").Trim().ToLowerInvariant();
            foreach (var lead in new[] { "um ", "uh ", "so ", "okay ", "ok ", "hey " })
                if (text.StartsWith(lead)) text = text.Substring(lead.Length).TrimStart(' ', ',');
            foreach (var lead in new[] { "where", "show", "can you show me", "could you show me", "find", "highlight", "point to",
                         "point at", "locate", "look for", "i'm looking for", "give me", "get me", "bring me", "hand me", "fetch me",
                         "i want", "i need", "i'd like", "take me to", "guide me to", "go to", "mark", "outline", "track", "focus on" })
                if (text.StartsWith(lead)) return true;
            return false;
        }

        // "Where's the red box?" -> "red box". Only for the line shown while waiting and the stand-in;
        // the server finds its own target.
        public static string TargetOf(string question)
        {
            string text = (question ?? "").Trim().TrimEnd('.', '!', '?', ',').Trim().ToLowerInvariant();
            foreach (var lead in new[] { "um ", "uh ", "so ", "okay ", "ok ", "hey " })
                if (text.StartsWith(lead)) text = text.Substring(lead.Length).TrimStart(' ', ',');
            foreach (var lead in new[] { "can you show me", "could you show me", "show me", "show", "where's", "where is", "where are",
                         "find me", "find", "highlight", "point to", "point at", "locate", "look for", "i'm looking for", "what about",
                         "give me", "get me", "bring me", "hand me", "fetch me", "i want to see", "i want to find", "i want", "i need",
                         "i'd like", "take me to", "guide me to", "go to", "mark", "outline", "track", "focus on", "where" })
                if (text.StartsWith(lead + " ")) { text = text.Substring(lead.Length + 1); break; }
            foreach (var article in new[] { "the ", "a ", "an " })
                if (text.StartsWith(article)) { text = text.Substring(article.Length); break; }
            return text.Trim();
        }
    }

    public interface IGroundingSource
    {
        bool Mock { get; }
        string Problem { get; }
        // about: the object "it" means in the question (the newest found one), or empty.
        void Ask(string question, string about, Vector3? aim, Action<GroundingAnswer> answered);
        // Follow this answer live from now on (it was picked again, or pinched); null stops following. With a
        // requestId, tracking starts from that outline.
        void Follow(GroundingAnswer answer);
        // Read an answer out loud.
        void Say(string text);
        // An object was not where it was last seen and was found elsewhere (a surface point on it): the focused one
        // (cue null) or one found again for FindAgain (its cue).
        event Action<TrackCue, Vector3> Relocated;
        // With LiveTracking.MultiTrack: look in the background for an object lost while not focused, from answer (its
        // points where it was last seen), and track it into cue when found; a null answer stops looking.
        void FindAgain(TrackCue cue, GroundingAnswer answer);
        // Forget the room seen so far (the walk the answers are found in) and map it again from now on; done gets
        // what to tell the user.
        void ResetMap(Action<string> done);
    }

    // Stand-in until the live-ask server is connected: after a pause like the real pipeline's (~2.5 s), it "finds" a
    // 30 cm object where the hand pointed (or 1.5 m ahead), as points on its surface, and names it after the question.
    // "nothing" or "nowhere" in the question tries the not-found path.
    public sealed class MockGroundingSource : MonoBehaviour, IGroundingSource
    {
        const float Seconds = 2.5f, Side = .3f;
        public bool Mock => true;
        public string Problem => "";
        public event Action<TrackCue, Vector3> Relocated { add { } remove { } }
        public void FindAgain(TrackCue cue, GroundingAnswer answer) { }
        public void Follow(GroundingAnswer answer) { }
        public void Say(string text) => Debug.Log("Mock grounding says: " + text);
        public void ResetMap(Action<string> done) => done?.Invoke("Map reset (stand-in: there is no live map)");

        public void Ask(string question, string about, Vector3? aim, Action<GroundingAnswer> answered) =>
            StartCoroutine(Answer(question, about, aim, answered));

        IEnumerator Answer(string question, string about, Vector3? aim, Action<GroundingAnswer> answered)
        {
            yield return new WaitForSecondsRealtime(Seconds);
            var answer = new GroundingAnswer { question = question, target = GroundingAnswer.TargetOf(question), mock = true };
            if (!GroundingAnswer.IsWhere(question))
            {
                // Any other question: a short answer, "it" replaced by the found object's name as the server does.
                answer.kind = "qa";
                answer.answer = "A plant.";
                if (!string.IsNullOrEmpty(about) && question.IndexOf(" it", StringComparison.OrdinalIgnoreCase) >= 0)
                    answer.asked = System.Text.RegularExpressions.Regex.Replace(question, @"\bit\b", "the " + about,
                        System.Text.RegularExpressions.RegexOptions.IgnoreCase);
                answered(answer);
                yield break;
            }
            if (answer.target.Length == 0) answer.target = "object";
            if (question.IndexOf("nothing", StringComparison.OrdinalIgnoreCase) >= 0
                || question.IndexOf("nowhere", StringComparison.OrdinalIgnoreCase) >= 0)
            { answered(answer); yield break; }

            var head = Camera.main != null ? Camera.main.transform : null;
            Vector3 surface = aim ?? (head != null ? head.position + Flat(head.forward) * 1.5f + Vector3.down * .4f : Vector3.forward * 1.5f);
            // The object stands on the surface point, turned to face the viewer.
            var centre = surface + Vector3.up * Side / 2;
            var yaw = head != null ? Quaternion.LookRotation(Flat(head.forward)) * Quaternion.Euler(0, 20, 0) : Quaternion.identity;
            answer.points = Cube(centre, Side, question.GetHashCode(), yaw);
            answer.answer = $"Here's the {answer.target}";
            answered(answer);
        }

        // Points on a cube's faces: the stand-in's answer, and a mock pinch's object.
        public static List<Vector3> Cube(Vector3 centre, float side, int seed, Quaternion? turn = null)
        {
            var points = new List<Vector3>();
            var yaw = turn ?? Quaternion.identity;
            var random = new System.Random(seed);
            for (int i = 0; i < 1500; i++)
            {
                // A random point on a random face of the cube, a little noisy like real depth.
                var p = new Vector3((float)random.NextDouble() - .5f, (float)random.NextDouble() - .5f, (float)random.NextDouble() - .5f);
                int axis = random.Next(3);
                p[axis] = random.Next(2) == 0 ? -.5f : .5f;
                p += new Vector3((float)random.NextDouble() - .5f, (float)random.NextDouble() - .5f, (float)random.NextDouble() - .5f) * .03f;
                points.Add(centre + yaw * (p * side));
            }
            return points;
        }

        static Vector3 Flat(Vector3 v) { v.y = 0; return v.sqrMagnitude > 1e-6f ? v.normalized : Vector3.forward; }
    }

    // The upright box of a point cloud: turned to its main horizontal direction, with the outer 5% of points on each
    // side left out (stray depth). Size x = width, y = height, z = depth, as PropertyPanel.SetBoxSize wants.
    public readonly struct GroundedShape
    {
        public readonly Vector3 Centre, Size;
        public readonly Quaternion Rotation;
        GroundedShape(Vector3 centre, Vector3 size, Quaternion rotation) { Centre = centre; Size = size; Rotation = rotation; }

        public static GroundedShape Of(List<Vector3> points)
        {
            if (points == null || points.Count == 0) return new GroundedShape(Vector3.zero, Vector3.zero, Quaternion.identity);
            double mx = 0, mz = 0;
            foreach (var p in points) { mx += p.x; mz += p.z; }
            mx /= points.Count; mz /= points.Count;
            double xx = 0, zz = 0, xz = 0;
            foreach (var p in points) { double dx = p.x - mx, dz = p.z - mz; xx += dx * dx; zz += dz * dz; xz += dx * dz; }
            float angle = .5f * Mathf.Atan2((float)(2 * xz), (float)(xx - zz)); // main axis in the floor plane
            var rotation = Quaternion.Euler(0, -angle * Mathf.Rad2Deg, 0);
            var inverse = Quaternion.Inverse(rotation);
            int n = points.Count;
            var a = new float[n]; var b = new float[n]; var c = new float[n];
            for (int i = 0; i < n; i++) { var local = inverse * points[i]; a[i] = local.x; b[i] = local.y; c[i] = local.z; }
            Array.Sort(a); Array.Sort(b); Array.Sort(c);
            int lo = Mathf.FloorToInt(n * .05f), hi = Mathf.Max(lo, Mathf.CeilToInt(n * .95f) - 1);
            var min = new Vector3(a[lo], b[lo], c[lo]);
            var max = new Vector3(a[hi], b[hi], c[hi]);
            return new GroundedShape(rotation * ((min + max) / 2), max - min, rotation);
        }
    }

    // A found object's points, drawn small and see-through in the selection colour; they fade in when shown.
    // Each point is three crossed squares, so it reads from any side without turning to the viewer.
    public sealed class GroundedPoints : MonoBehaviour
    {
        const float PointSize = .007f, Alpha = .55f, FadeSeconds = .5f;
        static readonly int BaseColorId = Shader.PropertyToID("_BaseColor");
        Material material;
        float shownAt;

        public static GroundedPoints Create(List<Vector3> points)
        {
            var go = new GameObject("Grounded points");
            var self = go.AddComponent<GroundedPoints>();
            var source = Resources.Load<Material>("InstanceOverlay"); // URP Unlit, transparent; ships in the build
            if (source != null) self.material = new Material(source);
            go.AddComponent<MeshFilter>().sharedMesh = Build(points);
            var renderer = go.AddComponent<MeshRenderer>();
            renderer.sharedMaterial = self.material;
            renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            renderer.receiveShadows = false;
            self.shownAt = Time.unscaledTime;
            self.Tint(0);
            return self;
        }

        static Mesh Build(List<Vector3> points)
        {
            float h = PointSize / 2;
            var vertices = new List<Vector3>(points.Count * 12);
            var triangles = new List<int>(points.Count * 18);
            var axes = new[] { (Vector3.right, Vector3.up), (Vector3.up, Vector3.forward), (Vector3.forward, Vector3.right) };
            foreach (var p in points)
                foreach (var (u, v) in axes)
                {
                    int i = vertices.Count;
                    vertices.Add(p + (-u - v) * h); vertices.Add(p + (u - v) * h);
                    vertices.Add(p + (u + v) * h); vertices.Add(p + (-u + v) * h);
                    triangles.Add(i); triangles.Add(i + 1); triangles.Add(i + 2);
                    triangles.Add(i); triangles.Add(i + 2); triangles.Add(i + 3);
                }
            var mesh = new Mesh { name = "Grounded points", indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 };
            mesh.SetVertices(vertices);
            mesh.SetTriangles(triangles, 0);
            mesh.RecalculateBounds();
            return mesh;
        }

        void Tint(float alpha)
        {
            if (material == null) return;
            var colour = UiStyle.Select;
            colour.a = alpha;
            material.SetColor(BaseColorId, colour);
        }

        void Update()
        {
            float t = (Time.unscaledTime - shownAt) / FadeSeconds;
            if (t <= 1.05f) Tint(Alpha * Mathf.SmoothStep(0, 1, Mathf.Clamp01(t)));
        }

        void OnDestroy()
        {
            if (material != null) Destroy(material);
            var filter = GetComponent<MeshFilter>();
            if (filter != null && filter.sharedMesh != null) Destroy(filter.sharedMesh);
        }
    }
}
