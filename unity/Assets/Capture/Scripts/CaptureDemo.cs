using System;
using System.Collections;
using System.Collections.Generic;
using TMPro;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;
using UnityEngine.XR.Interaction.Toolkit.UI;

namespace SpatialLive.Capture
{
    [RequireComponent(typeof(RecordedFrameSource), typeof(QuestFrameSource), typeof(SegmentationClient))]
    public sealed class CaptureDemo : MonoBehaviour
    {
        // SDF font asset built by CaptureTools.BuildUIFonts; SDF text stays sharp at any panel distance.
        public const string UiFontPath = UiStyle.BodyFontPath;
        public bool loadExampleOnStart;
        public bool worldSpaceInEditor;
        // 1.1 m keeps body text near 1 degree of view tall (UiStyle.MinFontSize) while the window still fits the view.
        public float panelDistance = 1.1f;
        public CapturedFrame CurrentFrame { get; private set; }
        public InferenceResult CurrentResult { get; private set; }
        public InstanceSelectionContext CurrentSelection => selection.Selection;
        // A capture or request is running; live tracking leaves the camera to it meanwhile.
        public bool Busy => busy;
        // Positioning can subscribe later. Null means the selection was undone or invalidated.
        public event Action<InstanceSelectionContext> SelectionChanged;
        // Raised with the undone selection, before SelectionChanged reports the restored one.
        public event Action<InstanceSelectionContext> SelectionUndone;
        // Positioning keeps a property panel per selected object; Clear panels asks it to remove them.
        public event Action ClearPanelsRequested;
        // Cards off leaves only the masks and boxes, in case the card values are not trusted.
        public bool ShowCards { get; private set; } = true;
        public event Action<bool> ShowCardsChanged;
        // Raised with the capture ID when an earlier capture is shown again from the history.
        public event Action<string> CaptureShown;
        int panelCount;
        // Every capture of the session with its latest result; only the shown one is decoded.
        sealed class CaptureEntry
        {
            public CapturedFrame Frame;
            public InferenceResult Result;
            public RenderTexture Thumbnail;
        }
        readonly List<CaptureEntry> history = new List<CaptureEntry>();
        readonly List<Button> captureButtons = new List<Button>();
        int historyIndex = -1;
        RectTransform captureThumbs;
        ScrollRect captureScroll;
        Button previousCaptureButton, nextCaptureButton;
        TMP_Text captureCounter;
        const int ThumbnailHeight = 96;
        readonly InstanceSelectionModel selection = new InstanceSelectionModel();
        readonly Dictionary<int, Button> instanceButtons = new Dictionary<int, Button>();
        string sessionId;
        RecordedFrameSource recorded;
        // What Shoot uses in the editor: the bundled photo, or the simulated room when the Quest is simulated.
        FrameCaptureSource editorSource;
        QuestFrameSource quest;
        SegmentationClient client;
        QuestVoiceInput voice;
        Button voiceButton;
        Canvas canvas;
        TMP_InputField prompt;
        TMP_Text status, sourceInfo, resultCaption, selectionSummary, emptyDetections, selectionHelp;
        RawImage preview, annotation, selectionOverlay;
        RectTransform previewViewport;
        RectTransform instanceRows, selectionBounds;
        GameObject annotationViewport, listViewport, listCaption, selectionPanel;
        ScrollRect instanceScroll;
        TMP_InputField instanceIdInput;
        Button exampleButton, reshootButton, sendButton, selectIdButton, undoSelectionButton;
        Texture2D previewTexture, annotationTexture, selectionOverlayTexture;
        Color32[] overlayPixels;
        bool busy;
        FrameCaptureSource lastCaptureSource;
        GameObject reviewWindow, launcher;
        TMP_Text launcherStatus, promptHelp;
        Button launchButton, reopenButton, retrySetupButton, closeButton, clearPanelsButton, cardsButton;
        readonly Dictionary<SegmentationPromptMode, Button> promptModeButtons = new Dictionary<SegmentationPromptMode, Button>();
        SegmentationPromptMode promptMode;
        SegmentationPrompt spatialPrompt;
        readonly BoxStrokeModel boxStroke = new BoxStrokeModel();
        readonly AreaStrokeModel areaStroke = new AreaStrokeModel();
        RawImage areaOverlay;
        Texture2D areaTexture;
        // Positioning provides the depth recorded with the capture, aligned to the photo's pixels.
        RawImage depthOverlay;
        Button depthButton;
        bool showDepth;
        ImageStrokePicker strokePicker;
        StrokePreviewGraphic strokePreview;
        string DrawingInstructions => promptMode == SegmentationPromptMode.Area
            ? "Hold pinch or trigger and trace the object outline. Release to close and review the filled area." : BoxInstructions;
        const string BoxInstructions = "Hold pinch or trigger, draw across the object, then release. No closed shape needed. Mouse: hold and drag.";
        RectTransform promptRegion, promptPoint;
        bool captureFailed, countingDown;
        Button cancelCountdownButton;
        TMP_Text shootLabel;
        TMP_FontAsset font;
        GameObject ownedEventSystem;

        // For the in-room UI (QuestUi): read-only state and the actions its menu and viewfinder use.
        public PanelSummon Summon { get; private set; }
        // Set by QuestUi: everything happens in the room. There is no floating Shoot (the menu has it), and a
        // photo does not open the window; the window (History) opens only from the menu.
        public bool InRoomUi
        {
            get => inRoomUi;
            // The window is built (with its floating Shoot showing) before QuestUi sets this, so hide it now.
            set { inRoomUi = value; if (value && launcher != null) launcher.SetActive(false); }
        }
        bool inRoomUi;
        public event Action<CapturedFrame> PhotoTaken;
        public event Action<InferenceResult> ResultReceived;
        // Set by the in-room UI: a quick pinch (on a surface point, or null) and a spoken name. True when handled.
        public Func<Vector3?, bool> RoomPinch;
        // A pinch starting along this ray is not for the room (it just missed a button of the head-up display, or
        // only closes its dropdown): true keeps it from selecting or listening.
        public Func<Ray, bool> RoomPinchBlocked;
        public Func<string, Vector3?, bool> RoomVoice;
        // Drawing by moving a held pinch (Box, Area): whether the mode draws, each point, the end; and whether
        // holding the pinch may start voice right now (not while an area is half drawn).
        public Func<bool> RoomDrawing, RoomVoiceBlocked;
        public Action<Vector3> RoomDrag;
        public Action RoomDragEnd;
        public event Action<FrameCaptureSource> CountdownStarted;
        public event Action<int, int> CountdownTick;       // count, from
        public event Action<bool> CountdownEnded;          // true when cancelled
        // Answers come from the bundled chair example, not the server (the status tag shows MOCK).
        public bool MockAnswers => client != null && client.transport == InferenceTransport.BundledExample;
        public bool CountingDown => countingDown;
        public bool CameraStarting => quest.Initializing;
        public bool CameraReady => quest.ReadyToCapture;
        public bool CaptureFailed => captureFailed;
        public bool ReviewOpen => reviewWindow != null && reviewWindow.activeSelf;
        public bool CanShoot => !busy && quest.ReadyToCapture;
        public bool CanUndoSelection => !busy && selection.CanUndo;
        public int PanelCount => panelCount;
        public void Shoot() => BeginCapture(Application.isEditor ? editorSource : quest);
        public void ClearPanels() => ClearPanelsRequested?.Invoke();

        // Back to an earlier answer (a chat being continued): its photo and masks, and the object chosen then.
        bool restoring;
        public void Restore(InferenceResult result, int instanceId)
        {
            if (busy || result == null || result.PredictionFrame == null) return;
            CurrentFrame = result.PredictionFrame;
            restoring = true;
            try { if (!ShowResult(result)) return; }
            finally { restoring = false; }
            if (instanceId > 0) SelectInstanceId(instanceId);
        }
        // Removes one object's card and marks (the Remove button on its card).
        public void RemoveObject(InstanceSelectionContext selection) { if (selection != null) SelectionUndone?.Invoke(selection); }

        void Awake()
        {
            sessionId = Guid.NewGuid().ToString("N");
            recorded = GetComponent<RecordedFrameSource>();
            editorSource = Application.isEditor && QuestSimulation.Enabled
                ? gameObject.AddComponent<SimulatedFrameSource>() : (FrameCaptureSource)recorded;
            quest = GetComponent<QuestFrameSource>();
            client = GetComponent<SegmentationClient>();
            voice = GetComponent<QuestVoiceInput>();
            if (voice == null) voice = gameObject.AddComponent<QuestVoiceInput>();
            if (Application.isEditor && QuestSimulation.BundledAnswers) client.transport = InferenceTransport.BundledExample;
            font = UiStyle.BodyFont;
            BuildCanvas();
            // The in-room UI: status tag, hint line, viewfinder and app menu (on the Quest and in simulation).
            if (canvas.renderMode == RenderMode.WorldSpace) gameObject.AddComponent<QuestUi>();
            Summon = gameObject.AddComponent<PanelSummon>();
            // With the in-room UI the gesture opens the menu; only the old window comes to the user itself.
            Summon.Summoned += () => { if (!InRoomUi) RecenterPanel(); };
            quest.StartupChanged += RefreshStartup;
            voice.Changed += RefreshVoice;
            voice.Transcribed += ApplyVoicePrompt;
        }

        IEnumerator Start()
        {
            // Let the existing MRTK rig initialize before placing its world-space UI.
            yield return null;
            RecenterPanel();
            // Loading a fixture is only a capture: never submit before the user reviews it.
            if (loadExampleOnStart && Application.isEditor) yield return RunCapture(recorded);
        }

        void BuildCanvas()
        {
            var root = new GameObject("Capture Canvas", typeof(RectTransform), typeof(Canvas), typeof(CanvasScaler));
            root.transform.SetParent(transform, false);
            canvas = root.GetComponent<Canvas>();
            bool world = !Application.isEditor || worldSpaceInEditor || QuestSimulation.Enabled;
            canvas.renderMode = world ? RenderMode.WorldSpace : RenderMode.ScreenSpaceOverlay;
            var canvasRect = (RectTransform)root.transform;
            canvasRect.sizeDelta = new Vector2(1280, 800);
            if (world)
            {
                canvasRect.localScale = Vector3.one * 0.001f;
                root.AddComponent<TrackedDeviceGraphicRaycaster>();
                // Simulated Quest in the editor: a trackpad or mouse click also presses buttons, as a pinch would.
                if (Application.isEditor && QuestSimulation.Enabled)
                {
                    root.AddComponent<GraphicRaycaster>();
                    canvas.worldCamera = Camera.main;
                }
            }
            else
            {
                root.AddComponent<GraphicRaycaster>();
                var scaler = root.GetComponent<CanvasScaler>();
                scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
                scaler.referenceResolution = new Vector2(1280, 800);
                scaler.matchWidthOrHeight = 0.5f;
            }
            if (EventSystem.current == null)
            {
                ownedEventSystem = new GameObject("UI EventSystem", typeof(EventSystem), typeof(XRUIInputModule));
                ownedEventSystem.transform.SetParent(transform, false);
            }

            var reviewRect = Rect("Capture review window", canvasRect, 0, 0, 1, 1);
            reviewWindow = reviewRect.gameObject;
            var background = Rect("Background", reviewRect, 0, 0, 1, 1);
            background.gameObject.AddComponent<Image>().color = UiStyle.Surface;
            var titleBar = Rect("Move window handle", reviewRect, .02f, .925f, .74f, .065f);
            titleBar.gameObject.AddComponent<Image>().color = UiStyle.SurfaceRaised;
            titleBar.gameObject.AddComponent<WindowDragHandle>().Target = canvasRect;
            Label("Title", titleBar, .02f, .42f, .96f, .54f,
                "Capture / Segmentation    |    Hold pinch or trigger to move", 19).font = UiStyle.TitleFont;
            Label("Move instructions", titleBar, .02f, .02f, .96f, .36f,
                "Drag to reposition; push / pull for distance. Controller: thumbstick up / down while holding.", 15);
            MakeButton("Recenter", reviewRect, .78f, .935f, .12f, .05f, RecenterPanel);
            closeButton = MakeButton("X", reviewRect, .92f, .935f, .05f, .05f, CloseReview);
            var inputGroup = Rect("Segmentation technique group", reviewRect, .02f, .805f, .57f, .11f).gameObject.AddComponent<Image>();
            inputGroup.color = UiStyle.SurfaceRaised;
            inputGroup.raycastTarget = false;
            Label("Prompt label", reviewRect, 0.03f, 0.875f, 0.6f, 0.035f, "Segmentation input", 20);
            prompt = MakeInput(reviewRect);
            voiceButton = MakeButton("Voice", reviewRect, .40f, .74f, .11f, .055f, ToggleVoice);
            promptModeButtons.Add(SegmentationPromptMode.Text, MakeButton("Text", reviewRect, .03f, .815f, .12f, .055f, () => SetPromptMode(SegmentationPromptMode.Text)));
            promptModeButtons.Add(SegmentationPromptMode.Box, MakeButton("Box", reviewRect, .17f, .815f, .12f, .055f, () => SetPromptMode(SegmentationPromptMode.Box)));
            promptModeButtons.Add(SegmentationPromptMode.Area, MakeButton("Area", reviewRect, .45f, .815f, .12f, .055f, () => SetPromptMode(SegmentationPromptMode.Area)));
            promptModeButtons.Add(SegmentationPromptMode.Point, MakeButton("Point", reviewRect, .31f, .815f, .12f, .055f, () => SetPromptMode(SegmentationPromptMode.Point)));
            reshootButton = MakeButton("Retake shot", reviewRect, .03f, .07f, .17f, .06f, Reshoot);
            sendButton = MakeButton("Send to segmentation", reviewRect, .69f, .815f, .28f, .055f, BeginRequest);
            promptHelp = Label("Prompt instructions", reviewRect, .53f, .74f, .44f, .055f, "Describe the object to segment.", 19);
            status = Label("Status", reviewRect, 0.03f, 0.68f, 0.94f, 0.055f,
                "Ready. Capture one frame to begin.", 21);
            Label("Capture caption", reviewRect, 0.03f, 0.625f, 0.28f, 0.035f, "Captured image", 22);
            resultCaption = Label("Result caption", reviewRect, 0.33f, 0.625f, 0.42f, 0.045f,
                "Annotated result", 22);
            listCaption = Label("List caption", reviewRect, 0.78f, 0.625f, 0.19f, 0.045f,
                "Detected instances", 22).gameObject;
            preview = ImageViewport("Capture", reviewRect, 0.03f, 0.15f, 0.28f, 0.46f);
            preview.raycastTarget = true;
            preview.gameObject.AddComponent<AnnotatedImagePicker>().OnImagePoint = PickPromptPoint;
            strokePicker = preview.gameObject.AddComponent<ImageStrokePicker>();
            strokePicker.CanDraw = () => !busy && CurrentFrame != null && CurrentResult == null && (promptMode == SegmentationPromptMode.Box || promptMode == SegmentationPromptMode.Area);
            strokePicker.Started = BeginBoxStroke;
            strokePicker.Moved = MoveBoxStroke;
            strokePicker.Ended = EndBoxStroke;
            areaOverlay = Rect("Drawn area", preview.transform, 0, 0, 1, 1).gameObject.AddComponent<RawImage>();
            areaOverlay.raycastTarget = false; areaOverlay.enabled = false;
            depthOverlay = Rect("Captured depth", preview.transform, 0, 0, 1, 1).gameObject.AddComponent<RawImage>();
            depthOverlay.raycastTarget = false;
            depthButton = MakeButton("Depth", reviewRect, .22f, .622f, .09f, .045f, ToggleDepth);
            RefreshDepthOverlay();
            // Add the CanvasRenderer first: it is not always added for this graphic, and the UI then throws every frame.
            var trail = Rect("Box drawing trail", preview.transform, 0, 0, 1, 1).gameObject;
            if (trail.GetComponent<CanvasRenderer>() == null) trail.AddComponent<CanvasRenderer>();
            strokePreview = trail.AddComponent<StrokePreviewGraphic>();
            strokePreview.color = UiStyle.Select;
            strokePreview.raycastTarget = false;
            promptRegion = MakeSelectionBounds(preview.transform);
            promptPoint = Rect("Prompt point", preview.transform, .5f, .5f, 0, 0);
            promptPoint.sizeDelta = new Vector2(18, 18);
            var pointImage = promptPoint.gameObject.AddComponent<Image>();
            pointImage.color = UiStyle.Select; pointImage.raycastTarget = false;
            promptPoint.gameObject.SetActive(false);
            annotation = ImageViewport("Annotation", reviewRect, 0.33f, 0.27f, 0.42f, 0.34f);
            annotation.raycastTarget = true;
            annotation.gameObject.AddComponent<AnnotatedImagePicker>().OnImagePoint = SelectImagePoint;
            selectionOverlay = Rect("Selected object mask", annotation.transform, 0, 0, 1, 1).gameObject.AddComponent<RawImage>();
            selectionOverlay.raycastTarget = false;
            selectionOverlay.enabled = false;
            selectionBounds = MakeSelectionBounds(annotation.transform);
            MakeDetectionScroll(reviewRect);
            MakeSelectionPanel(reviewRect);
            previewViewport = (RectTransform)preview.transform.parent;
            annotationViewport = annotation.transform.parent.gameObject;
            sourceInfo = Label("Capture information", reviewRect, 0.23f, 0.1f, 0.74f, 0.045f,
                "Example mode uses the supplied chair image and cached predictions. Live inference is not connected.", 19);
            sourceInfo.fontSizeMin = 13;
            MakeCaptureStrip(reviewRect);
            prompt.onValueChanged.AddListener(_ => UpdateButtons());
            BuildLauncher(canvasRect);
            SetPromptMode(SegmentationPromptMode.Text);
            ShowReviewLayout();
            ShowLauncher();
            UpdateButtons();
        }

        void BuildLauncher(Transform parent)
        {
            var panel = Rect("Floating capture controls", parent, .36f, .30f, .28f, .18f);
            launcher = panel.gameObject;
            // The normal launcher is just Shoot; extra controls appear only when needed.
            launchButton = MakeButton("Shoot", panel, 0, 0, 1, 1,
                Shoot);
            shootLabel = launchButton.GetComponentInChildren<TMP_Text>();
            shootLabel.enableAutoSizing = false; // the countdown sets its own size
            shootLabel.font = UiStyle.TitleFont;
            launcherStatus = Label("Camera startup and capture status", panel, -.65f, 1.15f, 2.3f, 2.2f, quest.StartupStatus, 19);
            reopenButton = MakeButton("View capture", panel, 0, -.8f, 1, .6f, OpenReview);
            retrySetupButton = MakeButton("Retry setup", panel, -.45f, -1.6f, .9f, .6f, quest.RetryStartup);
            exampleButton = MakeButton("Use example", panel, .55f, -1.6f, .9f, .6f, () => BeginCapture(recorded));
            cancelCountdownButton = MakeButton("Cancel", panel, 0, -.8f, 1, .6f, CancelCountdown);
            clearPanelsButton = MakeButton("Clear panels", panel, 0, -1.6f, 1, .6f, () => ClearPanelsRequested?.Invoke());
            cardsButton = MakeButton("Cards: on", panel, 0, -1.6f, 1, .6f, ToggleCards);
        }

        // For other components' controls beside Shoot (e.g. scene recording). Coordinates are in units of the
        // Shoot button, like the launcher's own; null until the canvas is built.
        public Button AddLauncherButton(string caption, float x, float y, float width, float height, Action action) =>
            launcher == null ? null : MakeButton(caption, launcher.transform, x, y, width, height, action);

        public void ToggleCards()
        {
            ShowCards = !ShowCards;
            ShowCardsChanged?.Invoke(ShowCards);
            UpdateButtons();
        }

        // Called by positioning whenever a property panel is added or removed.
        public void SetPanelCount(int count)
        {
            panelCount = count;
            if (clearPanelsButton != null) UpdateButtons();
        }

        public void CancelCountdown()
        {
            if (!countingDown) return;
            StopAllCoroutines();
            countingDown = false;
            launcher.SetActive(!InRoomUi);
            CountdownEnded?.Invoke(true);
            SetBusy(false);
            launcherStatus.text = quest.StartupStatus;
        }

        void RefreshStartup()
        {
            if (quest.ReadyToCapture && !quest.Initializing) captureFailed = false;
            if (!busy) launcherStatus.text = quest.StartupStatus;
            SetLauncherSize();
            UpdateButtons();
        }

        void ShowLauncher()
        {
            reviewWindow.SetActive(false);
            launcher.SetActive(!InRoomUi);
            SetLauncherSize();
        }

        void SetLauncherSize()
        {
            var rect = (RectTransform)launcher.transform;
            rect.anchorMin = new Vector2(.36f, .30f);
            rect.anchorMax = new Vector2(.64f, .48f);
            rect.offsetMin = rect.offsetMax = Vector2.zero;
        }

        public void OpenReview()
        {
            if (CurrentFrame == null || busy) return;
            if (InRoomUi) RecenterPanel();
            reviewWindow.SetActive(true);
            launcher.SetActive(false);
        }

        public void CloseReview()
        {
            voice.Cancel();
            // Closing a pending request cancels it; the reviewed frame stays available.
            if (busy) status.text = "Request cancelled. Review your image or send again.";
            StopAllCoroutines();
            client.Cancel();
            quest.CancelCapture();
            busy = false;
            countingDown = false;
            ShowLauncher();
            launcherStatus.text = quest.ReadyToCapture
                ? "Point at Shoot, then pinch or press trigger. View capture reopens your image."
                : quest.StartupStatus;
            UpdateButtons();
        }

        SegmentationPrompt BuildSegmentationPrompt() => promptMode == SegmentationPromptMode.Text
            ? SegmentationPrompt.FromText(prompt.text) : spatialPrompt;

        void ResetSpatialPrompt()
        {
            spatialPrompt = null;
            strokePicker.Cancel();
            boxStroke.Cancel();
            areaStroke.Cancel();
            ClearAreaPreview();
            strokePreview.Clear();
            promptRegion.gameObject.SetActive(false);
            promptPoint.gameObject.SetActive(false);
            if (promptHelp != null) promptHelp.text = promptMode == SegmentationPromptMode.Text
                ? "Describe the object to segment." : (promptMode == SegmentationPromptMode.Box || promptMode == SegmentationPromptMode.Area)
                ? DrawingInstructions : "Choose one foreground point on the captured image.";
        }

        void SetPromptMode(SegmentationPromptMode mode)
        {
            if (busy) return;
            if (voice.Active) voice.Cancel();
            if (CurrentResult != null)
            {
                ClearResult();
                status.text = "Review the captured image. Choose your input, then send again.";
            }
            promptMode = mode;
            ResetSpatialPrompt();
            prompt.gameObject.SetActive(mode == SegmentationPromptMode.Text);
            voiceButton.gameObject.SetActive(mode == SegmentationPromptMode.Text);
            var helpRect = (RectTransform)promptHelp.transform;
            helpRect.anchorMin = new Vector2(mode == SegmentationPromptMode.Text ? .53f : .03f, .74f);
            helpRect.anchorMax = new Vector2(.97f, .795f);
            helpRect.offsetMin = helpRect.offsetMax = Vector2.zero;
            promptHelp.text = mode == SegmentationPromptMode.Text ? "Describe the object to segment."
                : (mode == SegmentationPromptMode.Box || mode == SegmentationPromptMode.Area) ? DrawingInstructions
                : "Choose one foreground point on the captured image.";
            foreach (var pair in promptModeButtons)
                pair.Value.GetComponent<Image>().color = pair.Key == mode
                    ? UiStyle.ButtonActive : UiStyle.Button;
            if (launchButton != null) UpdateButtons();
        }

        void ToggleVoice()
        {
            if (voice.Active)
            {
                if (voice.Listening) voice.StopListening();
                else voice.Cancel();
                return;
            }
            if (busy || CurrentFrame == null || promptMode != SegmentationPromptMode.Text) return;
            voice.Begin();
        }

        void RefreshVoice()
        {
            if (promptHelp != null && promptMode == SegmentationPromptMode.Text)
                promptHelp.text = voice.Status;
            if (voiceButton != null) UpdateButtons();
        }

        void ApplyVoicePrompt(string text)
        {
            if (!isActiveAndEnabled || CurrentFrame == null || promptMode != SegmentationPromptMode.Text || !reviewWindow.activeSelf) return;
            if (CurrentResult != null) ClearResult();
            prompt.text = text.Length > prompt.characterLimit ? text.Substring(0, prompt.characterLimit) : text;
            promptHelp.text = text.Length > prompt.characterLimit
                ? "Voice prompt shortened to 120 characters. Review or edit before sending."
                : "Voice prompt ready. Review or edit before sending.";
            UpdateButtons();
        }

        // Called by positioning once the capture's depth is read. The texture stays owned by positioning.
        public void SetDepthOverlay(string captureId, Texture2D overlay)
        {
            if (CurrentFrame == null || CurrentFrame.Metadata.capture_id != captureId) return;
            depthOverlay.texture = overlay;
            RefreshDepthOverlay();
        }

        void ToggleDepth()
        {
            showDepth = !showDepth;
            RefreshDepthOverlay();
        }

        void RefreshDepthOverlay()
        {
            bool available = depthOverlay.texture != null;
            depthOverlay.enabled = available && showDepth;
            depthButton.gameObject.SetActive(available);
            // Highlight while shown, like the prompt mode buttons; works with any label component.
            depthButton.GetComponent<Image>().color = depthOverlay.enabled ? UiStyle.ButtonActive : UiStyle.Button;
        }

        void PickPromptPoint(double u, double v)
        {
            if (busy || CurrentFrame == null || CurrentResult != null || promptMode != SegmentationPromptMode.Point) return;
            int width = CurrentFrame.Metadata.image_width, height = CurrentFrame.Metadata.image_height;
            var pixel = SegmentationPrompt.ImagePixel(u, v, width, height);
            spatialPrompt = new SegmentationPrompt { kind = "point", point_px = pixel };
            MarkPromptPoint(pixel, width, height);
            promptHelp.text = "Point selected. Choose another point to move it, or Send to segmentation.";
            UpdateButtons();
        }

        void BeginBoxStroke(double u, double v)
        {
            spatialPrompt = null;
            promptPoint.gameObject.SetActive(false);
            strokePreview.Clear();
            ClearAreaPreview();
            if (promptMode == SegmentationPromptMode.Area) areaStroke.Begin(u, v, CurrentFrame.Metadata.image_width, CurrentFrame.Metadata.image_height);
            boxStroke.Begin(u, v, CurrentFrame.Metadata.image_width, CurrentFrame.Metadata.image_height);
            MoveBoxStroke(u, v);
            promptHelp.text = promptMode == SegmentationPromptMode.Area ? "Trace the outline. Release pinch or trigger to close the area automatically." : "Drawing... release pinch or trigger to finish the box. The stroke can stay open.";
            UpdateButtons();
        }

        void MoveBoxStroke(double u, double v)
        {
            if (!boxStroke.Active) return;
            boxStroke.Add(u, v);
            if (promptMode == SegmentationPromptMode.Area) areaStroke.Add(u, v);
            strokePreview.Add(u, v);
            if (promptMode == SegmentationPromptMode.Box) ShowPromptBox(boxStroke.Bounds);
        }

        void EndBoxStroke(bool cancelled)
        {
            if (cancelled) { boxStroke.Cancel(); areaStroke.Cancel(); }
            if (promptMode == SegmentationPromptMode.Area)
            {
                boxStroke.Cancel();
                spatialPrompt = cancelled ? null : areaStroke.Complete();
            }
            else spatialPrompt = cancelled ? null : boxStroke.Complete();
            if (spatialPrompt == null)
            {
                strokePreview.Clear();
                promptRegion.gameObject.SetActive(false);
                promptHelp.text = DrawingInstructions;
            }
            else
            {
                if (promptMode == SegmentationPromptMode.Area)
                {
                    ShowAreaPreview(spatialPrompt);
                    promptHelp.text = "Filled area ready (not a box). Send to segmentation, or draw again to replace it.";
                }
                else
                {
                    ShowPromptBox(spatialPrompt);
                    promptHelp.text = "Box ready. Send to segmentation, or hold pinch or trigger and draw again to replace it.";
                }
            }
            UpdateButtons();
        }

        void ClearAreaPreview()
        {
            areaOverlay.enabled = false;
            areaOverlay.texture = null;
            if (areaTexture != null) Destroy(areaTexture);
            areaTexture = null;
        }

        void ShowAreaPreview(SegmentationPrompt input)
        {
            int width = CurrentFrame.Metadata.image_width, height = CurrentFrame.Metadata.image_height;
            var mask = AreaStrokeModel.Rasterize(input, width, height);
            var colors = new Color32[mask.Length];
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                    colors[(height - 1 - y) * width + x] = new Color32(40, 220, 130, mask[y * width + x] == 0 ? (byte)0 : (byte)100);
            areaTexture = new Texture2D(width, height, TextureFormat.RGBA32, false);
            areaTexture.SetPixels32(colors); areaTexture.Apply(false, true);
            areaOverlay.texture = areaTexture; areaOverlay.enabled = true;
        }

        void ShowPromptBox(SegmentationPrompt input)
        {
            if (input == null) return;
            int width = CurrentFrame.Metadata.image_width, height = CurrentFrame.Metadata.image_height;
            var box = input.box_xywh;
            promptRegion.anchorMin = new Vector2((float)box[0] / width, 1f - (float)(box[1] + box[3]) / height);
            promptRegion.anchorMax = new Vector2((float)(box[0] + box[2]) / width, 1f - (float)box[1] / height);
            promptRegion.offsetMin = promptRegion.offsetMax = Vector2.zero;
            promptRegion.gameObject.SetActive(true);
        }

        void MarkPromptPoint(int[] pixel, int width, int height)
        {
            var anchor = new Vector2((pixel[0] + .5f) / width, 1f - (pixel[1] + .5f) / height);
            promptPoint.anchorMin = promptPoint.anchorMax = anchor;
            promptPoint.anchoredPosition = Vector2.zero;
            promptPoint.gameObject.SetActive(true);
        }

        public void RecenterPanel()
        {
            if (canvas == null || canvas.renderMode != RenderMode.WorldSpace) return;
            var camera = Camera.main;
            if (camera == null) return;
            canvas.worldCamera = camera;
            // Upright and level with the eyes, in the direction the user faces, even when they look up or down.
            var forward = Vector3.ProjectOnPlane(camera.transform.forward, Vector3.up);
            if (forward.sqrMagnitude < 1e-4f) forward = Vector3.ProjectOnPlane(camera.transform.up, Vector3.up);
            forward.Normalize();
            var position = camera.transform.position + forward * Mathf.Max(panelDistance, UiStyle.NearestUiDistance);
            position.y -= .1f; // slightly below the eyes is the most comfortable place to read
            canvas.transform.SetPositionAndRotation(position, Quaternion.LookRotation(forward, Vector3.up));
        }

        void BeginCapture(FrameCaptureSource source)
        {
            if (voice.Active) voice.Cancel();
            if (!busy) StartCoroutine(RunCapture(source));
        }

        // Public entry point for the Capture button and a future dedicated gesture binding.
        public void CaptureQuestFrame() { BeginCapture(quest); }

        public void Reshoot()
        {
            if (!busy && lastCaptureSource != null) BeginCapture(lastCaptureSource);
        }

        // Pinch and voice: one Quest photo without the countdown, a prompt made from that photo,
        // and one instance selected straight away, so positioning measures it: the one whose mask holds
        // preferPixel (x, y from the top left) if there is one, else the highest score. The others
        // stay in the capture's instance list, and others gets how many there are. promptFor
        // returns null when the photo cannot be prompted; failed gets a message for the user.
        // decide, if given, gets every answer with something found (and the id under preferPixel, or 0) and marks
        // what it wants itself, instead of the best one being selected here.
        public bool CaptureAndSegment(Func<CapturedFrame, SegmentationPrompt> promptFor, Action<string> failed,
            Func<int[]> preferPixel = null, Action<int> others = null, Action<InferenceResult, int> choose = null)
        {
            if (Application.isEditor && QuestSimulation.Enabled)
                Debug.Log($"Quest simulation: pinch on an object (busy {busy}, camera ready {quest.ReadyToCapture})");
            if (busy || !quest.ReadyToCapture) return false;
            if (voice.Active) voice.Cancel();
            StartCoroutine(RunCaptureAndSegment(promptFor, failed, preferPixel, others, choose));
            return true;
        }

        IEnumerator RunCaptureAndSegment(Func<CapturedFrame, SegmentationPrompt> promptFor, Action<string> failed,
            Func<int[]> preferPixel, Action<int> others, Action<InferenceResult, int> choose)
        {
            SetBusy(true);
            CapturedFrame captured = null;
            Texture2D decoded = null;
            string error = null;
            status.text = "Capturing one Quest RGB frame...";
            // In the editor the simulated camera photographs the simulated room.
            var source = Application.isEditor ? editorSource : quest;
            yield return Advance(source.Capture(sessionId, frame =>
            {
                error = TryDecodeImage(frame.Jpeg, frame.Metadata.image_width, frame.Metadata.image_height, out decoded);
                if (error == null) captured = frame;
            }, message => error = message), message => error = message);
            if (captured == null) { SetBusy(false); failed(error ?? "No photo was taken."); yield break; }
            lastCaptureSource = source;
            CurrentFrame = captured;
            depthOverlay.texture = null;
            RefreshDepthOverlay();
            ClearResult();
            AddToHistory(captured, decoded);
            ReplaceTexture(preview, ref previewTexture, decoded);
            ResetSpatialPrompt();
            var input = promptFor(captured);
            if (input == null || !input.IsValid(captured.Metadata.image_width, captured.Metadata.image_height))
            { SetBusy(false); failed("That spot is outside the photo. Face the object and try again."); yield break; }
            status.text = "Sending the photo and " + input.Describe() + " to the server...";
            InferenceResult received = null;
            yield return client.Infer(captured, input, result =>
            {
                if (!ShowResult(result)) return;
                received = result;
                var entry = history.Find(candidate => ReferenceEquals(candidate.Frame, captured));
                if (entry != null) entry.Result = result;
            }, message => error = message);
            SetBusy(false);
            if (received == null)
            {
                // The window's status keeps the details; the user gets what to do about it.
                Debug.LogWarning("SpatialLive pinch request failed: " + error);
                failed(error != null && error.Contains("(HTTP 0)")
                    ? "Can't reach the server. Check the connection and try again."
                    : "The server could not answer. Try again.");
                yield break;
            }
            var instances = received.Response.instances;
            if (instances.Length == 0)
            {
                status.text = "The server found nothing for " + input.Describe() + ".";
                failed(input.kind == "text" ? $"No {input.text} found. Try another name." : "Nothing found there. Try another spot.");
                yield break;
            }
            status.text = $"Received {instances.Length} detections for '{received.Response.prompt}'.";
            // instance_id 1 is the highest score.
            int id = instances[0].instance_id;
            foreach (var instance in instances) id = Math.Min(id, instance.instance_id);
            var pixel = preferPixel?.Invoke();
            int under = pixel == null ? 0 : selection.IdAtPixel(pixel[0], pixel[1]);
            if (choose != null) { choose(received, under); yield break; }
            SelectInstanceId(under > 0 ? under : id);
            others?.Invoke(instances.Length - 1);
        }

        // Runs a frame source's capture, turning an exception into an error message so the
        // capture UI never stays busy.
        static IEnumerator Advance(IEnumerator capture, Action<string> onError)
        {
            try
            {
                while (true)
                {
                    bool more = false;
                    object wait = null;
                    string error = null;
                    try { more = capture.MoveNext(); if (more) wait = capture.Current; }
                    catch (Exception exception)
                    {
                        Debug.LogException(exception);
                        error = "Capture failed: " + exception.GetType().Name + ": " + exception.Message;
                    }
                    if (error != null) { onError(error); yield break; }
                    if (!more) yield break;
                    yield return wait;
                }
            }
            finally { (capture as IDisposable)?.Dispose(); }
        }

        IEnumerator RunCapture(FrameCaptureSource source)
        {
            captureFailed = false;
            ShowLauncher();
            SetBusy(true);
            lastCaptureSource = source;
            countingDown = true;
            UpdateButtons();
            bool viewfinder = CountdownStarted != null;
            CountdownStarted?.Invoke(source);
            if (viewfinder) launcher.SetActive(false);
            for (int count = 3; count >= 1; count--)
            {
                shootLabel.fontSize = 72;
                shootLabel.text = count.ToString();
                CountdownTick?.Invoke(count, 3);
                yield return new WaitForSecondsRealtime(1);
            }
            countingDown = false;
            if (viewfinder) launcher.SetActive(!InRoomUi);
            CountdownEnded?.Invoke(false);
            CurrentFrame = null;
            historyIndex = -1;
            RefreshCaptureStrip();
            UpdateButtons();
            depthOverlay.texture = null;
            RefreshDepthOverlay();
            ClearResult();
            ReplaceTexture(preview, ref previewTexture, null);
            status.text = source == recorded ? "Loading recorded example..."
                : source is SimulatedFrameSource ? "Photographing the simulated room..." : "Capturing one Quest RGB frame...";
            sourceInfo.text = "Waiting for capture information.";
            launcherStatus.text = status.text;
            ResetSpatialPrompt();
            var capture = source.Capture(sessionId, frame =>
            {
                string error = TryDecodeImage(frame.Jpeg, frame.Metadata.image_width, frame.Metadata.image_height,
                    out var decoded);
                if (error != null) { ShowCaptureError(error); return; }
                CurrentFrame = frame;
                AddToHistory(frame, decoded);
                ReplaceTexture(preview, ref previewTexture, decoded);
                sourceInfo.text = client.transport == InferenceTransport.BundledExample
                    ? "Choose Text, Box, Point or Area, then Send to segmentation. Mock mode returns the fixed chair example."
                    : "Choose your segmentation input, then send the reviewed image.";
                reviewWindow.SetActive(!InRoomUi);
                launcher.SetActive(false);
                PhotoTaken?.Invoke(frame);
                status.text = client.transport == InferenceTransport.BundledExample
                    ? "Review this frame. Choose Retake or Send to segmentation (mock mode: no upload, fixed chair result)."
                    : "Review this frame. Choose Retake or Send to segmentation.";
            }, ShowCaptureError);
            try { yield return Advance(capture, ShowCaptureError); }
            finally { SetBusy(false); }
        }

        void ShowCaptureError(string message)
        {
            captureFailed = true;
            SetLauncherSize();
            ShowError(message);
            sourceInfo.text = "No image captured. " + message;
        }

        void BeginRequest()
        {
            if (!busy) StartCoroutine(RunRequest());
        }

        IEnumerator RunRequest()
        {
            var input = BuildSegmentationPrompt();
            if (CurrentFrame == null || input == null || !input.IsValid(CurrentFrame.Metadata.image_width, CurrentFrame.Metadata.image_height))
            { ShowError("Complete the selected Text, Box or Point prompt first."); yield break; }
            SetBusy(true);
            ClearResult();
            var frame = CurrentFrame;
            string submittedPrompt = input.Describe();
            status.text = client.transport == InferenceTransport.BundledExample
                ? "Simulating the server request... No image is uploaded; the fixed chair example will be shown."
                : "Sending the reviewed frame and prompt to the server...";
            yield return client.Infer(frame, input, result =>
            {
                if (!ShowResult(result)) return;
                // A capture keeps its latest result, so the history can show it again.
                var entry = history.Find(candidate => ReferenceEquals(candidate.Frame, frame));
                if (entry != null) entry.Result = result;
                var response = result.Response;
                if (result.IsMock)
                {
                    bool matches = input.kind == "text" && frame.Metadata.source == "chair_example" && submittedPrompt == response.prompt;
                    status.text = matches
                        ? $"MOCK / cached chair example: {response.instances.Length} detections. No server request sent."
                        : $"MOCK / fixed chair example for UI testing. These predictions do not describe your captured frame or submitted prompt '{submittedPrompt}'.";
                }
                else status.text = response.instances.Length == 0 ? "The server returned no detections. Try another frame or prompt."
                    : $"Received {response.instances.Length} detections for '{response.prompt}'.";
            }, ShowError);
            SetBusy(false);
        }

        bool ShowResult(InferenceResult result)
        {
            var response = result.Response;
            byte[] bytes;
            try { bytes = Convert.FromBase64String(response.annotated_jpg_b64); }
            catch (FormatException) { ShowError("The server's annotated image contains invalid base64."); return false; }
            string error = TryDecodeImage(bytes, response.image_width, response.image_height, out var decoded);
            if (error != null) { ShowError(error); return false; }
            CurrentResult = result;
            if (!restoring) ResultReceived?.Invoke(result);
            ShowResultsLayout();
            ReplaceTexture(annotation, ref annotationTexture, decoded);
            resultCaption.text = result.IsMock ? "Annotated result / CHAIR EXAMPLE" : "Annotated result / " + response.prompt;
            selection.SetResult(result);
            LoadSelectionMask(response);
            PopulateDetectionRows(response);
            RefreshSelectionView();
            return true;
        }

        void MakeCaptureStrip(Transform parent)
        {
            previousCaptureButton = MakeButton("<", parent, .23f, .015f, .05f, .08f,
                () => ShowCapture(historyIndex < 0 ? history.Count - 1 : historyIndex - 1));
            nextCaptureButton = MakeButton(">", parent, .84f, .015f, .05f, .08f, () => ShowCapture(historyIndex + 1));
            captureCounter = Label("Capture counter", parent, .90f, .015f, .07f, .08f, "", 18);
            var viewport = Rect("Captures viewport", parent, .29f, .015f, .54f, .08f);
            viewport.gameObject.AddComponent<Image>().color = UiStyle.SurfaceRaised;
            viewport.gameObject.AddComponent<RectMask2D>();
            captureScroll = viewport.gameObject.AddComponent<ScrollRect>();
            captureScroll.vertical = false;
            captureScroll.movementType = ScrollRect.MovementType.Clamped;
            captureScroll.viewport = viewport;
            captureThumbs = Rect("Capture thumbnails", viewport, 0, 0, 0, 1);
            captureThumbs.pivot = new Vector2(0, 0.5f);
            captureScroll.content = captureThumbs;
        }

        // Keeps the JPEG and a small thumbnail; the full image is decoded again when shown.
        void AddToHistory(CapturedFrame frame, Texture2D decoded)
        {
            const float width = 76, gap = 6;
            var thumbnail = new RenderTexture(Mathf.Max(1, ThumbnailHeight * decoded.width / decoded.height), ThumbnailHeight, 0);
            Graphics.Blit(decoded, thumbnail);
            history.Add(new CaptureEntry { Frame = frame, Thumbnail = thumbnail });
            int index = history.Count - 1;
            historyIndex = index;
            var rect = Rect($"Capture {index + 1}", captureThumbs, 0, 0, 0, 1);
            rect.offsetMin = new Vector2(gap + index * (width + gap), 4);
            rect.offsetMax = new Vector2(gap + index * (width + gap) + width, -4);
            var border = rect.gameObject.AddComponent<Image>();
            var button = rect.gameObject.AddComponent<Button>();
            button.targetGraphic = border;
            button.onClick.AddListener(() => ShowCapture(index));
            var image = Rect("Thumbnail", rect, 0, 0, 1, 1).gameObject.AddComponent<RawImage>();
            ((RectTransform)image.transform).offsetMin = new Vector2(3, 3);
            ((RectTransform)image.transform).offsetMax = new Vector2(-3, -3);
            image.texture = thumbnail;
            image.raycastTarget = false;
            captureButtons.Add(button);
            captureThumbs.sizeDelta = new Vector2(gap + history.Count * (width + gap), 0);
            RefreshCaptureStrip();
        }

        // Shows an earlier capture with its latest result; its panels and depth stay valid.
        void ShowCapture(int index)
        {
            if (busy || index < 0 || index >= history.Count || index == historyIndex) return;
            if (voice.Active) voice.Cancel();
            var entry = history[index];
            var metadata = entry.Frame.Metadata;
            string error = TryDecodeImage(entry.Frame.Jpeg, metadata.image_width, metadata.image_height, out var decoded);
            if (error != null) { ShowError(error); return; }
            historyIndex = index;
            CurrentFrame = entry.Frame;
            depthOverlay.texture = null;
            RefreshDepthOverlay();
            ClearResult();
            ReplaceTexture(preview, ref previewTexture, decoded);
            ResetSpatialPrompt();
            string position = $"Capture {index + 1} of {history.Count}";
            if (entry.Result != null && ShowResult(entry.Result))
                status.text = $"{position}: {entry.Result.Response.instances.Length} detections for '{entry.Result.Response.prompt}'. " +
                    "Select objects, or choose an input and send again.";
            else if (entry.Result == null)
                status.text = $"{position}. Choose your segmentation input, then send.";
            CaptureShown?.Invoke(metadata.capture_id);
            RefreshCaptureStrip();
            UpdateButtons();
        }

        void RefreshCaptureStrip()
        {
            for (int i = 0; i < captureButtons.Count; i++)
                captureButtons[i].GetComponent<Image>().color = i == historyIndex ? UiStyle.ButtonActive : UiStyle.Button;
            captureCounter.text = history.Count == 0 ? "" : historyIndex < 0 ? $"- / {history.Count}" : $"{historyIndex + 1} / {history.Count}";
            if (history.Count > 1 && historyIndex >= 0)
            {
                Canvas.ForceUpdateCanvases();
                captureScroll.horizontalNormalizedPosition = (float)historyIndex / (history.Count - 1);
            }
        }

        static string TryDecodeImage(byte[] bytes, int width, int height, out Texture2D texture)
        {
            texture = new Texture2D(2, 2, TextureFormat.RGB24, false);
            try
            {
                if (texture.LoadImage(bytes) && texture.width == width && texture.height == height) return null;
            }
            catch (Exception) { /* The status message below also covers failed image decoding. */ }
            Destroy(texture); texture = null;
            return "Image cannot be decoded or does not match its reported dimensions.";
        }

        void ClearResult()
        {
            bool hadSelection = selection.Selection != null;
            selection.SetResult(null);
            CurrentResult = null;
            if (annotation != null) ReplaceTexture(annotation, ref annotationTexture, null);
            ClearDetectionRows();
            ClearSelectionOverlay();
            if (selectionSummary != null) selectionSummary.text = "No object selected.";
            if (instanceIdInput != null) instanceIdInput.SetTextWithoutNotify("");
            if (resultCaption != null) resultCaption.text = "Annotated result";
            if (previewViewport != null) ShowReviewLayout();
            if (hadSelection) SelectionChanged?.Invoke(null);
        }

        void ShowReviewLayout()
        {
            // Give the captured image the full preview area until a result is available.
            SetPreviewBounds(0.94f, 0.15f);
            annotationViewport.SetActive(false);
            listViewport.SetActive(false);
            resultCaption.gameObject.SetActive(false);
            listCaption.SetActive(false);
            selectionPanel.SetActive(false);
        }

        void ShowResultsLayout()
        {
            SetPreviewBounds(0.28f, 0.27f);
            annotationViewport.SetActive(true);
            listViewport.SetActive(true);
            resultCaption.gameObject.SetActive(true);
            listCaption.SetActive(true);
            selectionPanel.SetActive(true);
        }

        void SetPreviewBounds(float width, float bottom)
        {
            previewViewport.anchorMin = new Vector2(0.03f, bottom);
            previewViewport.anchorMax = new Vector2(0.03f + width, 0.61f);
            previewViewport.offsetMin = previewViewport.offsetMax = Vector2.zero;
        }

        void ShowError(string message)
        {
            status.text = "Error: " + message;
            launcherStatus.text = status.text;
        }
        void SetBusy(bool value) { busy = value; UpdateButtons(); }
        void UpdateButtons()
        {
            exampleButton.interactable = !busy;
            launchButton.interactable = !busy && quest.ReadyToCapture;
            reopenButton.interactable = !busy && CurrentFrame != null;
            reopenButton.gameObject.SetActive(!InRoomUi && CurrentFrame != null && !countingDown);
            cancelCountdownButton.gameObject.SetActive(countingDown);
            launcherStatus.gameObject.SetActive(captureFailed || (!quest.Initializing && !quest.ReadyToCapture));
            if (!countingDown)
            {
                shootLabel.fontSize = 36;
                shootLabel.text = busy ? "Capturing..." : quest.Initializing ? "Starting camera..." : "Shoot";
            }
            retrySetupButton.gameObject.SetActive(!quest.Initializing && (!quest.ReadyToCapture || captureFailed));
            retrySetupButton.interactable = !busy && !quest.Initializing;
            exampleButton.gameObject.SetActive(captureFailed || (!quest.Initializing && !quest.ReadyToCapture));
            // Sits under View capture, or one row lower when the setup buttons take that row.
            clearPanelsButton.gameObject.SetActive(!InRoomUi && panelCount > 0 && !countingDown);
            clearPanelsButton.GetComponentInChildren<TMP_Text>().text = $"Clear panels ({panelCount})";
            float clearRow = exampleButton.gameObject.activeSelf || retrySetupButton.gameObject.activeSelf ? -2.4f : -1.6f;
            var clearRect = (RectTransform)clearPanelsButton.transform;
            clearRect.anchorMin = new Vector2(-.45f, clearRow);
            clearRect.anchorMax = new Vector2(.45f, clearRow + .6f);
            // Beside Clear panels: cards on or off for the panels already placed and new ones.
            cardsButton.gameObject.SetActive(clearPanelsButton.gameObject.activeSelf);
            cardsButton.GetComponentInChildren<TMP_Text>().text = ShowCards ? "Cards: on" : "Cards: off";
            var cardsRect = (RectTransform)cardsButton.transform;
            cardsRect.anchorMin = new Vector2(.55f, clearRow);
            cardsRect.anchorMax = new Vector2(1.45f, clearRow + .6f);
            closeButton.interactable = true;
            reshootButton.interactable = !busy && lastCaptureSource != null;
            var input = BuildSegmentationPrompt();
            sendButton.interactable = !busy && !voice.Active && !boxStroke.Active && CurrentFrame != null && input != null && input.IsValid(CurrentFrame.Metadata.image_width, CurrentFrame.Metadata.image_height);
            foreach (var pair in promptModeButtons) pair.Value.interactable = !busy && CurrentFrame != null;
            previousCaptureButton.interactable = !busy && history.Count > 0 && historyIndex != 0;
            nextCaptureButton.interactable = !busy && historyIndex >= 0 && historyIndex < history.Count - 1;
            foreach (var button in captureButtons) button.interactable = !busy;
            prompt.interactable = !busy && !voice.Active;
            voiceButton.interactable = !busy && CurrentFrame != null;
            voiceButton.GetComponentInChildren<TMP_Text>().text = voice.Active ? (voice.Listening ? "Stop" : "Cancel") : "Voice";
            bool canSelect = !busy && CurrentResult != null && CurrentResult.Response.instances.Length > 0;
            instanceIdInput.interactable = canSelect;
            selectIdButton.interactable = canSelect && !string.IsNullOrWhiteSpace(instanceIdInput.text);
            undoSelectionButton.interactable = !busy && selection.CanUndo;
            foreach (var button in instanceButtons.Values) button.interactable = canSelect;
        }

        void OnDisable()
        {
            if (voice != null) voice.Cancel();
            StopAllCoroutines();
            if (client != null) client.Cancel();
            if (quest != null) quest.CancelCapture();
            busy = false;
            countingDown = false;
            if (sendButton != null) UpdateButtons();
        }

        void OnDestroy()
        {
            if (areaTexture != null) Destroy(areaTexture);
            if (previewTexture != null) Destroy(previewTexture);
            if (annotationTexture != null) Destroy(annotationTexture);
            if (selectionOverlayTexture != null) Destroy(selectionOverlayTexture);
            foreach (var entry in history) if (entry.Thumbnail != null) { entry.Thumbnail.Release(); Destroy(entry.Thumbnail); }
            if (ownedEventSystem != null) Destroy(ownedEventSystem);
            if (quest != null) quest.StartupChanged -= RefreshStartup;
            if (voice != null) { voice.Changed -= RefreshVoice; voice.Transcribed -= ApplyVoicePrompt; }
        }

        static void ReplaceTexture(RawImage target, ref Texture2D owned, Texture2D replacement)
        {
            if (owned != null) Destroy(owned);
            owned = replacement;
            target.texture = replacement;
            target.enabled = replacement != null;
            if (replacement != null)
                target.GetComponent<AspectRatioFitter>().aspectRatio = (float)replacement.width / replacement.height;
        }

        static RectTransform Rect(string name, Transform parent, float x, float y, float width, float height)
        {
            var rect = (RectTransform)new GameObject(name, typeof(RectTransform)).transform;
            rect.SetParent(parent, false);
            rect.anchorMin = new Vector2(x, y);
            rect.anchorMax = new Vector2(x + width, y + height);
            rect.offsetMin = rect.offsetMax = Vector2.zero;
            return rect;
        }

        TMP_Text Label(string name, Transform parent, float x, float y, float width, float height, string value, int size)
        {
            var text = Rect(name, parent, x, y, width, height).gameObject.AddComponent<TextMeshProUGUI>();
            text.font = font; text.fontSize = size; text.color = UiStyle.Ink;
            text.text = value; text.richText = false; text.raycastTarget = false;
            text.alignment = TextAlignmentOptions.MidlineLeft;
            text.textWrappingMode = TextWrappingModes.Normal;
            // Shrink slightly rather than cut off text that Inter sets wider than the old font.
            text.enableAutoSizing = true; text.fontSizeMax = size; text.fontSizeMin = Mathf.Round(size * .8f);
            text.overflowMode = TextOverflowModes.Truncate;
            return text;
        }

        // TMP needs a masked text viewport; configure it while inactive so OnEnable builds the caret.
        TMP_InputField MakeField(RectTransform rect, Image background, float inset, int size, string placeholder)
        {
            rect.gameObject.SetActive(false);
            var field = rect.gameObject.AddComponent<TMP_InputField>(); field.targetGraphic = background;
            var viewport = Rect("Text area", rect, inset, 0.05f, 1 - 2 * inset, 0.9f);
            viewport.gameObject.AddComponent<RectMask2D>();
            field.textViewport = viewport;
            field.textComponent = Label("Text", viewport, 0, 0, 1, 1, "", size);
            field.textComponent.enableAutoSizing = false;
            field.textComponent.textWrappingMode = TextWrappingModes.NoWrap;
            field.textComponent.overflowMode = TextOverflowModes.Overflow;
            var hint = Label("Placeholder", viewport, 0, 0, 1, 1, placeholder, size);
            hint.color = Color.gray;
            field.placeholder = hint;
            rect.gameObject.SetActive(true);
            return field;
        }

        Button MakeButton(string caption, Transform parent, float x, float y, float width, float height, Action action)
        {
            var rect = Rect(caption, parent, x, y, width, height);
            var image = rect.gameObject.AddComponent<Image>(); image.color = UiStyle.Button;
            var button = rect.gameObject.AddComponent<Button>(); button.targetGraphic = image;
            var colors = button.colors; colors.highlightedColor = new Color(0.7f, 0.9f, 1);
            colors.disabledColor = new Color(0.4f, 0.4f, 0.4f); button.colors = colors;
            Label("Caption", rect, 0.03f, 0, 0.94f, 1, caption, 20).alignment = TextAlignmentOptions.Center;
            button.onClick.AddListener(() =>
            {
                if (Application.isEditor && QuestSimulation.Enabled) Debug.Log("Quest simulation: pressed " + caption);
                action();
            });
            return button;
        }

        TMP_InputField MakeInput(Transform parent)
        {
            var rect = Rect("Object prompt", parent, 0.03f, 0.74f, 0.35f, 0.055f);
            var background = rect.gameObject.AddComponent<Image>(); background.color = UiStyle.SurfaceRaised;
            var field = MakeField(rect, background, 0.03f, 23, "e.g. chair");
            field.characterLimit = 120;
            field.lineType = TMP_InputField.LineType.SingleLine; field.text = "chair";
            return field;
        }

        RawImage ImageViewport(string name, Transform parent, float x, float y, float width, float height)
        {
            var viewport = Rect(name + " viewport", parent, x, y, width, height);
            viewport.gameObject.AddComponent<Image>().color = UiStyle.Surface;
            viewport.gameObject.AddComponent<RectMask2D>();
            var raw = Rect(name + " image", viewport, 0, 0, 1, 1).gameObject.AddComponent<RawImage>();
            raw.raycastTarget = false;
            raw.gameObject.AddComponent<AspectRatioFitter>().aspectMode = AspectRatioFitter.AspectMode.FitInParent;
            raw.enabled = false;
            return raw;
        }

        void MakeDetectionScroll(Transform parent)
        {
            var viewport = Rect("Instances viewport", parent, 0.78f, 0.27f, 0.19f, 0.34f);
            listViewport = viewport.gameObject;
            viewport.gameObject.AddComponent<Image>().color = UiStyle.SurfaceRaised;
            viewport.gameObject.AddComponent<RectMask2D>();
            var scroll = viewport.gameObject.AddComponent<ScrollRect>(); scroll.horizontal = false;
            scroll.movementType = ScrollRect.MovementType.Clamped; scroll.viewport = viewport;
            instanceRows = Rect("Instance rows", viewport, 0, 1, 1, 0);
            instanceRows.pivot = new Vector2(0.5f, 1);
            scroll.content = instanceRows;
            instanceScroll = scroll;
            emptyDetections = Label("Empty result", viewport, .04f, .65f, .92f, .3f, "No detections.", 20);
        }

        void MakeSelectionPanel(Transform parent)
        {
            var panel = Rect("Selection controls", parent, .03f, .15f, .94f, .105f);
            selectionPanel = panel.gameObject;
            Label("ID label", panel, 0, .52f, .1f, .48f, "Instance ID", 19);
            var rect = Rect("Instance ID input", panel, .10f, .52f, .09f, .48f);
            var background = rect.gameObject.AddComponent<Image>();
            background.color = UiStyle.SurfaceRaised;
            instanceIdInput = MakeField(rect, background, .08f, 22, "ID");
            instanceIdInput.contentType = TMP_InputField.ContentType.IntegerNumber;
            instanceIdInput.characterLimit = 10;
            instanceIdInput.onValueChanged.AddListener(_ => UpdateButtons());
            selectIdButton = MakeButton("Select ID", panel, .21f, .52f, .12f, .48f, SelectEnteredId);
            undoSelectionButton = MakeButton("Undo selection", panel, .35f, .52f, .18f, .48f, UndoSelection);
            selectionSummary = Label("Selection summary", panel, .55f, .52f, .45f, .48f, "No object selected.", 20);
            selectionHelp = Label("Selection controls help", panel, 0, 0, 1, .45f, "", 17);
        }

        void ClearDetectionRows()
        {
            instanceButtons.Clear();
            if (instanceRows == null) return;
            foreach (Transform child in instanceRows)
            { child.gameObject.SetActive(false); Destroy(child.gameObject); }
        }

        void PopulateDetectionRows(InferenceResponse response)
        {
            ClearDetectionRows();
            const float rowHeight = 78;
            instanceRows.sizeDelta = new Vector2(0, response.instances.Length * rowHeight);
            emptyDetections.gameObject.SetActive(response.instances.Length == 0);
            for (int i = 0; i < response.instances.Length; i++)
            {
                var instance = response.instances[i];
                int id = instance.instance_id;
                var button = MakeButton($"#{id} {instance.prompt}\n{instance.score:P0}",
                    instanceRows, 0, 1, 1, 0, () => SelectInstanceId(id));
                var rect = (RectTransform)button.transform;
                rect.offsetMin = new Vector2(6, -(i + 1) * rowHeight + 6);
                rect.offsetMax = new Vector2(-6, -i * rowHeight - 6);
                instanceButtons.Add(id, button);
            }
            instanceScroll.verticalNormalizedPosition = 1;
        }

        public void SelectInstanceId(int id)
        {
            if (busy || CurrentResult == null) return;
            var previous = selection.Selection;
            CompleteSelection(selection.TrySelectId(id, out var message), message, previous);
        }

        void SelectEnteredId()
        {
            if (busy || CurrentResult == null) return;
            var previous = selection.Selection;
            CompleteSelection(selection.TrySelectText(instanceIdInput.text, out var message), message, previous);
        }

        void SelectImagePoint(double u, double v)
        {
            if (busy || CurrentResult == null) return;
            var previous = selection.Selection;
            CompleteSelection(selection.TrySelectImagePoint(u, v, out var message), message, previous);
        }

        void CompleteSelection(bool success, string message, InstanceSelectionContext previous)
        {
            RefreshSelectionView();
            if (!success) selectionHelp.text = message + " Selection unchanged.";
            if (!ReferenceEquals(previous, selection.Selection)) SelectionChanged?.Invoke(selection.Selection);
        }

        public void UndoSelection()
        {
            var undone = selection.Selection;
            if (busy || !selection.Undo()) return;
            RefreshSelectionView();
            if (undone != null) SelectionUndone?.Invoke(undone);
            SelectionChanged?.Invoke(selection.Selection);
        }

        void RefreshSelectionView()
        {
            var current = selection.Selection;
            selectionSummary.text = current == null ? "No object selected."
                : $"Selected #{current.Instance.instance_id}: {current.Instance.prompt}" + (current.IsMock ? " (MOCK)" : "");
            instanceIdInput.SetTextWithoutNotify(current == null ? "" : current.Instance.instance_id.ToString());
            foreach (var pair in instanceButtons)
                pair.Value.GetComponent<Image>().color = pair.Key == selection.SelectedId
                    ? UiStyle.ButtonActive : UiStyle.Button;
            selectionHelp.text = selection.HasMask
                ? (Application.isEditor ? "Click image or row to select. " : "Point + pinch or trigger on image, row or button. ") +
                    "Select ID: entered number. Undo: previous selection (first Undo clears)."
                : "Image selection unavailable: choose a row or Select ID. Undo restores the previous selection.";
            UpdateSelectionHighlight();
            UpdateButtons();
        }

        void LoadSelectionMask(InferenceResponse response)
        {
            if (string.IsNullOrEmpty(response.label_png_b64)) return;
            var texture = new Texture2D(2, 2, TextureFormat.RGBA32, false, true);
            try
            {
                if (!texture.LoadImage(Convert.FromBase64String(response.label_png_b64))) return;
                var pixels = texture.GetPixels32();
                var labels = new byte[pixels.Length];
                for (int i = 0; i < pixels.Length; i++)
                {
                    if (pixels[i].r != pixels[i].g || pixels[i].r != pixels[i].b)
                        throw new FormatException("Label mask must contain grayscale instance IDs.");
                    labels[i] = pixels[i].r;
                }
                selection.SetMask(labels, texture.width, texture.height);
            }
            catch (Exception exception)
            { Debug.LogWarning("SpatialLive image selection disabled: " + exception.Message); }
            finally { Destroy(texture); }
        }

        RectTransform MakeSelectionBounds(Transform parent)
        {
            var bounds = Rect("Selected bounding box", parent, 0, 0, 1, 1);
            var fill = bounds.gameObject.AddComponent<Image>();
            fill.color = UiStyle.SelectFill; fill.raycastTarget = false;
            for (int i = 0; i < 4; i++)
            {
                var edge = Rect("Outline", bounds, i == 3 ? 1 : 0, i == 1 ? 1 : 0,
                    i < 2 ? 1 : 0, i < 2 ? 0 : 1);
                edge.sizeDelta = i < 2 ? new Vector2(0, 3) : new Vector2(3, 0);
                var image = edge.gameObject.AddComponent<Image>();
                image.color = UiStyle.Select; image.raycastTarget = false;
            }
            bounds.gameObject.SetActive(false);
            return bounds;
        }

        void UpdateSelectionHighlight()
        {
            selectionBounds.gameObject.SetActive(false);
            selectionOverlay.enabled = false;
            if (selection.Selection == null) return;
            int width = CurrentResult.Response.image_width, height = CurrentResult.Response.image_height;
            if (selection.HasMask)
            {
                if (selectionOverlayTexture == null)
                {
                    selectionOverlayTexture = new Texture2D(width, height, TextureFormat.RGBA32, false);
                    selectionOverlayTexture.filterMode = FilterMode.Point;
                    selectionOverlayTexture.wrapMode = TextureWrapMode.Clamp;
                    overlayPixels = new Color32[width * height];
                    selectionOverlay.texture = selectionOverlayTexture;
                }
                for (int i = 0; i < overlayPixels.Length; i++)
                {
                    bool selected = selection.LabelAtBottomUpIndex(i) == selection.SelectedId;
                    int x = i % width, y = i / width;
                    bool edge = selected && (x == 0 || x == width - 1 || y == 0 || y == height - 1 ||
                        selection.LabelAtBottomUpIndex(i - 1) != selection.SelectedId ||
                        selection.LabelAtBottomUpIndex(i + 1) != selection.SelectedId ||
                        selection.LabelAtBottomUpIndex(i - width) != selection.SelectedId ||
                        selection.LabelAtBottomUpIndex(i + width) != selection.SelectedId);
                    overlayPixels[i] = selected ? new Color32(0, 255, 150, edge ? (byte)255 : (byte)65) : new Color32();
                }
                selectionOverlayTexture.SetPixels32(overlayPixels);
                selectionOverlayTexture.Apply(false);
                selectionOverlay.enabled = true;
            }
            else
            {
                var box = selection.Selection.Instance.bbox_xywh;
                if (box[2] <= 0 || box[3] <= 0) return;
                selectionBounds.anchorMin = new Vector2(Mathf.Clamp01((float)box[0] / width), Mathf.Clamp01(1f - (float)(box[1] + box[3]) / height));
                selectionBounds.anchorMax = new Vector2(Mathf.Clamp01((float)(box[0] + box[2]) / width), Mathf.Clamp01(1f - (float)box[1] / height));
                selectionBounds.offsetMin = selectionBounds.offsetMax = Vector2.zero;
                selectionBounds.gameObject.SetActive(true);
            }
        }

        void ClearSelectionOverlay()
        {
            if (selectionOverlayTexture != null) Destroy(selectionOverlayTexture);
            selectionOverlayTexture = null; overlayPixels = null;
            if (selectionOverlay != null) { selectionOverlay.texture = null; selectionOverlay.enabled = false; }
            if (selectionBounds != null) selectionBounds.gameObject.SetActive(false);
        }
    }
}
