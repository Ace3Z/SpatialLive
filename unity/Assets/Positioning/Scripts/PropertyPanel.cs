using TMPro;
using UnityEngine;
using UnityEngine.UI;
using SpatialLive.Capture;

namespace SpatialLive.Positioning
{
    // World-space property card for one instance: a marker on the surface point and an
    // upright card above it that turns toward the viewer. Only its Remove button takes hand or
    // controller rays; Clear all is in the app menu.
    // The card: the name centred in the title font, then distance, size (with a width × depth × height
    // caption) and a status line, each only when known. It grows with distance so its text stays about
    // as large to the eye.
    public sealed class PropertyPanel : MonoBehaviour
    {
        const float CardWidth = 320;                 // mm when near; scaled with distance
        const float Lift = 0.14f, NearScaleAt = 1.1f, MaxScale = 2.4f;
        Transform card, marker;
        LineRenderer leader;
        TextMeshProUGUI title, distance, size, sizeCaption, status;
        Vector3 point, anchoredPoint;
        Transform anchor;
        bool measured;
        // What the card shows, kept so it can be redrawn when the mode changes.
        DetectionInstance shown;
        bool isMock, named, renderedDemo;
        Vector2 visibleSize;
        Vector3? boxSize;
        string statusText = "", demoStatusText = "";

        // Demo cards show only what a visitor needs: name, distance and size. Off, they also show
        // instance IDs and how the depth was measured. Neither shows colour: indoors it is often wrong (issue #14).
        public static bool Demo = true;
        // Off hides the card, its marker and leader; the instance's mask and box stay.
        public static bool ShowCard = true;
        // Set by ObjectPositioning: remove this card's object.
        public System.Action RemoveRequested;
        // Minimized: only the name and a Track button (FocusRequested), for an answer that is not the focused one.
        public System.Action FocusRequested;
        UiButton removeButton, focusButton;
        RoundedRectGraphic glass;
        bool minimized;
        public bool Minimized
        {
            get => minimized;
            set { if (minimized == value) return; minimized = value; Render(); Follow(); }
        }

        // font is unused since the card moved to TextMesh Pro; kept so callers need not change.
        public static PropertyPanel Create(Font font)
        {
            var panel = new GameObject("Property Panel").AddComponent<PropertyPanel>();
            panel.Build();
            return panel;
        }

        void Build()
        {
            marker = GameObject.CreatePrimitive(PrimitiveType.Sphere).transform;
            marker.name = "Surface Marker";
            Destroy(marker.GetComponent<Collider>());
            marker.SetParent(transform, false);
            marker.localScale = Vector3.one * 0.02f;
            // The primitive's default material is not in the Quest build: its error shader
            // drew the marker purple and in a different place per eye. This URP Unlit
            // material ships from Resources.
            var markerRenderer = marker.GetComponent<Renderer>();
            var material = Resources.Load<Material>("PanelMarker");
            if (material != null) markerRenderer.material = new Material(material) { color = UiStyle.Select };

            leader = new GameObject("Leader").AddComponent<LineRenderer>();
            leader.transform.SetParent(transform, false);
            leader.sharedMaterial = markerRenderer.sharedMaterial;
            leader.positionCount = 2;
            leader.widthMultiplier = 0.002f;
            leader.useWorldSpace = true;

            var root = new GameObject("Card", typeof(RectTransform), typeof(Canvas));
            card = root.transform;
            card.SetParent(transform, false);
            root.GetComponent<Canvas>().renderMode = RenderMode.WorldSpace;
            var rect = (RectTransform)card;
            rect.sizeDelta = new Vector2(CardWidth, 120);
            rect.pivot = new Vector2(0.5f, 0);
            card.localScale = Vector3.one * UiStyle.MetresPerPixel;
            // Glass: the room shows through; a light rim and a thin dark edge on the text keep it readable.
            glass = RoundedRectGraphic.Add(root, UiStyle.GlassClear, 1.5f, 22);
            glass.sheen = .12f;
            glass.outlineColour = new Color(1, 1, 1, .28f);
            var layout = root.AddComponent<VerticalLayoutGroup>();
            layout.padding = new RectOffset(24, 24, 18, 20);
            layout.spacing = 2;
            layout.childAlignment = TextAnchor.UpperCenter;
            layout.childControlWidth = layout.childControlHeight = true;
            layout.childForceExpandWidth = true;
            layout.childForceExpandHeight = false;
            root.AddComponent<ContentSizeFitter>().verticalFit = ContentSizeFitter.FitMode.PreferredSize;

            title = AddText(30, UiStyle.Ink, titleFont: true);
            distance = AddText(19, UiStyle.InkMuted);
            size = AddText(24, UiStyle.Ink);
            sizeCaption = AddText(15, UiStyle.InkMuted);
            status = AddText(16, UiStyle.InkMuted);

            // Buttons, so Undo and Clear live on the objects rather than in the menu.
            root.AddComponent<UnityEngine.XR.Interaction.Toolkit.UI.TrackedDeviceGraphicRaycaster>();
            if (Application.isEditor && QuestSimulation.Enabled) root.AddComponent<GraphicRaycaster>();
            root.GetComponent<Canvas>().worldCamera = Camera.main;
            var row = new GameObject("Buttons", typeof(RectTransform)).GetComponent<RectTransform>();
            row.SetParent(card, false);
            var rowLayout = row.gameObject.AddComponent<HorizontalLayoutGroup>();
            rowLayout.spacing = 8;
            rowLayout.padding = new RectOffset(0, 0, 12, 0);
            rowLayout.childAlignment = TextAnchor.MiddleCenter;
            rowLayout.childControlWidth = rowLayout.childControlHeight = true;
            rowLayout.childForceExpandWidth = rowLayout.childForceExpandHeight = false;
            removeButton = UiButton.Create("Remove", row, new Vector2(130, 42), 16, () => RemoveRequested?.Invoke(), 21);
            focusButton = UiButton.Create("Track", row, new Vector2(110, 42), 16, () => FocusRequested?.Invoke(), 21);
            focusButton.gameObject.SetActive(false);
            // A minimized card is small: pinching anywhere on it focuses its object, not only its Track button.
            root.AddComponent<CardPinch>().Pinched = () => { if (minimized) FocusRequested?.Invoke(); };
        }

        sealed class CardPinch : MonoBehaviour, UnityEngine.EventSystems.IPointerClickHandler
        {
            public System.Action Pinched;
            public void OnPointerClick(UnityEngine.EventSystems.PointerEventData eventData) => Pinched?.Invoke();
        }

        TextMeshProUGUI AddText(float fontSize, Color textColour, bool titleFont = false)
        {
            var text = new GameObject("Text", typeof(RectTransform)).AddComponent<TextMeshProUGUI>();
            text.transform.SetParent(card, false);
            text.font = titleFont ? UiStyle.TitleFont : UiStyle.BodyFont;
            text.fontSize = fontSize;
            text.color = textColour;
            text.alignment = TextAlignmentOptions.Center;
            text.textWrappingMode = TextWrappingModes.Normal;
            text.richText = false;
            text.raycastTarget = false;
            // After the font is set: the edge makes a material from it. Wider than 0.1 draws blocks (SDF margin).
            text.outlineWidth = .08f;
            text.outlineColor = new Color32(0, 0, 0, 160);
            text.gameObject.SetActive(false);
            return text;
        }

        // Empty text hides its row, so the card is only as tall as what it knows.
        static void Set(TextMeshProUGUI text, string value)
        {
            value ??= "";
            if (text.text != value) text.text = value;
            bool show = value.Length > 0;
            if (text.gameObject.activeSelf != show) text.gameObject.SetActive(show);
        }

        // named is false when the instance's prompt is only the kind of spatial prompt that found it.
        public void SetInstance(DetectionInstance instance, bool isMock, bool named = true)
        {
            gameObject.SetActive(true);
            shown = instance;
            this.isMock = isMock;
            this.named = named;
            visibleSize = Vector2.zero;
            boxSize = null;
            statusText = demoStatusText = "";
            Render();
        }

        // message is the measuring detail for developers; demoMessage what a visitor sees instead.
        public void SetPlacement(Vector3 surfacePoint, Placement? measurement, string message, string demoMessage = "")
        {
            point = surfacePoint;
            anchor = null;
            measured = measurement.HasValue && measurement.Value.Measured;
            visibleSize = measured ? measurement.Value.VisibleSizeMetres : Vector2.zero;
            boxSize = null;
            statusText = message;
            demoStatusText = demoMessage;
            Render();
            Follow();
        }

        // x across the capture's view, y up, z along it. The fitted box covers only the faces
        // the capture saw, so it can be short in depth.
        public void SetBoxSize(Vector3 box)
        {
            boxSize = box;
            Render();
        }

        // From now on the surface point moves with the anchor when tracking corrects it.
        public void AttachTo(Transform spatialAnchor)
        {
            anchor = spatialAnchor;
            anchoredPoint = anchor.InverseTransformPoint(point);
        }

        public void SetStatus(string message, string demoMessage)
        {
            statusText = message;
            demoStatusText = demoMessage;
            Render();
        }

        public void Hide()
        {
            anchor = null;
            gameObject.SetActive(false);
        }

        void Render()
        {
            renderedDemo = Demo;
            string name = shown == null || string.IsNullOrEmpty(shown.prompt) ? "object" : shown.prompt;
            if (Demo)
            {
                // Unnamed (a point, box or area the recognizer did not know): just "Object". No colour: it is often wrong.
                Set(title, Capitalise(named ? name : "object"));
                if (boxSize.HasValue)
                {
                    Set(size, $"{Centimetres(boxSize.Value.x)} × {Centimetres(boxSize.Value.z)} × {Centimetres(boxSize.Value.y)} cm");
                    Set(sizeCaption, "width × depth × height");
                }
                else if (visibleSize.x > 0 && visibleSize.y > 0)
                {
                    Set(size, $"{Centimetres(visibleSize.x)} × {Centimetres(visibleSize.y)} cm");
                    Set(sizeCaption, "visible width × height");
                }
                else { Set(size, ""); Set(sizeCaption, ""); }
                Set(status, demoStatusText);
            }
            else
            {
                string id = shown != null && shown.instance_id > 0 ? " #" + shown.instance_id : "";
                Set(title, name + id + (isMock ? "  (MOCK)" : ""));
                Set(size, boxSize.HasValue
                    ? $"Box {boxSize.Value.x:0.00} × {boxSize.Value.z:0.00} × {boxSize.Value.y:0.00} m (W×D×H)"
                    : visibleSize.x > 0 && visibleSize.y > 0 ? $"Visible size ≈ {visibleSize.x:0.00} × {visibleSize.y:0.00} m" : "");
                Set(sizeCaption, "");
                Set(status, statusText);
            }
            if (minimized) { Set(size, ""); Set(sizeCaption, ""); Set(status, ""); }
            title.fontSize = minimized ? 22 : 30;
            removeButton.gameObject.SetActive(!minimized);
            focusButton.gameObject.SetActive(minimized && FocusRequested != null);
            // Only a minimized card takes the pointer on its glass; a full card lets a pinch through to the room.
            glass.raycastTarget = minimized && FocusRequested != null;
        }

        static string Capitalise(string text) => string.IsNullOrEmpty(text) ? "" : char.ToUpper(text[0]) + text.Substring(1);

        static int Centimetres(float metres) => Mathf.RoundToInt(metres * 100);

        void LateUpdate()
        {
            if (renderedDemo != Demo) Render();
            if (card.gameObject.activeSelf != ShowCard)
            {
                card.gameObject.SetActive(ShowCard);
                marker.gameObject.SetActive(ShowCard);
                leader.enabled = ShowCard;
            }
            Follow();
        }

        void Follow()
        {
            if (anchor != null) point = anchor.TransformPoint(anchoredPoint);
            var viewer = Camera.main;
            marker.position = point;
            // Live: the distance from the viewer's eyes to the measured surface point.
            float metres = viewer != null ? Vector3.Distance(viewer.transform.position, point) : NearScaleAt;
            float grow = Mathf.Clamp(metres / NearScaleAt, 1, MaxScale);
            card.localScale = Vector3.one * UiStyle.MetresPerPixel * grow;
            card.position = point + Vector3.up * Lift * Mathf.Sqrt(grow);
            if (viewer != null)
            {
                var facing = card.position - viewer.transform.position;
                facing.y = 0;
                if (facing.sqrMagnitude > 1e-6f) card.rotation = Quaternion.LookRotation(facing);
            }
            leader.SetPosition(0, point);
            leader.SetPosition(1, card.position);
            Set(distance, minimized ? "" : !measured || viewer == null ? (Demo ? "" : "Distance: not measured")
                : Demo ? $"{metres:0.0} m away" : $"Distance {metres:0.00} m");
        }
    }
}
