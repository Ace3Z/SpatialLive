using TMPro;
using UnityEngine;

namespace SpatialLive.Capture
{
    // SpatialLive look in one place. New UI takes its colours, fonts and sizes from
    // here instead of literal values, so the app stays consistent and a change is one edit.
    public static class UiStyle
    {
        // Fonts, as TextMesh Pro SDF assets under Resources/. Built from Assets/Capture/Fonts by SpatialLive > Build UI Fonts.
        public const string BodyFontPath = "Capture/Fonts/Inter-Regular SDF";   // everything else
        public const string TitleFontPath = "Capture/Fonts/Outfit-SemiBold SDF"; // logo, titles, label-card name

        // Colours on dark (the app is always on passthrough). Calm glass panels, light text, one accent per meaning.
        public static readonly Color Ink = Hex(0xF5F7FA);               // main text
        public static readonly Color InkMuted = Hex(0xA3ACB8);          // secondary text, hints
        public static readonly Color InkOnLight = Hex(0x15171B);        // text on a light (selected) control
        public static readonly Color Glass = Hex(0x2A2F38);             // floating panels: soft slate, opaque so nothing shows through
        public static readonly Color GlassClear = Hex(0x2A2F38, .55f);  // object cards: see-through glass over the room
        public static readonly Color Hairline = new Color(1, 1, 1, .14f); // panel and button outlines
        public static readonly Color Fill = new Color(1, 1, 1, .09f);     // resting button on glass
        public static readonly Color FillHover = new Color(1, 1, 1, .18f);
        public static readonly Color FillPressed = new Color(1, 1, 1, .28f);
        public static readonly Color Surface = Hex(0x2A2F38);           // the photo window
        public static readonly Color SurfaceRaised = Hex(0x343A45);
        public static readonly Color Button = Hex(0x2A2E35);            // old window buttons
        public static readonly Color ButtonHover = Hex(0x363B44);
        public static readonly Color ButtonActive = Hex(0x4B5260);      // a toggle that is on (not cyan: cyan means "this object")
        public static readonly Color ButtonDisabled = Hex(0x2A2E35, .45f);
        public static readonly Color Record = Hex(0xFF453A);            // shutter, the logo dot and the "live" state
        public static readonly Color Shoot = Hex(0xFF6A5C, .92f);       // the Shoot button: a soft coral, warmer than the record red
        public static readonly Color ShootHover = Hex(0xFF8577, .96f);
        public static readonly Color ShootPressed = Hex(0xE5554A);
        public static readonly Color Select = Hex(0x5AC8FA);            // the one colour for "this object": selection, prompt
        public static readonly Color SelectFill = Hex(0x5AC8FA, .16f);
        public static readonly Color Attention = Hex(0xFFB340);         // amber: something needs the user (the MOCK chip)
        public static readonly Color Dim = new Color(0, 0, 0, .50f);    // room outside the viewfinder

        // World-space canvases use 1 px = 1 mm (scale 0.001).
        public const float MetresPerPixel = .001f;
        public const float NearestUiDistance = .5f; // comfort: nothing closer than this

        // Smallest comfortable font size at a distance: text about 1 degree of view tall.
        public static float MinFontSize(float distanceMetres) =>
            Mathf.Ceil(distanceMetres * Mathf.Tan(Mathf.Deg2Rad) / MetresPerPixel);

        static TMP_FontAsset body, title;
        public static TMP_FontAsset BodyFont => body != null ? body : body = Load(BodyFontPath);
        public static TMP_FontAsset TitleFont => title != null ? title : title = Load(TitleFontPath);

        static TMP_FontAsset Load(string path)
        {
            var asset = Resources.Load<TMP_FontAsset>(path);
            if (asset == null) Debug.LogWarning("UI font missing at Resources/" + path + "; run SpatialLive > Build UI Fonts.");
            return asset != null ? asset : TMP_Settings.defaultFontAsset;
        }

        static Color Hex(uint rgb, float alpha = 1) =>
            new Color(((rgb >> 16) & 255) / 255f, ((rgb >> 8) & 255) / 255f, (rgb & 255) / 255f, alpha);
    }
}
