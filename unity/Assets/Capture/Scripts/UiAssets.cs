using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace SpatialLive.Capture
{
    // Package assets the code-built UI needs at runtime (the MRTK click sound). Package assets can only be loaded by
    // path in the editor, so Assets/Resources/Capture/UiAssets.asset holds references to them for the Quest build
    // (made by CaptureTools).
    public sealed class UiAssets : ScriptableObject
    {
        public const string ResourcePath = "Capture/UiAssets";
        public const string ClickPath = "Packages/org.mixedrealitytoolkit.standardassets/Audio/HoloLens2/MRTK_ButtonPress.wav";

        public AudioClip click;

        static UiAssets instance;

        public static UiAssets Instance
        {
            get
            {
                if (instance != null) return instance;
                instance = Resources.Load<UiAssets>(ResourcePath);
#if UNITY_EDITOR
                if (instance == null) instance = FromPackages();
#endif
                return instance;
            }
        }

#if UNITY_EDITOR
        public static UiAssets FromPackages()
        {
            var assets = CreateInstance<UiAssets>();
            assets.click = AssetDatabase.LoadAssetAtPath<AudioClip>(ClickPath);
            return assets;
        }
#endif
    }
}
