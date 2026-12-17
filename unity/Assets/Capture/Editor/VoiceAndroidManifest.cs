using System.IO;
using System.Xml;
using UnityEditor.Android;

namespace SpatialLive.Capture.Editor
{
    // Android 11+ hides speech services without these package visibility queries; the Quest keyboard needs its feature.
    // Preserve the OpenXR/Meta camera manifest and existing activity configuration.
    public sealed class VoiceAndroidManifest : IPostGenerateGradleAndroidProject
    {
        public int callbackOrder => 100;
        public void OnPostGenerateGradleAndroidProject(string path)
        {
            const string android = "http://schemas.android.com/apk/res/android";
            string file = Path.Combine(path, "src/main/AndroidManifest.xml");
            var document = new XmlDocument(); document.Load(file);
            var root = document.DocumentElement;
            var names = new XmlNamespaceManager(document.NameTable);
            names.AddNamespace("android", android);
            if (document.SelectSingleNode("/manifest/uses-permission[@android:name='android.permission.RECORD_AUDIO']", names) == null)
            {
                var permission = document.CreateElement("uses-permission");
                permission.SetAttribute("name", android, "android.permission.RECORD_AUDIO");
                root.AppendChild(permission);
            }
            // The Quest system keyboard for text fields (Chat).
            if (document.SelectSingleNode("/manifest/uses-feature[@android:name='oculus.software.overlay_keyboard']", names) == null)
            {
                var keyboard = document.CreateElement("uses-feature");
                keyboard.SetAttribute("name", android, "oculus.software.overlay_keyboard");
                keyboard.SetAttribute("required", android, "false");
                root.AppendChild(keyboard);
            }
            var queries = document.SelectSingleNode("/manifest/queries");
            if (queries == null) { queries = document.CreateElement("queries"); root.AppendChild(queries); }
            if (queries.SelectSingleNode("package[@android:name='com.oculus.systemintelligence']", names) == null)
            {
                var package = document.CreateElement("package");
                package.SetAttribute("name", android, "com.oculus.systemintelligence");
                queries.AppendChild(package);
            }
            if (queries.SelectSingleNode("intent/action[@android:name='android.speech.RecognitionService']", names) == null)
            {
                var intent = document.CreateElement("intent");
                var action = document.CreateElement("action");
                action.SetAttribute("name", android, "android.speech.RecognitionService");
                intent.AppendChild(action); queries.AppendChild(intent);
            }
            document.Save(file);
        }
    }
}
