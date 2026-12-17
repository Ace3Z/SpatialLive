using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace SpatialLive.Capture
{
    // Editor-only stand-in for the headset, so the in-room UI can be worked on without a Quest.
    // Both switches are per machine (EditorPrefs), set from the SpatialLive menu, and never touch the scene.
    public static class QuestSimulation
    {
        const string SimulateKey = "SpatialLive.SimulateQuest";
        const string BundledKey = "SpatialLive.BundledAnswersInEditor";
        const string SimulatorPrefab =
            "Packages/org.mixedrealitytoolkit.input/Simulation/Prefabs/MRTKInputSimulator.prefab";
        const string SimulatorName = "MRTKInputSimulator";

        // World-space UI as on the headset, driven by MRTK's simulated head and hands.
        public static bool Enabled
        {
#if UNITY_EDITOR
            get => EditorPrefs.GetBool(SimulateKey, false);
            set => EditorPrefs.SetBool(SimulateKey, value);
#else
            get => false;
            set { }
#endif
        }

        // Answer with the bundled chair example instead of calling the server.
        public static bool BundledAnswers
        {
#if UNITY_EDITOR
            get => EditorPrefs.GetBool(BundledKey, false);
            set => EditorPrefs.SetBool(BundledKey, value);
#else
            get => false;
            set { }
#endif
        }

#if UNITY_EDITOR
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void SpawnInputSimulator()
        {
            if (!Enabled) return;
            // MRTK's eye-gaze pinch has no hand data in the simulator and warns every frame (gigabytes of log,
            // a sluggish editor). Gaze pinch is not used here, so switch it off in simulation only.
            foreach (var gaze in Object.FindObjectsByType<MixedReality.Toolkit.Input.GazePinchInteractor>(
                         FindObjectsInactive.Include, FindObjectsSortMode.None))
                gaze.enabled = false; // only the component: its object may carry other interactors
            SimulatedRoom.Build(Camera.main != null ? Camera.main.transform : null);
            if (Object.FindAnyObjectByType<SimulatedHeadKeys>() == null)
                new GameObject("Simulated head keys").AddComponent<SimulatedHeadKeys>();
            if (GameObject.Find(SimulatorName) != null) return;
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(SimulatorPrefab);
            if (prefab == null)
            {
                Debug.LogWarning("Quest simulation: MRTK input simulator not found at " + SimulatorPrefab);
                return;
            }
            Object.Instantiate(prefab).name = SimulatorName;
            Debug.Log("Quest simulation on: simulated room, world-space UI and MRTK hand simulation. " +
                      "Turn it off under SpatialLive > Simulate Quest in Editor.");
        }
#endif
    }
}
