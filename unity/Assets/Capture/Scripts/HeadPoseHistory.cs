using UnityEngine;

namespace SpatialLive.Capture
{
    // The head's pose over the last second, so a camera image can be placed with the pose of the moment it was taken
    // rather than the moment it was picked up. Images are ~45 ms old when grabbed, and the main camera's pose is the
    // one predicted for the display, a little ahead of now; on a head turn that mismatch moves a still object by
    // several cm per answer.
    // Times are the monotonic clock in seconds, the clock the Quest's image timestamps use (in ns).
    public sealed class HeadPoseHistory : MonoBehaviour
    {
        // How far ahead of the sample time the main camera's pose is predicted (OpenXR predicts for display time).
        // A guess to tune on the headset: a still object should stay put while the head turns.
        public static float DisplayLeadSeconds = 0.035f;
        const int Size = 128; // ~1.8 s at 72 fps

        static readonly double[] times = new double[Size];
        static readonly Pose[] poses = new Pose[Size];
        static int next, count;
        static HeadPoseHistory instance;

        public static double Monotonic => System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency;

        public static void Ensure()
        {
            if (instance != null) return;
            instance = new GameObject("Head Pose History").AddComponent<HeadPoseHistory>();
            DontDestroyOnLoad(instance.gameObject);
        }

        void OnEnable() => Application.onBeforeRender += Sample;
        void OnDisable() => Application.onBeforeRender -= Sample;
        void LateUpdate() => Sample();

        // After the tracked pose driver's last update of the frame (onBeforeRender), else LateUpdate.
        static void Sample()
        {
            var head = Camera.main;
            if (head == null) return;
            double t = Monotonic + DisplayLeadSeconds;
            int last = (next - 1 + Size) % Size;
            if (count > 0 && t - times[last] < 1e-4) { poses[last] = new Pose(head.transform.position, head.transform.rotation); times[last] = t; return; }
            times[next] = t;
            poses[next] = new Pose(head.transform.position, head.transform.rotation);
            next = (next + 1) % Size;
            if (count < Size) count++;
        }

        // The head pose at `time` (monotonic seconds), interpolated; false when there is no history yet. Before the
        // oldest sample it gives the oldest, after the newest the newest.
        public static bool TryAt(double time, out Pose pose)
        {
            pose = default;
            if (count == 0) return false;
            int newest = (next - 1 + Size) % Size, oldest = (next - count + Size) % Size;
            if (time >= times[newest]) { pose = poses[newest]; return true; }
            if (time <= times[oldest]) { pose = poses[oldest]; return true; }
            for (int i = 0; i < count - 1; i++)
            {
                int b = (newest - i + Size) % Size, a = (b - 1 + Size) % Size;
                if (times[a] > time) continue;
                float u = (float)((time - times[a]) / System.Math.Max(times[b] - times[a], 1e-6));
                pose = new Pose(Vector3.Lerp(poses[a].position, poses[b].position, u), Quaternion.Slerp(poses[a].rotation, poses[b].rotation, u));
                return true;
            }
            pose = poses[oldest];
            return true;
        }
    }
}
