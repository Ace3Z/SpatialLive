using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using UnityEngine;

namespace SpatialLive.Capture
{
    // Every segmentation task and visual question of this session, newest first, in memory only: nothing is kept
    // once the app closes. A task is what was asked (pointing, a box, an area, or a spoken question), the photo,
    // the server's answer with its masks and which object was chosen. Any task can be brought back into the room
    // (QuestUi.Reopen). Clear forgets them all.
    public sealed class HistoryLog : MonoBehaviour
    {
        const int MaxTasks = 60;

        [Serializable]
        public sealed class Task
        {
            public string id, time, kind, question, name, answer;
            public int found;
            public List<int> marked = new List<int>(); // ids of the objects marked in the room for this task
            public bool mock;
            [NonSerialized] public InferenceResult Result;
            [NonSerialized] public Texture2D picture;

            public bool IsQuestion => kind == "text";
            public string Title => IsQuestion ? question : Capitalise(name);
        }

        public readonly List<Task> Tasks = new List<Task>();
        public event Action Changed;

        // Earlier versions saved each task under persistentDataPath/history; those files are deleted at start, off
        // the main thread.
        void Awake()
        {
            string old = Path.Combine(Application.persistentDataPath, "history");
            System.Threading.Tasks.Task.Run(() =>
            {
                try { if (Directory.Exists(old)) Directory.Delete(old, true); }
                catch (Exception exception) { Debug.LogWarning("Old history not deleted: " + exception.Message); }
            });
        }

        public void Clear()
        {
            foreach (var task in Tasks) if (task.picture != null) Destroy(task.picture);
            Tasks.Clear();
            Changed?.Invoke();
        }

        public Task AddResult(InferenceResult result)
        {
            var input = result.SubmittedInput;
            string kind = input == null || input.kind == "text" ? "text" : input.kind == "polygon" ? "area" : input.kind;
            var instances = result.Response.instances ?? new DetectionInstance[0];
            var task = new Task
            {
                id = DateTime.UtcNow.ToString("yyyyMMdd'T'HHmmss") + "-" + Guid.NewGuid().ToString("N").Substring(0, 6),
                time = DateTime.Now.ToString("d MMM, HH:mm"), kind = kind, Result = result, mock = result.IsMock,
                found = instances.Length, question = kind == "text" ? result.SubmittedPrompt : "",
                name = NameOf(instances, kind), answer = result.Response.answer ?? "",
            };
            Tasks.Insert(0, task);
            while (Tasks.Count > MaxTasks)
            {
                var dropped = Tasks[Tasks.Count - 1];
                if (dropped.picture != null) Destroy(dropped.picture);
                Tasks.RemoveAt(Tasks.Count - 1);
            }
            Changed?.Invoke();
            return task;
        }

        // An object of a task marked in the room (new, or already there from an earlier task).
        public void MarkChosen(InferenceResult result, DetectionInstance instance)
        {
            var task = Tasks.Find(t => ReferenceEquals(t.Result, result));
            if (task == null || task.marked.Contains(instance.instance_id)) return;
            task.marked.Add(instance.instance_id);
            if (task.marked.Count == 1) task.name = NameOf(new[] { instance }, task.kind);
            Changed?.Invoke();
        }

        public InferenceResult ResultOf(Task task) => task.Result;

        public Texture2D PictureOf(Task task)
        {
            if (task.picture != null) return task.picture;
            byte[] bytes = null;
            try
            {
                if (task.Result != null && !string.IsNullOrEmpty(task.Result.Response.annotated_jpg_b64))
                    bytes = Convert.FromBase64String(task.Result.Response.annotated_jpg_b64);
                else bytes = task.Result?.PredictionFrame?.Jpeg;
            }
            catch (Exception exception) { Debug.LogWarning("History picture unreadable: " + exception.Message); }
            if (bytes == null) return null;
            task.picture = new Texture2D(2, 2);
            if (!task.picture.LoadImage(bytes)) { Destroy(task.picture); task.picture = null; }
            return task.picture;
        }

        public static string NameOf(DetectionInstance[] instances, string kind) => ObjectNames.Of(instances, kind);

        static string Capitalise(string text) => string.IsNullOrEmpty(text) ? "Object" : char.ToUpper(text[0]) + text.Substring(1);
    }
}
