using System;
using System.Collections.Generic;
using System.Globalization;

namespace SpatialLive.Capture
{
    public sealed class InstanceSelectionContext
    {
        public InferenceResult Result { get; }
        public DetectionInstance Instance { get; }
        public CapturedFrame PredictionFrame => Result.PredictionFrame;
        public bool IsMock => Result.IsMock;

        public InstanceSelectionContext(InferenceResult result, DetectionInstance instance)
        {
            Result = result;
            Instance = instance;
        }
    }

    // Pure selection logic: neither input device nor world positioning is required.
    public sealed class InstanceSelectionModel
    {
        readonly Dictionary<int, DetectionInstance> instances = new Dictionary<int, DetectionInstance>();
        readonly Stack<InstanceSelectionContext> history = new Stack<InstanceSelectionContext>();
        byte[] labelsBottomUp;
        public InferenceResult Result { get; private set; }
        public InstanceSelectionContext Selection { get; private set; }
        public int SelectedId => Selection == null ? 0 : Selection.Instance.instance_id;
        public bool CanUndo => history.Count != 0;
        public bool HasMask => labelsBottomUp != null;

        public void SetResult(InferenceResult result)
        {
            Result = result;
            Selection = null;
            labelsBottomUp = null;
            history.Clear();
            instances.Clear();
            if (result != null)
                foreach (var instance in result.Response.instances) instances.Add(instance.instance_id, instance);
        }

        // The decoder supplies Unity's bottom-up texture order; IDs remain exact bytes.
        public void SetMask(byte[] pixelsBottomUp, int width, int height)
        {
            labelsBottomUp = null;
            if (Result == null || pixelsBottomUp == null ||
                width != Result.Response.image_width || height != Result.Response.image_height ||
                (long)width * height != pixelsBottomUp.Length)
                throw new ArgumentException("Label image dimensions do not match this response.");
            var allowed = new bool[256]; allowed[0] = true;
            foreach (int id in instances.Keys) if (id < allowed.Length) allowed[id] = true;
            foreach (byte id in pixelsBottomUp)
                if (!allowed[id]) throw new ArgumentException("Label image contains an unknown instance ID.");
            labelsBottomUp = (byte[])pixelsBottomUp.Clone();
        }

        public byte LabelAtBottomUpIndex(int index) => labelsBottomUp[index];

        public bool TrySelectText(string text, out string message)
        {
            if (!int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int id) || id <= 0)
            { message = "Enter a positive instance ID from the list."; return false; }
            return TrySelectId(id, out message);
        }

        public bool TrySelectId(int id, out string message)
        {
            if (!instances.TryGetValue(id, out var instance))
            { message = $"ID {id} is not in this result."; return false; }
            if (id != SelectedId)
            {
                history.Push(Selection);
                Selection = new InstanceSelectionContext(Result, instance);
            }
            message = "";
            return true;
        }

        // u/v are normalized over the displayed image, with v=0 at the bottom.
        public bool TrySelectImagePoint(double u, double v, out string message)
        {
            if (!HasMask) { message = "Image selection unavailable. Use a row or Select ID."; return false; }
            if (double.IsNaN(u) || double.IsNaN(v) || u < 0 || u > 1 || v < 0 || v > 1)
            { message = "Point inside the annotated image."; return false; }
            int width = Result.Response.image_width, height = Result.Response.image_height;
            int x = Math.Min((int)(u * width), width - 1);
            int yTop = Math.Min((int)((1 - v) * height), height - 1);
            int id = labelsBottomUp[(height - 1 - yTop) * width + x];
            if (id == 0) { message = "No detected object at that pixel."; return false; }
            return TrySelectId(id, out message);
        }

        // The ID of the instance whose mask holds pixel (x, yTop), counted from the image's top
        // left, or 0 for background, no mask or a pixel outside the image.
        public int IdAtPixel(int x, int yTop)
        {
            if (!HasMask) return 0;
            int width = Result.Response.image_width, height = Result.Response.image_height;
            if (x < 0 || x >= width || yTop < 0 || yTop >= height) return 0;
            return labelsBottomUp[(height - 1 - yTop) * width + x];
        }

        public bool Undo()
        {
            if (!CanUndo) return false;
            Selection = history.Pop();
            return true;
        }
    }
}
