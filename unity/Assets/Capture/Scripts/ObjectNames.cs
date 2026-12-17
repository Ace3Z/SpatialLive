namespace SpatialLive.Capture
{
    // What to call a found object. For a point, box or area the server names an instance after the prompt kind
    // unless words came with it or the server's YOLOE recognised the shape; otherwise it is just "object". The measured
    // colour is not used: indoors it is often wrong.
    public static class ObjectNames
    {
        // The server's own name, or null if it only named the prompt kind.
        public static string Named(string prompt, string kind) =>
            string.IsNullOrEmpty(prompt) || prompt == kind || prompt == "point" || prompt == "box" || prompt == "area"
            || prompt == "polygon" || prompt == "text" ? null : prompt;

        public static string Of(DetectionInstance[] instances, string kind)
        {
            if (instances == null) return "object";
            foreach (var instance in instances) if (Named(instance.prompt, kind) is string name) return name;
            return "object";
        }

        public static string Of(DetectionInstance instance, string kind) => Of(new[] { instance }, kind);
    }
}
