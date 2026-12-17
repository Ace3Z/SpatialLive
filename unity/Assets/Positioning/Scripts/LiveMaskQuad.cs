using UnityEngine;
using UnityEngine.Rendering;

namespace SpatialLive.Positioning
{
    // Live tracking's flat view: the tracked mask as a see-through picture on a plane facing the
    // camera of its frame, at the object's distance, covering exactly that camera's view there.
    // It sits in world space, so head motion after the frame is undone by the display; only the
    // object's own motion, and its depth off that plane, show.
    // Two layers take turns: each new mask fades in over FadeIn while the one before fades out over FadeOut, so the
    // ~20 answers a second blend instead of jumping. Each layer stays where its own frame put it, so the blend leaves
    // no trail across head motion.
    public sealed class LiveMaskQuad : MonoBehaviour
    {
        const float FadeIn = .06f, FadeOut = .12f;
        static readonly int BaseColorId = Shader.PropertyToID("_BaseColor"), BaseMapId = Shader.PropertyToID("_BaseMap");
        static readonly int[] Quad = { 0, 1, 2, 2, 1, 3 };
        static readonly Vector2[] Uvs = { new Vector2(0, 1), new Vector2(1, 1), new Vector2(0, 0), new Vector2(1, 0) };

        sealed class Layer
        {
            public GameObject Go;
            public Mesh Mesh;
            public Material Material;
            public Texture2D Texture;
            public float From, To, Since, Seconds, Now;
        }

        readonly Layer[] layers = new Layer[2];
        readonly Vector3[] corners = new Vector3[4];
        int front;
        Color colour;
        // 1 while shown fresh; lower while the object is not seen (Dim): the last mask stays where it was, faded.
        float dim = 1;

        // Keep the last mask where it is, faded to `alpha` of its own, until the next Show.
        public void Dim(float alpha)
        {
            if (!gameObject.activeSelf) return;
            dim = alpha;
            var layer = layers[front];
            Fade(layer, layer.Now, 1, .25f);  // the front stays; Apply scales it by dim
            var back = layers[1 - front];
            Fade(back, back.Now, 0, .1f);
        }

        public static LiveMaskQuad Create(Color colour)
        {
            var quad = new GameObject("Live Mask").AddComponent<LiveMaskQuad>();
            // The texture says how see-through each pixel is (MaskOutline), so the colour itself is opaque.
            quad.colour = new Color(colour.r, colour.g, colour.b, 1);
            var source = Resources.Load<Material>("InstanceOverlay");  // URP Unlit, transparent, both faces
            if (source == null) Debug.LogWarning("SpatialLive positioning: material InstanceOverlay is missing.");
            for (int i = 0; i < 2; i++)
            {
                var layer = new Layer { Go = new GameObject("Live Mask layer " + i, typeof(MeshFilter), typeof(MeshRenderer)) };
                layer.Go.transform.SetParent(quad.transform, false);
                layer.Mesh = new Mesh { name = "Live Mask" };
                layer.Go.GetComponent<MeshFilter>().sharedMesh = layer.Mesh;
                if (source != null) layer.Material = new Material(source);
                var renderer = layer.Go.GetComponent<MeshRenderer>();
                renderer.sharedMaterial = layer.Material;
                renderer.shadowCastingMode = ShadowCastingMode.Off;
                layer.Go.SetActive(false);
                quad.layers[i] = layer;
            }
            return quad;
        }

        // `alphaBottomUp` is the mask as texture rows (bottom-up), any size; `camera` is the frame's, `depth` along its axis.
        public void Show(CameraModel camera, float depth, Color32[] alphaBottomUp, int width, int height)
        {
            dim = 1;
            var old = layers[front];
            bool blend = gameObject.activeSelf && old.Go.activeSelf;  // a mask on show to blend from
            front = 1 - front;
            var layer = layers[front];
            if (layer.Texture == null || layer.Texture.width != width || layer.Texture.height != height)
            {
                if (layer.Texture != null) Destroy(layer.Texture);
                layer.Texture = new Texture2D(width, height, TextureFormat.RGBA32, false, true) { wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Bilinear };
                if (layer.Material != null) layer.Material.SetTexture(BaseMapId, layer.Texture);
            }
            layer.Texture.SetPixels32(alphaBottomUp);
            layer.Texture.Apply(false);
            // Photo pixel corners, top-left first; pixel centres sit at whole numbers.
            float right = camera.Width - 0.5f, bottom = camera.Height - 0.5f;
            corners[0] = camera.WorldPointAtDepth(new Vector2(-0.5f, -0.5f), depth);
            corners[1] = camera.WorldPointAtDepth(new Vector2(right, -0.5f), depth);
            corners[2] = camera.WorldPointAtDepth(new Vector2(-0.5f, bottom), depth);
            corners[3] = camera.WorldPointAtDepth(new Vector2(right, bottom), depth);
            layer.Mesh.vertices = corners;
            if (layer.Mesh.uv.Length != 4) { layer.Mesh.uv = Uvs; layer.Mesh.triangles = Quad; }
            layer.Mesh.RecalculateBounds();
            // Shown again after a gap: no old mask to blend from, so it comes in at once (the skin's own fade is the cue's).
            Fade(layer, blend ? 0 : 1, 1, FadeIn);
            if (blend) Fade(old, old.Now, 0, FadeOut);
            else Fade(old, 0, 0, 0);
            layer.Go.SetActive(true);
            gameObject.SetActive(true);
            Apply(layer);
            Apply(old);
        }

        static void Fade(Layer layer, float from, float to, float seconds)
        {
            layer.From = from; layer.To = to; layer.Since = Time.unscaledTime; layer.Seconds = seconds;
            layer.Now = from;
        }

        void Apply(Layer layer)
        {
            float t = layer.Seconds <= 0 ? 1 : Mathf.Clamp01((Time.unscaledTime - layer.Since) / layer.Seconds);
            layer.Now = Mathf.Lerp(layer.From, layer.To, t);
            if (layer.Material != null) layer.Material.SetColor(BaseColorId, new Color(colour.r, colour.g, colour.b, colour.a * layer.Now * dim));
            bool visible = layer.Now > 0.001f || layer.To > 0;
            if (layer.Go.activeSelf != visible) layer.Go.SetActive(visible);
        }

        void Update()
        {
            foreach (var layer in layers) if (layer.Go.activeSelf) Apply(layer);
        }

        void OnDisable()
        {
            // Hidden: the next Show starts afresh.
            foreach (var layer in layers) if (layer != null && layer.Go != null) { layer.Now = 0; layer.Go.SetActive(false); }
        }

        void OnDestroy()
        {
            foreach (var layer in layers)
            {
                if (layer == null) continue;
                if (layer.Mesh != null) Destroy(layer.Mesh);
                if (layer.Material != null) Destroy(layer.Material);
                if (layer.Texture != null) Destroy(layer.Texture);
            }
        }
    }
}
