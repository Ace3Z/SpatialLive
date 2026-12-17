using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace SpatialLive.Positioning
{
    // How live tracking shows the object it follows, without claiming its exact outline: the tracked
    // mask lags the object by ~0.1 s and looks a little small, so these cues are loose and eased.
    //   Brackets   four corners around the mask's box, grown by Pad, easing after it
    //   HaloTrail  a soft glow behind the object, leaving fading glows where it just was
    //   Both       brackets and the trailing halo
    //   Mask       the tracked mask itself (LiveMaskQuad)
    //   Outline    the tracked mask's own edge, grown a little: a thin line around the object's real shape, drawn by
    //              LiveTracking (this cue still keeps where the object is, for its card, but draws nothing)
    // The look is chosen in the menu (Look: ...).
    public sealed class TrackCue : MonoBehaviour
    {
        public enum Style { Both, Brackets, HaloTrail, Mask, Outline }
        public static Style Current = Style.Both;
        public static event Action Changed;
        public static string Name(Style style) => style switch
        {
            Style.Both => "Brackets + halo",
            Style.Brackets => "Brackets",
            Style.HaloTrail => "Halo trail",
            Style.Outline => "Outline",
            _ => "Mask",
        };
        public static void Next()
        {
            Current = (Style)(((int)Current + 1) % Enum.GetValues(typeof(Style)).Length);
            Debug.Log($"SpatialLive tracking: menu: look {Name(Current)}");
            Changed?.Invoke();
        }

        const float Pad = 0.02f, Thickness = 0.006f, Ease = 0.03f, SizeEase = 0.4f, FadeSeconds = 0.25f;
        // One Euro filter on the answers' centres (Casiez et al., CHI 2012): smoothing below MinCutoff Hz while
        // the object is still, so the mask's jitter goes; less the faster it moves (Beta per m/s), so lag stays low.
        // A high Beta lets the answers' noise through on a still object: with 1-2 cm of noise per answer at 26
        // answers/s it smooths almost nothing. 0.5 Hz and 3 per m/s: about a third of the shake, ~2 cm more lag at
        // 0.3 m/s in simulation. The box size eases slower for the same reason.
        const float MinCutoff = 0.5f, Beta = 3f, SpeedCutoff = 1.0f;
        // The glow says "following it while it moves": on when tracking starts and while the object moves faster
        // than MovingSpeed, gone once it has been still for StillSeconds.
        const float MovingSpeed = 0.12f, StillSeconds = 0.8f, GlowFade = 0.4f;
        const float HaloScale = 1.6f, HaloAlpha = 0.45f, BracketAlpha = 0.95f;
        const float GhostEvery = 0.025f, GhostSeconds = 0.6f, GhostAlpha = 0.3f;
        const int Ghosts = 24;
        static readonly int BaseColorId = Shader.PropertyToID("_BaseColor"), BaseMapId = Shader.PropertyToID("_BaseMap");
        static Texture2D haloTexture;

        Color colour;
        Mesh bracketMesh;
        Material bracketMaterial, haloMaterial;
        Transform brackets, halo;
        MaterialPropertyBlock block;
        readonly List<(Transform t, MeshRenderer r)> ghosts = new List<(Transform, MeshRenderer)>();
        readonly List<(Vector3 at, float size, float born)> trail = new List<(Vector3, float, float)>();
        readonly Vector3[] bracketVertices = new Vector3[32];
        Vector3 target, center, lastGhost;
        float targetWidth, targetHeight, width, height, alpha, shownAt = float.NegativeInfinity;
        bool visible, placed;

        public bool Visible => visible;
        public Color Colour => colour;
        // Where the cue is drawn: the followed object's middle, smoothed.
        public Vector3 Center => center;
        // Follows the cue's middle, unturned: hang a card from it (PropertyPanel.AttachTo).
        public Transform Anchor { get; private set; }
        // A grounded answer's mark: the brackets stay when tracking loses the object (only the glow goes).
        public bool Persistent;
        // Not seen now (out of view, briefly hidden, or being looked for): the cue stays where it was last seen,
        // faded to DimAlpha, instead of going. Cleared by the next Show.
        public bool Dimmed;
        const float DimAlpha = .35f;
        // Where the object was last seen, from good answers only (TrackAnswers); its owner (RoomGrounding) clears it
        // when a new tracking of the object begins.
        public readonly LastSeen LastSeen = new LastSeen();
        int goodAnswers, badAnswers;
        float lastMoving = float.NegativeInfinity, glow;
        bool tracked;

        public static TrackCue Create(Color colour)
        {
            var cue = new GameObject("Track Cue").AddComponent<TrackCue>();
            cue.Build(colour);
            return cue;
        }

        void Build(Color tint)
        {
            colour = tint;
            block = new MaterialPropertyBlock();
            var source = Resources.Load<Material>("InstanceOverlay"); // URP Unlit, transparent, both faces
            if (source == null) Debug.LogWarning("SpatialLive positioning: material InstanceOverlay is missing.");
            bracketMaterial = source != null ? new Material(source) : null;
            haloMaterial = source != null ? new Material(source) : null;
            if (bracketMaterial != null) bracketMaterial.SetTexture(BaseMapId, Texture2D.whiteTexture);
            if (haloMaterial != null) haloMaterial.SetTexture(BaseMapId, HaloTexture());

            Anchor = new GameObject("Anchor").transform;
            Anchor.SetParent(transform, false);
            bracketMesh = new Mesh { name = "Track brackets" };
            var triangles = new int[48];
            for (int q = 0; q < 8; q++)
            {
                int v = q * 4, i = q * 6;
                triangles[i] = v; triangles[i + 1] = v + 1; triangles[i + 2] = v + 2;
                triangles[i + 3] = v + 2; triangles[i + 4] = v + 1; triangles[i + 5] = v + 3;
            }
            bracketMesh.vertices = bracketVertices;
            bracketMesh.triangles = triangles;
            brackets = Renderer("Brackets", bracketMesh, bracketMaterial).transform;

            var quad = QuadMesh();
            halo = Renderer("Halo", quad, haloMaterial).transform;
            for (int i = 0; i < Ghosts; i++)
            {
                var r = Renderer("Trail " + i, quad, haloMaterial);
                r.gameObject.SetActive(false);
                ghosts.Add((r.transform, r));
            }
        }

        MeshRenderer Renderer(string name, Mesh mesh, Material material)
        {
            var go = new GameObject(name, typeof(MeshFilter), typeof(MeshRenderer));
            go.transform.SetParent(transform, false);
            go.GetComponent<MeshFilter>().sharedMesh = mesh;
            var renderer = go.GetComponent<MeshRenderer>();
            renderer.sharedMaterial = material;
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            return renderer;
        }

        static Mesh QuadMesh()
        {
            var mesh = new Mesh { name = "Track halo" };
            mesh.vertices = new[] { new Vector3(-.5f, -.5f), new Vector3(.5f, -.5f), new Vector3(-.5f, .5f), new Vector3(.5f, .5f) };
            mesh.uv = new[] { new Vector2(0, 0), new Vector2(1, 0), new Vector2(0, 1), new Vector2(1, 1) };
            mesh.triangles = new[] { 0, 2, 1, 2, 3, 1 };
            mesh.RecalculateBounds();
            return mesh;
        }

        // White, its alpha falling smoothly from the middle to nothing at the edge.
        static Texture2D HaloTexture()
        {
            if (haloTexture != null) return haloTexture;
            const int n = 128;
            haloTexture = new Texture2D(n, n, TextureFormat.RGBA32, false, true) { wrapMode = TextureWrapMode.Clamp };
            var pixels = new Color32[n * n];
            for (int y = 0; y < n; y++)
                for (int x = 0; x < n; x++)
                {
                    float dx = (x + .5f) / n - .5f, dy = (y + .5f) / n - .5f;
                    float r = Mathf.Clamp01(Mathf.Sqrt(dx * dx + dy * dy) * 2);
                    float a = (1 - r) * (1 - r);
                    pixels[y * n + x] = new Color32(255, 255, 255, (byte)(a * 255));
                }
            haloTexture.SetPixels32(pixels);
            haloTexture.Apply(false);
            return haloTexture;
        }

        // The tracked mask's box in the world: its corners at the object's distance, top-left, top-right, bottom-left.
        // good: the answer can be trusted for where the object is (TrackAnswers.Good).
        public void Show(Vector3 topLeft, Vector3 topRight, Vector3 bottomLeft, bool good = true)
        {
            var centre = (topRight + bottomLeft) * 0.5f;
            float now = Time.realtimeSinceStartup;
            Dimmed = false;
            if (good)
            {
                goodAnswers++;
                LastSeen.Add(centre, new Vector2(Vector3.Distance(topLeft, topRight), Vector3.Distance(topLeft, bottomLeft)), now);
            }
            else
            {
                // Drawn anyway: holding the brackets on bad answers makes them lag and then jump (a box near the
                // image edge or changing size can flag half the answers bad). They only stay out of LastSeen.
                badAnswers++;
            }
            Measure(centre, now);
            bool fresh = !tracked || !(placed && now - shownAt <= 0.5f);
            if (fresh) { recent.Clear(); recentWidth.Clear(); recentHeight.Clear(); }
            // Each answer's box is rebuilt from scratch (a 2D box and a depth sample), so a still object's centre jumps
            // 1-2 cm per answer and sometimes 10+ cm when the depth samples hit what is behind it.
            // The median of the last few answers drops those spikes; a still object then holds its place (Hold).
            var raw = Median(recent, centre);
            if (!tracked) { tracked = true; lastMoving = now; target = held = raw; speed = Vector3.zero; } // tracking began: glow
            else if (!fresh) target = Hold(raw, Mathf.Max(now - shownAt, 1e-3f));
            else { target = held = raw; speed = Vector3.zero; lastMoving = now; } // just started (again): glow
            if (speed.magnitude > MovingSpeed) lastMoving = now;
            targetWidth = Median(recentWidth, Vector3.Distance(topLeft, topRight));
            targetHeight = Median(recentHeight, Vector3.Distance(topLeft, bottomLeft));
            // Back after a while away: start where it is now, not sliding over from where it was.
            if (!placed || Time.realtimeSinceStartup - shownAt > 0.5f && alpha <= 0.01f)
            {
                center = lastGhost = target; width = targetWidth; height = targetHeight;
                trail.Clear();
                placed = true;
            }
            shownAt = now;
            visible = true;
        }

        Vector3 speed;

        // How much the answers jump while following (raw centre step between answers) and how much the drawn centre
        // moves per frame, logged every few seconds to tune the filter.
        Vector3 lastRaw;
        float rawSq, drawnSq, statsFrom = -1;
        int rawSteps, drawnSteps;
        void Measure(Vector3 raw, float now)
        {
            if (tracked && now - shownAt < 0.2f) { rawSq += (raw - lastRaw).sqrMagnitude; rawSteps++; }
            lastRaw = raw;
            if (statsFrom < 0) statsFrom = now;
            if (now - statsFrom < 4 || rawSteps == 0) return;
            Debug.Log($"SpatialLive tracking: cue: answer step rms {Mathf.Sqrt(rawSq / rawSteps) * 1000:F1} mm x{rawSteps} (answers good {goodAnswers}, bad {badAnswers}), drawn step rms {Mathf.Sqrt(drawnSq / Mathf.Max(1, drawnSteps)) * 1000:F2} mm/frame, size {width * 100:F0} x {height * 100:F0} cm, speed {speed.magnitude:F2} m/s");
            rawSq = drawnSq = 0; rawSteps = drawnSteps = 0; statsFrom = now;
            goodAnswers = badAnswers = 0;
        }

        static float Alpha(float cutoff, float dt) { float tau = 1 / (2 * Mathf.PI * cutoff); return 1 / (1 + tau / dt); }

        // One Euro step from the last filtered centre (`target`) to `raw`, `dt` seconds after the last answer.
        Vector3 Filter(Vector3 raw, float dt)
        {
            speed = Vector3.Lerp(speed, (raw - target) / dt, Alpha(SpeedCutoff, dt));
            float cutoff = MinCutoff + Beta * speed.magnitude;
            return Vector3.Lerp(target, raw, Alpha(cutoff, dt));
        }

        // A still object stays where it is: answers within HoldRadius of the held place only nudge it (slowly, so it
        // still settles on the right spot). Past it the object has moved: the One Euro filter follows it, and it is
        // held again where it comes to rest. The speed (glow) is measured on what is drawn, so noise is not movement.
        const float HoldRadius = 0.035f, HoldSettle = 0.04f;
        Vector3 held;
        bool moving;
        Vector3 Hold(Vector3 raw, float dt)
        {
            if (!moving && Vector3.Distance(raw, held) < HoldRadius)
            {
                held += (raw - held) * HoldSettle;
                speed = Vector3.Lerp(speed, Vector3.zero, Alpha(SpeedCutoff, dt));
                return held;
            }
            moving = true;
            var next = Filter(raw, dt);
            if (speed.magnitude < MovingSpeed * 0.5f) { moving = false; held = next; }
            return next;
        }

        // The median of the last few values, per axis (`value` joins them; at most Window are kept).
        const int Window = 5;
        readonly List<Vector3> recent = new List<Vector3>();
        readonly List<float> recentWidth = new List<float>(), recentHeight = new List<float>();
        static readonly List<float> sortX = new List<float>(), sortY = new List<float>(), sortZ = new List<float>();
        static Vector3 Median(List<Vector3> values, Vector3 value)
        {
            values.Add(value);
            if (values.Count > Window) values.RemoveAt(0);
            sortX.Clear(); sortY.Clear(); sortZ.Clear();
            foreach (var v in values) { sortX.Add(v.x); sortY.Add(v.y); sortZ.Add(v.z); }
            sortX.Sort(); sortY.Sort(); sortZ.Sort();
            int m = values.Count / 2;
            return new Vector3(sortX[m], sortY[m], sortZ[m]);
        }
        static float Median(List<float> values, float value)
        {
            values.Add(value);
            if (values.Count > Window) values.RemoveAt(0);
            sortX.Clear(); sortX.AddRange(values); sortX.Sort();
            return sortX[values.Count / 2];
        }

        public void Hide() => visible = false;

        // Brackets around a still object that nothing tracks yet (a grounded answer), `width` x `height`, facing the viewer.
        public void Place(Vector3 middle, float objectWidth, float objectHeight)
        {
            target = center = lastGhost = held = middle;
            moving = false;
            targetWidth = width = objectWidth;
            targetHeight = height = objectHeight;
            placed = true;
            visible = false;
            tracked = false;
            alpha = 0; // fades in
            Anchor.SetPositionAndRotation(middle, Quaternion.identity); // now, so a card attached next hangs right
        }

        void LateUpdate()
        {
            float dt = Time.deltaTime, k = 1 - Mathf.Exp(-dt / Ease);
            alpha = Mathf.MoveTowards(alpha, visible || Persistent ? 1 : Dimmed ? DimAlpha : 0, dt / FadeSeconds);
            glow = Mathf.MoveTowards(glow, visible && Time.realtimeSinceStartup - lastMoving < StillSeconds ? 1 : 0, dt / GlowFade);
            var before = center;
            center += (target - center) * k;
            if (visible) { drawnSq += (center - before).sqrMagnitude; drawnSteps++; }
            float ks = 1 - Mathf.Exp(-dt / SizeEase);
            width += (targetWidth - width) * ks;
            height += (targetHeight - height) * ks;
            Anchor.SetPositionAndRotation(center, Quaternion.identity);
            var style = Current;
            bool showBrackets = style == Style.Both || style == Style.Brackets;
            bool showHalo = style == Style.Both || style == Style.HaloTrail;

            var viewer = Camera.main;
            var facing = viewer != null ? center - viewer.transform.position : Vector3.forward;
            var rotation = facing.sqrMagnitude > 1e-6f ? Quaternion.LookRotation(facing, Vector3.up) : Quaternion.identity;
            float size = Mathf.Max(width, height) * HaloScale + Pad * 2;

            brackets.gameObject.SetActive(showBrackets && alpha > 0);
            if (showBrackets && alpha > 0)
            {
                brackets.SetPositionAndRotation(center, rotation);
                BuildBrackets(width * 0.5f + Pad, height * 0.5f + Pad);
                Tint(brackets.GetComponent<MeshRenderer>(), BracketAlpha * alpha);
            }
            halo.gameObject.SetActive(showHalo && alpha * glow > 0);
            if (showHalo && alpha * glow > 0)
            {
                // A little behind the object, so the glow sits around it rather than over it.
                var away = facing.sqrMagnitude > 1e-6f ? facing.normalized * 0.03f : Vector3.zero;
                halo.SetPositionAndRotation(center + away, rotation);
                halo.localScale = Vector3.one * size;
                Tint(halo.GetComponent<MeshRenderer>(), HaloAlpha * alpha * glow);
                float now = Time.realtimeSinceStartup;
                if (visible && Vector3.Distance(center, lastGhost) > GhostEvery)
                {
                    trail.Add((center + away, size, now));
                    lastGhost = center;
                    if (trail.Count > Ghosts) trail.RemoveAt(0);
                }
            }
            DrawTrail(showHalo, rotation);
        }

        void DrawTrail(bool on, Quaternion rotation)
        {
            float now = Time.realtimeSinceStartup;
            trail.RemoveAll(g => now - g.born > GhostSeconds);
            for (int i = 0; i < ghosts.Count; i++)
            {
                bool active = on && i < trail.Count;
                ghosts[i].t.gameObject.SetActive(active);
                if (!active) continue;
                var g = trail[i];
                float age = (now - g.born) / GhostSeconds;
                ghosts[i].t.SetPositionAndRotation(g.at, rotation);
                ghosts[i].t.localScale = Vector3.one * g.size * (0.85f - 0.35f * age);
                Tint(ghosts[i].r, GhostAlpha * (1 - age) * alpha * glow);
            }
        }

        // Four L-shaped corners in the local XY plane, the box halfW x halfH, each arm a quarter of the shorter side.
        void BuildBrackets(float halfW, float halfH)
        {
            float arm = Mathf.Clamp(Mathf.Min(halfW, halfH) * 0.5f, 0.02f, 0.07f), t = Thickness;
            int v = 0;
            for (int sy = -1; sy <= 1; sy += 2)
                for (int sx = -1; sx <= 1; sx += 2)
                {
                    var corner = new Vector3(sx * halfW, sy * halfH);
                    // Along x, then along y, both from the corner inwards.
                    Bar(ref v, corner, corner - new Vector3(sx * arm, 0), new Vector3(0, -sy * t));
                    Bar(ref v, corner, corner - new Vector3(0, sy * arm), new Vector3(-sx * t, 0));
                }
            bracketMesh.vertices = bracketVertices;
            bracketMesh.RecalculateBounds();
        }

        void Bar(ref int v, Vector3 a, Vector3 b, Vector3 across)
        {
            bracketVertices[v++] = a; bracketVertices[v++] = b;
            bracketVertices[v++] = a + across; bracketVertices[v++] = b + across;
        }

        void Tint(MeshRenderer renderer, float a)
        {
            renderer.GetPropertyBlock(block);
            block.SetColor(BaseColorId, new Color(colour.r, colour.g, colour.b, a));
            renderer.SetPropertyBlock(block);
        }

        void OnDestroy()
        {
            if (bracketMesh != null) Destroy(bracketMesh);
            if (bracketMaterial != null) Destroy(bracketMaterial);
            if (haloMaterial != null) Destroy(haloMaterial);
        }
    }
}
