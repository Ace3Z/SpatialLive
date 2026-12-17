using System.Collections.Generic;
using SpatialLive.Positioning;
using UnityEngine;

namespace SpatialLive.Capture
{
    // Deciding whether a newly found object is one already marked in the room, so asking again ("chair" after
    // pointing at a chair) adds only the new ones instead of a second card on the same chair. RoomGrounding uses
    // PinchedMarked for a pinch (the pinch's mask against the marked objects' 3D points) and MatchAsked for an asked
    // object (its 3D points against theirs). Match is the same idea for objects placed from a photo's boxes.
    // Pure logic (no engine calls), so it can be checked without Unity.
    public static class ObjectMerge
    {
        public struct Seen
        {
            public Vector3 Centre;   // world, metres
            public Vector2 Size;     // width, height in metres
            public string Name;      // server's name; "", "object" or "<colour> object" when it had none

            public Seen(Vector3 centre, Vector2 size, string name) { Centre = centre; Size = size; Name = name; }
        }

        // Where a found object is: its 2D box from the photo stood up at the object's depth (the depth along the
        // camera axis of the surface hit through its anchor pixel). Same math for every viewpoint, so the same
        // object seen from two places lands near the same centre.
        public static Seen Place(CameraModel camera, int[] boxXywh, float depth, string name)
        {
            var centrePixel = new Vector2(boxXywh[0] + boxXywh[2] / 2f, boxXywh[1] + boxXywh[3] / 2f);
            var metres = camera.MetresPerPixel(depth);
            return new Seen(camera.WorldPointAtDepth(centrePixel, depth), new Vector2(boxXywh[2] * metres.x, boxXywh[3] * metres.y), name);
        }

        // A pixel on the object itself (the server's anchor inside the mask), else the box centre.
        public static Vector2 AnchorPixel(DetectionInstance instance)
        {
            var box = instance.bbox_xywh;
            return instance.anchor_px != null && instance.anchor_px.Length >= 2
                ? new Vector2(instance.anchor_px[0], instance.anchor_px[1]) : new Vector2(box[0] + box[2] / 2f, box[1] + box[3] / 2f);
        }

        // Centres closer than this fraction of the larger object's size are the same object...
        public const float SizeFraction = .5f;
        // ...but never further than MaxMetres apart (two chairs side by side) and always within MinMetres (small
        // things measured from two viewpoints land a few centimetres apart).
        public const float MinMetres = .15f, MaxMetres = .45f;

        public static float Tolerance(Seen a, Seen b)
        {
            float size = Mathf.Max(a.Size.magnitude, b.Size.magnitude);
            return Mathf.Clamp(size * SizeFraction, MinMetres, MaxMetres);
        }

        // Same place and names that do not contradict: equal (ignoring case and a plural s), or one of them unnamed.
        public static bool SameObject(Seen a, Seen b) =>
            Vector3.Distance(a.Centre, b.Centre) <= Tolerance(a, b) && NamesAgree(a.Name, b.Name);

        public static bool NamesAgree(string a, string b)
        {
            if (Unnamed(a) || Unnamed(b)) return true;
            return Singular(a) == Singular(b);
        }

        static bool Unnamed(string name) =>
            string.IsNullOrWhiteSpace(name) || name.Trim().ToLowerInvariant() == "object" || name.Trim().ToLowerInvariant().EndsWith(" object");

        static string Singular(string name)
        {
            string word = name.Trim().ToLowerInvariant();
            return word.Length > 3 && word.EndsWith("s") && !word.EndsWith("ss") ? word.Substring(0, word.Length - 1) : word;
        }

        // ---- pinching a marked object (RoomGrounding) ----

        // A pinch's mask is an object already marked when at least this share of the marked object's 3D points
        // that fall in the pinch's photo land inside the mask. LiveAsk accepts an outline from .2 (the best of
        // several SAM 3 instances); here it decides alone, so it asks for more.
        public const float PinchCoverage = .4f;
        // Fewer points in the photo than this say nothing (the object is mostly out of view).
        public const int PinchMinPoints = 8;
        // Points further than this behind the pinched object's far side are hidden behind it, not on it.
        public const float BehindMetres = .15f;

        // The share of `points` (a marked object's, in the world) that the photo sees inside the pinch's mask, or
        // -1 when too few of them are in the photo to tell. inMask: whether a photo pixel is in the mask.
        // farthest: the pinched object's largest depth along the camera axis (its back), or +infinity if unknown;
        // points behind it are left out, so a chair hidden behind the pinched table is not taken for the table.
        public static float PinchCover(CameraModel camera, IList<Vector3> points, System.Func<Vector2, bool> inMask, float farthest)
        {
            if (points == null) return -1;
            int seen = 0, inside = 0;
            foreach (var point in points)
            {
                if (!camera.TryProject(point, out var pixel)) continue;
                if (camera.DepthOf(point) > farthest + BehindMetres) continue;
                seen++;
                if (inMask(pixel)) inside++;
            }
            return seen < PinchMinPoints ? -1 : (float)inside / seen;
        }

        // Which of the marked objects (their points) the pinch's mask is: the one it covers most, if that reaches
        // PinchCoverage; -1 when it is a new object.
        public static int PinchedMarked(CameraModel camera, IList<IList<Vector3>> marked, System.Func<Vector2, bool> inMask, float farthest)
        {
            int best = -1;
            float bestCover = PinchCoverage;
            for (int i = 0; i < marked.Count; i++)
            {
                float cover = PinchCover(camera, marked[i], inMask, farthest);
                if (cover >= bestCover) { best = i; bestCover = cover; }
            }
            return best;
        }

        // ---- finding an object that moved while not followed (LiveAsk) ----

        // An object's colour as the server measured it on its mask (segment.py: the two likeliest colour names and
        // the median RGB). One instance is shared by an object's answers, so the colour learned when it is first
        // outlined stays with it.
        public sealed class ObjectColour
        {
            public string Name = "", Second = "";
            public int[] Rgb;
            public bool Known => !string.IsNullOrEmpty(Name) || Rgb != null && Rgb.Length == 3;

            public void Learn(DetectionInstance instance)
            {
                if (instance == null) return;
                Name = instance.color ?? "";
                Second = instance.color_top2 ?? "";
                Rgb = instance.color_rgb != null && instance.color_rgb.Length == 3 ? instance.color_rgb : null;
            }

            public static ObjectColour Of(DetectionInstance instance)
            {
                var colour = new ObjectColour();
                colour.Learn(instance);
                return colour;
            }

            public override string ToString() =>
                Known ? $"{Name}/{Second}" + (Rgb != null ? $" ({Rgb[0]},{Rgb[1]},{Rgb[2]})" : "") : "unknown";
        }

        // A candidate of another colour is another object of the same name (the blue mug, not the red one).
        public const float MinColourSimilarity = .5f;
        // RGB this far apart (Euclidean, 0-255 per channel) counts as no likeness; indoor light shifts it a lot.
        public const float RgbApart = 160;
        // Candidates within this much colour likeness of the best are as good; the nearest to last seen wins.
        public const float ColourTie = .1f;

        // 0 to 1. Names: the same first name 1, one's first the other's second .6, else 0. RGB: 1 at the same colour
        // down to 0 at RgbApart. Both halves when both have RGB, else the names alone.
        public static float ColourSimilarity(ObjectColour a, ObjectColour b)
        {
            if (a == null || b == null || !a.Known || !b.Known) return 0;
            float names = a.Name == b.Name ? 1 : a.Name == b.Second || a.Second == b.Name ? .6f : 0;
            if (a.Rgb == null || b.Rgb == null) return names;
            float dr = a.Rgb[0] - b.Rgb[0], dg = a.Rgb[1] - b.Rgb[1], db = a.Rgb[2] - b.Rgb[2];
            float rgb = Mathf.Clamp01(1 - Mathf.Sqrt(dr * dr + dg * dg + db * db) / RgbApart);
            return .5f * names + .5f * rgb;
        }

        // Which candidate is the moved object: the likest in colour (at least MinColourSimilarity), and of those
        // within ColourTie of it the nearest to where it was last seen. -1 when none is alike enough.
        public static int PickMoved(IList<float> similarity, IList<float> distance)
        {
            float best = -1;
            for (int i = 0; i < similarity.Count; i++) if (similarity[i] >= MinColourSimilarity) best = Mathf.Max(best, similarity[i]);
            if (best < 0) return -1;
            int pick = -1;
            for (int i = 0; i < similarity.Count; i++)
                if (similarity[i] >= best - ColourTie && similarity[i] >= MinColourSimilarity && (pick < 0 || distance[i] < distance[pick])) pick = i;
            return pick;
        }

        // For each found object, the index of the marked one it is, or -1 if it is new. Two found objects never
        // claim the same marked one: pairs are taken nearest first, so one that loses a marked object to a nearer
        // claim can still take another.
        public static int[] Match(IList<Seen> marked, IList<Seen> found)
        {
            var pairs = new List<(int f, int m, float score)>();
            for (int f = 0; f < found.Count; f++)
                for (int m = 0; m < marked.Count; m++)
                    if (SameObject(marked[m], found[f])) pairs.Add((f, m, -Vector3.Distance(marked[m].Centre, found[f].Centre)));
            return Assign(found.Count, pairs);
        }

        // One-to-one: the best-scored pairs first, each found and each marked object used once.
        static int[] Assign(int foundCount, List<(int f, int m, float score)> pairs)
        {
            var result = new int[foundCount];
            for (int f = 0; f < foundCount; f++) result[f] = -1;
            pairs.Sort((a, b) => b.score.CompareTo(a.score));
            var taken = new HashSet<int>();
            foreach (var (f, m, _) in pairs)
            {
                if (result[f] >= 0 || taken.Contains(m)) continue;
                result[f] = m;
                taken.Add(m);
            }
            return result;
        }

        // ---- asking for an object already marked (RoomGrounding) ----

        // An answer's 3D points and a marked object's are near where they are within NearMetres of each other (one
        // voxel of the server's 5 cm fused points: the neighbouring voxels count, so up to about 2 voxels apart).
        public const float NearMetres = .05f;
        // An answer is a marked object when at least this share of the smaller point set lies near the other: a
        // second view of an object usually sees a different part of it, so the smaller one is compared.
        public const float AskedOverlap = .3f;

        public struct Asked
        {
            public IList<Vector3> Points; // world, metres
            public string Name;
            public Asked(IList<Vector3> points, string name) { Points = points; Name = name; }
        }

        // The share of the smaller of a and b that lies near the other (0 when either is empty).
        public static float Overlap(IList<Vector3> a, IList<Vector3> b)
        {
            if (a == null || b == null || a.Count == 0 || b.Count == 0) return 0;
            if (a.Count > b.Count) (a, b) = (b, a);
            var cells = new HashSet<Vector3Int>();
            foreach (var p in b) cells.Add(Cell(p));
            int near = 0;
            foreach (var p in a)
            {
                var c = Cell(p);
                bool hit = false;
                for (int x = -1; x <= 1 && !hit; x++)
                    for (int y = -1; y <= 1 && !hit; y++)
                        for (int z = -1; z <= 1 && !hit; z++)
                            hit = cells.Contains(new Vector3Int(c.x + x, c.y + y, c.z + z));
                if (hit) near++;
            }
            return (float)near / a.Count;
        }

        static Vector3Int Cell(Vector3 p) =>
            new Vector3Int(Mathf.FloorToInt(p.x / NearMetres), Mathf.FloorToInt(p.y / NearMetres), Mathf.FloorToInt(p.z / NearMetres));

        // The box of a point set as a Seen, so the centre rule (SameObject) applies to answers too.
        public static Seen SeenOf(Asked a)
        {
            var lo = Vector3.positiveInfinity; var hi = Vector3.negativeInfinity;
            foreach (var p in a.Points) { lo = Vector3.Min(lo, p); hi = Vector3.Max(hi, p); }
            var size = hi - lo;
            return new Seen((lo + hi) / 2, new Vector2(Mathf.Max(size.x, size.z), size.y), a.Name);
        }

        // Whether an answer is a marked object, and how sure: names that agree (NamesAgree), and either their points
        // overlap (at least AskedOverlap) or their centres are within Tolerance (SameObject; for sparse answers the
        // voxels miss). overlap is returned for the log.
        public static bool SameAsked(Asked marked, Asked found, out float overlap)
        {
            overlap = Overlap(marked.Points, found.Points);
            if (!NamesAgree(marked.Name, found.Name)) return false;
            if (overlap >= AskedOverlap) return true;
            return marked.Points.Count > 0 && found.Points.Count > 0 && SameObject(SeenOf(marked), SeenOf(found));
        }

        // For each found object of an answer, the index of the marked one it is, or -1 if it is new; overlaps[f] is
        // its overlap with that one (0 when new). The largest overlap claims first, then the nearest centre, so of
        // two answers on one marked object only the better takes it.
        public static int[] MatchAsked(IList<Asked> marked, IList<Asked> found, out float[] overlaps)
        {
            var pairs = new List<(int f, int m, float score)>();
            var overlapOf = new Dictionary<(int, int), float>();
            for (int f = 0; f < found.Count; f++)
                for (int m = 0; m < marked.Count; m++)
                {
                    if (!SameAsked(marked[m], found[f], out float overlap)) continue;
                    overlapOf[(f, m)] = overlap;
                    // overlap first; the centre distance (under 100 m) only breaks ties between equal overlaps
                    float distance = Vector3.Distance(SeenOf(marked[m]).Centre, SeenOf(found[f]).Centre);
                    pairs.Add((f, m, overlap * 10000 - Mathf.Min(distance, 100)));
                }
            var result = Assign(found.Count, pairs);
            overlaps = new float[found.Count];
            for (int f = 0; f < found.Count; f++) overlaps[f] = result[f] >= 0 ? overlapOf[(f, result[f])] : 0;
            return result;
        }
    }
}
