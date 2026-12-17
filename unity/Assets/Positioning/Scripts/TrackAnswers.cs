using System.Collections.Generic;
using UnityEngine;

namespace SpatialLive.Positioning
{
    // Which live tracking answers to trust for where an object was last seen. The last answers before an object
    // leaves the view are the worst: a mask cut by the image edge shifts the box centre, depth inside a partial mask
    // hits the background, and the tracker may slip onto a neighbour just before it loses the object. So "last seen"
    // is the median of the last few good answers, not the final answer.
    // Pure logic (no engine calls), so it can be checked without Unity.
    public static class TrackAnswers
    {
        // EdgeTAM's object score is a logit: present needs > 0, and the server keeps a mask in its memory from 4
        // (STAY_SCORE of the EdgeTAM tracker). 2 is between: sure enough to place it, not as strict as the memory.
        public const float MinScore = 2f;
        // A box this close to the image border (share of the width or height) may be cut by it.
        public const float EdgeMargin = .03f;
        // A mask much smaller or larger than the recent good ones is a partial view or a slip onto something else.
        public const float AreaLow = .6f, AreaHigh = 1.6f;

        // Good: present, sure, clear of the border and about as large as recently. why names the first reason it is
        // not ("absent", "score", "edge", "area"), empty when good. bbox is x, y, w, h in the label image, which is
        // width x height. medianArea 0: no recent good answers to compare with.
        public static bool Good(bool present, float score, int[] bbox, int width, int height, int area, float medianArea, out string why)
        {
            why = "";
            if (!present) { why = "absent"; return false; }
            if (score < MinScore) { why = "score"; return false; }
            if (bbox == null || bbox.Length < 4) { why = "no box"; return false; }
            float mx = width * EdgeMargin, my = height * EdgeMargin;
            if (bbox[0] < mx || bbox[1] < my || bbox[0] + bbox[2] > width - mx || bbox[1] + bbox[3] > height - my) { why = "edge"; return false; }
            if (medianArea > 0 && (area < AreaLow * medianArea || area > AreaHigh * medianArea)) { why = "area"; return false; }
            return true;
        }
    }

    // The mask areas of recent good answers, for TrackAnswers.Good. Walking up to an object really makes it larger in
    // the image: after ResetAfter answers in a row rejected for their area alone, it starts again from them.
    public sealed class AreaHistory
    {
        const int Window = 9, ResetAfter = 8;
        readonly List<float> areas = new List<float>();
        readonly List<float> sorted = new List<float>();
        int areaRejects;

        public float Median
        {
            get
            {
                if (areas.Count == 0) return 0;
                sorted.Clear(); sorted.AddRange(areas); sorted.Sort();
                return sorted[sorted.Count / 2];
            }
        }

        public void Judged(int area, bool good, string why)
        {
            if (good) { Add(area); areaRejects = 0; return; }
            if (why != "area") return;
            if (++areaRejects < ResetAfter) return;
            areas.Clear();
            Add(area);
            areaRejects = 0;
        }

        void Add(float area)
        {
            areas.Add(area);
            if (areas.Count > Window) areas.RemoveAt(0);
        }

        public void Clear() { areas.Clear(); areaRejects = 0; }
    }

    // The tracked object's depth per answer, with jumps left out. Depth sampled through a mask can hit what is
    // behind a small or clear object (a mouse's centre can step 4-10 cm per answer, a bottle's tens of cm). A depth more than JumpMetres off the recent median is not used, unless the 2D box also moved by
    // more than BoxMoveShare of its size since the last answer (the object really moved), or GiveIn answers in a row
    // say so (it moved straight towards or away from the camera).
    public sealed class DepthFilter
    {
        public const float JumpMetres = .2f, BoxMoveShare = .1f;
        const int Window = 9, MinHistory = 3, GiveIn = 3; // 3 answers ~ 0.12 s: a real depth change is taken quickly
        readonly List<float> depths = new List<float>(), sorted = new List<float>();
        int[] lastBox;
        int rejectsInRow;
        // Depths left out since the caller last reset it (for the stats line).
        public int Rejected;

        float Median
        {
            get
            {
                sorted.Clear(); sorted.AddRange(depths); sorted.Sort();
                return sorted.Count == 0 ? float.NaN : sorted[sorted.Count / 2];
            }
        }

        // depth: this answer's (NaN when nothing hit); box: its 2D box (x, y, w, h). Returns the depth to use, NaN
        // when none is known yet.
        public float Next(float depth, int[] box)
        {
            bool moved = lastBox != null && box != null && box.Length >= 4 &&
                         Vector2.Distance(Centre(box), Centre(lastBox)) > BoxMoveShare * Mathf.Max(lastBox[2], lastBox[3]);
            if (box != null && box.Length >= 4) lastBox = (int[])box.Clone();
            if (float.IsNaN(depth)) return Median;
            float median = Median;
            bool jump = depths.Count >= MinHistory && Mathf.Abs(depth - median) > JumpMetres;
            if (jump && !moved && rejectsInRow < GiveIn - 1) { rejectsInRow++; Rejected++; return median; }
            // A real move to a new depth: start the history from it, or the next still answers would look like jumps.
            if (jump) depths.Clear();
            rejectsInRow = 0;
            depths.Add(depth);
            if (depths.Count > Window) depths.RemoveAt(0);
            return depth;
        }

        public void Clear() { depths.Clear(); lastBox = null; rejectsInRow = 0; }

        static Vector2 Centre(int[] box) => new Vector2(box[0] + box[2] * .5f, box[1] + box[3] * .5f);
    }

    // Where a tracked object was last seen: the per-axis median of the last Window good answers' world centres and
    // sizes, and when. Origin is the same median over the first Window good answers since Clear (where this tracking
    // began), so how far the object moved while tracked is Centre - Origin, free of the offset between a tracked
    // box's centre and the object's 3D points.
    public sealed class LastSeen
    {
        public const int Window = 5;
        readonly List<Vector3> centres = new List<Vector3>(), first = new List<Vector3>();
        readonly List<Vector2> sizes = new List<Vector2>();
        static readonly List<float> sortA = new List<float>(), sortB = new List<float>(), sortC = new List<float>();

        // Good answers since Clear.
        public int Good { get; private set; }
        // When the newest good answer came (the caller's clock), or -1.
        public float At { get; private set; } = -1;
        public bool Known => centres.Count > 0;
        public Vector3 Centre => Median(centres);
        public Vector3 Origin => Median(first);
        public Vector2 Size
        {
            get
            {
                if (sizes.Count == 0) return Vector2.zero;
                sortA.Clear(); sortB.Clear();
                foreach (var s in sizes) { sortA.Add(s.x); sortB.Add(s.y); }
                sortA.Sort(); sortB.Sort();
                return new Vector2(sortA[sizes.Count / 2], sortB[sizes.Count / 2]);
            }
        }
        // How far the kept centres lie from their median, at most: small when the last good answers agree.
        public float Spread
        {
            get
            {
                if (centres.Count == 0) return 0;
                var middle = Centre;
                float most = 0;
                foreach (var c in centres) most = Mathf.Max(most, Vector3.Distance(c, middle));
                return most;
            }
        }

        public void Add(Vector3 centre, Vector2 size, float time)
        {
            centres.Add(centre);
            sizes.Add(size);
            if (centres.Count > Window) { centres.RemoveAt(0); sizes.RemoveAt(0); }
            if (first.Count < Window) first.Add(centre);
            Good++;
            At = time;
        }

        public void Clear()
        {
            centres.Clear(); sizes.Clear(); first.Clear();
            Good = 0;
            At = -1;
        }

        static Vector3 Median(List<Vector3> values)
        {
            if (values.Count == 0) return Vector3.zero;
            sortA.Clear(); sortB.Clear(); sortC.Clear();
            foreach (var v in values) { sortA.Add(v.x); sortB.Add(v.y); sortC.Add(v.z); }
            sortA.Sort(); sortB.Sort(); sortC.Sort();
            int m = values.Count / 2;
            return new Vector3(sortA[m], sortB[m], sortC[m]);
        }
    }
}
