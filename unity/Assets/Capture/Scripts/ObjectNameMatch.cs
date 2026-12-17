using System;
using System.Collections.Generic;

namespace SpatialLive.Capture
{
    // How alike two object names are, 0..1, for finding a past object by what the user says or types: "chai" is the
    // chair, "chiar" too, "the red mug" is the mug, "lamp" is not the chair. Letter bigrams and trigrams of the whole
    // name (Dice), and of its head noun (the last word), and the typos (swapped letters too) between the head nouns, so
    // a colour or a typo costs a little, a different thing everything.
    public static class ObjectNameMatch
    {
        // At least this: offered as the past object ("the chair from before?").
        public const float Suggest = .66f; // "chai", "chiar" and "kettel" are; "bottle" for the kettle (.63) is not
        // At least this: listed when searching.
        public const float Listed = .35f;

        static readonly string[] Leads = { "the ", "a ", "an ", "my ", "your ", "our ", "this ", "that ", "some " };

        public static string Normalise(string name)
        {
            var text = (name ?? "").Trim().ToLowerInvariant().TrimEnd('.', '!', '?', ',');
            foreach (var lead in Leads)
                if (text.StartsWith(lead)) { text = text.Substring(lead.Length); break; }
            // Plurals: "chairs" is a chair, "glasses" stays.
            if (text.EndsWith("s") && !text.EndsWith("ss") && text.Length > 3) text = text.Substring(0, text.Length - 1);
            return text.Trim();
        }

        public static float Score(string said, string name)
        {
            string a = Normalise(said), b = Normalise(name);
            if (a.Length == 0 || b.Length == 0) return 0;
            if (a == b) return 1;
            float whole = Alike(a, b);
            float head = Alike(Head(a), Head(b));
            // One name inside the other ("chair" and "office chair"): the same kind of thing.
            float inside = (" " + b + " ").Contains(" " + a + " ") || (" " + a + " ").Contains(" " + b + " ") ? .9f : 0;
            float typo = .95f * Typos(Head(a), Head(b));
            return Math.Max(Math.Max(whole, typo), Math.Max(.9f * head, inside));
        }

        // 1 - edits / length, where swapping two neighbouring letters is one edit (Damerau-Levenshtein, restricted).
        static float Typos(string a, string b)
        {
            int n = a.Length, m = b.Length;
            if (n == 0 || m == 0) return 0;
            var d = new int[n + 1, m + 1];
            for (int i = 0; i <= n; i++) d[i, 0] = i;
            for (int j = 0; j <= m; j++) d[0, j] = j;
            for (int i = 1; i <= n; i++)
                for (int j = 1; j <= m; j++)
                {
                    int cost = a[i - 1] == b[j - 1] ? 0 : 1;
                    d[i, j] = Math.Min(Math.Min(d[i - 1, j] + 1, d[i, j - 1] + 1), d[i - 1, j - 1] + cost);
                    if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) d[i, j] = Math.Min(d[i, j], d[i - 2, j - 2] + 1);
                }
            return 1 - (float)d[n, m] / Math.Max(n, m);
        }

        static string Head(string text)
        {
            int space = text.LastIndexOf(' ');
            return space < 0 ? text : text.Substring(space + 1);
        }

        // Dice of bigrams and trigrams, padded so the first and last letters count.
        static float Alike(string a, string b) => (Dice(a, b, 2) + Dice(a, b, 3)) / 2;

        static float Dice(string a, string b, int n)
        {
            var x = Grams(" " + a + " ", n);
            var y = Grams(" " + b + " ", n);
            if (x.Count == 0 || y.Count == 0) return 0;
            int common = 0;
            var left = new List<string>(y);
            foreach (var g in x)
            {
                int i = left.IndexOf(g);
                if (i >= 0) { common++; left.RemoveAt(i); }
            }
            return 2f * common / (x.Count + y.Count);
        }

        static List<string> Grams(string text, int n)
        {
            var grams = new List<string>();
            for (int i = 0; i + n <= text.Length; i++) grams.Add(text.Substring(i, n));
            return grams;
        }
    }
}
