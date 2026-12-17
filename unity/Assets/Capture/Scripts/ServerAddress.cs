using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace SpatialLive.Capture
{
    // Where the servers are reached. By default at 127.0.0.1 (a cable: adb reverse to the computer, ssh on to the GPU
    // machine). Over Wi-Fi, tools/quest_link.sh writes persistentDataPath/server-address.txt, one line per port:
    // "8000 192.168.1.20:8002" sends what was meant for 127.0.0.1:8000 straight to that computer over the network,
    // without adb in the way (adb carries every request over one connection, so one large upload holds up the rest).
    // The script refreshes the file every few seconds; one older than FreshSeconds (the script stopped, the computer
    // left) is ignored, and the app falls back to 127.0.0.1.
    public static class ServerAddress
    {
        const string FileName = "server-address.txt";
        const float CheckSeconds = 2, FreshSeconds = 30;

        static string path;
        static float checkedAt = float.NegativeInfinity;
        static readonly Dictionary<int, string> routes = new Dictionary<int, string>();
        static string described = "";

        // `url` with a 127.0.0.1 (or localhost) port that has a route sent there instead; else `url` as it is.
        // Call from the main thread (persistentDataPath).
        public static string Rewrite(string url)
        {
            Refresh();
            if (routes.Count == 0 || string.IsNullOrEmpty(url) || !Uri.TryCreate(url, UriKind.Absolute, out var uri) || !uri.IsLoopback)
                return url;
            if (!routes.TryGetValue(uri.Port, out var target)) return url;
            int at = url.IndexOf(uri.Authority, StringComparison.OrdinalIgnoreCase);
            return at < 0 ? url : url.Substring(0, at) + target + url.Substring(at + uri.Authority.Length);
        }

        static void Refresh()
        {
            float now = Time.realtimeSinceStartup;
            if (now - checkedAt < CheckSeconds) return;
            checkedAt = now;
            if (path == null) path = Path.Combine(Application.persistentDataPath, FileName);
            routes.Clear();
            try
            {
                if (File.Exists(path) && (DateTime.UtcNow - File.GetLastWriteTimeUtc(path)).TotalSeconds < FreshSeconds)
                    foreach (var line in File.ReadAllLines(path))
                    {
                        var parts = line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                        if (parts.Length == 2 && int.TryParse(parts[0], out int port) && parts[1].Contains(":")) routes[port] = parts[1];
                    }
            }
            catch (Exception exception) { Debug.LogWarning("SpatialLive server address: " + exception.Message); }
            var listed = new List<string>();
            foreach (var route in routes) listed.Add($"{route.Key} -> {route.Value}");
            string description = routes.Count == 0 ? "127.0.0.1 (cable or adb)" : string.Join(", ", listed);
            if (description != described) Debug.Log("SpatialLive server address: " + description);
            described = description;
        }
    }
}
