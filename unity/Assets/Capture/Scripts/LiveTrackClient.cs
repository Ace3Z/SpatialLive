using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

namespace SpatialLive.Capture
{
    // The server's ws /v1/track (server/live.py): start on a /v1/segment answer, then send numbered JPEG
    // frames and read one answer per frame, in order; objects can be added and removed between frames. Sending and receiving run off the main
    // thread; answers wait in a queue for the main thread.
    public sealed class LiveTrackClient : IDisposable
    {
        [Serializable] sealed class StartWire { public string request_id; public int[] instance_ids; }
        [Serializable] sealed class AddWire { public string type = "add"; public string request_id; public int instance_id; public int id; }
        [Serializable] sealed class RemoveWire { public string type = "remove"; public int id; }

        readonly ClientWebSocket socket = new ClientWebSocket();
        readonly CancellationTokenSource cancel = new CancellationTokenSource();
        readonly SemaphoreSlim sending = new SemaphoreSlim(1, 1);
        readonly ConcurrentQueue<string> answers = new ConcurrentQueue<string>();

        public volatile string Failure = "";
        public bool Open => socket.State == WebSocketState.Open && Failure.Length == 0;

        // http://host:port/v1/segment -> ws://host:port/v1/track, so the same tunnel carries both.
        public static Uri TrackUri(string segmentEndpoint)
        {
            var segment = new Uri(segmentEndpoint);
            return new UriBuilder(segment) { Scheme = segment.Scheme == "https" ? "wss" : "ws", Path = "/v1/track" }.Uri;
        }

        // Connects and sends the start message; the server's "started" answer arrives in the queue.
        public async Task Start(Uri uri, string requestId, int[] instanceIds)
        {
            try
            {
                await socket.ConnectAsync(uri, cancel.Token).ConfigureAwait(false);
                var start = JsonUtility.ToJson(new StartWire { request_id = requestId, instance_ids = instanceIds });
                await Send(Encoding.UTF8.GetBytes(start), WebSocketMessageType.Text).ConfigureAwait(false);
                _ = Task.Run(Receive);
            }
            catch (Exception exception) { Fail("Live tracking could not connect: " + exception.Message); }
        }

        public Task SendFrame(uint frameNumber, byte[] jpeg)
        {
            var message = new byte[4 + jpeg.Length];
            BitConverter.TryWriteBytes(new Span<byte>(message, 0, 4), frameNumber);
            if (!BitConverter.IsLittleEndian) Array.Reverse(message, 0, 4);
            Buffer.BlockCopy(jpeg, 0, message, 4, jpeg.Length);
            return Send(message, WebSocketMessageType.Binary);
        }

        // Follow instance `instanceId` of the answer `requestId` too, as `id` (or instead, when `id` is followed already);
        // the server answers "added" (or "add_failed"). Only after "started".
        public Task Add(string requestId, int instanceId, int id) =>
            Send(Encoding.UTF8.GetBytes(JsonUtility.ToJson(new AddWire { request_id = requestId, instance_id = instanceId, id = id })), WebSocketMessageType.Text);

        // Stop following `id`; the server answers "removed" (or "remove_failed"). Only after "started".
        public Task Remove(int id) =>
            Send(Encoding.UTF8.GetBytes(JsonUtility.ToJson(new RemoveWire { id = id })), WebSocketMessageType.Text);

        public bool TryReceive(out string json) => answers.TryDequeue(out json);

        async Task Send(byte[] message, WebSocketMessageType type)
        {
            await sending.WaitAsync(cancel.Token).ConfigureAwait(false);
            try { await socket.SendAsync(new ArraySegment<byte>(message), type, true, cancel.Token).ConfigureAwait(false); }
            catch (Exception exception) { Fail("Live tracking send failed: " + exception.Message); }
            finally { sending.Release(); }
        }

        async Task Receive()
        {
            var buffer = new byte[64 * 1024];
            using var message = new MemoryStream();
            try
            {
                while (!cancel.IsCancellationRequested)
                {
                    var part = await socket.ReceiveAsync(new ArraySegment<byte>(buffer), cancel.Token).ConfigureAwait(false);
                    if (part.MessageType == WebSocketMessageType.Close) { Fail("The server ended live tracking."); return; }
                    message.Write(buffer, 0, part.Count);
                    if (!part.EndOfMessage) continue;
                    if (part.MessageType == WebSocketMessageType.Text)
                        answers.Enqueue(Encoding.UTF8.GetString(message.GetBuffer(), 0, (int)message.Length));
                    message.SetLength(0);
                }
            }
            catch (OperationCanceledException) { }
            catch (Exception exception) { Fail("Live tracking connection lost: " + exception.Message); }
        }

        void Fail(string message)
        {
            if (Failure.Length == 0 && !cancel.IsCancellationRequested) Failure = message;
        }

        public void Dispose()
        {
            cancel.Cancel();
            // Closing politely would wait for the server; dropping the socket ends the session there too.
            socket.Abort();
            socket.Dispose();
        }
    }
}
