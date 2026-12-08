using System;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

/// <summary>
/// Receives the controlled server's timestamped JPEG stream and exposes
/// live resolution, FPS, latency, and native/SR switching to the UI.
/// </summary>
public sealed class StereoTcpTextureTelemetry : MonoBehaviour
{
    [SerializeField] private Renderer targetRenderer;
    [SerializeField] private string serverHost = "127.0.0.1";
    [SerializeField, Min(1)] private int port = 5050;
    [SerializeField, Min(1024)] private int maxJpegBytes = 32 * 1024 * 1024;
    [SerializeField] private bool startWithSuperResolution = false;
    [SerializeField] private bool flipY = false;

    // Keep exactly one pending frame. Processing a backlog creates latency.
    private readonly object frameLock = new object();
    private ReceivedFrame pendingFrame;
    private bool hasPendingFrame;

    private readonly object sendLock = new object();
    private volatile bool running;
    private volatile bool requestedSr;
    private volatile TcpClient client;
    private volatile NetworkStream stream;
    private Thread receiveThread;

    private Texture2D texture;
    private Material targetMaterial;
    private float lastFrameTime = -1f;
    private float smoothedFps;

    private static readonly byte[] SrCommand = Encoding.ASCII.GetBytes("MODE SR\n");
    private static readonly byte[] NativeCommand = Encoding.ASCII.GetBytes("MODE NATIVE\n");

    public int CombinedWidth => texture == null ? 0 : texture.width;
    public int CombinedHeight => texture == null ? 0 : texture.height;
    public int EyeWidth => CombinedWidth / 2;
    public int EyeHeight => CombinedHeight;
    public float Fps => smoothedFps;
    public float LatencyMs { get; private set; }
    public bool SuperResolutionEnabled => requestedSr;
    public bool IsConnected => stream != null;
    public long ReceivedFrameCount => Interlocked.Read(ref receivedFrameCount);
    public long DisplayedFrameCount => Interlocked.Read(ref displayedFrameCount);
    public long ReplacedPendingFrameCount => Interlocked.Read(ref replacedPendingFrameCount);
    public long DecodeFailureCount => Interlocked.Read(ref decodeFailureCount);
    public int NativeCombinedWidth { get; private set; }
    public int NativeCombinedHeight { get; private set; }

    private long receivedFrameCount;
    private long displayedFrameCount;
    private long replacedPendingFrameCount;
    private long decodeFailureCount;

    public float CurrentResolutionScale
    {
        get
        {
            if (NativeCombinedWidth <= 0 || NativeCombinedHeight <= 0)
                return 0f;
            return Mathf.Min(
                (float)CombinedWidth / NativeCombinedWidth,
                (float)CombinedHeight / NativeCombinedHeight);
        }
    }

    private readonly struct ReceivedFrame
    {
        public readonly byte[] Jpeg;
        public readonly long CaptureTimeMs;

        public ReceivedFrame(byte[] jpeg, long captureTimeMs)
        {
            Jpeg = jpeg;
            CaptureTimeMs = captureTimeMs;
        }
    }

    private void Start()
    {
        Application.runInBackground = true;
        Application.targetFrameRate = 72;

        if (targetRenderer == null)
            targetRenderer = GetComponent<Renderer>();
        if (targetRenderer == null)
        {
            Debug.LogError("StereoTcpTextureTelemetry requires a target Renderer.", this);
            enabled = false;
            return;
        }

        port = Mathf.Clamp(port, 1, 65535);
        if (string.IsNullOrWhiteSpace(serverHost))
            serverHost = "127.0.0.1";
        serverHost = serverHost.Trim();
        maxJpegBytes = Mathf.Max(1024, maxJpegBytes);
        requestedSr = startWithSuperResolution;

        texture = new Texture2D(2, 2, TextureFormat.RGB24, false)
        {
            wrapMode = TextureWrapMode.Clamp,
            filterMode = FilterMode.Bilinear,
            anisoLevel = 0
        };

        // Access material once. Repeated Renderer.material access can create
        // unnecessary material instances and allocations.
        targetMaterial = targetRenderer.material;
        targetMaterial.mainTexture = texture;
        ApplyMaterialSettings();

        running = true;
        receiveThread = new Thread(ReceiveLoop)
        {
            IsBackground = true,
            Name = "stereo-jpeg-receiver"
        };
        receiveThread.Start();
    }

    private void Update()
    {
        ReceivedFrame newest;
        lock (frameLock)
        {
            if (!hasPendingFrame)
                return;

            newest = pendingFrame;
            pendingFrame = default;
            hasPendingFrame = false;
        }

        if (!texture.LoadImage(newest.Jpeg, markNonReadable: true))
        {
            Interlocked.Increment(ref decodeFailureCount);
            return;
        }

        Interlocked.Increment(ref displayedFrameCount);

        // A mode command and one already-encoded frame can cross in flight.
        // Keep the smallest native dimensions observed so a transient SR
        // frame cannot become the native comparison baseline.
        if (!requestedSr &&
            (NativeCombinedWidth <= 0 ||
             texture.width <= NativeCombinedWidth ||
             texture.height <= NativeCombinedHeight))
        {
            NativeCombinedWidth = texture.width;
            NativeCombinedHeight = texture.height;
        }

        long nowMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        LatencyMs = Mathf.Max(0f, nowMs - newest.CaptureTimeMs);

        float now = Time.unscaledTime;
        if (lastFrameTime >= 0f)
        {
            float elapsed = Mathf.Max(0.0001f, now - lastFrameTime);
            float instantFps = 1f / elapsed;
            float smoothing = 1f - Mathf.Exp(-8f * elapsed);
            smoothedFps = smoothedFps <= 0f
                ? instantFps
                : Mathf.Lerp(smoothedFps, instantFps, smoothing);
        }
        lastFrameTime = now;
    }

    public void SetSuperResolution(bool enabled)
    {
        bool changed = requestedSr != enabled;
        requestedSr = enabled;
        if (changed)
            SendModeCommand(enabled);
    }

    public void ToggleSuperResolution()
    {
        SetSuperResolution(!requestedSr);
    }

    private void ApplyMaterialSettings()
    {
        if (targetMaterial == null)
            return;

        if (targetMaterial.HasProperty("_FlipY"))
            targetMaterial.SetFloat("_FlipY", flipY ? 1f : 0f);
        if (targetMaterial.HasProperty("_NativeFlipY"))
            targetMaterial.SetFloat("_NativeFlipY", 0f);
        if (targetMaterial.HasProperty("_NativeBgr"))
            targetMaterial.SetFloat("_NativeBgr", 0f);
    }

    private void SendModeCommand(bool enabled)
    {
        byte[] command = enabled ? SrCommand : NativeCommand;
        try
        {
            lock (sendLock)
            {
                NetworkStream activeStream = stream;
                if (activeStream == null || !activeStream.CanWrite)
                    return;
                activeStream.Write(command, 0, command.Length);
                // NetworkStream.Flush is a no-op; avoiding it removes an
                // unnecessary call while TCP_NODELAY keeps mode changes prompt.
            }
        }
        catch (Exception) when (running)
        {
            // ReceiveLoop will reconnect and resend the current requested mode.
        }
    }

    private void ReceiveLoop()
    {
        while (running)
        {
            TcpClient connectedClient = null;
            NetworkStream connectedStream = null;
            try
            {
                connectedClient = new TcpClient();
                connectedClient.ReceiveBufferSize = 4 * 1024 * 1024;
                connectedClient.Connect(serverHost, port);
                connectedClient.NoDelay = true;

                connectedStream = connectedClient.GetStream();
                client = connectedClient;
                stream = connectedStream;
                SendModeCommand(requestedSr);

                // Reuse the protocol header buffer for every frame.
                byte[] header = new byte[12];
                while (running)
                {
                    ReadExactly(connectedStream, header, 0, header.Length);
                    uint jpegLength = ReadUInt32LittleEndian(header, 0);
                    long captureTimeMs = ReadInt64LittleEndian(header, 4);

                    if (jpegLength == 0 || jpegLength > (uint)maxJpegBytes)
                        throw new InvalidDataException("Invalid JPEG length received.");

                    int byteCount = checked((int)jpegLength);
                    byte[] jpeg = new byte[byteCount];
                    ReadExactly(connectedStream, jpeg, 0, byteCount);

                    lock (frameLock)
                    {
                        // Replacing the pending frame intentionally drops an
                        // old compressed frame instead of adding latency.
                        if (hasPendingFrame)
                            Interlocked.Increment(ref replacedPendingFrameCount);
                        pendingFrame = new ReceivedFrame(jpeg, captureTimeMs);
                        hasPendingFrame = true;
                        Interlocked.Increment(ref receivedFrameCount);
                    }
                }
            }
            catch (Exception)
            {
                // The server may still be starting or may have restarted.
            }
            finally
            {
                lock (sendLock)
                {
                    if (ReferenceEquals(stream, connectedStream))
                        stream = null;
                }

                if (ReferenceEquals(client, connectedClient))
                    client = null;

                connectedStream?.Close();
                connectedClient?.Close();

                if (running)
                    Thread.Sleep(250);
            }
        }
    }

    private static void ReadExactly(NetworkStream input, byte[] buffer, int offset, int count)
    {
        while (count > 0)
        {
            int read = input.Read(buffer, offset, count);
            if (read <= 0)
                throw new EndOfStreamException("The stereo stream ended.");
            offset += read;
            count -= read;
        }
    }

    private static uint ReadUInt32LittleEndian(byte[] buffer, int offset)
    {
        return (uint)(
            buffer[offset]
            | (buffer[offset + 1] << 8)
            | (buffer[offset + 2] << 16)
            | (buffer[offset + 3] << 24));
    }

    private static long ReadInt64LittleEndian(byte[] buffer, int offset)
    {
        ulong value = 0;
        for (int i = 0; i < 8; i++)
            value |= (ulong)buffer[offset + i] << (8 * i);
        return unchecked((long)value);
    }

    private void OnDestroy()
    {
        running = false;
        stream?.Close();
        client?.Close();

        if (receiveThread != null && receiveThread.IsAlive)
            receiveThread.Join(1000);

        if (texture != null)
            Destroy(texture);
    }
}
