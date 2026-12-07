using System;
using System.Collections.Generic;
using System.Net.Sockets;
using System.Threading;
using UnityEngine;

/// <summary>
/// Receives length-prefixed JPEG stereo frames from the Python sender.
/// Attach this component to the Quad or MeshRenderer using the stereo shader.
///
/// This version keeps one newest-frame slot instead of an ever-growing queue.
/// It therefore drops stale frames immediately, which is the correct behavior
/// for teleoperation and avoids a large managed-memory backlog.
/// </summary>
public sealed class StereoTcpTexture : MonoBehaviour
{
    [SerializeField] private Renderer targetRenderer;
    [SerializeField] private int port = 5050;
    [SerializeField] private int maxJpegBytes = 8 * 1024 * 1024;
    [SerializeField] private int reconnectDelayMs = 100;

    private static readonly int MainTexId = Shader.PropertyToID("_MainTex");
    private const int MaxCachedExactBuffers = 4;

    private readonly object bufferPoolLock = new object();
    private readonly Dictionary<int, byte[]> exactBufferCache = new Dictionary<int, byte[]>();

    private int running;
    private Thread receiveThread;
    private TcpClient client;
    private byte[] latestJpeg;
    private Texture2D texture;
    private MaterialPropertyBlock propertyBlock;

    private void Start()
    {
        if (targetRenderer == null)
            targetRenderer = GetComponent<Renderer>();
        if (targetRenderer == null)
            throw new InvalidOperationException("StereoTcpTexture needs a Renderer.");
        if (maxJpegBytes < 1024)
            throw new ArgumentOutOfRangeException(nameof(maxJpegBytes));

        texture = new Texture2D(2, 2, TextureFormat.RGB24, false);
        texture.wrapMode = TextureWrapMode.Clamp;
        texture.filterMode = FilterMode.Bilinear;
        texture.anisoLevel = 0;
        texture.hideFlags = HideFlags.DontSave;

        // A property block avoids cloning the material just to assign one
        // texture and works with the custom shader's _MainTex property.
        propertyBlock = new MaterialPropertyBlock();
        propertyBlock.SetTexture(MainTexId, texture);
        targetRenderer.SetPropertyBlock(propertyBlock);

        Volatile.Write(ref running, 1);
        receiveThread = new Thread(ReceiveLoop)
        {
            IsBackground = true,
            Name = "Stereo JPEG receiver"
        };
        receiveThread.Start();
    }

    private void Update()
    {
        // Atomically take the newest frame. Any frame that arrived earlier is
        // discarded before decoding, so Unity never spends time displaying
        // stale teleoperation data.
        byte[] jpeg = Interlocked.Exchange(ref latestJpeg, null);
        if (jpeg == null)
            return;

        try
        {
            if (!texture.LoadImage(jpeg, markNonReadable: true))
                Debug.LogWarning("StereoTcpTexture received an invalid JPEG.");
        }
        finally
        {
            ReturnExactBuffer(jpeg);
        }
    }

    private void ReceiveLoop()
    {
        byte[] header = new byte[4];

        while (Volatile.Read(ref running) != 0)
        {
            TcpClient connected = null;
            try
            {
                connected = new TcpClient();
                connected.NoDelay = true;
                connected.Connect("127.0.0.1", port);
                Interlocked.Exchange(ref client, connected);

                using (NetworkStream stream = connected.GetStream())
                {
                    while (Volatile.Read(ref running) != 0)
                    {
                        ReadExactly(stream, header, 0, header.Length);
                        uint unsignedLength =
                            (uint)(header[0]
                            | (header[1] << 8)
                            | (header[2] << 16)
                            | (header[3] << 24));

                        if (unsignedLength == 0 || unsignedLength > (uint)maxJpegBytes)
                            throw new InvalidOperationException("Invalid JPEG frame length.");

                        int length = (int)unsignedLength;
                        byte[] jpeg = RentExactBuffer(length);
                        try
                        {
                            ReadExactly(stream, jpeg, 0, length);
                            byte[] replaced = Interlocked.Exchange(ref latestJpeg, jpeg);
                            ReturnExactBuffer(replaced);
                            jpeg = null; // ownership moved to latestJpeg
                        }
                        finally
                        {
                            ReturnExactBuffer(jpeg);
                        }
                    }
                }
            }
            catch (Exception)
            {
                if (Volatile.Read(ref running) == 0)
                    break;

                Thread.Sleep(Math.Max(10, Math.Min(reconnectDelayMs, 5000)));
            }
            finally
            {
                Interlocked.CompareExchange(ref client, null, connected);
                if (connected != null)
                    connected.Close();
            }
        }
    }

    private byte[] RentExactBuffer(int length)
    {
        lock (bufferPoolLock)
        {
            if (exactBufferCache.TryGetValue(length, out byte[] cached))
            {
                exactBufferCache.Remove(length);
                return cached;
            }
        }

        return new byte[length];
    }

    private void ReturnExactBuffer(byte[] buffer)
    {
        if (buffer == null)
            return;

        lock (bufferPoolLock)
        {
            // LoadImage requires an array whose Length is exactly the JPEG
            // length, so this is a small exact-size cache rather than an
            // ArrayPool<byte> buffer with unused trailing bytes.
            if (exactBufferCache.Count < MaxCachedExactBuffers
                && !exactBufferCache.ContainsKey(buffer.Length))
            {
                exactBufferCache.Add(buffer.Length, buffer);
            }
        }
    }

    private static void ReadExactly(
        NetworkStream stream,
        byte[] buffer,
        int offset,
        int count)
    {
        int end = offset + count;
        while (offset < end)
        {
            int read = stream.Read(buffer, offset, end - offset);
            if (read == 0)
                throw new SocketException();
            offset += read;
        }
    }

    private void StopReceiver()
    {
        if (Interlocked.Exchange(ref running, 0) == 0)
            return;

        TcpClient connected = Interlocked.Exchange(ref client, null);
        if (connected != null)
            connected.Close();

        if (receiveThread != null
            && receiveThread.IsAlive
            && Thread.CurrentThread != receiveThread)
        {
            receiveThread.Join(1000);
        }

        byte[] pending = Interlocked.Exchange(ref latestJpeg, null);
        ReturnExactBuffer(pending);
    }

    private void OnApplicationQuit()
    {
        StopReceiver();
    }

    private void OnDestroy()
    {
        StopReceiver();
        if (texture != null)
            Destroy(texture);
    }
}