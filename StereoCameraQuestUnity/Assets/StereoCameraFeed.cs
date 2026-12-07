using System;
using System.Collections.Concurrent;
using System.Net.Sockets;
using System.Threading;
using UnityEngine;

/// <summary>
/// Receives length-prefixed JPEG frames from stereo_sr_server.py.
/// Add this component to the Quad that displays the stereo feed.
/// </summary>
public sealed class StereoTcpTexture : MonoBehaviour
{
    [SerializeField] private Renderer targetRenderer;
    [SerializeField] private int port = 5050;
    [SerializeField] private int maxJpegBytes = 8 * 1024 * 1024;

    private readonly ConcurrentQueue<byte[]> newestFrame = new();
    private volatile bool running;
    private Thread receiveThread;
    private TcpClient client;
    private Texture2D texture;

    private void Start()
    {
        if (targetRenderer == null)
            targetRenderer = GetComponent<Renderer>();

        texture = new Texture2D(2, 2, TextureFormat.RGB24, false);
        texture.wrapMode = TextureWrapMode.Clamp;
        texture.filterMode = FilterMode.Bilinear;
        targetRenderer.material.mainTexture = texture;

        running = true;
        receiveThread = new Thread(ReceiveLoop) { IsBackground = true };
        receiveThread.Start();
    }

    private void Update()
    {
        // Drop stale frames. Teleoperation should display the newest frame.
        byte[] bytes = null;
        while (newestFrame.TryDequeue(out var next))
            bytes = next;

        if (bytes != null)
            texture.LoadImage(bytes, markNonReadable: false);
    }

    private void ReceiveLoop()
    {
        while (running)
        {
            try
            {
                client = new TcpClient("127.0.0.1", port);
                client.NoDelay = true;
                using NetworkStream stream = client.GetStream();

                while (running)
                {
                    uint length = ReadUInt32(stream);
                    if (length == 0 || length > maxJpegBytes)
                        throw new InvalidOperationException("Invalid JPEG frame length");

                    byte[] jpeg = ReadExactly(stream, checked((int)length));
                    newestFrame.Enqueue(jpeg);
                }
            }
            catch (Exception) when (running)
            {
                Thread.Sleep(250);
            }
            finally
            {
                client?.Close();
                client = null;
            }
        }
    }

    private static uint ReadUInt32(NetworkStream stream)
    {
        byte[] header = ReadExactly(stream, 4);
        return BitConverter.ToUInt32(header, 0);
    }

    private static byte[] ReadExactly(NetworkStream stream, int count)
    {
        byte[] data = new byte[count];
        int offset = 0;
        while (offset < count)
        {
            int read = stream.Read(data, offset, count - offset);
            if (read == 0)
                throw new SocketException();
            offset += read;
        }
        return data;
    }

    private void OnDestroy()
    {
        running = false;
        client?.Close();
        if (receiveThread != null && receiveThread.IsAlive)
            receiveThread.Join(500);
        Destroy(texture);
    }
}