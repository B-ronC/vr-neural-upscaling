using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

/// <summary>
/// Runs a Native/SR comparison while the application is running in Unity/VR.
/// The evaluator records Unity frame timing, displayed stream FPS, received
/// stream FPS, pending-frame replacements, texture latency, and resolution.
///
/// The CSV is written to Application.persistentDataPath, which is accessible
/// on Android at the application's persistent files directory. This measures
/// the actual Unity path after the Python server sends the JPEG; it does not
/// include final photon/display scanout latency.
/// </summary>
public sealed class StereoFeedEvaluator : MonoBehaviour
{
    [Header("References")]
    [SerializeField] private StereoTcpTextureTelemetry feed;

    [Header("Evaluation")]
    [SerializeField] private bool runOnStart = true;
    [SerializeField, Min(1f)] private float nativeDurationSeconds = 30f;
    [SerializeField, Min(1f)] private float srDurationSeconds = 30f;
    [SerializeField, Min(0.05f)] private float sampleIntervalSeconds = 0.25f;
    [SerializeField, Min(0f)] private float modeSettleSeconds = 3f;
    [SerializeField, Min(1f)] private float connectionTimeoutSeconds = 15f;
    [SerializeField] private bool nativeFirst = true;
    [SerializeField] private string outputFileName = "vr_sr_evaluation.csv";

    private readonly List<float> frameTimes = new List<float>(4096);
    private StringBuilder csv;
    private string outputPath;
    private Coroutine evaluationCoroutine;
    private bool recording;
    private string activePhase;
    private long phaseFrameCount;
    private float phaseFrameTimeSum;
    private float phaseMaxFrameTime;
    private float phaseStartTime;
    private long phaseStartDisplayed;
    private long phaseStartReceived;
    private long phaseStartReplaced;
    private long phaseStartDecodeFailures;
    private long lastSampleDisplayed;
    private long lastSampleReceived;
    private long lastSampleReplaced;
    private float lastSampleTime;
    private long lastSampleUnityFrames;
    private float lastSampleUnityFrameTimeSum;

    public bool IsRunning => recording || evaluationCoroutine != null;
    public string OutputPath => outputPath;

    private void Start()
    {
        if (feed == null)
            feed = FindFirstObjectByType<StereoTcpTextureTelemetry>();

        if (feed == null)
        {
            Debug.LogError("StereoFeedEvaluator could not find StereoTcpTextureTelemetry.", this);
            enabled = false;
            return;
        }

        if (runOnStart)
            BeginEvaluation();
    }

    private void Update()
    {
        if (!recording)
            return;

        float frameTime = Mathf.Max(0f, Time.unscaledDeltaTime);
        phaseFrameCount++;
        phaseFrameTimeSum += frameTime;
        phaseMaxFrameTime = Mathf.Max(phaseMaxFrameTime, frameTime);
        frameTimes.Add(frameTime);
    }

    /// <summary>Start a Native-then-SR evaluation using the inspector settings.</summary>
    public void BeginEvaluation()
    {
        if (evaluationCoroutine != null)
        {
            Debug.LogWarning("StereoFeedEvaluator is already running.", this);
            return;
        }

        evaluationCoroutine = StartCoroutine(RunEvaluation());
    }

    public void StopEvaluation()
    {
        if (evaluationCoroutine != null)
        {
            StopCoroutine(evaluationCoroutine);
            evaluationCoroutine = null;
        }

        if (recording)
        {
            recording = false;
            WriteSummaryRow(Time.unscaledTime - phaseStartTime);
            FlushCsv();
        }
    }

    private IEnumerator RunEvaluation()
    {
        outputPath = BuildOutputPath(outputFileName);
        csv = new StringBuilder(16 * 1024);
        AppendCsvHeader();
        Debug.Log($"StereoFeedEvaluator output: {outputPath}", this);

        float connectionDeadline = Time.unscaledTime + connectionTimeoutSeconds;
        while (!feed.IsConnected && Time.unscaledTime < connectionDeadline)
            yield return null;

        if (!feed.IsConnected)
        {
            Debug.LogError("StereoFeedEvaluator timed out waiting for the SR server connection.", this);
            evaluationCoroutine = null;
            yield break;
        }

        if (nativeFirst)
        {
            yield return RunPhase("Native", false, nativeDurationSeconds);
            yield return RunPhase("SR", true, srDurationSeconds);
        }
        else
        {
            yield return RunPhase("SR", true, srDurationSeconds);
            yield return RunPhase("Native", false, nativeDurationSeconds);
        }

        FlushCsv();
        evaluationCoroutine = null;
        Debug.Log($"StereoFeedEvaluator finished. Results saved to: {outputPath}", this);
    }

    private IEnumerator RunPhase(string phaseName, bool srEnabled, float durationSeconds)
    {
        feed.SetSuperResolution(srEnabled);
        activePhase = phaseName;

        if (modeSettleSeconds > 0f)
            yield return new WaitForSecondsRealtime(modeSettleSeconds);

        BeginPhaseCounters();
        float phaseEnd = Time.unscaledTime + durationSeconds;
        float nextSample = Time.unscaledTime + sampleIntervalSeconds;
        Debug.Log($"StereoFeedEvaluator started {phaseName} phase.", this);

        while (Time.unscaledTime < phaseEnd)
        {
            yield return null;
            if (Time.unscaledTime >= nextSample)
            {
                WriteSampleRow(Time.unscaledTime - phaseStartTime);
                nextSample += sampleIntervalSeconds;
            }
        }

        recording = false;
        WriteSummaryRow(Time.unscaledTime - phaseStartTime);
        FlushCsv();
        Debug.Log($"StereoFeedEvaluator finished {phaseName} phase.", this);
    }

    private void BeginPhaseCounters()
    {
        recording = true;
        phaseFrameCount = 0;
        phaseFrameTimeSum = 0f;
        phaseMaxFrameTime = 0f;
        frameTimes.Clear();
        phaseStartTime = Time.unscaledTime;
        phaseStartDisplayed = feed.DisplayedFrameCount;
        phaseStartReceived = feed.ReceivedFrameCount;
        phaseStartReplaced = feed.ReplacedPendingFrameCount;
        phaseStartDecodeFailures = feed.DecodeFailureCount;

        lastSampleDisplayed = phaseStartDisplayed;
        lastSampleReceived = phaseStartReceived;
        lastSampleReplaced = phaseStartReplaced;
        lastSampleTime = phaseStartTime;
        lastSampleUnityFrames = 0;
        lastSampleUnityFrameTimeSum = 0f;
    }

    private void WriteSampleRow(float elapsedSeconds)
    {
        float sampleElapsed = Mathf.Max(0.0001f, Time.unscaledTime - lastSampleTime);
        long displayed = feed.DisplayedFrameCount;
        long received = feed.ReceivedFrameCount;
        long replaced = feed.ReplacedPendingFrameCount;
        long unityFrames = phaseFrameCount - lastSampleUnityFrames;
        float unityFrameTimeSum = phaseFrameTimeSum - lastSampleUnityFrameTimeSum;

        AppendCsvRow(
            "sample",
            elapsedSeconds,
            unityFrames / sampleElapsed,
            MeanFrameTimeMs(unityFrames, unityFrameTimeSum),
            phaseMaxFrameTime * 1000f,
            (displayed - lastSampleDisplayed) / sampleElapsed,
            (received - lastSampleReceived) / sampleElapsed,
            (replaced - lastSampleReplaced) / sampleElapsed);

        lastSampleDisplayed = displayed;
        lastSampleReceived = received;
        lastSampleReplaced = replaced;
        lastSampleTime = Time.unscaledTime;
        lastSampleUnityFrames = phaseFrameCount;
        lastSampleUnityFrameTimeSum = phaseFrameTimeSum;
    }

    private void WriteSummaryRow(float elapsedSeconds)
    {
        float duration = Mathf.Max(0.0001f, elapsedSeconds);
        long displayed = feed.DisplayedFrameCount - phaseStartDisplayed;
        long received = feed.ReceivedFrameCount - phaseStartReceived;
        long replaced = feed.ReplacedPendingFrameCount - phaseStartReplaced;
        long decodeFailures = feed.DecodeFailureCount - phaseStartDecodeFailures;

        AppendCsvRow(
            "summary",
            duration,
            phaseFrameCount / duration,
            MeanFrameTimeMs(phaseFrameCount, phaseFrameTimeSum),
            phaseMaxFrameTime * 1000f,
            displayed / duration,
            received / duration,
            replaced / duration,
            decodeFailures);
    }

    private float MeanFrameTimeMs(long frameCount, float totalSeconds)
    {
        return frameCount > 0 ? totalSeconds / frameCount * 1000f : 0f;
    }

    private void AppendCsvHeader()
    {
        csv.AppendLine(
            "record_type,phase,mode,elapsed_seconds,unity_fps,unity_frame_time_ms," +
            "unity_max_frame_time_ms,displayed_stream_fps,received_stream_fps," +
            "pending_replacement_fps,decode_failures,reported_feed_fps,latency_ms," +
            "combined_width,combined_height,eye_width,eye_height,connected");
    }

    private void AppendCsvRow(
        string recordType,
        float elapsedSeconds,
        float unityFps,
        float unityFrameTimeMs,
        float unityMaxFrameTimeMs,
        float displayedStreamFps,
        float receivedStreamFps,
        float pendingReplacementFps,
        long decodeFailures = -1)
    {
        string mode = feed.SuperResolutionEnabled ? "SR" : "Native";
        long totalDecodeFailures = feed.DecodeFailureCount;
        if (decodeFailures < 0)
            decodeFailures = Math.Max(0L, totalDecodeFailures - phaseStartDecodeFailures);

        csv.Append(recordType).Append(',')
            .Append(activePhase).Append(',')
            .Append(mode).Append(',')
            .Append(F(elapsedSeconds)).Append(',')
            .Append(F(unityFps)).Append(',')
            .Append(F(unityFrameTimeMs)).Append(',')
            .Append(F(unityMaxFrameTimeMs)).Append(',')
            .Append(F(displayedStreamFps)).Append(',')
            .Append(F(receivedStreamFps)).Append(',')
            .Append(F(pendingReplacementFps)).Append(',')
            .Append(decodeFailures).Append(',')
            .Append(F(feed.Fps)).Append(',')
            .Append(F(feed.LatencyMs)).Append(',')
            .Append(feed.CombinedWidth).Append(',')
            .Append(feed.CombinedHeight).Append(',')
            .Append(feed.EyeWidth).Append(',')
            .Append(feed.EyeHeight).Append(',')
            .Append(feed.IsConnected ? "true" : "false")
            .AppendLine();
    }

    private void FlushCsv()
    {
        if (string.IsNullOrEmpty(outputPath) || csv == null)
            return;

        try
        {
            File.WriteAllText(outputPath, csv.ToString(), Encoding.UTF8);
        }
        catch (Exception exception)
        {
            Debug.LogError($"StereoFeedEvaluator could not write {outputPath}: {exception.Message}", this);
        }
    }

    private static string BuildOutputPath(string fileName)
    {
        string safeName = string.IsNullOrWhiteSpace(fileName)
            ? "vr_sr_evaluation.csv"
            : Path.GetFileName(fileName);
        if (!safeName.EndsWith(".csv", StringComparison.OrdinalIgnoreCase))
            safeName += ".csv";
        return Path.Combine(Application.persistentDataPath, safeName);
    }

    private static string F(float value)
    {
        return value.ToString("F4", CultureInfo.InvariantCulture);
    }
}
