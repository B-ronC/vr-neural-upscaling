using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UI;

/// <summary>
/// Creates a world-space top-right telemetry panel with Native and SR buttons.
/// Keyboard shortcuts also work: N = native, S = super-resolution.
/// </summary>
public sealed class StereoFeedTelemetryUI : MonoBehaviour
{
    [SerializeField] private StereoTcpTextureTelemetry feed;
    [SerializeField] private Camera xrCamera;
    [SerializeField] private bool createAtRuntime = true;

    private Text statusText;
    private Button srButtonControl;
    private Button nativeButtonControl;
    private bool hasDisplayedMode;
    private bool displayedSr;
    private float nextTelemetryUpdate;

    private static Font cachedFont;
    private static readonly Color ActiveColor = new Color(0.10f, 0.72f, 0.55f, 1f);
    private static readonly Color InactiveColor = new Color(0.10f, 0.12f, 0.15f, 0.8f);
    private static readonly Color HighlightColor = new Color(0.18f, 0.90f, 0.78f, 1f);
    private static readonly Color InactiveHighlightColor = new Color(0.22f, 0.28f, 0.34f, 1f);
    private static readonly Color ActivePressedColor = new Color(0.06f, 0.45f, 0.38f, 1f);
    private static readonly Color InactivePressedColor = new Color(0.06f, 0.08f, 0.10f, 1f);

    private void Start()
    {
        if (feed == null)
            feed = FindFirstObjectByType<StereoTcpTextureTelemetry>();
        if (xrCamera == null)
            xrCamera = Camera.main;

        if (feed == null)
        {
            Debug.LogError("StereoFeedTelemetryUI could not find StereoTcpTextureTelemetry.", this);
            enabled = false;
            return;
        }

        if (createAtRuntime)
            BuildUI();
    }

    private void Update()
    {
        if (feed == null)
            return;

        Keyboard keyboard = Keyboard.current;
        if (keyboard != null)
        {
            if (keyboard.sKey.wasPressedThisFrame)
                feed.SetSuperResolution(true);
            else if (keyboard.nKey.wasPressedThisFrame)
                feed.SetSuperResolution(false);
        }

        bool srEnabled = feed.SuperResolutionEnabled;
        if (!hasDisplayedMode || displayedSr != srEnabled)
        {
            UpdateButtonState(srButtonControl, srEnabled);
            UpdateButtonState(nativeButtonControl, !srEnabled);
            displayedSr = srEnabled;
            hasDisplayedMode = true;
        }

        if (statusText == null || Time.unscaledTime < nextTelemetryUpdate)
            return;

        statusText.text =
            $"RESOLUTION: {feed.CombinedWidth}×{feed.CombinedHeight}\n" +
            $"FPS: {feed.Fps:0.0}\n" +
            $"LATENCY: {feed.LatencyMs:0} ms";
        nextTelemetryUpdate = Time.unscaledTime + 0.25f;
    }

    private void BuildUI()
    {
        if (xrCamera == null)
        {
            Debug.LogError("StereoFeedTelemetryUI requires an XR camera.", this);
            return;
        }

        GameObject canvasObject = new GameObject("StereoFeedTelemetryCanvas");
        canvasObject.transform.SetParent(xrCamera.transform, false);
        // Keep the panel well inside both stereo eye frustums.  A large,
        // close world-space canvas is projected slightly differently by the
        // two eyes, which causes its left/right edges to be clipped.
        canvasObject.transform.localPosition = new Vector3(0f, 0.02f, 1.25f);
        canvasObject.transform.localRotation = Quaternion.identity;
        canvasObject.transform.localScale = Vector3.one * 0.0015f;

        Canvas canvas = canvasObject.AddComponent<Canvas>();
        canvas.renderMode = RenderMode.WorldSpace;
        canvas.worldCamera = xrCamera;
        canvasObject.AddComponent<GraphicRaycaster>();
        CanvasScaler scaler = canvasObject.AddComponent<CanvasScaler>();
        scaler.dynamicPixelsPerUnit = 8f;

        RectTransform canvasRect = canvas.GetComponent<RectTransform>();
        // Leave a safe margin around the panel so no eye crops the text or
        // buttons at the stereo center or outer screen edges.
        canvasRect.sizeDelta = new Vector2(900f, 506.25f);

        GameObject textObject = CreateUIObject("TelemetryText", canvasObject.transform);
        statusText = textObject.AddComponent<Text>();
        statusText.font = GetBuiltinFont();
        statusText.fontSize = 20;
        statusText.lineSpacing = 1.0f;
        statusText.color = new Color(0.15f, 1f, 0.3f, 1f);
        statusText.alignment = TextAnchor.UpperLeft;
        RectTransform textRect = statusText.rectTransform;
        textRect.anchorMin = new Vector2(0f, 1f);
        textRect.anchorMax = new Vector2(0f, 1f);
        textRect.pivot = new Vector2(0f, 1f);
        textRect.anchoredPosition = new Vector2(18f, -16f);
        textRect.sizeDelta = new Vector2(360f, 90f);
        Outline textOutline = textObject.AddComponent<Outline>();
        textOutline.effectColor = new Color(0f, 0f, 0f, 0.95f);
        textOutline.effectDistance = new Vector2(1f, 1f);

        GameObject srButton = CreateButton("SRButton", canvasObject.transform, "SR", true);
        srButtonControl = srButton.GetComponent<Button>();
        srButtonControl.onClick.AddListener(EnableSuperResolution);
        SetButtonRect(
            srButton.GetComponent<RectTransform>(),
            new Vector2(-112f, -24f),
            new Vector2(72f, 32f));

        GameObject nativeButton = CreateButton(
            "NativeButton", canvasObject.transform, "NATIVE", false);
        nativeButtonControl = nativeButton.GetComponent<Button>();
        nativeButtonControl.onClick.AddListener(EnableNative);
        SetButtonRect(
            nativeButton.GetComponent<RectTransform>(),
            new Vector2(-12f, -24f),
            new Vector2(92f, 32f));
    }

    private void EnableSuperResolution()
    {
        if (feed != null)
            feed.SetSuperResolution(true);
    }

    private void EnableNative()
    {
        if (feed != null)
            feed.SetSuperResolution(false);
    }

    private static Font GetBuiltinFont()
    {
        if (cachedFont == null)
            cachedFont = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        return cachedFont;
    }

    private static GameObject CreateUIObject(string objectName, Transform parent)
    {
        GameObject obj = new GameObject(objectName);
        obj.transform.SetParent(parent, false);
        obj.AddComponent<RectTransform>();
        return obj;
    }

    private static GameObject CreateButton(
        string objectName, Transform parent, string label, bool active)
    {
        GameObject obj = CreateUIObject(objectName, parent);
        Image image = obj.AddComponent<Image>();
        image.color = active ? ActiveColor : InactiveColor;

        Button button = obj.AddComponent<Button>();
        button.targetGraphic = image;
        ColorBlock colors = button.colors;
        colors.normalColor = active ? ActiveColor : InactiveColor;
        colors.highlightedColor = HighlightColor;
        colors.pressedColor = ActivePressedColor;
        colors.selectedColor = HighlightColor;
        colors.colorMultiplier = 1f;
        button.colors = colors;

        GameObject textObject = CreateUIObject("Label", obj.transform);
        Text text = textObject.AddComponent<Text>();
        text.font = GetBuiltinFont();
        text.text = label;
        text.fontSize = 17;
        text.fontStyle = FontStyle.Bold;
        text.alignment = TextAnchor.MiddleCenter;
        text.color = Color.white;
        RectTransform textRect = text.rectTransform;
        textRect.anchorMin = Vector2.zero;
        textRect.anchorMax = Vector2.one;
        textRect.offsetMin = Vector2.zero;
        textRect.offsetMax = Vector2.zero;
        return obj;
    }

    private static void SetButtonRect(RectTransform rect, Vector2 position, Vector2 size)
    {
        rect.anchorMin = new Vector2(1f, 1f);
        rect.anchorMax = new Vector2(1f, 1f);
        rect.pivot = new Vector2(1f, 1f);
        rect.anchoredPosition = position;
        rect.sizeDelta = size;
    }

    private static void UpdateButtonState(Button button, bool active)
    {
        if (button == null)
            return;

        Color normal = active ? ActiveColor : InactiveColor;
        Color highlighted = active ? HighlightColor : InactiveHighlightColor;
        Color pressed = active ? ActivePressedColor : InactivePressedColor;

        ColorBlock colors = button.colors;
        colors.normalColor = normal;
        colors.highlightedColor = highlighted;
        colors.selectedColor = highlighted;
        colors.pressedColor = pressed;
        button.colors = colors;

        if (button.targetGraphic != null)
            button.targetGraphic.color = normal;
    }
}
