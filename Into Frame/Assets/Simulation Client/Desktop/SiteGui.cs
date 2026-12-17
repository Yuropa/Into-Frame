using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// The website's look (docs/viewer/viewer.css, its dark palette) for IMGUI: flat panels with a hair
/// rule and 6 px corners, one accent colour, and Inter (in Resources) for its Lato. Sizes are in the
/// page's pixels; the whole is scaled to the screen. Call Begin, draw, End inside OnGUI.
/// UNCOMPILED: written without Unity.
/// </summary>
public static class SiteGui
{
    public static readonly Color Panel = C(0x14181e, 0.94f), Ink = C(0xced6dd), Muted = C(0x9aa5b1), Rule = C(0x3a434e),
        Accent = C(0x3fb1c5), Soft = C(0x3fb1c5, 0.14f), Error = C(0xf08a7a), Behind = C(0x0e0d0b), Surface = C(0x232a33);

    public static float Width => Screen.width / _scale;
    public static float Height => Screen.height / _scale;

    static float _scale = 1f;
    static bool _answers;
    static Matrix4x4 _was;
    static Font _font;
    static GUIStyle _text, _field;
    static Texture2D _arrow;
    static readonly List<Rect> _solid = new List<Rect>(), _drawing = new List<Rect>();

    static Color C(int rgb, float a = 1f) => new Color((rgb >> 16 & 255) / 255f, (rgb >> 8 & 255) / 255f, (rgb & 255) / 255f, a);
    public static Color Fade(Color c, float a) => new Color(c.r, c.g, c.b, c.a * a);

    public static void Begin(bool answers)
    {
        _scale = Mathf.Clamp(Mathf.Min(Screen.width / 1100f, Screen.height / 720f), 0.75f, 3f);
        _answers = answers;
        _was = GUI.matrix;
        GUI.matrix = Matrix4x4.Scale(new Vector3(_scale, _scale, 1f));
        if (_text == null)
        {
            // a font file of the project's own: one asked of the system by name can draw nothing at all.
            // Without the file, null is Unity's built-in font.
            _font = Resources.Load<Font>("IntoFrameUI/Inter-Regular");
            if (_font == null) Debug.LogWarning("[SiteGui] Resources/IntoFrameUI/Inter-Regular is missing: using Unity's own font");
            _text = new GUIStyle(GUI.skin.label) { font = _font, wordWrap = false, clipping = TextClipping.Overflow, richText = false,
                                                   padding = new RectOffset(0, 0, 0, 0), margin = new RectOffset(0, 0, 0, 0), contentOffset = Vector2.zero };
            _field = new GUIStyle(GUI.skin.label) { font = _font, fontSize = 13, alignment = TextAnchor.MiddleLeft, wordWrap = false,
                                                    padding = new RectOffset(10, 10, 0, 0), margin = new RectOffset(0, 0, 0, 0), clipping = TextClipping.Clip };
            _field.normal.textColor = _field.focused.textColor = _field.hover.textColor = _field.active.textColor = Ink;
        }
        if (Event.current.type == EventType.Repaint) _drawing.Clear();
    }

    public static void End()
    {
        if (Event.current.type == EventType.Repaint) { _solid.Clear(); _solid.AddRange(_drawing); }
        GUI.matrix = _was;
    }

    /// <summary>Is a pointer (Input System pixels, from the bottom left) over a panel?</summary>
    public static bool Covers(Vector2 pointer)
    {
        var p = new Vector2(pointer.x, Screen.height - pointer.y) / _scale;
        foreach (var r in _solid) if (r.Contains(p)) return true;
        return false;
    }

    static bool Painting => Event.current.type == EventType.Repaint;

    public static void Fill(Rect r, Color c, float radius = 0f)
    {
        if (Painting) GUI.DrawTexture(r, Texture2D.whiteTexture, ScaleMode.StretchToFill, true, 0f, c, 0f, radius);
    }

    public static void Line(Rect r, Color c, float radius, float width = 1f)
    {
        if (Painting) GUI.DrawTexture(r, Texture2D.whiteTexture, ScaleMode.StretchToFill, true, 0f, c, width, radius);
    }

    public static void Card(Rect r)
    {
        if (!Painting) return;
        _drawing.Add(r);
        Fill(new Rect(r.x - 1f, r.y + 2f, r.width + 2f, r.height + 2f), new Color(0f, 0f, 0f, 0.18f), 8f);
        Fill(r, Panel, 6f);
        Line(r, Rule, 6f);
    }

    public static void Bar(Rect r)
    {
        if (!Painting) return;
        _drawing.Add(r);
        Fill(r, Panel);
        Fill(new Rect(r.x, r.yMax - 1f, r.width, 1f), Rule);
    }

    /// <summary>Draws one line of text and returns its width.</summary>
    public static float Text(Rect r, string s, int size, bool bold = false, Color? colour = null, TextAnchor anchor = TextAnchor.MiddleLeft)
    {
        Style(size, bold, colour ?? Ink, anchor);
        if (Painting) _text.Draw(r, s, false, false, false, false);
        return _text.CalcSize(new GUIContent(s)).x;
    }

    public static void Wrapped(Rect r, string s, int size, Color colour)
    {
        Style(size, false, colour, TextAnchor.UpperLeft);
        _text.wordWrap = true;
        if (Painting) _text.Draw(r, s, false, false, false, false);
        _text.wordWrap = false;
    }

    static void Style(int size, bool bold, Color c, TextAnchor anchor)
    {
        _text.fontSize = size; _text.fontStyle = bold ? FontStyle.Bold : FontStyle.Normal;
        _text.normal.textColor = c; _text.alignment = anchor;
    }

    static float Measure(string s, int size, bool bold = false)
    {
        Style(size, bold, Ink, TextAnchor.MiddleLeft);
        return _text.CalcSize(new GUIContent(s)).x;
    }

    // ── keys ──────────────────────────────────────────────────────────────────
    static bool Down(Key k) => k != Key.None && Keyboard.current != null && Keyboard.current[k].isPressed;
    public static float CapWidth(string key) => Mathf.Max(Measure(key, 11) + 10f, 18f);

    /// <summary>A key's cap, lit while the key is down; returns its width.</summary>
    public static float Cap(float x, float y, string name, Key key)
    {
        float w = CapWidth(name);
        var r = new Rect(x, y, w, 18f);
        bool down = Down(key);
        Fill(r, down ? Accent : Surface, 4f);
        Line(r, down ? Accent : Rule, 4f);
        Text(r, name, 11, false, down ? Behind : Muted, TextAnchor.MiddleCenter);
        return w;
    }

    // ── controls ──────────────────────────────────────────────────────────────
    public static float ButtonWidth(string label, string key) => Measure(label, 13) + 22f + (key != null ? CapWidth(key) + 7f : 0f);

    /// <summary>A flat button with its key beside its name. on: what it switches is on. primary: filled with the accent.</summary>
    public static bool Button(Rect r, string label, string keyName = null, Key key = Key.None, bool on = false, bool primary = false)
    {
        bool over = _answers && r.Contains(Event.current.mousePosition), held = Down(key) || (over && Mouse.current != null && Mouse.current.leftButton.isPressed);
        if (Painting)
        {
            if (primary) Fill(r, held ? Color.Lerp(Accent, Color.white, 0.25f) : over || on ? Color.Lerp(Accent, Color.white, 0.1f) : Accent, 6f);
            else
            {
                if (on || over || held) Fill(r, held ? Fade(Accent, 0.3f) : Soft, 6f);
                Line(r, on || over || held ? Accent : Rule, 6f);
            }
            float w = Measure(label, 13, primary) + (keyName != null ? CapWidth(keyName) + 7f : 0f), x = r.x + 0.5f * (r.width - w);
            x += Text(new Rect(x, r.y, w, r.height), label, 13, primary, primary ? Behind : on || over ? Accent : Ink) + 7f;
            if (keyName != null) Cap(x, r.y + 0.5f * (r.height - 18f), keyName, key);
        }
        return _answers && GUI.Button(r, GUIContent.none, GUIStyle.none);
    }

    /// <summary>A slim track filled to a round knob. id: any number of its own.</summary>
    public static float Slider(Rect r, float value, float lo, float hi, int id, bool dim = false)
    {
        const float knob = 14f;
        int control = GUIUtility.GetControlID(id, FocusType.Passive, r);
        float from = r.x + 0.5f * knob, run = r.width - knob;
        var e = Event.current;
        switch (e.GetTypeForControl(control))
        {
            case EventType.MouseDown:
                if (_answers && e.button == 0 && r.Contains(e.mousePosition)) { GUIUtility.hotControl = control; GUI.changed = true; value = At(e); e.Use(); }
                break;
            case EventType.MouseDrag:
                if (GUIUtility.hotControl == control) { value = At(e); GUI.changed = true; e.Use(); }
                break;
            case EventType.MouseUp:
                if (GUIUtility.hotControl == control) { GUIUtility.hotControl = 0; e.Use(); }
                break;
            case EventType.Repaint:
                float f = Mathf.InverseLerp(lo, hi, value), cy = r.center.y, kx = from + f * run;
                bool lit = GUIUtility.hotControl == control || (_answers && r.Contains(e.mousePosition));
                Color c = dim ? Muted : Accent;
                Fill(new Rect(r.x, cy - 2f, r.width, 4f), Rule, 2f);
                Fill(new Rect(r.x, cy - 2f, kx - r.x, 4f), c, 2f);
                if (lit) Fill(new Rect(kx - 11f, cy - 11f, 22f, 22f), Fade(c, 0.25f), 11f);
                Fill(new Rect(kx - 0.5f * knob, cy - 0.5f * knob, knob, knob), c, 0.5f * knob);
                break;
        }
        return value;

        float At(Event ev) => Mathf.Lerp(lo, hi, Mathf.Clamp01((ev.mousePosition.x - from) / run));
    }

    /// <summary>A round dial with an arrow at `degrees` clockwise from up; drag anywhere on it to turn the
    /// arrow to the pointer. Returns the angle, and whether it is being turned.</summary>
    public static float Dial(Rect r, float degrees, int id, ref bool held)
    {
        int control = GUIUtility.GetControlID(id, FocusType.Passive, r);
        var e = Event.current;
        Vector2 c = r.center, to = e.mousePosition - c;
        float radius = 0.5f * r.width;
        bool over = _answers && to.magnitude <= radius;
        switch (e.GetTypeForControl(control))
        {
            case EventType.MouseDown:
                if (over && e.button == 0) { GUIUtility.hotControl = control; held = true; degrees = Angle(to, degrees); e.Use(); }
                break;
            case EventType.MouseDrag:
                if (GUIUtility.hotControl == control) { held = true; degrees = Angle(to, degrees); e.Use(); }
                break;
            case EventType.MouseUp:
                if (GUIUtility.hotControl == control) { GUIUtility.hotControl = 0; held = false; e.Use(); }
                break;
            case EventType.Repaint:
                if (GUIUtility.hotControl != control) held = false;
                bool lit = held || over || Down(Key.Comma) || Down(Key.Period);
                Fill(r, lit ? Soft : Surface, radius);
                Line(r, lit ? Accent : Rule, radius, lit ? 1.5f : 1f);
                var was = GUI.matrix;
                for (int i = 0; i < 8; i++)
                {
                    GUI.matrix = was * Turn(c, i * 45f);
                    Fill(new Rect(c.x - 0.75f, r.y + 5f, 1.5f, i % 2 == 0 ? 6f : 3f), i == 0 ? Ink : Muted);
                }
                GUI.matrix = was * Turn(c, degrees);
                if (_arrow == null) _arrow = Arrow(128);
                float s = 1.16f * radius;
                GUI.DrawTexture(new Rect(c.x - 0.5f * s, c.y - 0.5f * s, s, s), _arrow, ScaleMode.StretchToFill, true, 0f, Accent, 0f, 0f);
                GUI.matrix = was;
                break;
        }
        return degrees;
    }

    static float Angle(Vector2 to, float else_) => to.sqrMagnitude < 9f ? else_ : Mathf.Atan2(to.x, -to.y) * Mathf.Rad2Deg;
    static Matrix4x4 Turn(Vector2 c, float deg) =>
        Matrix4x4.Translate(c) * Matrix4x4.Rotate(Quaternion.Euler(0f, 0f, deg)) * Matrix4x4.Translate(-c);

    // a navigation arrow pointing up: a tall dart with a notched tail
    static Texture2D Arrow(int n)
    {
        var t = new Texture2D(n, n, TextureFormat.RGBA32, true) { name = "arrow", wrapMode = TextureWrapMode.Clamp };
        var px = new Color[n * n];
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
            {
                float u = Mathf.Abs((x + 0.5f) / n - 0.5f), v = (y + 0.5f) / n;      // v from the tail up
                float side = (0.96f - v) * 0.36f - u, tail = v - (0.10f + 0.16f * (1f - u / 0.31f));
                px[y * n + x] = new Color(1f, 1f, 1f, Mathf.Clamp01(Mathf.Min(side, tail) * n * 0.7f + 0.5f));
            }
        t.SetPixels(px);
        t.Apply();
        return t;
    }

    public static string Field(Rect r, string value)
    {
        bool focused = GUI.GetNameOfFocusedControl() == "site field";
        Fill(r, Surface, 6f);
        Line(r, focused ? Accent : Rule, 6f);
        GUI.SetNextControlName("site field");
        return GUI.TextField(r, value, _field);
    }

    /// <summary>Where a throw goes: a small ring in the middle of the view.</summary>
    public static void Aim()
    {
        float x = 0.5f * Width, y = 0.5f * Height;
        Line(new Rect(x - 6f, y - 6f, 12f, 12f), new Color(0f, 0f, 0f, 0.35f), 6f, 2.5f);
        Line(new Rect(x - 5.5f, y - 5.5f, 11f, 11f), new Color(1f, 1f, 1f, 0.8f), 5.5f, 1.5f);
    }
}
