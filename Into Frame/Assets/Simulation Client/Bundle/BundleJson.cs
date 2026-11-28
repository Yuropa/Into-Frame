using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

/// <summary>
/// A small JSON reader for scene bundles (manifest.json, instances.json, a GLB's JSON chunk):
/// objects become Dictionary&lt;string, object&gt;, arrays List&lt;object&gt;, numbers double,
/// plus string, bool and null. JsonUtility cannot read the bundle's free-form maps
/// (models, vegetation, node extras), and the project carries no other JSON library.
/// </summary>
public static class BundleJson
{
    public static object Parse(string text)
    {
        int i = 0;
        object v = Value(text, ref i);
        Skip(text, ref i);
        if (i != text.Length) throw new FormatException($"JSON: trailing text at {i}");
        return v;
    }

    // ── typed access, with defaults for what is absent ────────────────────────
    public static Dictionary<string, object> Obj(object o, string key = null)
    {
        if (key != null) o = Get(o, key);
        return o as Dictionary<string, object>;
    }
    public static List<object> Arr(object o, string key = null)
    {
        if (key != null) o = Get(o, key);
        return o as List<object>;
    }
    public static object Get(object o, string key) =>
        o is Dictionary<string, object> d && d.TryGetValue(key, out var v) ? v : null;
    public static bool Has(object o, string key) => Get(o, key) != null;
    public static double Num(object o, string key, double def)
    {
        var v = key != null ? Get(o, key) : o;
        return v is double x ? x : v is bool b ? (b ? 1 : 0) : def;
    }
    public static float F(object o, string key, float def) => (float)Num(o, key, def);
    public static int I(object o, string key, int def) => (int)Num(o, key, def);
    public static string S(object o, string key, string def = null) => Get(o, key) as string ?? def;
    public static bool B(object o, string key, bool def = false) => Get(o, key) is bool b ? b : def;
    public static float[] Floats(object o, string key)
    {
        var a = key != null ? Arr(o, key) : o as List<object>;
        if (a == null) return null;
        var r = new float[a.Count];
        for (int k = 0; k < a.Count; k++) r[k] = a[k] is double x ? (float)x : 0f;
        return r;
    }

    // ── parser ─────────────────────────────────────────────────────────────────
    static void Skip(string s, ref int i)
    {
        while (i < s.Length && char.IsWhiteSpace(s[i])) i++;
    }

    static object Value(string s, ref int i)
    {
        Skip(s, ref i);
        if (i >= s.Length) throw new FormatException("JSON: unexpected end");
        char c = s[i];
        if (c == '{') return Object(s, ref i);
        if (c == '[') return Array(s, ref i);
        if (c == '"') return Str(s, ref i);
        if (c == 't' && string.CompareOrdinal(s, i, "true", 0, 4) == 0) { i += 4; return true; }
        if (c == 'f' && string.CompareOrdinal(s, i, "false", 0, 5) == 0) { i += 5; return false; }
        if (c == 'n' && string.CompareOrdinal(s, i, "null", 0, 4) == 0) { i += 4; return null; }
        // NaN / Infinity are not JSON, but Python's json writes them; read them as numbers.
        if (c == 'N' && string.CompareOrdinal(s, i, "NaN", 0, 3) == 0) { i += 3; return double.NaN; }
        if (c == 'I' && string.CompareOrdinal(s, i, "Infinity", 0, 8) == 0) { i += 8; return double.PositiveInfinity; }
        if (c == '-' && string.CompareOrdinal(s, i, "-Infinity", 0, 9) == 0) { i += 9; return double.NegativeInfinity; }
        return Number(s, ref i);
    }

    static Dictionary<string, object> Object(string s, ref int i)
    {
        var d = new Dictionary<string, object>();
        i++;
        Skip(s, ref i);
        if (s[i] == '}') { i++; return d; }
        while (true)
        {
            Skip(s, ref i);
            string k = Str(s, ref i);
            Skip(s, ref i);
            if (s[i] != ':') throw new FormatException($"JSON: ':' expected at {i}");
            i++;
            d[k] = Value(s, ref i);
            Skip(s, ref i);
            if (s[i] == ',') { i++; continue; }
            if (s[i] == '}') { i++; return d; }
            throw new FormatException($"JSON: ',' or '}}' expected at {i}");
        }
    }

    static List<object> Array(string s, ref int i)
    {
        var a = new List<object>();
        i++;
        Skip(s, ref i);
        if (s[i] == ']') { i++; return a; }
        while (true)
        {
            a.Add(Value(s, ref i));
            Skip(s, ref i);
            if (s[i] == ',') { i++; continue; }
            if (s[i] == ']') { i++; return a; }
            throw new FormatException($"JSON: ',' or ']' expected at {i}");
        }
    }

    static string Str(string s, ref int i)
    {
        if (s[i] != '"') throw new FormatException($"JSON: string expected at {i}");
        i++;
        var sb = new StringBuilder();
        while (true)
        {
            char c = s[i++];
            if (c == '"') return sb.ToString();
            if (c != '\\') { sb.Append(c); continue; }
            char e = s[i++];
            switch (e)
            {
                case '"': sb.Append('"'); break;
                case '\\': sb.Append('\\'); break;
                case '/': sb.Append('/'); break;
                case 'b': sb.Append('\b'); break;
                case 'f': sb.Append('\f'); break;
                case 'n': sb.Append('\n'); break;
                case 'r': sb.Append('\r'); break;
                case 't': sb.Append('\t'); break;
                case 'u':
                    sb.Append((char)int.Parse(s.Substring(i, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture));
                    i += 4;
                    break;
                default: throw new FormatException($"JSON: bad escape at {i}");
            }
        }
    }

    static double Number(string s, ref int i)
    {
        int start = i;
        while (i < s.Length && "+-0123456789.eE".IndexOf(s[i]) >= 0) i++;
        if (i == start) throw new FormatException($"JSON: value expected at {i}");
        return double.Parse(s.Substring(start, i - start), NumberStyles.Float, CultureInfo.InvariantCulture);
    }
}
