"""The waves a wind raises (JONSWAP's fetch-limited growth), and the trains they arrive as.

Unity's WaterGrid.cs / WindWaves.cs do the same sums; the numbers here are the reference.
    open sea   a long fetch: what comes in over a sea grid's open edge (WaterParams.waves)
    sheltered  the basin itself as the fetch: the short chop raised on the spot
"""
import numpy as np

G = 9.81
OPEN_FETCH_M = 20000.0


def sea_state(wind_ms: float, fetch_m: float):
    """(significant height m, peak period s) of the waves a steady wind raises over a fetch."""
    u = max(float(wind_ms), 0.1)
    x = min(G * fetch_m / u ** 2, 2.2e4)                       # past this the sea is fully grown
    return 0.0016 * np.sqrt(x) * u * u / G, u / (3.5 * G * x ** -0.33)


# share of the energy, period against the peak's, degrees off the heading, phase
TRAINS = ((0.45, 1.00, 0.0, 0.0), (0.25, 1.17, 11.0, 1.9), (0.18, 0.87, -14.0, 4.1), (0.12, 0.76, 21.0, 2.7))


def swell_gain(wind_ms: float, scene_wind_ms: float) -> float:
    """The photographed swell in another wind: itself in the photograph's, less in a calm, more in a blow."""
    ref = max(float(scene_wind_ms), 1.0)
    u = max(float(wind_ms), 0.0)
    return 0.35 + 0.65 * u / ref if u < ref else 1.0 + 0.05 * (u - ref)


def trains(wind_ms: float, fetch_m: float = OPEN_FETCH_M, min_period_s: float = 2.5):
    """[(amplitude m, period s, degrees off the heading, phase)]: their variance is Hs^2 / 16."""
    hs, tp = sea_state(wind_ms, fetch_m)
    return tuple((float(np.sqrt(2.0 * e) * hs / 4.0), float(max(tp * r, min_period_s)), a, ph) for e, r, a, ph in TRAINS)
