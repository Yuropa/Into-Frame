"""What things are made of, as the ear tells it: a small set of acoustic classes, read from the
material words the physics blocks carry. Impact, break and splash sounds are described here
once per class pair, so every scene with stone and iron in it shares the same takes."""
from __future__ import annotations

import re
from typing import Optional

CLASSES = ("stone", "metal", "wood", "glass", "earth", "gravel", "plant")
NONE = "none"                      # nothing solid to strike: water, cloth, a painted card

# first match wins; a thing is heard by what the blow lands on, so a timber bench on an iron frame is wood
_WORDS = (
    (NONE, ("painted image", "water surface", "cloth", "canvas", "fabric", "air")),
    ("metal", ("steel", "zinc", "copper", "bronze", "alumin", "hull (")),
    ("wood", ("timber", "wood", "log", "bark", "plank")),
    ("metal", ("iron", "metal", "lead", "brass")),
    ("stone", ("stone", "masonry", "brick", "concrete", "granite", "basalt", "rock", "slate", "paving", "cobble", "asphalt", "plaster", "tile", "ice")),
    ("glass", ("glass", "ceramic")),
    ("gravel", ("gravel", "scree", "shingle", "pebble")),
    ("earth", ("earth", "soil", "sand", "grass", "meadow", "mud", "turf", "snow", "dirt", "ground", "trail", "lawn")),
    ("plant", ("plant", "leaf", "flower", "petal", "reed", "hay")),
)


def acoustic_class(text: Optional[str]) -> str:
    s = (text or "").lower()
    for cls, words in _WORDS:
        if any(re.search(r"\b" + re.escape(w), s) for w in words):
            return cls
    return NONE


_STRIKER = {"stone": "A fist-sized rock", "metal": "A short iron bar", "wood": "A stout piece of wood", "glass": "A glass bottle"}
_STRUCK = {"stone": "a big granite block", "metal": "a thick iron railing", "wood": "a thick wooden deck plank", "glass": "a heavy glass pane",
           "earth": "soft grassy earth", "gravel": "a bed of loose gravel"}
_HEARD = {"stone": "hard dry clacks", "metal": "hard metallic clangs that ring briefly and die away", "wood": "solid hollow knocks on wood",
          "glass": "short bright clinks", "earth": "dull low muffled thuds", "gravel": "short crunching knocks"}
# sound level at 1 m of a 10 J blow, dB; the longest the sound may last, s; where its spectral centre may sit, Hz
_STRUCK_NUM = {"stone": (88, 0.7, (400, 9000)), "metal": (92, 1.8, (900, 12000)), "wood": (82, 0.7, (150, 5000)), "glass": (84, 0.9, (1500, 14000)),
               "earth": (70, 0.5, (40, 2500)), "gravel": (78, 0.7, (700, 10000))}
SEPARATE = " Each one is separate and sharp, with a full second of silence between them."
REFERENCE_J = 10.0


def impact(striker: str, struck: str) -> Optional[dict]:
    if striker not in _STRIKER or struck not in _STRUCK:
        return None
    level, longest, centre = _STRUCK_NUM[struck]
    return dict(id=f"impact_{striker}_{struck}", role="impact", kind="shot", striker=striker, struck=struck, level_db=level, reference_j=REFERENCE_J,
                longest_s=longest, centroid_hz=centre, attack_ms=25, keep=3, synth="impact",
                prompt=f"{_STRIKER[striker]} strikes {_STRUCK[struck]} several times, close up. Audio: {_HEARD[struck]}.{SEPARATE}")


def splashes() -> list[dict]:
    return [
        dict(id="splash_small", role="splash", kind="shot", upto_j=12.0, level_db=66, reference_j=3.0, longest_s=1.2, centroid_hz=(250, 9000), attack_ms=80, keep=3, synth="splash",
             prompt="A small pebble is dropped into calm deep water, three times, close up. Audio: a short clear plop with a tiny splash." + SEPARATE),
        dict(id="splash_large", role="splash", kind="shot", upto_j=None, level_db=80, reference_j=80.0, shortest_s=0.5, longest_s=2.2, centroid_hz=(200, 8000), attack_ms=200, keep=3, synth="splash",
             prompt="A heavy stone the size of a head plunges into a deep calm river, close up. Audio: one deep heavy splash and the water falling back, then quiet."),
    ]


def breaks(stuff: str) -> list[dict]:
    """How a plant of this stuff ("wood" or "stem") sounds when the wind breaks it."""
    if stuff == "wood":
        return [
            dict(id="break_wood_snap", role="break", stuff="wood", event="snap", kind="shot", level_db=95, longest_s=1.2, centroid_hz=(300, 9000), attack_ms=40, keep=3, synth="crack",
                 prompt="A thick dry tree branch cracks and breaks, several times, close up. Audio: a loud sharp splintering wooden crack." + SEPARATE),
            dict(id="break_wood_fall", role="break", stuff="wood", event="fall", kind="shot", level_db=85, shortest_s=0.6, longest_s=3.0, centroid_hz=(150, 9000), attack_ms=700, keep=2, synth=None,
                 prompt="A leafy tree topples over and lands on grass. Audio: leaves and branches swish through the air, then a heavy leafy crash on the ground, then quiet."),
        ]
    return [
        dict(id="break_stem_snap", role="break", stuff="stem", event="snap", kind="shot", level_db=48, longest_s=0.35, centroid_hz=(500, 12000), attack_ms=25, keep=3, synth="crack",
             prompt="A green plant stem is snapped, several times, extreme close up. Audio: a small crisp snap." + SEPARATE),
    ]
