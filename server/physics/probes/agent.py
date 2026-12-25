"""The agent looks at what a probe produced and decides: accept, retry, or reject.

It is shown frames sampled through the clip (time-stamped, the tracked thing marked), the
question, the prompt the clip was made from, what was measured and what the probe proposes
to change. Without the API the decision falls to rules on the measurement alone
(`by_rule`), and says so.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Optional

MODEL = "anthropic:claude-sonnet-5-5"
TOOL = "record_probe_review"
SCHEMA = {
    "type": "object",
    "properties": {
        "same_object": {"type": "boolean", "description": "The thing keeps its identity, parts and size through the clip (a repainted backdrop is not a change)."},
        "answers_question": {"type": "boolean", "description": "The clip shows the event the question is about (it falls, it sways, it slides...), not something else."},
        "plausible": {"type": "boolean", "description": "The motion is what this object would physically do."},
        "tempo": {"type": "string", "enum": ["real-time", "slow motion", "fast", "cannot tell"]},
        "slowdown": {"type": "number", "description": "How many times slower than real life it plays (1 = real time)."},
        "size_of_motion": {"type": "string", "enum": ["too small", "about right", "exaggerated", "far exaggerated", "n/a"]},
        # flat, not one nested object: nested booleans came back as broken text (seen 18 Dec)
        "trust_ratio": {"type": "boolean", "description": "Ratios within the clip (bounce heights, decay per swing, a period against the red ball's fall, how deep it floats) can be believed."},
        "trust_angle": {"type": "boolean", "description": "Poses (how far it leans, where it bends) can be believed as a limit."},
        "trust_timing": {"type": "boolean", "description": "Anything in seconds can be believed."},
        "decision": {"type": "string", "enum": ["accept", "retry", "reject"],
                     "description": "accept: use the proposed changes that the trust flags allow. retry: the clip missed the question but a better prompt could get it. reject: this question cannot be answered this way for this object."},
        "retry_prompt": {"type": "string", "description": "For retry: the full replacement prompt for the video model (the object, the event, physical terms). Empty otherwise."},
        "note": {"type": "string"},
    },
    "required": ["same_object", "answers_question", "plausible", "tempo", "slowdown", "size_of_motion", "trust_ratio", "trust_angle", "trust_timing", "decision", "retry_prompt", "note"],
}
SYSTEM = (
    "You check generated video clips used to set physics parameters for objects in a 3D scene. Each clip was made by an "
    "image-to-video model from a drawn first frame and a prompt. Such clips are plausible pictures, not measurements: "
    "they often play in slow motion, exaggerate motion, or change the object. Judge as a physicist would. Say whether "
    "the clip answers the question, which kinds of reading deserve trust, and whether to accept the proposed changes, "
    "ask for one more clip with a better prompt, or give up on this question."
)
# clock_ref: a period of the object over the fall of a ball in the same clip: a ratio of two durations
# there, so trusted as a ratio is (the ball's own fall was checked against a parabola first)
TRUST_FOR = {"ratio": "ratio", "count": "ratio", "angle": "angle", "threshold": "ratio", "clock": "timing", "shape": "angle", "clock_ref": "ratio"}


def review(block: dict, result: dict, sheet, cache_dir: Optional[Path], model_id: str = MODEL, no_api: bool = False) -> dict:
    """{"reply": {...}, "usd", "cached", "by": "agent"}; raises without the API."""
    from pipeline.scene_plan.client import PlanModel
    reading = {k: v for k, v in (result.get("reading") or {}).items() if k not in ("track", "raw")}
    user = (
        f"The image is 8 frames sampled evenly through a {result.get('seconds', 4):.1f} second clip, in reading order, each stamped with its time; "
        f"a green ring marks what was tracked where a ring is drawn.\n\n"
        f"Object: {block['key']} ({block.get('what_it_is') or block['class']}), about {block['size_m'][1]:.2f} m tall, "
        f"{block.get('mass_kg', {}).get('v')} kg, {block.get('material', {}).get('v')}.\n"
        f"Question: {result['question']}\nProbe: {result['probe']}\nThe clip was asked for as: \"{result['prompt']}\"\n"
        f"Measured: {json.dumps(reading)[:2200]}\n"
        f"Proposed changes: {json.dumps([dict(path='.'.join(u['path']), value=u['value'], kind=u['kind'], note=u.get('note')) for u in result.get('updates') or []])[:1500]}\n\n"
        "The first frame is a flat drawing; the video model usually repaints the backdrop and floor and relights the object. That is "
        "expected. A striped staff at the left is a ruler (half-metre bands). A small red ball, where drawn, is a clock: it should "
        "fall freely from rest to the floor or the water like any dropped ball; whether it does is part of whether the clip can be trusted. "
        "Where a spectrogram of the soundtrack is shown under the frames, it is the clip's sound: judge the blows from it. "
        "A clip often leaves an object where the first frame drew it; say so in the note when you see that."
    )
    buf = io.BytesIO(); sheet.save(buf, format="JPEG", quality=80)
    key = hashlib.sha256(json.dumps([model_id, SYSTEM, user, SCHEMA, hashlib.sha256(buf.getvalue()).hexdigest()], sort_keys=True).encode()).hexdigest()[:20]
    cache = Path(cache_dir) / f"review_{key}.json" if cache_dir else None
    if cache is not None and cache.is_file():
        rec = json.loads(cache.read_text()); rec["cached"] = True
        return rec
    usd = 0.0
    for _ in range(2):                              # a call that came back without a decision is asked once more
        reply = PlanModel(model_id, no_api=no_api).read_photo(sheet, SYSTEM, user, TOOL, SCHEMA, max_tokens=1600,
                                                              purpose="Record whether this clip answers the question and what to do with its readings.")
        usd += float(reply.usd or 0.0)
        if (reply.data or {}).get("decision") in ("accept", "retry", "reject"):
            break
    rec = dict(reply=tidy(reply.data), model=reply.model, usd=round(usd, 4), cached=False, by="agent")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rec, indent=1))
    return rec


def tidy(reply) -> dict:
    """The reply with its trust flags gathered as {"ratio", "angle", "timing"}; flags that came
    back as text (a malformed call) read as false, and so does a missing decision."""
    r = dict(reply or {})
    t = r.get("trust") if isinstance(r.get("trust"), dict) else {}
    for k in ("ratio", "angle", "timing"):
        v = r.pop(f"trust_{k}", t.get(k, False))
        t[k] = v is True
    r["trust"] = t
    if r.get("decision") not in ("accept", "retry", "reject"):
        r["decision"] = "reject"; r["note"] = "(reply had no valid decision) " + str(r.get("note") or "")
    return r


def by_rule(result: dict) -> dict:
    """The decision without an agent: accept a reading the measurement itself calls good, for
    ratios and angles only; nothing in seconds."""
    ok = bool((result.get("reading") or {}).get("ok"))
    return dict(reply=dict(same_object=ok, answers_question=ok, plausible=ok, tempo="cannot tell", slowdown=1.0, size_of_motion="n/a",
                           trust=dict(ratio=ok, angle=ok, timing=False), decision="accept" if ok else "reject", retry_prompt="",
                           note="rule only (no agent looked at the clip): " + str((result.get("reading") or {}).get("why") or "the measurement holds")),
                usd=0.0, cached=False, by="rule")


# a reading from the soundtrack alone (update["source"] == "audio": what the struck object sounds like) stands on its own
# checks (enough blows, not clipped, one class clearly): the picture redrawing the object, or the review rejecting the
# clip for what it shows, does not block it; it lands with its confidence scaled by this when the review did not accept
AUDIO_UNREVIEWED = 0.7


def picture_accepted(reply: dict) -> bool:
    return reply.get("decision") == "accept" and bool(reply.get("same_object", True)) and bool(reply.get("answers_question", True))


def allowed(update: dict, reply: dict) -> bool:
    """Whether the review lets this update through. An audio reading passes on its own gate (audio_allowed)."""
    if update.get("source") == "audio":
        return audio_allowed(update, reply)
    if reply.get("decision") != "accept" or not reply.get("same_object", True) or not reply.get("answers_question", True):
        return False
    trust = reply.get("trust")
    if not isinstance(trust, dict):                 # a malformed reply trusts nothing
        return False
    return bool(trust.get(TRUST_FOR.get(update.get("kind"), "timing"), False))


def audio_allowed(update: dict, reply: dict) -> bool:
    """The audio gate: the update exists only where the soundtrack's own checks passed, so only a reply that is not a
    review at all blocks it (none, or not a dict). The picture's verdict (same_object, decision) only lowers its confidence."""
    return isinstance(reply, dict) and bool(reply)


def conf_for(update: dict, reply: dict) -> float:
    """The confidence an allowed update lands with: an audio reading whose clip's picture the review did not accept
    keeps AUDIO_UNREVIEWED of it."""
    c = float(update.get("conf", 0.0))
    if update.get("source") == "audio" and not picture_accepted(reply or {}):
        return round(c * AUDIO_UNREVIEWED, 3)
    return c
