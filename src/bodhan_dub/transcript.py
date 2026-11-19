"""Stages 1-4: audio, optional voice/music separation, speech regions, transcription, and the LLM plan."""

import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import audio
from .bodhan import Bodhan
from .llm import LLM, LLMError
from .text import digits, numbers

log = logging.getLogger(__name__)

PAD = 0.15  # seconds of context around each region sent to transcription
WORKERS = 4  # concurrent API calls
MAX_GAP = 1.5  # seconds; a longer pause always ends a unit, so silences stay silent


@dataclass
class Speech:
    segments: list[dict]  # transcribed speech regions: id, start, end, text
    wav: Path  # 16 kHz speech audio; the vocals stem when the soundtrack was separated
    total: float  # seconds: the video's duration, which the dubbed track must match
    background: Path | None = None  # music and effects stem, if separated
    skipped: list[dict] = field(default_factory=list)  # regions with no transcribed speech


def transcribe(video: Path, out: Path, bodhan: Bodhan, separate: str = "auto") -> Speech:
    """Extract audio, separate voice from music if needed, find speech regions, transcribe each.

    Indic-Transcribe returns text only, so a segment's timestamps are the boundaries of the
    speech region it came from. With separation, VAD and transcription run on the clean vocals,
    and the music stem is kept for the final mix.
    """
    work = out / ".work"
    work.mkdir(parents=True, exist_ok=True)

    wav = work / "audio.wav"
    audio.extract_audio(video, wav)
    total = audio.duration(video)  # the container, not the audio stream, which can be shorter
    regions = audio.speech_regions(wav)

    background = None
    if separate == "on" or (separate == "auto" and audio.has_background(wav, regions)):
        log.info("separating voice from background audio with Demucs (about real time on CPU)")
        vocals, background = audio.separate(video, work)
        audio.extract_audio(vocals, wav)
        regions = audio.speech_regions(wav)
    else:
        log.info("no background audio to keep (separate=%s); skipping separation", separate)
    log.info("found %d speech regions in %.1fs of audio", len(regions), total)

    def run(item):
        i, (start, end) = item
        clip = work / f"region_{i:03d}.wav"
        a, b = max(0.0, start - PAD), min(total, end + PAD)
        audio.cut(wav, a, b, clip)
        return bodhan.transcribe(clip, "en", seconds=b - a)

    with ThreadPoolExecutor(WORKERS) as pool:
        texts = list(pool.map(run, enumerate(regions)))

    speech = Speech(segments=[], wav=wav, total=total, background=background)
    for (start, end), text in zip(regions, texts):
        text = text.strip()
        if not text:
            speech.skipped.append({"start": round(start, 3), "end": round(end, 3), "reason": "no speech transcribed"})
            log.info("skip %.2f-%.2f: no speech transcribed", start, end, extra={"data": speech.skipped[-1]})
            continue
        speech.segments.append({"id": len(speech.segments), "start": round(start, 3), "end": round(end, 3), "text": text})

    log.info("transcribed %d segments", len(speech.segments))
    return speech


PLAN_PROMPT = """You are preparing an English video transcript for dubbing into other languages.

Below are speech segments from an automatic speech recogniser, in order: id, start and end time in seconds, text.
The recogniser adds no punctuation, sometimes writes in ALL CAPS, and sometimes mishears words.
KNOWN_TERMS
1. Clean each segment's text in place.
   - Add punctuation and normal sentence casing.
   - Fix words the recogniser clearly misheard, using the context.
   - Write numbers as digits, e.g. "two hundred fifty grams" becomes "250 grams".
   - Where a word would be ambiguous to a translator, use the clearer word the context means,
     e.g. "bank" meaning the side of a river becomes "riverbank".
   - Keep every word in its own segment. Never move words to another segment, even to complete a sentence.
   - Do not add, drop, summarise or explain anything.

2. For each segment, say whether its text ends at the end of a sentence ("ends": true) or the sentence
   continues into the next segment ("ends": false).

3. List glossary terms: the subject's technical terms and key concepts, plus names, labels and acronyms,
   that must be translated the same way every time. Set "keep" to true for terms that must stay exactly
   as written in English, such as code, product names, unit symbols and letter labels; false otherwise.

Reply with JSON only, one entry per segment, in this shape:
{"segments": [{"id": 0, "text": "...", "ends": true}], "glossary": [{"term": "...", "keep": false}]}

Segments:
SEGMENTS"""


def plan(segments: list[dict], out: Path, llm: LLM, user_terms: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """Stage 4: the LLM cleans each segment's English in place and marks sentence ends; code builds units.

    A unit is a run of segments that ends where a sentence ends, never spanning a long pause.
    Words never move between segments, so each unit keeps the exact timing of its speech.
    If the LLM fails, every segment becomes its own unit with its raw text: worse English, same timing.
    Terms from --glossary are shown to the LLM so it spells them right, and always win over its own.
    """
    user_terms = user_terms or []
    known = ""
    if user_terms:
        known = "These terms may appear; spell them exactly like this: " + ", ".join(t["term"] for t in user_terms) + "\n"
    lines = "\n".join(f'{s["id"]} [{s["start"]:.1f}-{s["end"]:.1f}] {s["text"]}' for s in segments)
    prompt = PLAN_PROMPT.replace("KNOWN_TERMS", known).replace("SEGMENTS", lines)

    try:
        reply = llm.ask_json(prompt)
    except LLMError as e:
        log.warning("plan failed (%s); using raw text, one unit per segment", e)
        reply = {}
    units = build_units(segments, reply)

    glossary = {t["term"].lower(): t for t in reply.get("glossary", []) if isinstance(t, dict) and t.get("term")}
    glossary.update({t["term"].lower(): t for t in user_terms})
    glossary = list(glossary.values())

    (out / "transcript.en.json").write_text(json.dumps(units, indent=2, ensure_ascii=False))
    (out / "glossary.json").write_text(json.dumps(glossary, indent=2, ensure_ascii=False))
    log.info("planned %d units from %d segments, %d glossary terms", len(units), len(segments), len(glossary))
    return units, glossary


def build_units(segments: list[dict], reply: dict) -> list[dict]:
    """Join segments into units using the LLM's cleaned text and sentence ends, checked in code."""
    cleaned = {c.get("id"): c for c in reply.get("segments", []) if isinstance(c, dict)}
    units, current = [], []
    for seg in segments:
        c = cleaned.get(seg["id"], {})
        text = str(c.get("text", "")).strip()
        if not same_length(text, seg["text"]) or not small_numbers_kept(text, seg["text"]):
            if cleaned:
                log.warning("segment %d: cleaned text rejected, using raw: %r", seg["id"], text[:60])
            text = seg["text"]
        current.append({**seg, "clean": text})

        nxt = segments[seg["id"] + 1] if seg["id"] + 1 < len(segments) else None
        long_pause = nxt is None or nxt["start"] - seg["end"] > MAX_GAP
        if c.get("ends", True) or long_pause:
            units.append({
                "id": len(units),
                "start": current[0]["start"],
                "end": current[-1]["end"],
                "text": " ".join(s["clean"] for s in current),
                "asr_text": " ".join(s["text"] for s in current),
                "segments": [s["id"] for s in current],
            })
            current = []
    return units


def small_numbers_kept(clean: str, raw: str) -> bool:
    """The cleaned text may not contain a small number (0-12) more often than the raw transcript.
    Catches the LLM inventing numbers. Larger numbers ("one eighty" -> 180) can't be checked this
    simply and are left alone."""
    have = Counter(n for n in numbers(digits(raw)) if n <= 12)
    want = Counter(n for n in numbers(clean) if n <= 12)
    return all(want[n] <= have[n] for n in want)


def same_length(clean: str, raw: str) -> bool:
    """Catch text that was dropped or moved between segments: word counts must roughly match.
    Numbers shrink when written as digits ("one hundred and ten" -> "110"), hence the loose bounds."""
    a, b = len(clean.split()), len(raw.split())
    return a > 0 and 0.6 * b - 1 <= a <= 1.3 * b + 1
