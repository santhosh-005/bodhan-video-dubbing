"""Stages 6-8: speak each unit, check it by back-transcription, fit it into its time window."""

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import audio
from .bodhan import Bodhan
from .llm import LLM, LLMError
from .text import chunks, compare, digits, native_digits, numbers
from .translate import translate_text

log = logging.getLogger(__name__)

WORKERS = 4  # concurrent units per language
MAX_SPEEDUP = 1.2  # never speed speech up more than this, if shortening can avoid it
MAX_BORROW = 2.0  # seconds of the following pause a unit may run into
EARLY = 0.2  # seconds a unit may start before its source, into a silent pause (sync target is +-0.3 s)
GUARD = 0.15  # seconds kept free between two units
SHORTEN_TARGET = 0.9  # ask for this share of the words that would exactly fit, to leave some slack
MAX_SHORTEN = 2  # rounds of "shorten the English, translate again"
TTS_TRIES = 3  # attempts per chunk when the back-transcription looks wrong
MAX_MISSING = 0.25  # regenerate a chunk if more than this share of its text was not heard (omission)
MAX_EXTRA = 1.5  # ... or if it was heard this much longer than expected (repetition)
TTS_CHUNK_CHARS = 160  # Indic-Speak works best on a sentence or two

SHORTEN_PROMPT = """This English sentence will be dubbed, but its translation runs too long for its time slot.
Rewrite it in about WORDS words. Keep the meaning, every number (as digits), and every technical term and
letter label exactly. Do not add anything that is not in the sentence.
Reply with JSON only: {"text": "..."}

Sentence: TEXT"""


def speak(rows: list[dict], voices: list[str], lang: str, total: float, folder: Path,
          bodhan: Bodhan, llm: LLM, script: str, keep: list[str]) -> list[dict]:
    """Speak, check and fit every unit. A unit that fails is skipped with its reason; the rest go on.

    A unit's window is its own time, plus up to EARLY seconds of the pause before it and up to
    MAX_BORROW seconds of the pause after it (see window). If the speech is too long for the window
    even at MAX_SPEEDUP, the LLM shortens the English and the unit is translated and spoken again.
    Whatever is still over is sped up to fit, and reported.
    """
    clips = folder / ".clips"
    clips.mkdir(parents=True, exist_ok=True)

    def run(i: int) -> dict:
        try:
            return _speak_unit(rows, i, voices[i], lang, total, clips, bodhan, llm, script, keep)
        except Exception as e:  # one unit failing must not lose the whole language
            log.error("[%s] unit %d skipped: %s", lang, rows[i]["id"], e, extra={"lang": lang, "unit": rows[i]["id"]})
            return {**rows[i], "voice": voices[i], "skipped": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(run, range(len(rows))))


def _speak_unit(rows, i, voice, lang, total, clips, bodhan, llm, script, keep) -> dict:
    row = rows[i]
    dub_start, dub_limit = window(rows, i, total)
    budget = dub_limit - dub_start
    source, text = row["source"], row["translation"]
    rounds = []

    for n in range(MAX_SHORTEN + 1):
        wav, checks = speak_checked(text, lang, voice, clips / f"unit_{row['id']:03d}_r{n}.wav", bodhan)
        rounds.append({"source": source, "translation": text, "wav": wav, "duration": audio.wav_duration(wav), "checks": checks})
        if rounds[-1]["duration"] <= budget * MAX_SPEEDUP or n == MAX_SHORTEN:
            break
        words = max(3, int(len(source.split()) * budget / rounds[-1]["duration"] * SHORTEN_TARGET))
        shorter = shorten(source, words, llm)
        if not shorter:
            log.warning("[%s] unit %d: could not shorten without changing numbers", lang, row["id"],
                        extra={"lang": lang, "unit": row["id"]})
            break
        source, text = shorter, translate_text(shorter, keep, lang, bodhan, script)

    best = min(rounds, key=lambda r: r["duration"])
    speed = max(1.0, best["duration"] / budget)
    final = clips / f"unit_{row['id']:03d}.wav"
    if speed > 1.0:
        audio.speed_up(best["wav"], final, speed)
    else:
        final.write_bytes(best["wav"].read_bytes())

    qa = list(row["translation_qa"])
    if speed > MAX_SPEEDUP + 0.005:
        qa.append(f"sped up {speed:.2f}x, above the {MAX_SPEEDUP}x target")
    cer = compare(best["translation"], " ".join(c["heard"] for c in best["checks"]))["cer"]
    bad = [c for c in best["checks"] if not c["ok"]]
    if bad:
        qa.append(f"{len(bad)} chunk(s) still look repeated or truncated after {TTS_TRIES} tries")

    result = {**row, "source_spoken": best["source"], "translation": best["translation"], "voice": voice,
              "budget": round(budget, 3), "speech_duration": round(best["duration"], 3),
              "speed": round(speed, 3), "dub_start": round(dub_start, 3),
              "dub_end": round(dub_start + best["duration"] / speed, 3),
              "shorten_rounds": len(rounds) - 1, "tts_attempts": sum(c["attempts"] for c in best["checks"]),
              "cer": round(cer, 3), "chunks": best["checks"], "qa": qa, "clip": str(final)}
    trace = {k: result[k] for k in ("voice", "budget", "speech_duration", "speed", "dub_start", "dub_end",
                                    "shorten_rounds", "tts_attempts", "cer", "qa")}
    log.info("[%s] unit %d: %.2fs speech, budget %.2fs, speed %.2fx, CER %.2f, %d round(s)",
             lang, row["id"], best["duration"], budget, speed, cer, len(rounds),
             extra={"lang": lang, "unit": row["id"], "data": trace})
    return result


def window(rows: list[dict], i: int, total: float) -> tuple[float, float]:
    """Earliest start and latest end for unit i's dub.

    The pause between two units is shared: the later unit may start up to EARLY seconds into it,
    the earlier one may run up to MAX_BORROW seconds into it, and GUARD seconds stay silent between.
    """
    def early(gap: float) -> float:
        return min(EARLY, max(0.0, (gap - GUARD) / 2))

    row = rows[i]
    prev_end = rows[i - 1]["end"] if i else 0.0
    next_start = rows[i + 1]["start"] if i + 1 < len(rows) else total
    next_early = early(next_start - row["end"]) if i + 1 < len(rows) else 0.0
    start = row["start"] - early(row["start"] - prev_end)
    end = min(next_start - next_early - GUARD, row["end"] + MAX_BORROW, total)
    return start, max(end, row["end"])


def shorten(source: str, words: int, llm: LLM) -> str | None:
    """Ask the LLM for a shorter English version. Numbers must survive; one retry with feedback."""
    prompt = SHORTEN_PROMPT.replace("WORDS", str(words)).replace("TEXT", source)
    for _ in range(2):
        try:
            shorter = str(llm.ask_json(prompt)["text"]).strip()
        except (LLMError, KeyError, TypeError):
            return None
        if shorter and numbers(digits(shorter)) == numbers(digits(source)):
            return shorter
        prompt += f"\n\nYour answer changed the numbers. Use exactly these numbers, as digits: {numbers(source)}"
    return None


def speak_checked(text: str, lang: str, voice: str, out: Path, bodhan: Bodhan) -> tuple[Path, list[dict]]:
    """Speak text chunk by chunk. Back-transcribe each chunk and regenerate it if it does not match
    (Indic-Speak sometimes repeats or drops words). Keeps the best of TTS_TRIES attempts."""
    parts, checks = [], []
    for k, chunk in enumerate(chunks(text, TTS_CHUNK_CHARS)):
        chunk = native_digits(chunk, lang)
        best = None
        for attempt in range(TTS_TRIES):
            wav = bodhan.speak(chunk, lang, voice, out.with_name(f"{out.stem}_c{k}_a{attempt}.wav"), attempt)
            seconds = audio.wav_duration(wav)
            heard = bodhan.transcribe(wav, lang, seconds) if seconds < 30 else ""
            check = {"text": chunk, "heard": heard, **compare(chunk, heard), "attempts": attempt + 1}
            check["ok"] = check["missing"] <= MAX_MISSING and check["extra"] <= MAX_EXTRA
            score = check["missing"] + max(0.0, check["extra"] - 1)
            if best is None or score < best[2]:
                best = (wav, check, score)
            if check["ok"]:
                break
        parts.append(best[0])
        checks.append(best[1])
    audio.join(parts, out)
    return out, checks
