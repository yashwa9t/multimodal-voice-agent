"""Splits the model's token stream into speakable chunks for streaming TTS.

The first chunk is cut aggressively (first clause / a few words) because it
decides time-to-first-audio. Later chunks are cut at sentence boundaries, which
sounds more natural; the TTS has the first chunk's playback time to catch up.
"""
from __future__ import annotations

import re

_SENTENCE_END = ".!?"
_CLAUSE_END = ",;:—–"
_ABBREV = {"mr", "mrs", "ms", "dr", "st", "vs", "etc", "e.g", "i.e", "approx", "no", "fig"}
_MARKDOWN = re.compile(r"[*_#`>|~]+")
_EMOJI = re.compile("[\U00010000-\U0010ffff☀-➿]")
_SPACES = re.compile(r"\s+")


def clean_for_speech(text: str) -> str:
    text = _MARKDOWN.sub("", text)
    text = _EMOJI.sub("", text)
    return _SPACES.sub(" ", text).strip()


class SpeechChunker:
    def __init__(self, first_min_words: int = 3, first_max_words: int = 10, min_words: int = 4, max_words: int = 28, clause_words: int = 14):
        self.first_min_words = first_min_words
        self.first_max_words = first_max_words
        self.min_words = min_words
        self.max_words = max_words
        self.clause_words = clause_words
        self.buf = ""
        self.emitted = 0

    def push(self, delta: str) -> list[str]:
        self.buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            chunk = clean_for_speech(self.buf[:cut])
            self.buf = self.buf[cut:].lstrip()
            if chunk:
                out.append(chunk)
                self.emitted += 1
        return out

    def flush(self) -> list[str]:
        chunk = clean_for_speech(self.buf)
        self.buf = ""
        if chunk:
            self.emitted += 1
            return [chunk]
        return []

    # ------------------------------------------------------------------
    def _find_cut(self) -> int | None:
        first = self.emitted == 0
        text = self.buf
        # Only a boundary char *followed by whitespace* counts ("3.5" or "e.g." mid-token don't).
        for i in range(len(text) - 1):
            ch = text[i]
            if not text[i + 1].isspace():
                continue
            words = len(text[: i + 1].split())
            if ch in _SENTENCE_END:
                if self._is_abbreviation(text, i):
                    continue
                if first or words >= self.min_words:
                    return i + 1
            elif ch in _CLAUSE_END:
                if (first and words >= self.first_min_words) or words >= self.clause_words:
                    return i + 1
        # No punctuation yet: cut after `limit` complete words (a word still being
        # streamed in, i.e. not yet followed by whitespace, stays in the buffer).
        limit = self.first_max_words if first else self.max_words
        complete = list(re.finditer(r"\S+\s+", text))
        if len(complete) >= limit:
            return complete[limit - 1].end()
        return None

    @staticmethod
    def _is_abbreviation(text: str, i: int) -> bool:
        if text[i] != ".":
            return False
        j = i - 1
        while j >= 0 and not text[j].isspace():
            j -= 1
        token = text[j + 1 : i].lower()
        return token in _ABBREV or (len(token) == 1 and token.isalpha())
