"""Find a song's lyrics on LRCLIB (https://lrclib.net: a free, open lyrics database, no account or key).

Only the text is used. LRCLIB's own line times belong to the release it was timed on; on the imported YouTube
versions they were 1.3-4.5 s off in 5 songs of 9 (other intros), so the lines are always aligned to the imported
vocal instead (docs/lyrics.md). Only the song's title (and its duration, to pick the right version) is sent."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable

from .text import lines_of

API = "https://lrclib.net/api/search"
USER_AGENT = "sing-pitch (https://github.com/simonebonato/sing-pitch)"

# Words YouTube titles carry that are not part of the song's name
_NOISE = re.compile(r"\b(official( music)?( video| audio)?|music video|lyrics?( video)?|testo|hq|hd|4k|"
                    r"remaster(ed)?|visuali[sz]er|mmvideo|videoclip)\b", re.I)    # never words a song's name has


class LyricsNotFound(Exception):
    pass


@dataclass(frozen=True)
class FoundLyrics:
    lines: list[str]
    artist: str
    track: str
    duration_s: float | None
    lrclib_id: int


def search_query(title: str) -> str:
    """A YouTube title made into a search: brackets and words like "Official Video" taken out."""
    q = re.sub(r"[\(\[\{].*?[\)\]\}]", " ", title)
    q = _NOISE.sub(" ", q)
    q = re.sub(r"[-_|:•·,.!\"]+", " ", q)
    return " ".join(q.split())


def find(title: str, duration_s: float | None = None,
         fetch: Callable[[str], bytes] | None = None) -> FoundLyrics:
    """The best match for the song title: among the results with lyrics, the one closest in duration."""
    query = search_query(title) or title
    url = API + "?" + urllib.parse.urlencode({"q": query})
    try:
        results = json.loads((fetch or _get)(url))
    except (OSError, ValueError) as exc:          # no network, a timeout, not JSON
        raise LyricsNotFound(f"LRCLIB could not be asked ({exc})") from exc
    usable = [r for r in results if (r.get("plainLyrics") or r.get("syncedLyrics")) and not r.get("instrumental")]
    if not usable:
        raise LyricsNotFound(f"no lyrics on LRCLIB for {query!r}")
    best = min(usable, key=lambda r: abs((r.get("duration") or 0) - duration_s) if duration_s else 0)
    text = best.get("plainLyrics") or best.get("syncedLyrics")
    return FoundLyrics(lines_of(text), best.get("artistName", ""), best.get("trackName", ""),
                       best.get("duration"), int(best.get("id", 0)))


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()
