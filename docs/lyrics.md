# Lyrics: the words of a song, timed to its vocal

`sing-pitch lyrics <song>` gives an imported song its **Lyrics**: the text, and for every word the moment it is sung
in *this* version of the song. They are kept in the song's folder as `lyrics.json`, and with Reference: Melody the
window shows them over the bottom of the plot while the song plays.

```
uv run sing-pitch lyrics "vedrai"                      # text from LRCLIB
uv run sing-pitch lyrics "wind of change" --file w.txt # text pasted into a file (plain or LRC)
```

It needs the import extra (`uv sync --extra import`). The first run downloads the aligner model (~1.2 GB) into the
models folder, like the separator's. A 4-minute song then takes about 1.5 minutes on a laptop CPU. Nothing of it runs
while singing.

## The design in one paragraph

The **text** comes from [LRCLIB](https://lrclib.net), a free, open lyrics database (only the song's title and
duration are sent), or from a file the user pasted. The **times never come from LRCLIB**. A CTC model that hears
letters (MMS) runs on the song's separated vocal, and the text's letters are placed on that, in order, by forced
alignment (Viterbi). Lines not sung in this version may be skipped. Then a **check** marks lines it does not trust
and says whether the text belongs to this version at all.

## Why each choice: measured on 9 imported songs

Italian and English, studio, video and live versions. Eight have time-synced lyrics on LRCLIB, which serve as a rough
answer key (a line's start). The scripts are not in the repository; the numbers are below.

### LRCLIB's times are not used

On 5 of the 8 songs, LRCLIB's lines were **1.3 to 4.5 s off** the imported YouTube version, as one constant shift:
another intro. In one song (Wind of Change, the video) the version also has **one chorus less**, so LRCLIB's times
after it are 18 s late. The text is right; the times belong to another release. So the text is always aligned to the
imported vocal.

### MMS forced alignment, not Whisper

| | MMS forced alignment | Whisper small + text matching |
| --- | --- | --- |
| lines within 0.5 s of LRCLIB (after the constant shift), where the text matches the version | **83–100 %** (median error 0.06–0.25 s) | 29–93 % (0.22–1.89 s) |
| time for a 3:41 song (Ryzen 5 5500U, CPU) | ~66 s | ~41 s |
| model | 1.2 GB (`MahmoudAshraf/mms-300m-1130-forced-aligner`) | 464 MB |

Forced alignment is told the words and only has to find *when*; Whisper must first find *what*, and its word times
are coarser. On Wind of Change Whisper matched 46 % of the words, on La donna cannone 51 %. MMS runs through
`transformers` on the torch the import extra already has. `torchaudio` is not used: it ends at 2.11 and the app's
torch is 2.15. `ctc-forced-aligner` is not used either: it needs a C++ compiler to install. The Viterbi is ~60 lines
of numpy (`lyrics/align.py`).

### Skippable lines

Plain forced alignment must place every letter, so lines a version does not sing get squeezed into a moment between
others. `align.py` may leave out a run of lines at `skip_cost` per letter. Measured:

- At skip_cost 6, Wind of Change's three missing chorus lines were skipped. Two sung lines of other songs were also
  skipped (Whisper heard them sung).
- At 7–9 nothing was skipped on any of the 9 songs.
- The lines *after* the missing chorus were placed right either way. Whisper heard 73–100 % of their words where MMS
  put them, 18 s before LRCLIB's version.

So the default is **8**: it costs nothing on these songs and still leaves out whole runs of lines when there is no
room for them at all. Squeezed lines are caught by the check instead.

### The check

Whisper's transcript was the judge here: a line counts as confirmed when Whisper heard at least half of its words
within 1.5 s of where MMS placed it. 270 of the 291 placed lines were confirmed (93 %). Some of the other 21 are
lines Whisper itself missed.

- **Doubtful line:** sung faster than **0.05 s per letter** (squeezed in), or its letters average a log-probability
  below **−5.5**. This catches 48 % of the unconfirmed lines and 1 % of the confirmed ones. A confidence threshold of
  −4 would have caught 24 % and wrongly flagged 7 %, mostly a heavily processed voice (Think Fast).
- **Verdict "mismatch"** (the text is another song's, or very different): fewer than **12 %** of the lines heard
  clearly (log-probability above −2), or more than half skipped or doubtful. Lines heard clearly with the right
  lyrics: 22–100 %. With another song's lyrics: 0–4 %. That was 8 of 8 wrong pairings caught, 0 of 9 right ones
  flagged. Doubtful lines alone caught 1 of 8, because another song's lines still get plausible spacing.
- **Verdict "check":** more than 15 % of the lines skipped or doubtful. Of the 9 songs, only Wind of Change (the other
  version) got it.

## In the window

With Reference: Melody and a song that has `lyrics.json`, a strip over the bottom of the plot shows:

- **the line being sung**: the words already sung white, the word being sung yellow, the rest grey;
- **the next line** under it, smaller.

The line shows 0.4 s before its first word, so the eye is there in time. It stays until the next one is due, or 1.2 s
after its last word. In a pause, the next line comes up dimmed when it starts within 4 s. Skipped lines are never
shown. Doubtful lines are drawn in italics and dimmed: the words are right, the times may not be.

It follows the song heard, the one under the now-line, the same time as the Timeline's playhead, so it is right at any
Speed, after a jump, in a loop and in a replay. Before Start it shows the line where Start would begin.

It is a child of the plot, not a row of the layout. The window's size rules (#52, #66: no text may ever change the
window's size, since a resize under a running Take breaks the sync, #49) cannot be broken by it, and the mouse goes
through it to the plot. Run `sing-pitch lyrics --force` while the window is open, then choose the song again: the new
file is read (it is read again only when it changed).

Code: `ui/lyrics_view.py` (`moment()` decides what shows at a song time; `LyricsOverlay` draws it), wired in
`MainWindow._show_lyrics_of` and next to each `timeline.set_playhead`.

## lyrics.json

Song times in original-tempo seconds (they hold at any Speed), like `sections.json`. A skipped line keeps its text
with no times. `format` lets a later version refuse a file it does not know instead of misreading it.

```json
{"format": 1, "source": "lrclib", "source_ref": {"id": 38899685, "artist": "Luigi Tenco", "track": "Vedrai Vedrai"},
 "aligner": "mms-300m-1130-forced-aligner", "verdict": "ok", "created_at": "...",
 "lines": [{"text": "Quando la sera me ne torno a casa", "start_s": 11.6, "end_s": 16.2, "skipped": false,
            "confidence": -0.1, "doubtful": false,
            "words": [{"text": "Quando", "start_s": 11.6, "end_s": 12.2}, "..."]}]}
```

## Next

- Make them at import time (opt-out), and redo them from the window with pasted text.
- A small editor to nudge a line earlier or later.
