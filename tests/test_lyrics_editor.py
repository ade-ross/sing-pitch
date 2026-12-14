"""The Lyrics editor (lyrics/edit.py, ui/lyrics_editor.py): move lines, mark them sung or not, correct a line's text;
the change shows in the window's Lyrics row at once, lyrics.json changes only on Save."""
import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest

from sing_pitch.lyrics import edit, store
from sing_pitch.lyrics.store import LyricLine, Lyrics, LyricWord
from sing_pitch.ui.lyrics_editor import LyricsEditor


def line(text, start, step=0.5, skipped=False, doubtful=False):
    words = text.split()
    if skipped:
        return LyricLine(text, [LyricWord(w, None, None) for w in words], None, None, True, None, False)
    timed = [LyricWord(w, start + i * step, start + (i + 1) * step) for i, w in enumerate(words)]
    return LyricLine(text, timed, timed[0].start_s, timed[-1].end_s, False, -1.0, doubtful)


LYRICS = Lyrics([line("first line here", 10.0), line("missing in this version", 0, skipped=True),
                 line("third one", 20.0, doubtful=True)], "file", {"name": "t"}, "test", "now", "check")


# --- the edits --------------------------------------------------------------------------------------------------------
def test_moving_lines_moves_every_word_and_a_moved_line_is_no_longer_doubtful():
    moved = edit.shift(LYRICS, [0, 2], 0.25)
    first, third = moved.lines[0], moved.lines[2]
    assert first.start_s == 10.25 and [w.start_s for w in first.words] == [10.25, 10.75, 11.25]
    assert third.start_s == 20.25 and not third.doubtful
    assert moved.lines[1] == LYRICS.lines[1]                      # a line not sung has no time to move
    assert edit.shift(LYRICS, [0], -30).lines[0].start_s == 0.0   # never before the song's start


def test_a_line_marked_not_sung_loses_its_times_and_one_put_back_fills_the_gap_around_it():
    gone = edit.set_sung(LYRICS, [0], False)
    assert gone.lines[0].skipped and gone.lines[0].start_s is None and gone.lines[0].text == "first line here"
    back = edit.set_sung(LYRICS, [1], True).lines[1]
    assert not back.skipped and back.start_s == LYRICS.lines[0].end_s and back.end_s == LYRICS.lines[2].start_s
    starts = [w.start_s for w in back.words]
    assert starts == sorted(starts) and back.words[-1].end_s == pytest.approx(back.end_s)


def test_a_corrected_text_keeps_the_lines_place_and_spreads_its_words_by_their_letters():
    fixed = edit.set_text(LYRICS, 0, "first lines are here").lines[0]
    assert (fixed.start_s, fixed.end_s) == (LYRICS.lines[0].start_s, LYRICS.lines[0].end_s)
    assert [w.text for w in fixed.words] == ["first", "lines", "are", "here"]
    lengths = [w.end_s - w.start_s for w in fixed.words]
    assert lengths[1] > lengths[2]                                 # "lines" is longer than "are"
    assert edit.set_text(LYRICS, 0, "  ") is LYRICS                # nothing typed: nothing changes


# --- the editor window --------------------------------------------------------------------------------------------
@pytest.fixture
def editor(qtbot, tmp_path):
    store.save(tmp_path, LYRICS)
    seen = []
    ed = LyricsEditor("Song", tmp_path, LYRICS, seen.append)
    qtbot.addWidget(ed)
    ed.seen = seen
    return ed


def test_later_and_earlier_move_the_selected_lines_by_the_step_and_tell_the_window(editor, tmp_path):
    editor.select([0])
    editor.step_box.setValue(0.5)
    QTest.mouseClick(editor.later_button, QtCore.Qt.LeftButton)
    assert editor.lyrics.lines[0].start_s == 10.5 and editor.seen[-1] == editor.lyrics
    assert editor.table.item(0, 0).text() == "0:10.50" and editor.unsaved
    QTest.mouseClick(editor.earlier_button, QtCore.Qt.LeftButton)
    QTest.mouseClick(editor.earlier_button, QtCore.Qt.LeftButton)
    assert editor.lyrics.lines[0].start_s == 9.5 and editor.selected() == [0]
    assert store.load(tmp_path) == LYRICS                          # nothing written before Save


def test_save_writes_lyrics_json_and_not_sung_hides_a_line(editor, tmp_path):
    editor.select([2])
    QTest.mouseClick(editor.not_sung_button, QtCore.Qt.LeftButton)
    assert editor.lyrics.lines[2].skipped and editor.table.item(2, 2).text() == "not sung"
    QTest.mouseClick(editor.save_button, QtCore.Qt.LeftButton)
    assert store.load(tmp_path) == editor.lyrics and not editor.unsaved


def test_revert_goes_back_to_the_last_save_and_closing_saves(editor, tmp_path):
    editor.select([0])
    editor.later()
    editor.revert()
    assert editor.lyrics == LYRICS and editor.seen[-1] == LYRICS and not editor.unsaved
    editor.later()
    editor.close()
    assert store.load(tmp_path).lines[0].start_s == pytest.approx(10.1)


def test_typing_a_lines_text_corrects_it(editor):
    editor.table.item(0, 1).setText("first line there")
    assert [w.text for w in editor.lyrics.lines[0].words] == ["first", "line", "there"]


# --- from the window --------------------------------------------------------------------------------------------------
def test_a_double_click_on_the_lyrics_row_opens_the_editor_and_its_changes_show_in_the_row(tmp_path):
    from app_speed import APP_SPEED
    from qa_helpers import NOTES, singing_song
    from sing_pitch.qa import QA

    song = singing_song(tmp_path, notes=NOTES * 2, tail_s=1.0)
    first = line("one two", 0.5, step=0.3)
    store.save(song.dir, Lyrics([first], "file", {}, "test", "now", "ok"))
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        qa.set("reference_box", "Melody")
        qa.set("song_box", song.meta.title)
        row = qa.window._lyrics_view
        QTest.mouseDClick(row, QtCore.Qt.LeftButton)
        ed = qa.window._lyrics_editor
        assert ed is not None and ed.isVisible() and ed.lyrics.lines[0].text == "one two"
        ed.select([0])
        ed.step_box.setValue(5.0)
        ed.later()
        assert row.lyrics.lines[0].start_s == pytest.approx(5.5)    # shown at once, before any Save
        ed.save()
        ed.close()
        assert store.load(song.dir).lines[0].start_s == pytest.approx(5.5)


# --- review of PR #86 -------------------------------------------------------------------------------------------------
def test_lines_put_back_in_the_same_gap_share_it_by_their_letters_and_never_run_into_the_next_line():
    lyr = Lyrics([line("one two", 8.0), line("aaaa", 0, skipped=True), line("left out", 0, skipped=True),
                  line("bbbbbbbbbbbb", 0, skipped=True), line("four", 20.0)], "file", {}, "test", "now", "ok")
    gap_start, gap_end = lyr.lines[0].end_s, lyr.lines[4].start_s
    for chosen in ([1, 3], [1, 2, 3]):
        back = edit.set_sung(lyr, chosen, True).lines
        placed = [back[i] for i in chosen]
        assert placed[0].start_s == gap_start and placed[-1].end_s == pytest.approx(gap_end)
        for a, b in zip(placed, placed[1:]):
            assert a.end_s == pytest.approx(b.start_s)
        assert placed[-1].end_s - placed[-1].start_s > placed[0].end_s - placed[0].start_s   # 12 letters vs 4


def test_a_short_line_put_back_still_gets_the_minimum_length():
    lyr = Lyrics([line("one", 0.0), line("I", 0, skipped=True), line("a much longer line here", 0, skipped=True),
                  line("four", 2.5)], "file", {}, "test", "now", "ok")
    back = edit.set_sung(lyr, [1, 2], True).lines
    assert back[1].end_s - back[1].start_s >= edit.MIN_LINE_S - 1e-9
    assert back[2].end_s == pytest.approx(2.5)


def test_two_gaps_with_the_same_bounds_stay_two_gaps():
    # lines moved over each other can give two gaps the same (end before, start after): each is still its own gap
    lyr = Lyrics([line("zero a b", 0.0, step=8 / 3), line("one", 0, skipped=True), line("two", 3.0, step=5.0),
                  line("three", 0, skipped=True), line("four", 3.0, step=2.0)], "file", {}, "test", "now", "ok")
    alone = edit.set_sung(lyr, [1], True).lines[1]
    assert edit.set_sung(lyr, [1, 3], True).lines[1] == alone


def test_the_table_follows_the_palette_so_a_dark_theme_stays_readable(editor):
    from PySide6 import QtGui

    pal = editor.table.palette()
    pal.setColor(QtGui.QPalette.Base, QtGui.QColor("#202020"))
    pal.setColor(QtGui.QPalette.Text, QtGui.QColor("#f0f0f0"))
    editor.table.setPalette(pal)
    editor._fill()
    assert editor.table.item(0, 1).data(QtCore.Qt.ForegroundRole) is None          # drawn in the palette's text
    skipped = editor.table.item(1, 1).foreground().color()
    assert skipped == editor.table.palette().color(QtGui.QPalette.Disabled, QtGui.QPalette.Text)


def test_an_emptied_line_text_is_refused_and_the_cell_shows_the_text_kept(editor):
    editor.table.item(0, 1).setText("   ")
    assert editor.lyrics == LYRICS and editor.table.item(0, 1).text() == "first line here"
    editor.table.item(0, 1).setText("  first   line here ")                # the same words: shown as kept
    assert editor.table.item(0, 1).text() == "first line here"


def test_an_editor_left_open_on_another_song_never_changes_the_row(tmp_path):
    from app_speed import APP_SPEED
    from qa_helpers import NOTES, singing_song
    from sing_pitch.qa import QA

    a = singing_song(tmp_path, notes=NOTES * 2, tail_s=1.0, title="Song A")
    b = singing_song(tmp_path, notes=NOTES * 2, tail_s=1.0, title="Song B")
    store.save(a.dir, Lyrics([line("song a words", 0.5, step=0.3)], "file", {}, "test", "now", "ok"))
    lyrics_b = Lyrics([line("song b words", 0.5, step=0.3)], "file", {}, "test", "now", "ok")
    store.save(b.dir, lyrics_b)
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        qa.set("reference_box", "Melody")
        qa.set("song_box", "Song A")
        row = qa.window._lyrics_view
        qa.window.edit_lyrics()
        ed = qa.window._lyrics_editor
        qa.set("song_box", "Song B")
        assert row.lyrics == lyrics_b
        ed.select([0])
        ed.later()                                                      # A's editor, B in the window
        assert row.lyrics == lyrics_b
        qa.set("song_box", "Song A")                                    # back to A: its unsaved edit shows
        assert row.lyrics == ed.lyrics
        ed.close()
