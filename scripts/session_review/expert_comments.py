"""Expert voice notes from the review site (mastoidapp), under the curves of the Review tab.

One row per expert: when they spoke (with the waveform), and which parts of the video they played.
Read only. On a machine without the review site nothing is added to the Review tab.

    MASTOID_APP   the site's folder (default ~/mastoidapp); notes are read from its data/ folder
    LEGACY_ROOT   the recordings the cases come from (default ~/legacy_render_data/legacy_sessions)

A notes folder that holds a file called EXAMPLE is labelled "example, not real data" wherever it is shown.
Coded notes may carry "domain" and "valence" ("positive" / "corrective") and "transcript"; none are required.
"""
from __future__ import annotations

import html
import json
import os
import pathlib
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, pyqtSignal

APP = pathlib.Path(os.environ.get("MASTOID_APP", pathlib.Path.home() / "mastoidapp"))
LEGACY_ROOT = pathlib.Path(os.environ.get("LEGACY_ROOT", pathlib.Path.home() / "legacy_render_data" / "legacy_sessions"))
RATE = 24000
PLAIN, POSITIVE, CORRECTIVE = "#C9A86A", "#3987E5", "#E0703A"
LEADS = (("at the comment", 0.0), ("3 s before", 3.0), ("5 s before", 5.0), ("10 s before", 10.0))


def video_name(folder) -> str:
    """The review site's filename for a session folder: P05/Anatomy_A/session_003."""
    return "_".join(pathlib.Path(folder).resolve().parts[-3:]) + ".mp4"


def cases():
    """[(case number, batch, session folder)] in review order, or [] where there is no review site."""
    try:
        batches = json.loads((APP / "batches.json").read_text())
        out, number_of = [], 0
        for batch in batches:
            for name in batch["videos"]:
                number_of += 1
                person, _, letter, _, number = pathlib.Path(name).stem.split("_")
                folder = LEGACY_ROOT / person / f"Anatomy_{letter}" / f"session_{number}"
                if (folder / "session.json").exists():
                    out.append((str(number_of), batch["batch"], folder))
        return out
    except (OSError, ValueError, KeyError, TypeError):
        return []


def sources():
    """[(label, notes folder)]"""
    out = []
    for label, folder in (("Review site", APP / "data"), ("Example", APP / "study" / "example_comments")):
        if label == "Review site" and (APP / "batches.json").exists() or (folder / "db.json").exists():
            out.append((label, folder))
    return out


class Note:
    def __init__(self, raw, folder):
        self.id = raw["id"]
        self.start = float(raw["startTimeSec"])
        self.duration = float(raw["durationSec"])
        self.path = folder / raw["audioFile"]
        self.domain = raw.get("domain") or ""
        self.valence = raw.get("valence") or ""
        self.transcript = raw.get("transcript") or ""
        self.samples = None
        self.failed = False

    @property
    def stop(self):
        return self.start + self.duration


class Expert:
    def __init__(self, label, name):
        self.label, self.name = label, name
        self.notes, self.played, self.reviewed = [], [], False


def read_experts(folder, video):
    """Every reviewer who played, marked or commented on this video, numbered in the order they first signed in."""
    folder = pathlib.Path(folder)
    try:
        db = json.loads((folder / "db.json").read_text())
    except (OSError, ValueError):
        return []
    spans = {}
    try:
        for line in (folder / "viewing.jsonl").read_text().splitlines():
            try:
                span = json.loads(line)
                if span["videoFilename"] == video and not span.get("hidden"):
                    spans.setdefault(span["reviewerId"], []).append((float(span["from"]), float(span["to"])))
            except (ValueError, KeyError, TypeError):
                continue
    except OSError:
        pass
    reviewers = db.get("reviewers", [])
    order = _sign_in_order(folder, reviewers)
    out = []
    for person in reviewers:
        expert = Expert(f"Expert {order[person['id']]}", person.get("username", ""))
        expert.notes = sorted((Note(n, folder) for n in db.get("annotations", [])
                               if n["reviewerId"] == person["id"] and n["videoFilename"] == video), key=lambda n: n.start)
        expert.played = merge(spans.get(person["id"], []))
        expert.reviewed = any(r["reviewerId"] == person["id"] and r["videoFilename"] == video and r["reviewed"]
                              for r in db.get("reviews", []))
        if expert.notes or expert.played or expert.reviewed:
            out.append((order[person["id"]], expert))
    return [expert for _, expert in sorted(out, key=lambda item: item[0])]


def _sign_in_order(folder, reviewers):
    """db.json moves a reviewer to the end at each sign-in; accounts.json keeps the order they joined in."""
    ids = [person["id"] for person in reviewers]
    try:
        accounts = json.loads((folder / "accounts.json").read_text())
        joined = [a["id"] for a in (accounts if isinstance(accounts, list) else accounts.values()) if "id" in a]
    except (OSError, ValueError, AttributeError, TypeError):
        joined = []
    ordered = [i for i in joined if i in ids] + sorted(i for i in ids if i not in joined)
    return {i: k + 1 for k, i in enumerate(ordered)}


def merge(spans, join=0.3):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + join:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def decode(path):
    """Mono samples of any recording the site accepts (Opus from desktops, AAC from iPhones)."""
    command = ["gst-launch-1.0", "-q", "filesrc", f"location={path}", "!", "decodebin", "!", "audioconvert", "!",
               "audioresample", "!", f"audio/x-raw,format=S16LE,rate={RATE},channels=1", "!", "fdsink", "fd=1", "sync=false"]
    done = subprocess.run(command, capture_output=True, timeout=120)
    samples = np.frombuffer(done.stdout[:len(done.stdout) // 2 * 2], np.int16)
    if done.returncode or not len(samples):
        raise ValueError(done.stderr.decode(errors="replace")[:200] or "no sound")
    return samples


class Player:
    """Plays samples from a moment on, beside the app's own clock."""

    def __init__(self):
        self.process = None

    def start(self, samples):
        self.stop()
        if shutil.which("aplay"):
            command = ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(RATE), "-c", "1", "--buffer-time=120000", "-"]
        elif shutil.which("pw-cat"):
            command = ["pw-cat", "-p", "--raw", "--rate", str(RATE), "--channels", "1", "--format", "s16", "-"]
        else:
            return
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.process = process

        def feed():
            try:
                process.stdin.write(samples.tobytes())
                process.stdin.close()
            except (OSError, ValueError):
                pass  # stopped

        threading.Thread(target=feed, daemon=True).start()

    def stop(self):
        process, self.process = self.process, None
        if process is not None:
            process.kill()
            process.wait()


class CommentRows(QtWidgets.QWidget):
    """The rows themselves, on the same time axis as the curves above."""

    seek = pyqtSignal(float)
    picked = pyqtSignal(object)
    mute = pyqtSignal(int)
    ROW = 26

    def __init__(self, gutter):
        super().__init__()
        self.gutter = gutter
        self.experts, self.muted = [], set()
        self.span, self.t, self.duration = (0.0, 1.0), 0.0, 1.0
        self.selected = None
        self.setMouseTracking(True)

    def sizeHint(self):
        return QtCore.QSize(400, max(len(self.experts), 1) * self.ROW)

    def _x(self, t):
        start, stop = self.span
        return self.gutter + (t - start) / (stop - start) * max(self.width() - self.gutter - 8, 1)

    def _box(self, row, note):
        a, b = self._x(max(note.start, self.span[0])), self._x(min(note.stop, self.span[1]))
        return QtCore.QRectF(a, row * self.ROW + 3, max(b - a, 12), self.ROW - 6)

    def paintEvent(self, _):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("#0F2433"))
        font = painter.font()
        font.setPointSize(9)
        for row, expert in enumerate(self.experts):
            top = row * self.ROW
            quiet = row in self.muted
            for a, b in expert.played:
                if b >= self.span[0] and a <= self.span[1]:
                    left, right = self._x(max(a, self.span[0])), self._x(min(b, self.span[1]))
                    painter.fillRect(QtCore.QRectF(left, top + 1, max(right - left, 1), self.ROW - 2), QtGui.QColor("#1B3B52"))
            painter.setPen(QtGui.QColor("#1E3A4F"))
            painter.drawLine(0, top + self.ROW - 1, self.width(), top + self.ROW - 1)
            painter.setFont(font)
            painter.setPen(QtGui.QColor("#6F879A" if quiet else "#E6EEF5"))
            painter.drawText(QtCore.QRectF(8, top, 90, self.ROW), Qt.AlignVCenter | Qt.AlignLeft, expert.label)
            count = len(expert.notes)
            text = "muted" if quiet else ("no comments" if not count else f"{count} comment{'s' if count > 1 else ''}")
            painter.setPen(QtGui.QColor("#6F879A"))
            painter.drawText(QtCore.QRectF(92, top, self.gutter - 98, self.ROW), Qt.AlignVCenter | Qt.AlignLeft, text)
            for note in expert.notes:
                if note.stop >= self.span[0] and note.start <= self.span[1]:
                    self._draw_note(painter, row, note, quiet)
        if not self.experts:
            painter.setPen(QtGui.QColor("#9BB0C3"))
            painter.drawText(self.rect(), Qt.AlignCenter, "No expert has reviewed this case yet")
        if self.experts and self.span[0] <= self.t <= self.span[1]:
            painter.setPen(QtGui.QPen(QtGui.QColor("#FFFFFF"), 1))
            x = self._x(self.t)
            painter.drawLine(QtCore.QLineF(x, 0, x, self.height()))

    def _draw_note(self, painter, row, note, quiet):
        box = self._box(row, note)
        color = QtGui.QColor({"positive": POSITIVE, "corrective": CORRECTIVE}.get(note.valence, PLAIN))
        speaking = note.start <= self.t < note.stop
        color.setAlpha(80 if quiet else 255 if speaking or note is self.selected else 190)
        painter.fillRect(box, color)
        if note.samples is not None and len(note.samples) and box.width() > 24 and note.duration > 0:
            pixels = int(box.width())
            start = max(self.span[0] - note.start, 0.0)
            length = (min(note.stop, self.span[1]) - max(note.start, self.span[0])) * RATE
            edges = np.clip((start * RATE + np.arange(pixels + 1) / pixels * length).astype(int), 0, len(note.samples) - 1)
            peaks = np.maximum.reduceat(np.abs(note.samples[::8].astype(np.int32)), np.minimum(edges[:-1] // 8, max((len(note.samples) - 1) // 8, 0)))
            top = max(float(np.abs(note.samples[::8].astype(np.int32)).max()), 1.0)
            painter.setPen(QtGui.QColor(11, 28, 44, 170))
            middle = box.center().y()
            painter.drawLines([QtCore.QLineF(box.left() + k, middle - h, box.left() + k, middle + h)
                               for k, h in enumerate(peaks / top * (box.height() / 2 - 1)) if h >= 0.5])
        if note.domain:
            chip = QtCore.QRectF(box.left(), box.top(), 12, box.height())
            painter.fillRect(chip, color)
            painter.setPen(QtGui.QColor("#FFFFFF"))
            painter.drawText(chip, Qt.AlignCenter, ("M" if "microscope" in note.domain.lower() else note.domain[0].upper()))
        if note.failed:
            painter.setPen(QtGui.QColor("#0B1C2C"))
            painter.drawText(box, Qt.AlignCenter, "!")
        if note is self.selected or speaking:
            painter.setPen(QtGui.QPen(QtGui.QColor("#FFFFFF"), 2 if note is self.selected else 1))
            painter.drawRect(box)

    def _hit(self, position):
        row = position.y() // self.ROW
        if not 0 <= row < len(self.experts):
            return None, None
        for note in reversed(self.experts[row].notes):
            if note.stop >= self.span[0] and note.start <= self.span[1] and self._box(row, note).contains(QtCore.QPointF(position)):
                return row, note
        return row, None

    def mousePressEvent(self, event):
        row, note = self._hit(event.pos())
        if note is not None:
            self.picked.emit(note)
        elif row is not None and event.x() < self.gutter:
            self.mute.emit(row)
        elif event.x() >= self.gutter:
            self._seek(event)

    def mouseMoveEvent(self, event):
        row, note = self._hit(event.pos())
        if event.buttons() & Qt.LeftButton and note is None and event.x() >= self.gutter:
            self._seek(event)
        tip = ""
        if note is not None:
            tip = f"{self.experts[row].label} at {int(note.start // 60)}:{note.start % 60:04.1f}, {note.duration:.1f} s"
            tip += f"\n{note.valence} {note.domain}".rstrip() if note.domain or note.valence else ""
            tip += f"\n{note.transcript}" if note.transcript else ""
        elif row is not None and event.x() < self.gutter:
            tip = f"{self.experts[row].name}\nClick to mute or unmute"
        self.setToolTip(tip)

    def _seek(self, event):
        fraction = (event.x() - self.gutter) / max(self.width() - self.gutter - 8, 1)
        self.seek.emit(self.span[0] + float(np.clip(fraction, 0.0, 1.0)) * (self.span[1] - self.span[0]))


class CommentPanel(QtWidgets.QWidget):
    seek = pyqtSignal(float)
    play_from = pyqtSignal(float)
    finished = pyqtSignal()          # the picked comment has been heard to its end
    changed = pyqtSignal()
    _decoded = pyqtSignal(int)

    def __init__(self, gutter):
        super().__init__()
        self.session_folder = None
        self.duration = 1.0
        self.solo = None
        self.player = Player()
        self._expected = None
        self._mix = None
        self._stamp = None
        self._generation = 0
        self._pool = ThreadPoolExecutor(2)
        self._cache = {}
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(2)
        bar = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Expert comments")
        title.setStyleSheet("color: #9BB0C3; font-weight: bold;")
        bar.addWidget(title)
        self.combo_source = QtWidgets.QComboBox()
        self.combo_source.currentIndexChanged.connect(lambda *_: self.reload())
        bar.addWidget(self.combo_source)
        self.button_previous = QtWidgets.QPushButton("Previous")
        self.button_next = QtWidgets.QPushButton("Next")
        self.button_previous.clicked.connect(lambda: self.step(-1))
        self.button_next.clicked.connect(lambda: self.step(1))
        bar.addWidget(self.button_previous)
        bar.addWidget(self.button_next)
        bar.addWidget(QtWidgets.QLabel("Start"))
        self.combo_lead = QtWidgets.QComboBox()
        for name, seconds in LEADS:
            self.combo_lead.addItem(name, seconds)
        self.combo_lead.setCurrentIndex(2)
        self.combo_lead.currentIndexChanged.connect(lambda *_: self.changed.emit())
        bar.addWidget(self.combo_lead)
        self.label = QtWidgets.QLabel("")
        bar.addWidget(self.label, 1)
        layout.addLayout(bar)
        self.rows = CommentRows(gutter)
        self.rows.seek.connect(self._row_seek)
        self.rows.picked.connect(self.pick)
        self.rows.mute.connect(self._toggle_mute)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.rows)
        layout.addWidget(self.scroll, 1)
        self._decoded.connect(self._on_decoded)
        # A note recorded on a phone shows up here a moment after it is saved.
        self.watcher = QtCore.QTimer(self)
        self.watcher.setInterval(2000)
        self.watcher.timeout.connect(self._check)
        for label, folder in sources():
            self.combo_source.addItem(label, str(folder))
        if os.environ.get("FIVRS_COMMENTS") == "example":
            self.combo_source.setCurrentIndex(max(self.combo_source.findText("Example"), 0))
        self.hide()

    # ---- data
    @property
    def folder(self):
        path = self.combo_source.currentData()
        return pathlib.Path(path) if path else None

    def set_session(self, folder, duration):
        self.session_folder, self.duration = pathlib.Path(folder), duration
        self.rows.muted.clear()
        # Only the recordings the review site shows have comments.
        known = {path.resolve() for *_, path in cases()}
        shown = self.folder is not None and self.session_folder.resolve() in known
        self.setVisible(shown)
        if shown:
            self.watcher.start()
            self.reload()
        else:
            self.watcher.stop()
            self.rows.experts = []
            self._mix = None

    def _signature(self):
        out = []
        for name in ("db.json", "viewing.jsonl"):
            try:
                status = (self.folder / name).stat()
                out.append((status.st_mtime_ns, status.st_size))
            except OSError:
                out.append(None)
        return out

    def _check(self):
        if self.isVisible() and self._signature() != self._stamp:
            self.reload()

    def reload(self):
        if self.session_folder is None or self.folder is None:
            return
        self._stamp = self._signature()
        self._generation += 1
        picked = self.rows.selected.id if self.rows.selected else None
        self.rows.experts = read_experts(self.folder, video_name(self.session_folder))
        self.rows.selected = next((n for n in self._notes() if n.id == picked), None)
        if self.rows.selected is None:
            self.solo = None
        for note in self._notes():
            key = str(note.path)
            if key in self._cache:
                note.samples = self._cache[key]
            else:
                self._pool.submit(self._decode, note, key, self._generation)
        height = max(len(self.rows.experts), 1) * self.rows.ROW
        self.rows.setMinimumHeight(height)
        self.scroll.setFixedHeight(min(height, 8 * self.rows.ROW))
        self._mix = None
        self._update_label()
        self.rows.update()
        self.changed.emit()

    def _notes(self):
        return sorted((n for e in self.rows.experts for n in e.notes), key=lambda n: (n.start, n.id))

    def _decode(self, note, key, generation):
        try:
            note.samples = self._cache[key] = decode(note.path)
        except (OSError, ValueError, subprocess.SubprocessError):
            note.failed = True
        try:
            self._decoded.emit(generation)
        except RuntimeError:
            pass  # the window is gone

    def _on_decoded(self, generation):
        if generation == self._generation:
            self._mix = None
            self._expected = None  # pick the new sound up at the next frame
            self.rows.update()

    # ---- choosing
    def _toggle_mute(self, row):
        self.rows.muted ^= {row}
        self._mix = self._expected = None
        self.rows.update()

    def _row_seek(self, t):
        self.clear_pick()
        self.seek.emit(t)

    def clear_pick(self):
        if self.rows.selected is not None or self.solo is not None:
            self.rows.selected = self.solo = None
            self._mix = self._expected = None
            self._update_label()
            self.changed.emit()

    def end_solo(self):
        """The picked comment stays marked; everyone is audible again."""
        self.solo = None
        self._mix = self._expected = None

    def pick(self, note):
        """Play the moments before a comment, then that comment alone."""
        self.rows.selected = self.solo = note
        self._mix = self._expected = None
        self._update_label()
        self.changed.emit()
        self.play_from.emit(max(note.start - self.lead, 0.0))

    def step(self, by):
        notes = self._notes()
        if not notes:
            return
        if self.rows.selected in notes:
            index = notes.index(self.rows.selected) + by
        else:
            after = [k for k, n in enumerate(notes) if n.start > self.rows.t]
            index = (after[0] if after else len(notes)) - (1 if by < 0 else 0)
        self.pick(notes[int(np.clip(index, 0, len(notes) - 1))])

    @property
    def lead(self):
        return float(self.combo_lead.currentData() or 0.0)

    def highlight(self):
        """(start, stop) of the stretch of behavior just before the picked comment."""
        note = self.rows.selected
        return None if note is None or self.isHidden() else (max(note.start - self.lead, 0.0), note.start)

    # ---- time
    def set_view(self, span, t):
        self.rows.span, self.rows.t = span, t
        if self.solo is None and self.rows.selected is not None and t > self.rows.selected.stop + 1.0:
            self.rows.selected = None
        if self.solo is None:
            self._update_label()
        self.rows.update()

    def _update_label(self):
        example = self.folder is not None and (self.folder / "EXAMPLE").exists()
        speaking = [(e, n) for e in self.rows.experts for n in e.notes
                    if n is self.rows.selected or (self.rows.selected is None and n.start <= self.rows.t < n.stop)]
        text = "   ".join(f"{e.label}{', ' + n.valence if n.valence else ''}{', ' + n.domain if n.domain else ''}"
                          f"{': “' + n.transcript + '”' if n.transcript else ''}" for e, n in speaking[:2])
        if len(speaking) > 2:
            text += f"   and {len(speaking) - 2} more"
        prefix = "<b style='color:#F0B35E'>Example, not real data.</b>  " if example else ""
        self.label.setText(prefix + html.escape(text))
        self.label.setMinimumWidth(1)

    def _sound(self):
        if self._mix is None:
            mix = np.zeros(int((self.duration + 1.0) * RATE), np.int32)
            for row, expert in enumerate(self.rows.experts):
                for note in expert.notes:
                    if note.samples is None or (note is not self.solo if self.solo else row in self.rows.muted):
                        continue
                    at = int(note.start * RATE)
                    part = note.samples[:min(int(note.duration * RATE) + RATE // 4, len(mix) - at)]
                    if len(part):
                        mix[at:at + len(part)] += part
            self._mix = np.clip(mix, -32768, 32767).astype(np.int16)
        return self._mix

    def sync(self, t, playing, speed):
        """Called every frame. Sound follows the app's clock; it is off at any speed but 1x."""
        if not playing or speed != 1.0 or self.isHidden():
            if self._expected is not None:
                self.player.stop()
                self._expected = None
            return
        if self._expected is None or abs(t - self._expected) > 0.3:
            sound = self._sound()
            self.player.start(sound[min(int(t * RATE), len(sound)):])
        self._expected = t
        if self.solo is not None and t >= min(self.solo.stop, self.duration - 0.05):
            self.finished.emit()

    def stop(self):
        self.player.stop()
        self._expected = None

    def shutdown(self):
        self.watcher.stop()
        self.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
