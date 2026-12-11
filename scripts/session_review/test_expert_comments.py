"""Expert comment rows: reading, decoding, muting, picking and the live update.

    QT_QPA_PLATFORM=offscreen python3 scripts/session_review/test_expert_comments.py
"""
import json, os, pathlib, sys, tempfile, time, uuid

TMP = tempfile.TemporaryDirectory()
APP, ROOT = pathlib.Path(TMP.name) / "app", pathlib.Path(TMP.name) / "legacy_sessions"
os.environ.update(MASTOID_APP=str(APP), LEGACY_ROOT=str(ROOT), FIVRS_REVIEW_NO_3D="1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import subprocess  # noqa: E402
import numpy as np  # noqa: E402
from PyQt5 import QtCore, QtWidgets  # noqa: E402
import expert_comments as ec  # noqa: E402

app = QtWidgets.QApplication(sys.argv)
FOLDER = ROOT / "P05" / "Anatomy_A" / "session_003"
VIDEO = "P05_Anatomy_A_session_003.mp4"
FOLDER.mkdir(parents=True)
(FOLDER / "session.json").write_text("{}")
DATA = APP / "data"
(DATA / "audio").mkdir(parents=True)
(APP / "batches.json").write_text(json.dumps([{"batch": "1", "videos": [VIDEO]}]))


def tone(path, encoder):
    subprocess.run(["gst-launch-1.0", "-q", "audiotestsrc", "num-buffers=100", "samplesperbuffer=480", "!",
                    "audio/x-raw,rate=48000,channels=1", "!", "audioconvert", "!", *encoder.split(), "!", "filesink", f"location={path}"], check=True)


def note(who, start, ext):
    return dict(id=str(uuid.uuid4()), reviewerId=who, videoFilename=VIDEO, startTimeSec=start, durationSec=1.0,
                audioFile=f"audio/{ext}")


class FakePlayer:
    def __init__(self):
        self.started, self.stopped = [], 0

    def start(self, samples):
        self.started.append(samples)

    def stop(self):
        self.stopped += 1


def save(db):
    (DATA / "db.json").write_text(json.dumps(db))


def wait(check, seconds=10):
    end = time.time() + seconds
    while time.time() < end and not check():
        app.processEvents(QtCore.QEventLoop.AllEvents, 50)
        time.sleep(0.02)
    assert check()


tone(DATA / "audio/a.webm", "opusenc ! webmmux")
tone(DATA / "audio/b.m4a", "avenc_aac ! mp4mux")
db = dict(reviewers=[dict(id="zed", username="Zed"), dict(id="amy", username="Amy"), dict(id="idle", username="Idle")],
          reviews=[], annotations=[note("zed", 10.0, "a.webm"), note("amy", 10.5, "b.m4a")])
save(db)
(DATA / "accounts.json").write_text(json.dumps([dict(id="amy"), dict(id="zed"), dict(id="idle")]))
rows = [("zed", 0, 5, False), ("zed", 5.1, 9, False), ("zed", 20, 30, True)]
(DATA / "viewing.jsonl").write_text("".join(json.dumps(dict(reviewerId=w, videoFilename=VIDEO, hidden=h, **{"from": a, "to": b})) + "\n"
                                            for w, a, b, h in rows) + '{"cut sho')

assert ec.cases() == [("1", "1", FOLDER)]
experts = ec.read_experts(DATA, VIDEO)
assert [e.label for e in experts] == ["Expert 1", "Expert 2"] and experts[0].name == "Amy"  # joining order, no idle one
assert experts[1].played == [[0.0, 9.0]]  # joined across the seam; hidden playing does not count
for name in ("a.webm", "b.m4a"):
    samples = ec.decode(DATA / "audio" / name)
    assert 0.9 < len(samples) / ec.RATE < 1.2 and np.abs(samples).max() > 5000, (name, len(samples))

panel = ec.CommentPanel(214)
panel.player = FakePlayer()
host = QtWidgets.QWidget()
QtWidgets.QVBoxLayout(host).addWidget(panel)
host.resize(1200, 300)
host.show()
panel.set_session(pathlib.Path(TMP.name), 60.0)
assert panel.isHidden()  # not a case of the review site
panel.set_session(FOLDER, 60.0)
assert panel.isVisible() and panel.combo_source.currentText() == "Review site"
wait(lambda: all(n.samples is not None for n in panel._notes()))
panel.set_view((0.0, 60.0), 10.2)
assert "Expert 2" in panel.label.text()

level = lambda a, b: int(np.abs(panel._sound()[int(a * ec.RATE):int(b * ec.RATE)]).max())
assert level(0, 9.9) == 0 and level(10.1, 10.4) > 1000 and level(11.1, 11.4) > 1000
panel._toggle_mute(1)
assert level(10.1, 10.4) == 0 and level(11.1, 11.4) > 1000
panel._toggle_mute(1)

panel.sync(3.0, True, 1.0)
panel.sync(3.02, True, 1.0)
assert len(panel.player.started) == 1 and len(panel.player.started[0]) == 61 * ec.RATE - 3 * ec.RATE
panel.sync(8.0, True, 1.0)  # a jump restarts the sound there
assert len(panel.player.started) == 2
panel.sync(8.1, True, 2.0)  # silent at other speeds
assert panel.player.stopped and panel._expected is None

heard, froms = [], []
panel.finished.connect(lambda: heard.append(1))
panel.play_from.connect(froms.append)
amy = experts_first = panel.rows.experts[0].notes[0]
panel.pick(amy)
assert froms == [5.5] and panel.highlight() == (5.5, 10.5)
assert level(10.05, 10.45) == 0 and level(10.6, 11.4) > 1000  # only the picked comment
panel.sync(11.0, True, 1.0)
assert not heard
panel.sync(11.5, True, 1.0)
assert heard
panel.end_solo()
assert level(10.1, 10.4) > 1000
panel.step(-1)
assert panel.rows.selected.start == 10.0
panel.rows.repaint()

panel.rows.selected = None
db["annotations"].append(note("amy", 40.0, "a.webm"))
save(db)
wait(lambda: len(panel.rows.experts[0].notes) == 2)  # saved on a phone, shown here by itself
wait(lambda: all(n.samples is not None for n in panel._notes()))
db["annotations"].append(note("amy", 50.0, "missing.webm"))
save(db)
wait(lambda: any(n.failed for n in panel._notes()))
panel.rows.repaint()
assert "Example" not in panel.label.text()
(DATA / "EXAMPLE").write_text("")
panel._update_label()
assert "Example, not real data" in panel.label.text()
panel.shutdown()
print("ok expert comments")
