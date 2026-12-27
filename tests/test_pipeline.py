import json

import numpy as np
import pytest
import soundfile as sf

from audiocopy.cli import main
from audiocopy.pipeline import KINDS, Config, read_transcripts, run
from tests.conftest import make_voice

SR = 16000


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "in"
    (root / "sub").mkdir(parents=True)
    x = make_voice(1.0)
    sf.write(root / "a.wav", x, SR)
    sf.write(root / "a.flac", x, SR)
    sf.write(root / "sub" / "b.wav", np.stack([x, x], 1), SR * 2)
    (root / "a.txt").write_text("привет", encoding="utf-8")
    return root


def test_full_run(data, tmp_path):
    (data / "broken.wav").write_bytes(b"not audio")
    sf.write(data / "silent.wav", np.zeros(SR), SR)
    out = tmp_path / "out"
    seen = []
    r = run(Config(data, out, workers=2), lambda d, t: seen.append((d, t)))
    assert [n for n, _ in r.errors] == ["broken.wav", "silent.wav"]
    assert seen[-1] == (5, 5)
    assert len(r.entries) == 3 * (len(KINDS) + 1)
    lines = [json.loads(s) for s in r.manifest.read_text(encoding="utf-8").splitlines()]
    assert lines == r.entries
    assert len({e["audio"] for e in lines}) == len(lines)
    for e in lines:
        y, sr = sf.read(out / e["audio"])
        assert sr == SR and y.ndim == 1 and 0 < np.abs(y).max() <= 0.991
        assert e["duration"] == pytest.approx(len(y) / sr, abs=0.001)
        assert e.get("text") == (None if e["source"] == "sub/b.wav" else "привет")


def test_reproducible_and_independent_of_workers(data, tmp_path):
    def result(name, **kw):
        out = tmp_path / name
        r = run(Config(data, out, **kw))
        return {e["audio"]: (out / e["audio"]).read_bytes() for e in r.entries}

    one = result("o1", workers=1)
    assert one == result("o2", workers=3)
    other = result("o3", workers=1, seed=5)
    assert all(one[k] != other[k] for k in one if "original" not in k and "voice" not in k)


def test_single_voice_copy_varies_between_files(tmp_path):
    (tmp_path / "in").mkdir()
    for i in range(12):
        sf.write(tmp_path / "in" / f"{i}.wav", make_voice(0.3), SR)
    r = run(Config(tmp_path / "in", tmp_path / "o", copies={"voice": 1}, workers=2))
    assert len({e["params"]["voice"] for e in r.entries if e["kind"] == "voice"}) >= 3


def test_output_inside_input_is_not_reprocessed(data):
    cfg = Config(data, data / "out", copies={"noise": 1}, workers=1)
    assert len(run(cfg).entries) == len(run(cfg).entries) == 6


@pytest.mark.parametrize("text,key", [
    ("file,text\na.wav,\"да, конечно\"\n", "a.wav"),
    ("a.wav|да, конечно\n", "a.wav"),
    ("sub\\a.wav\tда, конечно\n", "sub/a.wav"),
])
def test_transcripts(tmp_path, text, key):
    p = tmp_path / "t.csv"
    p.write_text(text, encoding="utf-8")
    assert read_transcripts(p)[key] == "да, конечно"


def test_transcripts_duplicate(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("a.wav,x\na.wav,y\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_transcripts(p)


@pytest.mark.parametrize("extra", [
    ["--distance", "5", "1"], ["--snr", "9", "1"], ["--voices", "nope"],
    ["--synthetic", "nope"], ["--synthetic", "none"], ["--noise", "-1"], ["--noise-dir", "nope"],
])
def test_cli_rejects_bad_options(data, tmp_path, extra, capsys):
    assert main(["run", str(data), str(tmp_path / "o"), *extra]) == 2
    assert "Ошибка" in capsys.readouterr().err


def test_cli_ok(data, tmp_path):
    out = tmp_path / "o"
    args = ["--far", "0", "--move", "0", "--mix", "0", "--voice", "2", "--no-original"]
    assert main(["run", str(data / "a.wav"), str(out), *args, "--workers", "1"]) == 0
    assert len(list(out.rglob("*.wav"))) == 3
