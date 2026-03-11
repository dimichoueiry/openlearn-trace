from __future__ import annotations

from pathlib import Path

from openlearn_trace.run import main


def test_runner_reports_tuple_syntax_hint(tmp_path, capsys, monkeypatch):
    script = tmp_path / "bad.py"
    script.write_text("z = np.random.randint(0, 10, size=(,2))\n", encoding="utf-8")
    monkeypatch.setattr("openlearn_trace.run.launch_scene", lambda *_, **__: Path("output/scenes/trace/SyntaxErrorScene.py"))

    rc = main([str(script)])
    out = capsys.readouterr().out

    assert rc == 1
    assert "SyntaxError" in out
    assert "Hint:" in out
    assert "(2,)" in out
    assert "Visualization:" in out


def test_runner_executes_valid_script(tmp_path):
    script = tmp_path / "ok.py"
    script.write_text("x = 1 + 1\n", encoding="utf-8")
    rc = main([str(script)])
    assert rc == 0
