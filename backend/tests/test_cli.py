import os
import subprocess
import sys
from pathlib import Path

from fluxion.cli import main

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"


def test_run_prints_a_header_and_the_final_state(capsys):
    assert main(["run", str(EXAMPLES / "decay.fx"), "--rows", "5"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "# t\ty"
    assert lines[1].split("\t") == ["0", "1"]
    t, y = map(float, lines[-1].split("\t"))
    assert t == 5.0 and abs(y - 0.00673795) < 1e-6  # exp(-5)


def test_rows_and_every(capsys):
    main(["run", str(EXAMPLES / "decay.fx"), "--every", "100"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 + 6  # header, t = 0,1,2,3,4,5


def test_second_order_equations_show_the_velocity_column(capsys):
    main(["run", str(EXAMPLES / "oscillator.fx"), "--rows", "2"])
    assert capsys.readouterr().out.splitlines()[0] == "# t\tx\tx_t"


def test_overrides(capsys):
    main(["run", str(EXAMPLES / "decay.fx"), "--t1", "1", "--dt", "0.001",
          "--method", "euler", "--rows", "1"])
    t, y = map(float, capsys.readouterr().out.strip().splitlines()[-1].split("\t"))
    assert t == 1.0 and abs(y - 0.3677) < 1e-3

    main(["run", str(EXAMPLES / "lorenz.fx"), "--param", "rho=0.5", "--t1", "20", "--rows", "1"])
    x = float(capsys.readouterr().out.strip().splitlines()[-1].split("\t")[1])
    assert abs(x) < 1e-3


def test_info_describes_the_problem(capsys):
    assert main(["info", str(EXAMPLES / "oscillator.fx")]) == 0
    out = capsys.readouterr().out
    assert "kind: ode   (linear)" in out
    assert "state variables: x, x_t" in out
    assert "dx/dt = x_t" in out and "dx_t/dt = -x" in out


def test_pde_files_are_not_solved_yet(capsys):
    assert main(["run", str(EXAMPLES / "heat.fx")]) == 2
    assert "Day 5" in capsys.readouterr().err
    assert main(["info", str(EXAMPLES / "grayscott.fx")]) == 0


def test_errors_show_the_line_and_a_caret(tmp_path, capsys):
    bad = tmp_path / "bad.fx"
    bad.write_text("x' = -q\ninit x = 1\n")
    assert main(["info", str(bad)]) == 1
    err = capsys.readouterr().err.splitlines()
    assert err[0] == f"{bad}:1:7: error: undefined name `q`."
    assert err[1] == "    x' = -q"
    assert err[2] == "    " + " " * 6 + "^"


def test_syntax_and_lexer_errors_are_reported_too(tmp_path, capsys):
    bad = tmp_path / "bad.fx"
    bad.write_text("x' = 1 +\n")
    assert main(["info", str(bad)]) == 1
    assert "expected an expression" in capsys.readouterr().err
    bad.write_text("x' = @\n")
    assert main(["info", str(bad)]) == 1
    assert "Unexpected character" in capsys.readouterr().err


def test_python_dash_m_works():
    env = dict(os.environ, PYTHONPATH=str(ROOT / "backend"))
    result = subprocess.run(
        [sys.executable, "-m", "fluxion", "run", str(EXAMPLES / "lorenz.fx"), "--rows", "3"],
        capture_output=True, text=True, env=env, cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[0] == "# t\tx\ty\tz"
