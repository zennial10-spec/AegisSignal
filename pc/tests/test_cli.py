"""CLI wiring tests.

These caught a real regression: ``probe`` still referenced ``SerialLink`` after the
CLI moved to the ``make_link`` factory. Cheap tests over the command layer are worth
having for exactly that reason.
"""

from __future__ import annotations

from adaptive_crossing import cli
from adaptive_crossing.protocol import PhaseState


class FakeLink:
    def __init__(self) -> None:
        self.opened = False
        self.closed = False

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.closed = True

    def poll(self):
        return [
            PhaseState(
                seq=1, cycle=1, phase="PED_GREEN", phase_ms=12000,
                elapsed_ms=0, end_in_ms=12000, ext_ms=0, grants=0, pc_link=True,
            )
        ]

    def send(self, message) -> None:
        pass


def test_probe_runs_through_the_link_factory(monkeypatch, capsys):
    fake = FakeLink()
    monkeypatch.setattr(cli, "make_link", lambda *a, **k: fake)
    code = cli.main(["probe", "--port", "COM_TEST", "--seconds", "0.05"])
    assert code == 0
    assert fake.opened and fake.closed
    assert "PED_GREEN" in capsys.readouterr().out


def test_probe_returns_nonzero_when_silent(monkeypatch):
    fake = FakeLink()
    fake.poll = lambda: []  # type: ignore[assignment]
    monkeypatch.setattr(cli, "make_link", lambda *a, **k: fake)
    assert cli.main(["probe", "--port", "COM_TEST", "--seconds", "0.05"]) == 1


def test_check_config_runs(capsys):
    assert cli.main(["check-config"]) == 0
    assert "calibration self-check OK" in capsys.readouterr().out
