"""Protocol round-trip and robustness tests.

The firmware boot ROM prints non-JSON chatter on the same UART we use for control,
so "ignore anything that isn't ours" is a real requirement, not defensive padding.
"""

from __future__ import annotations

import json

import pytest

from adaptive_crossing.protocol import (
    Ack,
    Extend,
    Hello,
    Limits,
    PhaseState,
    Ping,
    decode,
    decode_all,
    dumps,
)


def test_state_round_trip():
    original = PhaseState(
        seq=812,
        cycle=44,
        phase="PED_CLEARANCE",
        phase_ms=7000,
        elapsed_ms=5200,
        end_in_ms=1800,
        ext_ms=7000,
        grants=1,
        pc_link=True,
    )
    decoded = decode(json.dumps(original.encode()))
    assert isinstance(decoded, PhaseState)
    assert decoded.cycle == 44
    assert decoded.phase == "PED_CLEARANCE"
    assert decoded.end_in_s == pytest.approx(1.8)
    assert decoded.is_pedestrian_phase
    assert decoded.grants == 1


def test_ack_round_trip():
    ack = Ack(id="44:1", ok=True, granted_ms=7000, end_in_ms=14800, reason="granted")
    decoded = decode(json.dumps(ack.encode()))
    assert isinstance(decoded, Ack)
    assert decoded.ok and decoded.granted_ms == 7000


def test_hello_carries_limits():
    hello = Hello(fw="1.0.0", limits=Limits(max_grants=2, want_ms_cap=7000, min_close_ms=1500))
    decoded = decode(json.dumps(hello.encode()))
    assert isinstance(decoded, Hello)
    assert decoded.limits.max_grants == 2
    assert decoded.limits.min_close_ms == 1500


def test_pc_messages_are_newline_framed_json():
    line = dumps(Extend(id="44:1", cycle=44, want_ms=7000, reason="track 7 slow"))
    assert line.endswith(b"\n")
    assert b'"t":"extend"' in line
    assert dumps(Ping(id="p1")).endswith(b"\n")


def test_boot_chatter_is_ignored():
    lines = [
        "ets Jun  8 2016 00:22:57\r\n",
        "rst:0x1 (POWERON_RESET),boot:0x13 (SPI_FAST_FLASH_BOOT)\r\n",
        "ho 0 tail 12 room 4\r\n",
        b"\x00\xff\xfe garbage\r\n",
        "",
        '{"t":"log","level":"warn","msg":"wifi not configured"}\n',
        '{"t":"state","seq":1,"cycle":1,"phase":"VEH_GREEN","phase_ms":12000,'
        '"elapsed_ms":0,"end_in_ms":12000,"ext_ms":0,"grants":0,"pc_link":false}\n',
    ]
    messages = decode_all(lines)
    assert len(messages) == 2


def test_truncated_json_is_dropped_not_raised():
    assert decode('{"t":"state","seq":1,"cyc') is None


def test_unknown_phase_rejected():
    with pytest.raises(ValueError):
        decode(
            '{"t":"state","seq":1,"cycle":1,"phase":"FLASHING","phase_ms":1,'
            '"elapsed_ms":0,"end_in_ms":1}'
        )


def test_missing_required_field_raises():
    with pytest.raises(ValueError):
        decode('{"t":"ack","id":"x","ok":true}')


def test_unknown_type_returns_none():
    assert decode('{"t":"telemetry","value":1}') is None
