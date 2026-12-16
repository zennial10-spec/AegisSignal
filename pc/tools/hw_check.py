"""Hardware-in-the-loop check: does the real firmware enforce its own rules?

Run with the board flashed and the PC connected over UART:

    python tools/hw_check.py --port COM3

It waits for a pedestrian phase, then exercises every rejection rule on the real
device — not the simulator. This is the evidence for the claim in docs/safety.md
that the MCU, not the PC, is the thing enforcing the caps.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running as `python tools/hw_check.py` from the pc directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_crossing.link import SerialLink
from adaptive_crossing.protocol import Ack, Extend, PhaseState, Ping

PASS = "PASS"
FAIL = "FAIL"


def drain(link: SerialLink, seconds: float = 0.05) -> list:
    end = time.monotonic() + seconds
    out = []
    while time.monotonic() < end:
        out.extend(link.poll())
        time.sleep(0.01)
    return out


def wait_state(link: SerialLink, predicate, timeout: float) -> PhaseState | None:
    deadline = time.monotonic() + timeout
    last: PhaseState | None = None
    while time.monotonic() < deadline:
        for message in link.poll():
            if isinstance(message, PhaseState):
                last = message
                if predicate(message):
                    return message
        link.send(Ping(id=f"hw{int(time.monotonic() * 1000)}"))
        time.sleep(0.02)
    return last


def request(link: SerialLink, request_id: str, cycle: int, want_ms: int = 7000) -> Ack | None:
    link.send(Extend(id=request_id, cycle=cycle, want_ms=want_ms, reason="hw check"))
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        for message in link.poll():
            if isinstance(message, Ack) and message.id == request_id:
                return message
        time.sleep(0.01)
    return None


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{PASS if ok else FAIL}  {name}" + (f"  — {detail}" if detail else ""))
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=115200)
    args = parser.parse_args()

    link = SerialLink(args.port, args.baud)
    link.open()
    results: list[bool] = []
    try:
        print("waiting for a pedestrian phase with time to ask...")
        state = wait_state(
            link,
            lambda s: s.phase in ("PED_GREEN", "PED_CLEARANCE") and s.end_in_ms > 3000,
            timeout=45.0,
        )
        if state is None or state.phase not in ("PED_GREEN", "PED_CLEARANCE"):
            print("could not reach a pedestrian phase")
            return 2
        print(f"phase={state.phase} cycle={state.cycle} end_in={state.end_in_ms}ms")

        # 1. stale cycle is refused
        ack = request(link, "hw:stale", state.cycle - 1)
        results.append(check("stale cycle refused", ack is not None and not ack.ok
                             and ack.reason == "stale cycle", ack.reason if ack else "no ack"))

        # 2. first grant succeeds and pushes the deadline
        before = state.end_in_ms
        ack = request(link, "hw:1", state.cycle)
        results.append(check("first grant accepted",
                             ack is not None and ack.ok and ack.granted_ms == 7000,
                             f"granted={ack.granted_ms}ms reason={ack.reason}" if ack else "no ack"))
        if ack is not None and ack.ok:
            results.append(check("deadline moved forward by the grant",
                                 ack.end_in_ms > before, f"{before}ms -> {ack.end_in_ms}ms"))

        # 3. second grant allowed (cap is 2)
        ack2 = request(link, "hw:2", state.cycle)
        results.append(check("second grant accepted", ack2 is not None and ack2.ok,
                             ack2.reason if ack2 else "no ack"))

        # 4. third is refused by the cap
        ack3 = request(link, "hw:3", state.cycle)
        results.append(check("third grant refused (cap)",
                             ack3 is not None and not ack3.ok and ack3.reason == "grant cap reached",
                             ack3.reason if ack3 else "no ack"))

        # 5. oversized request is clamped by the firmware, not trusted
        # After two grants the pedestrian phase is 26 s plus 7 s clearance, then a
        # 17 s vehicle phase; the next pedestrian phase starts ~50 s from here.
        state = wait_state(link, lambda s: s.cycle != state.cycle and s.phase in ("PED_GREEN", "PED_CLEARANCE") and s.end_in_ms > 3000, timeout=70.0)
        if state is not None and state.phase in ("PED_GREEN", "PED_CLEARANCE"):
            ack4 = request(link, "hw:big", state.cycle, want_ms=60_000)
            results.append(check("oversized request clamped to 7000 ms",
                                 ack4 is not None and ack4.ok and ack4.granted_ms == 7000,
                                 f"granted={ack4.granted_ms}" if ack4 else "no ack"))
        else:
            results.append(check("reached next pedestrian phase for clamp test", False))

        # 6. request during a vehicle phase is refused. The pedestrian phase was
        # just extended, so allow a full extended pedestrian phase plus clearance
        # (up to 19 s + 7 s) before the vehicle phase starts.
        state = wait_state(
            link,
            lambda s: s.cycle != state.cycle and s.phase in ("VEH_GREEN", "VEH_YELLOW", "ALL_RED"),
            timeout=45.0,
        )
        if state is not None and state.phase in ("VEH_GREEN", "VEH_YELLOW", "ALL_RED"):
            ack5 = request(link, "hw:veh", state.cycle)
            results.append(check("request during vehicle phase refused",
                                 ack5 is not None and not ack5.ok
                                 and ack5.reason == "not a pedestrian phase",
                                 f"phase={state.phase} reason={ack5.reason if ack5 else 'no ack'}"))
        else:
            results.append(check("reached a vehicle phase", False))
    finally:
        link.close()

    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
