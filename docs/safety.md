# Safety: why the PC is not allowed to control the signal

The system has two clocks and two failure domains, deliberately.

- **The ESP32** owns the phase deadline. It can only ever add time, only up to its
  own configured caps, and only while the phase is still open.
- **The PC** observes and asks. It cannot shorten a phase, cannot set an absolute
  time, and cannot act at all once its heartbeat stops.

## Bounds

| Failure | Consequence |
|---|---|
| Vision misses a pedestrian | Fixed-time crossing. This is the original behaviour, not a new risk. |
| Vision flags a false positive | One extra 7 s, at most twice per cycle. |
| PC crashes mid-phase | Requests stop; the granted extension stays (it is already bounded). |
| UART unplugged | Heartbeat times out after 1.5 s, firmware refuses everything. |
| Stale request arrives late | Rejected on `cycle` mismatch or on the 1.5 s close guard. |
| Runaway request loop | Refused after 2 grants; each grant is clamped to 7 s. |
| `millis()` rollover at 49.7 days | Rollover-safe comparison (`(int32_t)(now - deadline)`) used throughout. |

The formal statement: **for any sequence of requests the PC can produce, the
pedestrian phase length is bounded by `PED_GREEN + PED_CLEARANCE + 2 × 7 s`.** The
bound holds without any assumption about the PC being correct, so a bug in the vision
stack cannot produce an unbounded signal.

## Ordering rules

1. The extension is applied to the current phase's absolute deadline, never to a
   newly computed one, so two grants compose predictably.
2. A grant is refused when less than 1.5 s remains. Extending this late would make
   the pedestrian signal's own deadline meaningless.
3. Extensions reset at each phase boundary. Nothing carries over into the next cycle.
4. The next phase starts at the *scheduled* boundary, not at the moment the loop
   happened to notice. Otherwise a slow loop pass would silently stretch every cycle.

## What is deliberately not implemented

- No "shorten the phase" request. Not needed, and it is the dangerous direction.
- No learned end-to-end controller. A policy you cannot read is a policy you cannot
  defend in front of a crossing.
- No VLM in the timing path. A language model is advisory at most: it can raise a
  flag for a human or annotate a log, never move a deadline.
- No automatic restart of a stuck phase from the PC. If the MCU is confused, the
  correct behaviour is to notice, not to paper over it.

## Things that are still real risks

Honest list, for the report:

- **Lamp failure is not detected.** A burned-out LED is not reported to the PC. Real
  signals have conflict monitors; this prototype does not.
- **The 1.5 s close guard is a soft guarantee.** It assumes the UART is not delayed by
  more than that. Serial is fast and dedicated, but this is not a hard real-time bus.
- **Single camera, no redundancy.** Occlusion by a stopped lorry means no observation.
  The failure is "no extension", which is the safe direction, but it is a failure.
- **No pedestrian push-button.** The cycle is free-running, so a pedestrian who
  arrives mid-cycle waits for the next one.

## Fault-injection matrix

Every fault below is exercised without hardware by `pc/tools/fault_check.py`
(13/13 checks) or the pytest suite (100 tests). The firmware clamp rules are also
tested against the real v0.2.0 board by `pc/tools/hw_check.py` (7/7).

| Fault injected | Expected safe behaviour | Evidence |
|---|---|---|
| Malformed / truncated protocol line | Ignored by serial reader; malformed `/state` or `/extend` reply becomes `LinkError`, never a crash | `fault_check`, `test_http_link.py`, `test_protocol.py` |
| Stale cycle request | Refused by firmware / simulator (`stale cycle`) | `hw_check` 7/7 + `fault_check` |
| Oversized request (60 s) | Clamped to the 7 s per-grant cap | `hw_check` + `fault_check` |
| More than 2 grants in one cycle | Third request refused (`grant cap reached`) | `hw_check` + `fault_check` |
| Request inside last 1.5 s | Refused (`too close to phase end`) | `hw_check` + `fault_check` |
| Request in vehicle phase | Refused (`not a pedestrian phase`) | `hw_check` + `fault_check` |
| PC heartbeat silence | `pc_link` false after 1.5 s; firmware ignores requests; recovers on contact | `fault_check` on `SimulatedSignal`; firmware source logic |
| HTTP / socket timeout | `LinkError`; controller drops state and runs on fixed timing; recovers next poll | `fault_check`, `test_http_link.py`, `test_controller.py` |
| Link dead for whole session | Session completes; zero requests | `fault_check` |
| ACK lost after firmware applied grant | `state.grants` advanced → outcome recovered from state, no duplicate request or grant | `test_controller.py`, `fault_check` |
| Camera / MJPEG stream drops | Controller closes old source, logs reconnect, reopens after `camera.reconnect_s` and continues | `test_controller.py`, `fault_check`; `camera.reconnect_s: 1.0` default |
| No firmware state | No speculative request; fixed timing | `test_controller.py`, `fault_check` |

Not covered by automated tests: `millis()` rollover across 49.7 days (rollover-safe
comparison is used in firmware; not practical to soak here), physical lamp failure,
and UART noise on a physical unplug (serial timeout/reopen path exists in
`SerialLink`, hardware check only exercises the connected state).
