# Firmware — ESP32-CAM signal controller

Firmware 0.2.0. Runs a fixed-time cycle, drives five lamps, and honours bounded
extension requests from the PC. The same newline-delimited JSON protocol is carried
over **UART0** (USB-TTL adapter) and **HTTP** on the ESP32's own WiFi hotspot.
It also serves the OV2640 camera as MJPEG for the PC vision stack.

## Build and flash

```bash
pip install platformio
cd firmware/esp32cam_signal
pio run                 # compile only
pio run -t upload       # flash (needs IO0 -> GND, see docs/wiring.md)
pio device monitor      # 115200 baud
```

Flashing the AI-Thinker board is manual: fit the **IO0 → GND** jumper, press **RST**,
flash, then **remove the jumper** and press RST again. Leave the jumper on and the
board sits in the bootloader forever.

## What it owns

Everything that decides signal behaviour. The PC cannot shorten a phase, cannot set a
deadline, and cannot act once its heartbeat stops.

| Constant | Value | Where |
|---|---|---|
| Vehicle green | 12000 ms | `config.h` |
| Vehicle yellow | 3000 ms | `config.h` |
| All red | 2000 ms | `config.h` |
| Pedestrian green | 12000 ms | `config.h` |
| Pedestrian clearance | 7000 ms | `config.h` |
| Max extension per grant | 7000 ms | `config.h` |
| Max grants per pedestrian phase | 2 | `config.h` |
| Refuse inside | 1500 ms of phase end | `config.h` |
| PC heartbeat timeout | 1500 ms | `config.h` |
| State stream | 20 Hz | `config.h` |

## WiFi + camera + HTTP

The ESP32 raises its own SoftAP (`AdaptiveCrossing` / `crosswalk1234`, IP
`192.168.4.1`). Two `esp_http_server` instances are required:

| Endpoint | Port | Purpose |
|---|---|---|
| `GET /stream` | 80 | MJPEG camera stream (640×480 VGA in PSRAM) |
| `GET /health` | 81 | liveness / fw version, marks PC alive |
| `GET /state` | 81 | one state JSON line; polling is the heartbeat |
| `POST /extend` | 81 | one extend JSON body → one ack JSON line |

The stream handler loops for the life of the viewer. `esp_http_server` handles one
request per instance at a time, so keeping the stream on its own instance prevents
an open `/stream` from starving `/state` and `/extend` — that is what lets the PC ask
for an extension while it is watching the camera.

The signal controller is shared between the Arduino loop task and the HTTP server
task, so every read-modify-write of controller state is guarded by a FreeRTOS mutex
(`ctrl_lock`). Responses are built while locked and sent after unlocking; no network
or serial write ever happens inside the lock. Serial and HTTP both work at once.

## Protocol

Newline-delimited JSON at 115200 baud on UART0; the same JSON objects as HTTP bodies.

**From the firmware**

```json
{"t":"hello","fw":"0.2.0","proto":1,"limits":{"max_grants":2,"want_ms_cap":7000,"min_close_ms":1500}}
{"t":"state","seq":812,"cycle":44,"phase":"PED_CLEARANCE","phase_ms":14000,
 "elapsed_ms":5200,"end_in_ms":8800,"ext_ms":7000,"grants":1,"pc_link":true}
{"t":"ack","id":"44:1","ok":true,"granted_ms":7000,"end_in_ms":8800,"reason":"granted"}
```

**To the firmware**

```json
{"t":"ping","id":"p1712"}
{"t":"extend","id":"44:1","cycle":44,"want_ms":7000,"reason":"track 7 needs 9.4s"}
```

`ok:false` is a normal outcome, not an error. Reasons: `stale cycle`,
`not a pedestrian phase`, `grant cap reached`, `too close to phase end`,
`empty request`, `invalid json`.

## Rejection rules, in order

1. `cycle` does not match the current cycle → refused. A late request cannot extend a
   phase that has already ended.
2. Not in `PED_GREEN` or `PED_CLEARANCE` → refused.
3. Two grants already issued this phase → refused.
4. Less than 1500 ms remaining → refused. Extending now would make the signal's own
   deadline meaningless.
5. Otherwise grant `min(want_ms, 7000)`.

## Boot self-test

At startup each lamp lights for 120 ms in turn, then all five light together for
150 ms. If that does not happen, the wiring is wrong — check `config.h` against
`docs/wiring.md` before debugging anything else.

## Known limitation

`GPIO15` reads LOW at boot because of the lamp's resistor to GND, which suppresses the
ROM boot banner on UART0. Cosmetic: the app runs and `esptool` still sees the chip. If
the banner is wanted, move the pedestrian-red lamp to a free pin.
