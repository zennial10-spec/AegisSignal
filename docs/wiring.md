# Wiring, calibration and flashing

Verified on hardware: ESP32-CAM (ESP-32S module, ESP32-D0WD-V3, 4 MB flash) with a
CH9102 USB-TTL adapter.

## 1. Board pinout

The board has a **2×8 side header**, not a 6-pin bottom header. Labels read, as
printed on the silkscreen:

```
  TOP ROW (near the antenna)
  1      2      3     4     5     6     7     8
  3V3    I016   I00   GND   VCC   U0R   U0T   GND

  BOTTOM ROW
  1      2      3      4      5      6      7     8
  5V     GND    I012   I013   I015   I014   I02   I04
```

The UART pins are **U0R (top row 6)** and **U0T (top row 7)**. The GPIO-labelled
pins nearby (I016, I00) are *not* the serial port — connecting to them produces
total silence and is the easiest mistake to make on this board.

## 2. Connecting the CH9102

| CH9102 | ESP32-CAM | Note |
|---|---|---|
| +5V | BOTTOM row 1 (`5V`) | or TOP row 5 (`VCC`) — both feed the regulator |
| GND | any `GND` (TOP 4, TOP 8, or BOTTOM 2) | common ground |
| TXD | TOP row 6 (`U0R`) | adapter transmits → ESP receives |
| RXD | TOP row 7 (`U0T`) | ESP transmits → adapter receives |
| (jumper) | TOP row 3 (`I00`) → TOP row 4 (`GND`) | **only while flashing** |

### The three traps we hit, in order

1. **Wrong header pins.** U0R/U0T live on the top row of the side header. Wiring to
   I016/I00 gives zero bytes in both directions.
2. **No power LED.** The ESP32-CAM has no power indicator; the yellow square on the
   front is the flash LED (GPIO4), and the red LED on the back is code-controlled.
   A dark board is not evidence of anything.
3. **A shorted regulator looks like a working board.** One board was "warm" but
   measured **0 V on the 3V3 pin**. That warmth was leakage current; the chip was
   never running. Always measure **3V3 (top row 1) to GND**: it must read ~3.3 V.

### Prove the adapter separately

Before blaming the ESP32, short CH9102 `TXD` to `RXD` with a jumper and run:

```bash
python -m adaptive_crossing probe --port COM3   # or any serial echo test
```

A loopback echo proves the USB-TTL adapter and its driver are fine, isolating the
fault to the board or its wiring. That single test saved a lot of guessing.

### Flashing procedure

The board has no auto-reset circuit, so `esptool` cannot enter download mode on its
own. The reliable sequence:

1. Fit the **I00 → GND** jumper.
2. Press **RST** once.
3. `pio run -t upload`
4. **Remove the jumper** and press RST again to run the application.

Leave the jumper on and the board stays in the bootloader forever.

Confirm the link works with:

```bash
python -m esptool --port COM3 -b 115200 --before no-reset flash-id
```

Expected: `Chip type: ESP32-D0WD-V3`, `Detected flash size: 4MB`,
`Flash voltage set by a strapping pin: 3.3V`.

## 3. Lamps

The camera claims most pins, so the lamps use the bottom-row GPIOs:
`I012 I013 I015 I014 I02` — the SD-card pins, free when no card is fitted.

| Lamp | GPIO | Silkscreen | Boot note |
|---|---|---|---|
| Vehicle red | 12 | I012 | MTDI strapping: must read LOW at boot for 3.3 V flash — an LED to GND gives that |
| Vehicle yellow | 13 | I013 | — |
| Vehicle green | 14 | I014 | — |
| Pedestrian red | 15 | I015 | MTDO strapping: reads LOW at boot, suppresses the ROM banner (cosmetic) |
| Pedestrian green | 2 | I02 | must read LOW at boot — an LED to GND satisfies this |

Wiring per lamp: `GPIO → 220 Ω → LED → GND`, HIGH means lit.

**Verify with a power-cycle test**, not just a reset: unplug, replug, and confirm the
board boots and the lamp self-test (a slow chase, then all five on for 150 ms) runs.
Strapping-pin problems only show up on a cold boot.

If the board misbehaves at boot, move the vehicle-red lamp off GPIO12 first — it is
the one strapping pin whose wrong state can prevent booting at all.

## 4. Calibration

Distances come from a planar homography: four image points and the metres they
correspond to, measured with a tape.

```yaml
calibration:
  crossing_length_m: 4.0
  crosswalk_polygon: [[120, 300], [520, 300], [560, 470], [80, 470]]
  image_corners:  [[80, 470], [560, 470], [520, 300], [120, 300]]
  ground_corners: [[0.0, 0.0], [6.0, 0.0], [6.0, 4.0], [0.0, 4.0]]
```

Order matters: `image_corners[i]` and `ground_corners[i]` must be the same physical
point. `ground_corners` are metres, with `Y = 0` on the near curb.

Sanity check after editing:

```bash
python -m adaptive_crossing check-config
```

It prints what the zone centre maps to. A value near half the crossing length is
plausible; a negative or absurd number means two corners are swapped.

**Calibrate for the foot point, not the head.** The system projects ankles onto the
road; tape the corners where feet go, not where a person's silhouette appears.

## 5. Camera, WiFi and the two HTTP ports

The ESP32-CAM runs its own WiFi SoftAP: SSID `AdaptiveCrossing`, password
`crosswalk1234`, address `192.168.4.1`. No router is needed, and the laptop's
internet connection is untouched once it rejoins its own network.

| Endpoint | Purpose |
|---|---|
| `http://192.168.4.1/stream` (port 80) | OV2640 MJPEG stream, 640×480 VGA, for `--source esp32` |
| `http://192.168.4.1:81/health` | liveness, firmware version, also marks the PC alive |
| `http://192.168.4.1:81/state` | one JSON state line; polling is the heartbeat |
| `http://192.168.4.1:81/extend` | `POST` one extension request, returns one ack |

The stream and the protocol API are **two separate `esp_http_server` instances** on
purpose. `esp_http_server` runs one handler at a time per instance, and the MJPEG
handler loops for as long as the viewer is connected; on a single server an open
`/stream` starves `/state` and `/extend`. On this board that is the difference
between "the dashboard works" and "the PC can never ask while watching".

Run the full rig from the ESP32 camera:

```bash
python -m adaptive_crossing run --transport http --source esp32 --dashboard
```

`pc/config.yaml` already points `camera.esp32_url` at `:80/stream` and
`link.esp32_base_url` at `:81`. `--url` overrides only the protocol base URL; the
camera stream URL stays `camera.esp32_url`.

Camera status is printed on UART0 at boot (`# camera ready (VGA+PSRAM, PSRAM)` and
`# http ready ...`). If the camera fails to initialise the signal controller and
serial link still run; the stream is the only thing missing. WiFi TX bursts draw
more current than the serial link — if the board browns out while streaming, power
it from a sturdier 5 V supply (the 5V pin) rather than the adapter alone. The board
has no power LED, so verify the 3V3 pin still reads ~3.3 V under load.
