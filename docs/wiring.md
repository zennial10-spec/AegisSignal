# Wiring, calibration and flashing

## 1. Board and adapter

ESP32-CAM (AI-Thinker), CH9102 USB-TTL adapter, 115200 baud.

| ESP32-CAM | CH9102 | Note |
|---|---|---|
| U0T (GPIO1) | RXD | ESP transmits, adapter receives |
| U0R (GPIO3) | TXD | ESP receives, adapter transmits |
| GND | GND | must be common |
| 5V | 5V / VCC | **required** — see the power checklist |
| IO0 | GND | only while flashing |

### Power checklist (read this first)

The single most common failure is a board that never boots because nothing feeds it.
Symptoms: `esptool` reports *"No serial data received"* even after pressing RST.

1. Is the board's **5V** pin connected to the adapter's 5V output? The onboard
   regulator needs headroom; 3.3 V into the 5V pin will not boot the ESP32.
2. Does the red power LED on the board light when connected? If not, it has no power.
3. Some CH9102 modules only expose 3V3. If yours does, feed that **3V3 rail into the
   board's 3V3 pin**, not into 5V — or use a separate 5 V supply.
4. Check TX/RX are crossed (ESP TX → adapter RX). Straight-through wiring produces
   silence, not garbage.
5. Adapters that cannot supply ~300 mA will brown out during WiFi startup. Fine for
   serial-only testing, not for streaming.

### Flashing procedure

The AI-Thinker board has **no auto-reset circuit**, so `esptool` cannot put it into
download mode by itself. Every flash is manual:

1. Fit the **IO0 → GND** jumper.
2. Press **RST** once.
3. Flash (`pio run -t upload`).
4. **Remove the IO0 jumper** and press RST again to run the application.

Step 4 is not optional. With IO0 held low the board stays in the bootloader forever
and your code never runs — which looks exactly like broken code.

## 2. Lamps

The camera claims most pins, so the five lamps share the SD-card pins, which are free
when no card is fitted.

| Lamp | GPIO | SD function | Boot note |
|---|---|---|---|
| Vehicle red | 12 | DAT2 | MTDI: must read LOW at boot for 3.3 V flash — an LED to GND gives exactly that |
| Vehicle yellow | 13 | DAT3 | — |
| Vehicle green | 14 | CLK | — |
| Pedestrian red | 15 | CMD | MTDO: reads LOW at boot, which suppresses the ROM banner on UART0 (cosmetic) |
| Pedestrian green | 2 | DAT0 | must read LOW at boot — an LED to GND satisfies this |

Wiring per lamp: `GPIO → 220 Ω → LED → GND`, so HIGH means lit.

**Verify with a power-cycle test**, not just a reset: unplug, replug, and confirm the
board boots and the lamp self-test (a slow chase, then all five on for 150 ms) runs.
Strapping-pin problems only appear on a cold boot.

If the board misbehaves at boot, move the vehicle-red lamp off GPIO12 first — it is
the one strapping pin whose wrong state can prevent booting at all.

## 3. Calibration

Distances come from a planar homography: four image points and the metres they
correspond to, measured with a tape. Put the four points on the painted corners of
the crosswalk where the ground is flat and visible.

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

It prints what the zone centre maps to. A value near `crossing_length_m / 2` means the
calibration is plausible; a negative or absurd number means two corners are swapped.

**Calibrate for the foot point, not the head.** The system projects ankles onto the
road; tape the corners where feet go, not where a person's silhouette appears.

## 4. Camera

The camera is not required for the signal controller to work, and the firmware does
not fail if the camera does. When the WiFi milestone lands, the stream endpoint will
be `http://<camera-ip>/stream` and `camera.esp32_url` in `config.yaml` points at it.
Use a phone hotspot for demos: campus networks often enable client isolation, which
silently prevents the PC from reaching the camera.
