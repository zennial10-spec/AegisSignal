// Every number that decides how this signal behaves. Nothing timing-related is
// hard-coded in main.cpp, so a report can quote this file and a reader can retune
// the rig without touching control flow.
#pragma once

#include <stdint.h>

// --------------------------------------------------------------------------- //
// Signal timings (milliseconds)
// --------------------------------------------------------------------------- //
constexpr uint32_t VEH_GREEN_MS = 12000;
constexpr uint32_t VEH_YELLOW_MS = 3000;
constexpr uint32_t ALL_RED_MS = 2000;
constexpr uint32_t PED_GREEN_MS = 12000;
constexpr uint32_t PED_CLEARANCE_MS = 7000;

// --------------------------------------------------------------------------- //
// Extension limits — the hard ceiling on what the PC can ask for
// --------------------------------------------------------------------------- //
// Prototype value: one extension is +7 s.
constexpr uint32_t MAX_EXTENSION_MS = 7000;
// At most two extensions per pedestrian phase, so the worst case is +14 s, not
// unbounded. This is the number to quote for "maximum added delay to traffic".
constexpr uint8_t MAX_GRANTS_PER_CYCLE = 2;
// No extension is granted inside this window before the phase ends; there is no
// point, and it would make the pedestrian signal lie about its own deadline.
constexpr uint32_t MIN_CLOSE_MS = 1500;
// If the PC says nothing for this long, requests are refused and fixed timing runs.
constexpr uint32_t PC_LINK_TIMEOUT_MS = 1500;

// --------------------------------------------------------------------------- //
// Reporting
// --------------------------------------------------------------------------- //
constexpr uint32_t STATE_INTERVAL_MS = 50;  // 20 Hz state stream
constexpr uint32_t SERIAL_BAUD = 115200;

// --------------------------------------------------------------------------- //
// LED pins (ESP32-CAM AI-Thinker)
// --------------------------------------------------------------------------- //
// The camera occupies most pins, so the five lamps share the SD-card pins, which
// are free when no card is fitted. On the 2x8 side header these are the bottom-row
// GPIOs I012, I013, I015, I014, I02.
// Boot-time caveat: each lamp is an LED + resistor to GND, so GPIO15 reads LOW at
// boot, which suppresses the ROM boot banner on UART0. That is cosmetic — the app
// and the bootloader both still run, and esptool still sees the chip. GPIO12 LOW at
// boot is what a 3.3 V flash part wants. Verify with a power-cycle test (M0).
constexpr uint8_t PIN_VEH_RED = 12;
constexpr uint8_t PIN_VEH_YELLOW = 13;
constexpr uint8_t PIN_VEH_GREEN = 14;
constexpr uint8_t PIN_PED_RED = 15;
constexpr uint8_t PIN_PED_GREEN = 2;

constexpr uint8_t LED_COUNT = 5;
constexpr uint8_t LED_PINS[LED_COUNT] = {
    PIN_VEH_RED, PIN_VEH_YELLOW, PIN_VEH_GREEN, PIN_PED_RED, PIN_PED_GREEN};

// Lamps are wired LED -> resistor -> GND, so HIGH means lit.
constexpr uint8_t LED_ON = HIGH;
constexpr uint8_t LED_OFF = LOW;

// --------------------------------------------------------------------------- //
// WiFi + camera (v0.2)
// --------------------------------------------------------------------------- //
// The ESP32-CAM runs its own SoftAP: no router or credentials needed. The PC
// joins "AdaptiveCrossing" (password below) and reaches the camera + protocol at
// http://192.168.4.1, which is the default in pc/config.yaml.
constexpr char WIFI_AP_SSID[] = "AdaptiveCrossing";
constexpr char WIFI_AP_PASSWORD[] = "crosswalk1234";

// Standard AI-Thinker ESP32-CAM camera wiring. None of these overlap the five
// lamp pins above (12, 13, 14, 15, 2), so the lamps and camera can run together.
constexpr int CAM_PIN_PWDN = 32;
constexpr int CAM_PIN_RESET = -1;
constexpr int CAM_PIN_XCLK = 0;
constexpr int CAM_PIN_SIOD = 26;
constexpr int CAM_PIN_SIOC = 27;
constexpr int CAM_PIN_D7 = 35;
constexpr int CAM_PIN_D6 = 34;
constexpr int CAM_PIN_D5 = 39;
constexpr int CAM_PIN_D4 = 36;
constexpr int CAM_PIN_D3 = 21;
constexpr int CAM_PIN_D2 = 19;
constexpr int CAM_PIN_D1 = 18;
constexpr int CAM_PIN_D0 = 5;
constexpr int CAM_PIN_VSYNC = 25;
constexpr int CAM_PIN_HREF = 23;
constexpr int CAM_PIN_PCLK = 22;

// --------------------------------------------------------------------------- //
// Firmware identity
// --------------------------------------------------------------------------- //
#define FW_VERSION "0.2.0"
#define PROTO_VERSION 1
