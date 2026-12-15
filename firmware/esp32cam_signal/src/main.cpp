// ESP32-CAM adaptive crosswalk signal controller — firmware 0.1.0
// ---------------------------------------------------------------------------
// This MCU owns the signal. It runs a fixed-time cycle and will extend a
// pedestrian phase only when the PC asks, only by a bounded amount, and only
// while it still has time to matter. If the PC disappears, fixed timing continues
// and every request is refused.
//
// Everything timing-related lives in config.h.
//
// Protocol: newline-delimited JSON over UART0 at 115200 baud.
//   in : {"t":"ping","id":"p1"}
//        {"t":"extend","id":"1:0","cycle":3,"want_ms":7000,"reason":"..."}
//   out: {"t":"hello",...} {"t":"state",...} {"t":"ack",...}
//
// Not yet in this version: WiFi + MJPEG camera. The protocol is transport-agnostic,
// so the HTTP server slots in beside handleLine() without touching the controller.
// ---------------------------------------------------------------------------

#include <Arduino.h>
#include <ArduinoJson.h>

#include "config.h"

enum class PhaseId : uint8_t {
  VEH_GREEN,
  VEH_YELLOW,
  ALL_RED,
  PED_GREEN,
  PED_CLEARANCE,
};

struct PhaseSpec {
  const char *name;
  PhaseId id;
  uint32_t duration_ms;
};

// Fixed-time plan, run in this order.
const PhaseSpec PHASES[] = {
    {"VEH_GREEN", PhaseId::VEH_GREEN, VEH_GREEN_MS},
    {"VEH_YELLOW", PhaseId::VEH_YELLOW, VEH_YELLOW_MS},
    {"ALL_RED", PhaseId::ALL_RED, ALL_RED_MS},
    {"PED_GREEN", PhaseId::PED_GREEN, PED_GREEN_MS},
    {"PED_CLEARANCE", PhaseId::PED_CLEARANCE, PED_CLEARANCE_MS},
};
constexpr size_t PHASE_COUNT = sizeof(PHASES) / sizeof(PHASES[0]);

struct SignalController {
  size_t index = 0;
  uint32_t phase_started_ms = 0;
  uint32_t phase_end_ms = 0;   // absolute deadline, extended in place
  uint32_t extension_ms = 0;
  uint8_t grants = 0;
  uint32_t cycle = 1;
  uint32_t seq = 0;

  // PC link watchdog.
  bool pc_seen = false;
  uint32_t pc_last_contact_ms = 0;
};

static SignalController ctrl;
static uint32_t last_state_ms = 0;

// --------------------------------------------------------------------------- //
// Time helpers
// --------------------------------------------------------------------------- //

// Rollover-safe "has now reached deadline". Plain `<` breaks after 49.7 days of
// uptime when millis() wraps; the signed difference does not.
static bool hasReached(uint32_t now, uint32_t deadline) {
  return (int32_t)(now - deadline) >= 0;
}

static int32_t remainingMs(uint32_t now) {
  int32_t remaining = (int32_t)(ctrl.phase_end_ms - now);
  return remaining > 0 ? remaining : 0;
}

static void beginPhase(size_t index, uint32_t start_ms) {
  ctrl.index = index;
  ctrl.phase_started_ms = start_ms;
  ctrl.phase_end_ms = start_ms + PHASES[index].duration_ms;
  ctrl.extension_ms = 0;
  ctrl.grants = 0;
}

static bool isPedestrianPhase() {
  const PhaseId id = PHASES[ctrl.index].id;
  return id == PhaseId::PED_GREEN || id == PhaseId::PED_CLEARANCE;
}

static bool pcLinkAlive(uint32_t now) {
  return ctrl.pc_seen && (now - ctrl.pc_last_contact_ms) <= PC_LINK_TIMEOUT_MS;
}

// --------------------------------------------------------------------------- //
// Lamps
// --------------------------------------------------------------------------- //

static void setLamp(uint8_t pin, bool on) {
  digitalWrite(pin, on ? LED_ON : LED_OFF);
}

static void applyLamps() {
  const PhaseId id = PHASES[ctrl.index].id;
  setLamp(PIN_VEH_RED, id == PhaseId::ALL_RED || id == PhaseId::PED_GREEN ||
                           id == PhaseId::PED_CLEARANCE);
  setLamp(PIN_VEH_YELLOW, id == PhaseId::VEH_YELLOW);
  setLamp(PIN_VEH_GREEN, id == PhaseId::VEH_GREEN);
  setLamp(PIN_PED_RED, id == PhaseId::VEH_GREEN || id == PhaseId::VEH_YELLOW ||
                           id == PhaseId::ALL_RED);
  setLamp(PIN_PED_GREEN, id == PhaseId::PED_GREEN || id == PhaseId::PED_CLEARANCE);
}

// Walk the lamps once at boot so a mis-wired LED is obvious without a dashboard.
static void lampSelfTest() {
  for (uint8_t i = 0; i < LED_COUNT; i++) {
    setLamp(LED_PINS[i], true);
    delay(120);
    setLamp(LED_PINS[i], false);
  }
  for (uint8_t i = 0; i < LED_COUNT; i++) {
    setLamp(LED_PINS[i], true);
  }
  delay(150);
  for (uint8_t i = 0; i < LED_COUNT; i++) {
    setLamp(LED_PINS[i], false);
  }
}

// --------------------------------------------------------------------------- //
// Outbound messages
// --------------------------------------------------------------------------- //

static void emit(JsonDocument &doc) {
  serializeJson(doc, Serial);
  Serial.print('\n');
}

static void sendHello() {
  JsonDocument doc;
  doc["t"] = "hello";
  doc["fw"] = FW_VERSION;
  doc["proto"] = PROTO_VERSION;
  doc["limits"]["max_grants"] = MAX_GRANTS_PER_CYCLE;
  doc["limits"]["want_ms_cap"] = MAX_EXTENSION_MS;
  doc["limits"]["min_close_ms"] = MIN_CLOSE_MS;
  emit(doc);
}

static void sendState(uint32_t now) {
  JsonDocument doc;
  doc["t"] = "state";
  doc["seq"] = ++ctrl.seq;
  doc["cycle"] = ctrl.cycle;
  doc["phase"] = PHASES[ctrl.index].name;
  doc["phase_ms"] = PHASES[ctrl.index].duration_ms + ctrl.extension_ms;
  doc["elapsed_ms"] = now - ctrl.phase_started_ms;
  doc["end_in_ms"] = remainingMs(now);
  doc["ext_ms"] = ctrl.extension_ms;
  doc["grants"] = ctrl.grants;
  doc["pc_link"] = pcLinkAlive(now);
  emit(doc);
}

static void sendAck(const char *id, bool ok, uint32_t granted_ms, const char *reason,
                    uint32_t now) {
  JsonDocument doc;
  doc["t"] = "ack";
  doc["id"] = id;
  doc["ok"] = ok;
  doc["granted_ms"] = granted_ms;
  doc["end_in_ms"] = remainingMs(now);
  doc["reason"] = reason;
  emit(doc);
}

// --------------------------------------------------------------------------- //
// Inbound commands
// --------------------------------------------------------------------------- //

static void handleExtend(JsonDocument &doc, uint32_t now) {
  const char *id = doc["id"] | "";
  const uint32_t cycle = doc["cycle"] | 0;
  const uint32_t want_ms = doc["want_ms"] | 0;

  // Every rejection is a normal outcome, not an error: the request simply arrived
  // too late, or asked for something the crossing will not do.
  if (cycle != ctrl.cycle) {
    sendAck(id, false, 0, "stale cycle", now);
    return;
  }
  if (!isPedestrianPhase()) {
    sendAck(id, false, 0, "not a pedestrian phase", now);
    return;
  }
  if (ctrl.grants >= MAX_GRANTS_PER_CYCLE) {
    sendAck(id, false, 0, "grant cap reached", now);
    return;
  }
  if (remainingMs(now) <= (int32_t)MIN_CLOSE_MS) {
    sendAck(id, false, 0, "too close to phase end", now);
    return;
  }
  if (want_ms == 0) {
    sendAck(id, false, 0, "empty request", now);
    return;
  }

  const uint32_t granted_ms = want_ms < MAX_EXTENSION_MS ? want_ms : MAX_EXTENSION_MS;
  ctrl.extension_ms += granted_ms;
  ctrl.phase_end_ms += granted_ms;
  ctrl.grants++;
  sendAck(id, true, granted_ms, "granted", now);
}

static void handleLine(char *line, uint32_t now) {
  JsonDocument doc;
  if (deserializeJson(doc, line) != DeserializationError::Ok) {
    return;  // not our protocol; ignore quietly
  }  const char *type = doc["t"] | "";
  if (strcmp(type, "ping") == 0) {
    ctrl.pc_seen = true;
    ctrl.pc_last_contact_ms = now;
    return;
  }
  if (strcmp(type, "extend") == 0) {
    ctrl.pc_seen = true;
    ctrl.pc_last_contact_ms = now;
    handleExtend(doc, now);
    return;
  }
}

static void pollSerial(uint32_t now) {
  static char buffer[192];
  static size_t length = 0;

  while (Serial.available() > 0) {
    const char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (length > 0) {
        buffer[length] = '\0';
        handleLine(buffer, now);
        length = 0;
      }
    } else if (length < sizeof(buffer) - 1) {
      buffer[length++] = c;
    } else {
      length = 0;  // overlong line: drop it rather than truncate and mis-parse
    }
  }
}

// --------------------------------------------------------------------------- //
// Cycle
// --------------------------------------------------------------------------- //

static void serviceCycle(uint32_t now) {
  while (hasReached(now, ctrl.phase_end_ms)) {
    // Start the next phase at the scheduled boundary, not at "now", so a late
    // loop pass cannot accumulate drift across a long run.
    const uint32_t boundary = ctrl.phase_end_ms;
    const size_t next = (ctrl.index + 1) % PHASE_COUNT;
    if (next == 0) {
      ctrl.cycle++;
    }
    beginPhase(next, boundary);
  }
}

// --------------------------------------------------------------------------- //

void setup() {
  Serial.begin(SERIAL_BAUD);

  for (uint8_t i = 0; i < LED_COUNT; i++) {
    pinMode(LED_PINS[i], OUTPUT);
    setLamp(LED_PINS[i], false);
  }
  lampSelfTest();

  beginPhase(0, millis());
  applyLamps();
  sendHello();
  Serial.printf("# signal controller %s ready, fixed-time cycle\n", FW_VERSION);
}

void loop() {
  const uint32_t now = millis();

  pollSerial(now);
  serviceCycle(now);

  // 20 Hz is ample for lamps and keeps the loop tight; the phase logic above still
  // runs every pass, so a deadline is never missed by more than one iteration.
  if (now - last_state_ms >= STATE_INTERVAL_MS) {
    last_state_ms = now;
    applyLamps();
    sendState(now);
  }
}
