// ESP32-CAM adaptive crosswalk signal controller — firmware 0.2.0
// ---------------------------------------------------------------------------
// This MCU owns the signal. It runs a fixed-time cycle and will extend a
// pedestrian phase only when the PC asks, only by a bounded amount, and only
// while it still has time to matter. If the PC disappears, fixed timing continues
// and every request is refused.
//
// Everything timing-related lives in config.h.
//
// Protocol: newline-delimited JSON, carried over two transports:
//   * UART0 at 115200 baud (USB-TTL adapter) — always available
//   * HTTP on the ESP32's own WiFi hotspot (SSID "AdaptiveCrossing"):
//       GET  /health   -> {"ok":true,...}   (also marks the PC alive)
//       GET  /state    -> one state JSON line (poll = heartbeat)
//       POST /extend   -> one ack JSON line  (body is one extend JSON object)
//       GET  /stream   -> MJPEG camera stream for the PC vision stack
//   in : {"t":"ping","id":"p1"}
//        {"t":"extend","id":"1:0","cycle":3,"want_ms":7000,"reason":"..."}
//   out: {"t":"hello",...} {"t":"state",...} {"t":"ack",...}
// ---------------------------------------------------------------------------

#include <Arduino.h>
#include <ArduinoJson.h>
#include <WiFi.h>
#include <esp_camera.h>
#include <esp_http_server.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>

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
static SemaphoreHandle_t ctrl_lock = nullptr;
static uint32_t last_state_ms = 0;
static httpd_handle_t stream_server = nullptr;
static httpd_handle_t api_server = nullptr;

// The signal state is touched by both the Arduino loop task and the HTTP server
// task. Every read-modify-write of ctrl goes through this mutex so an extension
// arriving mid-phase-transition can never corrupt the cycle. It is a FreeRTOS
// mutex, not a spinlock: handlers must be allowed to block, never disable IRQs
// while serial or WiFi writes are pending.
static void lockCtrl() {
  xSemaphoreTake(ctrl_lock, portMAX_DELAY);
}

static void unlockCtrl() {
  xSemaphoreGive(ctrl_lock);
}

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

static void markPcSeen(uint32_t now) {
  ctrl.pc_seen = true;
  ctrl.pc_last_contact_ms = now;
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

static void emitSerial(JsonDocument &doc) {
  serializeJson(doc, Serial);
  Serial.print('\n');
}

static void fillHello(JsonDocument &doc) {
  doc["t"] = "hello";
  doc["fw"] = FW_VERSION;
  doc["proto"] = PROTO_VERSION;
  doc["limits"]["max_grants"] = MAX_GRANTS_PER_CYCLE;
  doc["limits"]["want_ms_cap"] = MAX_EXTENSION_MS;
  doc["limits"]["min_close_ms"] = MIN_CLOSE_MS;
}

// Callers hold ctrl_lock; seq increments on every snapshot so HTTP polling can
// drop duplicates without the controller ever inventing a timestamp.
static void fillState(JsonDocument &doc, uint32_t now) {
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
}

static void fillAck(JsonDocument &doc, const char *id, bool ok, uint32_t granted_ms,
                    const char *reason, uint32_t now) {
  doc["t"] = "ack";
  doc["id"] = id;
  doc["ok"] = ok;
  doc["granted_ms"] = granted_ms;
  doc["end_in_ms"] = remainingMs(now);
  doc["reason"] = reason;
}

// --------------------------------------------------------------------------- //
// Inbound commands
// --------------------------------------------------------------------------- //

// Callers hold ctrl_lock. Fills ack; never emits, so the caller can release the
// lock before writing to UART or WiFi.
static void handleExtend(const JsonDocument &req, JsonDocument &ack, uint32_t now) {
  const char *id = req["id"] | "";
  const uint32_t cycle = req["cycle"] | 0;
  const uint32_t want_ms = req["want_ms"] | 0;

  // Every rejection is a normal outcome, not an error: the request simply arrived
  // too late, or asked for something the crossing will not do.
  if (cycle != ctrl.cycle) {
    fillAck(ack, id, false, 0, "stale cycle", now);
    return;
  }
  if (!isPedestrianPhase()) {
    fillAck(ack, id, false, 0, "not a pedestrian phase", now);
    return;
  }
  if (ctrl.grants >= MAX_GRANTS_PER_CYCLE) {
    fillAck(ack, id, false, 0, "grant cap reached", now);
    return;
  }
  if (remainingMs(now) <= (int32_t)MIN_CLOSE_MS) {
    fillAck(ack, id, false, 0, "too close to phase end", now);
    return;
  }
  if (want_ms == 0) {
    fillAck(ack, id, false, 0, "empty request", now);
    return;
  }

  const uint32_t granted_ms = want_ms < MAX_EXTENSION_MS ? want_ms : MAX_EXTENSION_MS;
  ctrl.extension_ms += granted_ms;
  ctrl.phase_end_ms += granted_ms;
  ctrl.grants++;
  fillAck(ack, id, true, granted_ms, "granted", now);
}

static void handleSerialLine(char *line, uint32_t now) {
  JsonDocument request;
  if (deserializeJson(request, line) != DeserializationError::Ok) {
    return;  // not our protocol; ignore quietly
  }
  const char *type = request["t"] | "";
  if (strcmp(type, "ping") == 0) {
    lockCtrl();
    markPcSeen(now);
    unlockCtrl();
    return;
  }
  if (strcmp(type, "extend") == 0) {
    JsonDocument ack;
    lockCtrl();
    markPcSeen(now);
    handleExtend(request, ack, now);
    unlockCtrl();
    emitSerial(ack);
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
        handleSerialLine(buffer, now);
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
// WiFi + camera + HTTP (v0.2)
// --------------------------------------------------------------------------- //

static bool initCamera() {
  camera_config_t camera = {};
  camera.pin_pwdn = CAM_PIN_PWDN;
  camera.pin_reset = CAM_PIN_RESET;
  camera.pin_xclk = CAM_PIN_XCLK;
  camera.pin_sccb_sda = CAM_PIN_SIOD;
  camera.pin_sccb_scl = CAM_PIN_SIOC;
  camera.pin_d0 = CAM_PIN_D0;
  camera.pin_d1 = CAM_PIN_D1;
  camera.pin_d2 = CAM_PIN_D2;
  camera.pin_d3 = CAM_PIN_D3;
  camera.pin_d4 = CAM_PIN_D4;
  camera.pin_d5 = CAM_PIN_D5;
  camera.pin_d6 = CAM_PIN_D6;
  camera.pin_d7 = CAM_PIN_D7;
  camera.pin_vsync = CAM_PIN_VSYNC;
  camera.pin_href = CAM_PIN_HREF;
  camera.pin_pclk = CAM_PIN_PCLK;
  camera.ledc_channel = LEDC_CHANNEL_0;
  camera.ledc_timer = LEDC_TIMER_0;
  camera.xclk_freq_hz = 20000000;
  camera.pixel_format = PIXFORMAT_JPEG;
  camera.grab_mode = CAMERA_GRAB_LATEST;

  const bool psram = psramFound();
  if (psram) {
    camera.frame_size = FRAMESIZE_VGA;
    camera.jpeg_quality = 12;
    camera.fb_count = 2;
    camera.fb_location = CAMERA_FB_IN_PSRAM;
  } else {
    camera.frame_size = FRAMESIZE_CIF;
    camera.jpeg_quality = 16;
    camera.fb_count = 1;
    camera.fb_location = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&camera);
  if (err != ESP_OK) {
    Serial.printf("# camera init failed: 0x%x\n", (unsigned)err);
    return false;
  }
  Serial.printf("# camera ready (%s, %s)\n", psram ? "VGA+PSRAM" : "CIF+DRAM",
                psram ? "PSRAM" : "no PSRAM");
  return true;
}

static void startSoftAp() {
  WiFi.mode(WIFI_AP);
  const bool ok = WiFi.softAP(WIFI_AP_SSID, WIFI_AP_PASSWORD);
  Serial.printf("# wifi AP %s %s, ip=%s\n", WIFI_AP_SSID, ok ? "up" : "FAILED",
                WiFi.softAPIP().toString().c_str());
}

static esp_err_t sendJson(httpd_req_t *req, JsonDocument &doc) {
  char buffer[384];
  size_t length = serializeJson(doc, buffer, sizeof(buffer));
  if (length == 0 || length >= sizeof(buffer)) {
    return httpd_resp_send_500(req);
  }
  buffer[length++] = '\n';
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_send(req, buffer, (ssize_t)length);
}

static esp_err_t healthHandler(httpd_req_t *req) {
  const uint32_t now = millis();
  lockCtrl();
  markPcSeen(now);
  unlockCtrl();

  JsonDocument doc;
  doc["ok"] = true;
  doc["fw"] = FW_VERSION;
  doc["proto"] = PROTO_VERSION;
  return sendJson(req, doc);
}

static esp_err_t stateHandler(httpd_req_t *req) {
  const uint32_t now = millis();
  JsonDocument doc;
  lockCtrl();
  markPcSeen(now);
  fillState(doc, now);
  unlockCtrl();
  return sendJson(req, doc);
}

static esp_err_t extendHandler(httpd_req_t *req) {
  char body[256];
  const size_t content_length = req->content_len;
  if (content_length >= sizeof(body)) {
    return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "body too long");
  }
  size_t received = 0;
  while (received < content_length) {
    const int chunk = httpd_req_recv(req, body + received, content_length - received);
    if (chunk == HTTPD_SOCK_ERR_TIMEOUT) {
      continue;
    }
    if (chunk <= 0) {
      return ESP_FAIL;
    }
    received += (size_t)chunk;
  }
  body[content_length] = '\0';

  const uint32_t now = millis();
  JsonDocument request;
  JsonDocument ack;
  lockCtrl();
  markPcSeen(now);
  if (deserializeJson(request, body) != DeserializationError::Ok) {
    fillAck(ack, "", false, 0, "invalid json", now);
  } else {
    handleExtend(request, ack, now);
  }
  unlockCtrl();
  return sendJson(req, ack);
}

// MJPEG stream, same wire shape the PC's Esp32StreamSource expects. This handler
// holds no controller lock: a slow or dropped stream connection can never stall
// the signal timing loop.
static esp_err_t streamHandler(httpd_req_t *req) {
  static const char *STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=frame";
  static const char *STREAM_BOUNDARY = "\r\n--frame\r\n";
  static const char *STREAM_PART = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

  esp_err_t res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  if (res != ESP_OK) {
    return res;
  }
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");

  while (true) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb == nullptr) {
      return ESP_FAIL;
    }
    if (fb->format != PIXFORMAT_JPEG) {
      esp_camera_fb_return(fb);
      return ESP_FAIL;
    }
    char part[80];
    const size_t part_len =
        (size_t)snprintf(part, sizeof(part), STREAM_PART, (unsigned)fb->len);
    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, (ssize_t)strlen(STREAM_BOUNDARY));
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, part, (ssize_t)part_len);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char *)fb->buf, (ssize_t)fb->len);
    }
    esp_camera_fb_return(fb);
    if (res != ESP_OK) {
      break;  // client went away; the main loop is untouched
    }
  }
  return res;
}

static void registerRoute(httpd_handle_t server, const char *uri, httpd_method_t method,
                          esp_err_t (*handler)(httpd_req_t *)) {
  httpd_uri_t route = {};
  route.uri = uri;
  route.method = method;
  route.handler = handler;
  route.user_ctx = nullptr;
  httpd_register_uri_handler(server, &route);
}

// Two esp_http_server instances on purpose. esp_http_server runs one handler at
// a time per instance, and the MJPEG handler loops for the life of the viewer;
// on a single instance an open /stream would starve /state and /extend, which
// means the PC could never ask for an extension while watching the camera.
// Stream lives on port 80, the protocol API on port 81 (separate control ports).
static bool startHttpServers() {
  httpd_config_t stream_config = HTTPD_DEFAULT_CONFIG();
  stream_config.server_port = 80;
  stream_config.ctrl_port = 32768;
  stream_config.lru_purge_enable = true;
  stream_config.stack_size = 8192;
  if (httpd_start(&stream_server, &stream_config) != ESP_OK) {
    stream_server = nullptr;
    return false;
  }
  registerRoute(stream_server, "/stream", HTTP_GET, streamHandler);

  httpd_config_t api_config = HTTPD_DEFAULT_CONFIG();
  api_config.server_port = 81;
  api_config.ctrl_port = 32769;
  api_config.max_open_sockets = 4;
  api_config.lru_purge_enable = true;
  api_config.stack_size = 6144;
  if (httpd_start(&api_server, &api_config) != ESP_OK) {
    api_server = nullptr;
    return false;
  }
  registerRoute(api_server, "/health", HTTP_GET, healthHandler);
  registerRoute(api_server, "/state", HTTP_GET, stateHandler);
  registerRoute(api_server, "/extend", HTTP_POST, extendHandler);
  return true;
}

// --------------------------------------------------------------------------- //

void setup() {
  ctrl_lock = xSemaphoreCreateMutex();
  Serial.begin(SERIAL_BAUD);

  for (uint8_t i = 0; i < LED_COUNT; i++) {
    pinMode(LED_PINS[i], OUTPUT);
    setLamp(LED_PINS[i], false);
  }
  lampSelfTest();

  beginPhase(0, millis());
  applyLamps();
  Serial.printf("# signal controller %s ready, fixed-time cycle\n", FW_VERSION);

  JsonDocument hello;
  fillHello(hello);
  emitSerial(hello);

  initCamera();      // a failed camera leaves the signal controller running
  startSoftAp();
  const bool server_ok = startHttpServers();
  Serial.printf("# http %s (stream :80/stream, api :81, http://%s/)\n",
                server_ok ? "ready" : "FAILED", WiFi.softAPIP().toString().c_str());
}

void loop() {
  const uint32_t now = millis();

  pollSerial(now);

  // 20 Hz is ample for lamps and keeps the loop tight; the phase logic below still
  // runs every pass, so a deadline is never missed by more than one iteration.
  JsonDocument state;
  bool emit_state = false;
  lockCtrl();
  serviceCycle(now);
  if (now - last_state_ms >= STATE_INTERVAL_MS) {
    last_state_ms = now;
    applyLamps();
    fillState(state, now);
    emit_state = true;
  }
  unlockCtrl();

  if (emit_state) {
    emitSerial(state);
  }
}
