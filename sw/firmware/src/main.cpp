// 버튼 -> 촬영 -> 노트북 해독기로 POST -> WAV 받기 -> 스피커(MAX98357A)로 재생
#include <Arduino.h>
#include <ESP_I2S.h>
#include <HTTPClient.h>
#include <WiFi.h>

#include "esp_camera.h"
#include "secrets.h"

#define BUTTON 13  // 외부 버튼 (D11), 누르면 LOW. 보드의 BOOT(0)도 같이 동작
#define VOL_SHIFT 2  // 음량: 0=최대, 1=1/2, 2=1/4 (USB 전원으로 크게 틀면 전원이 부족할 수 있음)
#define LIGHT_LED 38   // 백색 LED 모듈 IN (D3). 촬영할 때만 켬
#define STATUS_LED 14  // 상태 LED (D10 -> 330옴 -> LED)
#define LIGHT_MS 1000  // 조명을 켠 뒤 카메라 노출이 맞춰질 때까지 기다리는 시간
#define LIGHT_PCT 5    // 조명 밝기 %. 시리얼 숫자 키로도 바꿈 (1~9 = 10~90%, 0 = 100%)
static int lightPct = LIGHT_PCT;
static bool lightOn = false;
static void light(bool on) {
  lightOn = on;
  ledcWrite(LIGHT_LED, on ? lightPct * 255 / 100 : 0);
}
static bool down() { return digitalRead(BUTTON) == LOW || digitalRead(0) == LOW; }

static uint8_t *wav = nullptr;  // 받은 곡
static size_t wavLen = 0;
static bool cameraOk = false;
static I2SClass i2s;  // MAX98357A 앰프: BCLK=17, LRC=16, DIN=15

// 상태 LED: 대기=켜짐, 변환 중=빠르게 깜빡, 재생 중=느리게 깜빡, 실패=3번 깜빡인 뒤 대기
enum { IDLE, BUSY, PLAY, FAIL };
static volatile uint8_t ledMode = IDLE;
static void ledTask(void *) {
  static bool on = false;
  for (;;) {
    if (ledMode == FAIL) {
      for (int i = 0; i < 3; i++) {
        digitalWrite(STATUS_LED, HIGH);
        vTaskDelay(250 / portTICK_PERIOD_MS);
        digitalWrite(STATUS_LED, LOW);
        vTaskDelay(250 / portTICK_PERIOD_MS);
      }
      ledMode = IDLE;
    } else if (ledMode == IDLE) {
      digitalWrite(STATUS_LED, HIGH);
      vTaskDelay(50 / portTICK_PERIOD_MS);
    } else {
      on = !on;
      digitalWrite(STATUS_LED, on);
      vTaskDelay((ledMode == BUSY ? 100 : 500) / portTICK_PERIOD_MS);
    }
  }
}

// 핀 번호: DFRobot FireBeetle 2 ESP32-S3 (이 보드에서 카메라 인식 확인, 센서 OV3660)
static bool initCamera() {
  camera_config_t c = {};
  c.pin_pwdn = -1;
  c.pin_reset = -1;
  c.pin_xclk = 45;
  c.pin_sccb_sda = 1;
  c.pin_sccb_scl = 2;
  c.pin_d7 = 48;
  c.pin_d6 = 46;
  c.pin_d5 = 8;
  c.pin_d4 = 7;
  c.pin_d3 = 4;
  c.pin_d2 = 41;
  c.pin_d1 = 40;
  c.pin_d0 = 39;
  c.pin_vsync = 6;
  c.pin_href = 42;
  c.pin_pclk = 5;
  c.xclk_freq_hz = 20000000;
  c.ledc_timer = LEDC_TIMER_0;
  c.ledc_channel = LEDC_CHANNEL_0;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_SXGA;  // 1280x1024
  c.jpeg_quality = 10;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    Serial.printf("camera init failed: 0x%x\n", err);
    return false;
  }
  sensor_t *s = esp_camera_sensor_get();
  s->set_hmirror(s, 1);  // 기본값은 좌우가 뒤집혀 찍힘 (그림의 왼->오른쪽이 곡의 시간 순서)
  Serial.printf("camera ok, sensor PID=0x%x\n", s->id.PID);
  return true;
}

// 이 앰프는 16비트 슬롯으로는 부드러운 소리가 안 나고(사각파만 들림) 32비트 슬롯이어야 함 (2026-12-02 시험).
// 16비트 모노 샘플을 32비트 슬롯의 위쪽에 맞춰 왼쪽·오른쪽 양쪽에 보냄
static void out(const int16_t *s, size_t n) {
  static int32_t st[2048];
  for (size_t o = 0; o < n; o += 1024) {
    size_t m = min((size_t)1024, n - o);
    for (size_t i = 0; i < m; i++) st[2 * i] = st[2 * i + 1] = (int32_t)(s[o + i] >> VOL_SHIFT) * 65536;
    i2s.write((uint8_t *)st, m * 8);
  }
}

static void playWav(size_t len) {  // 받은 wav (44바이트 헤더 + 16bit 모노 16kHz)
  static int16_t buf[2048];
  for (size_t o = 44; o < len; o += sizeof buf) {
    size_t n = min(sizeof buf, len - o);
    memcpy(buf, wav + o, n);  // PSRAM에서 내부 RAM으로 복사
    out(buf, n / 2);
  }
}

static bool shootOnce() {
  if (!cameraOk) {
    Serial.println("FAIL: no camera");
    return false;
  }
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("FAIL: no wifi");
    return false;
  }
  uint32_t t0 = millis();
  light(true);
  delay(LIGHT_MS);
  camera_fb_t *fb = esp_camera_fb_get();
  if (fb) esp_camera_fb_return(fb);  // 버튼 누르기 전 프레임은 버림
  fb = esp_camera_fb_get();
  if (fb) esp_camera_fb_return(fb);  // 버퍼가 2개라 한 장 더 버림
  fb = esp_camera_fb_get();
  light(false);
  if (!fb) {
    Serial.println("FAIL: capture");
    return false;
  }
  Serial.printf("photo %ux%u %u bytes, sending...\n", fb->width, fb->height, fb->len);

  HTTPClient http;
  http.begin(SERVER_URL);
  http.setTimeout(30000);
  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-Capture-Ms", String(millis() - t0));  // 화면에 촬영 시간 표시용
  int code = http.POST(fb->buf, fb->len);
  esp_camera_fb_return(fb);

  bool ok = false;
  if (code != 200) {
    String why = code > 0 ? http.getString() : http.errorToString(code);
    Serial.printf("FAIL: %d %s\n", code, why.c_str());
  } else {
    int len = http.getSize();
    free(wav);
    wav = len > 0 ? (uint8_t *)ps_malloc(len) : nullptr;
    size_t got = wav ? http.getStreamPtr()->readBytes(wav, len) : 0;
    ok = wav && got == (size_t)len && len > 44 && memcmp(wav, "RIFF", 4) == 0;
    Serial.printf("%s: wav %u/%d bytes, total %lu ms\n", ok ? "OK" : "FAIL", got, len, millis() - t0);
    if (ok) {
      wavLen = len;
      ledMode = PLAY;
      playWav(len);
    }
  }
  http.end();
  return ok;
}

static void shoot() {
  ledMode = BUSY;
  ledMode = shootOnce() ? IDLE : FAIL;
}

void setup() {
  Serial.begin(115200);
  pinMode(BUTTON, INPUT_PULLUP);
  pinMode(0, INPUT_PULLUP);
  ledcAttachChannel(LIGHT_LED, 20000, 8, 7);  // PWM. 채널 0은 카메라가 씀
  pinMode(STATUS_LED, OUTPUT);
  xTaskCreate(ledTask, "led", 2048, nullptr, 1, nullptr);
  delay(1500);  // USB 시리얼이 붙을 시간
  cameraOk = initCamera();
  i2s.setPins(17, 16, 15);  // BCLK, LRC, DIN
  i2s.begin(I2S_MODE_STD, 16000, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
}

void loop() {
  static bool wasConnected = false;
  bool connected = WiFi.status() == WL_CONNECTED;
  if (connected != wasConnected) {
    wasConnected = connected;
    if (connected) Serial.printf("wifi ok %s -> %s\n", WiFi.localIP().toString().c_str(), SERVER_URL);
    else Serial.println("wifi lost");
  }

  bool pressed = down();
  if (pressed) delay(30);  // 채터링
  pressed = pressed && down();
  int cmd = Serial.read();  // PC에서 시험: p = 촬영, s = 상태, r = 마지막 곡 다시 재생, t = 1kHz 음 2초, l = 조명 켬/끔
  if (cmd == 's') {
    Serial.printf("camera=%d wifi=%d ip=%s\n", cameraOk, connected, WiFi.localIP().toString().c_str());
  }
  if (cmd == 'r' && wavLen) playWav(wavLen);
  if (cmd == 't') {
    static int16_t b[1600];
    for (int i = 0; i < 1600; i++) b[i] = (int16_t)(6000 * sinf(2 * PI * 1000 * i / 16000.0f));
    for (int k = 0; k < 20; k++) out(b, 1600);
  }
  if (cmd == 'l') light(!lightOn);
  if (cmd >= '0' && cmd <= '9') {
    lightPct = cmd == '0' ? 100 : (cmd - '0') * 10;
    light(lightOn);
    Serial.printf("light %d%%\n", lightPct);
  }
  if (pressed || cmd == 'p') {
    shoot();
    while (down()) delay(10);
  }
  delay(10);
}
