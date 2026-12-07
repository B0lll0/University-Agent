/*
 * Jarvis — Distributed Edge Kiosk Node Firmware (Option A · Recommended · Matches Slide 5)
 * Target Hardware: ESP32-S3 (8 MB+ PSRAM) + INMP441 I2S Mic + MAX98357A I2S Amp/Speaker + 2 Push-to-Talk Buttons
 *
 * Architecture (100% Offline Campus LAN — Zero Internet):
 *   1. Student holds English PTT button (GPIO 14) or Arabic PTT button (GPIO 15).
 *   2. ESP32-S3 records 16 kHz, 16-bit mono PCM audio from INMP441 into PSRAM (up to 6 seconds).
 *   3. ESP32-S3 prepends a 44-byte RIFF WAV header and POSTs over local Wi-Fi to:
 *        http://<JARVIS_SERVER_IP>:5050/api/esp32/voice?lang=en|ar&node_id=ESP32-GATE-1&gate=1
 *   4. Central Edge Server (Raspberry Pi 5 or Laptop) runs:
 *        faster-whisper (base EN / small AR) -> ChromaDB (241 MSA vectors) + Qwen 2.5 1.5B -> Piper Neural TTS
 *   5. Server streams the synthesized WAV back; ESP32-S3 plays it immediately over MAX98357A I2S speaker
 *      and prints/displays the Base64-decoded transcript & answer headers.
 *
 * Required Arduino Board Settings (ESP32 Arduino Core 2.0.14+ or 3.x):
 *   - Board: "ESP32S3 Dev Module"
 *   - PSRAM: "OPI PSRAM" (or "QSPI PSRAM" depending on your module)
 *   - Flash Size: 8MB or 16MB
 */

#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <driver/i2s.h>

// ===================== USER CONFIGURATION =====================
static const char* WIFI_SSID        = "MSA_EDGE_LAN";       // Local offline Wi-Fi router / Pi AP
static const char* WIFI_PASS        = "jarvis1234";         // Local LAN password
static const char* JARVIS_HOST      = "192.168.1.100";      // IP of Raspberry Pi 5 / Laptop running app.py
static const uint16_t JARVIS_PORT   = 5050;
static const char* NODE_ID          = "ESP32-S3-GATE-1";    // Campus node identifier
static const char* ENTRY_GATE       = "1";                  // Gate 1, 2, 3, or 4 (for automatic room directions!)

// ===================== PINOUT (ESP32-S3) ======================
// Push-to-Talk Buttons (connect button between GPIO and GND)
static const int PIN_BTN_EN         = 14;  // Hold to speak English (matches 'K' on web kiosk)
static const int PIN_BTN_AR         = 15;  // Hold to speak Arabic  (matches 'L' on web kiosk)
static const int PIN_LED_STATUS     = 2;   // Status LED (on while recording/playing)

// INMP441 I2S MEMS Microphone (I2S_NUM_0)
static const int PIN_MIC_SCK        = 4;   // BCLK / SCK
static const int PIN_MIC_WS         = 5;   // LRCLK / WS
static const int PIN_MIC_SD         = 6;   // DOUT / SD (tie L/R pin on INMP441 to GND for Left channel)

// MAX98357A I2S Amplifier + Speaker (I2S_NUM_1)
static const int PIN_SPK_BCLK       = 16;  // BCLK
static const int PIN_SPK_LRC        = 17;  // LRC / WS
static const int PIN_SPK_DIN        = 18;  // DIN

// ===================== AUDIO PARAMETERS =======================
static const uint32_t MIC_SAMPLE_RATE = 16000;
static const uint32_t MAX_RECORD_SEC  = 6;
static const size_t   WAV_HEADER_SIZE = 44;
static const size_t   MAX_PCM_BYTES   = MIC_SAMPLE_RATE * sizeof(int16_t) * MAX_RECORD_SEC; // ~192 KB in PSRAM
static const uint32_t TTS_SAMPLE_RATE = 22050; // Piper en_US-lessac & ar_JO-kareem output 22050 Hz, 16-bit mono

static uint8_t* g_wavBuffer = nullptr;

// ===================== WAV HEADER HELPER ======================
static void writeWavHeader(uint8_t* dst, uint32_t pcmDataBytes, uint32_t sampleRate) {
  uint32_t chunkSize  = 36 + pcmDataBytes;
  uint32_t byteRate   = sampleRate * 2; // 16-bit mono
  uint16_t blockAlign = 2;
  uint16_t bitsPerSmp = 16;

  memcpy(dst + 0,  "RIFF", 4);
  memcpy(dst + 4,  &chunkSize, 4);
  memcpy(dst + 8,  "WAVE", 4);
  memcpy(dst + 12, "fmt ", 4);
  uint32_t subchunk1 = 16;
  uint16_t audioFmt  = 1; // PCM
  uint16_t channels  = 1;
  memcpy(dst + 16, &subchunk1, 4);
  memcpy(dst + 20, &audioFmt, 2);
  memcpy(dst + 22, &channels, 2);
  memcpy(dst + 24, &sampleRate, 4);
  memcpy(dst + 28, &byteRate, 4);
  memcpy(dst + 32, &blockAlign, 2);
  memcpy(dst + 34, &bitsPerSmp, 2);
  memcpy(dst + 36, "data", 4);
  memcpy(dst + 40, &pcmDataBytes, 4);
}

// ===================== I2S SETUP ==============================
static void setupI2SMic() {
  i2s_config_t cfg = {};
  cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX);
  cfg.sample_rate = MIC_SAMPLE_RATE;
  cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT; // INMP441 outputs 24-bit left-justified in 32-bit slot
  cfg.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
  cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  cfg.dma_buf_count = 6;
  cfg.dma_buf_len = 256;
  cfg.use_apll = false;

  i2s_pin_config_t pins = {};
  pins.bck_io_num = PIN_MIC_SCK;
  pins.ws_io_num = PIN_MIC_WS;
  pins.data_out_num = I2S_PIN_NO_CHANGE;
  pins.data_in_num = PIN_MIC_SD;

  i2s_driver_install(I2S_NUM_0, &cfg, 0, nullptr);
  i2s_set_pin(I2S_NUM_0, &pins);
  i2s_zero_dma_buffer(I2S_NUM_0);
}

static void setupI2SSpeaker(uint32_t sampleRate) {
  i2s_driver_uninstall(I2S_NUM_1);
  i2s_config_t cfg = {};
  cfg.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX);
  cfg.sample_rate = sampleRate;
  cfg.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
  cfg.channel_format = I2S_CHANNEL_FMT_ONLY_LEFT;
  cfg.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  cfg.intr_alloc_flags = ESP_INTR_FLAG_LEVEL1;
  cfg.dma_buf_count = 8;
  cfg.dma_buf_len = 512;
  cfg.use_apll = false;
  cfg.tx_desc_auto_clear = true;

  i2s_pin_config_t pins = {};
  pins.bck_io_num = PIN_SPK_BCLK;
  pins.ws_io_num = PIN_SPK_LRC;
  pins.data_out_num = PIN_SPK_DIN;
  pins.data_in_num = I2S_PIN_NO_CHANGE;

  i2s_driver_install(I2S_NUM_1, &cfg, 0, nullptr);
  i2s_set_pin(I2S_NUM_1, &pins);
  i2s_zero_dma_buffer(I2S_NUM_1);
}

// ===================== RECORD WHILE BUTTON HELD ===============
static size_t recordWhileHeld(int buttonPin) {
  int32_t raw32[256];
  int16_t* pcmOut = reinterpret_cast<int16_t*>(g_wavBuffer + WAV_HEADER_SIZE);
  size_t totalSamples = 0;
  const size_t maxSamples = MAX_PCM_BYTES / sizeof(int16_t);

  i2s_zero_dma_buffer(I2S_NUM_0);
  digitalWrite(PIN_LED_STATUS, HIGH);
  Serial.println("[MIC] Recording... release button when finished.");

  while (digitalRead(buttonPin) == LOW && totalSamples < maxSamples) {
    size_t bytesRead = 0;
    if (i2s_read(I2S_NUM_0, raw32, sizeof(raw32), &bytesRead, pdMS_TO_TICKS(100)) == ESP_OK) {
      size_t count = bytesRead / sizeof(int32_t);
      for (size_t i = 0; i < count && totalSamples < maxSamples; ++i) {
        // Shift 24-bit I2S sample into 16-bit signed PCM with gentle +6dB gain
        int32_t s = raw32[i] >> 14;
        if (s > 32767) s = 32767;
        if (s < -32768) s = -32768;
        pcmOut[totalSamples++] = static_cast<int16_t>(s);
      }
    }
  }

  digitalWrite(PIN_LED_STATUS, LOW);
  size_t pcmBytes = totalSamples * sizeof(int16_t);
  writeWavHeader(g_wavBuffer, pcmBytes, MIC_SAMPLE_RATE);
  Serial.printf("[MIC] Captured %.2f s (%u bytes WAV)\n",
                static_cast<float>(totalSamples) / MIC_SAMPLE_RATE,
                static_cast<unsigned>(pcmBytes + WAV_HEADER_SIZE));
  return pcmBytes + WAV_HEADER_SIZE;
}

// ===================== SEND TO JARVIS & PLAY WAV ==============
static void sendVoiceAndPlayReply(size_t wavLen, const char* langCode) {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[NET] Wi-Fi disconnected!");
    return;
  }

  String url = String("http://") + JARVIS_HOST + ":" + String(JARVIS_PORT)
             + "/api/esp32/voice?lang=" + langCode
             + "&node_id=" + NODE_ID
             + "&gate=" + ENTRY_GATE;

  HTTPClient http;
  http.setTimeout(25000);
  http.begin(url);
  http.addHeader("Content-Type", "audio/wav");

  const char* headerKeys[] = {
    "X-Jarvis-Lang", "X-Jarvis-Mode", "X-Jarvis-Latency-Ms",
    "X-Jarvis-Transcript-B64", "X-Jarvis-Answer-B64"
  };
  http.collectHeaders(headerKeys, 5);

  Serial.printf("[NET] POST %s (%u bytes)...\n", url.c_str(), static_cast<unsigned>(wavLen));
  int httpCode = http.POST(g_wavBuffer, wavLen);

  if (httpCode != 200) {
    Serial.printf("[NET] Server returned HTTP %d: %s\n", httpCode, http.getString().c_str());
    http.end();
    return;
  }

  Serial.printf("[JARVIS] Lang=%s | Mode=%s | Total=%s ms\n",
                http.header("X-Jarvis-Lang").c_str(),
                http.header("X-Jarvis-Mode").c_str(),
                http.header("X-Jarvis-Latency-Ms").c_str());

  // Stream returned Piper Neural WAV directly into MAX98357A speaker
  WiFiClient* stream = http.getStreamPtr();
  uint8_t header[44];
  size_t gotHdr = stream->readBytes(header, 44);
  if (gotHdr == 44 && memcmp(header, "RIFF", 4) == 0) {
    uint32_t wavRate = TTS_SAMPLE_RATE;
    memcpy(&wavRate, header + 24, 4);
    setupI2SSpeaker(wavRate);
    Serial.printf("[SPK] Playing Piper Neural WAV (%u Hz)...\n", static_cast<unsigned>(wavRate));

    uint8_t chunk[1024];
    digitalWrite(PIN_LED_STATUS, HIGH);
    while (http.connected() && (stream->available() > 0 || http.getSize() != 0)) {
      size_t avail = stream->available();
      if (avail == 0) {
        delay(2);
        if (!stream->connected()) break;
        continue;
      }
      size_t toRead = avail > sizeof(chunk) ? sizeof(chunk) : avail;
      size_t n = stream->readBytes(chunk, toRead);
      if (n == 0) break;
      size_t written = 0;
      i2s_write(I2S_NUM_1, chunk, n, &written, portMAX_DELAY);
    }
    i2s_zero_dma_buffer(I2S_NUM_1);
    digitalWrite(PIN_LED_STATUS, LOW);
    Serial.println("[SPK] Playback finished.");
  }

  http.end();
}

// ===================== ARDUINO SETUP & LOOP ===================
void setup() {
  Serial.begin(115200);
  delay(400);
  Serial.println("\n=== Jarvis ESP32-S3 Distributed Edge Kiosk Node (Option A) ===");

  pinMode(PIN_BTN_EN, INPUT_PULLUP);
  pinMode(PIN_BTN_AR, INPUT_PULLUP);
  pinMode(PIN_LED_STATUS, OUTPUT);
  digitalWrite(PIN_LED_STATUS, LOW);

  g_wavBuffer = static_cast<uint8_t*>(ps_malloc(WAV_HEADER_SIZE + MAX_PCM_BYTES));
  if (!g_wavBuffer) {
    Serial.println("[ERR] PSRAM allocation failed! Enable OPI/QSPI PSRAM in Arduino Tools.");
    while (true) delay(1000);
  }

  setupI2SMic();
  setupI2SSpeaker(TTS_SAMPLE_RATE);

  Serial.printf("[NET] Connecting to offline campus LAN '%s'...", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
    Serial.print(".");
  }
  Serial.printf("\n[NET] Connected! ESP32-S3 IP: %s -> Jarvis Server: http://%s:%u\n",
                WiFi.localIP().toString().c_str(), JARVIS_HOST, JARVIS_PORT);
  Serial.println("[READY] Hold GPIO 14 (EN) or GPIO 15 (AR) to talk to Jarvis!");
}

void loop() {
  if (digitalRead(PIN_BTN_EN) == LOW) {
    delay(30);
    if (digitalRead(PIN_BTN_EN) == LOW) {
      size_t wavLen = recordWhileHeld(PIN_BTN_EN);
      if (wavLen > WAV_HEADER_SIZE + 6400) { // > 0.2s
        sendVoiceAndPlayReply(wavLen, "en");
      }
    }
  } else if (digitalRead(PIN_BTN_AR) == LOW) {
    delay(30);
    if (digitalRead(PIN_BTN_AR) == LOW) {
      size_t wavLen = recordWhileHeld(PIN_BTN_AR);
      if (wavLen > WAV_HEADER_SIZE + 6400) {
        sendVoiceAndPlayReply(wavLen, "ar");
      }
    }
  }
  delay(20);
}
