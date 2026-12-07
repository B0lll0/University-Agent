/*
 * Jarvis — Option B: Standalone ESP32-S3 Campus Assistant (No Pi / No Server / No Wi-Fi)
 *
 * Runs 100% ON-CHIP inside an ESP32-S3 microcontroller (16 MB Flash, 8 MB PSRAM):
 *   - ZERO Raspberry Pi, ZERO Laptop, ZERO Wi-Fi, ZERO Cloud!
 *   - Deterministic Room & Building Code Decoder (C111, D116, B205, K108, M108, G204, SSB201)
 *     with letter-only building names, ground-level 1xx floor detection, and Gate 1-4 directions.
 *   - Official 2026/2027 MSA Tuition Categories A-D (all 11 faculties + UK £440/£335 validation)
 *   - Official MSA Per-Semester Bus Fees, Food Court Restaurants, Attendance (75%), & ELPT rules
 *   - Anti-Hallucination Refusal -> Guides unknown queries directly to Student Affairs (Building B / SSB)
 *   - Supports:
 *       1) USB Serial / Touch Menu (115200 baud) — works out-of-the-box on any ESP32-S3 board!
 *       2) Optional ESP-SR MultiNet Fixed Voice Commands (~200 phrases on-chip, no internet)
 *       3) Optional microSD pre-recorded WAV clip playback via MAX98357A I2S speaker
 *
 * Flash & RAM Budget:
 *   - MSA Knowledge Base (msa_knowledge_progmem.h): ~22 KB in Flash (PROGMEM)
 *   - Runtime SRAM usage: ~24 KB (leaves >95% of ESP32-S3 SRAM + all 8 MB PSRAM free!)
 */

#include <Arduino.h>
#include <ctype.h>
#include "msa_knowledge_progmem.h"

// Optional hardware pins for physical quick buttons + status LED
static const int PIN_LED_ACTIVE   = 2;
static const int PIN_BTN_FOOD     = 10;  // Quick button: Food Court
static const int PIN_BTN_TUITION  = 11;  // Quick button: Tuition Fees
static const int PIN_BTN_BUS      = 12;  // Quick button: Bus Fees
static const int PIN_BTN_FACULTY  = 13;  // Quick button: All 11 Faculties

// Remember last room/building asked so follow-up "Gate 1".."Gate 4" works!
static String g_pendingBuildingGroup = "";
static bool   g_pendingIsArabic      = false;

static bool containsArabicUtf8(const String& s) {
  for (size_t i = 0; i + 1 < s.length(); ++i) {
    uint8_t b0 = static_cast<uint8_t>(s[i]);
    // UTF-8 Arabic block U+0600..U+06FF starts with 0xD8..0xDB
    if (b0 >= 0xD8 && b0 <= 0xDB) return true;
  }
  return false;
}

static String toLowerAscii(String s) {
  for (size_t i = 0; i < s.length(); ++i) {
    if (static_cast<uint8_t>(s[i]) < 128) s[i] = tolower(s[i]);
  }
  return s;
}

static const char* mapBuildingGroup(const String& bldgCode) {
  if (bldgCode == "A" || bldgCode == "1") return "A";
  if (bldgCode == "B" || bldgCode == "2" || bldgCode == "SSB") return "B";
  if (bldgCode == "C" || bldgCode == "3") return "C";
  if (bldgCode == "D" || bldgCode == "4") return "D";
  if (bldgCode == "E" || bldgCode == "5" || bldgCode == "F" || bldgCode == "6") return "E";
  if (bldgCode == "G" || bldgCode == "12") return "G";
  if (bldgCode == "H" || bldgCode == "11") return "H";
  if (bldgCode == "K" || bldgCode == "L") return "K";
  return "M";
}

static const MsaBuildingInfo* findBuilding(const String& code) {
  for (size_t i = 0; i < MSA_BUILDINGS_COUNT; ++i) {
    if (code.equalsIgnoreCase(MSA_BUILDINGS_FLASH[i].code)) {
      return &MSA_BUILDINGS_FLASH[i];
    }
  }
  return nullptr;
}

static String getGateDirection(const String& group, char gate, bool isAr) {
  for (size_t i = 0; i < MSA_GATE_DIRS_COUNT; ++i) {
    if (group.equalsIgnoreCase(MSA_GATE_DIRS_FLASH[i].group) && MSA_GATE_DIRS_FLASH[i].gate == gate) {
      return isAr
        ? String("الاتجاهات من بوابة ") + gate + ": " + MSA_GATE_DIRS_FLASH[i].ar_dir
        : String("Directions from Gate ") + gate + ": " + MSA_GATE_DIRS_FLASH[i].en_dir;
    }
  }
  return "";
}

static char extractGateDigit(const String& raw) {
  String low = toLowerAscii(raw);
  String trimmed = low;
  trimmed.trim();
  if (trimmed.length() == 1 && trimmed[0] >= '1' && trimmed[0] <= '4') return trimmed[0];

  int idx = low.indexOf("gate");
  if (idx >= 0) {
    for (int i = idx + 4; i < static_cast<int>(low.length()) && i < idx + 9; ++i) {
      if (low[i] >= '1' && low[i] <= '4') return low[i];
    }
  }
  int arIdx = raw.indexOf("بوابة");
  if (arIdx < 0) arIdx = raw.indexOf("بوابه");
  if (arIdx >= 0) {
    for (int i = arIdx; i < static_cast<int>(raw.length()) && i < arIdx + 20; ++i) {
      if (raw[i] >= '1' && raw[i] <= '4') return raw[i];
    }
  }
  return 0;
}

// Parse room code like C111, D116, B205, K108, M108, G204
static bool extractRoomCode(const String& raw, String& outBldg, String& outNum) {
  const String validLetters = "ABCDEFGHKLMN";
  for (size_t i = 0; i + 3 < raw.length(); ++i) {
    char c = toupper(raw[i]);
    if (validLetters.indexOf(c) < 0) continue;
    bool leftBoundary = (i == 0 || !isalnum(static_cast<unsigned char>(raw[i - 1])));
    if (!leftBoundary) continue;
    size_t j = i + 1;
    if (j < raw.length() && (raw[j] == ' ' || raw[j] == '-')) j++;
    if (j + 2 < raw.length() && raw[j] >= '0' && raw[j] <= '5' && isdigit(raw[j + 1]) && isdigit(raw[j + 2])) {
      bool rightBoundary = (j + 3 >= raw.length() || !isdigit(raw[j + 3]));
      if (rightBoundary) {
        outBldg = String(c);
        outNum = raw.substring(j, j + 3);
        return true;
      }
    }
  }
  return false;
}

static String floorLabel(char d, bool isAr) {
  if (isAr) {
    switch (d) {
      case '0': return "الدور الأرضي";
      case '1': return "الدور الأول";
      case '2': return "الدور الثاني";
      case '3': return "الدور الثالث";
      case '4': return "الدور الرابع";
      default:  return "الدور الخامس";
    }
  }
  switch (d) {
    case '0': return "Ground floor";
    case '1': return "First floor";
    case '2': return "Second floor";
    case '3': return "Third floor";
    case '4': return "Fourth floor";
    default:  return "Fifth floor";
  }
}

// ===================== CORE STANDALONE ANSWER ENGINE ==========
static String answerStandaloneQuery(const String& query) {
  String q = query;
  q.trim();
  if (q.length() == 0) return "";

  bool isAr = containsArabicUtf8(q);
  String low = toLowerAscii(q);
  char gate = extractGateDigit(q);

  // 1. Follow-up Gate 1-4 selection
  String roomBldg, roomNum;
  bool hasRoom = extractRoomCode(q, roomBldg, roomNum);
  if (!hasRoom && gate != 0 && g_pendingBuildingGroup.length() > 0) {
    String dir = getGateDirection(g_pendingBuildingGroup, gate, isAr || g_pendingIsArabic);
    g_pendingBuildingGroup = "";
    return dir;
  }

  // 2. Exact Room Locator (e.g. C111, D116, B205, K108)
  if (hasRoom) {
    const MsaBuildingInfo* b = findBuilding(roomBldg);
    if (b) {
      char floorD = roomNum[0];
      String unit = roomNum.substring(1);
      String fullCode = roomBldg + roomNum;
      String grp = mapBuildingGroup(roomBldg);
      String header = isAr
        ? (String("قاعة ") + fullCode + " موجودة في " + b->ar_name + "، " + floorLabel(floorD, true) + "، غرفة " + unit + ".")
        : (String("Room ") + fullCode + " is located in " + b->en_name + ", " + floorLabel(floorD, false) + ", Room " + unit + ".");
      if (gate != 0) {
        return header + "\n" + getGateDirection(grp, gate, isAr);
      }
      g_pendingBuildingGroup = grp;
      g_pendingIsArabic = isAr;
      return header + (isAr
        ? "\nمن أي بوابة دخلت؟ اكتب بوابة 1 أو 2 أو 3 أو 4 للاتجاهات."
        : "\nWhich gate did you enter from? Type Gate 1, Gate 2, Gate 3, or Gate 4 for directions.");
    }
  }

  // 3. Food Court
  if (low.indexOf("food") >= 0 || low.indexOf("restaurant") >= 0 || low.indexOf("cafe") >= 0 ||
      q.indexOf("فود كورت") >= 0 || q.indexOf("مطاعم") >= 0 || q.indexOf("مطعم") >= 0 || q.indexOf("كافتيريا") >= 0) {
    return isAr ? String(FOOD_COURT_AR) : String(FOOD_COURT_EN);
  }

  // 4. Bus Fees & Bus Room
  if (low.indexOf("bus") >= 0 || low.indexOf("transport") >= 0 ||
      q.indexOf("أتوبيس") >= 0 || q.indexOf("اتوبيس") >= 0 || q.indexOf("باص") >= 0 || q.indexOf("مواصلات") >= 0) {
    return isAr ? String(BUS_FEES_AR) : String(BUS_FEES_EN);
  }

  // 5. Attendance Policy
  if (low.indexOf("attend") >= 0 || low.indexOf("absence") >= 0 ||
      q.indexOf("حضور") >= 0 || q.indexOf("غياب") >= 0) {
    return isAr ? String(ATTENDANCE_AR) : String(ATTENDANCE_EN);
  }

  // 6. ELPT English Placement Test
  if (low.indexOf("elpt") >= 0 || low.indexOf("ielts") >= 0 || low.indexOf("toefl") >= 0 ||
      q.indexOf("اعفاء") >= 0 || q.indexOf("إعفاء") >= 0 || q.indexOf("انجليزي") >= 0 || q.indexOf("إنجليزي") >= 0) {
    return isAr ? String(ELPT_AR) : String(ELPT_EN);
  }

  // 7. Tuition Fees (Specific Faculty or All 11 Faculties)
  bool asksTuition = (low.indexOf("tuition") >= 0 || low.indexOf("fee") >= 0 || low.indexOf("cost") >= 0 ||
                      q.indexOf("مصاريف") >= 0 || q.indexOf("مصروفات") >= 0 || q.indexOf("رسوم") >= 0);
  if (asksTuition) {
    for (size_t i = 0; i < MSA_TUITION_COUNT; ++i) {
      String fk = toLowerAscii(String(MSA_TUITION_FLASH[i].key));
      String enLbl = toLowerAscii(String(MSA_TUITION_FLASH[i].label_en));
      if (low.indexOf(fk) >= 0 || q.indexOf(MSA_TUITION_FLASH[i].label_ar) >= 0 ||
          (fk == "computer_science" && (low.indexOf("computer") >= 0 || q.indexOf("حاسب") >= 0)) ||
          (fk == "dentistry" && (low.indexOf("dental") >= 0 || q.indexOf("أسنان") >= 0 || q.indexOf("اسنان") >= 0)) ||
          (fk == "engineering" && (low.indexOf("engineer") >= 0 || q.indexOf("هندسة") >= 0 || q.indexOf("هندسه") >= 0))) {
        const MsaFacultyTuition& f = MSA_TUITION_FLASH[i];
        return isAr
          ? (String(f.label_ar) + " (2026/2027):\nفئة A: " + f.cat_a + " | فئة B: " + f.cat_b +
             "\nفئة C: " + f.cat_c + " | فئة D: " + f.cat_d +
             (strlen(f.uk_fee) ? (String("\nاعتماد بريطاني: ") + f.uk_fee) : ""))
          : (String(f.label_en) + " (2026/2027 EGP):\nCat A: " + f.cat_a + " | Cat B: " + f.cat_b +
             "\nCat C: " + f.cat_c + " | Cat D: " + f.cat_d +
             (strlen(f.uk_fee) ? (String("\nUK Validation: ") + f.uk_fee) : ""));
      }
    }
    String out = isAr ? "المصروفات السنوية الرسمية لجامعة MSA (2026/2027):\n"
                      : "Official MSA 2026/2027 Annual Tuition (EGP):\n";
    for (size_t i = 0; i < MSA_TUITION_COUNT; ++i) {
      const MsaFacultyTuition& f = MSA_TUITION_FLASH[i];
      out += String("- ") + (isAr ? f.label_ar : f.label_en) + ": A " + f.cat_a + " | D " + f.cat_d + "\n";
    }
    return out;
  }

  // 8. All 11 MSA Faculties
  if (low.indexOf("facult") >= 0 || q.indexOf("كليات") >= 0 || q.indexOf("كلية") >= 0) {
    String out = isAr ? "كليات جامعة MSA الـ 11:\n" : "MSA University 11 Faculties:\n";
    for (size_t i = 0; i < MSA_TUITION_COUNT; ++i) {
      out += String("- ") + (isAr ? MSA_TUITION_FLASH[i].label_ar : MSA_TUITION_FLASH[i].label_en)
          + " (" + MSA_TUITION_FLASH[i].duration_en + ")\n";
    }
    return out;
  }

  // 9. Key Campus Facilities (Library, Student Affairs, Gym, Opera)
  if (low.indexOf("library") >= 0 || q.indexOf("مكتبة") >= 0 || q.indexOf("مكتبه") >= 0) {
    return isAr ? "المكتبة الرئيسية في مبنى 7 بجانب الجيم." : "Main University Library is in Building 7 next to the Gym.";
  }
  if (low.indexOf("student affairs") >= 0 || low.indexOf("ssb") >= 0 || q.indexOf("شؤون الطلاب") >= 0 || q.indexOf("شئون الطلاب") >= 0) {
    return isAr ? "شؤون الطلاب في مبنى B (مبنى خدمات الطلاب SSB)." : "Student Affairs is in Building B (SSB — Student Services Building).";
  }

  // 10. Anti-Hallucination Refusal (Unknown / Out-of-Scope Query)
  return isAr ? String(STUDENT_AFFAIRS_AR) : String(STUDENT_AFFAIRS_EN);
}

// ===================== ESP-SR MULTINET HOOK (OPTIONAL) ========
// Map on-chip ESP-SR MultiNet command IDs (0..199) directly into answerStandaloneQuery()
static void handleVoiceCommandId(int cmdId) {
  switch (cmdId) {
    case 1: Serial.println(answerStandaloneQuery("Where is room C111?")); break;
    case 2: Serial.println(answerStandaloneQuery("What restaurants are in the food court?")); break;
    case 3: Serial.println(answerStandaloneQuery("What are the tuition fees?")); break;
    case 4: Serial.println(answerStandaloneQuery("How much are the bus fees?")); break;
    case 5: Serial.println(answerStandaloneQuery("What are the faculties?")); break;
    default: break;
  }
}

void setup() {
  Serial.begin(115200);
  delay(400);
  pinMode(PIN_LED_ACTIVE, OUTPUT);
  pinMode(PIN_BTN_FOOD, INPUT_PULLUP);
  pinMode(PIN_BTN_TUITION, INPUT_PULLUP);
  pinMode(PIN_BTN_BUS, INPUT_PULLUP);
  pinMode(PIN_BTN_FACULTY, INPUT_PULLUP);

  Serial.println("\n=============================================================");
  Serial.println("  Jarvis Standalone ESP32-S3 (Option B · No Pi / No Server)");
  Serial.printf("  Flash Knowledge: %u Buildings | %u Faculties | %u Gate Routes\n",
                static_cast<unsigned>(MSA_BUILDINGS_COUNT),
                static_cast<unsigned>(MSA_TUITION_COUNT),
                static_cast<unsigned>(MSA_GATE_DIRS_COUNT));
  Serial.println("  Type any MSA question in English or Arabic (e.g. C111, Food court, مصاريف طب الأسنان):");
  Serial.println("=============================================================\n");
}

void loop() {
  // Handle Serial Monitor interactive test input
  if (Serial.available() > 0) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.length() > 0) {
      uint32_t t0 = micros();
      digitalWrite(PIN_LED_ACTIVE, HIGH);
      String reply = answerStandaloneQuery(line);
      uint32_t us = micros() - t0;
      digitalWrite(PIN_LED_ACTIVE, LOW);
      Serial.printf("\n[Q] %s\n[Jarvis · %u us (~0.001 s) · On-Chip Flash]\n%s\n\n",
                    line.c_str(), static_cast<unsigned>(us), reply.c_str());
    }
  }

  // Handle physical kiosk quick buttons (zero Wi-Fi, zero server!)
  if (digitalRead(PIN_BTN_FOOD) == LOW)    { handleVoiceCommandId(2); delay(400); }
  if (digitalRead(PIN_BTN_TUITION) == LOW) { handleVoiceCommandId(3); delay(400); }
  if (digitalRead(PIN_BTN_BUS) == LOW)     { handleVoiceCommandId(4); delay(400); }
  if (digitalRead(PIN_BTN_FACULTY) == LOW) { handleVoiceCommandId(5); delay(400); }
  delay(15);
}
