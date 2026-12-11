#pragma once
// Auto-generated from MSA University 2026/2027 Official Guides (scripts/export_msa_flash_header.py)
// Stored in ESP32-S3 on-chip Flash (PROGMEM) — ZERO Raspberry Pi, ZERO Server, ZERO Internet!
#include <Arduino.h>

struct MsaBuildingInfo {
  const char* code;
  const char* en_name;
  const char* ar_name;
  const char* en_desc;
  const char* ar_desc;
};

struct MsaFacultyTuition {
  const char* key;
  const char* label_en;
  const char* label_ar;
  const char* duration_en;
  const char* cat_a;
  const char* cat_b;
  const char* cat_c;
  const char* cat_d;
  const char* uk_fee;
};

struct MsaGateDir {
  const char* group;
  char gate;
  const char* en_dir;
  const char* ar_dir;
};

static const MsaBuildingInfo MSA_BUILDINGS_FLASH[] PROGMEM = {
  {"A", "Building A", "مبنى A", "Houses University Administration, Faculty of Languages, Faculty of Mass Communication, and Faculty of Management Sciences.", "يضم الإدارة الجامعية وكليات اللغات والإعلام والعلوم الإدارية."},
  {"B", "Building B", "مبنى B", "Serves as the Student Services Building (SSB) housing Student Affairs, registration support, student activities, seminar rooms, career events, and the campus Cinema Hall.", "مبنى خدمات الطلاب (SSB) ويضم شؤون الطلاب والأنشطة الطلابية وقاعات الندوات وقاعة السينما الجامعية."},
  {"C", "Building C", "مبنى C", "Main scientific academic complex housing Faculty of Pharmacy, Faculty of Engineering, Faculty of Biotechnology, Faculty of Computer Science, and Faculty of Dentistry.", "المجمع الأكاديمي العلمي الرئيسي ويضم كليات الصيدلة والهندسة والتكنولوجيا الحيوية وعلوم الحاسب وطب الأسنان."},
  {"D", "Building D", "مبنى D", "Dedicated to specialized scientific research laboratories and Faculty of Dentistry Outpatient Clinics.", "مخصص للمعامل العلمية المتخصصة وعيادات كلية طب الأسنان الخارجية."},
  {"E", "Building E", "مبنى E", "Houses the Faculty of Arts and Design (Interior Architecture, Graphics, and Media Arts), classrooms, and faculty offices.", "يضم كلية الفنون والتصميم (العمارة الداخلية والجرافيك والفنون الإعلامية) وقاعات دراسية ومكاتب إدارية."},
  {"F", "Building F", "مبنى F", "Part of the academic workshops and engineering support zone for Engineering and Design technical workshops.", "يقع ضمن نطاق الورش الفنية والهندسية وورش الهندسة والتصميم."},
  {"G", "Building G", "مبنى G", "Major campus landmark housing lecture halls, auditoriums, computer labs, staff rooms, Arts and Design exhibition spaces, cafeteria, and the 1,150 seat MSA Opera House indoor theater.", "معلم معماري رئيسي يضم قاعات المحاضرات والمدرجات ومعامل الكمبيوتر ومكاتب هيئة التدريس ومعارض الفنون ودار أوبرا جامعة MSA بسعة 1150 مقعداً."},
  {"H", "Building H", "مبنى H", "Serves as the Research Center featuring dental outpatient clinics, operation theaters, radiology rooms, sterilization units, and computer labs.", "مركز الأبحاث ويضم عيادات طب الأسنان وغرف العمليات والأشعة والتعقيم ومعامل الكمبيوتر."},
  {"K", "Building K", "مبنى K", "Hosts lecture halls, computer labs, and sessions for Computer Science and Pharmacy, plus Room K108 (official MSA Bus Subscription Room).", "يضم قاعات محاضرات ومعامل لكلية علوم الحاسب وكلية الصيدلة، بالإضافة إلى غرفة K108 (مكتب اشتراكات أتوبيسات الجامعة)."},
  {"L", "Building L", "مبنى L", "Academic classrooms and faculty support block inside the 50 acre MSA 6th of October campus.", "مبنى قاعات دراسية وخدمات أكاديمية داخل حرم جامعة MSA في مدينة 6 أكتوبر."},
  {"M", "Building M", "مبنى M", "Houses specialized rooms and clinical workshops primarily used by the Faculty of Physical Therapy (including Room M108).", "يضم القاعات وورش التدريب الإكلينيكي التابعة لكلية العلاج الطبيعي (بما في ذلك قاعة M108)."},
  {"N", "Building N", "مبنى N", "Academic classrooms and laboratories block inside MSA University's 6th of October campus.", "مبنى قاعات دراسية ومعامل داخل حرم جامعة MSA في مدينة 6 أكتوبر."},
  {"7", "Building 7", "مبنى 7", "Houses the Main University Library and the MSA Gymnasium and fitness complex.", "يضم المكتبة الجامعية الرئيسية وجيم الجامعة والمرافق الرياضية."},
  {"11", "Building 11", "مبنى 11", "Dedicated extension building for the Faculty of Oral and Dental Medicine.", "مبنى التوسعة المخصص لكلية طب الفم والأسنان."},
  {"12", "Building 12", "مبنى 12", "Houses the Main Theater and large conference and seminar halls.", "يضم المسرح الرئيسي وقاعات المؤتمرات والندوات الكبرى."},
  {"SSB", "Building B (SSB — Student Services Building)", "مبنى B (مبنى خدمات الطلاب SSB)", "Central student hub for Student Affairs, registration services, student activities, seminar rooms, career fairs, and the renovated campus Cinema Hall.", "المركز الرئيسي لشؤون الطلاب والأنشطة الطلابية والندوات وفعاليات التوظيف وقاعة السينما الجامعية."},
};
static const size_t MSA_BUILDINGS_COUNT = sizeof(MSA_BUILDINGS_FLASH) / sizeof(MSA_BUILDINGS_FLASH[0]);

static const MsaFacultyTuition MSA_TUITION_FLASH[] PROGMEM = {
  {"dentistry", "Faculty of Dentistry", "كلية طب الأسنان", "5 year plan + Internship", "235,000 EGP", "250,000 EGP", "274,680 EGP", "350,000 EGP", ""},
  {"physical_therapy", "Faculty of Physical Therapy", "كلية العلاج الطبيعي", "5 year plan (195 credits) + Internship", "145,000 EGP", "155,000 EGP", "177,500 EGP", "250,000 EGP", "£335"},
  {"pharmacy", "Faculty of Pharmacy", "كلية الصيدلة", "5 year plan + Internship", "135,000 EGP", "150,000 EGP", "170,000 EGP", "210,000 EGP", "£440"},
  {"biotechnology", "Faculty of Biotechnology", "كلية التكنولوجيا الحيوية", "4 year plan", "90,000 EGP", "105,000 EGP", "126,000 EGP", "200,000 EGP", "£440"},
  {"nutrition", "Faculty of Nutrition & Food Technology", "كلية التغذية وتكنولوجيا الغذاء", "4 year plan", "90,000 EGP", "105,000 EGP", "126,000 EGP", "200,000 EGP", "£440"},
  {"engineering", "Faculty of Engineering", "كلية الهندسة", "5 year plan", "120,000 EGP", "130,000 EGP", "155,000 EGP", "200,000 EGP", "£440"},
  {"computer_science", "Faculty of Computer Science", "كلية علوم الحاسب", "4 year plan (140 credits)", "113,000 EGP", "123,000 EGP", "140,000 EGP", "190,000 EGP", "£440"},
  {"arts_and_design", "Faculty of Arts & Design", "كلية الفنون والتصميم", "4 year plan", "95,000 EGP", "109,000 EGP", "136,000 EGP", "200,000 EGP", "£335"},
  {"management", "Faculty of Management Sciences", "كلية علوم الإدارة", "4 year plan (Levels 1 to 4)", "100,000 EGP", "117,000 EGP", "130,000 EGP", "200,000 EGP", "£440"},
  {"mass_communication", "Faculty of Mass Communication", "كلية الإعلام", "4 year plan", "85,000 EGP", "94,000 EGP", "105,000 EGP", "200,000 EGP", "£335"},
  {"languages", "Faculty of Languages", "كلية اللغات والترجمة", "4 year plan", "60,000 EGP", "68,000 EGP", "78,750 EGP", "150,000 EGP", "£335"},
};
static const size_t MSA_TUITION_COUNT = sizeof(MSA_TUITION_FLASH) / sizeof(MSA_TUITION_FLASH[0]);

static const MsaGateDir MSA_GATE_DIRS_FLASH[] PROGMEM = {
  {"A", '1', "Enter through Gate 1 (nearest gate); Building A is directly ahead on your left at the main entrance plaza.", "ادخل من بوابة 1 (أقرب بوابة)؛ ستجد مبنى A أمامك مباشرة على اليسار عند الساحة الرئيسية."},
  {"A", '2', "Enter through Gate 2 by the Campus Garden, turn right along the front walkway past Building B (SSB) to reach Building A.", "ادخل من بوابة 2 بجانب حديقة الحرم، واتجه يميناً على الممشى الأمامي بعد مبنى B (SSB) لتصل إلى مبنى A."},
  {"A", '3', "Enter through Gate 3, walk along the main spine past Building C and Building B (SSB) toward the front plaza to reach Building A.", "ادخل من بوابة 3 وسر في الممشى الرئيسي مروراً بمبنى C ومبنى B (SSB) نحو الساحة الأمامية لتصل إلى مبنى A."},
  {"A", '4', "Enter through Gate 4 near the bus zone, walk straight across the central campus walkway toward the main front plaza to reach Building A.", "ادخل من بوابة 4 بالقرب من منطقة الأتوبيسات، وسر للأمام عبر الممشى الرئيسي نحو الساحة الأمامية لتصل إلى مبنى A."},
  {"B", '1', "Enter through Gate 1, walk straight past Building A on your left to reach Building B (SSB) right ahead.", "ادخل من بوابة 1 وسر للأمام بعد مبنى A على يسارك لتصل مباشرة إلى مبنى B (مبنى خدمات الطلاب SSB)."},
  {"B", '2', "Enter through Gate 2 (nearest gate) beside the Campus Garden; Building B (SSB) is immediately ahead.", "ادخل من بوابة 2 (أقرب بوابة) بجانب حديقة الحرم الجامعي؛ ستجد مبنى B (SSB) أمامك مباشرة."},
  {"B", '3', "Enter through Gate 3, walk straight past Building D and Building C toward the Campus Garden to reach Building B (SSB).", "ادخل من بوابة 3 وسر للأمام مروراً بمبنى D ومبنى C باتجاه حديقة الحرم لتصل إلى مبنى B (SSB)."},
  {"B", '4', "Enter through Gate 4, walk along the central walkway past the food court toward the Campus Garden to reach Building B (SSB).", "ادخل من بوابة 4 وسر في الممشى الأوسط مروراً بمنطقة المطاعم نحو حديقة الحرم لتصل إلى مبنى B (SSB)."},
  {"C", '1', "Enter through Gate 1, walk straight past Building A and Building B (SSB) along the main walkway to reach Building C.", "ادخل من بوابة 1 وسر للأمام مروراً بمبنى A ومبنى B (SSB) على الممشى الرئيسي لتصل إلى مبنى C."},
  {"C", '2', "Enter through Gate 2 (nearest gate) beside the Campus Garden, walk straight past Building B (SSB) directly into Building C.", "ادخل من بوابة 2 (أقرب بوابة) بجانب حديقة الحرم الجامعي، وسر للأمام مباشرة بعد مبنى B (SSB) لتدخل مبنى C."},
  {"C", '3', "Enter through Gate 3 from the Mehwar side, walk straight past Building D into Building C.", "ادخل من بوابة 3 من جهة المحور، وسر للأمام بعد مبنى D لتصل مباشرة إلى مبنى C."},
  {"C", '4', "Enter through Gate 4 near the bus zone, walk across the central walkway past the food court to reach Building C.", "ادخل من بوابة 4 بالقرب من منطقة الأتوبيسات، واعبر الممشى الأوسط بعد منطقة المطاعم لتصل إلى مبنى C."},
  {"D", '1', "Enter through Gate 1, walk past Building A, Building B (SSB), and Building C to reach Building D.", "ادخل من بوابة 1 وسر مروراً بمبنى A ومبنى B (SSB) ومبنى C لتصل إلى مبنى D."},
  {"D", '2', "Enter through Gate 2 beside the Campus Garden, continue past Building C along the academic walkway to Building D.", "ادخل من بوابة 2 بجانب حديقة الحرم، وأكمل السير بعد مبنى C على الممشى الأكاديمي لتصل إلى مبنى D."},
  {"D", '3', "Enter through Gate 3 (nearest gate) from the Mehwar side; Building D is right ahead on your left.", "ادخل من بوابة 3 (أقرب بوابة) من جهة المحور؛ ستجد مبنى D أمامك مباشرة على اليسار."},
  {"D", '4', "Enter through Gate 4, walk along the main walkway past Building G and Building C toward the labs wing to reach Building D.", "ادخل من بوابة 4 وسر في الممشى الرئيسي مروراً بمبنى G ومبنى C باتجاه جناح المعامل لتصل إلى مبنى D."},
  {"E", '1', "Enter through Gate 1, walk straight through the central plaza past Building B and Building C toward the Arts wing to reach Building E.", "ادخل من بوابة 1 وسر عبر الساحة الوسطى مروراً بمبنى B ومبنى C نحو جناح الفنون لتصل إلى مبنى E."},
  {"E", '2', "Enter through Gate 2 beside the Campus Garden, walk past Building C and bear left toward Building E.", "ادخل من بوابة 2 بجانب حديقة الحرم، وسر بعد مبنى C واتجه يساراً لتصل إلى مبنى E."},
  {"E", '3', "Enter through Gate 3 (nearest gate), walk straight past the workshops and Building D to reach Building E.", "ادخل من بوابة 3 (أقرب بوابة) وسر للأمام بعد الورش ومبنى D لتصل إلى مبنى E."},
  {"E", '4', "Enter through Gate 4, walk past Building G exhibition plaza and continue straight to reach Building E.", "ادخل من بوابة 4 وسر مروراً بساحة معارض مبنى G وأكمل للأمام لتصل إلى مبنى E."},
  {"G", '1', "Enter through Gate 1, walk along the main central boulevard past SSB and the food court toward the Opera House to reach Building G.", "ادخل من بوابة 1 وسر في الممشى الرئيسي مروراً بمبنى SSB ومنطقة المطاعم باتجاه دار الأوبرا لتصل إلى مبنى G."},
  {"G", '2', "Enter through Gate 2 beside the Campus Garden, walk straight across the green plaza past the food court to reach Building G.", "ادخل من بوابة 2 بجانب حديقة الحرم، واعبر الساحة الخضراء مروراً بمنطقة المطاعم لتصل إلى مبنى G."},
  {"G", '3', "Enter through Gate 3, walk across past Building E and the workshops toward the central auditorium zone to reach Building G.", "ادخل من بوابة 3 واعبر بعد مبنى E والورش باتجاه منطقة المدرجات الكبرى لتصل إلى مبنى G."},
  {"G", '4', "Enter through Gate 4 (nearest gate) near the bus stop; Building G (Opera House landmark) is directly ahead.", "ادخل من بوابة 4 (أقرب بوابة) بالقرب من موقف الأتوبيسات؛ ستجد مبنى G (دار الأوبرا) أمامك مباشرة."},
  {"H", '1', "Enter through Gate 1, walk past Building A, Building C, and Building D toward the Research Center wing to reach Building H.", "ادخل من بوابة 1 وسر مروراً بمبنى A ومبنى C ومبنى D نحو جناح مركز الأبحاث لتصل إلى مبنى H."},
  {"H", '2', "Enter through Gate 2, walk straight past Building C and Building D to reach Building H (Research Center).", "ادخل من بوابة 2 وسر للأمام بعد مبنى C ومبنى D لتصل إلى مبنى H (مركز الأبحاث)."},
  {"H", '3', "Enter through Gate 3 (nearest gate), walk directly toward the medical and research block beside Building D to reach Building H.", "ادخل من بوابة 3 (أقرب بوابة) وتوجه مباشرة إلى جناح الأبحاث والعيادات بجوار مبنى D لتصل إلى مبنى H."},
  {"H", '4', "Enter through Gate 4, walk past Building G and Building 11 toward the medical wing to reach Building H.", "ادخل من بوابة 4 وسر بعد مبنى G ومبنى 11 نحو الجناح الطبي لتصل إلى مبنى H."},
  {"K", '1', "Enter through Gate 1, walk through the main plaza past SSB and Building C toward the bus and labs side to reach Building K.", "ادخل من بوابة 1 وسر عبر الساحة الرئيسية بعد مبنى SSB ومبنى C نحو جهة الأتوبيسات والمعامل لتصل إلى مبنى K."},
  {"K", '2', "Enter through Gate 2 beside the Campus Garden, walk across the food court plaza toward Building G and Building K.", "ادخل من بوابة 2 بجانب حديقة الحرم، واعبر ساحة المطاعم باتجاه مبنى G لتصل إلى مبنى K."},
  {"K", '3', "Enter through Gate 3, walk across past Building 6 Workshops and Building 7 Library toward the bus zone to reach Building K.", "ادخل من بوابة 3 واعبر بعد ورش مبنى 6 ومكتبة مبنى 7 باتجاه منطقة الأتوبيسات لتصل إلى مبنى K."},
  {"K", '4', "Enter through Gate 4 (nearest gate) at the university bus zone; Building K (Bus Room K108 and labs) is right beside the entrance.", "ادخل من بوابة 4 (أقرب بوابة) عند منطقة أتوبيسات الجامعة؛ ستجد مبنى K (وغرفة الأتوبيسات K108) بجوار البوابة مباشرة."},
  {"M", '1', "Enter through Gate 1, follow the main campus walkway past SSB and the food court toward the sports and clinical zone to reach Building M.", "ادخل من بوابة 1 واتبع الممشى الرئيسي بعد مبنى SSB ومنطقة المطاعم نحو منطقة الملاعب والعلاج الطبيعي لتصل إلى مبنى M."},
  {"M", '2', "Enter through Gate 2, cross the green plaza past Building 7 (Library and Gym) to reach Building M.", "ادخل من بوابة 2 واعبر الساحة الخضراء بعد مبنى 7 (المكتبة والجيم) لتصل إلى مبنى M."},
  {"M", '3', "Enter through Gate 3, walk past Building E and Building 6 toward the sports courts to reach Building M.", "ادخل من بوابة 3 وسر بعد مبنى E ومبنى 6 باتجاه الملاعب الرياضية لتصل إلى مبنى M."},
  {"M", '4', "Enter through Gate 4 (nearest gate), walk past Building K and the sports area directly into Building M.", "ادخل من بوابة 4 (أقرب بوابة) وسر بعد مبنى K والمنطقة الرياضية مباشرة إلى مبنى M."},
};
static const size_t MSA_GATE_DIRS_COUNT = sizeof(MSA_GATE_DIRS_FLASH) / sizeof(MSA_GATE_DIRS_FLASH[0]);

static const char FOOD_COURT_EN[] PROGMEM = "MSA University Food Court restaurants and cafes:\n- Qadra\n- Krispy Kreme\n- Cinnabon\n- Cilantro\n- TBS (The Bakery Shop)\n- Batates & Zalabya\n- Abu Auf\n- Costa Coffee\n- Papa John's";
static const char FOOD_COURT_AR[] PROGMEM = "المطاعم والكافيهات في فود كورت جامعة MSA:\n- قدرة\n- كريسبي كريم\n- سينابون\n- سيلانترو\n- تي بي إس (TBS)\n- بطاطس وزلابيا\n- أبو عوف\n- كوستا كوفي\n- بابا جونز";
static const char BUS_FEES_EN[] PROGMEM = "Official MSA Bus Fees (per semester):\n- October / Zayed / Hadayek El Ahram: 12,000 EGP\n- Haram / Faisal / Mohandessin: 14,000 EGP\n- El Sayyeda Zeinab / El Manial: 15,000 EGP\n- Maadi / Nasr City / Heliopolis / Shubra: 17,000 EGP\n- New Cairo / Helwan / Suez Bridge: 18,000 EGP\n- Al Rehab: 23,000 EGP | Madinaty: 25,000 EGP\nReserve at Bus Room K108 (Building K) or Bus-payment@msa.edu.eg.";
static const char BUS_FEES_AR[] PROGMEM = "رسوم أتوبيسات جامعة MSA (لكل فصل دراسي):\n- أكتوبر / الشيخ زايد / حدائق الأهرام: 12,000 جنيه\n- الهرم / فيصل / المهندسين: 14,000 جنيه\n- السيدة زينب / المنيل: 15,000 جنيه\n- المعادي / مدينة نصر / مصر الجديدة / شبرا: 17,000 جنيه\n- القاهرة الجديدة / حلوان / جسر السويس: 18,000 جنيه\n- الرحاب: 23,000 جنيه | مدينتي: 25,000 جنيه\nالحجز في غرفة الأتوبيس K108 (مبنى K) أو Bus-payment@msa.edu.eg.";
static const char ATTENDANCE_EN[] PROGMEM = "MSA Attendance Policy: Students must maintain at least 75% attendance across lectures, tutorials, and labs for each module. Exceeding 25% absence results in exam deprivation.";
static const char ATTENDANCE_AR[] PROGMEM = "قواعد الحضور بجامعة MSA: يشترط حضور 75% على الأقل في المحاضرات والسكاشن والمعامل لكل مادة، وتجاوز 25% غياب يؤدي للحرمان من الامتحان النهائي.";
static const char ELPT_EN[] PROGMEM = "ELPT Exemption: Valid IELTS, TOEFL, IGCSE English (grade B or 6+), IB, Canadian diploma, or qualifying SAT/ACT/EST scores exempt you from the English Language Placement Test.";
static const char ELPT_AR[] PROGMEM = "الإعفاء من اختبار الإنجليزي ELPT: يُعفى حاملو شهادات IELTS أو TOEFL أو IGCSE إنجليزي (B أو 6+) أو IB أو الدبلومة الكندية أو درجات SAT/ACT/EST المؤهلة.";
static const char STUDENT_AFFAIRS_EN[] PROGMEM = "I don't have that information in my standalone ESP32-S3 records. Please check with Student Affairs in Building B (SSB).";
static const char STUDENT_AFFAIRS_AR[] PROGMEM = "لا تتوفر هذه المعلومة في سجلات شريحة ESP32-S3 لدي. يرجى مراجعة شؤون الطلاب في مبنى B (مبنى خدمات الطلاب SSB).";
