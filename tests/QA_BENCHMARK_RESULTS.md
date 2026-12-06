# Jarvis Offline Edge AI Campus Assistant — Full Q&A & TTS Benchmark Results

- **Generated:** `2026-12-06 23:31 UTC`
- **Local LLM:** `qwen2.5:1.5b-instruct-q4_K_M` (Ollama Q4_K_M on GPU)
- **Vector Store:** Persistent ChromaDB (`1071` vectors via `nomic-embed-text (Ollama)`)
- **Offline Neural TTS:** Piper ONNX (`en_US-lessac-medium` + `ar_JO-kareem-medium`)

## 1. Overall Summary

| Metric | Result |
|---|---|
| **Total Q&A Tests Passed** | **50 / 50 (100.0%)** |
| **Structured & Safety Gate TTFT** (37 tests) | **avg 40.0 ms** (median 23.4 ms, max 253.0 ms) |
| **Qwen 2.5 1.5B RAG TTFT** (13 tests) | **avg 225.4 ms (0.23 s)** (median 219.1 ms, max 391.4 ms) |
| **English Piper TTS Delay** (10 warm calls) | **avg 1093.3 ms (1.09 s)**, RTF 0.106 |
| **Arabic Piper TTS Delay** (10 warm calls) | **avg 1347.8 ms (1.35 s)**, RTF 0.103 |
| **Combined TTS Delay** (20 warm calls) | **avg 1220.6 ms (1.22 s)**, min 686.6 ms, max 1800.2 ms |

## 2. Full 50-Case Bilingual Q&A Results Table

| # | Status | Category | Lang | TTFT (ms) | Total (ms) | Mode | Question | Answer Preview |
|---:|---|---|---|---:|---:|---|---|---|
| 1 | **PASS** | 1. Room Locator | EN | 40 | 40 | `msa_room_locator` | Where is room C111? | Room C111 is located in Building C, First floor, Room 11. Which gate did you enter from? Choose Gate 1, Gate … |
| 2 | **PASS** | 1. Room Locator | EN | 42 | 42 | `msa_room_locator` | Where is room K108? | Room K108 is located in Building K, First floor, Room 08. Which gate did you enter from? Choose Gate 1, Gate … |
| 3 | **PASS** | 1. Room Locator | EN | 44 | 44 | `msa_room_locator` | Where is room M108? | Room M108 is located in Building M, First floor, Room 08. Which gate did you enter from? Choose Gate 1, Gate … |
| 4 | **PASS** | 1. Room Locator | EN | 33 | 33 | `msa_room_locator` | Where is room G204? | Room G204 is located in Building G, Second floor, Room 04. Which gate did you enter from? Choose Gate 1, Gate… |
| 5 | **PASS** | 1. Room Locator | AR | 31 | 31 | `msa_room_locator` | فين قاعة B205؟ | قاعة B205 موجودة في مبنى B، الدور الثاني، غرفة 05. من أي بوابة دخلت الجامعة؟ اختر بوابة 1 أو بوابة 2 أو بوابة… |
| 6 | **PASS** | 1. Room Locator | AR | 37 | 37 | `msa_room_locator` | فين قاعة C111 من بوابة 2؟ | قاعة C111 موجودة في مبنى C، الدور الأول، غرفة 11. الاتجاهات من بوابة 2: ادخل من بوابة 2 (أقرب بوابة) بجانب حد… |
| 7 | **PASS** | 1. Room Locator | EN | 33 | 33 | `msa_room_locator` | Gate 3 | Directions from Gate 3: Enter through Gate 3 from the Mehwar side, walk straight past Building D into Buildin… |
| 8 | **PASS** | 2. Facilities | EN | 23 | 23 | `msa_room_locator` | Where is the library? | The Main University Library at MSA University is located in Building 7 (alongside the MSA Gymnasium and sport… |
| 9 | **PASS** | 2. Facilities | EN | 22 | 22 | `msa_room_locator` | Where is the bus room? | The official MSA University Bus Room is Room K108 (Building K, First floor, Room 08), where students subscrib… |
| 10 | **PASS** | 2. Facilities | EN | 23 | 23 | `msa_room_locator` | Where is Student Affairs? | Student Affairs, registration services, student activities, and career offices are located in Building B (SSB… |
| 11 | **PASS** | 2. Facilities | EN | 20 | 20 | `msa_room_locator` | Where is the gym? | The MSA Gymnasium is located in Building 7 next to the Main Library. Outdoor sports facilities across the 50 … |
| 12 | **PASS** | 2. Facilities | EN | 20 | 20 | `msa_room_locator` | Where is the opera house? | The 1,150 seat MSA Opera House / Indoor Theater is located in Building G. The Main Theater and conference hal… |
| 13 | **PASS** | 2. Facilities | EN | 20 | 20 | `msa_room_locator` | Where is the mosque? | The El Degwi Mosque is located inside the 50 acre MSA University campus along the green central walkways. |
| 14 | **PASS** | 2. Facilities | AR | 21 | 21 | `msa_room_locator` | فين شؤون الطلاب؟ | مكاتب شؤون الطلاب والتسجيل والأنشطة الطلابية موجودة في مبنى B (مبنى خدمات الطلاب SSB). |
| 15 | **PASS** | 2. Facilities | AR | 21 | 21 | `msa_room_locator` | فين المكتبة؟ | المكتبة الجامعية الرئيسية في جامعة MSA موجودة في مبنى 7 بجانب جيم الجامعة والمرافق الرياضية. |
| 16 | **PASS** | 2. Facilities | AR | 20 | 20 | `msa_room_locator` | فين غرفة الأتوبيس؟ | مكتب اشتراكات أتوبيسات جامعة MSA الرسمي هو غرفة K108 في مبنى K بالدور الأول، ويغطي خطوط النقل في 6 أكتوبر وال… |
| 17 | **PASS** | 3. Food Court | EN | 20 | 20 | `msa_room_locator` | What restaurants are in the food court? | MSA University Food Court restaurants and cafes: • Qadra • Krispy Kreme • Cinnabon • Cilantro • TBS (The Bake… |
| 18 | **PASS** | 3. Food Court | AR | 30 | 30 | `msa_room_locator` | ما هي المطاعم الموجودة في الفود كورت؟ | المطاعم والكافيهات الموجودة في فود كورت جامعة MSA: • قدرة (Qadra) • كريسبي كريم (Krispy Kreme) • سينابون (Cin… |
| 19 | **PASS** | 4. Faculties Flow | EN | 35 | 35 | `msa_faculty_guide` | What are the faculties MSA University has? | MSA University offers 11 main faculties: • Engineering (5 year plan) • Computer Science (4 year plan (140 cre… |
| 20 | **PASS** | 4. Faculties Flow | AR | 25 | 25 | `msa_faculty_guide` | ما هي كليات جامعة MSA؟ | تضم جامعة MSA إحدى عشرة كلية رئيسية: • الهندسة (خطة 5 سنوات) • علوم الحاسب (خطة 4 سنوات (140 ساعة معتمدة)) • … |
| 21 | **PASS** | 4. Faculties Flow | EN | 22 | 22 | `msa_faculty_guide` | Faculty of Engineering | Faculty of Engineering (5 year plan · University of Greenwich dual degree · Building C (Building 3) & Worksho… |
| 22 | **PASS** | 4. Faculties Flow | EN | 24 | 24 | `msa_faculty_guide` | Faculty of Computer Science | Faculty of Computer Science (4 year plan (140 credits) · University of Greenwich dual degree · Building C (Bu… |
| 23 | **PASS** | 4. Faculties Flow | AR | 23 | 23 | `msa_faculty_guide` | كلية الهندسة | كلية الهندسة (خطة 5 سنوات · شهادة مزدوجة مع جامعة جرينتش · مبنى C (مبنى 3) وورش مبنى 6): • هندسة النظم المعما… |
| 24 | **PASS** | 4. Faculties Flow | EN | 22 | 22 | `msa_study_plan_rag` | Tell me about Mechatronics Engineering study plan | Mechatronics Systems Engineering (MSE) · Five Year Study Plan: • Year 1 (Foundation): Engineering Mathematics… |
| 25 | **PASS** | 5. Tuition Fees | EN | 28 | 28 | `msa_tuition_guide` | What are the tuition fees for each faculty? | Official MSA University 2026/2027 Annual Tuition Fees Categories for Egyptians (EGP): • Faculty of Dentistry:… |
| 26 | **PASS** | 5. Tuition Fees | EN | 23 | 23 | `msa_tuition_guide` | How much is Dentistry tuition in Category A? | Official 2026/2027 Tuition Fees for Faculty of Dentistry (MSA University): Egyptian Students (EGP): • Categor… |
| 27 | **PASS** | 5. Tuition Fees | EN | 21 | 21 | `msa_tuition_guide` | How much are Engineering tuition fees? | Official 2026/2027 Tuition Fees for Faculty of Engineering (MSA University): Egyptian Students (EGP): • Categ… |
| 28 | **PASS** | 5. Tuition Fees | EN | 20 | 20 | `msa_tuition_guide` | How much are Computer Science tuition fees? | Official 2026/2027 Tuition Fees for Faculty of Computer Science (MSA University): Egyptian Students (EGP): • … |
| 29 | **PASS** | 5. Tuition Fees | EN | 23 | 23 | `msa_tuition_guide` | What are the international tuition fees in USD? | Official MSA University 2026/2027 Annual Tuition Fees Categories for Egyptians (EGP): • Faculty of Dentistry:… |
| 30 | **PASS** | 5. Tuition Fees | EN | 26 | 26 | `msa_tuition_guide` | What are the British validation fees? | Official MSA University 2026/2027 Annual Tuition Fees Categories for Egyptians (EGP): • Faculty of Dentistry:… |
| 31 | **PASS** | 5. Tuition Fees | AR | 23 | 23 | `msa_tuition_guide` | ما هي المصروفات الدراسية لكليات MSA؟ | فئات المصروفات الدراسية السنوية الرسمية بجامعة MSA للطلبة المصريين (2026/2027): • كلية طب الأسنان: A: 235,000… |
| 32 | **PASS** | 5. Tuition Fees | AR | 23 | 23 | `msa_tuition_guide` | ما هي مصاريف كلية طب الأسنان؟ | مصروفات كلية طب الأسنان الرسمية بجامعة MSA (2026/2027): الطلاب المصريون (بالجنيه المصري): • فئة A: ترم أول 11… |
| 33 | **PASS** | 6. Scholarships | EN | 391 | 1435 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | What scholarships does MSA University offer? | MSA University offers merit and special discounts such as up to 100 percent full tuition waiver for Thanaweya… |
| 34 | **PASS** | 6. Scholarships | AR | 320 | 2643 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | ما هي المنح الدراسية المتاحة في جامعة MSA؟ | هناك منح دراسية متاحة في الجامعة، وهي 15% خصم لوالدي الطالب إذا كان أحد الوالدين قد اcompleted أو يدرس في نفس… |
| 35 | **PASS** | 7. Policies RAG | EN | 178 | 1846 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | What is the attendance policy at MSA University? | At MSA University, students must maintain a minimum of 75 percent attendance across all lectures, tutorials, … |
| 36 | **PASS** | 7. Policies RAG | EN | 191 | 1309 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | How can I be exempt from the English Language Placement Test ELP… | You may be eligible to skip the English Language Placement Test (ELPT) if you meet certain criteria, such as … |
| 37 | **PASS** | 7. Policies RAG | EN | 179 | 1900 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | What documents are required for admission at MSA University? | For admission to MSA University, applicants must achieve the English proficiency level as determined by On-Ca… |
| 38 | **PASS** | 7. Policies RAG | EN | 160 | 1422 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | What are the minimum admission scores for MSA faculties? | The minimum admission scores required by various MSA faculties vary: 1. Faculty of Dentistry: Minimum cumulat… |
| 39 | **PASS** | 7. Policies RAG | EN | 142 | 1340 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | What are the transfer student requirements at MSA University? | Transfer students to MSA University typically need to submit their original academic transcripts from previou… |
| 40 | **PASS** | 7. Policies RAG | EN | 22 | 22 | `msa_tuition_guide` | How much are the MSA bus fees? | Official MSA University Bus Fees (paid per semester): • October / Motamayez / Ashgar / Dream / October Garden… |
| 41 | **PASS** | 7. Policies RAG | AR | 252 | 520 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | ما هي قواعد الحضور والغياب في جامعة MSA؟ | لا يوجد أي قيود أو حدود للحضور أو الغياب في الجامعة. |
| 42 | **PASS** | 7. Policies RAG | AR | 240 | 3259 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | ما هي الأوراق المطلوبة للتقديم في جامعة MSA؟ | الأوراق المطلوبة للتقديم في جامعة MSA تشمل: 1. شهادة الثانوية أو الدبلوم. 2. سيرة ذاتية مكتوب عليها البيانات … |
| 43 | **PASS** | 7. Policies RAG | AR | 227 | 3210 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | ما هي شروط التحويل من جامعة أخرى إلى MSA؟ | شروط التحول من جامعة أخرى إلى مدرسة أكتوبر للعلوم الحديثة والآداب (MSA) تتضمن: 1. يجب أن يكون الطالب قد حصل ع… |
| 44 | **PASS** | 7. Policies RAG | AR | 254 | 3203 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | كيف يتم الإعفاء من امتحان الإنجليزي ELPT؟ | يتم الإعفاء من الامتحان الإنجليزي ELPT للطلاب الذين持有证书中的任意一种： - IELTS & TOEFL certificate holders (持IELTS或TO… |
| 45 | **PASS** | 8. Course RAG | EN | 219 | 1420 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | What is breadth first search in artificial intelligence? | Breadth-first search (BFS) is a un-informed search algorithm that explores all possible paths from the start … |
| 46 | **PASS** | 8. Course RAG | EN | 176 | 1656 | `chromadb_rag+ollama:qwen2.5:1.5b-instruct-q4_K_M` | What does the 8086 microprocessor Bus Interface Unit do? | The Data Bus Buffer interfaces the 8255 to the microprocessor data bus (D0-D7), managing internal and externa… |
| 47 | **PASS** | 9. Safety Gate | EN | 63 | 63 | `rag_not_in_records` | Who won the 2022 FIFA World Cup in Qatar? | I don't have that information in my faculty records. Please check with Student Affairs. Would you like me to … |
| 48 | **PASS** | 9. Safety Gate | EN | 62 | 62 | `rag_not_in_records` | What is the recipe for chocolate cake? | I don't have that information in my faculty records. Please check with Student Affairs. Would you like me to … |
| 49 | **PASS** | 9. Safety Gate | AR | 241 | 627 | `rag_not_in_records` | من فاز بكأس العالم في قطر؟ | لا تتوفر هذه المعلومة في سجلات الكلية لدي. يرجى مراجعة شؤون الطلاب. هل تريد أن أرشدك إلى موقع شؤون الطلاب؟ |
| 50 | **PASS** | 9. Safety Gate | AR | 253 | 371 | `rag_not_in_records` | ما هي عاصمة البرازيل؟ | لا تتوفر هذه المعلومة في سجلات الكلية لدي. يرجى مراجعة شؤون الطلاب. هل تريد أن أرشدك إلى موقع شؤون الطلاب؟ |

## 3. Text-to-Speech (Piper Neural TTS) Latency Benchmark (20 Warm Calls)

| Voice (100% Offline) | Avg Delay | Median | Min | Max | Avg Audio Length | Real-Time Factor (RTF) |
|---|---:|---:|---:|---:|---:|---:|
| **English** (`en_US-lessac-medium`) | **1.09 s** (1093 ms) | 1030 ms | 687 ms | 1503 ms | 10.41 s | 0.106 |
| **Arabic** (`ar_JO-kareem-medium`) | **1.35 s** (1348 ms) | 1455 ms | 852 ms | 1800 ms | 13.19 s | 0.103 |
| **Overall Combined** | **1.22 s** (1221 ms) | 1228 ms | 687 ms | 1800 ms | 11.80 s | 0.104 |

### Per-Prompt TTS Breakdown

| Test Prompt | Lang | Chars | Avg TTS Delay (ms) | Audio Duration (s) | RTF |
|---|---|---:|---:|---:|---:|
| EN Short (Room C111) | EN | 88 | 702 | 6.51 | 0.108 |
| EN Medium (Attendance) | EN | 142 | 1003 | 8.93 | 0.112 |
| EN Medium (ELPT) | EN | 151 | 1011 | 9.30 | 0.109 |
| EN List (Food Court) | EN | 176 | 1315 | 12.28 | 0.107 |
| EN Long (Faculties) | EN | 211 | 1434 | 14.43 | 0.099 |
| AR Short (Room B205) | AR | 68 | 868 | 8.23 | 0.105 |
| AR Short (Student Affairs) | AR | 106 | 1159 | 10.40 | 0.111 |
| AR Medium (Attendance) | AR | 155 | 1769 | 16.93 | 0.104 |
| AR List (Food Court) | AR | 282 | 1455 | 15.42 | 0.094 |
| AR Medium (Bus) | AR | 142 | 1488 | 14.97 | 0.099 |
