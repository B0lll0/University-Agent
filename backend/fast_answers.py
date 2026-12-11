"""Prepared (instant) bilingual answers for the most common MSA questions.

Every answer below is condensed from the files in data/msa_knowledge — no new
facts. A match skips the LLM entirely, so the kiosk can start speaking in well
under 2 seconds.

Matching = key-word rules (all groups of one rule must match, Arabic is
normalised first) + an optional meaning check with the nomic query vector that
retrieval already computed (English questions only, because nomic is weak in
Arabic). Anything unusual or ambiguous falls through to RAG + LLM.
"""

from __future__ import annotations

import math
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence

# ---------------------------------------------------------------- normalising
_TASHKEEL = re.compile(r"[ً-ْـ]")


def norm(text: str) -> str:
    t = _TASHKEEL.sub("", (text or "").lower())
    t = re.sub("[أإآ]", "ا", t)
    return t.replace("ة", "ه").replace("ى", "ي")


def _rx(pattern: str) -> "re.Pattern[str]":
    return re.compile(pattern, re.IGNORECASE)


# Questions about another university, or very long/compound questions, go to RAG.
_OTHER_UNI = _rx(
    r"\b(cairo university|ain shams|auc|guc|american university|german university|british university in egypt|bue|"
    r"nile university|helwan university|alexandria university|misr university|must)\b|"
    r"جامعه القاهره|عين شمس|الجامعه الامريكيه|الجامعه الالمانيه|الجامعه البريطانيه|جامعه حلوان|جامعه النيل"
)
_COURSE_CODE = _rx(r"\b[a-z]{2,4}\s?\d{3}\b")
_MAX_WORDS = 28

# ----------------------------------------------------------- shared patterns
EXAM = r"\b(exams?|midterms?|mid-terms?|finals?|quiz(zes)?)\b|امتحان|امتحانات|ميدتيرم|ميد ?ترم|فاينل|النهائي"
LATE = r"\b(late|arriv\w*|enter|entry|let in|allowed in|come in)\b|تاخير|متاخر|اتاخر|اتاخرت|دخول|ادخل"
CLASS = r"\b(lectures?|class(es)?|sections?|tutorials?|labs?)\b|محاضره|محاضرات|سكشن|سكاشن|معمل"

# -------------------------------------------------------------- the answers
# rules: list of rules; a rule is a list of regex groups that must ALL match.
ENTRIES: List[Dict[str, Any]] = [
    {
        "id": "exam_late",
        "rules": [[EXAM, LATE]],
        "examples": [
            "How late can I arrive to my midterm exam?",
            "Can I enter the final exam if I am late?",
        ],
        "en": "For a 1.5-hour midterm you may enter only in the first 15 minutes, and for a 3-hour final in the first 30 minutes. "
        "Bring your MSA student ID card to every exam.",
        "ar": "يُسمح بالتأخير بحد أقصى 15 دقيقة في امتحان الميدتيرم و30 دقيقة في الامتحان النهائي، "
        "ويجب إحضار كارنيه الجامعة في كل امتحان.",
        "source": "MSA_Academic_Rules_and_Admission_EN.md",
    },
    {
        "id": "attendance",
        "rules": [
            [r"\b(attendance|absences?|absent|attend|skip(ping)?|miss(ed|ing)?)\b|غياب|الغياب|غبت|اغيب|حضور|الحضور|حرمان|محروم"],
            [LATE, CLASS],
        ],
        "exclude": EXAM + r"|\b(event|party|graduation|ceremony)\b|حفل",
        "examples": [
            "What is the attendance rule at MSA?",
            "How many lectures can I miss?",
            "What happens if I am late to a lecture?",
        ],
        "en": "You must attend at least 75% of the lectures, tutorials and labs of each module. "
        "Below 75%, even with medical or emergency absences, you are barred from the final exam and fail the module. "
        "You can enter a class only in its first 5 minutes; after that you are marked absent.",
        "ar": "يجب حضور 75% على الأقل من المحاضرات والسكاشن والمعامل في كل مادة، "
        "وإذا تجاوز الغياب 25% يُحرم الطالب من دخول الامتحان النهائي ويرسب في المادة. "
        "ويُسمح بدخول المحاضرة خلال أول 5 دقائق فقط، وبعدها يُسجل الطالب غائباً.",
        "source": "MSA_Academic_Rules_and_Admission_EN.md",
    },
    {
        "id": "plagiarism",
        "rules": [[r"\b(plagiari\w*|cheat\w*|academic (misconduct|integrity|dishonesty))\b|انتحال|الغش|غش|اغش"]],
        "examples": ["What are the plagiarism rules?", "What happens if I cheat in an exam?"],
        "en": "MSA treats plagiarism strictly: quoting or paraphrasing without citation, using unacknowledged data, "
        "or copying another student's assignment, code or exam answers all count. "
        "A suspected case goes to a formal faculty investigation committee.",
        "ar": "تطبق جامعة MSA لوائح صارمة ضد الانتحال العلمي والغش، مثل النقل أو إعادة الصياغة بدون ذكر المصدر، "
        "أو نسخ واجبات أو أكواد أو إجابات امتحان طالب آخر. وأي حالة مشتبه بها تُحال إلى لجنة تحقيق رسمية بالكلية.",
        "source": "MSA_Academic_Rules_and_Admission_EN.md",
    },
    {
        "id": "gpa_probation",
        "rules": [[r"\b(c?gpa|cpa|probation|grading (scale|system)|grade scale|good standing)\b|معدل|المعدل|انذار|بروبيشن"]],
        "exclude": r"\b(scholarship|discount)\b|منحه|منح|خصم|تنسيق|قبول",
        "examples": [
            "What GPA do I need to graduate?",
            "What is academic probation?",
            "What happens if my GPA is below 2?",
        ],
        "en": "MSA uses a 4.0 grading scale. You need a cumulative GPA of at least 2.0 to stay in good standing and to graduate; "
        "below 2.0 you go on academic probation with a reduced course load until it is back to 2.0. "
        "If you repeat a module, only your highest grade counts.",
        "ar": "تستخدم الجامعة معدلاً تراكمياً من 4.0، والحد الأدنى للاستمرار بدون إنذار وللتخرج هو 2.0. "
        "إذا قل المعدل عن 2.0 يدخل الطالب في الإنذار الأكاديمي بعبء دراسي مخفض حتى يعود إلى 2.0، "
        "وعند إعادة مادة يُحتسب أعلى تقدير فقط.",
        "source": "MSA_Academic_Rules_and_Admission_EN.md",
    },
    {
        "id": "credit_hours",
        "rules": [
            [r"\bcredit(s| hours?)\b|ساعات معتمده|ساعه معتمده|الساعات المعتمده|كام ساعه"],
            [r"\bsummer (semester|term|courses?|registration)\b|الترم الصيفي|الفصل الصيفي|الصيفي", r"\b(register|take|max\w*|how many)\b|اسجل|كام|اقصي|عدد"],
        ],
        "exclude": r"\b(abroad|uk|britain|england|travel)\b|بريطانيا|سفر",
        "examples": [
            "How many credit hours do I need to graduate?",
            "How many credit hours can I take in summer?",
        ],
        "en": "Bachelor programmes usually need at least 140 credit hours over four years, or 8 semesters, depending on the faculty. "
        "In the summer semester you can register a maximum of 7 credit hours.",
        "ar": "تحتاج برامج البكالوريوس عادةً إلى 140 ساعة معتمدة على الأقل خلال 4 سنوات حسب الكلية، "
        "والحد الأقصى للتسجيل في الفصل الصيفي هو 7 ساعات معتمدة.",
        "source": "MSA_Academic_Rules_and_Admission_EN.md",
    },
    {
        "id": "elpt",
        "rules": [[r"\b(elpt|placement test|english (test|exam)|ielts|toefl)\b|تحديد مستوي|اختبار (اللغه|الانجليزي)|امتحان (اللغه|الانجليزي)|ايلتس|توفل"]],
        "examples": ["What is the ELPT?", "Do I need to take an English test?", "Does IELTS exempt me from the placement test?"],
        "en": "All new applicants take the English Language Placement Test, the ELPT, unless exempt with a valid IELTS, TOEFL, "
        "IGCSE English grade B or 6+, IB, Canadian diploma, or qualifying SAT, ACT or EST scores. "
        "The online ELPT can be taken only once; a retake must be done on campus.",
        "ar": "يؤدي كل الطلاب الجدد اختبار تحديد مستوى اللغة الإنجليزية ELPT، ما لم يكونوا معفيين بشهادة IELTS أو TOEFL أو ما يعادلها. "
        "ويمكن أداء الاختبار أونلاين مرة واحدة فقط، وأي إعادة تكون داخل الحرم الجامعي.",
        "source": "MSA_Academic_Rules_and_Admission_EN.md",
    },
    {
        "id": "registration",
        "rules": [[r"\b(register|registration|enrol\w*)\b|تسجيل|اسجل|سجل", r"\b(courses?|modules?|subjects?|classes)\b|المواد|مواد|ماده"]],
        "exclude": r"\bsummer\b|صيفي",
        "examples": ["How do I register my courses?", "What do I need before course registration?"],
        "en": "Before registering courses in the advising period, register your bank tuition payment receipt with the MSA Accounting Department. "
        "New students must also take the English placement test, the ELPT, unless they are exempt.",
        "ar": "قبل تسجيل المواد في فترة الإرشاد الأكاديمي يجب تسجيل إيصال سداد المصروفات البنكي بإدارة الحسابات، "
        "ويؤدي الطلاب الجدد اختبار تحديد مستوى الإنجليزية ELPT ما لم يكونوا معفيين.",
        "source": "MSA_Academic_Rules_and_Admission_EN.md",
    },
    {
        "id": "certificates",
        "rules": [[r"\b(igcse|american diploma|thanaweya|thanawya|sat|est|act|high school certificate)\b|الدبلومه الامريكيه|الثانويه العامه|ثانويه عامه|شهاده الثانويه"]],
        "exclude": r"\b(minimum|percentage|score needed|lowest)\b|تنسيق|الحد الادني|نسبه",
        "examples": ["What are the IGCSE requirements?", "What do American Diploma students need?"],
        "en": "Thanaweya Amma students bring the original stamped certificate in the right section: Math for Engineering, Science for Pharmacy, Dentistry and Physical Therapy. "
        "IGCSE needs 8 authenticated subjects, minimum C at OL or D at AL, plus proof of 12 school years. "
        "American Diploma needs an authenticated transcript of 8 to 9 subjects and SAT 1 or EST 1 of at least 800.",
        "ar": "طلاب الثانوية العامة يقدمون أصل الشهادة المختومة بالشعبة المطلوبة: علمي رياضة للهندسة، وعلمي علوم للصيدلة والأسنان والعلاج الطبيعي. "
        "شهادة IGCSE تحتاج 8 مواد موثقة بحد أدنى C للـ OL و D للـ AL مع إثبات 12 سنة دراسة. "
        "والدبلومة الأمريكية تحتاج شهادة موثقة من 8 إلى 9 مواد وحد أدنى 800 في SAT 1 أو EST 1.",
        "source": "MSA_Academic_Rules_and_Admission_EN.md",
    },
    {
        "id": "admission_office",
        "rules": [
            [r"\b(where|which (office|building|place)|submit|hand (them |it )?(in|over)|deliver|drop (them |it )?off|take (them|it))\b|"
             r"فين|اين|وين|مكان|اسلم|تسليم|يتسلم|اودي|اوديها|اقدمها|اقدم فين",
             r"\b(documents?|papers?|paperwork|files?|admissions?|application|apply)\b|اوراق|الورق|ورق|مستندات|الملف|القبول|التقديم|اقدم"],
            [r"\badmissions? office\b|مكتب القبول|شئون القبول|شؤون القبول"],
        ],
        "exclude": r"\b(scholarship|discount|transfer|uk summer|abroad|bus|fees?)\b|منحه|منح|خصم|تحويل|اتوبيس|مصاريف",
        "examples": [
            "Where do I submit my admission papers?",
            "Where is the admission office?",
            "Where do I hand in my documents?",
            "Where do I apply with these papers?",
        ],
        "en": "First apply online on the MSA Admissions portal; the payment, English placement test and interview steps then come to you by email. "
        "After you receive the conditional offer letter, hand in all your original documents at the MSA Admission Office, "
        "on the Faculties of Arts and Humanities side of the main building, the same side as wings A and B. "
        "Scan the code to open the Admission Office location on your phone. For questions, email admission@msa.edu.eg.",
        "ar": "أولاً قدّم أونلاين على بوابة القبول في جامعة MSA، وبعدها هتوصلك خطوات الدفع واختبار الإنجليزي والمقابلة على الإيميل. "
        "بعد ما يوصلك خطاب القبول المبدئي، سلّم كل الأوراق الأصلية في مكتب القبول بجامعة MSA، "
        "في جهة كليات الآداب والعلوم الإنسانية في المبنى الرئيسي، نفس جهة جناحي A وB. "
        "امسح الكود عشان تفتح مكان مكتب القبول على موبايلك. وللاستفسار ابعت إيميل على admission@msa.edu.eg.",
        "source": "MSA_Admission_Guide_Official.md",
        "map": "arts",
    },
    {
        "id": "admission_docs",
        "rules": [
            [r"\b(documents?|papers?|paperwork|requirements?|required|need|bring)\b|اوراق|الورق|ورق|مستندات|مطلوب|محتاج", r"\b(apply|applying|application|admission|enrol\w*|join)\b|تقديم|التقديم|اقدم|القبول|التحاق"],
            [r"\bhow (do|can) i (apply|join)\b|ازاي اقدم|كيف اقدم|طريقه التقديم"],
        ],
        "exclude": r"\b(scholarship|discount|transfer|uk summer|abroad)\b|منحه|منح|خصم|تحويل",
        "examples": ["What documents do I need to apply?", "How do I apply to MSA?", "What are the admission requirements?"],
        "en": "To apply, bring 5 recent passport photos, 2 original computerised birth certificates, copies of your and your parent's national ID, "
        "a passport copy if you have one, and for Egyptian male students military Form 2 Gond plus Form 6 or 7 Gond. "
        "You also need your original school certificate and the English placement test, the ELPT. "
        "Apply online first, then hand in the originals at the Admission Office on the Arts and Humanities side of the main building.",
        "ar": "الأوراق المطلوبة للتقديم: 5 صور شخصية حديثة، أصل شهادة الميلاد المميكنة نسختان، صورة بطاقة الطالب وولي الأمر، "
        "صورة جواز السفر إن وجد، وللطلاب الذكور المصريين نموذج 2 جند ونموذج 6 أو 7 جند. "
        "بالإضافة إلى أصل شهادة الثانوية واختبار اللغة الإنجليزية ELPT. "
        "قدّم أونلاين الأول، وبعدها سلّم الأوراق الأصلية في مكتب القبول في جهة الآداب والعلوم الإنسانية بالمبنى الرئيسي.",
        "source": "MSA_Academic_Rules_and_Admission_EN.md",
    },
    {
        "id": "min_scores",
        "rules": [
            [r"\b(minimum|lowest|required|need)\b.*\b(score|percentage|grade|mark|total)s?\b|\b(admission|acceptance) (score|percentage|grade)s?\b|\btanseeq\b|تنسيق|الحد الادني|اقل مجموع|مجموع|نسبه القبول"],
        ],
        "exclude": r"\b(gpa|cgpa|graduate|probation|pass|module|course|subject|exam|midterm|final)\b|معدل|تخرج|انذار|انجح|ماده|امتحان",
        "examples": ["What is the minimum score for engineering?", "What percentage do I need for dentistry?"],
        "builder": "min_scores",
        "source": "MSA_University_Guide_AR.md",
    },
    {
        "id": "greenwich",
        "rules": [[r"\bgreenwich\b|جرينتش|جرينيتش"]],
        "exclude": r"\bbedford\w*\b|بيدفورد",
        "examples": ["Which faculties are with the University of Greenwich?"],
        "en": "Six faculties are partnered with the University of Greenwich: Engineering, Pharmacy, Computer Science, "
        "Biotechnology, Management Sciences, and Nutrition and Food Technology.",
        "ar": "الكليات الشريكة مع جامعة جرينتش ست كليات: الهندسة، الصيدلة، علوم الحاسب، التكنولوجيا الحيوية، العلوم الإدارية، والتغذية وتكنولوجيا الغذاء.",
        "source": "MSA_Overview_and_Faculties_EN.md",
    },
    {
        "id": "bedfordshire",
        "rules": [[r"\bbedford\w*\b|بيدفورد\w*"]],
        "exclude": r"\bgreenwich\b|جرينتش",
        "examples": ["Which faculties are with the University of Bedfordshire?"],
        "en": "Four faculties are partnered with the University of Bedfordshire: Mass Communication, Languages, Arts and Design, and Physical Therapy. "
        "Dentistry runs under the Egyptian accreditation system.",
        "ar": "الكليات الشريكة مع جامعة بيدفوردشير أربع كليات: الإعلام، اللغات، الفنون والتصميم، والعلاج الطبيعي. "
        "أما كلية طب الأسنان فتعمل بالاعتماد المصري.",
        "source": "MSA_Overview_and_Faculties_EN.md",
    },
    {
        "id": "dual_degree",
        "rules": [[r"\b(dual|double|two|british|uk|english) (degrees?|certificates?)\b|\b(equivalen\w*|accredit\w*|recogni[sz]\w*)\b|شهاده مزدوجه|شهادتين|الشهاده البريطانيه|شهاده بريطانيه|معادله|معتمد|اعتماد"]],
        "exclude": r"\b(syndicate|union|credit)\b|نقابه|\bfees?\b|رسوم|مصاريف|ساعات|ساعه",
        "examples": ["How does the British dual degree work?", "Is the MSA degree accredited?", "Do I need equivalency in the UK?"],
        "en": "MSA graduates get two accredited bachelor degrees: an Egyptian one approved by the Supreme Council of Universities, "
        "and a British one validated by the University of Greenwich or the University of Bedfordshire. "
        "That lets you do postgraduate study in the UK without degree equivalency.",
        "ar": "يحصل خريج MSA على شهادتي بكالوريوس معتمدتين: شهادة مصرية معتمدة من المجلس الأعلى للجامعات، "
        "وشهادة بريطانية من جامعة جرينتش أو جامعة بيدفوردشير، مما يتيح الدراسات العليا في بريطانيا بدون إجراءات المعادلة.",
        "source": "MSA_Top_5_Internet_FAQs.md",
    },
    {
        "id": "syndicate",
        "rules": [[r"\b(syndicates?|professional unions?)\b|نقابه|نقابات|النقابه"]],
        "examples": ["Can MSA graduates join the engineers syndicate?"],
        "en": "Yes. All MSA degrees are accredited by the Egyptian Ministry of Higher Education and the Supreme Council of Universities, "
        "so graduates can join their professional syndicates, such as Engineers, Pharmacists, Dentists, Physical Therapy, Journalists and Artists.",
        "ar": "نعم. جميع شهادات MSA معتمدة من وزارة التعليم العالي والمجلس الأعلى للجامعات، "
        "لذلك يحق للخريجين الانضمام لنقاباتهم المهنية مثل نقابة المهندسين والصيادلة وأطباء الأسنان والعلاج الطبيعي والصحفيين والتشكيليين.",
        "source": "MSA_Top_5_Internet_FAQs.md",
    },
    {
        "id": "scholarships",
        "rules": [[r"\b(scholarships?|discounts?|waivers?|financial aid|grants?)\b|منحه|منح|خصم|خصومات|تخفيض"]],
        "examples": ["What scholarships does MSA offer?", "What scholarships are available?", "Are there any tuition discounts?", "How can I get a discount on my fees?"],
        "en": "MSA offers up to 100% for national top Thanaweya Amma students, 10 to 20% for academic excellence, "
        "about 5% for applying early or paying the full year upfront, 15% if a parent graduated from the same faculty, "
        "20% for partner sports club members, and 10 to 75% sports scholarships for national team athletes.",
        "ar": "توفر جامعة MSA منحة تصل إلى 100% لأوائل الثانوية العامة على مستوى الجمهورية، وخصم تفوق أكاديمي بين 10% و20%، "
        "وخصم حوالي 5% للتقديم المبكر أو السداد السنوي الكامل، وخصم 15% لأبناء خريجي نفس الكلية، "
        "وخصم 20% لأعضاء الأندية المتعاقدة، ومنح رياضية من 10% حتى 75% لأبطال المنتخبات الوطنية.",
        "source": "MSA_Top_5_Internet_FAQs.md",
    },
    {
        "id": "fees_payment",
        "rules": [
            [r"\b(how|where|when)\b.*\bpay\b|\b(payment|paying|currency|dollars?|validation fees?|annual increase|increase)\b|ادفع|الدفع|سداد|اسدد|بالدولار|الزياده|زياده|رسوم الاعتماد",
             r"\b(fees?|tuition|pay|payment|paying|validation|increase)\b|مصاريف|المصروفات|مصروفات|رسوم|ادفع|سداد|زياده"],
        ],
        "exclude": r"\bbus\b|اتوبيس|باص|مواصلات",
        "examples": ["How do I pay the tuition fees?", "Do the fees increase every year?", "What is the British validation fee?"],
        "en": "Egyptian students pay tuition in Egyptian pounds on campus; international students pay in US dollars at the National Bank of Egypt branch on campus. "
        "A British validation fee is paid in the first semester of each year, and fees usually rise 10 to 15% a year.",
        "ar": "يسدد الطلاب المصريون المصروفات بالجنيه المصري داخل الحرم الجامعي، والطلاب غير المصريين بالدولار عبر فرع البنك الأهلي بالحرم الجامعي. "
        "وتُدفع رسوم الاعتماد البريطاني في الفصل الأول من كل عام، وتزيد المصروفات سنوياً عادةً بين 10% و15%.",
        "source": "MSA_Top_5_Internet_FAQs.md",
    },
    {
        "id": "uk_summer",
        "rules": [[r"\b(summer abroad|study abroad|uk summer|summer (programme|program|in the uk|in england|in britain)|travel to (the uk|england|britain))\b|الصيفي (في|ب)بريطانيا|السفر (الي|ل)بريطانيا|برنامج صيفي|سفر بريطانيا|ادرس في بريطانيا"]],
        "examples": ["Can I join the UK summer abroad programme?", "Can I study in the UK during the summer?"],
        "en": "Yes. For over 22 years MSA has run the UK Summer Abroad Programme with Greenwich and Bedfordshire. "
        "Students are selected by CGPA and interview to study streams like AI, Data Science, Digital Twins, Business Analytics and Creative Media in the UK.",
        "ar": "نعم. تنظم جامعة MSA منذ أكثر من 22 عاماً برنامج الدراسة الصيفي في بريطانيا مع جامعتي جرينتش وبيدفوردشير، "
        "ويُختار الطلاب حسب المعدل التراكمي والمقابلة لدراسة مسارات مثل الذكاء الاصطناعي وعلوم البيانات والإعلام.",
        "source": "MSA_Top_5_Internet_FAQs.md",
    },
    {
        "id": "transfer",
        "rules": [[r"\btransfer(ring)?\b|تحويل|احول|اتحول|التحويل"]],
        "exclude": r"\b(bank transfer|money|wire)\b|فلوس|بنكي",
        "examples": ["Can I transfer to MSA from another university?"],
        "en": "Yes. MSA accepts transfer students from accredited universities, following Supreme Council of Universities rules "
        "and a review of which of your credit hours can be counted.",
        "ar": "نعم. تقبل الجامعة التحويل من الجامعات المعتمدة وفق ضوابط المجلس الأعلى للجامعات ومقاصة الساعات المعتمدة.",
        "source": "MSA_Top_5_Internet_FAQs.md",
    },
    {
        "id": "contact",
        "rules": [[r"\b(hotline|phone( number)?|telephone|contact|e-?mail|website|call (msa|the university))\b|الخط الساخن|خط ساخن|رقم (تليفون|الجامعه|التليفون|الهاتف)|تليفون|التواصل|اتواصل|ايميل|البريد الالكتروني|الموقع الالكتروني|ويب ?سايت"]],
        "exclude": r"\b(bus|professor|doctor|instructor|lecturer|ta|dean)\b|اتوبيس|باص|دكتور|معيد|عميد",
        "examples": ["What is the MSA hotline?", "How can I contact the university?"],
        "en": "The MSA hotline is 16672, or 002 0216672 from abroad. The email is info@msa.edu.eg and the website is msa.edu.eg.",
        "ar": "الخط الساخن لجامعة MSA هو 16672، والبريد الإلكتروني info@msa.edu.eg، والموقع الرسمي msa.edu.eg.",
        "source": "MSA_Overview_and_Faculties_EN.md",
    },
    {
        "id": "bus_prices",
        # Arabic spellings include Whisper's usual slips ("الأتوابيس بكان", "الأتوابي سبكا").
        "rules": [[r"\b(bus(es)?|transport(ation)?|shuttle)\b|اتوا?بي|باص|مواصلات",
                   r"\b(price|prices|cost|how much|fees?|subscri\w*|pay|book)\b|سعر|اسعار|كام|بكا(?!لوريوس)|تكلفه|مصاريف|اشتراك|اشترك|احجز|ادفع"]],
        "examples": [
            "How much is the bus to Maadi?",
            "How do I subscribe to the university bus?",
            "How much is the university bus?",
            "What are the bus fees?",
            "What is the bus subscription price?",
        ],
        "builder": "bus",
        "source": "MSA_University_Guide_AR.md",
    },
    {
        "id": "food_court",
        "rules": [[r"\b(food ?court|restaurants?|cafes?|caf[eé]s|coffee|eat|food|lunch)\b|فود ?كورت|مطاعم|مطعم|كافيه|كافيهات|اكل|اكل فين|غدا"]],
        "exclude": r"\b(nutrition|food technology)\b|تغذيه|تكنولوجيا الغذاء",
        "examples": ["What restaurants are in the food court?", "Where can I eat on campus?"],
        "en": "The food court has Qadra, Krispy Kreme, Cinnabon, Cilantro, TBS The Bakery Shop, Batates and Zalabya, Abu Auf, Costa Coffee and Papa John's.",
        "ar": "في فود كورت الجامعة: قدرة، كريسبي كريم، سينابون، سيلانترو، تي بي إس، بطاطس وزلابيا، أبو عوف، كوستا كوفي، وبابا جونز.",
        "source": "MSA_Food_Court_and_Dining.md",
    },
    {
        "id": "buildings_directory",
        "rules": [[r"\b(buildings? (directory|list|guide)|campus (directory|buildings)|all (the )?buildings|list of (the )?buildings|what buildings)\b|"
                   r"دليل (مباني|المباني)|كل المباني|مباني الجامعه|مباني جامعه|ايه المباني"]],
        "examples": ["What buildings are on the MSA campus?", "Give me the campus buildings directory.", "List all the buildings at MSA."],
        "en": "The main building has the Science and Technology side, wings C, D and E, for Dentistry, Pharmacy, Engineering, Biotechnology and Computer Science, "
        "and the Arts and Humanities side, wings A and B, for Languages, Mass Communication and Management Sciences. "
        "Student Affairs and the cinema are in the SSB, Building 2, a separate building, not wing B; the library and gym in Building 7, the 1,150-seat Opera House in Building G, and the Bus Room is K108.",
        "ar": "المبنى الرئيسي فيه جهة كليات العلوم والتكنولوجيا، أجنحة C وD وE، للأسنان والصيدلة والهندسة والتكنولوجيا الحيوية وعلوم الحاسب، "
        "وجهة كليات الآداب والعلوم الإنسانية، جناحي A وB، للغات والإعلام والعلوم الإدارية. "
        "شؤون الطلاب والسينما في مبنى خدمات الطلاب SSB، مبنى 2، وهو مبنى مستقل وليس جناح B. والمكتبة والجيم في مبنى 7، ودار الأوبرا بسعة 1150 مقعداً في مبنى G، ومكتب الأتوبيسات في غرفة K108.",
        "source": "MSA_Rooms_and_Locations_Guide.md",
    },
    {
        "id": "architecture_program",
        "rules": [
            [r"\b(architectur\w*|ase)\b|عماره|العماره|معماري|معماريه",
             r"\b(faculty|college|department|major|program\w*|study|studying|about|info\w*|details|does|have|is there|offer\w*|tell)\b|كليه|قسم|تخصص|دراسه|يدرس|بتدرس|معلومات|تفاصيل|كلمني|ايه هي|ما هي|هل في|هل يوجد|عندكم|موجود"],
            [r"^\s*(كليه\s*)?(ال)?(هندسه\s*)?(ال)?(عماره|معماريه)\s*[؟?]?\s*$"],
        ],
        "exclude": r"\b(where|location|building|room|floor|gate|map|directions|fee|fees|tuition|cost|price|how much|minimum|score|percentage|study plan|subjects|courses|curriculum|modules|syllabus|campus layout|architectural design of|50 acre)\b|"
                   r"فين|اين|وين|مكان|موقع|مبني|قاعه|غرفه|بوابه|مصاريف|مصروفات|رسوم|سعر|بكام|كام|تنسيق|الحد الادني|اقل مجموع|خطه|مواد|مقررات|المنهج|تصميمات|مساحه الحرم",
        "examples": [
            "Tell me about the Architecture department at MSA.",
            "Does MSA have a Faculty of Architecture?",
            "What does the Architecture Department at MSA University study?",
            "كلمني عن كلية العمارة",
            "هل في كلية عمارة في MSA؟",
        ],
        "en": "MSA does not have a standalone Faculty of Architecture; Architecture is offered as Architectural Systems Engineering (ASE) inside the Faculty of Engineering (5-year dual degree with the University of Greenwich, on the Science and Technology side in wings C, D and E, with workshops in Building 6 and the MSA Center of Earth). "
        "It covers architectural design studios, urban planning, landscape, environmental control, CAD/BIM and construction management. "
        "For Interior Architecture, the Faculty of Arts and Design offers a 4-year Interior Design programme with the University of Bedfordshire.",
        "ar": "لا توجد كلية عمارة مستقلة في جامعة MSA، لكن العمارة تُدرس كقسم هندسة النظم المعمارية (ASE) داخل كلية الهندسة بنظام 5 سنوات وشهادة مزدوجة مع جامعة جرينتش، في جهة كليات العلوم والتكنولوجيا (أجنحة C وD وE) مع ورش مبنى 6 ومركز الأرض المستدام. "
        "يدرس القسم التصميم المعماري، التخطيط العمراني، تنسيق المواقع، أنظمة التحكم البيئي، الـ CAD وBIM وإدارة المشروعات. "
        "كما تقدم كلية الفنون والتصميم تخصص التصميم الداخلي (العمارة الداخلية) بنظام 4 سنوات بالشراكة مع جامعة بيدفوردشير.",
        "source": "MSA_University_Guide_AR.md",
    },
    {
        "id": "student_activities",
        "rules": [
            [r"\b(clubs?|student activities|campus activities|extracurricular\w*|societies)\b|انشطه طلابيه|الانشطه الطلابيه|انشطه الجامعه|الانشطه في الجامعه|نشاط طلابي|نوادي|انديه طلابيه"],
        ],
        "exclude": r"\b(scholarship|discount|fee|fees)\b|منحه|منح|خصم|مصاريف",
        "examples": [
            "What clubs and student activities are there?",
            "ايه الانشطة الطلابية في الجامعة؟",
        ],
        "en": "Student activities, seminars, career events like Build Your Future, the Meeting Hall and the renovated Cinema Halls are centred in the Student Services Building (SSB, Building 2, a separate building from the main building). "
        "For sports, the campus has the MSA Gym in Building 7 plus outdoor football, basketball, volleyball and padel courts.",
        "ar": "تتركز الأنشطة الطلابية والندوات وفعاليات التوظيف مثل Build Your Future وقاعة الاجتماعات وقاعتي السينما في مبنى خدمات الطلاب SSB (مبنى 2، وهو مبنى مستقل عن المبنى الرئيسي). "
        "كما يضم الحرم الجامعي جيم الجامعة في مبنى 7 وملاعب كرة قدم وسلة وطائرة وبادل.",
        "source": "MSA_Campus_Buildings_and_Architecture_EN.md",
    },
    {
        "id": "about_msa",
        "rules": [[r"^\s*(what is|what's|tell me about|who is)\s+(the\s+)?msa( university)?\s*\??\s*$|^\s*(ايه هي|ما هي|عرفني ب|احكيلي عن)\s*(جامعه\s*)?msa\s*[؟?]?\s*$"]],
        "examples": ["What is MSA University?", "What is MSA?", "Tell me about MSA University."],
        "en": "MSA, the October University for Modern Sciences and Arts, is a private university in 6th of October City, Giza. "
        "Its graduates earn an Egyptian degree and a British degree from the University of Greenwich or the University of Bedfordshire.",
        "ar": "جامعة MSA هي جامعة أكتوبر للعلوم الحديثة والآداب، جامعة خاصة في مدينة السادس من أكتوبر بالجيزة، "
        "ويحصل خريجوها على شهادة مصرية وشهادة بريطانية من جامعة جرينتش أو جامعة بيدفوردشير.",
        "source": "MSA_Overview_and_Faculties_EN.md",
    },
]

# Answered before the fees / faculty guides in query_local_rag (they would grab these by key word).
BEFORE_GUIDES = {
    "scholarships", "fees_payment", "uk_summer", "transfer", "dual_degree",
    "syndicate", "greenwich", "bedfordshire", "min_scores", "architecture_program",
}

for _e in ENTRIES:
    _e["_rules"] = [[_rx(g) for g in rule] for rule in _e["rules"]]
    _e["_exclude"] = _rx(_e["exclude"]) if _e.get("exclude") else None

# ------------------------------------------------------- answers with a lookup
# (faculty regex, en name, ar name, Egyptian/Azhar %, Arab/foreign %) — MSA_University_Guide_AR.md
_MIN_SCORES = [
    (r"dent\w*|اسنان", "Dentistry", "طب الأسنان", 77, 82),
    (r"physical therapy|physiotherapy|\bpt\b|علاج طبيعي|العلاج الطبيعي", "Physical Therapy", "العلاج الطبيعي", 75, 78),
    (r"pharma\w*|صيدله", "Pharmacy", "الصيدلة", 71, 73),
    (r"engineer\w*|architectur\w*|هندسه|عماره|معمار\w*", "Engineering", "الهندسة", 68, 70),
    (r"computer science|\bcs\b|computer|حاسب|حاسبات", "Computer Science", "علوم الحاسب", 60, 65),
    (r"biotech\w*|nutrition|arts?|design|management|business|mass comm\w*|media|languages?|"
     r"تكنولوجيا حيويه|تغذيه|فنون|تصميم|اداره|اعلام|لغات", "this faculty", "هذه الكلية", 55, 58),
]

_BUS = [
    (r"madinaty|مدينتي", "Madinaty", "مدينتي", "25,000"),
    (r"rehab|رحاب", "Al Rehab", "الرحاب", "23,000"),
    (r"new cairo|helwan|15 may|gesr|القاهره الجديده|التجمع|حلوان|15 مايو|جسر السويس", "New Cairo, Gesr El Suez or Helwan", "القاهرة الجديدة وجسر السويس وحلوان", "18,000"),
    (r"maadi|mokattam|nasr city|heliopolis|masr el gedida|shubra|معادي|مقطم|مدينه نصر|مصر الجديده|هليوبوليس|شبرا", "Maadi, Mokattam, Nasr City, Heliopolis or Shubra", "المعادي والمقطم ومدينة نصر ومصر الجديدة وشبرا", "17,000"),
    (r"sayeda|manial|السيده|منيل", "Sayeda Zeinab or Manial", "السيدة زينب والمنيل", "15,000"),
    (r"haram|faisal|maryoutia|mohandessin|bahr|الهرم|فيصل|مريوطيه|مهندسين", "Haram, Faisal, Maryoutia or Mohandessin", "الهرم وفيصل والمريوطية والمهندسين", "14,000"),
    (r"hadayek|zayed|beverly|october|motamayez|ashgar|dream|khamayel|palm hills|new giza|حدائق|زايد|بيفرلي|اكتوبر|المتميز|اشجار|دريم|الخمايل|بالم هيلز|نيو جيزه",
     "6th of October, Sheikh Zayed, Hadayek El Ahram or the nearby compounds", "6 أكتوبر والشيخ زايد وحدائق الأهرام والكمبوندات المجاورة", "12,000"),
]
_BUS_HOW_EN = "To subscribe, email Bus-payment@msa.edu.eg with your name, student ID and area, or go to the Bus Room K108."
_BUS_HOW_AR = "للاشتراك أرسل إيميل إلى Bus-payment@msa.edu.eg بالاسم ورقم الطالب والمنطقة، أو توجه لمكتب الأتوبيسات في غرفة K108."


def _build_min_scores(q: str, is_ar: bool) -> str:
    hits = [row for row in _MIN_SCORES if re.search(row[0], q)]
    if len(hits) == 1 or (hits and hits[0][1] != "this faculty"):
        _, en, ar, eg, foreign = hits[0]
        if en == "this faculty":
            return (f"الحد الأدنى للقبول في هذه الكلية {eg}% للثانوية العامة المصرية والأزهرية، و{foreign}% للشهادات العربية والأجنبية."
                    if is_ar else f"The minimum admission score for this faculty is {eg}% for Egyptian Thanaweya Amma and Azhar, and {foreign}% for Arab and foreign certificates.")
        return (f"الحد الأدنى للقبول في كلية {ar} {eg}% للثانوية العامة المصرية والأزهرية، و{foreign}% للشهادات العربية والأجنبية."
                if is_ar else f"The minimum admission score for {en} is {eg}% for Egyptian Thanaweya Amma and Azhar, and {foreign}% for Arab and foreign certificates.")
    if is_ar:
        return ("الحد الأدنى للقبول للثانوية العامة المصرية والأزهرية: طب الأسنان 77%، العلاج الطبيعي 75%، الصيدلة 71%، "
                "الهندسة 68%، علوم الحاسب 60%، وباقي الكليات 55%. وللشهادات العربية والأجنبية: 82% و78% و73% و70% و65% و58% بنفس الترتيب.")
    return ("Minimum admission scores for Egyptian Thanaweya Amma and Azhar: Dentistry 77%, Physical Therapy 75%, Pharmacy 71%, "
            "Engineering 68%, Computer Science 60%, and 55% for the other faculties. For Arab and foreign certificates: 82, 78, 73, 70, 65 and 58% in the same order.")


def _build_bus(q: str, is_ar: bool) -> str:
    for pat, en, ar, price in _BUS:
        if re.search(pat, q):
            return (f"اشتراك أتوبيس {ar} {price} جنيه لكل ترم. {_BUS_HOW_AR}" if is_ar
                    else f"The bus from {en} costs {price} Egyptian pounds per semester. {_BUS_HOW_EN}")
    return (f"أسعار أتوبيسات الجامعة لكل ترم من 12,000 جنيه لأكتوبر والشيخ زايد والهرم القريب، حتى 25,000 جنيه لمدينتي. {_BUS_HOW_AR}" if is_ar
            else f"University bus prices per semester range from 12,000 Egyptian pounds for 6th of October and Sheikh Zayed up to 25,000 for Madinaty. {_BUS_HOW_EN}")


_BUILDERS: Dict[str, Callable[[str, bool], str]] = {"min_scores": _build_min_scores, "bus": _build_bus}

# ------------------------------------------------------------ meaning check
_example_vecs: Dict[str, List[List[float]]] = {}
_vec_lock = threading.Lock()
# Real hits scored 0.80-1.00; key-word-only look-alikes ("poem about plagiarism",
# "contact a professor", "attendance machine") scored 0.57-0.73. English only.
MIN_COSINE = 0.76


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _example_vectors(entry: Dict[str, Any], embed: Callable[[List[str]], Optional[List[List[float]]]]) -> List[List[float]]:
    with _vec_lock:
        if entry["id"] not in _example_vecs:
            _example_vecs[entry["id"]] = embed(entry["examples"]) or []
        return _example_vecs[entry["id"]]


def best_cosine(entry_id: str, query_vec: Sequence[float], embed: Callable[[List[str]], Optional[List[List[float]]]]) -> Optional[float]:
    entry = next((e for e in ENTRIES if e["id"] == entry_id), None)
    if entry is None:
        return None
    vecs = _example_vectors(entry, embed)
    if not vecs:
        return None
    return max(_cos(query_vec, v) for v in vecs)


# ------------------------------------------------------------------- lookup
def match(question: str) -> Optional[Dict[str, Any]]:
    """Return the best key-word match (entry, specificity) or None."""
    q = norm(question)
    if not q.strip() or len(q.split()) > _MAX_WORDS or _OTHER_UNI.search(q):
        return None
    best: Optional[Dict[str, Any]] = None
    best_score = 0
    for order, entry in enumerate(ENTRIES):
        if entry["_exclude"] is not None and entry["_exclude"].search(q):
            continue
        for rule in entry["_rules"]:
            if all(g.search(q) for g in rule):
                if entry["id"] == "credit_hours" and _COURSE_CODE.search(q):
                    continue
                score = len(rule) * 10 - order * 0.01
                if score > best_score:
                    best, best_score = entry, score
                break
    return best


def answer(
    question: str,
    is_ar: bool,
    query_vec: Optional[Sequence[float]] = None,
    embed: Optional[Callable[[List[str]], Optional[List[List[float]]]]] = None,
) -> Optional[Dict[str, Any]]:
    """Prepared answer for a common question, or None to fall through to RAG."""
    entry = match(question)
    if entry is None:
        return None
    similarity: Optional[float] = None
    if not is_ar and query_vec is not None and embed is not None:
        similarity = best_cosine(entry["id"], query_vec, embed)
        if similarity is not None and similarity < MIN_COSINE:
            return None
    q = norm(question)
    if entry.get("builder"):
        text = _BUILDERS[entry["builder"]](q, is_ar)
    else:
        text = entry["ar"] if is_ar else entry["en"]
    return {"id": entry["id"], "answer": text, "source_file": entry["source"], "similarity": similarity, "map": entry.get("map")}
