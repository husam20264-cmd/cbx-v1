# CBX Escalation Protocol v0.1

## تصميم الحوافز — لماذا التصعيد المباشر يفشل

أي بروتوكول تصعيد يقترح "إيقاف deployment" يواجه مشكلتين:

1. **Cost of false alarm > cost of artifact.** الـ projection artifact لا يعني أن النظام معطل. يعني أن evaluation scores قد لا تعكس أبعاداً مستقلة. إيقاف release بسبب هذا مكلف دون دليل على ضرر فوري.

2. **Alert fatigue.** إذا أنذر CBX 3 مرات ولم يتبعها ضرر observable، المطور سيتجاهل الإنذار الرابع — حتى لو كان حقيقياً.

الحل ليس "رفع الصوت"، بل **تصعيد متدرج مع تكلفة تصعيد متناقصة** بحيث لا يصدر إنذار إلا عندما يكون الفرق بين cost of action و cost of inaction موجباً.

---

## مستويات التصعيد (5-tier)

```
TIER 1: OBSERVE
├── الحالة: ALERT صادر لكنه الأول في 7 أيام
├── الإجراء: يسجّل في dashboard + Slack notification (no action)
├── المسؤول: لا أحد
├── العمر الافتراضي: 7 أيام (ينتهي تلقائياً)
└── تجاهله آمن: ✅ نعم

TIER 2: DOCUMENT
├── الحالة: ALERT متكرر (≥2 في 7 أيام) أو persistent عبر audit周期
├── الإجراء: ينشئ ticket في نظام التتبع
├── المسؤول: فريق التقييم (Evaluation Team)
├── الأولوية: P4 (Low)
└── تجاهله آمن: ✅ نعم، مع تعليق

TIER 3: INVESTIGATE
├── الحالة: ALERT متكرر (≥3 في 14 يوماً) أو مصحوب بتغير في model behavior
├── الإجراء: CBX forensic protocol (5P × 3R) → collapse signature كامل
├── المسؤول: مهندس التقييم + مهندس MLOps
├── الأولوية: P2 (Medium)
└── تجاهله آمن: ⚠️ غير مستحسن — قد يخفي coupling متزايد

TIER 4: MITIGATION PLAN
├── الحالة: PROJECTION_ARTIFACT مؤكد + تغير في production metrics (user-facing)
├── الإجراء: 
│   ├── تشغيل evaluation على مجموعة اختبار منفصلة (held-out)
│   ├── مقارنة feature importance بين metrics
│   └── إذا كان coupling يخفي تدهور حقيقي → تعديل protocol
├── المسؤول: Tech Lead + فريق التقييم
├── الأولوية: P1 (High)
└── تجاهله آمن: ❌ غير آمن — لكن لا يزال بدون block

TIER 5: DEPLOYMENT REVIEW (اختياري — نادر)
├── الحالة: TIER 4 + ضرر مؤكد في الإنتاج (degraded user experience)
├── الإجراء: مراجعة deployment decision مع CBX report كمدخل
├── المسؤول: CTO / Engineering Director
├── الأولوية: P0 (Critical)
└── تجاهله آمن: ❌ غير آمن
```

---

## قاعدة القرار الأساسية

```
ALERT action = cost(action) < cost(ignoring) × P(artifact_is_real)
```

حيث:

- **cost(action)**: تكلفة التحقيق، وقت المطور، delay في deployment
- **cost(ignoring)**: تكلفة الضرر إذا كان artifact يخفي تدهوراً حقيقياً
- **P(artifact_is_real)**: ثقة CBX في الـ ALERT (تعتمد على تكرار ALERT عبر audit周期)

لأن P(artifact_is_real) منخفضة عادةً (الـ projection artifact ظاهرة بنيوية، وليس خطأ في كل حالة)، فإن escalation مباشر إلى deployment block غير مبرر.

---

## الضمان ضد تجاهل الـ ALERT

المشكلة: "المطور سيتجاهل التنبيه باعتباره noise."

الحل ليس إجباره على الاستجابة. الحل: **if you ignore it, you accept the cost.**

| إذا تجاهلت | يحدث |
|------------|------|
| TIER 1 → لا شيء (مسموح) | يختفي بعد 7 أيام |
| TIER 2 → لا شيء (مسموح) | ticket يبقى مفتوحاً في backlog |
| TIER 3 → لا شيء | ticket يصعد تلقائياً إلى Tech Lead بعد 14 يوماً |
| TIER 4 → لا شيء | escalates إلى CTO بعد 7 أيام من TIER 3 |

المبدأ: **auto-escalation مع timeout.** كل مستوى له عمر افتراضي. إذا انتهى بدون استجابة، يصعد تلقائياً. لا يحتاج أحد إلى "رفع علم" — الوقت هو الـ escalator.

---

## متى يكون Deployment Block مبرراً؟

فقط في TIER 5. وقبلها، يجب أن تتوفر 3 شروط:

1. **3 إنذارات متتالية** في audit周期 متتالية (أسابيع متتالية)
2. **ارتباط observable** بين ALERT وتغير في user-facing metrics (مثلاً: بعد ALERT بأسبوعين، تراجع في retention أو increase في support tickets)
3. **عدم وجود تفسير بديل** (مثل تغيير في data distribution أو model update)

بدون هذه الشروط الثلاثة، block deployment هو over-reaction يقتل ثقة الفريق في CBX.

---

## ملخص التنفيذ

| المستوى | الإجراء | يتطلب | يتجاهل؟ | يصعد بعد |
|---------|---------|-------|---------|----------|
| TIER 1 | إشعار فقط | لا شيء | ✅ نعم | 7 أيام → TIER 2 |
| TIER 2 | Ticket | لا شيء | ✅ نعم | 14 يوماً → TIER 3 |
| TIER 3 | تحقيق كامل | وقت مهندس | ⚠️ ليس مستحباً | 14 يوماً → TIER 4 |
| TIER 4 | خطة تخفيف | وقت Tech Lead | ❌ غير آمن | 7 أيام → TIER 5 |
| TIER 5 | مراجعة deployment | CTO | ❌ غير آمن | فوري |
