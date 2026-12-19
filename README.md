<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:040705,55:0F3B2C,100:C8F58A&height=210&section=header&text=Nawat&fontSize=66&fontColor=C8F58A&fontAlignY=36&desc=A%20from-scratch%20LLM%20inference%20engine%20in%20modern%20C%2B%2B&descSize=16&descAlignY=58" alt="Nawat" width="100%" />

<p>
  <a href="https://github.com/RiyadhAlotaibi/Nawat/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/RiyadhAlotaibi/Nawat/ci.yml?branch=main&label=ci&color=C8F58A&labelColor=0C120E&style=flat-square" alt="CI" /></a>
  <img src="https://img.shields.io/badge/C%2B%2B-20-C8F58A?color=C8F58A&labelColor=0C120E&style=flat-square" alt="C++20" />
  <img src="https://img.shields.io/badge/dependencies-none-C8F58A?color=C8F58A&labelColor=0C120E&style=flat-square" alt="No dependencies" />
  <img src="https://img.shields.io/badge/SIMD-AVX2%20%2B%20FMA-C8F58A?color=C8F58A&labelColor=0C120E&style=flat-square" alt="AVX2 and FMA" />
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-C8F58A?color=C8F58A&labelColor=0C120E&style=flat-square" alt="Windows and Linux" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-C8F58A?color=C8F58A&labelColor=0C120E&style=flat-square" alt="MIT license" /></a>
</p>

</div>

<div dir="rtl">

يشغّل **Nawat** (من كلمة "نواة" العربية، أي core أو kernel) نماذج اللغة من عائلة Llama على الـ CPU، معتمدا على C++20 القياسية وحدها: لا PyTorch ولا ggml ولا BLAS، ولا أي شيفرة من طرف ثالث على الإطلاق. يقرأ checkpoints من Hugging Face عبر محوّل صغير مكتوب بـ NumPy، وينفّذ التمرير الأمامي (forward pass) الكامل لبنية transformer باستخدام kernels مكتوبة يدويا بتعليمات AVX2، مع تكميم (quantization) من نوع int8/int4، ويتحدث العربية مع Qwen2.5 دون أي إعداد إضافي. ويخضع كل رقم ينتجه للمقارنة مع مرجع مستقل مكتوب بـ NumPy.

<p align="center">
  <img src="docs/chat.jpg" width="94%" alt="إجابة Nawat بالعربية باستخدام أوزان Qwen2.5-0.5B-Instruct الحقيقية"/>
</p>

<p align="center">
  <img src="docs/tests.jpg" width="94%" alt="اختبارات end-to-end لـ Nawat مقارنة بمرجع NumPy"/>
</p>

<p align="center">
  <img src="docs/bench.jpg" width="70%" alt="الأمر nawat bench على أوزان Qwen2.5-0.5B-Instruct الحقيقية"/>
</p>

## الفكرة والدافع

يتعرف معظم الناس على نماذج اللغة الكبيرة من خلال API أو إطار عمل يخفي الجزء الشيّق منها. أما Nawat فعلى العكس من ذلك: نحو 2,900 سطر من شيفرة <span dir="ltr">C++</span> سهلة القراءة (بما فيها جداول Unicode المولدة آليا)، تظهر فيها كل خطوة من خطوات الاستدلال (inference)، من بايتات ملف النموذج حتى الـ token الناتج عن الـ sampling.

- **افهم كل سطر.** كل جزء هنا دالة قصيرة تقرؤها في جلسة واحدة: الـ tokenizer، والبحث في جدول الـ embedding، وRMSNorm، والـ rotary embeddings، والـ grouped-query attention مع KV cache، وطبقة MLP من نوع SwiGLU، وضرب المصفوفات المكممة، والـ sampling.
- **يعمل دون إنترنت.** ملف تنفيذي واحد مستقل بذاته، وملف نموذج واحد. لا ينزّل شيئا أثناء التشغيل، ولا يغادر الجهاز أي شيء.
- **نماذج تجيد العربية.** النموذج المستهدف أساسا هو Qwen2.5-0.5B-Instruct، وهو نموذج صغير يتعامل مع العربية جيدا. ويطابق الـ tokenizer تنفيذ Hugging Face لـ byte-level BPE تماما، بما في ذلك فئات الحروف والأرقام في Unicode، لذا تعود النصوص العربية والأرقام الهندية (Arabic-Indic) والنصوص التي تخلط العربية بالإنجليزية إلى أصلها بايتا ببايت بعد ترميزها وفك ترميزها.

## الميزات

- **المعماريات:** نمط Llama (SmolLM2، وLlama 3 دون rope scaling)، وQwen2/Qwen2.5 (قيم bias في q/k/v، وgrouped-query attention، وrope theta بقيمة 1e6، وtied embeddings).
- **الأوزان:** f32، وint8 على مستوى المجموعة (`q8`)، و<span dir="ltr">4-bit</span> على مستوى المجموعة (`q4`)، مع معامل قياس (scale) من نوع float لكل مجموعة.
- **الـ kernels:** ضرب نقطي (dot product) لأعداد float والأعداد الصحيحة بتعليمات AVX2 + FMA، مترجمة في وحدة ترجمة منفصلة ويختارها البرنامج وقت التشغيل عبر CPUID، مع مسار scalar احتياطي يعمل على أي معالج داخل الملف التنفيذي نفسه.
- **الخيوط (threads):** مجمع خيوط صغير بنمط fork-join يوزّع صفوف المصفوفات ورؤوس الـ attention على الأنوية؛ والنتائج متطابقة بتا ببت مهما كان عدد الخيوط.
- **الـ prefill على دفعات:** يعالج المحرك الـ prompt على دفعات من 32 token، فيقرأ كل صف من الأوزان مرة واحدة لكل دفعة بدلا من مرة لكل token.
- **ملف نموذج مربوط بالذاكرة (memory-mapped):** يستخدم المحرك الأوزان في مكانها مباشرة من الذاكرة المربوطة، دون أي نسخ عند التحميل.
- **الـ tokenizer:** خوارزمية byte-level BPE متوافقة مع `tokenizer.json` (بقواعد pre-tokenization الخاصة بـ GPT-2 وSmolLM2 وQwen2 وLlama 3)، مع special tokens مثل <span dir="ltr">`<|im_start|>`</span>، وإخراج UTF-8 يظهر أولا بأول (streaming).
- **الـ sampling:** greedy وtemperature وtop-k وtop-p وrepetition penalty، ومولّد PCG32 يعمل ببذرة (seed)، فتعطي البذرة نفسها النص نفسه على كل المنصات.
- **الـ CLI:** الأوامر `run` و`chat` (بقالب ChatML) و`bench` و`info`، بمظهر أخضر في الطرفية وسطر إحصاءات بعد كل عملية توليد.
- **الاختبارات:** 66 اختبارا آليا (اختبارات وحدة بلغة <span dir="ltr">C++</span> ومجموعة اختبارات end-to-end بلغة Python)، وworkflow على GitHub Actions يبني المشروع ويختبره على Linux (GCC) وWindows (MSVC).

## البدء السريع

**1. البناء** (يتطلب <span dir="ltr">CMake 3.20+</span> وأي مترجم يدعم C++20: GCC أو Clang أو MSVC)

</div>

```bash
git clone https://github.com/RiyadhAlotaibi/Nawat.git
cd Nawat
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

<div dir="rtl">

الملف التنفيذي الناتج هو `build/nawat` (أو `build\Release\nawat.exe` عند استخدام مولّد Visual Studio).

**2. تنزيل نموذج.** تنزّل السكربتات نموذج Qwen2.5-0.5B-Instruct (نحو 1 GB) من Hugging Face ثم تحوّله، وتحتاج إلى Python 3 مع NumPy.

</div>

```bash
pip install numpy
./scripts/get-model.sh                 # Linux and macOS
.\scripts\get-model.ps1                # Windows PowerShell
```

<div dir="rtl">

إذا منع PowerShell تشغيل السكربت، فشغّله بهذا الأمر: `powershell -ExecutionPolicy Bypass -File scripts\get-model.ps1`.

ينتج عن ذلك الملف `models/qwen2.5-0.5b-instruct-q8.nawat`. وللحصول على ترميز آخر للأوزان، مرّر النوع المطلوب، مثلا: <span dir="ltr">`./scripts/get-model.sh Qwen/Qwen2.5-0.5B-Instruct q4`</span>.

**3. التشغيل**

</div>

```bash
./build/nawat run models/qwen2.5-0.5b-instruct-q8.nawat --chat -p "اكتب فقرة قصيرة عن مدينة الرياض"
./build/nawat chat models/qwen2.5-0.5b-instruct-q8.nawat
./build/nawat bench models/qwen2.5-0.5b-instruct-q8.nawat
```

<div dir="rtl">

للتحويل اليدوي لأي checkpoint آخر مدعوم:

</div>

```bash
python tools/convert.py path/to/hf-model-dir -o model.nawat --type q8
```

<div dir="rtl">

## استخدام الـ CLI

</div>

```
nawat <command> <model.nawat> [options]
```

<div dir="rtl">

| الأمر | الوظيفة |
| --- | --- |
| `run` | يولّد نصا من <span dir="ltr">`-p PROMPT`</span> أو <span dir="ltr">`-f FILE`</span>. أضف <span dir="ltr">`--chat`</span> لتغليف الـ prompt بقالب ChatML الخاص بنماذج instruct. |
| `chat` | محادثة تفاعلية متعددة الأدوار مع KV cache يبقى طوال المحادثة. الأمر <span dir="ltr">`/reset`</span> يمسح المحادثة، و<span dir="ltr">`/exit`</span> ينهي البرنامج. |
| `bench` | يقيس سرعة الـ prefill والـ decode بعدد الـ tokens في الثانية، مع المتوسط والانحراف المعياري على عدة تشغيلات. |
| `info` | يعرض المعمارية والأبعاد والتكميم والـ tokenizer، والـ backend المستخدم على الـ CPU. |
| `tokenize` | يطبع معرّفات الـ tokens والنص بعد فك ترميزه بصيغة JSON (تستخدمه الاختبارات). |
| `logits` | يطبع قيم الـ logits الخام لقائمة من معرّفات الـ tokens، مع تقسيم prefill تختاره (تستخدمه الاختبارات). |

| الخيار | القيمة الافتراضية | المعنى |
| --- | --- | --- |
| <span dir="ltr">`-p, --prompt TEXT`</span> | | نص الـ prompt (بترميز UTF-8، والعربية تعمل على كل المنصات) |
| <span dir="ltr">`-f, --file PATH`</span> | | قراءة الـ prompt من ملف |
| <span dir="ltr">`-n, --n-predict N`</span> | 256 | الحد الأقصى لعدد الـ tokens المولدة |
| <span dir="ltr">`--chat`</span> | معطّل | تطبيق قالب المحادثة في `run` |
| <span dir="ltr">`--system TEXT`</span> | "You are a helpful assistant." | الـ system prompt في قوالب المحادثة |
| <span dir="ltr">`--temp T`</span> | 0.7 | قيمة temperature، والقيمة `0` تعني greedy decoding |
| <span dir="ltr">`--top-p P`</span> | 0.9 | عتبة nucleus sampling، والقيمة `1` تعطّله |
| <span dir="ltr">`--top-k K`</span> | 40 | الإبقاء على أعلى K من الـ tokens احتمالا، والقيمة `0` تعطّله |
| <span dir="ltr">`--repeat-penalty R`</span> | 1.1 | عقوبة على الـ tokens المستخدمة مؤخرا، والقيمة `1` تعطّلها |
| <span dir="ltr">`--repeat-last-n N`</span> | 64 | عدد الـ tokens الأخيرة التي تأخذها العقوبة في الحسبان |
| <span dir="ltr">`-s, --seed S`</span> | الوقت الحالي | البذرة العشوائية، وتظهر في سطر الإحصاءات |
| <span dir="ltr">`-t, --threads N`</span> | عدد الأنوية الفعلية | عدد خيوط العمل (ويقبل `bench` أيضا قائمة مثل `1,2,4,8`) |
| <span dir="ltr">`-c, --ctx N`</span> | 2048 (و4096 في chat) | طول السياق، ولا يتجاوز ما يدعمه النموذج |
| <span dir="ltr">`--backend NAME`</span> | auto | `auto` أو `avx2` أو `scalar` (ويمكن ضبطه أيضا بـ `NAWAT_BACKEND=scalar`) |
| <span dir="ltr">`-q, --quiet`</span> | معطّل | طباعة النص المولد فقط |
| <span dir="ltr">`--no-color`</span> | معطّل | إخراج بلا ألوان (ويدعم أيضا `NO_COLOR=1`) |
| <span dir="ltr">`--prompt-len N`</span>، <span dir="ltr">`--gen-len N`</span>، <span dir="ltr">`--reps N`</span> | 128، 64، 3 | أحجام قياس الأداء |

## آلية العمل

</div>

```
  text ──> tokenizer (byte-level BPE) ──> token ids
                                              │
                                              v
                         embedding row (dequantized from the mapped file)
                                              │
        ┌─────────────────────────── repeated for every layer ───────────────────────────┐
        │  RMSNorm ──> Q, K, V projections (+ bias for Qwen2)                              │
        │  RoPE on Q and K ──> append K, V to the KV cache                                 │
        │  grouped-query attention over all cached positions (causal softmax)              │
        │  output projection ──> residual add                                              │
        │  RMSNorm ──> SwiGLU MLP: down( SiLU(gate(x)) * up(x) ) ──> residual add          │
        └──────────────────────────────────────────────────────────────────────────────────┘
                                              │
                                              v
                 final RMSNorm ──> output head (tied to the embeddings) ──> logits
                                              │
                                              v
        sampler: repetition penalty, temperature, top-k, top-p, seeded PCG32 ──> next token
```

<div dir="rtl">

| الملف | الدور |
| --- | --- |
| `src/model.cpp` | يربط ملف <span dir="ltr">`.nawat`</span> بالذاكرة، ويتحقق من الترويسة (header) وجدول الـ tensors، ويوجّه مؤشر كل وزن إلى موضعه في الذاكرة المربوطة |
| `src/engine.cpp` | التمرير الأمامي، والـ KV cache، وجداول RoPE، وإدارة ضرب المصفوفات (matmul) على دفعات |
| `src/kernels.cpp`، `src/kernels_avx2.cpp` | الضرب النقطي بنسختي scalar وAVX2 (f32، q8، q4)، وتكميم الـ activations، واختيار النسخة المناسبة عبر CPUID |
| `src/threadpool.cpp` | مجمع خيوط بنمط fork-join لتوزيع صفوف ضرب المصفوفات ورؤوس الـ attention |
| `src/tokenizer.cpp` | الـ pre-tokenizer، وحلقة الدمج في BPE، والـ special tokens، وإخراج UTF-8 أولا بأول |
| `src/sampler.cpp` | عقوبة التكرار، وtemperature، وtop-k، وtop-p، وPCG32 |
| `src/platform.cpp` | mmap وfile mapping في Windows، وسطر الأوامر والطرفية بترميز UTF-8، والمؤقتات، وإحصاءات الذاكرة |
| `src/main.cpp` | واجهة سطر الأوامر |
| `tools/convert.py` | يحوّل مجلد Hugging Face إلى <span dir="ltr">`.nawat`</span> (ويحلل ملفات safetensors يدويا بـ NumPy) |
| `tools/reference.py`، `tools/ref_tokenizer.py` | تمرير أمامي مستقل بـ NumPy وtokenizer بلغة Python، تستخدمهما الاختبارات |

### التمرير الأمامي، token تلو الآخر

لكل token في الموضع `p` حالة مخفية (hidden state) هي `x`، عدد أبعادها `d` (أي 896 في Qwen2.5-0.5B):

1. **الـ embedding.** يكون `x` هو الصف رقم `token` من مصفوفة الـ embedding، بعد فك تكميمه إلى float.
2. **كتلة الـ attention.** يحسب المحرك `h = x / rms(x) * g`، حيث `rms(x) = sqrt(mean(x^2) + eps)`. ثم `q = h Wq + bq`، و`k = h Wk + bk`، و`v = h Wv + bv`. في Qwen2.5-0.5B يوجد 14 رأسا للـ query مقابل رأسين فقط للـ key/value، حجم كل منهما 64، لذا يكون الـ cache أصغر بـ 7 مرات منه في multi-head attention الكاملة؛ وكل مجموعة من 7 رؤوس query تقرأ الـ key والـ value المخزنين نفسيهما.
3. **الـ RoPE.** يقسم المحرك متجه كل رأس إلى نصفين `(a, b)` ويديرهما بزاوية `p * theta^(-2i/64)`: `a' = a cos - b sin`، و`b' = b cos + a sin` (وفق اصطلاح "rotate half" في Hugging Face، مع theta = 1,000,000 في Qwen2).
4. **الـ KV cache.** يكتب المحرك `k` و`v` في الخانة `p`، فلا يعيد حساب الـ tokens السابقة أبدا.
5. **الـ attention.** لكل رأس، يحسب المحرك `softmax(q . k_s / sqrt(64))` على `s = 0..p`، ثم المجموع الموزون لقيم `v_s`، ثم يضربه في مصفوفة الإسقاط `Wo` ويضيف الناتج إلى `x`.
6. **الـ MLP.** يحسب `h = rms_norm(x)`، ثم `x += (SiLU(h W1) * (h W3)) W2`، حيث `SiLU(z) = z / (1 + e^-z)`، والحجم الداخلي 4864.
7. **الـ logits.** بعد آخر طبقة، يطبق المحرك RMSNorm نهائيا ثم يضرب الناتج في رأس الإخراج (output head)، فيحصل على قيمة واحدة لكل مدخل في المفردات (151,936 في Qwen2.5). ومع tied embeddings يكون رأس الإخراج هو مصفوفة الـ embedding نفسها.

أثناء الـ prefill تجري الخطوات نفسها على ما يصل إلى 32 token دفعة واحدة: يحمّل المحرك كل صف من المصفوفة مرة واحدة ويضربه في الـ activations الخاصة بالـ 32 token كلها ما دام في الـ cache، أما الـ causal mask فيتحقق لأن كل token لا ينظر إلا إلى خانات الـ cache حتى موضعه هو.

### التكميم

يقسم Nawat كل صف من الأوزان إلى مجموعات من `G` قيمة متتالية (64 افتراضيا في q8، و32 في q4)، وتخزن كل مجموعة معامل قياس واحدا من نوع float:

</div>

```
q8:  s = max|w_i| / 127      q_i = round(w_i / s)  in [-127, 127]     w_i ~ s * q_i
q4:  s = max|w_i| / 7        q_i = round(w_i / s)  in [-7, 7]         stored as q_i + 8 in 4 bits
```

<div dir="rtl">

وأثناء التشغيل يكمم المحرك متجه الـ activations `x` إلى int8 بالطريقة نفسها، فيتحول الضرب النقطي إلى حساب بأعداد صحيحة، مع عملية ضرب float واحدة لكل مجموعة:

</div>

```
w . x  ~  sum over groups g of  (s_g^w * s_g^x) * sum_{i in g} q_i^w * q_i^x
```

<div dir="rtl">

المجموع الداخلي حساب دقيق تماما بأعداد صحيحة <span dir="ltr">32-bit</span>. وعلى AVX2 تنفّذ التعليمة الواحدة 32 عملية ضرب int8 (<span dir="ltr">`_mm256_maddubs_epi16`</span>، مع نقل إشارة `w` إلى `x` لأن هذه التعليمة تتطلب أن يكون أحد مدخليها بلا إشارة). وكلفة التخزين 8.5 بت لكل وزن في q8 (G = 64)، و5 بت في q4 (G = 32)، مقابل 32 بت في f32، ولأن سرعة الـ decode محكومة بعرض نطاق الذاكرة (memory bandwidth)، فالملفات الأصغر أسرع أيضا.

## صيغة الملف (File format)

ملف <span dir="ltr">`.nawat`</span> مكتوب بترتيب little-endian، ويتكون من أربعة أجزاء: ترويسة بحجم 256 بايت، وبيانات الـ tensors (كل tensor بمحاذاة 64 بايت)، وجدول الـ tensors، والـ tokenizer.

**الترويسة**

| الإزاحة | النوع | الحقل |
| --- | --- | --- |
| 0 | char[4] | الـ magic `NAWT` |
| 4 | u32 | إصدار الصيغة (1) |
| 8 | u32 | المعمارية: 1 = llama، 2 = qwen2 |
| 12 | u32 | نوع الأوزان الرئيسي: 0 = f32، 1 = q8، 2 = q4 |
| 16 | u32 | حجم مجموعة التكميم (0 في f32) |
| 20 | u32 x 8 | dim، hidden_dim، n_layers، n_heads، n_kv_heads، head_dim، vocab_size، max_seq_len |
| 52 | f32 | rope_theta |
| 56 | f32 | rms_norm_eps |
| 60 | u32 | الـ flags: البت 0 للـ tied embeddings، والبت 1 لقيم bias في q/k/v |
| 64 | i32 x 2 | bos_id، eos_id (-1 إن لم يوجد) |
| 72 | u32 | عدد الـ tensors |
| 76 | u32 | محجوز |
| 80 | u64 | إزاحة جدول الـ tensors |
| 88 | u64 | إزاحة قسم الـ tokenizer |
| 96 | u64 | حجم قسم الـ tokenizer |
| 104 | char[64] | اسم النموذج بترميز UTF-8، مع حشو بالأصفار |

**مدخل جدول الـ tensors:** `u32 name_len, name, u32 dtype, u32 ndim, u32 dims[ndim], u64 offset, u64 size`. والأسماء هي `tok_embeddings` و`layers.N.{attn_norm, wq, bq, wk, bk, wv, bv, wo, ffn_norm, w1, w2, w3}` و`norm` و`output` (فقط عندما لا يكون رأس الإخراج مربوطا بالـ embeddings). والمصفوفات بالشكل `[out_features, in_features]`، بترتيب row-major.

**بيانات الـ tensors:** الـ tensors من نوع f32 أعداد float خام. أما الـ tensor المكمم بالشكل `[rows, cols]` فيخزن قيمه المكممة (`rows * cols` قيمة int8 في q8، و`rows * cols / 2` بايت في q4)، ثم حشوا بالأصفار حتى يبلغ الحجم مضاعفا لـ 64 بايت، ثم `rows * cols / G` معامل قياس من نوع f32 مرتبة حسب المجموعات بترتيب row-major. ويحزم q4 كل كتلة من 32 قيمة في 16 بايت: يحمل البايت `j` القيمة `j` في الـ nibble الأدنى، والقيمة `j + 16` في الـ nibble الأعلى، وكلتاهما بصيغة `q + 8`.

**قسم الـ tokenizer:** يبدأ بـ `NTOK`، ثم `u32 version, n_tokens, n_merges, pretokenizer (0 = gpt2, 1 = qwen2, 2 = llama3), flags, i32 bos, u32 reserved`، ثم جدول من 256 مدخلا يربط كل بايت بالـ token الأساسي المقابل له، ثم كل token بصيغة `u8 kind (0 absent, 1 normal, 2 added, 3 special), u16 length, raw bytes`، وأخيرا قواعد الدمج (merges) بصيغة `u32 left, u32 right, u32 merged` مرتبة حسب الأولوية (rank). وتحفظ الـ tokens على هيئة بايتات خام، لا بإعادة الربط إلى محارف قابلة للطباعة كما يفعل GPT-2، لذا يقتصر فك الترميز على وصل البايتات ببعضها.

## الاختبارات

الأولوية لصحة النتائج، ويجري التحقق منها بالمقارنة مع تطبيقات لا تشترك مع المحرك في أي شيفرة. ولا تنزّل الاختبارات أي أوزان حقيقية: يكتب `tools/make_tiny.py` ثلاثة نماذج عشوائية صغيرة جدا بالبنية نفسها التي يستخدمها Hugging Face تماما (`config.json`، وملفات safetensors مكتوبة يدويا بدقة f32 وf16 وbf16، و`tokenizer.json` بمفردات BPE حقيقية مدربة على نصوص إنجليزية وعربية).

| النموذج | ما يغطيه |
| --- | --- |
| `tiny-llama` | Llama، ورأس إخراج غير مربوط بالـ embeddings، وقواعد الـ tokenizer في SmolLM2 (الـ regex الخاص بـ GPT-2، وتقسيم الأرقام) |
| `tiny-qwen` | Qwen2، وقيم bias في q/k/v، وtied embeddings، وrope theta بقيمة 1e6، ومفردات مع حشو (padding)، وtokens قالب ChatML، وأوزان مصدر بدقة bf16 |
| `tiny-llama3` | الـ regex الخاص بـ Llama 3، و`ignore_merges`، وpost-processor يضيف BOS، ورأس key/value واحد، وأوزان مصدر بدقة f16 |

الملف `tools/reference.py` تمرير أمامي بسيط مكتوب بـ NumPy بدقة float64، يعالج السلسلة كلها دفعة واحدة مع causal mask (بلا KV cache)، أما `tools/ref_tokenizer.py` فيقسم النص إلى tokens باستخدام وحدة `regex` والنمط نفسه تماما الموجود في `tokenizer.json`. ثم تتحقق الاختبارات مما يلي:

- **المحوّل ذهابا وإيابا (round trip):** كل tensor يعاد قراءته من ملف <span dir="ltr">`.nawat`</span> يساوي مصدره (تطابق تام على مستوى البت في f32، وفي حدود نصف خطوة تكميم في q8 وq4)، وتبقى كل مدخلات المفردات وقواعد الدمج سليمة.
- **الـ logits:** عند تمرير 14 token على دفعات prefill غير متساوية (5، 1، 1، 4، 3) يطابق المحرك المرجع في كل موضع. ويجب أن يتفق f32 مع المرجع في حدود 1e-5 من مقياس الـ logits؛ أما النماذج المكممة فمرجعها نسخة تقرّب الـ activations إلى int8 بالطريقة نفسها، ويجب أن تتفق معه في حدود 5%.
- **الـ KV cache:** دفعة واحدة من 14 token، و14 token فرادى، وطرق تقسيم أخرى، كلها تعطي logits متطابقة.
- **نسختا AVX2 وscalar** من الـ kernels تتفقان من البداية إلى النهاية، وتشغيل خيط واحد أو 4 خيوط يعطي نتائج متطابقة بتا ببت.
- **الـ tokenizer:** 18 نصا (إنجليزي، وعربي بالتشكيل والأرقام الهندية، ونصوص مختلطة الأبجديات، وشيفرة برمجية، وروابط URL، وCRLF ومسافات بيضاء متتالية، وspecial tokens) تعطي عند ترميزها المعرّفات نفسها تماما التي يعطيها المرجع المكتوب بـ Python ومكتبة `tokenizers` من Hugging Face، وتعود عند فك ترميزها إلى بايتاتها الأصلية.
- **الـ sampling:** البذرة الثابتة تعيد إنتاج النص نفسه، والبذرة المختلفة لا تعيده، ونتيجة greedy decoding تطابق نتيجة greedy decoding في المرجع.

النتائج على جهاز التطوير (كلها ناجحة):

| مجموعة الاختبار | النتيجة |
| --- | --- |
| اختبارات الوحدة بلغة <span dir="ltr">C++</span> (`nawat_tests`) | 11 اختبارا، و372 فحصا |
| اختبارات end-to-end (`tests/run_tests.py`) | 55 اختبارا |
| أسوأ خطأ في logits بدقة f32 مقارنة بـ NumPy | 7.8e-6 قيمة مطلقة، و3.1e-7 نسبة إلى أكبر logit |
| النماذج المكممة مقابل مرجع يراعي int8 | عادة في حدود 1e-6؛ وأسوأ فرق نسبي 1.5% (q8) و1.3% (q4) |

تتفق نتائج النماذج المكممة في العادة مع المرجع الذي يراعي int8 في حدود 1e-6 تقريبا. أما الفرق الأكبر الذي يظهر أحيانا فيحدث حين تقع إحدى قيم الـ activations قريبة من حد <span dir="ltr">`.5`</span> بفارق لا يتجاوز خطأ التقريب، فيقربها float32 وfloat64 إلى قيمتين متجاورتين في int8؛ ثم يسري هذا الفرق في بقية السلسلة، ولهذا كان هامش السماح (tolerance) أوسع.

وفي فحص إضافي بالحجم الكامل، اتفق نموذج بأبعاد Qwen2.5-0.5B نفسها (494M معامل عشوائي، ومفردات من 151,936 مدخلا) مع تمرير أمامي بـ NumPy بدقة float32 في حدود 7.2e-5 على ستة مواضع، وكان الـ token الأعلى هو نفسه في كل المواضع.

**على أوزان Qwen2.5-0.5B-Instruct الحقيقية**، مع prompt عربي من 7 tokens:

| الفحص | النتيجة |
| --- | --- |
| المحرك بدقة f32 مقابل تمرير أمامي بـ NumPy على أوزان Hugging Face الأصلية | أقصى خطأ 8.4e-5 (4.1e-6 نسبيا)، والـ token الأعلى نفسه في 7 من 7 مواضع |
| المحرك بدقة q8 مقابل محاكاة NumPy لحساباته بـ int8 | 3.9e-2 نسبيا، والـ token الأعلى نفسه في 7 من 7 مواضع |

وعلى مقطع بالعربية والإنجليزية طوله 76 token، بأسلوب teacher forcing، ومقارنة بمخرجات المحرك نفسه بدقة f32:

| النوع | Perplexity | تطابق الـ token الأعلى مع f32 | متوسط KL عن f32 |
| --- | --- | --- | --- |
| f32 | 12.11 | 100% | 0 |
| q8 | 12.40 | 93.4% | 0.009 |
| q4 | 15.95 | 80.3% | 0.362 |

تقترب جودة q8 من الجودة الكاملة. أما q4 فأصغر وأسرع، لكن خسارته في الجودة أكبر بوضوح، لذا يبقى q8 هو الخيار الافتراضي.

شغّل كل شيء بهذه الأوامر:

</div>

```bash
pip install numpy regex tokenizers   # tokenizers is optional, it adds a third comparison
ctest --test-dir build -C Release --output-on-failure
```

<div dir="rtl">

## قياسات الأداء

قيست هذه الأرقام على معالج Intel Core i5-12400F (6 أنوية، 12 خيطا، AVX2) بنظام Windows 11 مع **أوزان Qwen2.5-0.5B-Instruct الحقيقية**، بـ prompt طوله 128 token وتوليد 64 token، وكل رقم متوسط 3 تشغيلات:

| النموذج | النوع | حجم الملف | الخيوط | Prefill tok/s | Decode tok/s | ذروة RSS |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | q8 | 504 MiB | 6 | 261 | 67.8 | 545 MiB |
| Qwen2.5-0.5B-Instruct | q4 | 298 MiB | 6 | 186 | 88.9 | 339 MiB |
| Qwen2.5-0.5B-Instruct | f32 | 1888 MiB | 6 | 186 | 20.9 | 1929 MiB |

لقياس أداء جهازك:

</div>

```bash
./build/nawat bench models/qwen2.5-0.5b-instruct-q8.nawat --threads 1,2,4,8
```

<div dir="rtl">

قياسات سابقة على الجهاز نفسه وبالإعدادات نفسها (المخرجات الكاملة في [`docs/demo-output.txt`](docs/demo-output.txt)):

*نموذج اصطناعي بأبعاد Qwen2.5-0.5B نفسها لكن بأوزان عشوائية* (`python tools/make_tiny.py --qwen05-shape`). تعتمد السرعة على الأبعاد لا على قيم الأوزان، لذا فهذه معاينة معقولة، لكنها ليست قياسا للنموذج الحقيقي.

| النوع | حجم الملف | الخيوط | Prefill tok/s | Decode tok/s |
| --- | --- | --- | --- | --- |
| q8 | 501 MiB | 6 | 264 | 68.5 |
| q4 | 295 MiB | 6 | 185 | 96.3 |
| f32 | 1885 MiB | 6 | 171 | 20.3 |

*نموذج الاختبار المصغر* (`tiny-qwen`، 0.5M معامل، q8)، وهو يقيس في الغالب الحمل الإضافي (overhead) لكل token لا الحسابات نفسها:

| النموذج | الخيوط | Prefill tok/s | Decode tok/s |
| --- | --- | --- | --- |
| tiny-qwen q8 | 6 | نحو 28,900 | نحو 7,700 |

## القيود

- **الـ CPU فقط، وSIMD لمعالجات x86 فقط.** الـ kernels السريعة مكتوبة بـ AVX2 + FMA. أما على ARM (Apple Silicon وRaspberry Pi) فيبنى المشروع ويعمل بـ kernels الـ scalar، وهي أبطأ بكثير.
- **سلسلة واحدة في كل مرة.** لا يجمع الطلبات المستقلة في دفعات (batching)، ولا يوفر وضع خادم.
- **النماذج المدعومة.** نماذج decoder بنمط Llama وQwen2 تستخدم tokenizers من نوع byte-level BPE. وما لا يدعمه بعد: tokenizers من نوع SentencePiece (Llama 2 وTinyLlama وMistral v0.1)، وrope scaling (Llama 3.1 و3.2)، وsliding-window attention، وmixture of experts، والـ checkpoints التي تتطلب ترتيبا مختلفا للـ tensors.
- **التطبيع (normalization) في الـ tokenizer.** يطبق الـ tokenizer الخاص بـ Qwen2 تطبيع Unicode من نوع NFC قبل الترميز؛ ولا يفعل Nawat ذلك. ولا يتأثر النص الذي يأتي بصيغة NFC أصلا (وهو حال كل النصوص العربية والإنجليزية المكتوبة بلوحة المفاتيح تقريبا)، لكن السلسلة المفككة (decomposed) قد ينتج عنها tokens مختلفة.
- **تكميم بسيط.** q8 وq4 طريقتا تكميم متناظرتان (symmetric) على مستوى المجموعة، دون معالجة للقيم الشاذة (outliers) أو ترجيح حسب الأهمية، لذا يخسر q4 من الجودة أكثر مما تخسره صيغ k-quant الحديثة (قيمة perplexity تبلغ 15.95 مقابل 12.11 لـ f32 على Qwen2.5-0.5B، راجع قسم الاختبارات).
- **الـ KV cache بدقة f32.** تستهلك السياقات الطويلة ذاكرة أكثر من اللازم (يحتاج Qwen2.5-0.5B إلى 24 KiB لكل token).
- **ذاكرة المحوّل.** يحوّل `tools/convert.py` كل tensor على حدة بدقة float32، وتتوقع سكربتات التنزيل ملف `model.safetensors` واحدا.

## خارطة الطريق

- إضافة kernels لـ ARM NEON وAVX-512 VNNI
- تخزين الـ KV cache بدقة f16 أو int8
- صيغ <span dir="ltr">4-bit</span> أفضل (غير متناظرة، ومعاملات قياس على مستوى super-block)
- تطبيع NFC، ودعم tokenizers من نوع SentencePiece
- دعم rope scaling لـ Llama 3.1 و3.2
- قياسات فعلية لأوزان SmolLM2
- وضع خادم HTTP صغير متوافق مع OpenAI

## المؤلف

يعمل **Riyadh Alotaibi** خبيرا في تقنية المعلومات، ومتخصصا في الذكاء الاصطناعي، ومهندسا لقواعد البيانات، ويقيم في الرياض بالمملكة العربية السعودية.

حساب GitHub: [github.com/RiyadhAlotaibi](https://github.com/RiyadhAlotaibi)

## الترخيص

المشروع مرخص بموجب [MIT License](LICENSE). أما أوزان النماذج التي تنزّلها فتخضع لتراخيصها الخاصة (ترخيص Qwen2.5-0.5B-Instruct هو Apache 2.0).

</div>
