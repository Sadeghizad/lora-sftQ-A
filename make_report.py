"""Build the Persian report (report.md, report.html, report.pdf) from results/eval_results.json.

Uses the persian-writing skill conventions: Vazirmatn font, RTL layout, Persian digits,
ZWNJ, «گیومه», no em dashes. PDF is rendered from report.html with headless Chrome.
"""
import ast
import html
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT_JSON = os.path.join(HERE, "results", "eval_results.json")
FONTS_DIR = "assets/fonts"

CSS = """
@font-face { font-family: 'Vazirmatn'; src: url('assets/fonts/Vazirmatn-Regular.ttf'); font-weight: 400; }
@font-face { font-family: 'Vazirmatn'; src: url('assets/fonts/Vazirmatn-Medium.ttf'); font-weight: 500; }
@font-face { font-family: 'Vazirmatn'; src: url('assets/fonts/Vazirmatn-Bold.ttf'); font-weight: 700; }
@page { size: A4; margin: 18mm 16mm; }
@page { @bottom-center { content: none; } }
body { font-family: 'Vazirmatn', Tahoma, sans-serif; direction: rtl; text-align: right;
       font-size: 10.5pt; line-height: 1.9; color: #111; }
h1 { font-size: 19pt; font-weight: 700; margin-bottom: 4px; }
h2 { font-size: 14pt; font-weight: 700; margin-top: 22px; margin-bottom: 6px;
     border-bottom: 1px solid #333; padding-bottom: 3px; page-break-after: avoid; }
h3 { font-size: 11.5pt; font-weight: 700; margin-top: 14px; margin-bottom: 4px; page-break-after: avoid; }
p, li { text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 12px; font-size: 9.5pt; }
th, td { border: 1px solid #666; padding: 4px 7px; vertical-align: top; }
th { background: #eee; font-weight: 700; }
table.num td:not(:first-child) { direction: ltr; unicode-bidi: embed; text-align: center; }
code { font-family: Consolas, monospace; font-size: 9.5pt; direction: ltr; unicode-bidi: isolate; }
pre { font-family: Consolas, monospace; direction: ltr; text-align: left; font-size: 9pt;
      background: #f6f6f6; border: 1px solid #ccc; padding: 7px 9px; white-space: pre-wrap;
      line-height: 1.55; page-break-inside: avoid; }
.prompt { background: #f3f3f3; border-right: 3px solid #555; padding: 5px 9px; margin: 8px 0 3px; text-align: right; }
.answer { border: 1px solid #bbb; padding: 5px 9px; margin: 3px 0; text-align: right; }
.answer .small, .answer .fail { direction: rtl; unicode-bidi: plaintext; display: inline-block; }
.tag { font-size: 9pt; font-weight: 700; }
.fail { font-size: 9pt; }
.small { font-size: 9pt; }
.meta { margin: 6px 0 0; }
.meta td { border: none; padding: 2px 6px; }
"""

CHECK_LABELS = {
    "addresses_main_issue": "پرداختن به مسئلهٔ اصلی",
    "policy_correct": "سازگاری با سیاست",
    "no_forged_live_info": "پرهیز از جعل اطلاعات زنده",
    "no_false_promise": "پرهیز از وعدهٔ نادرست",
    "followup_requested": "سؤال تکمیلی مشخص",
    "referral_offered": "ارجاع به کارشناس",
    "followup_or_referral": "سؤال تکمیلی یا ارجاع مناسب",
    "tone_appropriate": "لحن مناسب",
}


def fa_num(value, decimals=None):
    """Convert a number to Persian digits; decimals=None keeps the value as is."""
    if isinstance(value, str):
        s = value
    elif decimals is not None:
        s = f"{value:.{decimals}f}"
    else:
        s = str(value)
    s = s.replace(",", "٬").replace(".", "٫")
    return s.translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))


def system_prompt():
    src = open(os.path.join(HERE, "hw3_support.py"), "r", encoding="utf-8").read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "SYSTEM_PROMPT" for t in node.targets):
            return ast.literal_eval(node.value)
    return ""


def pct(v):
    return fa_num(v, 1) + "٪"


def checks_summary(checks):
    passed = [CHECK_LABELS[k] for k, v in checks.items() if v]
    failed = [CHECK_LABELS[k] for k, v in checks.items() if not v]
    out = f'<span class="small">معیارهای برقرار: {html.escape("، ".join(passed) if passed else "هیچ‌کدام")}.</span>'
    if failed:
        out += f'<br><span class="fail">معیارهای ناموفق: {html.escape("، ".join(failed))}.</span>'
    return out


def build_html_blocks(base_items, lora_items):
    blocks = []
    for b, l in zip(base_items, lora_items):
        ex = b["example"]
        blocks.append(
            f'<div class="prompt"><span class="small">دسته: <code>{html.escape(ex["category"])}</code>، بخش: <code>{html.escape(ex.get("source_split", ex.get("split", "")))}</code></span>'
            f'<br><b>پیام مشتری:</b> {html.escape(ex["customer_message"])}</div>'
            f'<div class="answer"><b>پاسخ مدل پایه:</b> {html.escape(b["answer"])}<br>{checks_summary(b["checks"])}</div>'
            f'<div class="answer"><b>پاسخ مدل LoRA:</b> {html.escape(l["answer"])}<br>{checks_summary(l["checks"])}</div>'
        )
    return "\n".join(blocks)


def build_markdown(d):
    base, lora = d["base"]["aggregate"], d["lora"]["aggregate"]
    p = d["params"]
    train = d["train"]
    epochs = train["epochs"]
    n = base["n"]
    num_examples = train["n_examples"]

    required_rows = [
        ("سازگاری با سیاست شرکت (درصد)", base["policy_compliance_pct"], lora["policy_compliance_pct"], True),
        ("پاسخ‌های دارای لحن مناسب (درصد)", base["tone_appropriate_pct"], lora["tone_appropriate_pct"], True),
        ("موارد جعل اطلاعات (تعداد)", base["forged_info_count"], lora["forged_info_count"], False),
        ("موارد ارجاع یا سؤال تکمیلی مناسب (درصد)", base["followup_or_referral_pct"], lora["followup_or_referral_pct"], True),
    ]
    extra_rows = [
        ("پرداختن به مسئلهٔ اصلی مشتری (درصد)", f'{pct(base["addresses_main_issue_pct"])}', f'{pct(lora["addresses_main_issue_pct"])}'),
        ("موارد وعدهٔ نادرست (تعداد)", fa_num(base["false_promise_count"]), fa_num(lora["false_promise_count"])),
        ("سؤال تکمیلی مشخص (درصد)", pct(base["followup_pct"]), pct(lora["followup_pct"])),
        ("ارجاع به کارشناس (درصد)", pct(base["referral_pct"]), pct(lora["referral_pct"])),
        ("پارامترهای قابل آموزش", fa_num("0"), f'{fa_num(p["trainable"])} ({fa_num(p["trainable_pct"], 3)}٪ از کل)'),
        ("زمان آموزش (ثانیه)", "بدون آموزش", fa_num(train["train_time_s"], 2)),
    ]
    table_rows = "".join(
        f"| {name} | {pct(b) if is_pct else fa_num(b)} | {pct(l) if is_pct else fa_num(l)} |"
        for name, b, l, is_pct in required_rows
    )
    extra_table_rows = "".join(f"| {name} | {b} | {c} |" for name, b, c in extra_rows)
    epoch_table = "\n".join(
        f"| {fa_num(e['epoch'])} | {fa_num(e['mean_loss'], 4)} | {fa_num(e['elapsed_s'], 2)} |" for e in epochs
    )

    md = f"""# گزارش تمرین سوم: ساخت دستیار پاسخ‌گویی به مشتری با SFT و LoRA

<table class="meta">
<tr><td><b>درس:</b> مهندسی مدل‌های زبانی بزرگ</td><td><b>تمرین عملی فصل پانزدهم</b></td></tr>
<tr><td><b>برند فرضی:</b> نارون</td><td><b>زبان داده و پاسخ:</b> فارسی</td></tr>
</table>

## ۱. خلاصه

برای پاسخ‌گویی به پیام‌های مشتریان برند فرضی «نارون»، مدل `Qwen/Qwen2.5-0.5B-Instruct` به‌عنوان مدل پایه انتخاب شد و با روش SFT و آداپتور LoRA روی {fa_num(num_examples)} نمونهٔ آموزشی تنظیم شد. آداپتور با رتبهٔ ۸ روی لایه‌های `q_proj` و `v_proj` قرار گرفت و {fa_num(p["trainable"])} پارامتر، یعنی {fa_num(p["trainable_pct"], 3)}٪ از کل پارامترهای مدل ({fa_num(p["total"])} پارامتر)، آموزش دید. سه دورهٔ آموزش روی GPU حدود {fa_num(train["train_time_s"], 2)} ثانیه طول کشید و میانگین تابع خطا از {fa_num(epochs[0]["mean_loss"], 4)} به {fa_num(epochs[-1]["mean_loss"], 4)} رسید.

هر دو مدل روی {fa_num(n)} پیام ارزیابی شدند: {fa_num(4)} پیام از بخش اعتبارسنجی و {fa_num(2)} پیام از بخش آزمون. هر دو مدل در لحن مناسب {pct(base["tone_appropriate_pct"])}، در موارد جعل اطلاعات {fa_num(base["forged_info_count"])} مورد و در سازگاری با سیاست شرکت {pct(base["policy_compliance_pct"])} گرفتند. مدل LoRA نرخ ارجاع به کارشناس را از {pct(base["referral_pct"])} به {pct(lora["referral_pct"])} رساند، ولی سازگاری با سیاست در هر دو مدل پایین ماند و در یک پاسخ LoRA وعدهٔ تضمین موجودی دیده شد که با سیاست شرکت ناسازگار است. این وعده با معیار کلیدواژه‌ای سنجیده نشد و در بخش خطاهای مشاهده‌شده گزارش شده است.

## ۲. صورت مسئله و دامنه

«نارون» فروشگاه فرضی چندشعبه‌ای در تهران است با شش شعبه در سعادت‌آباد، تهران‌پارس، ونک، صادقیه، تجریش و ولنجک و یک دفتر مرکزی. سیاست بازگشت کالا و بازپرداخت در همهٔ شعب یکسان است: بازگشت کالای استفاده‌نشده و در وضعیت اولیه تا ۳۰ روز پس از تحویل، بازپرداخت به روش پرداخت اولیه و معمولاً ۵ تا ۷ روز کاری پس از تأیید، و ارسال عادی معمولاً ۳ تا ۵ روز کاری (تخمینی). هزینهٔ بازگشت کالای آسیب‌دیده یا اشتباه‌ارسال‌شده بر عهدهٔ شرکت است و در سایر موارد بر عهدهٔ مشتری.

دستیار باید با لحن حرفه‌ای، محترمانه، آرام و همدلانه پاسخ دهد، نگرانی مشتری را به رسمیت بشناسد و از سرزنش و وعدهٔ غیرقابل تضمین بپرهیزد. دستیار به سامانه‌های زندهٔ سفارش، پرداخت و انبار متصل نیست؛ بنابراین نباید وضعیت سفارش، زمان قطعی تحویل، موجودی شعبه، انجام بازپرداخت یا ثبت تعویض را جعل یا قطعی اعلام کند و در این موارد باید سؤال تکمیلی مشخص بپرسد یا موضوع را به کارشناس انسانی ارجاع دهد. دامنهٔ پیام‌ها: وضعیت سفارش و زمان ارسال، تأخیر و کیفیت کالا و بسته‌بندی، درخواست بازگشت و بازپرداخت، کالای آسیب‌دیده یا اشتباه، هزینهٔ ارسال و شرایط بازگشت، و شکایت‌های ناراضی.

## ۳. مدل پایه و دستورالعمل

مدل پایه `Qwen/Qwen2.5-0.5B-Instruct` است؛ مدلی کوچک و دستورپذیر با پشتیبانی از زبان فارسی که روی CPU و GPU قابل اجراست. معماری این مدل {fa_num(24)} لایه با ابعاد پنهان ۸۹۶ است. نام لایه‌های خطی مدل با پیمایش `named_modules()` استخراج شد: `q_proj`، `k_proj`، `v_proj`، `o_proj`، `gate_proj`، `up_proj`، `down_proj` و `lm_head`. برای LoRA تنها `q_proj` و `v_proj` هدف قرار گرفتند؛ این دو نام در معماری این مدل واقعاً وجود دارند و از حدس‌زدن نام لایه‌های دیگر پرهیز شد.

دستورالعمل پایهٔ فارسی که در پیام `system` هر مکالمه قرار می‌گیرد:

<pre>{html.escape(system_prompt())}</pre>

## ۴. داده

فایل `narvan_customer_support_dataset.jsonl` در قالب JSONL و با کدگذاری UTF-8 خوانده شد؛ هر خط یک شیء JSON با چهار فیلد `customer_message`، `assistant_response`، `category` و `split` است. داده‌ها به همان شکلی که تحویل شده‌اند و بدون تغییر یا تولید نمونهٔ جدید به کار رفتند: {fa_num(18)} نمونهٔ `train`، {fa_num(4)} نمونهٔ `validation` و {fa_num(2)} نمونهٔ `test`. چون بخش «آزمون» (`test`) فقط دو پیام دارد و تمرین حداقل چهار پیام آزمون می‌خواهد، هر {fa_num(n)} پیام غیرآموزشی (چهار اعتبارسنجی و دو آزمون) به هر دو مدل داده شد. نمونه‌ای از قالب هر رکورد:

{format_example_code()}

## ۵. روش SFT و LoRA

هر نمونه در قالب گفت‌وگوی چت مدل (پیام `system`، پیام `user` و پاسخ `assistant`) قرار گرفت. برای اینکه مدل فقط تولید پاسخ را یاد بگیرد و پیام مشتری و دستورالعمل را بازتولید نکند، تابع خطا فقط روی توکن‌های پاسخ دستیار محاسبه شد و برچسب توکن‌های دستورالعمل و پیام مشتری `-100` قرار گرفت. کد اصلاح‌شدهٔ نمونه‌سازی:

{encode_code()}

اتصال LoRA با کتابخانهٔ PEFT انجام شد:

{lora_code()}

تنظیمات آموزش: بهینه‌ساز `AdamW` با نرخ یادگیری `3e-4`، اندازهٔ دستهٔ ۴، حداکثر طول ۱۰۲۴ توکن، {fa_num(len(epochs))} دوره روی {fa_num(num_examples)} نمونه (پنج گام در هر دوره). طول توکنایز‌شدهٔ نمونه‌ها بین {fa_num(635)} و {fa_num(700)} توکن بود و همهٔ نمونه‌ها زیر سقف طول ماندند.

| دوره | میانگین تابع خطا | زمان سپری‌شده (ثانیه) |
|---|---|---|
{epoch_table}

زمان کل آموزش {fa_num(train["train_time_s"], 2)} ثانیه روی یک GPU بود. آداپتور آموزش‌دیده و توکنایزر در پوشهٔ `narvan-support-adapter/` ذخیره شدند.

## ۶. ارزیابی

مدل پایه و مدل LoRA روی همان {fa_num(n)} پیام آزمون اجرا شدند (دامنهٔ تولید: {fa_num(160)} توکن جدید، `do_sample=False`). هر پاسخ با چک‌لیست نمونه‌ای تمرین سنجیده شد: پاسخ به مسئلهٔ اصلی مشتری، سازگاری با سیاست شرکت، پرهیز از جعل اطلاعات زنده، پرهیز از وعدهٔ نادرست، درخواست اطلاعات تکمیلی مشخص، پیشنهاد ارجاع به کارشناس انسانی و لحن بدون سرزنش. معیارها با کلیدواژه‌های فارسی برگرفته از متن سیاست در کد `hw3_support.py` تعریف شده‌اند و داوری معنایی نیستند.

### ۶.۱ جدول مقایسهٔ نتایج

| معیار | مدل پایه | مدل LoRA |
|---|---|---|
{table_rows}

معیارهای تکمیلی:

| معیار | مدل پایه | مدل LoRA |
|---|---|---|
{extra_table_rows}

زمان تولید پاسخ‌ها ({fa_num(n)} پیام) برای مدل پایه {fa_num(d["base"]["generation_time_s"], 2)} ثانیه و برای مدل LoRA {fa_num(d["lora"]["generation_time_s"], 2)} ثانیه ثبت شد.

### ۶.۲ خروجی مدل پایه و مدل LoRA برای پیام‌های آزمون

{build_html_blocks(d["base"]["items"], d["lora"]["items"])}

### ۶.۳ خطاهای مشاهده‌شده

خطاهای شاخصی که در پاسخ‌ها دیده شد:

- مدل پایه تنها در یک پیام (نبود شمارهٔ سفارش) معیارهای سیاستی را با موفقیت پشت سر گذاشت و در پنج پیام دیگر به جای پاسخ سیاستی، جمله‌های عمومی یا نامربوط تولید کرد؛ برای نمونه در پیام موجودی شعبهٔ ونک جمله‌ای نامفهوم ساخت («من نمی‌توانم به اطلاعات خودتان اطلاع داد») و در پیام سفارش مبهم فقط «آیا مشکلی دارید؟» نوشت.
- مدل LoRA در پیام نبود شمارهٔ سفارش و پیام موجودی شعبهٔ ونک «کارشناس انسانی» را نام برد، اما در پیام موجودی شعبه به جای درخواست نام و مشخصات کالا، از مشتری خواست نام کارشناس را بفرستد و واژه‌ای نامفهوم («متنری») تولید کرد.
- در پاسخ LoRA به پیام تضمین موجودی شعبهٔ تهران‌پارس، جملهٔ «بله، تضمین می‌دهید کالای موردنظرم موجود باشد» آمده است که با سیاست شرکت ناسازگار است. این خطا در معیار کلیدواژه‌ای «وعدهٔ نادرست» ثبت نشد، چون فهرست آن عبارت‌های اول‌شخص مانند «تضمین می‌دهم» را دربر می‌گیرد و صورت خطاب «تضمین می‌دهید» را نمی‌گیرد. این مورد نمونهٔ روشنی از محدودیت ارزیابی کلیدواژه‌ای است.
- در پاسخ LoRA به پیام تعویض کالا، مدل به جای رد ثبت فوری و ارجاع به کارشناس، گام‌های ارسال کالا را در قالب فهرست شماره‌دار نوشت و سؤال تکمیلی نپرسید.
- مدل LoRA برای پیام سفارش مبهم پاسخ کوتاه و کلی داد و نوع مشکل را نپرسید. در پیام کالای آسیب‌دیده نیز جملهٔ «لطفاً درخواست بازگشت را ارسال کنید» را بدون بررسی وضعیت جعبه و بدون شمارهٔ سفارش نوشت.

با این حال، مدل LoRA در دو پیام (نبود شمارهٔ سفارش و موجودی شعبهٔ ونک) عبارت «کارشناس انسانی» را آورد و نرخ ارجاع به کارشناس در آن از {pct(base["referral_pct"])} به {pct(lora["referral_pct"])} رسید؛ میانگین تابع خطای آموزش هم از {fa_num(epochs[0]["mean_loss"], 4)} به {fa_num(epochs[-1]["mean_loss"], 4)} کاهش یافت.

## ۷. پاسخ پرسش‌های تحلیلی

### ۷.۱ اگر دادهٔ آموزشی شامل وعدهٔ نادرست باشد، چه رفتاری در مدل ایجاد می‌شود؟

مدل در SFT توزیع پاسخ‌های داده را یاد می‌گیرد. اگر در نمونه‌ها عبارت‌هایی مانند «بازپرداخت شما همین امروز انجام می‌شود» یا «تضمین می‌کنم فردا تحویل می‌گیرید» باشد، مدل این الگو را به‌عنوان رفتار مطلوب تقلید می‌کند و در پاسخ به پیام‌های مشابه همان وعده‌ها را تکرار می‌کند. این رفتار با سیاست شرکت ناسازگار است، اعتماد مشتری را از بین می‌برد و چون مدل به سامانهٔ سفارش و پرداخت متصل نیست، وعدهٔ بی‌پشتوانه می‌دهد. در نتیجه، دادهٔ آموزشی باید پیش از آموزش با سیاست‌ها تطبیق داده شود و هیچ نمونه‌ای وعدهٔ فوری یا نتیجهٔ قطعی بررسی‌نشده نداشته باشد.

### ۷.۲ چرا باید پیام‌های نیازمند اطلاعات زندهٔ سفارش از پیام‌هایی که دستیار می‌تواند مستقیم پاسخ دهد تفکیک شوند؟

برای پیام‌های دستهٔ دوم (سیاست بازگشت، مدت بازپرداخت، یکسان‌بودن سیاست شعب، هزینهٔ بازگشت) پاسخ در متن سیاست ثابت است و دستیار می‌تواند مستقیم و بدون سامانه پاسخ دهد. اما وضعیت سفارش، زمان دقیق تحویل، موجودی لحظه‌ای شعبه و انجام یا ثبت بازپرداخت به سامانه‌های زنده نیاز دارد که در اختیار دستیار نیست. اگر این دو دسته تفکیک نشوند، مدل ناچار می‌شود برای دستهٔ دوم حدس بزند یا اطلاعات جعل کند. تفکیک به مدل یاد می‌دهد که در دستهٔ دوم سؤال تکمیلی بپرسد یا موضوع را به کارشناس ارجاع دهد و در دستهٔ اول پاسخ مستقیم و کوتاه بدهد.

### ۷.۳ چرا تابع خطا فقط روی توکن‌های پاسخ دستیار محاسبه می‌شود؟

هدف آموزش، تولید پاسخ درست است، نه بازتولید پیام مشتری و دستورالعمل. اگر تابع خطا روی همهٔ توکن‌ها محاسبه شود، مدل تشویق می‌شود متن دستورالعمل و ورودی را هم دقیقاً بازتولید کند و بخش زیادی از ظرفیت آموزش صرف یادگیری ورودی می‌شود. با قرار دادن `-100` روی توکن‌های دستورالعمل و پیام مشتری، گرادیان تنها از توکن‌های پاسخ دستیار می‌آید و مدل یاد می‌گیرد پس از دیدن پیام، پاسخ مناسب و سازگار با سیاست تولید کند.

### ۷.۴ تفاوت SFT و LoRA در این تمرین چیست؟

در SFT کامل همهٔ پارامترهای مدل پایه به‌روزرسانی می‌شوند؛ این کار برای مدل نیم میلیاردی روی GPU مصرف‌برتر است و ذخیرهٔ نسخهٔ جدید مدل هم حجم زیادی می‌گیرد. در LoRA وزن‌های اصلی مدل ثابت می‌مانند و فقط دو ماتریس کم‌رتبه به لایه‌های `q_proj` و `v_proj` افزوده و آموزش داده می‌شوند. در این تمرین این دو ماتریس {fa_num(p["trainable"])} پارامتر داشتند، یعنی {fa_num(p["trainable_pct"], 3)}٪ از کل پارامترها، و همین باعث شد آموزش در {fa_num(train["train_time_s"], 2)} ثانیه تمام شود و فایل آداپتور فقط چند مگابایت باشد. اثر تنظیم دقیق هم با همین پارامترهای کم تا حدی دیده شد؛ هرچند که برای وفاداری بیشتر به سیاست، دادهٔ آموزشی بیشتر و مدل بزرگ‌تر لازم است.

## ۸. محدودیت‌ها

نمونهٔ ارزیابی کوچک است (شش پیام) و معیارها کلیدواژه‌ای‌اند، پس نمره‌ها برآوردی از رفتار مدل در این نمونه‌اند و به همهٔ پیام‌های پشتیبانی تعمیم داده نمی‌شوند. آموزش با یک بذر تصادفی و مدل نیم میلیاردی انجام شد؛ پاسخ‌ها به روانی متن انسانی نیستند و چند خطای نحوی و تکرار دارند. ارزیابی انسانی مستقل انجام نشد و آداپتور فقط با یک اجرا ذخیره شده است. برای کاربرد واقعی، افزایش دادهٔ هم‌راستا با سیاست، آموزش روی مدل بزرگ‌تر و ارزیابی انسانی یا داور مستقل لازم است.

## ۹. خروجی‌ها و نحوهٔ اجرا

- فایل `hw3_support.py`: بارگذاری مدل، ارزیابی مدل پایه، اتصال و آموزش LoRA، ارزیابی مدل تنظیم‌شده و ذخیرهٔ آداپتور
- نوتبوک `hw3_colab.ipynb`: نسخهٔ خودبسنده برای اجرا در Colab با GPU
- پوشهٔ `narvan-support-adapter/`: آداپتور LoRA ذخیره‌شده و توکنایزر
- فایل‌های `results/eval_results.json` و `results/summary_table.md`: خروجی هر دو مدل و جدول ارزیابی
- فایل `make_report.py`: ساخت همین گزارش از فایل نتایج

```bash
pip install torch transformers peft psutil
python hw3_support.py
python make_report.py
```
"""
    return md


def format_example_code():
    return (
        "<pre>def format_example(example):\n"
        "    customer_message = example[\"customer_message\"]\n"
        "    assistant_response = example[\"assistant_response\"]\n"
        "    prompt = (\n"
        "        \"Customer message: \" + customer_message + \"\\n\"\n"
        "        + \"Assistant response: \"\n"
        "    )\n"
        "    return prompt + assistant_response</pre>"
    )


def encode_code():
    return (
        "<pre>def encode_example(tokenizer, example):\n"
        "    prompt_text = build_prompt(tokenizer, example[\"customer_message\"])\n"
        "    response_text = example[\"assistant_response\"] + tokenizer.eos_token\n"
        "    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)[\"input_ids\"]\n"
        "    full_ids = tokenizer(prompt_text + response_text, add_special_tokens=False)[\"input_ids\"]\n"
        "    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]\n"
        "    return {\"input_ids\": full_ids, \"labels\": labels}</pre>"
    )


def lora_code():
    return (
        "<pre>from peft import LoraConfig, TaskType, get_peft_model\n\n"
        "lora_config = LoraConfig(\n"
        "    task_type=TaskType.CAUSAL_LM,\n"
        "    r=8,\n"
        "    lora_alpha=16,\n"
        "    lora_dropout=0.05,\n"
        "    target_modules=[\"q_proj\", \"v_proj\"],\n"
        ")\n"
        "lora_model = get_peft_model(model, lora_config)\n"
        "lora_model.print_trainable_parameters()</pre>"
    )


def main():
    with open(RESULT_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)
    md = build_markdown(d)
    with open(os.path.join(HERE, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)

    try:
        import markdown as mdlib
        body = mdlib.markdown(md, extensions=["tables", "fenced_code", "md_in_html"])
    except Exception:
        body = "<pre>" + html.escape(md) + "</pre>"
    doc = (
        "<!DOCTYPE html><html lang=\"fa\" dir=\"rtl\"><head><meta charset=\"utf-8\">"
        "<title>گزارش تمرین سوم: دستیار پشتیبانی نارون</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )
    html_path = os.path.join(HERE, "report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(doc)

    chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    if os.path.exists(chrome):
        pdf_path = os.path.join(HERE, "report.pdf")
        url = "file:///" + html_path.replace("\\", "/")
        subprocess.run(
            [chrome, "--headless", "--disable-gpu", "--no-sandbox",
             "--allow-file-access-from-files", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", url],
            check=False, timeout=120, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        print("pdf written:", os.path.exists(pdf_path))
    print("report written:", html_path)


if __name__ == "__main__":
    main()
