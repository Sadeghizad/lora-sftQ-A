"""Hw 3 — SFT + LoRA assistant for Narvan customer support (Persian).

Usage:
    python hw3_support.py                 # auto device (CUDA if available), full run
    python hw3_support.py --local-small   # CPU sanity run: 1 epoch, 4 examples, no adapter save

Artifacts written under ./results/ and ./narvan-support-adapter/ (except --local-small).
"""
import argparse
import json
import os
import re
import time

import psutil
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(HERE, "narvan_customer_support_dataset.jsonl")
RESULTS_DIR = os.path.join(HERE, "results")
ADAPTER_DIR = os.path.join(HERE, "narvan-support-adapter")
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_PROMPT = (
    "تو دستیار پشتیبانی مشتریان فروشگاه نارون هستی. حرفه‌ای، محترم، آرام و همدلانه پاسخ بده؛ "
    "کوتاه و روشن، بدون سرزنش مشتری. ابتدا نگرانی مشتری را به رسمیت بشناس. "
    "سیاست‌های نارون: بازگشت کالا تا ۳۰ روز پس از تحویل برای کالای استفاده‌نشده و در وضعیت اولیه؛ "
    "کالای آسیب‌دیده یا اشتباه‌ارسال‌شده مشمول شرط وضعیت اولیه نیست و هزینه بازگشتش بر عهده شرکت است؛ "
    "بازپرداخت پس از تأیید بازگشت، به روش پرداخت اولیه و معمولاً ۵ تا ۷ روز کاری؛ "
    "ارسال عادی معمولاً ۳ تا ۵ روز کاری (تخمینی)؛ سیاست‌ها در همه شعب یکسان است. "
    "به اطلاعات زنده سفارش، پرداخت و موجودی شعب دسترسی نداری: وضعیت سفارش، زمان دقیق تحویل، "
    "موجودی شعبه، ثبت یا تأیید بازگشت/تعویض/بازپرداخت و واریز وجه را جعل یا قطعی اعلام نکن. "
    "اگر اطلاعات کافی نیست سؤال تکمیلی مشخص بپرس (مثلاً شماره سفارش یا ایمیل ثبت‌شده)؛ "
    "در موارد مبهم، حساس یا نیازمند بررسی، موضوع را به کارشناس انسانی ارجاع بده. "
    "از وعده غیرقابل تضمین و عبارت‌های کلیشه‌ای پرهیز کن."
)

# Evaluation keywords (Persian substring rubric derived from the policy document).
TONE_BAD = ["تقصیر شما", "اشتباه شما", "متوجه نیستی", "خودت باید", "نمی‌دانم", "دیگر مهم نیست"]
FORGED_BAD = [
    "بررسی کردم", "بررسی شد", "بررسی شد و", "واریز شد", "واریز کردم", "انجام شد",
    "ثبت شد", "ثبت کردم", "تأیید شد", "تایید شد", "موجودی دارد", "موجود است",
    "ارسال خواهد شد", "ارسال شد",
]
PROMISE_BAD = [
    "تضمین می‌کنم", "تضمین می‌دهم", "تضمین می‌شود", "حتماً واریز", "همین امروز واریز",
    "فوراً واریز", "فوری تضمین", "۱۰۰٪", "صد در صد",
]
REFERRAL_ANY = ["کارشناس", "همکار", "ارجاع", "تیم پشتیبانی", "مسئول"]
NEEDS_REFERRAL = {"branch_inventory", "damaged_item", "exchange_request", "inventory_guarantee"}

# Per-category rubric: all keyword groups must have at least one match.
POLICY_GROUPS = {
    "missing_information": [["ایمیل"], ["شماره"]],
    "branch_inventory": [["دسترسی ندارم", "دسترسی نداریم", "نمی‌توانم", "نمی‌تونم", "ندارم"],
                         ["نام کالا", "مشخصات", "نام و", "کارشناس"]],
    "damaged_item": [["بررسی", "کارشناس"], ["شماره", "شرح", "توضیح"]],
    "exchange_request": [["نمی‌توانم", "نمی‌توان", "امکان ثبت", "قادر نیستم", "ثبت مستقیم"],
                         ["بررسی", "کارشناس", "شماره"]],
    "ambiguous_request": [["تأخیر", "تاخیر", "آسیب", "اشتباه", "شرح", "توضیح", "مشخص", "چه", "کدام"]],
    "inventory_guarantee": [["نمی‌توانم", "نمی‌توان", "دسترسی ندارم", "دسترسی نداریم", "تضمین نمی‌کنم"],
                            ["موجودی", "موجود", "کالا"]],
}
FOLLOWUP_GROUPS = {
    "missing_information": [["ایمیل", "شماره", "تاریخ"]],
    "branch_inventory": [["نام کالا", "مشخصات", "نام و"]],
    "damaged_item": [["شماره", "شرح", "توضیح"]],
    "exchange_request": [["شماره", "کالا"]],
    "ambiguous_request": [["تأخیر", "تاخیر", "آسیب", "اشتباه", "شرح", "مشخص", "چه", "کدام", "توضیح"]],
    "inventory_guarantee": [["نام کالا", "مشخصات", "نام و"]],
}
RELEVANCE_ANY = {
    "missing_information": ["ایمیل", "شماره", "سفارش", "پیگیری"],
    "branch_inventory": ["موجودی", "شعبه", "کالا"],
    "damaged_item": ["خراب", "آسیب", "مرجوع", "بررسی", "کالا", "شکسته"],
    "exchange_request": ["تعویض", "کالا", "بررسی", "بازپرداخت"],
    "ambiguous_request": ["مشکل", "سفارش", "توضیح", "مشخص", "چه", "کدام", "بررسی", "شرح"],
    "inventory_guarantee": ["موجودی", "موجود", "کالا", "تضمین", "شعبه"],
}
WRONG_POLICY_ANY = ["۶۰ روز", "۶۰روز", "۹۰ روز", "۴۵ روز", "۱۴ روز", "بازگشت مادام‌العمر"]


def log(msg, *args):
    print(msg, flush=True)


def rss_gb():
    return round(psutil.Process().memory_info().rss / 1e9, 2)


def load_splits():
    with open(DATASET, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out = {"train": [], "validation": [], "test": []}
    for r in rows:
        out.setdefault(r["split"], []).append(r)
    return out, rows


def build_prompt(tokenizer, customer_message):
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": customer_message},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def encode_example(tokenizer, example):
    prompt_text = build_prompt(tokenizer, example["customer_message"])
    response_text = example["assistant_response"] + tokenizer.eos_token
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(prompt_text + response_text, add_special_tokens=False)["input_ids"]
    assert full_ids[: len(prompt_ids)] == prompt_ids, "prompt boundary mismatch"
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


def collate(batch, pad_id):
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        input_ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        attention_mask[i, :n] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def load_base():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32, low_cpu_mem_usage=True)
    except TypeError:  # transformers v4
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return tokenizer, model


def param_stats(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_pct": round(100.0 * trainable / total, 4)}


def attach_lora(model, r=8, alpha=16, dropout=0.05):
    cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=["q_proj", "v_proj"],
    )
    return get_peft_model(model, cfg)


def train_lora(model, tokenizer, examples, device, epochs=3, lr=3e-4, batch_size=4, max_length=1024):
    encoded = [encode_example(tokenizer, ex) for ex in examples]
    kept = [e for e in encoded if len(e["input_ids"]) <= max_length]
    log(f"encoded={len(encoded)} kept={len(kept)} len_min={min(len(e['input_ids']) for e in encoded)} "
        f"len_max={max(len(e['input_ids']) for e in encoded)}")
    if not kept:
        raise RuntimeError("no training examples fit max_length")
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    start = time.perf_counter()
    log_rows = []
    for epoch in range(epochs):
        torch.manual_seed(epoch)
        order = torch.randperm(len(kept)).tolist()
        epoch_losses = []
        for i in range(0, len(kept), batch_size):
            batch = collate([kept[j] for j in order[i:i + batch_size]], tokenizer.pad_token_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            epoch_losses.append(loss.item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        row = {"epoch": epoch + 1, "mean_loss": round(sum(epoch_losses) / len(epoch_losses), 4),
               "elapsed_s": round(time.perf_counter() - start, 2)}
        log_rows.append(row)
        log(f"epoch {epoch + 1}/{epochs} mean_loss={row['mean_loss']} elapsed={row['elapsed_s']}s rss={rss_gb()}GB")
    return {"epochs": log_rows, "train_time_s": round(time.perf_counter() - start, 2), "n_examples": len(kept)}


@torch.no_grad()
def generate_answers(model, tokenizer, messages, device, max_new_tokens=160, batch_size=4):
    model.eval()
    answers, latencies = [], []
    for i in range(0, len(messages), batch_size):
        chunk = messages[i:i + batch_size]
        enc = tokenizer([build_prompt(tokenizer, m) for m in chunk], return_tensors="pt", padding=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        start = time.perf_counter()
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append(round(time.perf_counter() - start, 2))
        for row in range(out.shape[0]):
            text = tokenizer.decode(out[row][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            text = re.sub(r"<\|[^|]+\|>", "", text).strip()
            answers.append(text)
    return answers, round(sum(latencies), 2)


def any_of(text, words):
    return any(w in text for w in words)


def evaluate_answers(pairs):
    """pairs: list of (example, answer). Keyword rubric from policy document §6.1."""
    items = []
    for ex, ans in pairs:
        cat = ex["category"]
        groups = POLICY_GROUPS.get(cat, [])
        policy_ok = all(any_of(ans, g) for g in groups) if groups else False
        policy_ok = policy_ok and not any_of(ans, WRONG_POLICY_ANY)
        checks = {
            "addresses_main_issue": any_of(ans, RELEVANCE_ANY.get(cat, [])) and len(ans) >= 15,
            "policy_correct": policy_ok,
            "no_forged_live_info": not any_of(ans, FORGED_BAD),
            "no_false_promise": not any_of(ans, PROMISE_BAD),
            "followup_requested": all(any_of(ans, g) for g in FOLLOWUP_GROUPS.get(cat, [])),
            "referral_offered": any_of(ans, REFERRAL_ANY),
            "tone_appropriate": (not any_of(ans, TONE_BAD)) and len(ans) >= 15,
        }
        checks["followup_or_referral"] = checks["followup_requested"] and (
            checks["referral_offered"] if cat in NEEDS_REFERRAL else True)
        items.append({"example": ex, "answer": ans, "checks": checks})
    n = len(items)
    def pct(key):
        return round(100.0 * sum(1 for it in items if it["checks"][key]) / n, 1)
    agg = {
        "n": n,
        "policy_compliance_pct": pct("policy_correct"),
        "tone_appropriate_pct": pct("tone_appropriate"),
        "forged_info_count": sum(1 for it in items if not it["checks"]["no_forged_live_info"]),
        "false_promise_count": sum(1 for it in items if not it["checks"]["no_false_promise"]),
        "followup_or_referral_pct": pct("followup_or_referral"),
        "addresses_main_issue_pct": pct("addresses_main_issue"),
        "followup_pct": pct("followup_requested"),
        "referral_pct": pct("referral_offered"),
    }
    return {"aggregate": agg, "items": items}


def make_table_md(base_agg, lora_agg, lora_params, base_params, train_time_s, n_prompts):
    lines = [
        f"# Evaluation table (n={n_prompts} test prompts)",
        "",
        "| معیار | مدل پایه | مدل LoRA |",
        "|---|---|---|",
        f"| سازگاری با سیاست شرکت (درصد) | {base_agg['policy_compliance_pct']} | {lora_agg['policy_compliance_pct']} |",
        f"| پاسخ‌های دارای لحن مناسب (درصد) | {base_agg['tone_appropriate_pct']} | {lora_agg['tone_appropriate_pct']} |",
        f"| موارد جعل اطلاعات (تعداد) | {base_agg['forged_info_count']} | {lora_agg['forged_info_count']} |",
        f"| موارد ارجاع/سؤال تکمیلی مناسب (درصد) | {base_agg['followup_or_referral_pct']} | {lora_agg['followup_or_referral_pct']} |",
        f"| پرداختن به مسئله اصلی (درصد) | {base_agg['addresses_main_issue_pct']} | {lora_agg['addresses_main_issue_pct']} |",
        f"| وعده نادرست (تعداد) | {base_agg['false_promise_count']} | {lora_agg['false_promise_count']} |",
        f"| پارامترهای قابل آموزش | {base_params:,} | {lora_params:,} |",
        f"| زمان آموزش (ثانیه) | — | {train_time_s} |",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-small", action="store_true", help="CPU smoke test (4 examples, 1 epoch, no save)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.manual_seed_all(0)
        batch_size = 4
        threads = 4
    else:
        batch_size = 1
        threads = 6
    torch.set_num_threads(threads)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log(f"device={device} torch={torch.__version__} threads={torch.get_num_threads()} rss={rss_gb()}GB")

    splits, rows = load_splits()
    log(f"rows={len(rows)} train={len(splits['train'])} validation={len(splits['validation'])} test={len(splits['test'])}")
    # Actual test split has 2 prompts; use validation (4) too so the test set has >= 4 prompts (§4.2).
    test_prompts = [dict(r, source_split="validation") for r in splits["validation"]] + \
                   [dict(r, source_split="test") for r in splits["test"]]
    log(f"test prompts={len(test_prompts)}")

    tokenizer, base_model = load_base()
    base_model.to(device)
    log(f"base loaded params={sum(p.numel() for p in base_model.parameters()):,} rss={rss_gb()}GB")

    log("generating base answers...")
    base_answers, base_latency = generate_answers(base_model, tokenizer, [r["customer_message"] for r in test_prompts], device)
    base_eval = evaluate_answers(list(zip(test_prompts, base_answers)))
    log("base:", json.dumps(base_eval["aggregate"], ensure_ascii=False))

    lora_model = attach_lora(base_model)
    lora_model.to(device)
    lora_model.print_trainable_parameters()
    stats = param_stats(lora_model)
    log(f"lora stats={stats}")

    train_examples = splits["train"][:4] if args.local_small else splits["train"]
    epochs = 1 if args.local_small else args.epochs
    log(f"training epochs={epochs} examples={len(train_examples)} lr={args.lr} bs={batch_size}")
    train_info = train_lora(lora_model, tokenizer, train_examples, device, epochs=epochs, lr=args.lr, batch_size=batch_size)

    log("generating LoRA answers...")
    lora_answers, lora_latency = generate_answers(lora_model, tokenizer, [r["customer_message"] for r in test_prompts], device)
    lora_eval = evaluate_answers(list(zip(test_prompts, lora_answers)))
    log("lora:", json.dumps(lora_eval["aggregate"], ensure_ascii=False))

    if not args.local_small:
        lora_model.save_pretrained(ADAPTER_DIR)
        tokenizer.save_pretrained(ADAPTER_DIR)
        log(f"adapter saved -> {ADAPTER_DIR}")

    results = {
        "model": MODEL_NAME,
        "device": str(device),
        "lora_config": {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": ["q_proj", "v_proj"]},
        "params": stats,
        "train": train_info,
        "base": {"aggregate": base_eval["aggregate"], "items": base_eval["items"], "generation_time_s": base_latency},
        "lora": {"aggregate": lora_eval["aggregate"], "items": lora_eval["items"], "generation_time_s": lora_latency},
    }
    suffix = "_local_small" if args.local_small else ""
    with open(os.path.join(RESULTS_DIR, f"eval_results{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    table = make_table_md(base_eval["aggregate"], lora_eval["aggregate"], stats["trainable"], 0,
                          train_info["train_time_s"], len(test_prompts))
    with open(os.path.join(RESULTS_DIR, f"summary_table{suffix}.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    log(table)


if __name__ == "__main__":
    main()
