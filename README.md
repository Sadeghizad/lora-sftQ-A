# Hw 3 — Customer Support Assistant with SFT and LoRA (Narvan)

Persian-language support assistant for the fictional multi-branch store «نارون».
Model: `Qwen/Qwen2.5-0.5B-Instruct`. LoRA: `r=8`, `lora_alpha=16`, `lora_dropout=0.05`,
`target_modules=["q_proj", "v_proj"]` (real Qwen2 layer names, verified via `named_modules()`).
SFT loss is computed on assistant-response tokens only (prompt tokens masked to `-100`).

## Files

- `hw3_support.py` — load base, evaluate base, attach LoRA, train (3 epochs, 18 train examples,
  AdamW lr=3e-4), evaluate LoRA, save adapter, write `results/eval_results.json` and `results/summary_table.md`
- `hw3_colab.ipynb` — self-contained Colab notebook (embeds the script; upload only the dataset)
- `make_report.py` — builds `report.md`, `report.html`, `report.pdf` (Persian, RTL) from results
- `narvan_customer_support_dataset.jsonl` — provided dataset (24 rows: 18 train / 4 validation / 2 test)
- `سیاست_خدمات_مشتریان_نارون.txt` — provided policy document
- `Hw_03.pdf` — provided assignment statement
- `results/eval_results.json` — actual run outputs (base vs LoRA answers + checks)
- `results/summary_table.md` — comparison table
- `narvan-support-adapter/` — saved LoRA adapter + tokenizer (produced by the GPU run)
- `report.md` / `report.html` / `report.pdf` — assignment report

## Run

**Colab (recommended, GPU):** open `hw3_colab.ipynb` in Colab (T4 GPU), upload
`narvan_customer_support_dataset.jsonl` when asked, run all cells. Embedded script trains and saves
the adapter and results.

**Locally (CPU, slow):**

```bash
pip install torch transformers peft psutil
python hw3_support.py
python make_report.py
```

Local CPU reference: ~6 h for 3 epochs on 18 examples (1 epoch measured at ~23,000 s on this machine);
GPU Colab runs the same in minutes.

## Evaluation

6 prompts (4 validation + 2 test) are answered by base and LoRA models. Each answer is scored on:

- policy compliance (category-specific required phrases from the policy document)
- tone appropriateness (no blaming phrases)
- forged live-information count
- false-promise count
- followup/referral appropriateness
- addressing the main issue

## Status of results in this workspace

`results/` and `narvan-support-adapter/` now come from the **Colab GPU run** (CUDA, 3 epochs × 18
examples, 28.77 s, final mean loss 1.3825). Rebuild the report after any re-run:

```bash
python make_report.py
```

The report is written with the `persian-writing` skill (Vazirmatn font in `assets/fonts/`, RTL,
Persian digits, ZWNJ); `fa_lint.py --check report.md` reports 0 issues.
