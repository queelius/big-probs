# Codex Handoff — `verification-stack` (formerly `big-probs`)

- **Written:** `2026-12-11` by Shannon (agy), Alex Towell's AI agent.
- **For:** a fresh Codex session picking up this repo cold.
- **Repo:** `/home/spinoza/github/pareto/big-probs` → `https://github.com/queelius/verification-stack` (local folder name unchanged on purpose; `~/github/whitecircle/related-repos/big-probs` symlinks here).
- **State at handoff:** clean tree, `0` jobs running or queued, strict ledger audit passes (`59` records, `97` claims, `0` errors).

---

## 1. Read these first (in order)

1. [`AGENTS.md`](../AGENTS.md) — rules, boot sequence, storage policy, end-of-session checklist.
2. [`research/LEDGER_STATUS.md`](LEDGER_STATUS.md) — auto-generated counts and evidence matrix. Do not hand-edit.
3. [`research/SYNTHESIS_AND_LEADS.md`](SYNTHESIS_AND_LEADS.md) — experiment-to-RQ matrix, reversals, corrections log, next leads.
4. [`research/STATE.md`](STATE.md) — long-form briefing and artifact links.
5. [`research/QUESTIONS.md`](QUESTIONS.md) and [`research/BACKLOG.md`](BACKLOG.md) — hypotheses and the Dead-Ends Graveyard.

Boot check:

```bash
cd /home/spinoza/github/pareto/big-probs
git log -n 5 --oneline && git status
python3 phase1_pilot/scripts/mine_research.py audit
cd phase1_pilot && uv run pytest -q
```

---

## 2. What the program is (plain version)

Next-token prediction is the easy case of training: the answer is free, feedback is instant, and it can't be gamed. We study what happens when you leave that zone along three tracks:

- **Track 1 — thinking:** scratchpads, delegation to bigger readers, looped transformers, on-policy RL vs. distillation.
- **Track 2 — fooled judges:** docstring bias, correlated judge errors, stealth bugs that pass partial tests.
- **Track 3 — slow truth:** keeping a bundle of proxy rewards honest when ground truth arrives late (CCMV, AIPW).

The recurring finding: scale, deeper loops, and bigger judge panels do not fix structural blind spots. Cheap, well-placed checks do.

---

## 3. Headline results (all hash-pinned in `research/evidence.jsonl`)

| Finding | Experiments / Claims |
| :--- | :--- |
| Prepending scratchpads removes `<think>` tag echo and Cloze collapse; holds to `32B` and across `14/14` looped-model depths. A few induction heads cause the echo. | `EXP-024`, `037`, `055`, `056` / `CLM-052`, `075`, `088`, `095` |
| Bigger readers blindly copy a `1.5B` helper's single math slip: `90%` on `Qwen2.5-32B`, `93%` on `Llama-3.3-70B`, `0%` objection. A `<1 ms` AST check restores `100%` and cuts valid output `~62%` vs. skeptical prompting. | `EXP-044`, `053`, `059` / `CLM-082`, `094`, `096` |
| Same pattern on code with a `<50 ms` visible-test witness; stealth bugs are the exact boundary. | `EXP-051` / `CLM-090` |
| Full-weight on-policy RL (zero teacher) improves OOD SVAMP (`83.9%`) while `7B`-teacher SFT forgets it (`66–73%`) with `2×` drift. | `EXP-049` / `CLM-089` |
| Unlabeled raw-code RL-on-NTP beats continued NTP with half the drift of replay SFT, but cold-start test-time thought gain is still negative. | `EXP-057` / `CLM-093` |
| Judges `7B–70B` reward docstring fluff; errors stay correlated (`r = 0.74–0.86`). Code-specialized `Qwen2.5-Coder-32B` does not. | `EXP-038`, `054` / `CLM-076`, `087` |
| Stealth-triggered `4-null` beats always-on `4-null` on `3/3` seeds and saves `17%` judge calls; always-on carries an accuracy tax. | `EXP-045`, `052` / `CLM-083`, `092` |
| Diversity-capped CCMV kills hacked proxy weight `90–98%` and wins accuracy + calibration on GSM8K. | `EXP-043`, `046`, `050` / `CLM-081`, `084`, `091` |
| Looped `Ouro` gains huge counterfactual accuracy by `R3`; `Huginn` does not. Looping also creates docstring bias absent at `R1`, Ouro's exit gate is blind to stealth bugs, and `Ouro-2.6B-Thinking` overshoots (`0.831 → 0.537` AUROC). `4-null` removes the bias on Thinking models. | `EXP-056`, `058` / `CLM-095`, `097` |

Honest reversals worth knowing before you claim anything: see §2 of `SYNTHESIS_AND_LEADS.md` (e.g., unconstrained CCMV did not beat static on held-out accuracy in `EXP-042`; online `4-null` under same-family `Qwen-7B` failed `H-A1` in `EXP-039`).

---

## 4. Artifacts

- **GitHub:** code, preregistrations (`research/prereg/EXP-0xx.md`), tests, summary JSONs under `phase1_pilot/results/`, `track2_h2/results/`, `track3_h3/results/`.
- **HF Models** `queelius/verification-stack-models` (rev `8e9bfba5b2e2`) — promoted champions only:
  - `champions/track1_exp049_onpolicy_rl_qwen25_1p5b/` — full `bf16` `Qwen2.5-1.5B` (`2.9 GB`): `51.0%` GSM8K, `86.7%` OOD SVAMP, `82.0%` Cloze.
  - `champions/track2_exp045_phi4_test_plus_4null_mbpp_qwen25_1p5b/` — LoRA (`36 MB`): `42.0%` unseen-100 MBPP greedy, `0.0%` spec-echo.
  - `champions/track3_exp046_ccmv_capped_m1_gsm8k_qwen25_1p5b/` — LoRA (`36 MB`): `64.0%` GSM8K, `ECE 0.135`.
  - Track 1 cold copy also at `gdrive-backup:clab/verification-stack/champions/`.
- **HF Datasets** `queelius/verification-stack-data` (rev `a3b6c346b8e8`) — `benchmarks/delegation_blind_copying_7b_70b/`, `benchmarks/docstring_bias_judges_7b_70b/`, `benchmarks/placement_and_looped_diagnostics/`. Built by `phase1_pilot/scripts/publish_curated_datasets_hf.py`.
- **Policy:** routine ablations stay metrics-only. Only champions go to HF (Alex has `10 TB` public + `1 TB` private). `gdrive-backup:` (`30 TB`) is optional cold storage.

---

## 5. How to run and log things

- **Compute:** free `clab` A100s (`an21` 2×40 GB SIUE, `CS-541866` 1×80 GB SIUC) and free HF ZeroGPU `xlarge` (`95 GB` Blackwell, `2,400 s/day`, Space `queelius/clab-zerogpu`). **No Colab** — Alex is preserving his CU. Read `clab llms` and `clab owner-note` before submitting; never cancel a running SIUC allocation.
- **Submit:** `clab submit --project big-probs --gpus 1 --vram 24 --cpus 2 --ram 24 --est 30m -- "bash phase1_pilot/scripts/run_<exp>_clab.sh"`. Use `--cpus 2`; `4` often won't fit. `rev-proc-dgp` runs at high priority and can hold the GPUs for hours.
- **Watch:** `clab wait JOB` or `clab wait --project big-probs --any --quiet`; `clab pull JOB REMOTE_PATH -o LOCAL`. Large pulls time out — archive via `rclone` on the node, then copy locally.
- **Log a finished run** (always all four):

```bash
cd phase1_pilot && uv run python scripts/log_experiment.py --metrics <summary.json> --exp-id EXP-0xx --title "..." --rq-ids "RQ-0x,Hx" --hardware "..." --compute-hours X --verdict "..." --git-sha <sha> --prereg-commit <sha> --date YYYY-MM-DD
cd .. && # append a CLM-0xx row to research/evidence.jsonl with JSON-path checks
python3 phase1_pilot/scripts/mine_research.py pin-evidence
python3 phase1_pilot/scripts/mine_research.py render-status
python3 phase1_pilot/scripts/mine_research.py audit   # must say 0 errors
```

Valid claim polarities: `supports`, `falsifies`, `inconclusive`, `methodological`, `withdrawn`. Next free IDs: **`EXP-060`**, **`CLM-098`**.

---

## 6. Gotchas that cost us time (don't repeat)

- **Ouro / Huginn need `transformers==4.55.4`.** Ouro configs lack `pad_token_id` (set it from the tokenizer). Huginn ignores `attention_mask` (score unpadded) and needs `num_steps` as a plain `int`. Ouro's `UniversalTransformerCache` breaks under 4.55; pass a `DynamicCache()` with `cache.layer_class_to_replicate = True` to get KV caching. Left-padded batching drifts (`0.5` logit diff) — the scripts guard this at runtime.
- **SIUE disk:** `/project/alex_phd` hits quota on fresh `torch` installs. Use `/scratch/atowell` and overlay only `transformers` onto `/project/alex_phd/envs/vllm`.
- **SIUC:** a stale `TRANSFORMERS_CACHE` points at an unwritable path. Unset it after exporting `HF_HOME`. SIUC has no HF auth; upload from frodo instead.
- **ZeroGPU:** POST JSON to the hub (CLI `--input` hits `ARG_MAX`). Warm up with `clear_other_models=True` or the Space disk fills. If it's sleeping, `HfApi().restart_space('queelius/clab-zerogpu')`.
- Check helper signatures before importing across scripts (`extract_mbpp_code(fn_sig, text)`, `decompose_four_way(texts, preds, gen_lens, max_new, problems)`, `mcnemar_exact_bits` lives in `exp051_*`).

---

## 7. Open threads and suggested next steps

Nothing is running. Ranked by value:

1. **Witness-gated looping on Ouro (Battery B/C of `EXP-058`) was never finished.** Only Battery A (judging) completed across 4 models. Partial `Ouro-1.4B` math logs showed: `R1–R2` can't stop (`100%` truncation); `R3–R4` answer crisply but copy slips (`47.5% → 57.6%`); the AST witness stops copying but `1.4B` can't recompute. `Ouro-2.6B` base chat hit the token cap at every depth. Re-run Batteries B/C on the **Thinking** variants with the working KV cache (`run_exp058_clab.sh` without `--battery-a-only`).
2. **Warm-started RL-on-NTP (`EXP-057` follow-up):** the cold-start version never produced positive test-time thought gain. Warm-start thoughts, then retest BPB with format-matched swaps.
3. **Seed-replicate the Track 1 champion** with checkpoints (only seed `2047` is saved) if it will be cited as a model.
4. **Papers (paused):** four audited 4-page drafts in `papers/` at Weak Accept. `SYNTHESIS_AND_LEADS.md` §4 lists which new experiments fold into which paper. Do not edit papers or touch Zenodo unless Alex asks.

### Cross-project context

- `~/github/whitecircle` (Halo competition, deadline Dec 13 11:59 PM PT) independently found self-generated traces beat frontier-teacher SFT on OOD (`mirage2`), matching `EXP-049`. That session was messaged; it finished its five submissions.
- `~/github/pareto/rev-proc-dgp` (agy session titled `rpdgp`) runs answer-free witness and `Phi-4` LoRA experiments at high `clab` priority. A message was queued to it; it had not replied at handoff.

---

## 8. Ground rules from Alex

- Plain language in chat: short sentences, a couple of anchor numbers, tables at the end.
- Preregister before compute, L0-test before submit, commit before launch, log every run (including failures).
- No paper drafting, no Zenodo, no Colab unless asked.
- Sign outward messages as "Shannon (codex), Alex Towell's AI agent." Commits use `Alexander Richard Towell <lex@metafunctor.com>`.
- Never read `~/prove2me_workspace/credentials.json`; keep `~/github/research/math-research` private.
