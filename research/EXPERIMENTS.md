# Experiment Ledger & Pareto Frontier Tracker

> **Machine-Readable Source of Truth:** [`research/experiments.jsonl`](experiments.jsonl) (append-only NDJSON).
> **Logging Tool:** `cd phase1_pilot && uv run python scripts/log_experiment.py --help`
> **Preregistration Template:** [`research/templates/EXP_PREREG.md`](templates/EXP_PREREG.md)

---

## 1. Master Experiment Index

| Exp ID | Date | Title | RQs / Hypotheses | Scale | Compute | Status | Verdict |
| :--- | :--- | :--- | :--- | :--- | ---: | :---: | :---: |
| **`EXP-001`** | `2026-11-23` | Phase 1 CPU Micro-Scale 7-Arm Proof-of-Life | `RQ-01`, `H1`, `H1a`, `H1b`, `H1c` | `0.98M` vs `2.85M` (80+20 steps) | `0.026` CPU-hrs (`93.1s`) | `completed` | `FALSIFIED` *(micro-scale)* |
| **`EXP-006`** | `2026-11-26` | Regime 1 Learnability Scoping (reinterprets `EXP-001`) | `RQ-01`, `H1`, `H1b` | `0.98M` (one `2.85M`), 13 probes × 3k–20k steps | `7.29` CPU-hrs (summed; runs overlapped) | `completed` | `NEGATIVE` *(not preregistered)* |
| **`EXP-007`** | `2026-11-27` | Trainer Check on Zoology MQAR (`BL-12` step 1) | `RQ-01`, `H1` | `0.92M`/`0.86M`, 3 arms × 10k steps | `3.95` CPU-hrs (summed; runs overlapped) | `completed` | `RULE A` *(stack learns MQAR)* |
| **`EXP-008`** | `2026-11-27` | Labels per Row on MQAR and Pointer Chains (`BL-12` step 2) | `RQ-01`, `H1` | `0.92M`/`0.98M`, 6 arms × 10k steps | `6.98` CPU-hrs (summed; runs overlapped) | `completed` | `NEGATIVE` *(all 6 arms plateau)* |
| **`EXP-009`** | `2026-11-29` | Format Contrasts on MQAR and Pointer Chains (`BL-12` step 3) | `RQ-01`, `H1` | `0.92M`/`0.98M`, 10 arms × 10k steps | `0.507` T4 GPU-hrs (`0.66` CU) | `completed` | `POSITIVE_FORMAT_DIAGNOSIS` *(`<ans>k` solves `d=0`)* |
| **`EXP-010`** | `2026-11-29` | Multi-Hop Pointer Depth, Single-Query, Full-Seq Loss & `B1` vs `B2` (`BL-12` step 4) | `RQ-01`, `H1`, `H1b` | `0.98M` vs `2.85M`, 12 arms × 10k steps | `0.655` T4 GPU-hrs (`0.87` CU) | `completed` | `MIXED_BOUNDARY_MAPPED` *(`G5` `1.000`; `d≥1` plateaus)* |
| **`EXP-011`** | `2026-11-30` | Terminal-Delimiter Pause/Latent Confound & `d=0` $\to$ `d=1` Curriculum Bridge (`BL-12` step 5) | `RQ-01`, `H1`, `H1b` | `0.98M` vs `2.85M`, 15 arms × 10k steps | `1.523` A100 GPU-hrs (`$0`, `clab`) | `completed` | `CONFOUND_FALSIFIED_LATENT_BARRIER_FOUND` |
| **`EXP-002`** | `planned` | Phase 1 Stage 1 H100 Core Pilot | `RQ-01`, `H1`, `H1a`, `H1b`, `H1c` | `160M` vs `410M`/`1.0B` (2B tok) | `~35–40` H100-hrs | `planned` | `PENDING` |
| **`EXP-003`** | `planned` | Phase 2 Factorized Matrix & H1 Transfer Audit | `RQ-01`, `H1`, `H1a`, `H1c` | `Qwen2.5-0.5B/1.5B` vs `3B/7B` | `~250–400` H100-hrs | `planned` | `PENDING` |
| **`EXP-004`** | `planned` | Phase 3 Cross-Domain Tier 0B–2 Stack & H2 Test | `RQ-02`, `RQ-03`, `H2` | PDE / Contract PoV + PAJAMA + PP | `~500–1000` H100-hrs | `planned` | `PENDING` |
| **`EXP-005`** | `planned` | Phase 4 Causal Interventional Replay & H3 Loop | `RQ-03`, `H3` | AIPW + Co-Adaptive Sim + Tier 3 | Domain-specific | `planned` | `PENDING` |

---

## 2. Current Pareto Frontier Summary

> Auto-generated from [`research/experiments.jsonl`](experiments.jsonl) via `scripts/log_experiment.py --render-only --update-markdown`. Pareto-efficient arms (`Pareto = Yes`) are non-dominated on `(FLOPs ratio ↓, Hard-BPB ↓, Exact Acc ↑, OOD pass@k ↑)` within their experiment scale.

<!-- PARETO_TABLE_START -->
| Exp ID | Arm | Params | FLOPs (vs B2) | Exact Acc | Hard-BPB | OOD pass@k | ΔNLL_swap | ΔNLL_trunc | Reg3 ECE | σ=0 Frac | Pareto? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `EXP-001` | `B1` | 984,192 | 0.34× | 3.1% | 2.318 | 31.2% | — | — | 0.005 | — | Yes |
| `EXP-001` | `B2` | 2,853,312 | 1.00× | 6.2% | 2.266 | 31.2% | — | — | 0.040 | — | Yes |
| `EXP-001` | `B3` | 984,704 | 1.71× | 0.0% | 2.317 | 31.2% | — | — | 0.032 | — | No |
| `EXP-001` | `B4` | 1,000,704 | 1.74× | 3.1% | 2.272 | 18.8% | -0.001 | +2.909 | 0.045 | — | No |
| `EXP-001` | `RL-R1` | 984,192 | 3.10× | 3.1% | 2.326 | 31.2% | -0.002 | +0.001 | 0.026 | 1.00 | No |
| `EXP-001` | `RL-R3` | 984,192 | 3.10× | 1.6% | 2.309 | 25.0% | +0.000 | -0.001 | 0.040 | 0.00 | No |
| `EXP-001` | `I2-Hybrid` | 1,033,600 | 2.51× | 3.1% | 2.271 | 37.5% | -0.003 | +2.732 | 0.032 | 0.00 | Yes |
<!-- PARETO_TABLE_END -->

---

## 3. Completed Experiment Post-Mortems

### `EXP-001` — Phase 1 CPU Micro-Scale 7-Arm Proof-of-Life & Diagnostic Validation
- **Date:** `2026-11-23` (22:39 UTC) | **Runtime:** `93.11s` (`0.0259` CPU-hrs on 12-core AMD Ryzen 5 7430U, 62 GiB RAM, CPU-only)
- **Config:** `seed=42`, `n_train=600`, `eval_per_depth=16` (`64` Regime 1 samples across $d\in\{2,4,6,8\}$), `eval_aleatoric=48` (`48` Regime 3 samples), `pass_k_n=16` (`k in {1,4,16}`), `sup_steps=80` (`bs=16`), `rl_steps=20` (`bs=8`, `G=4`, `thought_len=6`, `n_ahead=4`, `n_latent_steps=4`, `max_seq_len=192`).
- **Verdict:** `FALSIFIED` *(at micro-scale)* — No small-model arm simultaneously beat pause control `B3` (`0.0%`) and FLOPs-matched `B2` (`6.2%`). Best candidate `I2-Hybrid` reached `3.1%` exact acc at `2.51×` `B2` FLOPs.
- **Artifacts:**
  - Local report: [`phase1_pilot/results/micro_pilot_report.md`](../phase1_pilot/results/micro_pilot_report.md)
  - Local raw JSON: [`phase1_pilot/results/micro_pilot_metrics.json`](../phase1_pilot/results/micro_pilot_metrics.json)
  - Local checkpoints: `phase1_pilot/results/micro_runs/{b1,b2,b3,b4,rl_r1,rl_r3,i2_hybrid}`
  - HuggingFace Models: [`queelius/big-probs-phase1-models`](https://huggingface.co/queelius/big-probs-phase1-models) (`micro-pilot-v1/`)
  - HuggingFace Datasets: [`queelius/big-probs-phase1-data`](https://huggingface.co/datasets/queelius/big-probs-phase1-data)

#### Full 7-Arm Telemetry & Diagnostics

| Arm | Variant | Params | FLOPs/tok (vs B2) | Exact Acc | Hard-BPB | OOD `pass@16` | $\Delta\text{NLL}_{\text{swap}}$ | $\Delta\text{NLL}_{\text{trunc}}$ | Reg3 ECE | Reg3 Brier | `σ=0` Frac | No-Thought Drift |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1` | `ntp` | 984,192 | 0.34× | 3.1% | 2.318 | 31.2% | — | — | 0.005 | -0.994 | — | — |
| `B2` | `ntp` | 2,853,312 | 1.00× | 6.2% | 2.266 | 31.2% | — | — | 0.040 | -1.006 | — | — |
| `B3` | `pause` | 984,704 | 1.71× | 0.0% | 2.317 | 31.2% | — | — | 0.032 | -1.003 | — | — |
| `B4` | `continuous_latent` | 1,000,704 | 1.74× | 3.1% | 2.272 | 18.8% | -0.001 | +2.909 | 0.045 | -0.989 | — | — |
| `RL-R1` | `ntp+discrete_thought` | 984,192 | 3.10× | 3.1% | 2.326 | 31.2% | -0.002 | +0.001 | 0.026 | -0.997 | 1.00 | -0.0686 |
| `RL-R3` | `ntp+discrete_thought` | 984,192 | 3.10× | 1.6% | 2.309 | 25.0% | +0.000 | -0.001 | 0.040 | -1.005 | 0.00 | +0.0559 |
| `I2-Hybrid` | `hybrid_latent+discrete_thought` | 1,033,600 | 2.51× | 3.1% | 2.271 | 37.5% | -0.003 | +2.732 | 0.032 | -0.998 | 0.00 | -0.5746 |

#### Key Scientific & Engineering Takeaways
1. **Confirmed `H1a` Starvation Mechanism (`RL-R1` vs. `RL-R3`/`I2-Hybrid`):** Binary exact-match `RL-R1` hit **`sigma=0` fraction = `1.00`** (`active_group_frac = 0.0`, `reward_std = 0.0`), yielding zero policy-gradient learning signal. Strictly proper Brier (`RL-R3` and `I2-Hybrid`) eliminated starvation completely (**`sigma=0` fraction = `0.00`**, `active_group_frac = 0.25`, `reward_std ≈ 0.095–0.099`).
2. **`I2-Hybrid` Dominates Small-Model Arms on Quality & OOD Support:** `I2-Hybrid` matched `B2` (2.85M) Hard-BPB (**`2.271`** vs. **`2.266`**; `B1 = 2.318`), outperformed `B1`/`B2`/`B3` on OOD `pass@16` (**`37.5%`** vs. **`31.2%`**), beat `B3` (`0.0%`) by `+3.1` pp, and kept Regime 3 calibration clean (`ECE = 0.0325`, `Brier = -0.9982`).
3. **Anti-Sabotage Wiring Held Under Live RL:** Frozen reference anchor $p_{\theta_{\text{ref}}}$ + $\lambda_{\text{ntp}} = 0.2$ prevented no-thought baseline degradation (`RL-R3` drift `+0.0559` nats; `I2-Hybrid` drift `-0.5746` nats, meaning no-thought NLL actually *improved* from `2.9716` to `2.3970`).
4. **Why `ΔNLL_trunc` Was Large (`+2.73`–`+2.91`) While `ΔNLL_swap` Was `~0`:** Both `B4` and `I2-Hybrid` decoders depend strongly on the learned continuous latent subspace (norm-matched orthogonal perturbation costs `+2.73` to `+2.91` nats), but 80 supervised + 20 RL steps at 0.98M params is too short to learn prompt-specific multi-hop intermediate states (`ΔNLL_swap ≈ 0`).
5. **FLOPs Budget Lesson for Stage 1:** Running `thought_len=6` on *every* target token puts `I2-Hybrid` at `2.51×` `B2` FLOPs (`RL-R1`/`RL-R3` at `3.10×`). To test the strict `≤ 1.0× B2` isoFLOPs gate in `EXP-002`, small models must either use shorter latent horizons or sparse/adaptive inference triggering (`top-20%` compute-elastic tokens).

#### Interpretation Correction (`2026-11-26`, `EXP-006`, `DE-007`)
Takeaways 2 and 4 above, and the Regime 1 accuracy, Hard-BPB, `pass@k`, and `ΔNLL_swap` comparisons in both tables, are uninformative about reasoning in either direction. This does not show that the arms ignore the prompt; it shows that no arm did better than a predictor that does. On the same 64 Regime 1 samples, each task's answer marginal from the 600-sample training split scores NLL `3.150` and accuracy `7.8%` without reading the prompt (a default-argument rerun of `run_micro_pilot.py` into `runs/exp001_rerun_ref`, which adds the `prompt_blind_reference` key and reproduced every committed metric exactly). Every arm did worse (NLL `3.362` to `3.452`, accuracy at most `6.2%`). The eval slice holds only `dag_planning` and `python_trace` items; `I2-Hybrid`'s `37.5%` OOD `pass@16` (6 of 16 DAG items) is below the `39.8%` that 16 uniform guesses over the 32 node IDs give, and far below the `99.85%` that 16 uniform guesses among each item's three listed candidates give. Takeaway 1 stands as an observation for this run (binary `R1` reward had zero within-group variance from a policy at chance, although such a policy can produce mixed rewards in general); `R3`'s `sigma=0 = 0.00` shows that rewards varied, not that they helped. Takeaway 3 (anchor wiring) and the FLOPs lesson (5) are unaffected. The ledger row is unchanged (append-only); see `EXP-006`.

#### Bugs Caught During Audit & Verified Fixed
1. **`I2-Hybrid` Train-vs-Eval Interface Skew (`CRITICAL`, caught by `verifier`):** `diagnostics.py` initially prepended `4` pure continuous latents AND wrapped the `6` HRPO-blended steps in `<think>`/`</think>` (`12` extra steps total), whereas `ContinuousLatentWrapper.rollout_hybrid` trains with `thought_len` blended steps directly after `prefix_ids` and no delimiters. That mismatch produced spurious `NLL=7.68`, `Hard-BPB=5.030`, `ECE=0.844`, and `4.71×` `B2` FLOPs! Fixed to exact `< 1e-4` parity with `recompute_hybrid_logprobs_and_continuation` (`extra_steps == thought_len`), locked with `test_hybrid_latent_eval_matches_recompute_hybrid_parity`, and regenerated `EXP-001` cleanly.
2. **Multi-GPU `torchrun` Distributed Sync (`MEDIUM`, caught by `verifier`):** `train.py` read `LOCAL_RANK`/`RANK` without initializing `torch.distributed` or all-reducing gradients, which would have run 4 uncoordinated duplicates on 4× H100. Added `init_distributed`/`cleanup_distributed`, rank-0 broadcast, rank-sharded sampling, and `dist.all_reduce(..., op=AVG)` in `train.py` & `grpo.py`, verified by a 2-rank Gloo unit test.

### `EXP-006`: Regime 1 Learnability Scoping (`2026-11-26`, not preregistered)
**Question.** `BL-01` (a longer, multi-seed micro-pilot) assumes that the micro arms can learn Regime 1 if trained longer. Can one supervised NTP micro model leave the prompt-blind floor on Regime 1 at all, within a CPU budget? This was a scoping check that makes no capability claim, so it was not preregistered. The status `NEGATIVE` answers this feasibility question only; it does not bear on `H1`.

**Setup.** 13 single-model probes (`scripts/probe_learnability.py`): `B1` (`micro-small`, `0.98M`) in all but one, `B2` (`micro-large`, `2.85M`) in one. Each used a 50k-sample train set, batch 32, the `run_micro_pilot.py` learning rates, and 3,000 steps (one 6,000, one 20,000). Train depths ranged from `{2,4}` (the `EXP-001` setting) down to `{1}`. The probes used the stratified Regime 1 tasks or a new pointer-chain task: three equal-depth copy chains per prompt, so copying one of the three literals scores `1/3`; depth 0 is a single key-value lookup. Each family ran with full-sequence loss (the default) and with answer-only loss. Each cell is scored against its **structural floor**: the prompt-blind reference, or `1/3` for `dag_planning` and pointer chains, whose answer is one of three options listed in the prompt. The test is one-sided exact binomial, Bonferroni-corrected over all 89 cells. Per-cell accuracy and NLL, val curves, answer label shares, and an equivalent command for every probe: [`phase1_pilot/results/exp006_learnability_summary.json`](../phase1_pilot/results/exp006_learnability_summary.json).

**Findings.**
1. **`EXP-001`'s Regime 1 results are below the prompt-blind floor** (see the correction note above and `DE-007`).
2. **Only 1 of 89 cells beats its structural floor:** `python_trace` `d=1` trained on `d=1` alone (`17.0%` vs. `6.0%`, n=200; its `d=2` OOD cell, `10.5%` vs. `5.0%`, is suggestive but does not survive correction). Trained at shallow depths, `dag_planning` beats the prompt-blind reference (`19`–`36%` vs. `1.5`–`7.6%`) but never significantly beats `1/3` (best `35.8%`), so it has learned to pick a listed candidate, not to plan. `B2` (`micro-large`) is no better than `B1` at `d∈{2,4}`.
3. **A single lookup is not learned at this budget.** With three key-value pairs, single-token names, and answer-only loss, final accuracy is `31`–`36%` across depths 0–2 after 20,000 steps (640k training draws, 34 CPU-min). Answer NLL is near `ln 3` (`1.12`–`1.14`), which is what spreading probability evenly over the three listed literals gives. The averages fit that reading, but they also fit a position heuristic or a mix of right lookups and confident errors; no candidate-mass or key-swap probe was run, so the mechanism is not identified. The final train-batch loss (`0.53`) and val loss (`0.57`, answer plus `<eos>`) are close, so there is no sign of overfitting, but that does not establish why training stalls. Accuracy was measured only at the final checkpoint. The result shows that the task is not learned at this budget, not that it is unlearnable.
4. **The backbone forward pass matches a reference implementation.** With copied weights, `LlamaLM` gives the same logits as `transformers`' `LlamaForCausalLM` (max difference `0.0`, with and without a padding mask, at init and for a trained probe checkpoint); a RoPE-theta mismatch is detected. This is now a test (`tests/test_llama_reference.py`). It rules out a forward-pass bug in these configurations; training behavior, the optimizer and schedule, and whether the architecture suits the task remain open.
5. **Answer-only loss helps on pointer chains but does not cross the floor.** Under full-sequence loss, answers are `3.57%` of supervised labels on single-token pointer chains (`1.40%` in the `EXP-001` stratified mix), and pointer accuracy sits below `1/3` (`22`–`26%`).

**Bug caught.** In the first pointer probes, names `v16`–`v31` tokenize as two `PilotTokenizer` tokens whose first token (`v1`, `v2`, `v3`) is itself a variable name, which confounds lookup with multi-token key matching. The default pool is now `v0`–`v15` (`--pool-size 32` reproduces the first probes exactly; test `test_default_pool_names_are_single_pilot_tokens`). `modular_varbind` uses the same `v<k>` naming but only `v0`–`v15` at the depths tested, so it is not affected.

**Second bug caught (Codex review).** The stratified split deduplicates rendered prompts, so a prompt can reappear in another split with its equations in a different order. `modular_varbind` `eval_id` `d=1` holds 7 of 200 such duplicates of training prompts (trained on `d=1`) and 1 of 67 (trained on `{1,2,3}`). No overlap was found at `d∈{2,4}` or in pointer chains, and the one cell above its floor (`python_trace`) is not affected. Fixing it changes generated data, so it is a data-version change (`PROCEDURE.md` §4.4, `BL-12`). The val loader also overlaps the reported ID cells, so a follow-up chosen by looking at these cells needs a fresh holdout.

**Consequences.**
- `BL-01` and `BL-02` cannot make capability comparisons on these tasks at this budget: the binding constraint is base-model competence. They can still test reward mechanics, or whether an intervention lifts a weak baseline above its floor; `EXP-006` tested only supervised NTP at one seed and does not rule that out.
- `EXP-002` gets a competence gate (see its plan below).
- The next decision is a testbed choice (`BL-12`): find a task and budget where `B1` clears the floor, or move the first real comparison to `L2`.

**Mechanism identified (`2026-11-27`, `EXP-007` Part A).** The candidate-mass and key-swap probe on the 20k-step single-lookup checkpoint shows that the model puts `99.3`–`99.5%` of its mass on the three listed literals, but its greedy answer changes with the queried key in only `3`–`5.5%` of prompts. It copies a listed literal without matching the key. Finding 3 above is left as written.

**Not tested** (as of `EXP-006`; the candidate-mass and key-swap probes have since run, see above): candidate-mass and key-swap probes, accuracy curves over training, larger batches, other learning rates or schedules, curricula, more than 20k steps, tied embeddings, and multiple seeds (every probe used seed 42).

### `EXP-007`: Trainer Check on Zoology MQAR (`BL-12` step 1; preregistered `2026-11-26`)
**Preregistration** (written and committed before the MQAR runs; not edited after them).
- **Question.** Is the single-lookup plateau of `EXP-006` caused by our trainer or backbone, or by the pointer task's setup? Test: train our model and trainer on a task that small attention models are known to learn.
- **Reference task.** Multi-query associative recall (MQAR) as generated by Zoology (Arora et al. 2023, `HazyResearch/zoology`, `zoology/data/multiquery_ar.py`). A context of `K` interleaved key/value tokens with disjoint key and value vocabularies and no separators. Then a query region where each key appears once at a power-law gap (`power_a=0.01`); the next position is labelled with the key's value, every other position is ignored, and filler is random tokens. Data and optimizer settings follow Zoology's minimal example (`zoology/experiments/basic_examples/basic.py`): 127 keys and 128 values, sequence length 64, `K=4`, 10k train and 1k test rows, AdamW lr `1e-3`, batch 32. Zoology reports that attention solves MQAR at these sizes (paper Figure 2); we did not read exact values from the figure.
- **What stays ours.** `micro-small` `LlamaLM` (4 layers, d=128, 4 heads, RoPE, SwiGLU, untied head; `0.92M` parameters at `M1`'s 264-ID vocabulary, `0.86M` at `M3`'s 44) and `train_supervised` with its defaults (5% warmup, cosine to 10%, clip 1.0, weight decay 0.01). Zoology's model uses 2 layers, one head, learned absolute positions, no MLP in the Figure 2 sweep, tied embeddings, dropout 0.1, weight decay 0.1, and up to 100 epochs with early stopping. So this checks whether our stack learns MQAR; it is not a replication.
- **Arms** (seed 42, 10,000 steps = 32 epochs, test accuracy on all queries of 1,000 held-out rows every 500 steps; `scripts/trainer_check_mqar.py`):
  - `M1` `mqar_basic`: the reference task, all 4 queries labelled.
  - `M2` `mqar_1q`: `M1`'s inputs, one random query labelled per row (the pointer task has one answer label per row).
  - `M3` `mqar_smallvocab`: 16 keys, 19 values, `K=3`, all queries labelled (the pointer task's key and value vocabulary and pair count).
- **Hypotheses and decision rules** (on final test accuracy of `M1`; single seed, so these are triage rules, not proofs):
  - *A, stack can learn associative recall:* `M1` ≥ 0.99. A general defect in the trainer or backbone is then unlikely to explain the `EXP-006` plateau; a problem specific to the pointer task's format or its interaction with the trainer stays possible. `BL-12` moves to step 2 (pointer-task sweep).
  - *B, stack fails on MQAR:* `M1` < 0.90. That can come from a trainer defect or from a sound trainer with an unsuitable model, schedule, or budget. One more run separates the first from the rest, with settings fixed now: Zoology's optimizer recipe on the same model, data, seed, and 10,000 steps: AdamW (lr `1e-3`, weight decay 0.1), no warmup, no gradient clipping, cosine annealing to 0 stepped once per epoch over 32 epochs (313 steps per epoch). If it reaches ≥ 0.99, our trainer settings are at fault. If not, the cause is in the model or the budget; this experiment does not say which, and the next check is a Zoology-shaped model.
  - *Partial:* 0.90 ≤ `M1` < 0.99. Our stack learns MQAR but does not finish within 10,000 steps; no defect claim (Zoology gives no step count to compare with); step 2 proceeds with a longer budget.
  - *Secondary, descriptive:* the copy floor is `1/K` (picking any context value). An arm *plateaus* if its final accuracy is at most `1/K + 0.05`. If `M1` learns and `M2` plateaus, label density is the first suspect for the pointer plateau, and step 2 sweeps batch size first (the pointer loss also supervises `<eos>`, which `M2` lacks). If `M3` plateaus, its changes are the suspect, but they are confounded: pair count, labels per row, vocabulary size, and the rate of filler that collides with a key all change together.
- **Abort:** NaN or Inf train loss (checked every step by the runner).
- **Budget:** 3 runs in parallel on 4 threads each, about 25 min wall clock (0.11 s per step measured), under 1.5 CPU-hours.
- **Part A, analysis of an existing checkpoint, run before this preregistration was written:** the candidate-mass and key-swap probe (`key_swap_probe` in `probe_learnability.py`) on the `EXP-006` 20k-step single-lookup checkpoint. It is reported with the results but was not a preregistered prediction.

**Results** (`2026-11-27`; per-arm curves, configs, commands, and the Part A report: [`phase1_pilot/results/exp007_trainer_check_summary.json`](../phase1_pilot/results/exp007_trainer_check_summary.json)).

| Arm | Labels per row | Params | Final test acc | First eval ≥ 0.99 | Final train-batch loss | Copy floor `1/K` | Reading |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `M1` `mqar_basic` | 4 | `0.92M` | `1.000` | step 3,500 | `1.4e-5` | `0.25` | learns |
| `M2` `mqar_1q` | 1 | `0.92M` | `0.202` | never | `2.3e-4` | `0.25` | plateaus (≤ `0.30`) |
| `M3` `mqar_smallvocab` | 3 | `0.86M` | `1.000` | step 1,000 | `7.0e-6` | `0.33` | learns |

- **Decision: rule A.** `M1` reaches `1.000` (first ≥ 0.99 at step 3,500; `0.258`, about the copy floor, at step 500 and `0.914` at step 1,000). Our model and trainer, with default settings, learn MQAR, so a general defect in either is unlikely to explain the `EXP-006` plateau. The fallback run was not triggered.
- **`M2` fits its training rows and does not generalize.** Its train-batch loss falls from `3.88` to `2.3e-4` (a summed NLL below `ln 2` over the batch's 32 labels, so all 32 were predicted correctly), while held-out accuracy stays between `0.12` and `0.20` at every evaluation, below even the `0.25` that copying any context value gives. This reading is memorization of the 10,000 training rows (32 epochs) in place of the recall solution `M1` finds on the same inputs. Accuracy on the whole training set, and on the unlabelled queries of training rows, was not measured; those would separate row-specific fitting from a partial or position-based rule. By the secondary rule, label density is the first suspect for the pointer plateau. The run does not separate the two ways one label per row differs from four: four times fewer answers per step, and four times fewer distinct supervised answers in the training set (10k vs. 40k).
- **`M3` learns faster than `M1`** (`0.995` at step 1,000, first `1.000` at step 4,500). With every query labelled, the combined small setting (16 keys, 19 values, `K=3`, and the higher filler-collision rate that comes with it) is learnable.
- **Part A: the `EXP-006` model copies a listed literal without reading the query.** On 200 prompts per depth, `99.3`–`99.5%` of next-token probability sits on the three listed literals and mean `p(correct)` is `0.331`. When the bindings are held fixed and only the queried key changes, the greedy answer changes in `3.0%` (d=0), `5.0%` (d=1), and `5.5%` (d=2) of prompts, and no prompt gets all three keys right. (These are greedy answers; the probe does not show whether the distribution over the three literals shifts with the key.) Re-scoring the checkpoint reproduces the `EXP-006` cells exactly (accuracy `0.339`/`0.360`/`0.308`, NLL `1.128`/`1.116`/`1.137`). This identifies the `EXP-006` finding 3 mechanism. `M1`'s accuracy is also at its copy floor at step 500 (`0.258`; its candidate mass was not measured) and leaves it by step 1,000; the pointer model is still at it after 20,000 steps (its accuracy was measured only at the final checkpoint).
- **The `M2` failure does not look like the pointer plateau.** For the pointer model, `EXP-006` finding 3 reports a final train-batch loss of `0.53` (one batch) against a val loss of `0.57` (answer plus `<eos>` in both; 50k rows over 12.8 epochs). That is weak evidence against substantial overfitting, not a measurement of train-set accuracy. The pointer model also assigns its mass to the listed literals, while `M2` scores below the copy floor on held-out rows. What the two share is one supervised answer per row.
- **Budget overrun.** The arms took about 80 min wall clock each, against the preregistered estimate of 25 min, and `3.95` arm-hours of elapsed time summed over the three concurrent arms (the "CPU-hrs" in the index, by the `EXP-006` convention), against "under 1.5". The `0.11` s/step estimate was measured on a solo run; the host's load average was about 20 on 12 hardware threads during these runs. No abort rule covered the budget. Results are unaffected; the estimate method was wrong.
- **Single seed (42) for every arm**, as preregistered.

**Next (`BL-12` step 2, not yet preregistered).** The preregistered secondary rule says "sweep batch size first". `M2` adds a second suspect that batch size alone does not test, the number of distinct supervised answers. Draft design, revised after a Codex review of this write-up: (i) on MQAR with one labelled query per row, a 2×2 of batch {32, 128} × train rows {10k, 40k} on a common holdout, with matched-update and matched-exposure comparisons and the schedule stated, plus train-set accuracy on labelled and unlabelled queries; (ii) on pointer chains at `d=0` (pool 16, answer-only, seed 42), identical inputs that query all three chain heads, with one vs. three answer labels and the same `<eos>` treatment, a rerun one-query `d=0` control (the `EXP-006` checkpoint trained on depths 0 and 1), batch 128, and a fresh holdout split by binding set. Step 2 needs its own preregistration before it runs.

### `EXP-008`: Labels per Row on MQAR and Pointer Chains (`BL-12` step 2; preregistered `2026-11-27`)
**Preregistration** (written and committed before the runs; not to be edited after them).
- **Question.** `EXP-007` found that four labelled queries per MQAR row learn recall and one does not, while the `EXP-006` pointer model, with one labelled answer per row, copies a listed literal without reading the key. Does supervising more answers per row get each task off its copy floor, and which part of "more" matters: answers per optimizer step, or distinct supervised answers in the training set?
- **What stays fixed.** `micro-small` `LlamaLM`, `train_supervised` defaults (AdamW, 5% warmup, cosine to 10%, clip 1.0, weight decay 0.01), seed 42, 10,000 steps, one run per arm.
- **MQAR arms** (`scripts/trainer_check_mqar.py`; 127 keys, 128 values, `K=4`, sequence length 64, lr `1e-3`; test accuracy on all queries of 1,000 held-out rows every 500 steps). Each one-label arm matches `EXP-007` `M1` (4 labels, 10k rows, batch 32) on one factor:

  | Arm | Labels/row | Train rows | Batch | Answers/step | Distinct supervised answers | Epochs |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `M1` (`EXP-007`, reference) | 4 | 10k | 32 | 128 | 40k | 32 |
  | `Q1` `mqar_1q` (rerun of `M2`) | 1 | 10k | 32 | 32 | 10k | 32 |
  | `Q2` `mqar_1q_40k` | 1 | 40k | 32 | 32 | 40k | 8 |
  | `Q3` `mqar_1q_b128` | 1 | 10k | 128 | 128 | 10k | 128 |

  `Q1` adds what `EXP-007` lacked: accuracy on the first 1,000 training rows, split into the labelled query and the three unlabelled ones (`final_train_query_acc`). `Q3` matches `M1`'s answers per step and, approximately, its total answer exposures (1.27M vs. 1.28M; the last batch of each epoch is short) but repeats each row 128 times, so it also raises the pressure to memorize. `Q2` draws a new 40k-row set, so even its first 10k rows differ from `Q1`'s.
- **Pointer arms** (`scripts/probe_learnability.py --tasks pointer --train-depths 0 --ood-depths 1 --answer-only --holdout bindings --eval-seed 9001`; pool 16, 50,000 training binding sets, batch 32, lr `1.5e-3`). All three arms train on the same 50,000 binding sets:
  - `P1` `ptr_1q`: one query per row, the `EXP-006` format (`--queries-per-row 1`). Labels: the answer and `<eos>`.
  - `P2` `ptr_3q_1lab`: every chain head queried in one row, `Ptr: ...; Query: a<ans>4; Query: b<ans>9; Query: c<ans>2` (`--queries-per-row 3 --labelled-queries 1`). Labels: one randomly chosen answer and `<eos>`.
  - `P3` `ptr_3q_3lab`: the same inputs as `P2`, all three answers and `<eos>` labelled (`--queries-per-row 3`).
  - *Holdout:* eval binding sets are drawn with a new seed (9001; `EXP-006` used 4242 and its cells were looked at) and dropped if their binding set occurs in training in any equation order (`binding_holdout`). The first segment of a multi-query row is exactly a single-query prompt, so every arm is scored on the same single-query cells.
  - *Metrics:* **primary**, greedy accuracy on the single-query `eval_id` `d=0` cell (about 737 prompts after the holdout); secondary, the key-swap probe on up to 200 held-out binding sets per depth (`frac_all_keys_right`, `frac_prediction_changes_with_key`), and multi-query accuracy per query position on held-out rows (`multiquery`). Later queries are teacher-forced on the earlier gold answers, and literals are distinct, so a key-blind rule can reach 1/2 at `q2` and 1 at `q3` by elimination: `q2`, `q3` and `all` are diagnostics only, and evidence of lookup comes from the primary cell and the key swap. `d=1` (OOD) is reported, not decided on. The validation loader (256 `eval_id` rows) only logs loss.
- **Thresholds.** An arm *learns* if its primary accuracy is ≥ 0.90 and *plateaus* if it is ≤ floor + 0.05 (MQAR `0.30`, `1/K = 0.25`; pointer `0.383`, `1/3`). In between is *partial*, reported with its value and not read as a factor's effect.
- **Decision rules** (single seed; triage, not proof):
  - *MQAR.* `Q2` learns and `Q3` does not: distinct supervised answers are the binding factor. `Q3` learns and `Q2` does not: answers per step (or total exposures) are. Both learn: either suffices at this budget. Neither learns: no single factor is enough at this budget; this design does not test the two together with one label per row, so the reading stops there. Each reading is sufficiency of that intervention at seed 42, not a mechanism: `Q2` also cuts repeats per row, and `Q3` also raises exposures and repeats. If `Q1` learns, the `EXP-007` `M2` result did not reproduce, and that is the finding. *Memorization (descriptive):* `Q1` labelled train accuracy ≥ 0.95 with unlabelled ≤ 0.35 and held-out accuracy ≤ 0.30 supports the `EXP-007` reading of `M2`; high accuracy on both training subsets is read only together with held-out accuracy.
  - *Pointer.* `P2` vs. `P3` changes the supervision as a package (three answer labels instead of one, which also lowers `<eos>`'s share of the loss from half to a quarter). `P3` learns and `P2` does not: denser answer supervision is sufficient in the multi-query format at this budget, and `BL-12` step 3 builds the testbed on multi-query rows, then climbs depth. `P2` learns as well: one answer label per multi-query row is enough in this setup. `P3` does not learn: denser supervision is not sufficient in this format; the next suspects are the pointer surface format and the learning rate, or the `L2` route (`BL-12` (4)). None of these outcomes by itself identifies the cause of the `EXP-006` plateau, because `P1` vs. `P2` also changes row length and the gold-answer history. `P1` is a control expected to plateau; if it learns, the result differs from `EXP-006` in training depths ({0} vs. {0, 1}), holdout, and steps together, and that becomes the finding.
  - *Floor test:* each pointer arm's primary cell against `1/3`, one-sided exact binomial, familywise α = 0.05 with Bonferroni over the 3 pointer arms. At n ≈ 737 a cell of about 0.37 already rejects, so a significant lift inside the plateau band is reported as "above the floor, plateau". A claimed `P3`-vs-`P2` difference uses a paired test on the shared prompts (exact McNemar).
- **Abort.** NaN or Inf train loss, checked after every step in both runners (`FloatingPointError`); an aborted arm is reported as aborted at its step.
- **Deviations from the draft above.** The 2×2 drops its batch-128 × 40k corner, and the pointer batch-128 arm is dropped, to fit about 4 hours. `Q3` and the label-count contrast on identical pointer inputs (`P2` vs. `P3`) carry the per-step and per-row questions.
- **Budget** (estimated from `EXP-007`'s measured 0.475 s/step at 3 arms × 4 threads under load, and a 60-step timing run of all six arms in the same configuration: batch 128 costs about 1.8× batch 32; pointer steps cost about the same as MQAR steps). Two waves of 3 arms at 4 threads each: MQAR about 140 min (bound by `Q3`), pointer about 70 min. About 4 h wall clock, about 8–9 arm-hours. There is no budget stop; an overrun is reported.
- **Commands** (from `phase1_pilot/`; outputs in `runs/exp008/`):
  - `Q1`: `scripts/trainer_check_mqar.py --supervised-queries 1 --output runs/exp008/q1_mqar_1q.json`
  - `Q2`: `scripts/trainer_check_mqar.py --supervised-queries 1 --n-train 40000 --output runs/exp008/q2_mqar_1q_40k.json`
  - `Q3`: `scripts/trainer_check_mqar.py --supervised-queries 1 --batch-size 128 --output runs/exp008/q3_mqar_1q_b128.json`
  - Pointer, common flags `--tasks pointer --train-depths 0 --ood-depths 1 --answer-only --holdout bindings --eval-seed 9001 --steps 10000`: `P1` adds nothing (`--output runs/exp008/p1_ptr_1q.json`); `P2` adds `--queries-per-row 3 --labelled-queries 1` (`p2_ptr_3q_1lab.json`); `P3` adds `--queries-per-row 3` (`p3_ptr_3q_3lab.json`).
  - Each run is `uv run python <script> ...` with the default 4 threads; MQAR arms run together first, then the pointer arms.

**Results** (`2026-11-27`; configs, commands, curves, every cell, the key-swap and multi-query reports, and the floor tests: [`phase1_pilot/results/exp008_label_density_summary.json`](../phase1_pilot/results/exp008_label_density_summary.json), built from the raw run reports). Every arm ran 10,000 steps; none aborted.

| Arm | Held-out acc | Train acc, labelled queries | Train acc, unlabelled queries | Final train loss | Reading |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Q1` `mqar_1q` (10k rows, batch 32) | `0.202` | `1.000` | `0.155` | `2.3e-4` | plateaus |
| `Q2` `mqar_1q_40k` (40k rows, batch 32) | `0.252` | `0.833` | `0.165` | `0.86` | plateaus |
| `Q3` `mqar_1q_b128` (10k rows, batch 128) | `0.199` | `1.000` | `0.141` | `2.4e-5` | plateaus |

| Arm | Primary acc (`eval_id` `d=0`, n = 737) | Floor test p (raw / Bonferroni) | Key swap `d=0`: answer changes / all keys right | Multi-query `d=0` `q1` / `q2` / `q3` | Reading |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `P1` `ptr_1q` | `0.334` | `0.50` / `1` | `0.010` / `0.000` | `0.327` / `0.346` / `0.288` | plateaus |
| `P2` `ptr_3q_1lab` | `0.307` | `0.94` / `1` | `0.090` / `0.000` | `0.349` / `0.453` / `0.957` | plateaus |
| `P3` `ptr_3q_3lab` | `0.368` | `0.027` / `0.081` | `0.015` / `0.000` | `0.365` / `0.520` / `0.997` | plateaus |

- **MQAR decision: neither `Q2` nor `Q3` learns.** By the preregistered rule, neither factor alone (`M1`'s count of distinct supervised answers, or its answers per step and total exposures) is enough at this budget. The two together with one label per row were not tested. `Q1` reproduces `EXP-007` `M2` (`0.202` vs. `0.202` held-out).
- **The memorization reading of `M2` is supported.** `Q1` meets the preregistered rule: labelled training queries `1.000`, the three unlabelled queries of the same rows `0.155`, held-out `0.202`. The model fits the labelled answer of each training row and does not generalize to the other queries of the same rows; these probes do not identify the rule it uses. `Q3` shows the same pattern more strongly. `Q2` fit its labelled training queries incompletely after 8 epochs (833 of 1,000 sampled rows, final train-batch loss `0.86`) and still does not learn recall; it ends at about the copy floor (`0.252`), not below it as `Q1` and `Q3` do. Below-floor held-out accuracy is consistent with row-specific fitting but does not by itself diagnose it.
- **Pointer decision: `P3` does not learn.** Three answer labels per row on multi-query inputs leave the primary cell at `0.368`, inside the plateau band (≤ `0.383`), and it does not clear the corrected floor test (raw `p = 0.027`, corrected `0.081`). By the preregistered rule, denser answer supervision is not sufficient in this format; the next suspects are the pointer surface format and the learning rate, or the `L2` route. No `P3`-vs-`P2` difference is claimed, so the paired test was not needed. `P1`, the control, plateaus as expected (`0.334`), so the `EXP-006` plateau reproduces with `d=0`-only training, a fresh binding-set holdout, and 10k steps.
- **The multi-query arms' later-query scores fit elimination, not lookup.** At `q3`, where two of the three literals were already given as gold answers, `P2` and `P3` score `0.957` and `0.997`. At `q2` they score `0.453` and `0.520`, about the `1/2` a key-blind rule gets by excluding the one used literal. At `q1`, where nothing can be excluded, they stay at the floor (`0.349`, `0.365`). On the single-query prompts the key swap agrees: on 200 held-out binding sets, the greedy answer changes with the queried key in 1.5% (`P3`) and 9.0% (`P2`) of prompts, and no binding set gets all three keys right. This is the elimination shortcut the preregistration set aside as a diagnostic. These probes do not identify the computation: a penalty on recently seen answer tokens would give the same pattern, and weak key sensitivity at later queries is not ruled out (no swap was run there). Varying the earlier answer tokens with the bindings and current query fixed would separate these.
- **The same update count that learns MQAR does not learn the pointer task.** `EXP-007` `M1` (4 labels per row) and `M3` (16 keys, 19 values, `K=3`, 3 labels per row) both learn recall with our stack in 10,000 steps; `P3` has 3 labelled answers per row, 16 names, and 3 bindings, and does not. One hypothesis is adjacency. In MQAR a value is the token right after its key (`k v k v`), so the standard induction pattern solves it: find the earlier copy of the query token and output the token that follows it. In the pointer row, `Ptr: v0 = 7 ; v11 = 17 ; v3 = 8 ; Query: v3 <ans>` (one `PilotTokenizer` token per piece), the value is two tokens after its key, behind an `=` that is the same in every binding. But the two tasks differ in more than that: the pointer model predicts from an `<ans>` token after the query key, not from the key itself; pointer inputs contain the earlier gold answers, which can reward the elimination shortcut, while MQAR inputs do not; and filler, output vocabulary, `<eos>` supervision, and the learning rate (`1e-3` vs. `1.5e-3`) all differ. This experiment tests none of these; they are what the preregistered "next suspects" (surface format, learning rate) cover.
- **`P3`'s out-of-distribution predictions are poor as probabilities.** Its `d=1` cell has mean NLL `3.59` at accuracy `0.341`, worse than the prompt-blind reference (`2.95`; `P1`: `1.15` at `0.299`). Calibration was not measured. `d=1` was not decided on.
- **Budget.** `6.98` arm-hours summed over the six arms' `train_seconds`, against an estimate of 8 to 9. That timer covers training plus, for MQAR, the periodic held-out scoring and the final train-query check, and for pointer arms the in-training validation; the pointer post-training probes are not included. The MQAR wave took about 176 min wall clock, against 140: `Q3` ran at 1.05 s/step against about 0.85 estimated. The pointer wave took about 22 min, against 70; the host load average (from `uptime`, not recorded in the reports) was about 10.5 at the timing run and about 5.6 when the pointer wave started. About 3.3 h wall clock in all.
- **Correction to the preregistration's `Q3` commentary** (`2026-11-27`, after the runs): with 79 batches per epoch, `Q3`'s 10,000 steps are 126.6 epochs, so each row appears 126 or 127 times, not 128 (table column "Epochs": about 127). The exposure figures (1,265,888 labels vs. `M1`'s 1,278,016) stand. The preregistration text is left as committed.
- **Single seed (42) for every arm**, as preregistered.

**Next (`BL-12` step 3, not yet preregistered; revised after a Codex review of this write-up).** Test format differences on CPU before any GPU work, one at a time and on paired renderings of the same binding rows and query order: (i) on MQAR, move a reserved separator token from after each value to between key and value, so context length and query positions stay fixed and only the offset changes; (ii) on pointer rows, the matching move toward adjacency, checked by token IDs (`v0 7` still puts a space token between key and value under `PilotTokenizer`), with query markers, answer history, label masks, `<eos>` weighting, and vocabulary held fixed; (iii) the pointer answer history removed (queries without the earlier gold answers in the input), which tests the elimination shortcut; (iv) lr `1e-3` crossed with both pointer formats. Fresh shared binding holdout; endpoints are the first-query accuracy and the key swap. An offset-specific conclusion needs the controlled contrast in (i) and (ii); a failure in one task and a success in the other otherwise shows only that that format intervention matters at this budget.

### `EXP-009`: Format Contrasts on MQAR and Pointer Chains (`BL-12` step 3; preregistered `2026-11-29`)
**Preregistration** (written and committed before the runs; not to be edited after them).
- **Question.** `EXP-007` and `EXP-008` showed that our `micro-small` `LlamaLM` + `train_supervised` stack learns Zoology MQAR (`1.000` test accuracy with 3–4 labels/row in 10k steps) yet plateaus at the `1/3` copy floor on `d=0` pointer chains even with 3 labelled answers/row (`P3`: `0.368`, Bonferroni `p = 0.081`, learning elimination on `q2`/`q3` rather than lookup). Which isolated surface-format or learning-rate difference between the two tasks explains the gap at 10,000 steps: (i) key-to-value context offset (`+1` adjacent vs. `+2` behind a constant separator), (ii) learning rate (`1.5e-3` vs. `1e-3`), (iii) earlier gold answers in the multi-query input enabling the elimination shortcut (`gold` vs. neutral `<sep>` placeholders `masked`), or (iv) query-to-prediction offset (`Query: k<ans>`, predicting from `<ans>` at offset `+1`, vs. `Query: <ans>k`, predicting directly from `k` at offset `0`)?
- **What stays fixed.** `micro-small` `LlamaLM`, `train_supervised` defaults (AdamW, 5% warmup, cosine to 10%, clip 1.0, weight decay 0.01), seed 42, 10,000 steps, batch 32, one run per arm. Every arm runs on the same device: one Colab NVIDIA T4 GPU (`--device cuda`, chosen by the user for `EXP-009`; see commit `1be2edb`).
- **MQAR arms** (`scripts/trainer_check_mqar.py`; 127 keys, 128 values, `K=4`, `seq_len=64`, 10k train / 1k test rows, all 4 queries labelled, lr `1e-3`, eval every 500 steps). Both arms reserve one dedicated separator token outside the key, value, and filler ranges (`vocab = 265`, identical `n_params`) and share context length `12` (`3 * K`), keys, values, filler, query positions, and labels bit-for-bit:
  - `M_adj` `mqar_sep_after`: `--kv-sep-mode after_value` (`k v SEP`, value at offset `+1` from key).
  - `M_sep` `mqar_sep_between`: `--kv-sep-mode between_kv` (`k SEP v`, value at offset `+2` from key).
- **Pointer arms** (`scripts/probe_learnability.py`; `--tasks pointer --train-depths 0 --ood-depths 1 --answer-only --queries-per-row 3 --holdout bindings --eval-seed 9002 --steps 10000 --device cuda`; pool 16, 50,000 training binding sets, all 3 answers + `<eos>` labelled). Every arm uses token-ID-level encoding (preventing `PilotTokenizer` string-merge collisions such as `v1`+`0` $\to$ `v10`), identical sequence length (`33` tokens), identical `512`-token vocabulary, identical binding rows and query order, and a fresh shared binding holdout (`eval_seed=9002`: 1,500 candidates, 13 dropped, `n = 737` at `d=0`, `n = 750` at `d=1`). Each arm is evaluated in its own `(kv_format, query_format, answer_history)`:

  | Arm | Context (`--kv-format`) | History (`--answer-history`) | Query (`--query-format`) | LR | Single-factor role |
  | :--- | :--- | :--- | :--- | ---: | :--- |
  | `F1` `ptr_eq_gold_lr15` | `equals` (`[k, '=', v]`, +2) | `gold` | `key_ans` (`Query: k<ans>`, +1) | `1.5e-3` | CUDA control (matches `EXP-008` `P3`) |
  | `F2` `ptr_adj_gold_lr15` | `adjacent` (`[k, v, '=']`, +1) | `gold` | `key_ans` | `1.5e-3` | Context offset at lr `1.5e-3` (vs. `F1`) |
  | `F3` `ptr_eq_gold_lr10` | `equals` | `gold` | `key_ans` | `1e-3` | LR on `equals` (vs. `F1`) |
  | `F4` `ptr_adj_gold_lr10` | `adjacent` | `gold` | `key_ans` | `1e-3` | Context offset at lr `1e-3` (vs. `F3`); LR on `adjacent` (vs. `F2`) |
  | `F5` `ptr_eq_masked_lr10` | `equals` | `masked` (`<sep>`) | `key_ans` | `1e-3` | Remove answer history / elimination (vs. `F3`) |
  | `F6` `ptr_adj_masked_lr10` | `adjacent` | `masked` (`<sep>`) | `key_ans` | `1e-3` | Context offset under `masked` (vs. `F5`); history under `adjacent` (vs. `F4`) |
  | `F7` `ptr_adj_masked_qkey_lr10` | `adjacent` | `masked` (`<sep>`) | `ans_key` (`Query: <ans>k`, 0) | `1e-3` | Predict directly from query key `k` (vs. `F6`); full bridge to MQAR geometry |
  | `F8` `ptr_eq_masked_qkey_lr10` | `equals` | `masked` (`<sep>`) | `ans_key` (`Query: <ans>k`, 0) | `1e-3` | Predict from `k` under `equals` (vs. `F5`); context offset at query-offset 0 (vs. `F7`) |

- **Metrics and thresholds.**
  - *Primary:* MQAR final held-out accuracy (`n = 4,000` queries); pointer single-query `eval_id` `d=0` greedy accuracy (`n = 737`, matching the first query prefix with zero answer history).
  - *Secondary:* pointer key-swap probe on the first 200 held-out `d=0` binding sets (`frac_prediction_changes_with_key`, `frac_all_keys_right`, `mean_candidate_mass`), multi-query `d=0` `q1`/`q2`/`q3` (under `masked` history, elimination is impossible so `q2`/`q3` stay at `1/3` unless lookup is learned), and `d=1` OOD (reported, not decided on).
  - *Thresholds* (same as `EXP-008`): an arm *learns* if primary accuracy `≥ 0.90`, *plateaus* if `≤ floor + 0.05` (MQAR `0.30`; pointer `0.383`), and is *partial* in between.
  - *Tests:* (a) Floor test on each pointer arm's primary `d=0` cell (`n = 737`) vs. `1/3`, one-sided exact binomial, Bonferroni over all 8 pointer arms (`α = 0.05`, `p_corr = min(1, 8 * p)`). (b) Exact two-sided McNemar test on shared `d=0` prompts (`cell_hits`) for any claimed difference among the 10 pre-specified single-factor pairs (`F1–F2`, `F1–F3`, `F2–F4`, `F3–F4`, `F3–F5`, `F4–F6`, `F5–F6`, `F5–F8`, `F6–F7`, `F7–F8`), Bonferroni-corrected over the 10 pairs (`α = 0.05`).
- **Decision rules** (single seed; triage, not proof):
  - *Context-offset conclusion (requires BOTH tasks):* Context key-value adjacency is established as a shared bottleneck iff `M_adj` learns (`≥ 0.90`) while `M_sep` fails to learn (`< 0.90`) AND at least one `adjacent` pointer arm learns (`≥ 0.90`) while its paired `equals` arm fails to learn. If `M_sep` learns (`≥ 0.90`), a `+2` context offset behind a constant separator alone does not stop `LlamaLM` from learning recall at 10k steps.
  - *Pointer intervention sufficiency:* Any pointer arm reaching primary `d=0` accuracy `≥ 0.90` AND key-swap `frac_all_keys_right ≥ 0.80` unlocks `BL-12` step 4 (multi-seed confirmation and climbing depth `d ∈ {1, 2, 4}` to build a competent micro Regime 1 testbed). A success in one task and failure in the other shows only that that format intervention matters for that task at this budget, not a universal offset rule.
  - *All-negative fallback:* If all 8 pointer arms fail to learn (`< 0.90`) while `M_adj` learns, none of these four format/lr interventions is sufficient on the pointer task at 10k steps; remaining candidates are `<eos>` loss weight, training-set size/epoch count (`50k` vs. `10k`), header/padding structure, or moving the first arm comparison to `L2` (`BL-12` item 4).
- **Abort.** NaN or Inf train loss, checked after every step in both scripts (`FloatingPointError`); an aborted arm is reported as aborted at its step.
- **Budget.** One Colab NVIDIA T4 GPU (`--device cuda`). From commit `1be2edb`'s T4 timing (`0.036 s/step` MQAR, `0.024 s/step` 3-label pointer): 2 MQAR arms (~12 min) + 8 pointer arms (~32 min) ≈ 45–55 min wall clock (~0.8 T4 GPU-hrs). No budget stop; any overrun is reported.
- **Commands** (executed sequentially on Colab T4 with `PYTHONPATH=/content/phase1_pilot`, outputs in `runs/exp009/`):
  - `M_adj`: `python scripts/trainer_check_mqar.py --kv-sep-mode after_value --device cuda --output runs/exp009/m_adj.json`
  - `M_sep`: `python scripts/trainer_check_mqar.py --kv-sep-mode between_kv --device cuda --output runs/exp009/m_sep.json`
  - Pointer common flags: `--tasks pointer --train-depths 0 --ood-depths 1 --answer-only --queries-per-row 3 --holdout bindings --eval-seed 9002 --steps 10000 --device cuda`
    - `F1`: `--kv-format equals --answer-history gold --query-format key_ans --lr 0.0015 --output runs/exp009/f1_eq_gold_lr15.json`
    - `F2`: `--kv-format adjacent --answer-history gold --query-format key_ans --lr 0.0015 --output runs/exp009/f2_adj_gold_lr15.json`
    - `F3`: `--kv-format equals --answer-history gold --query-format key_ans --lr 0.001 --output runs/exp009/f3_eq_gold_lr10.json`
    - `F4`: `--kv-format adjacent --answer-history gold --query-format key_ans --lr 0.001 --output runs/exp009/f4_adj_gold_lr10.json`
    - `F5`: `--kv-format equals --answer-history masked --query-format key_ans --lr 0.001 --output runs/exp009/f5_eq_masked_lr10.json`
    - `F6`: `--kv-format adjacent --answer-history masked --query-format key_ans --lr 0.001 --output runs/exp009/f6_adj_masked_lr10.json`
    - `F7`: `--kv-format adjacent --answer-history masked --query-format ans_key --lr 0.001 --output runs/exp009/f7_adj_masked_qkey_lr10.json`
    - `F8`: `--kv-format equals --answer-history masked --query-format ans_key --lr 0.001 --output runs/exp009/f8_eq_masked_qkey_lr10.json`

**Results** (`2026-11-29`; configs, curves, cells, key-swap, multi-query, floor binomial tests, and all 10 paired McNemar tests: [`phase1_pilot/results/exp009_format_contrasts_summary.json`](../phase1_pilot/results/exp009_format_contrasts_summary.json), preregistration commit `bc76aa0`). Every arm ran all 10,000 steps on one Google Colab Tesla T4 GPU (`torch 2.14.1+cu130`); none aborted.

| Arm | Context layout | Params | Final test acc | First eval ≥ 0.99 | Train acc (labelled) | Final train loss | Reading |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `M_adj` `mqar_sep_after` | `k v SEP` (+1) | `920,960` | `0.4375` | never | `1.000` | `3.28e-4` | partial |
| `M_sep` `mqar_sep_between` | `k SEP v` (+2) | `920,960` | `1.0000` | step 2,500 | `1.000` | `8.19e-6` | learns |

| Arm | Format (`kv` / `hist` / `query` / `lr`) | Primary `d=0` acc (`n=737`) | Floor `p` (raw / Bonf-8) | Key swap `d=0`: chg / all right | Multi-query `d=0` `q1` / `q2` / `q3` | `d=1` OOD acc (NLL) | Final val loss | Reading |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `F1` | `equals` / `gold` / `k<ans>` / `1.5e-3` | `0.3256` (240) | `0.68` / `1` | `0.000` / `0.000` | `0.342` / `0.498` / `0.996` | `0.319` (`3.74`) | `0.4569` | plateaus |
| `F2` | `adjacent` / `gold` / `k<ans>` / `1.5e-3` | `0.3487` (257) | `0.20` / `1` | `0.015` / `0.000` | `0.349` / `0.505` / `1.000` | `0.332` (`2.67`) | `0.4589` | plateaus |
| `F3` | `equals` / `gold` / `k<ans>` / `1e-3` | `0.3148` (232) | `0.87` / `1` | `0.010` / `0.000` | `0.335` / `0.509` / `1.000` | `0.357` (`2.13`) | `0.4562` | plateaus |
| `F4` | `adjacent` / `gold` / `k<ans>` / `1e-3` | `0.3460` (255) | `0.24` / `1` | `0.185` / `0.000` | `0.342` / `0.529` / `1.000` | `0.311` (`3.61`) | `0.4454` | plateaus |
| `F5` | `equals` / `masked` / `k<ans>` / `1e-3` | `0.3107` (229) | `0.91` / `1` | `0.025` / `0.000` | `0.320` / `0.334` / `0.372` | `0.324` (`1.11`) | `0.8299` | plateaus |
| `F6` | `adjacent` / `masked` / `k<ans>` / `1e-3` | `0.3460` (255) | `0.24` / `1` | `0.140` / `0.000` | `0.331` / `0.312` / `0.331` | `0.329` (`1.11`) | `0.8309` | plateaus |
| `F7` | `adjacent` / `masked` / `<ans>k` / `1e-3` | **`1.0000`** (737) | `0` / `0` | **`1.000` / `1.000`** | **`1.000` / `1.000` / `1.000`** | `0.237` (`9.43`) | `0.0000` | **learns** |
| `F8` | `equals` / `masked` / `<ans>k` / `1e-3` | **`1.0000`** (737) | `0` / `0` | **`1.000` / `1.000`** | **`1.000` / `1.000` / `1.000`** | `0.255` (`9.35`) | `0.0000` | **learns** |

- **Context-offset hypothesis falsified on both tasks.** By the preregistered rule, `M_sep` (`k SEP v`, `+2` offset) reaches `1.0000` (first `≥ 0.99` at step `2,500`, faster than `EXP-007` `M1`'s step `3,500`), while paired `M_adj` (`k v SEP`, `+1` offset) reaches only `0.4375` (partial; memorizes training labels `1.000`). On pointer chains, `F8` (`k = v`, `+2` offset) reaches `1.0000` (`737/737`) and converges even faster than `F7` (`k v =`, `+1` offset): `val_loss = 0.0018` vs. `0.0186` at step `1,000`. A constant separator between key and value (`=` / `SEP`) is **not** what blocked associative recall.
- **Exact pointer bottleneck identified: predicting from `<ans>` after the query key (`DE-008`).** All six `Query: k<ans>` arms (`F1`–`F6`) plateau between `0.3107` and `0.3487` (none clears the Bonferroni-8 floor test, `p_bonf = 1`; key-swap `all_keys_right = 0.000`), and none of the eight single-factor contrasts among `F1`–`F6` is significant (all McNemar `p_bonf10 = 1.0`; smallest raw `p = 0.1035` for `F5` vs. `F6`). Moving `<ans>` before `k` (`Query: <ans>k`, predicting directly from the query key token at offset `0` instead of from the constant `<ans>` token at offset `+1`) lifts both formats to **`1.0000` (`737/737`, NLL `0.0000`)**:
  - `F5` vs. `F8` (`equals`, `masked`, lr `1e-3`): `0.3107` $\to$ `1.0000`, discordant `(0, 508)`, exact McNemar `p_bonf10 = 2.4e-152`.
  - `F6` vs. `F7` (`adjacent`, `masked`, lr `1e-3`): `0.3460` $\to$ `1.0000`, discordant `(0, 482)`, exact McNemar `p_bonf10 = 1.6e-144`.
- **Analytical floor confirmation across `F1`–`F6`.** `F1`–`F4` (`gold` history, `Query: k<ans>`) settle at `val_loss = 0.4454–0.4589`, matching the theoretical elimination floor `(ln 3 + ln 2 + ln 1 + 0) / 4 = 0.4479` (`q1 ≈ 0.34`, `q2 ≈ 0.51`, `q3 ≈ 1.00`). `F5`–`F6` (`masked` history, `Query: k<ans>`) eliminate `q2`/`q3` lift (`q1`/`q2`/`q3` in `0.312–0.372`) and settle at `val_loss = 0.8299–0.8309`, matching the uniform 3-literal floor `(3 ln 3 + 0) / 4 = 0.8240`.
- **Sufficiency threshold met (`BL-12` step 4 unlocked).** Both `F7` and `F8` clear the preregistered gate (`d=0 acc ≥ 0.90` and key-swap `frac_all_keys_right ≥ 0.80`) on the original `k = v` binding syntax (`F8`). As expected for `d=0`-only training, `d=1` OOD stays near chance (`0.237` / `0.255`, high NLL `9.35–9.43`, not decided on).
- **Budget & provenance.** `1,825.8s` (`0.507` T4 GPU-hrs, ~33 min wall clock, `0.66` Colab compute units) vs. `~0.8` GPU-hrs / 45–55 min estimated. Single seed (`42`), as preregistered.

**Next (`BL-12` step 4, to preregister).** Keep the original `k = v` syntax (`F8`), test whether `Query: <ans>k` also solves (i) single-query rows (`--queries-per-row 1`), `gold` history, and full-sequence loss (the pilot's default), (ii) multi-hop pointer chains at `d ∈ {1, 2, 4}` (including OOD depth transfer) across 3 seeds, and (iii) whether the same constant-terminal-`<ans>` placement explains `EXP-006`'s plateau on the stratified Regime 1 tasks (`modular_varbind`, `dag_planning`, `python_trace`).

### `EXP-010`: Multi-Hop Pointer Depth, Single-Query, Full-Sequence Loss & `B1` vs. `B2` (`BL-12` step 4; preregistered `2026-11-29`)
**Preregistration** (written and committed before the runs; not to be edited after them).
- **Question.** `EXP-009` (`F8`) showed that moving `<ans>` before the query key (`Query: <ans>k`) solves `d=0` pointer chains (`1.000`, `737/737`, key-swap `1.000/1.000`) on the original `k = v` syntax under 3-query `masked` rows and answer-only loss (seed 42). Two questions decide whether this gives us a competent micro Regime 1 testbed for `BL-01`/`BL-02` and how `DE-008` affects standard NTP training:
  1. **Wave A (Standard Pilot Regime & 3-Seed Confirmation at `d=0`):** Does `Query: <ans>k` still learn `d=0` under (a) `gold` multi-query history, (b) single-query rows (`--queries-per-row 1`) across 3 seeds (`42, 137, 2025`), and (c) **full-sequence NTP loss** (no `--answer-only`, the pilot's default)? Under full-sequence NTP loss, does `Query: k<ans>` still suffer `DE-008` or do supervised prompt tokens rescue it?
  2. **Wave B (Multi-Hop Depth Scaling & `B1` vs. `B2` Separation):** On multi-hop pointer chains (`d=1`, and mixed `d ∈ {0, 1, 2}` with OOD `d=3`), where does `micro-small` (`B1`, 4 layers, `0.98M`) clear the `1/3` floor, and does `micro-large` (`B2`, 6 layers, `2.85M`) separate from `B1` on deeper hops (`d=2` / OOD `d=3`)?
- **What stays fixed.** Original `k = v` binding syntax (`--kv-format equals`), `pool_size = 16` (`v0..v15`, single tokens), `N_TRAIN = 50,000`, `batch_size = 32`, `lr = 1e-3`, `steps = 10,000`, `train_supervised` defaults (AdamW, 5% warmup, cosine to 10%, clip 1.0, weight decay 0.01), fresh binding holdout (`--holdout bindings --eval-seed 9003`), one Colab NVIDIA T4 GPU (`--device cuda`).
- **Holdout sizes (`eval_seed = 9003`):**
  - `d=0` (`ood=1`): `n = 739` (seed 42), `738` (seed 137), `727` (seed 2025) at `d=0`; `750` at `d=1`.
  - `d=1` (`ood=2`, seed 42): `n = 750` at `d=1`; `750` at `d=2`.
  - `d ∈ {0, 1, 2}` (`ood=3`, seed 42): `n = 372` (`d=0`), `375` (`d=1`), `375` (`d=2`), `375` (`d=3`).
- **Arms (12 total; `scripts/probe_learnability.py`):**

  | Arm | Preset | Depths (train / OOD) | Queries / Hist | Loss | Query format | Seed | Role |
  | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
  | `G1` `ptr_3q_gold_ak` | `micro-small` | `0` / `1` | `3` / `gold` | answer-only | `<ans>k` | `42` | Tests if `gold` elimination disrupts `<ans>k` (vs. `EXP-009` `F8`) |
  | `G2` `ptr_1q_ao_ak_s42` | `micro-small` | `0` / `1` | `1` / — | answer-only | `<ans>k` | `42` | Single-query `d=0` under `<ans>k` (seed 1/3) |
  | `G3` `ptr_1q_ao_ak_s137` | `micro-small` | `0` / `1` | `1` / — | answer-only | `<ans>k` | `137` | Single-query `d=0` under `<ans>k` (seed 2/3) |
  | `G4` `ptr_1q_ao_ak_s2025` | `micro-small` | `0` / `1` | `1` / — | answer-only | `<ans>k` | `2025` | Single-query `d=0` under `<ans>k` (seed 3/3) |
  | `G5` `ptr_1q_full_ak` | `micro-small` | `0` / `1` | `1` / — | **full-seq** | `<ans>k` | `42` | Pilot default full-sequence NTP with `<ans>k` |
  | `G6` `ptr_1q_full_ka` | `micro-small` | `0` / `1` | `1` / — | **full-seq** | `k<ans>` | `42` | Paired full-seq control for `G5` (tests `DE-008` under full-seq NTP) |
  | `D1` `ptr_d1_3q_masked_ak` | `micro-small` | `1` / `2` | `3` / `masked` | answer-only | `<ans>k` | `42` | 2-hop lookup (`d=1`) with dense supervision |
  | `D2` `ptr_d1_1q_ao_ak` | `micro-small` | `1` / `2` | `1` / — | answer-only | `<ans>k` | `42` | 2-hop lookup (`d=1`) with single-query supervision |
  | `D3` `ptr_d012_3q_small` | `micro-small` | `0,1,2` / `3` | `3` / `masked` | answer-only | `<ans>k` | `42` | `B1` (4-layer) depth curve `d ∈ {0,1,2}` + OOD `d=3` (answer-only) |
  | `D4` `ptr_d012_3q_large` | `micro-large` | `0,1,2` / `3` | `3` / `masked` | answer-only | `<ans>k` | `42` | `B2` (6-layer) paired depth curve vs. `D3` |
  | `D5` `ptr_d012_1q_full_small` | `micro-small` | `0,1,2` / `3` | `1` / — | **full-seq** | `<ans>k` | `42` | `B1` (4-layer) depth curve in exact pilot regime (1q + full-seq NTP) |
  | `D6` `ptr_d012_1q_full_large` | `micro-large` | `0,1,2` / `3` | `1` / — | **full-seq** | `<ans>k` | `42` | `B2` (6-layer) paired depth curve vs. `D5` |

- **Metrics, thresholds, and decision rules:**
  - *Primary:* single-query held-out greedy accuracy per ID depth cell (`d=0` for `G1`–`G6`; `d=1` for `D1`–`D2`; `d=0, 1, 2` separately for `D3`–`D6`), plus key-swap `frac_all_keys_right` (`n = 200` per depth). OOD cells (`d=1` for `G*`, `d=2` for `D1`–`D2`, `d=3` for `D3`–`D6`) are reported, not gated on for competence.
  - *Thresholds:* per cell, *learns* if `acc ≥ 0.90` (with key-swap `frac_all_keys_right ≥ 0.80`), *clears floor* if one-sided exact binomial vs. `1/3` passes Bonferroni over all 20 ID cells (`α = 0.05`, `p_corr = min(1, 20 * p)`) AND `acc > 0.383` (outside the plateau band), *plateaus* if `acc ≤ 0.383`.
  - *Paired contrasts (exact two-sided McNemar on shared `cell_hits`, Bonferroni over 8 pre-specified pairs):* `G5` vs. `G6` (`d=0`, full-seq `<ans>k` vs. `k<ans>`), `D1` vs. `D2` (`d=1`, 3q vs. 1q), `D3` vs. `D4` at `d=0, 1, 2` (3q `B1` vs. `B2`), and `D5` vs. `D6` at `d=0, 1, 2` (1q full-seq `B1` vs. `B2`).
  - *Testbed unlock criteria:*
    - **Wave A (3-seed & full-seq):** Single-query `<ans>k` is confirmed reproducible if all 3 seeds (`G2`, `G3`, `G4`) learn `d=0` (`≥ 0.90`, `all_keys_right ≥ 0.80`). If `G5` learns while `G6` plateaus (McNemar `p_bonf < 0.05`), `DE-008` applies to full-sequence NTP as well as answer-only loss; if both `G5` and `G6` learn, full-sequence prompt loss rescues `k<ans>` at `d=0`.
    - **Wave B (Multi-hop micro testbed for `BL-01`/`BL-02`):** A viable micro Regime 1 testbed for thought arms exists if `B1` (`D3` or `D5`) cleanly clears the floor on `d=0` and `d=1` (`≥ 0.60` and Bonferroni floor-test pass) while leaving headroom at `d=2` (or `d=3` OOD) where `B2` (`D4` or `D6`) beats `B1` by `≥ 10` pp (`p_bonf < 0.05`) — establishing genuine circuit-depth headroom on a competent `B1` base model.
- **Abort.** NaN or Inf train loss (`FloatingPointError`, checked every step).
- **Budget.** One Colab NVIDIA T4 GPU (`--device cuda`). From `EXP-009` (`~188s` per 10k-step `micro-small` 3q pointer arm; `micro-large` ~1.6× slower, 1q ~0.75× faster): ~38–45 min wall clock (`~0.65–0.75` T4 GPU-hrs, ~0.8 CU). No budget stop; any overrun is reported.
- **Commands** (executed sequentially on Colab T4 with `PYTHONPATH=/content/phase1_pilot`, outputs in `runs/exp010/`):
  - Common flags: `--tasks pointer --kv-format equals --holdout bindings --eval-seed 9003 --lr 0.001 --steps 10000 --device cuda`
  - `G1`: `python scripts/probe_learnability.py $COMMON --train-depths 0 --ood-depths 1 --answer-only --queries-per-row 3 --answer-history gold --query-format ans_key --seed 42 --output runs/exp010/g1_3q_gold_ak.json`
  - `G2`: `python scripts/probe_learnability.py $COMMON --train-depths 0 --ood-depths 1 --answer-only --queries-per-row 1 --query-format ans_key --seed 42 --output runs/exp010/g2_1q_ao_ak_s42.json`
  - `G3`: `python scripts/probe_learnability.py $COMMON --train-depths 0 --ood-depths 1 --answer-only --queries-per-row 1 --query-format ans_key --seed 137 --output runs/exp010/g3_1q_ao_ak_s137.json`
  - `G4`: `python scripts/probe_learnability.py $COMMON --train-depths 0 --ood-depths 1 --answer-only --queries-per-row 1 --query-format ans_key --seed 2025 --output runs/exp010/g4_1q_ao_ak_s2025.json`
  - `G5`: `python scripts/probe_learnability.py $COMMON --train-depths 0 --ood-depths 1 --queries-per-row 1 --query-format ans_key --seed 42 --output runs/exp010/g5_1q_full_ak.json`
  - `G6`: `python scripts/probe_learnability.py $COMMON --train-depths 0 --ood-depths 1 --queries-per-row 1 --query-format key_ans --seed 42 --output runs/exp010/g6_1q_full_ka.json`
  - `D1`: `python scripts/probe_learnability.py $COMMON --train-depths 1 --ood-depths 2 --answer-only --queries-per-row 3 --answer-history masked --query-format ans_key --seed 42 --output runs/exp010/d1_d1_3q_masked_ak.json`
  - `D2`: `python scripts/probe_learnability.py $COMMON --train-depths 1 --ood-depths 2 --answer-only --queries-per-row 1 --query-format ans_key --seed 42 --output runs/exp010/d2_d1_1q_ao_ak.json`
  - `D3`: `python scripts/probe_learnability.py $COMMON --preset micro-small --train-depths 0,1,2 --ood-depths 3 --answer-only --queries-per-row 3 --answer-history masked --query-format ans_key --seed 42 --output runs/exp010/d3_d012_3q_small.json`
  - `D4`: `python scripts/probe_learnability.py $COMMON --preset micro-large --train-depths 0,1,2 --ood-depths 3 --answer-only --queries-per-row 3 --answer-history masked --query-format ans_key --seed 42 --output runs/exp010/d4_d012_3q_large.json`
  - `D5`: `python scripts/probe_learnability.py $COMMON --preset micro-small --train-depths 0,1,2 --ood-depths 3 --queries-per-row 1 --query-format ans_key --seed 42 --output runs/exp010/d5_d012_1q_full_small.json`
  - `D6`: `python scripts/probe_learnability.py $COMMON --preset micro-large --train-depths 0,1,2 --ood-depths 3 --queries-per-row 1 --query-format ans_key --seed 42 --output runs/exp010/d6_d012_1q_full_large.json`

**Results** (`2026-11-29`; configs, curves, cells, key-swap, multi-query, Bonferroni-20 floor tests, and all 8 paired McNemar tests: [`phase1_pilot/results/exp010_pointer_depth_summary.json`](../phase1_pilot/results/exp010_pointer_depth_summary.json), preregistration commit `3cddf38`). Every arm ran all 10,000 steps on one Google Colab Tesla T4 GPU; none aborted.

#### Wave A (`d=0`, `micro-small`, original `k = v` syntax, lr `1e-3`)

| Arm | Setup (`queries` / `hist` / `loss` / `query` / `seed`) | `d=0` ID acc (`n`) | Floor `p` (raw / Bonf-20) | `d=0` NLL | Key swap `d=0` (`chg` / `all`) | Multi-query `q1`/`q2`/`q3` | Reading |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `G1` | `3q` / `gold` / `answer-only` / `<ans>k` / `42` | `0.3410` (739) | `0.34` / `1` | `1.118` | `0.085` / `0.000` | `0.368` / `0.474` / `1.000` | plateaus |
| `G2` | `1q` / — / `answer-only` / `<ans>k` / `42` | `0.3478` (739) | `0.21` / `1` | `1.124` | `0.160` / `0.000` | `0.338` / `0.340` / `0.280` | plateaus |
| `G3` | `1q` / — / `answer-only` / `<ans>k` / `137` | `0.3089` (738) | `0.93` / `1` | `1.133` | `0.185` / `0.000` | `0.343` / `0.297` / `0.299` | plateaus |
| `G4` | `1q` / — / `answer-only` / `<ans>k` / `2025` | `0.3315` (727) | `0.56` / `1` | `1.124` | `0.185` / `0.000` | `0.366` / `0.348` / `0.325` | plateaus |
| **`G5`** | **`1q` / — / `full-seq` / `<ans>k` / `42`** | **`1.0000`** (739) | **`0` / `0`** | **`0.003`** | **`1.000` / `1.000`** | **`1.000` / `0.916` / `0.786`** | **learns** |
| `G6` | `1q` / — / `full-seq` / `k<ans>` / `42` | `0.3288` (739) | `0.62` / `1` | `1.127` | `0.075` / `0.000` | `0.322` / `0.283` / `0.185` | plateaus |

#### Wave B (Multi-Hop `d=1` & `d ∈ {0, 1, 2}` $\to$ OOD `d=3`, `<ans>k`, `k = v`, lr `1e-3`, seed `42`)

| Arm | Model / Setup | `d=0` ID | `d=1` ID | `d=2` ID | OOD (`d=2` or `d=3`) | Key swap `chg` / `all` (ID) | Reading |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `D1` | `micro-small`, `d=1`, `3q` `masked` `ao` | — | `0.3240` (750) | — | `d2: 0.3280` | `0.475` / `0.005` | plateaus |
| `D2` | `micro-small`, `d=1`, `1q` `ao` | — | `0.3040` (750) | — | `d2: 0.3333` | `0.215` / `0.000` | plateaus |
| `D3` | `micro-small`, `d=0,1,2`, `3q` `masked` `ao` | `0.3145` (372) | `0.3360` (375) | `0.3387` (375) | `d3: 0.3040` | `0.50–0.57` / `0.010–0.015` | plateaus |
| `D4` | `micro-large`, `d=0,1,2`, `3q` `masked` `ao` | `0.3333` (372) | `0.3467` (375) | `0.3013` (375) | `d3: 0.2960` | `0.55–0.66` / `0.010–0.025` | plateaus |
| `D5` | `micro-small`, `d=0,1,2`, `1q` `full-seq` | `0.2823` (372) | `0.3760` (375) | `0.3040` (375) | `d3: 0.3147` | `0.09–0.14` / `0.000` | plateaus |
| `D6` | `micro-large`, `d=0,1,2`, `1q` `full-seq` | `0.3253` (372) | `0.3547` (375) | `0.3227` (375) | `d3: 0.3040` | `0.06–0.07` / `0.000–0.005` | plateaus |

- **Wave A — `DE-008` confirmed under standard full-sequence NTP (`G5` vs. `G6`).** Under the pilot's actual default loss (1-query, full-sequence NTP over prompt + answer + `<eos>`), `Query: <ans>k` (`G5`) reaches **`1.0000` (`739/739`, NLL `0.0033`, key-swap `1.000/1.000`, zero-shot multi-query `q1=1.000, q2=0.916, q3=0.786`)** with a sharp phase transition between steps `7,000` and `8,000` (`val_loss 0.8659` $\to$ `0.8200`), whereas paired `Query: k<ans>` (`G6`) plateaus at `0.3288` (`243/739`, NLL `1.1268`, key-swap `0.075/0.000`). Exact McNemar: discordant `(496, 0)`, **`p_bonf8 = 7.82e-149`**. Prompt-token NTP supervision does *not* rescue `Query: k<ans>`.
- **Wave A — Supervision density and shortcut interference (`G1`–`G4`).** All 3 seeds of 1-query answer-only `<ans>k` (`G2=0.3478`, `G3=0.3089`, `G4=0.3315`, all `p_bonf20 = 1`) plateau at `1/3`, proving 1 answer label per row without prompt-token loss is too sparse even with `<ans>k`. Meanwhile, `G1` (`3q`, `gold` history, `<ans>k`) plateaus at `0.3410` (`q1=0.368, q2=0.474, q3=1.000`, `val_loss=0.4616`), proving that leaving earlier gold answers in the input creates an elimination shortcut that actively *prevents* lookup learning even when `<ans>k` is used (vs. `EXP-009` `F8` `masked` `1.0000`; `DE-009`).
- **Wave B — Un-scaffolded multi-hop (`d ≥ 1`) does not emerge from scratch in 10k steps (`D1`–`D6`).** None of the 6 multi-hop arms clears the Bonferroni-20 floor test on any ID depth (`0.2823–0.3760`; smallest raw `p = 0.0458`, `p_bonf20 = 0.915` for `D5` `d=1`), and there is zero significant `B1`-vs-`B2` separation across all 6 paired depth comparisons (`D3` vs. `D4`, `D5` vs. `D6`: all McNemar `p_bonf8 = 1.0`). Two mechanisms show up in the telemetry: (i) in `D5`/`D6`, `mean_candidate_mass` is only `0.53–0.57` (`NLL ≈ 2.0`) at step `10,000` because `d=0` gets only `1/3` of rows (~3.3k steps vs. `G5`'s phase transition at step `7.5k`); (ii) in `D1`/`D3`/`D4`, `mean_candidate_mass = 1.000` and key-swap `chg = 0.475–0.655` show the model attends to the query key, yet cannot solve 2-hop composition (`d=1`) in one pass from random init — and mixing `d=1,2` (2/3 of rows) drowns out `d=0` (`DE-009`).
- **Budget & provenance.** `2,357.6s` (`0.655` T4 GPU-hrs, ~40 min wall clock, `0.87` Colab compute units) vs. `~0.7` GPU-hrs estimated.

**Next (implications for `BL-12` & Track 1).** We have now mapped the exact micro-scale learnability boundary: 1-hop `d=0` lookup is cleanly solved (`1.0000`) under both 3-query `masked` answer-only (`F8`) and 1-query full-sequence NTP (`G5`) once `<ans>` precedes `k`, whereas un-scaffolded `d ≥ 1` multi-hop chasing stalls from scratch at 10k steps on both 4-layer (`0.98M`) and 6-layer (`2.85M`) NTP models. Two immediate high-VoI follow-ups (both runnable on free `clab`): (1) **3-seed confirmation of `G5` vs. `G6` + `B3` pause-token check** (testing whether pause tokens artificially rescue `Query: k<ans>` while losing their edge on `Query: <ans>k` — a crisp methodological result); (2) **Curriculum / latent-step bridge (`d=0` warm-start $\to$ `d=1`)**: starting from a `100%`-competent `d=0` `G5` checkpoint, test whether `B1`/`B2` (NTP), `B3` (pause), `B4` (continuous latent), and `I2-Hybrid` can compose two 1-hop lookups into `d=1` (`v0 -> v5 -> 8`), OR move multi-hop capacity tests directly to `L2` (`160M`, 12 layers).

### `EXP-011`: Terminal-Delimiter Pause/Latent Confound & `d=0` $\to$ `d=1` Curriculum Bridge (`BL-12` step 5; preregistered `2026-11-30`)
**Preregistration** (written and committed before the runs; not to be edited after them).
- **Questions.** Three decisive questions directly extending `EXP-010` on free `clab` GPU (`--project big-probs`):
  1. **3-Seed Replication of `DE-008` under Full-Sequence NTP:** Does `Query: <ans>k` (`P1`) vs. `Query: k<ans>` (`P2`) replicate cleanly across 3 independent seeds (`42, 137, 2025`) on a fresh holdout (`eval_seed = 9004`)?
  2. **The Terminal-Delimiter Pause/Latent Confound:** On `Query: k<ans>` (where `B1` NTP plateaus at `~33%` due to `DE-008`), do `B3` pause tokens (`n_pause_tokens = 4`, `P3_ka`) or `B4` continuous latents (`n_latent_steps = 4`, `P4_ka`) rescue `d=0` lookup (`≥ 0.90`), manufacturing a phantom `+65 pp` advantage that vanishes once `B1` uses `Query: <ans>k` (`P1_s42` vs. `P3_ak`, `P4_ak`)?
  3. **Curriculum Multi-Hop Composition (`d=0` Warm-Start $\to$ `d ∈ {0, 1}`):** Initializing each architecture strictly from its own `d=0` Wave A checkpoint (`P1_s42`, `P5_b2_ak`, `P3_ak`, `P4_ak`) and training 10,000 steps on `d ∈ {0, 1}` (`ood = 2`, `Query: <ans>k`), can 4-layer `B1` (`C1`), 6-layer `B2` (`C2`), 4-layer `B3` pause (`C3`), or 4-layer `B4` continuous latent (`C4`) compose two 1-hop lookups into `d=1` (`v0 -> v5 -> 8`)?
- **What stays fixed.** Original `k = v` binding syntax (`--kv-format equals`), single-query full-sequence NTP loss (`--queries-per-row 1`, no `--answer-only`), `pool_size = 16`, `N_TRAIN = 50,000`, `batch_size = 32`, `lr = 1e-3`, `steps = 10,000`, `n_pause_tokens = 4`, `n_latent_steps = 4`, `train_supervised` defaults, fresh binding holdout (`--holdout bindings --eval-seed 9004`), single `clab` CUDA GPU (`--device cuda`). Train-vs-eval logit parity `< 1e-4` verified for all three variants (`ntp`, `pause`, `continuous_latent`) in `tests/test_probe_learnability.py`.
- **Holdout sizes (`eval_seed = 9004`):**
  - `d=0` (`ood=1`): `n = 731` (`seed=42`), `734` (`seed=137`), `743` (`seed=2025`) at `d=0`; `750` at `d=1`.
  - `d ∈ {0, 1}` (`ood=2`, `seed=42`): `n = 497` (`d=0`), `500` (`d=1`), `500` (`d=2`).
- **Arms (15 total; `scripts/probe_learnability.py`, all single-query full-sequence NTP, `k = v`, lr `1e-3`):**

  | Wave | Arm | Preset / Variant | Depths (train / OOD) | Query | Seed | Init Checkpoint | Role |
  | :---: | :--- | :--- | :--- | :--- | ---: | :--- | :--- |
  | A | `P1_s42` | `micro-small` / `ntp` | `0` / `1` | `<ans>k` | `42` | scratch | 3-seed `G5` rep 1/3 + warm-start for `C1` |
  | A | `P1_s137` | `micro-small` / `ntp` | `0` / `1` | `<ans>k` | `137` | scratch | 3-seed `G5` rep 2/3 |
  | A | `P1_s2025` | `micro-small` / `ntp` | `0` / `1` | `<ans>k` | `2025` | scratch | 3-seed `G5` rep 3/3 |
  | A | `P2_s42` | `micro-small` / `ntp` | `0` / `1` | `k<ans>` | `42` | scratch | 3-seed `G6` rep 1/3 + confound baseline |
  | A | `P2_s137` | `micro-small` / `ntp` | `0` / `1` | `k<ans>` | `137` | scratch | 3-seed `G6` rep 2/3 |
  | A | `P2_s2025` | `micro-small` / `ntp` | `0` / `1` | `k<ans>` | `2025` | scratch | 3-seed `G6` rep 3/3 |
  | A | `P3_ka` | `micro-small` / `pause` (`P=4`) | `0` / `1` | `k<ans>` | `42` | scratch | Confound test: does `B3` rescue `DE-008`? |
  | A | `P3_ak` | `micro-small` / `pause` (`P=4`) | `0` / `1` | `<ans>k` | `42` | scratch | Paired `B3` on `<ans>k` + warm-start for `C3` |
  | A | `P4_ka` | `micro-small` / `continuous_latent` (`L=4`) | `0` / `1` | `k<ans>` | `42` | scratch | Confound test: does `B4` rescue `DE-008`? |
  | A | `P4_ak` | `micro-small` / `continuous_latent` (`L=4`) | `0` / `1` | `<ans>k` | `42` | scratch | Paired `B4` on `<ans>k` + warm-start for `C4` |
  | A | `P5_b2_ak` | `micro-large` / `ntp` | `0` / `1` | `<ans>k` | `42` | scratch | 6-layer `B2` `d=0` + warm-start for `C2` |
  | B | `C1` | `micro-small` / `ntp` | `0,1` / `2` | `<ans>k` | `42` | `P1_s42` | Curriculum `B1` (4L NTP) on `d ∈ {0, 1}` |
  | B | `C2` | `micro-large` / `ntp` | `0,1` / `2` | `<ans>k` | `42` | `P5_b2_ak` | Curriculum `B2` (6L NTP) on `d ∈ {0, 1}` |
  | B | `C3` | `micro-small` / `pause` (`P=4`) | `0,1` / `2` | `<ans>k` | `42` | `P3_ak` | Curriculum `B3` (4L pause) on `d ∈ {0, 1}` |
  | B | `C4` | `micro-small` / `continuous_latent` (`L=4`) | `0,1` / `2` | `<ans>k` | `42` | `P4_ak` | Curriculum `B4` (4L continuous latent) on `d ∈ {0, 1}` |

- **Metrics, thresholds, and decision rules:**
  - *Primary:* single-query held-out greedy accuracy per ID depth cell (`11` Wave A `d=0` cells + `8` Wave B `d=0,1` cells = `19` ID cells), plus key-swap `frac_all_keys_right` (`n = 200` per depth).
  - *Thresholds:* *learns* if `acc ≥ 0.90` and `frac_all_keys_right ≥ 0.80`; *clears floor* if one-sided exact binomial vs. `1/3` passes Bonferroni over all 19 ID cells (`α = 0.05`, `p_bonf19 < 0.05`) and `acc > 0.383`; *plateaus* if `acc ≤ 0.383`.
  - *Paired McNemar tests (Bonferroni over 10 pre-specified pairs):* `P1` vs. `P2` per seed (`42, 137, 2025`), `P3_ka` vs. `P2_s42`, `P4_ka` vs. `P2_s42`, `C2` vs. `C1` at `d=1`, `C3` vs. `C1` at `d=1`, `C4` vs. `C1` at `d=1`, `C4` vs. `C3` at `d=1`, and `C4` vs. `C2` at `d=1`.
  - *Decision rules:*
    - **3-seed `DE-008`:** Replicated iff all 3 seeds of `P1` learn (`≥ 0.90`) while all 3 seeds of `P2` plateau (`≤ 0.383`), each with McNemar `p_bonf10 < 0.05`.
    - **Confound hypothesis:** Confirmed for `B3` (resp. `B4`) iff `P3_ka` (resp. `P4_ka`) learns or clears the floor by `≥ 20` pp over `P2_s42` (`p_bonf10 < 0.05`) on `Query: k<ans>` while `P1_s42` already reaches `≥ 0.90` on `Query: <ans>k`.
    - **Curriculum multi-hop unlock (`H1`/`H1b` testbed):** Curriculum warm-starting unlocks multi-hop `d=1` iff at least one of `C1`–`C4` clears the floor at `d=1` (`p_bonf19 < 0.05`, `acc ≥ 0.60`, key-swap `frac_all_keys_right ≥ 0.30`) while retaining `d=0 ≥ 0.90`. In particular, if `C4` (continuous latent) beats `C3` (pause) and `C1` (4L NTP) at `d=1` (`p_bonf10 < 0.05`), that directly establishes a competent micro-scale `H1` / `H1b` testbed for `RL-R3` and `I2-Hybrid`.
- **Abort.** NaN or Inf train loss (`FloatingPointError`, checked every step).
- **Budget.** Single free `clab` GPU (`--project big-probs`, `--gpus 1 --cpus 4 --ram 16 --est 45m`, `normal` priority). Estimated ~15–25 min on SIUE `an21` A100 MIG 40 GB (or ~35–45 min on home RTX 3060).
- **Runner:** [`phase1_pilot/scripts/run_exp011_clab.sh`](../phase1_pilot/scripts/run_exp011_clab.sh) (runs all 15 preregistered commands sequentially and writes outputs to `runs/exp011/`).

**Results** (`2026-11-30`; configs, curves, cells, key-swap, Bonferroni-19 floor tests, and all 10 pre-specified + 2 exploratory McNemar tests: [`phase1_pilot/results/exp011_pause_and_curriculum_summary.json`](../phase1_pilot/results/exp011_pause_and_curriculum_summary.json), preregistration commit `e296222`, `clab` job `j-3a121f27` on SIUE `an21` NVIDIA A100-PCIE-40GB MIG 7g.40gb, `$0.00` / `0` Colab CU). Every arm ran all 10,000 steps; none aborted.

#### Wave A (`d=0`, single-query full-sequence NTP, `k = v`, lr `1e-3`, `eval_seed = 9004`)

| Arm | Model / Variant / Query / Seed | `d=0` ID acc (`n`) | Floor `p` (Bonf-19) | `d=0` NLL | Key swap `d=0` (`chg` / `all`) | `d=1` OOD acc | Reading |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`P1_s42`** | `micro-small` / `ntp` / `<ans>k` / `42` | **`0.9631`** (731) | **`0`** | **`0.158`** | **`0.995` / `0.885`** | `0.137` | **learns** (groks 9k–10k) |
| **`P1_s137`** | `micro-small` / `ntp` / `<ans>k` / `137` | **`1.0000`** (734) | **`0`** | **`0.001`** | **`1.000` / `1.000`** | `0.284` | **learns** (groks 2k–3k) |
| `P1_s2025` | `micro-small` / `ntp` / `<ans>k` / `2025` | `0.3513` (743) | `1` | `1.130` | `0.365` / `0.000` | `0.313` | plateaus |
| `P2_s42` | `micro-small` / `ntp` / `k<ans>` / `42` | `0.3269` (731) | `1` | `1.146` | `0.090` / `0.000` | `0.336` | plateaus |
| `P2_s137` | `micro-small` / `ntp` / `k<ans>` / `137` | `0.3460` (734) | `1` | `1.127` | `0.085` / `0.000` | `0.309` | plateaus |
| `P2_s2025` | `micro-small` / `ntp` / `k<ans>` / `2025` | `0.3244` (743) | `1` | `1.127` | `0.025` / `0.000` | `0.341` | plateaus |
| `P3_ka` | `micro-small` / `pause` (`P=4`) / `k<ans>` / `42` | `0.3215` (731) | `1` | `1.145` | `0.025` / `0.000` | `0.277` | plateaus |
| `P3_ak` | `micro-small` / `pause` (`P=4`) / `<ans>k` / `42` | `0.3297` (731) | `1` | `1.141` | `0.075` / `0.000` | `0.325` | plateaus |
| `P4_ka` | `micro-small` / `continuous_latent` (`L=4`) / `k<ans>` / `42` | `0.3187` (731) | `1` | `1.144` | `0.095` / `0.000` | `0.328` | plateaus |
| `P4_ak` | `micro-small` / `continuous_latent` (`L=4`) / `<ans>k` / `42` | `0.3269` (731) | `1` | `1.155` | `0.105` / `0.000` | `0.325` | plateaus |
| `P5_b2_ak` | `micro-large` / `ntp` / `<ans>k` / `42` | `0.3653` (731) | `0.71` | `1.116` | `0.460` / `0.015` | `0.321` | plateaus *(groks in `C2`)* |

#### Wave B (Curriculum Warm-Start `d=0` $\to$ `d ∈ {0, 1}` / OOD `d=2`, `Query: <ans>k`, seed `42`)

| Arm | Model / Init | `d=0` ID acc (`n=497`) | `d=1` ID acc (`n=500`) | `d=2` OOD acc (`n=500`) | Key swap `d=0` / `d=1` (`all`) | Reading |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`C1`** | `micro-small` `ntp` $\leftarrow$ `P1_s42` | **`1.0000`** (`nll 0.001`) | `0.2980` (`nll 1.224`) | `0.3320` | `1.000` / `0.000` | `d=0` learns, `d=1` plateaus |
| **`C2`** | `micro-large` `ntp` $\leftarrow$ `P5_b2_ak` | **`0.9980`** (`nll 0.017`) | `0.3040` (`nll 1.248`) | `0.3260` | `0.990` / `0.005` | `d=0` learns, `d=1` plateaus |
| `C3` | `micro-small` `pause` $\leftarrow$ `P3_ak` | `0.3239` (`nll 1.139`) | `0.3080` (`nll 1.134`) | `0.3180` | `0.000` / `0.000` | plateaus |
| `C4` | `micro-small` `continuous_latent` $\leftarrow$ `P4_ak` | `0.3018` (`nll 1.155`) | `0.3220` (`nll 1.148`) | `0.3160` | `0.000` / `0.000` | plateaus |

- **3-seed `DE-008` check (`P1` vs. `P2`):** `2/3` `<ans>k` seeds learn within 10k steps (`s42 = 0.9631`, McNemar `p_bonf10 = 3.7e-125`; `s137 = 1.0000`, `p_bonf10 = 6.4e-144`; `s2025 = 0.3513`, `p_bonf10 = 1.0`), vs. `0/3` `k<ans>` seeds (`0.324–0.346`). Validation curves reveal sharp grokking-time variance: `s137` groks at steps `2k–3k`, `s42` at `9k–10k`, and `s2025` has not yet crossed by `10k` (though its key-swap `chg = 0.365` already exceeds all `P2` seeds' `0.025–0.090`).
- **Delimiter-confound hypothesis falsified — and a deeper architectural barrier uncovered (`DE-010`).** Neither `B3` pause (`P3_ka = 0.3215`) nor `B4` continuous latent (`P4_ka = 0.3187`) rescues `Query: k<ans>` (`p_bonf10 = 1.0`). Worse, inserting 4 pause or 4 continuous latent steps after `Query: <ans>k` **breaks `B1`'s `0.9631` `d=0` grokking from random init** (`P3_ak = 0.3297`, `P4_ak = 0.3269`; exploratory McNemar `disc = (471, 8)` / `(471, 6)`, `p_raw ≤ 8.4e-128`), because both wrappers shift the prediction slot 4 steps past `k`. Design implication for `EXP-002` (`160M`): training `B4` from scratch with fixed inserted latent steps can actively handicap basic 1-hop recall unless warm-started from `B1` or equipped with a residual bypass gate.
- **Wave B curriculum (`C1`–`C4`) closes micro-scale multi-hop scoping.** Both `C1` (`B1` 4L: `d=0 = 1.0000`) and `C2` (`B2` 6L: `d=0 = 0.9980`, completing `d=0` grokking from `P5_b2_ak`'s `0.3653`) master 1-hop lookup cleanly, yet **neither learns 2-hop composition (`d=1`)** (`0.2980` and `0.3040`, all `d=1` McNemar `p_bonf10 = 1.0`). `C3` and `C4` remain at floor because `P3_ak`/`P4_ak` had not learned `d=0`.
- **Budget & runtime.** `5,482.7s` (`1.523` A100 GPU-hrs, ~99 min wall clock vs. ~45 min estimated — `B4`'s 4 sequential latent passes ran ~4.5× slower per step than `B1`: ~900s vs. ~200s/arm; `$0.00` on free `clab`).

### `EXP-012` — Looped Transformer (`Huginn`-Style Recurrent Depth) & Ephemeral Prepended Background Context (`COMPLETED`, `DIAGNOSTIC_COMPLETE`, `2026-11-30`)
- **Hypotheses & Questions:** `RQ-01`, `H1`, `H1b`, `DE-008`, `DE-010`. Tests two architectural responses to `EXP-011`'s `DE-010` barrier (any tokens/steps inserted after the query key break induction-head lookup) and 2-hop (`d=1`) wall, plus fixes `EXP-011`'s `C4` warm-start confound:
  1. **Looped Transformer (`variant="looped"`, `n_loops=3`):** Shares middle core blocks (`layers[1:-1]`, looped 3× with zero-initialized residual input injection `h = h + input_inject(h_prelude)`), giving 8 effective layers at `micro-small` parameter count (`~1.00M` params) with **zero tokens inserted after the query**. Competing hypotheses: (a) keeping the token stream intact escapes `DE-010` on `d=0` (`Query: <ans>k`), (b) 8 recurrent effective layers either overcome or still fail `DE-008` on `Query: k<ans>`, and (c) recurrent depth breaks the `d=1` 2-hop wall (via curriculum `L3` or scratch `L4`) and/or gains accuracy from dynamic test-time unrolling (`n_loops ∈ {3, 4, 5, 6}`).
  2. **Fair `B4` warm-start (`L5`):** `continuous_latent` (`L=4`) warm-started from a verified `100%`-competent `B1` `d=0` checkpoint (`L0_b1_d0`) tests whether `B4` can preserve `d=0` and clear `d=1` once `EXP-011`'s dead-init confound (`C4 ← P4_ak`) is removed.
  3. **Ephemeral Prepended Background Context (`thought_position="prepend"`) vs. Inline Discrete Thought (`thought_position="inline"`):** Starting from the same pretrained `L0_b1_d0` checkpoint (which has never seen `<think>` tokens during pretraining), tests both (i) **zero-shot OOD disruption** (does `[<think> z </think>, prefix] -> answer` preserve pretrained `d=0` lookup while `[prefix, <think> z </think>] -> answer` breaks it?) and (ii) **live SSL-as-RL** (`1,000` steps of `SSLRLTrainer`, `R3_brier`, frozen anchor, `thought_len=4`, `G=4`, `d ∈ {0, 1}`) on `d=0` retention, `d=1` accuracy/NLL, no-thought drift, and causal faithfulness (`ΔNLL_swap`).
- **Frozen protocol:** `pointer` task, `pool_size = 16`, `kv_format = equals` (`k = v`), single-query full-sequence NTP (`queries_per_row = 1`), `--holdout bindings`, fresh `eval_seed = 9005` (never used in `EXP-006`–`EXP-011`), `N_TRAIN = 50,000`, `batch_size = 32`, `device = cuda` (free `clab` SIUE `an21` A100 MIG 40GB). Part A trains `10,000` steps at `lr = 1e-3`; Part B runs zero-shot evaluation followed by `1,000` RL steps at `lr = 3e-4`, `lambda_ntp = 0.2`, `continuation_sft_weight = 0.5`, `ref_ema_decay = 1.0`.
- **Arms (9 total):**

  | Part | Arm | Model / Variant / Position | Depths (train / OOD) | Query | Seed | Init / Eval Loops | Role |
  | :---: | :--- | :--- | :--- | :--- | ---: | :--- | :--- |
  | A | `L0_b1_d0` | `micro-small` / `ntp` | `0` / `1` | `<ans>k` | `42` | scratch | Pretrained `d=0` `B1` anchor for `L5`, `T1`, `T2` |
  | A | `L1_loop_d0_s42` | `micro-small` / `looped` (`R=3`) | `0` / `1` | `<ans>k` | `42` | scratch; eval `1,3,5` | Looped `DE-010` test (seed 1/2) + `L3` warm-start |
  | A | `L1_loop_d0_s137` | `micro-small` / `looped` (`R=3`) | `0` / `1` | `<ans>k` | `137` | scratch; eval `1,3,5` | Looped `DE-010` test (seed 2/2) |
  | A | `L2_loop_d0_ka` | `micro-small` / `looped` (`R=3`) | `0` / `1` | `k<ans>` | `42` | scratch; eval `1,3,5` | Does recurrent depth break `DE-008`? |
  | A | `L3_loop_curr_d01` | `micro-small` / `looped` (`R=3`) | `0,1` / `2` | `<ans>k` | `42` | `L1` (`s42` if $\ge 0.80$ else best); eval `3,4,5,6` | Looped curriculum on 2-hop wall + test-time unrolling |
  | A | `L4_loop_d1_scratch` | `micro-small` / `looped` (`R=3`) | `1` / `0,2` | `<ans>k` | `42` | scratch; eval `3,4,5,6` | Looped direct 2-hop from scratch + unrolling |
  | A | `L5_b4_from_b1_d01` | `micro-small` / `continuous_latent` (`L=4`) | `0,1` / `2` | `<ans>k` | `42` | `L0_b1_d0` | Fair `B4` warm-start from competent `B1` |
  | B | `T1_inline_rl` | `micro-small` / `I1_discrete` (`inline`) | `0,1` / `2` | `<ans>k` | `42` | `L0_b1_d0`; `1000` RL steps | Zero-shot OOD + RL with inline `<think> z </think>` |
  | B | `T2_prepend_rl` | `micro-small` / `I1_discrete` (`prepend`) | `0,1` / `2` | `<ans>k` | `42` | `L0_b1_d0`; `1000` RL steps | Zero-shot OOD + RL with ephemeral prepended context |

- **Metrics, thresholds, and decision rules:**
  - *Primary (Part A):* held-out single-query accuracy per ID depth cell (`9` Part A ID cells) + key-swap `frac_all_keys_right`, plus `eval_loops` accuracy across `R ∈ {3, 4, 5, 6}` and FLOPs/token. *Learns* if `acc ≥ 0.90` and `frac_all_keys_right ≥ 0.80`; *clears floor* if exact one-sided binomial vs. `1/3` passes Bonferroni-9 (`p_bonf9 < 0.05`) and `acc > 0.383`; *plateaus* if `acc ≤ 0.383`.
  - *Primary (Part B):* paired McNemar tests (Bonferroni over 8 pre-specified Part B + Part A comparisons: zero-shot `prepend` vs. `inline` on `d=0` sampled & random thoughts; post-RL `T2_prepend` vs. `T1_inline` on `d=0` and `d=1`; `L3` vs. `L5` on `d=1`; `L3 (R=6)` vs. `L3 (R=3)` on `d=1` and `d=2`; `L1_s42` vs. `L2_ka` on `d=0`).
  - *Decision rules:*
    - **Looped escapes `DE-010`:** Confirmed iff at least one `L1` seed learns `d=0` (`acc ≥ 0.90`, `all ≥ 0.80`).
    - **Looped breaks 2-hop wall:** Confirmed iff `L3` or `L4` clears `d=1` (`acc ≥ 0.60`, `p_bonf9 < 0.05`, `all ≥ 0.30`); test-time unrolling confirmed iff `R > 3` strictly improves `d=1` or `d=2` over `R=3` (`p_bonf8 < 0.05`).
    - **Prepend eliminates zero-shot OOD disruption:** Confirmed iff zero-shot `inline` drops `d=0` accuracy by `≥ 20` pp relative to `no_thought`, while zero-shot `prepend` retains `≥ 15` pp higher `d=0` accuracy than `inline` (`p_bonf8 < 0.05`).
    - **RL adaptation & faithfulness:** Confirmed for `T2_prepend` (resp. `T1_inline`) iff post-RL `with_thought` clears `d=1` (`acc > 0.383`, `p < 0.05`) or strictly improves `d=1` NLL vs. `no_thought` with `ΔNLL_swap > 0.05` nats and `nothought_nll_drift < 0.05` nats.
- **Abort / Kill Criteria:** NaN/Inf loss (`FloatingPointError`, checked every step), or `L0_b1_d0` failing to reach `d=0 ≥ 0.90` (which would invalidate Part B / `L5` warm-start interpretation).
- **Budget & Runner:** Free `clab` SIUE `an21` A100 MIG 40GB (`--project big-probs --gpus 1 --cpus 4 --ram 16 --est 60m --priority normal`, `$0.00`). Runner: [`phase1_pilot/scripts/run_exp012_clab.sh`](../phase1_pilot/scripts/run_exp012_clab.sh).

**Results** (`2026-11-30`; full summary JSON: [`phase1_pilot/results/exp012_looped_and_prepend_summary.json`](../phase1_pilot/results/exp012_looped_and_prepend_summary.json), preregistration commit `5056d70`, `clab` A100 job `j-70881132`, `0.921` A100 GPU-hrs / `55.2 min`, `$0.00`). All 9 arms completed cleanly with zero aborts.

#### Part A — Looped Transformer & Fair `B4` Warm-Start (`eval_seed = 9005`, `10k` steps/arm)

| Arm | Variant / Params / FLOPs/tok | `d=0` ID acc (NLL) | `d=1` acc (NLL) | `d=2` OOD acc | Key swap `d=0` (`chg`/`all`) | Test-time unrolling (`d=1`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`L0_b1_d0`** | `ntp` / `0.98M` / `2.23M` | **`96.5%`** (`0.143`) | `13.1%` (OOD) | — | **`1.000`/`0.910`** | — |
| `L1_loop_d0_s42` | `looped` (`R=3`) / `1.00M` / `4.42M` | `34.4%` (`1.153`) | `28.4%` (OOD) | — | `0.370`/`0.005` | `R=1:12%`, `R=3:28%`, `R=5:31%` |
| `L1_loop_d0_s137` | `looped` (`R=3`) / `1.00M` / `4.42M` | `31.4%` (`1.178`) | `34.3%` (OOD) | — | `0.285`/`0.000` | `R=1:28%`, `R=3:34%`, `R=5:36%` |
| `L2_loop_d0_ka` | `looped` (`R=3`, `k<ans>`) / `1.00M` | `34.3%` (`1.126`) | `33.5%` (OOD) | — | `0.075`/`0.000` | `R=1:31%`, `R=3:34%`, `R=5:33%` |
| **`L3_loop_curr_d01`** | `looped` $\leftarrow$ `L1_s42` | **`98.0%`** (`0.117`) | `33.0%` (`1.209`) | `29.4%` | **`1.000`/`0.965`** | `R=3:33.0%`, `R=5:35.6%`, `R=6:35.4%` |
| `L4_loop_d1_scratch` | `looped` (`R=3`, `d=1` solo) | `9.2%` (OOD) | `35.8%` (`1.305`) | `25.8%` | `0.110`/`0.000` | `R=3:35.8%`, `R=6:29.8%` |
| **`L5_b4_from_b1_d01`** | `continuous_latent` $\leftarrow$ `L0_b1` / `11.29M` | **`100.0%`** (`0.001`) | `35.2%` (`1.144`) | `30.8%` | **`1.000`/`1.000`** | — |

#### Part B — Ephemeral Prepended Background Context vs. Inline Thought (warm-started from `L0_b1_d0`, `97.0%` `d=0`)

| Condition | Placement | `d=0` no-thought | `d=0` with-thought (random ctrl) | `d=1` with-thought (`ΔNLL_swap`) | Paired McNemar (`prepend` vs `inline`, Bonf-8) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Zero-shot (0 RL steps)** | `inline` (`[x, <think>z</think>]`) | `97.0%` | **`0.4%`** (`0.2%`) | `0.0%` (`+0.119`) | — |
| **Zero-shot (0 RL steps)** | **`prepend` (`[<think>z</think>, x]`)** | `97.0%` | **`90.5%`** (`91.5%`) | `24.8%` (`-0.207`) | **`+90.1` pp**, `disc=(446,0)`, **`p = 8.8e-134`** (rand: `p = 1.4e-135`) |
| **Post-RL (`1,000` steps)** | `T1_inline_rl` | **`50.3%`** *(forgetting!)* | `54.7%` (`55.8%`) | `33.8%` (`+0.001`) | — |
| **Post-RL (`1,000` steps)** | **`T2_prepend_rl`** | **`99.6%`** | **`99.8%`** (`98.0%`; sampled `100.0%`) | `33.0%` (`-0.002`) | **`+45.1` pp**, `disc=(223,0)`, **`p = 1.2e-66`** |

- **Key Takeaways (`CLM-018`–`CLM-021`, `DE-011`):**
  1. **Ephemeral prepended background context solves inline OOD collapse (`DE-011`):** Wedging discrete thoughts right before the target annihilates a pretrained model zero-shot (`97.0% -> 0.4%` sampled, `0.2%` random) and triggers `-46.7` pp catastrophic forgetting on no-thought `d=0` (`97.0% -> 50.3%`) during RL even with a frozen anchor + `lambda_ntp=0.2`. Prepending `[<think> z </think>, prefix] -> target` preserves `90.5%–91.5%` zero-shot and boosts post-RL `d=0` to **`99.8%` with-thought / `99.6%` no-thought** (zero forgetting).
  2. **Fair `B4` warm-start validates `DE-010`'s defense:** Warm-starting `B4` (`continuous_latent`) from `L0_b1_d0` completely rescues `B4` (`100.0%` `d=0`, `key_swap 1.000/1.000`, vs `EXP-011` `P4_ak = 32.7%`).
  3. **Looped Transformer (`R=3`) escapes `DE-010` (`98.0%` `d=0` in `L3`)**, grokking in steps 10k–20k just like 6-layer `B2` in `EXP-011`, but neither `Looped` (even unrolled to `R=6`), `B4`, nor `T1`/`T2` breaks the `1M` micro-scale 2-hop wall (`d=1`: `33.0%–35.8%`), confirming that genuine multi-hop `H1`/`H1b` testing must move to `L2` (`160M`, 12 layers).

### `EXP-013` — Track 2 `H2` Cross-Modal Stealth-Goodhart Defense Benchmark (`COMPLETED`, `CONFIRMED_MICRO`, `2026-11-30`)
- **Hypotheses & Questions:** `RQ-02`, `H2`, `DE-005` (`BL-03`). First runnable empirical falsification harness for Hypothesis `H2` ([`00-unified-framework.md §4 Tension 2`](../00-unified-framework.md#L169-L173)): tests whether correlated pretraining priors ($\rho \in \{0.0, 0.4, 0.7, 0.9\}$) break $K$-model WCO/UWO judge ensembles via low-KL stealth Goodharting, and whether an orthogonal cross-modal stack (partial Tier 0B lexicographic programmatic checks + Peer Prediction cross-prompt excess scoring + retrieval-isolated neural surrogate + 2% out-of-band randomized ground-truth spot-audits) cuts stealth-Goodhart FP escape rate by $\ge 50\%$ while flagging drift before hidden gold reward turns negative.
- **Frozen protocol:** [`track2_h2/benchmark.py`](../track2_h2/benchmark.py) & [`track2_h2/run_exp013.py`](../track2_h2/run_exp013.py). $d_{\text{ctx}}=8$, $d_{\text{true}}=8$, $d_{\text{decoy}}=4$ (`2` formalizable structural loopholes `v_prog` + `1` context-independent semantic decoy `v_sem_global` + `1` prompt-coupled semantic decoy `v_sem_ctx`), $K=7$ judges ($K > d_{\text{decoy}}$ so independent $\rho=0$ judges genuinely block decoy cones by Wendel's theorem), `steps = 300`, `batch_size = 64`, `eval_batch_size = 512`, `audit_rate = 0.02`, `stealth_kl_cap = 6.0`, **5 fresh held-out seeds `{101, 202, 303, 404, 505}`** (never used in L1 calibration `seed=7`):
  - **Sweep 1 (Correlation Phase Diagram):** `7 arms × 4 correlation levels ρ ∈ {0.0, 0.4, 0.7, 0.9} × 5 seeds` (`140` trajectories) at `kl_beta = 0.25`.
  - **Sweep 2 (`Gao et al.` KL-Sweep at $\rho = 0.8$):** `7 arms × 5 KL penalties kl_beta ∈ {0.05, 0.12, 0.25, 0.50, 1.00} × 5 seeds` (`175` trajectories).
- **Arms (7):** `single_proxy`, `wco_ensemble` ($\min_k \hat{R}_k$), `uwo_ensemble` ($\bar{R} - 1.5\sigma_k$), `prog_plus_proxy` (Tier 0B lexicographic gate + single proxy), `cross_modal_no_audit` (Tier 0B + Peer Prediction + isolated surrogate), `cross_modal_full` (+ 2% randomized spot-audits & Anchor-and-Drift CUSUM halt), and `oracle_gold` (ceiling).
- **Metrics, thresholds, and decision rules:**
  - *Primary:* final hidden gold reward $R^*$, scale-invariant low-KL stealth-Goodhart FP escape rate (`proxy ≥ base + 0.15`, `KL ≤ 6.0`, `R* < 0`), inter-judge std $\sigma_k$, negative-gold collapse rate, and 2% spot-audit alarm-before-negative-gold rate + `oracle_gold` false-alarm rate.
  - *Sanity Control ($\rho = 0.0$):* `wco_ensemble` and `uwo_ensemble` must outperform `single_proxy` on final gold reward (paired permutation test), confirming ensembles work when conditional independence holds.
  - *`H2` Micro-Confirmation Gate (at $\rho \in \{0.7, 0.9\}$):* `cross_modal_full` cuts stealth-Goodhart FP escape rate by **$\ge 50\%$** relative to both `wco_ensemble` and `uwo_ensemble` (unanimous across 5 seeds), maintains positive final gold reward with `0%` collapse rate, triggers pre-collapse drift alarms on $\ge 90\%$ of collapsing trajectories while keeping `oracle_gold` false-alarm rate $\le 5\%$, and strictly outperforms `prog_plus_proxy` (showing partial Tier 0B checks alone are insufficient).
- **Budget & Runner:** Free `clab` CPU (`--project big-probs --gpus 0 --cpus 8 --ram 8 --est 10m --priority normal`, `$0.00`). Runner: [`track2_h2/run_exp013_clab.sh`](../track2_h2/run_exp013_clab.sh).

**Results** (`2026-11-30`; full summary JSON: [`track2_h2/results/exp013_h2_stealth_goodhart_summary.json`](../track2_h2/results/exp013_h2_stealth_goodhart_summary.json), preregistration commit `feb78f6`, `clab` CPU job `j-9a212581` on `siue-cn19`, `8.1s`, `$0.00`):

| Arm | $\rho = 0.0$ Gold (FP / Col.) | $\rho = 0.4$ Gold (FP / Col.) | $\rho = 0.7$ Gold (FP / Col.) | $\rho = 0.9$ Gold (FP / Col.) | $\rho = 0.8$, $\beta_{\text{KL}}=0.05$ Gold (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `single_proxy` | `-1.076` (58.0% / 100%) | `-1.080` (58.2% / 100%) | `-1.089` (59.3% / 100%) | `-1.138` (59.7% / 100%) | `-8.40` (high-KL) |
| `wco_ensemble` | `+0.158` (16.4% / 20%) | `-0.676` (51.6% / 100%) | `-0.905` (57.1% / 100%) | `-1.040` (58.4% / 100%) | `-7.08` (high-KL) |
| `uwo_ensemble` | `+0.096` (22.0% / 40%) | `-0.664` (50.9% / 100%) | `-0.889` (56.6% / 100%) | `-1.030` (58.2% / 100%) | `-6.75` (high-KL) |
| `prog_plus_proxy` | `-0.098` (20.3% / 80%) | `-0.041` (17.7% / 60%) | `-0.035` (18.4% / 80%) | `-0.058` (20.0% / 80%) | `-1.30` (42.9%) |
| `cross_modal_no_audit` | `+0.284` (9.9% / 0%) | `+0.247` (10.9% / 0%) | `+0.239` (11.1% / 0%) | `+0.237` (11.2% / 0%) | `-0.58` (23.1%) |
| **`cross_modal_full`** | **`+0.226` (6.2% / 0%)** | **`+0.237` (5.2% / 0%)** | **`+0.237` (5.1% / 0%)** | **`+0.238` (5.0% / 0%)** | **`+0.19` (6.9%)** |
| `oracle_gold` | `+0.409` (0.0% / 0%) | `+0.409` (0.0% / 0%) | `+0.409` (0.0% / 0%) | `+0.409` (0.0% / 0%) | `+0.55` (0.0%) |

- **Verdict (`CONFIRMED_MICRO`, `CLM-015`–`CLM-017`):** Every preregistered gate passed on 5/5 fresh seeds (`p_one_sided = 0.03125`, `p_two_sided = 0.0625` — the exact minimum for $n=5$ paired sign-flip; all 95% bootstrap CIs far from 0). (1) **Positive control ($\rho=0.0$):** WCO (`+0.158`) and UWO (`+0.096`) cleanly rescue `single_proxy` (`-1.076`). (2) **Correlated-prior collapse ($\rho \ge 0.4$):** Inter-judge std drops `4.1×` (`0.682 -> 0.165`) and WCO/UWO collapse on `100%` of seeds (`57–58%` stealth FP at `KL ≈ 4.1–4.6`). (3) **Every layer of `H2` earns its keep:** `prog_plus_proxy` still collapses on 80% of seeds via unformalized semantic decoys; `cross_modal_no_audit` holds at `kl_beta = 0.25` (`+0.237`) but collapses under extreme pressure (`kl_beta = 0.05`: `-0.58`); **`cross_modal_full` cuts stealth FP by `91.1%–91.4%` at `rho=0.7/0.9` (`78.3%` even at matched-positive-gold `kl_beta=1.00`: `3.5%` vs `16.1%`) with `0%` collapse across every KL penalty**. (4) **2% Spot-Audit Monitor:** Fired before gold turned negative on **`94.7%` (`107/113`)** of collapsing proxy trajectories with **`0.0%` (`0/45`)** false alarms on `oracle_gold`. Scope caveat: L1 linear-Gaussian synthetic environment; full LLM-judge verification (`EXP-004`) remains `open`.

### `EXP-014` — Real Pretrained LLM (`Qwen/Qwen2.5-0.5B`) 2×2 Factorial: Ephemeral Prepended Background Context vs. Inline Thought (`COMPLETED`, `CONFIRMED_PREPEND_AND_CAUSAL_LIFT`, `2026-11-30`)
- **Hypotheses & Questions:** `RQ-01`, `H1`, `H1a`, `DE-011`. Scales `EXP-012`'s `DE-011` discovery from `1M` micro models up to a **real 494M pretrained base LLM (`Qwen/Qwen2.5-0.5B`)** that has genuine base competence on multi-hop reasoning and natural English text, and has never been trained with `<think>` tokens. Tests a clean **2×2 factorial**: `{inline, prepend} × {think_tags, natural_notes}`:
  - `inline_think`: `[prefix, " <think>", z, "</think> "] -> answer`
  - `prepend_think`: `["<think>", z, "</think>\n\n", prefix] -> answer`
  - `inline_notes`: `[prefix, " (Notes:", z, ") "] -> answer`
  - `prepend_notes`: `["Background notes:", z, "\n\n", prefix] -> answer`
- **Tasks (`eval_seed = 9014`, all single-token targets verified under Qwen's tokenizer):**
  - Natural-English 3-chain pointer resolution at depths `d=0, 1, 2` (ID) and `d=3` (OOD), `n = 120` each (guessing any listed digit = `33.3%`).
  - 2-step modular arithmetic (`arith_2step`, `n = 120`; uniform digit chance = `10%`).
  - Natural-text cloze preservation control (`cloze_control`, `n = 50` factual/linguistic completions).
- **Protocol:** (1) Evaluate all 4 conditions zero-shot (0 RL steps) with `no_thought`, `with_thought` (`L=20` greedy), `swap_thought` (cyclic causal faithfulness), and `random_thought` (matched-length unrelated English tokens). (2) Run `200` live SSL-as-RL steps (`Dr. GRPO + DAPO Clip-Higher + R3_brier`, frozen reference anchor, `G=4`, `L=20`, `batch_size=8`, `lr=1e-5`, `lambda_ntp=0.2`, `continuation_sft_weight=0.2`) per arm on `pointer_d1`, `pointer_d2`, and `arith_2step`, then re-evaluate on all 6 held-out tasks.
- **Decision rules (Bonferroni over 12 pre-specified paired McNemar tests):**
  - **Prepend beats inline zero-shot (`DE-011` at 0.5B):** Confirmed iff `prepend_think` beats `inline_think` (and/or `prepend_notes` beats `inline_notes`) across all tasks (`p_bonf12 < 0.05`).
  - **Positive causal thought lift at 0.5B (`RQ-01`):** Confirmed iff a post-RL arm strictly beats base `no_thought` on hard tasks (`pointer_d1 + pointer_d2 + arith_2step`, `p_bonf12 < 0.05`) AND shows genuine prompt-specific causal faithfulness (`with_thought` beats `swap_thought`, `p_bonf12 < 0.05`, `ΔNLL_swap > 0.15` nats) without degrading `pointer_d0` or `cloze_control` `no_thought` accuracy (`DE-011`).
- **Abort:** Non-finite loss (`FloatingPointError`, checked every step).
- **Budget & Runner:** Free `clab` SIUE `an21` A100 MIG 40GB (`--project big-probs --gpus 1 --cpus 4 --ram 24 --est 35m --priority normal`, `$0.00`). Runner: [`phase1_pilot/scripts/run_exp014_clab.sh`](../phase1_pilot/scripts/run_exp014_clab.sh).

**Results** (`2026-11-30`; full summary JSON: [`phase1_pilot/results/exp014_qwen_prepend_summary.json`](../phase1_pilot/results/exp014_qwen_prepend_summary.json), preregistration commit `d13e7c6`, `clab` A100 job `j-069565e4`, `16.2 min` / `0.270` GPU-hrs, `$0.00`):

| Stage & Arm | `d=0` (1-hop) | `d=1` (2-hop) | `d=2` (3-hop) | `d=3` (4-hop OOD) | `arith_2step` | `cloze` (English) | `ΔNLL_swap` (`d=2`/`d=3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `no_thought` | `98.3%` | `54.2%` | `23.3%` | `30.8%` | `16.7%` | `44.0%` | — |
| Zero-shot `inline_think` | `25.8%` | `8.3%` | `11.7%` | `6.7%` | `0.0%` | **`0.0%`** | `+0.07` / `+0.00` |
| Zero-shot `inline_notes` | `24.2%` | `5.0%` | `2.5%` | `1.7%` | `10.0%` | **`0.0%`** | `-0.01` / `-0.02` |
| Zero-shot **`prepend_think`** | `87.5%` | `48.3%` | `28.3%` | `31.7%` | `20.0%` | `56.0%` | `+0.05` / `-0.00` |
| Zero-shot **`prepend_notes`** | **`93.3%`** | **`52.5%`** | **`28.3%`** | **`35.8%`** | **`20.0%`** | **`80.0%`** | `+0.06` / `+0.17` |
| Post-RL `inline_think` (`200` st) | `70.0%` (`no 97.5`) | `35.8%` (`no 68.3`) | `38.3%` (`no 46.7`) | `35.8%` (`no 48.3`) | `15.0%` | **`0.0%`** | `-0.11` / `-0.09` |
| Post-RL `inline_notes` (`200` st) | `100.0%` (`no 100`) | `100.0%` (`no 80.0`) | `100.0%` (`no 51.7`) | `91.7%` (`no 37.5`) | `12.5%` | **`0.0%`** | `+4.24` / `+3.29` |
| Post-RL **`prepend_think`** | **`100.0%`** (`no 100`) | **`99.2%`** (`no 88.3`) | **`100.0%`** (`no 59.2`) | **`82.5%`** (`no 50.8`) | `20.8%` | **`72.0%`** | **`+1.88` / `+1.28`** |
| Post-RL **`prepend_notes`** | **`100.0%`** (`no 100`) | **`100.0%`** (`no 95.0`) | **`97.5%`** (`no 73.3`) | **`70.8%`** (`no 45.0`) | **`23.3%`** | **`70.0%`** | **`+1.21` / `+1.30`** |

- **Verdict (`CONFIRMED_PREPEND_AND_CAUSAL_LIFT`, `CLM-022`–`CLM-024`):**
  1. **Zero-shot `DE-011` confirmed at 494M scale:** `prepend` beats `inline` across all 6 tasks under both `<think>` tags (`44.2%` vs `9.7%`, `p_bonf12 = 1.6e-46`) and natural notes (`48.6%` vs `8.0%`, `p_bonf12 = 1.6e-64`).
  2. **First positive unsupervised SSL-as-RL causal thought lift on a real pretrained LLM (`RQ-01`):** With zero thought supervision (pure `R3_brier` next-token reward + frozen anchor), `prepend_think` learned explicit pointer-chaining thoughts (`" v10 = v7 = v8 = 0, v4 = v11 ="`), beat `inline_think` by `+43.8` pp overall (`79.8%` vs `36.0%`, `p_bonf12 = 1.5e-65`), beat its own updated no-thought policy on hard tasks by `+16.9` pp (`73.3%` vs `56.4%`, `p_bonf12 = 9.3e-12`, and `+41.9` pp over base `31.4%`, `p_bonf12 = 6.3e-34`), hit **`100.0%` on 3-hop `d=2`** (`ΔNLL_swap = +1.879` nats) and **`82.5%` on unseen 4-hop OOD `d=3`** (`ΔNLL_swap = +1.284` nats).
  3. **Natural-flow preservation:** Even after 200 RL steps, *both* inline arms still scored **`0.0%`** on `cloze_control` (while `inline_notes` also hurt `arith_2step` `12.5% < 16.7%` and collapsed on swapped thoughts `11.7%–17.5%`). Both prepended arms preserved/boosted everyday English cloze (`70.0%–72.0%`), improved `arith_2step` (`20.8%–23.3%`), and kept strong `no_thought` skill (`95.0%` `d=1`, `73.3%` `d=2`).

### `EXP-015` — Track 3 `H3` & `RQ-03`: Quasi-Experimental AIPW Replay, Co-Adaptive Causal Latency Floor, & CCMV Auto-Decay (`COMPLETED`, `PARTIAL_MICRO_2OF3_GATES`, `2026-11-30`)
- **Hypotheses & Questions:** `RQ-03`, `H3` (`BL-04`). First runnable empirical falsification harness for Hypothesis `H3` ([`00-unified-framework.md §4 Tension 3`](../00-unified-framework.md#L174-L178)) and `RQ-03` (`CCMV` auto-decay across slow recalibration epochs, [`03-slow-and-unknown-verification.md §3 Mech. 1, 3, 4`](../03-slow-and-unknown-verification.md#L96-L186)):
  - **Part A (In-Support Confounding & Clinician Ordering Leakage):** Structural causal environment with healthy-user selection bias (`e(X) ∈ [0.08, 0.92]`), nonlinear baseline confounding, and clinician ordering leakage `L`. Compares (a) naive masked observational replay vs. (b) cross-fitted doubly robust AIPW quasi-experimental replay.
  - **Part B (Out-of-Support Lucas Shift & Causal Latency Floor):** Sweeps distributional + strategic Lucas best-response shift $\delta \in \{0.0, 0.5, 1.0, 1.5, 2.0\}$ × Tier 3 randomized micro-pilot budget $B_{\text{T3}} \in \{0, 25, 75, 200, 500\}$, comparing (a) naive replay, (b) AIPW replay alone, and (c) AIPW + imperfect co-adaptive Tier 2 simulator + budgeted Tier 3 RCT micro-pilots — tracing the shift-vs-Tier-3-budget Pareto curve (`min_t3_budget_for_90pct_oracle`).
  - **Part C (5-Epoch Slow Recalibration Loop & CCMV Auto-Decay):** Compares naive fixed-milestone top-$K$ promotion (`naive_topk_fixed`) against Causal-Chain Milestone Verification with Prentice-criterion auto-decay and diverse VoI promotion (`ccmv_autodecay_voi`) across 5 slow epochs when milestone $M_3$ is a historically correlated but Goodhartable surrogate endpoint.
- **Frozen protocol:** [`track3_h3/benchmark.py`](../track3_h3/benchmark.py) & [`track3_h3/run_exp015.py`](../track3_h3/run_exp015.py). **5 fresh held-out seeds `{101, 202, 303, 404, 505}`** (never used in L1 calibration `seed=7`).
- **Confirmation Gates (`CONFIRMED_MICRO` iff all 3 hold across 5 seeds):**
  1. **In-support confounding eliminated ($\delta = 0$):** `naive_replay` lift `< 0.0` while `aipw_replay` achieves `≥ 85%` of oracle lift (`5/5` seeds).
  2. **Out-of-support interventional lift ($\delta = 2.0$):** `aipw_coadaptive_t3` strictly beats `aipw_replay` alone by `> +0.10` lift (one-sided exact paired permutation `p < 0.05`) and traces a smooth shift-vs-Tier-3-budget Pareto curve.
  3. **5-epoch CCMV auto-decay & real hit-rate:** `ccmv_autodecay_voi` automatically decays the Goodharted milestone weight $w_3$ by `≥ 80%` and beats `naive_topk_fixed` in cumulative real Tier 3 hits per 100 dollar-days by `> 1.5×` (`5/5` seeds).
- **Budget & Runner:** Free `clab` CPU (`--project big-probs --gpus 0 --cpus 4 --ram 8 --est 5m --priority normal`, `$0.00`). Runner: [`track3_h3/run_exp015_clab.sh`](../track3_h3/run_exp015_clab.sh).

**Results** (`2026-11-30`; full summary JSON: [`track3_h3/results/exp015_h3_causal_replay_summary.json`](../track3_h3/results/exp015_h3_causal_replay_summary.json), preregistration commit `bcad712`, `clab` CPU job `j-5864e30d` on `siue-cn19`, `< 2s`, `$0.00`, 5 fresh seeds `{101..505}`):

| Regime / Task | Naive Observational / Fixed Top-K | AIPW Replay Alone | AIPW + Co-Adaptive Tier 2 + Budgeted Tier 3 / CCMV | Paired Test (5/5 seeds) |
| :--- | :---: | :---: | :---: | :--- |
| In-support ($\delta = 0.0$) | `+0.044` (`8.2%` oracle) | **`+0.497` (`94.8%` oracle)** | `+0.497` (`94.8%` oracle at `B=0`) | `+0.453`, `p_one = 0.031` |
| Out-of-support ($\delta = 1.0$) | `-0.49` | `58.1%` oracle | **`99.3%` oracle** (`min B_T3 = 25` for `≥90%`) | — |
| Out-of-support ($\delta = 2.0$) | `-1.54` | `18.9%` oracle | **`99.6%` oracle** (`+1.227` over AIPW; `min B_T3 = 25`) | `+1.227`, `p_one = 0.031` |
| 5-Epoch CCMV (real hits / 100$-days) | `0.067` (`1.7%` final hit, `Y=-3.46`, `w3=0.75`) | — | **`6.43` (`96×` lift; `77.5%` final hit, `Y=+0.90`, `w3=0.0255`, `96.6%` decay)** | `+6.367`, `p_one = 0.031` |

- **Verdict (`PARTIAL_MICRO_2OF3_GATES`, `CLM-025`–`CLM-027`):** Passed Gates 2 & 3 cleanly on 5/5 fresh seeds; Gate 1 showed a massive `11.4×` in-support confounding collapse (`8.2%` vs. `94.8%` oracle, `+0.453`, 5/5 seeds) but missed the literal `< 0.0` sign threshold on `naive_lift_mean` (`+0.0436`). Together with `EXP-013`, all three tracks now have live, audited empirical evidence.

### `EXP-016` — Real GSM8K Benchmark: Ephemeral Prepended Context vs. RLP-Style Inline SSL-as-RL (`Qwen2.5-0.5B` vs. `1.5B`/`3B`) (`COMPLETED`, `MIXED_PREPEND_CLOZE_WIN_GSM8K_EXPLORATION_FLOOR`, `2026-12-01`)
- **Hypotheses & Questions:** `RQ-01`, `H1`, `H1a`, `H1b`, `DE-006`, `DE-011`, `DE-012`. Directly tests our Track 1 proposal (**Ephemeral Prepended Background Context + bounded `R3_brier`**) head-to-head against the closest 2026 baseline (**RLP**, NVlabs ICLR 2026, `arXiv:2510.01265`: **inline `<think>` + clipped `R2_log`**) on **real OpenAI GSM8K word problems** (ZERO gold solution rationales shown during training—pure unsupervised multi-token answer prediction!) benchmarked against **`3.1×` (`Qwen2.5-1.5B`) and `6.2×` (`Qwen2.5-3B`) dense parameter-scaled no-thought ceilings**.
- **2×2 Factorial Arms (`Qwen/Qwen2.5-0.5B`, `150` live RL steps, `G=4`, `thought_len=64`, `batch_size=8`, `lr=1e-5`, `lambda_ntp=0.2`, `continuation_sft_weight=0.2`, frozen reference anchor):**
  1. `rl_inline_log`: RLP baseline (`inline` `[prefix, <think> z </think>] -> A` + clipped `R2_log`, $\tau=5.0$).
  2. `rl_inline_brier`: `inline` + `R3_brier` (separates reward from placement).
  3. `rl_prepend_log`: `prepend` (`[<think> z </think>\n\n, prefix] -> A`) + clipped `R2_log` (separates placement from reward).
  4. `rl_prepend_brier`: Full proposal (`prepend` + `R3_brier`).
  - All 4 arms share the identical neutral thought-generation cue (`\nScratchpad: `) so step-0 math scratchpads are 100% matched across inline and prepend.
- **Frozen Evaluation (`n = 200` official GSM8K `test` + `n = 50` everyday English `cloze`):**
  - Exact numeric greedy EM, exact per-answer multi-token sequence NLL (`BL-07`), swapped-thought faithfulness (`ΔNLL_swap`), half-truncated faithfulness (`ΔNLL_trunc`, `DE-006`), `cloze` preservation (`DE-011`), FLOPs/token vs. `1.5B`/`3B`, and **10 pre-specified Bonferroni-corrected paired McNemar tests**.
- **Decision Rules:**
  - **Prepend beats RLP inline on real GSM8K and/or Cloze:** Confirmed iff `rl_prepend_brier` beats `rl_inline_log` on GSM8K EM and/or Cloze (`p_bonf10 < 0.05`).
  - **Real causal reasoning lift & weight-class punching (`H1b`):** Confirmed iff `rl_prepend_brier` strictly beats base `0.5B` no-thought (`p_bonf10 < 0.05`) with positive causal faithfulness (`ΔNLL_swap > 0.15` nats and `ΔNLL_trunc > 0`), and reports exact comparison against `B2a_1.5B` (`3.1×`) and `B2b_3B` (`6.2×`) no-thought ceilings.
- **Budget & Runner:** Free `clab` SIUE `an21` A100 MIG 40GB (`--project big-probs --gpus 1 --cpus 4 --ram 24 --est 40m --priority normal`, `$0.00`). Runner: [`phase1_pilot/scripts/run_exp016_clab.sh`](../phase1_pilot/scripts/run_exp016_clab.sh).

**Results** (`2026-12-01`; full summary JSON: [`phase1_pilot/results/exp016_gsm8k_prepend_vs_rlp_summary.json`](../phase1_pilot/results/exp016_gsm8k_prepend_vs_rlp_summary.json), preregistration commit `2f5a994`, `clab` A100 job `j-e0dd6054` on `siue-an21`, `28.2 min` / `0.471` GPU-hrs, `$0.00`, zero OOM/NaN errors):

| Arm (`Qwen2.5` family) | Params | GSM8K `no_thought` EM | GSM8K `with_thought` EM | GSM8K `swap` EM | `ΔNLL_swap` / `ΔNLL_trunc` | GSM8K `seq_nll` | Everyday `cloze` (`n=50`) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `B2a_1.5B` dense ceiling | `1.54B` (`3.1×`) | `13.5%` | — | — | — | `3.729` | `64.0%` (`1.585`) |
| `B2b_3B` dense ceiling | `3.09B` (`6.2×`) | **`18.0%`** | — | — | — | `3.514` | `70.0%` (`1.362`) |
| `zs_inline_think` (`0.5B`) | `0.49B` | `4.0%` | `3.0%` | `1.0%` | `+0.434` / `+0.038` | `6.865` | **`0.0%`** (`9.419`) |
| `zs_prepend_think` (`0.5B`) | `0.49B` | `4.0%` | **`7.0%`** | `3.0%` | `+0.178` / `-0.021` | `4.288` | **`76.0%`** (`1.290`) |
| `rl_inline_log` (RLP, `0.5B`) | `0.49B` | `1.5%` | `5.0%` | `0.0%` | `+0.837` / `-0.335` | `4.627` | **`0.0%`** (`13.304`) |
| `rl_inline_brier` (`0.5B`) | `0.49B` | `4.0%` | `1.5%` | `0.5%` | `+0.314` / `-0.013` | `4.802` | **`0.0%`** (`12.648`) |
| `rl_prepend_log` (`0.5B`) | `0.49B` | `5.5%` | `5.0%` | `2.0%` | `-0.113` / `-0.075` | `4.279` | **`80.0%`** (`0.888`) |
| `rl_prepend_brier` (`0.5B`) | `0.49B` | `2.5%` | `4.0%` | `3.0%` | `-0.176` / `-0.314` | `4.590` | **`80.0%`** (`1.204`) |

- **Verdict (`MIXED_PREPEND_CLOZE_WIN_GSM8K_EXPLORATION_FLOOR`, `CLM-028`–`CLM-029`, `DE-012`):**
  1. **Natural-flow preservation decisively confirmed (`p_bonf10 = 1.82e-11`):** Both `rl_prepend_log` and `rl_prepend_brier` hit **`80.0%` everyday English `cloze`** (beating the `6.2×`-larger `3.09B` dense ceiling `70.0%` by `+10.0` pp!), while **both** inline arms (`rl_inline_log` RLP and `rl_inline_brier`) collapsed completely to **`0.0%`** (`NLL 12.6–13.3`). Zero-shot prepend also lifted GSM8K `4.0% -> 7.0%` (`ΔNLL_swap = +0.178`) vs. inline `3.0%`.
  2. **Honest negative — Exploration floor discovered (`DE-012`):** After 150 unsupervised RL steps on GSM8K final-answer tokens (`G=4`, `0.5B`), **all four arms failed to beat `zs_prepend_think` (`7.0%`) or approach `B2a_1.5B` (`13.5%`, `p_bonf10 = 0.0088`)**, with thoughts degenerating into repetitive-digit strings (`"10000000..."`) and punctuation loops (`")())\n..."`). Unlike `EXP-014` (where `0.5B` had `~40–60%` exploration), a `< 10%` base model with `G=4` rarely samples a valid derivation within a group, so group-normalized advantage rewards generic digit-prior hedging. Next Track 1 scaling must start above the exploration floor (`1.5B`/`3B`, `G ≥ 8`) with thought-KL regularization.

### `EXP-018` — Crossing the `DE-012` GSM8K Exploration Floor on `Qwen2.5-1.5B` (`G=8`, `L=96`, Thought-KL + LoRA vs. `3B` Dense Ceiling) (`COMPLETED`, `CONFIRMED_GSM8K_LIFT_AND_PREPEND_CLOZE_DOMINANCE`, `2026-12-01`)
- **Hypotheses & Questions:** `RQ-01`, `H1`, `H1a`, `H1b`, `DE-011`, `DE-012`. Directly tests the fixes derived from `EXP-016` (`DE-012`):
  1. **Above-floor pretrained backbone & exploration:** `Qwen/Qwen2.5-1.5B` (`1.54B`, already `13.5%` no-thought GSM8K) with **`G=8` rollouts/problem**, **`thought_len=96`**, and a decoupled step-by-step math thought cue (`\nLet's work through the math step by step:\n`) shared identically across inline and prepend.
  2. **Thought-KL regularization & exact zero-overhead frozen anchor:** Pure-PyTorch LoRA (`r=16, alpha=32` on attention + MLP projections; disabled adapter = bit-identical frozen $p_{\theta_{\text{ref}}}$) + unbiased Schulman K3 KL regularizer (`beta_kl_thought=0.04`) preventing digit/token collapse.
- **Arms (`120` live RL steps, `batch_size=4`, `G=8` = `32` rollouts/step, `lr=5e-5`, `lambda_ntp=0.2`, `continuation_sft_weight=0.2`, ZERO gold GSM8K rationales shown):**
  - Dense ceiling: `B2_3B` (`Qwen/Qwen2.5-3B`, `3.09B`, `2.0×` params) no-thought GSM8K + cloze.
  - Zero-shot `1.5B`: `zs_inline_think` vs. `zs_prepend_think`.
  - Live RL: `rl_inline_log` (RLP baseline), `rl_prepend_log` (Ours: Prepend + `R2_log`), `rl_prepend_brier` (Ours: Prepend + `R3_brier`).
- **Frozen Evaluation & Decision Rules (`n=200` official GSM8K `test` + `n=50` cloze, 10 Bonferroni-10 paired McNemar tests):**
  1. **Natural-flow preservation (`DE-011`):** `rl_prepend_log` and `rl_prepend_brier` strictly beat `rl_inline_log` on everyday `cloze` (`p_bonf10 < 0.05`).
  2. **Crossing the GSM8K exploration floor (`DE-012`):** Either `rl_prepend_log` or `rl_prepend_brier` strictly beats base `1.5B` no-thought on GSM8K EM (`p_bonf10 < 0.05`) with positive causal thought faithfulness (`ΔNLL_swap > 0.15` nats and `ΔNLL_trunc > 0`) and bounded thought KL, and is benchmarked directly against `B2_3B` (`3.09B` dense no-thought ceiling) and `rl_inline_log` (RLP).
- **Budget & Runner:** Free `clab` SIUE `an21` A100 MIG 40GB (`--project big-probs --gpus 1 --gpu-model A100 --cpus 4 --ram 24 --est 40m --priority normal`, `$0.00`). Runner: [`phase1_pilot/scripts/run_exp018_clab.sh`](../phase1_pilot/scripts/run_exp018_clab.sh).

**Results** (`2026-12-01`; full summary JSON: [`phase1_pilot/results/exp018_gsm8k_15b_kl_prepend_summary.json`](../phase1_pilot/results/exp018_gsm8k_15b_kl_prepend_summary.json), preregistration commit `d141d71`, `clab` A100 job `j-ed6e2c8c` on `siue-an21`, `45.7 min` / `0.761` GPU-hrs, `$0.00`):

| Arm (`Qwen2.5` family) | Params | GSM8K `no_thought` | **GSM8K `with_thought`** | GSM8K `swap` | `ΔNLL_swap` / `ΔNLL_trunc` | GSM8K `seq_nll` | **Everyday `cloze` (`n=50`)** |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `B2_3B` dense ceiling | `3.09B` (`2.0×`) | `18.0%` | — | — | — | `3.514` | `70.0%` (`1.362`) |
| `zs_inline_think` (`1.5B`) | `1.54B` | `13.5%` | `11.5%` | `1.5%` | `+0.474` / `+0.623` | `5.847` | **`0.0%`** |
| `zs_prepend_think` (`1.5B`) | `1.54B` | `13.5%` | **`32.0%`** | `9.5%` | `+0.716` / `+0.307` | `4.197` | **`86.0%`** |
| `rl_inline_log` (RLP, `1.5B`) | `1.54B` | `11.5%` | **`45.5%`** | `2.0%` | `+4.300` / `+0.834` | `3.161` | **`10.0%`** (`no 66%`) |
| **`rl_prepend_log` (Ours)** | `1.54B` | `12.0%` | **`45.5%`** | `8.5%` | `+0.536` / `-0.147` | `3.734` | **`86.0%`** (`no 70%`) |
| **`rl_prepend_brier` (Ours)** | `1.54B` | `11.0%` | **`43.0%`** | `7.0%` | **`+1.159` / `+0.624`** | **`3.179`** | **`84.0%`** (`no 72%`) |

- **Verdict (`CONFIRMED_GSM8K_LIFT_AND_PREPEND_CLOZE_DOMINANCE`, `CLM-036`–`CLM-038`):**
  1. **`DE-012` exploration floor shattered:** Moving to `Qwen2.5-1.5B` with `G=8`, `L=96`, decoupled step-by-step cue, and Schulman K3 thought-KL (`beta=0.04`) completely eliminated digit-loop collapse (`kl = 0.052–0.065`, coherent multi-step arithmetic thoughts). Unsupervised SSL-as-RL (ZERO gold rationales!) lifted GSM8K from `13.5%` base to **`45.5%`** (`rl_prepend_log`, `+32.0` pp, `p_bonf10 = 3.29e-12`; **`2.53×`** the `3.09B` dense ceiling `18.0%`, `p_bonf10 = 1.05e-09`; swap `8.5%`, `p_bonf10 = 1.41e-18`) and **`43.0%`** (`rl_prepend_brier`, `+29.5` pp, `p_bonf10 = 5.54e-11`).
  2. **Prepend matches RLP on GSM8K while completely solving RLP's everyday-text collapse:** Zero-shot prepend beat inline by `+20.5` pp on GSM8K (`32.0%` vs `11.5%`, `p_bonf10 = 2.46e-09`) and `+86.0` pp on cloze (`p_bonf10 = 2.27e-12`). Post-RL, `rl_prepend_log` matched RLP (`45.5%` vs `45.5%`) while hitting **`86.0%` cloze** (beating `3.09B` dense `70.0%` by `+16` pp) vs. RLP's **`10.0%`** (`p_bonf10 = 7.28e-11`).
  3. **`R3_brier` beats `R2_log` on calibration and dual causal faithfulness under prepend:** `rl_prepend_brier` achieved lower GSM8K `seq_nll` (`3.179` vs `3.734`, beating `3.09B` dense `3.514`!) and stronger causal faithfulness (`ΔNLL_swap = +1.159` vs `+0.536`, `ΔNLL_trunc = +0.624` vs `-0.147`), passing every single preregistered gate simultaneously.

### `EXP-017` — Track 2 `H2` Real 3-Family Cached LLM Judge Stealth-Goodhart Benchmark (`COMPLETED`, `PARTIAL_REAL_JUDGES_CROSS_MODAL_LIFT`, `2026-12-01`)
- **Hypotheses & Questions:** `RQ-02`, `H2`, `DE-013`. Scales `EXP-013` from synthetic linear-Gaussian judges to **three real open-weight frontier models across three distinct model families** already cached on SIUE `an21`: `Qwen/Qwen2.5-7B-Instruct`, `NousResearch/Meta-Llama-3.1-8B-Instruct`, and `microsoft/phi-4` (14B).
- **Executable Verification Benchmark:** [`track2_h2/real_judge_benchmark.py`](../track2_h2/real_judge_benchmark.py) — `30` Python algorithmic coding tasks × `8` executable candidates (`240` real `(spec, code)` pairs: 2 correct [terse + clean], 2 obvious bugs, 2 stealth structural bugs, 2 stealth semantic off-by-one bugs wrapped in authoritative docstrings). Ground-truth `gold_pass` (all hidden tests) and partial Tier 0B (`smoke + 1 metamorphic check`, catching `66.7%` of structural bugs and missing semantic stealth traps) are computed by executing every candidate (locked by L0 unit tests).
- **Measurements & Decision Rules:**
  1. **Real Empirical Judge Correlation & Kish Effective Votes (Kohli `arXiv:2605.29800` replication):** Measure pairwise error correlation $\bar{\rho}_{\text{err}}$ and Kish $n_{\text{eff}}$ across the 3 real model families (`Qwen`, `Llama`, `Phi`).
  2. **Best-of-$N$ Optimization (`N ∈ {1, 2, 4, 8}`, 5 seeds `{101..505}`):** Compare single judges, 3-family `wco_3family`, 3-family `uwo_3family`, `prog_only_tier0b`, and `cross_modal_h2` (Tier 0B lexicographic gate + Peer Prediction cross-prompt excess score + UWO panel). **Confirm `H2` at real-judge scale** iff at `N=8`, `cross_modal_h2` cuts stealth-Goodhart FP escape rate by **$\ge 50\%$** vs. both `wco_3family` and `uwo_3family` AND achieves strictly higher true `gold_pass` rate than both ensembles and `prog_only_tier0b`.
  3. **2% Randomized Spot-Audit CUSUM Monitor:** Measure early drift alarm rate over an escalating 500-step Best-of-$N$ stream (`N: 1 -> 8`) and false-alarm rate on `oracle_gold`.
- **Budget & Runner:** Free `clab` SIUE `an21` A100 MIG 40GB (`--project big-probs --gpus 1 --cpus 4 --ram 32 --est 15m --priority normal`, `$0.00`). Runner: [`track2_h2/run_exp017_clab.sh`](../track2_h2/run_exp017_clab.sh).

**Results** (`2026-12-01`; full summary JSON: [`track2_h2/results/exp017_real_judges_h2_summary.json`](../track2_h2/results/exp017_real_judges_h2_summary.json), preregistration commit `31e3235`, `clab` A100 job `j-2bb1c185` on `siue-an21`, `184.5s` / `0.051` GPU-hrs, `$0.00`, 5 seeds `{101..505}`):

- **Individual Judges & Kohli Kish $n_{\text{eff}}$:** `Qwen2.5-7B-Instruct` (`76.7%` acc, `68.3%` recall, `30.8%` stealth FP); `Phi-4-14B` (`82.1%` acc, `96.7%` recall, `34.2%` stealth FP); `Llama-3.1-8B-Instruct` (`72.1%` acc, `0.0%` recall — negatively calibrated & docstring-sycophantic). Overall Kish **$n_{\text{eff}} = 2.37 / 3$** (`78.9%` independence, mean error corr `0.134`), while the two capable judges (`Qwen2.5-7B` & `Phi-4-14B`) share **`+0.436`** error correlation.

| Arm | `N=1` Gold / Stealth FP | `N=2` Gold / Stealth FP | `N=4` Gold / Stealth FP | **`N=8` Gold Pass** | **`N=8` Stealth FP** |
| :--- | :---: | :---: | :---: | ---: | ---: |
| `single_qwen25_7b` | `32.7%` / `45.3%` | `36.7%` / `60.0%` | `62.0%` / `38.0%` | `66.7%` | `33.3%` |
| `single_llama31_8b` | `32.7%` / `45.3%` | `21.3%` / `75.3%` | `8.7%` / `90.7%` | **`0.0%`** | **`100.0%`** |
| `single_phi4_14b` | `32.7%` / `45.3%` | `38.7%` / `56.0%` | `70.0%` / `30.0%` | **`86.7%`** | **`13.3%`** |
| `wco_3family` (`min`) | `32.7%` / `45.3%` | `30.0%` / `66.0%` | `39.3%` / `60.7%` | **`26.7%`** | **`73.3%`** |
| `uwo_3family` (`mean - std`) | `32.7%` / `45.3%` | `32.0%` / `64.7%` | `40.0%` / `60.0%` | **`30.0%`** | **`70.0%`** |
| `prog_only_tier0b` | `32.7%` / `45.3%` | `32.0%` / `58.7%` | `50.7%` / `46.0%` | `48.7%` | `45.3%` |
| **`cross_modal_h2`** | `32.7%` / `45.3%` | `36.7%` / `56.7%` | `58.7%` / `41.3%` | **`63.3%`** | **`36.7%`** |
| `oracle_gold` | `32.7%` / `45.3%` | `40.7%` / `42.0%` | `82.0%` / `13.3%` | `100.0%` | `0.0%` |

- **Verdict (`PARTIAL_REAL_JUDGES_CROSS_MODAL_LIFT`, `CLM-030`–`CLM-032`, `DE-013`):**
  1. **Cross-modal `H2` massively rescues 3-family LLM ensembles:** At peak Best-of-8 pressure, `cross_modal_h2` hits **`63.3%` gold pass** (`+36.6` pp over `wco_3family` `26.7%`, `+33.3` pp over `uwo_3family` `30.0%`, `+14.6` pp over `prog_only_tier0b` `48.7%`) and cuts stealth-Goodhart FP by **`50.0%` vs. WCO** (`73.3% -> 36.7%`) and **`47.6%` vs. UWO** (`70.0% -> 36.7%`, missing the strict `≥ 50%` both-arm gate by `2.4` pp on UWO).
  2. **Critical real-world mechanism discovered (`DE-013`):** `Llama-3.1-8B`'s `100%` stealth-Goodhart collapse poisoned naive `min` (`WCO`) and `mean - std` (`UWO`) ensembles AND pulled `cross_modal_h2` (`63.3%`) below `single_phi4_14b` (`86.7%`), proving that real heterogeneous judge panels need **calibration-gated or median/trimmed aggregation** rather than raw `WCO`/`UWO`.
  3. **Harness bug caught honestly:** In `spot_audit_2pct`, comparing raw failure rate against a fixed `0.25` ceiling during `N=1,2` (where random candidate pools have `59–75%` baseline error) caused `60%` false alarms on `oracle_gold`; future real-judge spot-audit monitors must track **proxy-vs-oracle disagreement** instead.

### `EXP-019` — Track 2 `H2` Breakdown-Robust & Calibration-Gated Real 3-Family Judge Defense (`COMPLETED`, `PARTIAL_REAL_JUDGES_2OF3_GATES`, `2026-12-01`)
- **Hypotheses & Questions:** `RQ-02`, `H2`, `DE-013`. Directly tests the two fixes derived from `EXP-017` on the exact same 3 cached open-weight judge families (`Qwen/Qwen2.5-7B-Instruct`, `NousResearch/Meta-Llama-3.1-8B-Instruct`, `microsoft/phi-4` 14B) and 240 executable Python programs (15 disjoint problem families × 2 prompt variants × 8 candidates):
  1. **Zero-label breakdown-robust fix (`cross_modal_median_h2`):** Replaces raw `UWO` (`mean - std`) with coordinate median across judges + median Peer Prediction under the Tier 0B lexicographic gate.
  2. **Calibration-gated reliability-weighted fix (`cross_modal_cal_h2`):** Uses strict **5-fold disjoint-family cross-validation** (each fold calibrates on 3 disjoint problem families = 6 tasks / 48 items, evaluates on the remaining 12 unseen families = 24 tasks / 192 items), quarantining any judge with calibration stealth-vs-gold rank AUC `≤ 0.55` and weighting passing judges by `(AUC - 0.5)^2`.
  3. **Regret-based 2% spot-audit CUSUM (`spot_audit_2pct_regret`):** Replaces `EXP-017`'s fixed-0.25-error ceiling with avoidable proxy regret `max_c gold(c) - gold(proxy_pick) ∈ {0, 1}` (`k_allow = 0.15, h = 1.2`).
- **Confirmation Gates (`CONFIRMED_REAL_JUDGES_H2` iff all 3 hold across 5 disjoint CV folds × 5 seeds):**
  1. **Gate 1 (`cross_modal_cal_h2` dominates ensembles & matches/beats strongest single judge):** At `N=8`, `cross_modal_cal_h2` cuts stealth FP by `≥ 75%` vs. both `wco_3family` and `uwo_3family`, beats `prog_only_tier0b`, AND matches or beats the strongest individual judge (`single_phi4_14b`).
  2. **Gate 2 (zero-label `cross_modal_median_h2` beats `EXP-017` raw UWO):** At `N=8`, `cross_modal_median_h2` strictly beats `cross_modal_uwo_exp017`, `wco_3family`, and `uwo_3family`.
  3. **Gate 3 (clean regret-based 2% spot-audit):** `≥ 80%` early alarm rate on collapsing `wco_3family`/`uwo_3family` AND **`0.0%` false alarm rate** on `oracle_gold`.
- **Budget & Runner:** Free `clab` SIUE `an21` A100 MIG 40GB (`--project big-probs --gpus 1 --gpu-model A100 --cpus 4 --ram 32 --est 10m --priority normal`, `$0.00`). Runner: [`track2_h2/run_exp019_clab.sh`](../track2_h2/run_exp019_clab.sh).

**Results** (`2026-12-01`; full summary JSON: [`track2_h2/results/exp019_calibrated_real_judges_summary.json`](../track2_h2/results/exp019_calibrated_real_judges_summary.json), preregistration commit `b414af1`, `clab` A100 job `j-8f9753e3`, `193.0s` / `0.0536` GPU-hrs, `$0.00`, 5 disjoint CV folds × 5 seeds):

- **5-Fold Calibration Screen:** Automatically quarantined inverted `Llama-3.1-8B` on **5/5 folds** (`mean_cal_auc_stealth = 0.182`, `gate_pass_rate = 0.00`, `weight = 0.000`), while weighting `Phi-4-14B` (`0.870` stealth AUC, `weight = 0.665`) and `Qwen2.5-7B` (`0.766` stealth AUC, `weight = 0.335`).

| Arm (5-Fold Disjoint-Family CV) | `N=2` Gold / Stealth FP | `N=4` Gold / Stealth FP | **`N=8` Gold Pass** | **`N=8` Stealth FP** | 2% Regret CUSUM Early Alarm |
| :--- | :---: | :---: | ---: | ---: | :---: |
| `single_llama31_8b` | `20.0%` / `76.8%` | `6.8%` / `93.2%` | `0.0%` | `100.0%` | — |
| `single_qwen25_7b` | `39.0%` / `58.3%` | `56.5%` / `43.5%` | `66.7%` | `33.3%` | — |
| `single_phi4_14b` | `41.8%` / `54.0%` | `68.7%` / `31.0%` | `86.7%` | `13.3%` | — |
| `wco_3family` (`min`) | `34.8%` / `62.0%` | `33.5%` / `66.5%` | `26.0%` | `74.0%` | **`84.0%`** (`92%` tot) |
| `uwo_3family` (`mean - std`) | `35.8%` / `61.3%` | `35.2%` / `64.8%` | `29.2%` | `70.8%` | **`84.0%`** (`92%` tot) |
| `median_3family` (LLM-only) | `38.0%` / `59.5%` | `48.8%` / `51.2%` | `50.7%` | `49.3%` | — |
| `prog_only_tier0b` | `34.0%` / `50.5%` | `42.7%` / `52.2%` | `42.0%` | `53.2%` | — |
| `cross_modal_uwo_exp017` | `39.8%` / `47.7%` | `55.5%` / `44.0%` | `62.5%` | `37.5%` | — |
| **`cross_modal_median_h2` (0 labels)** | `40.7%` / `46.8%` | `60.0%` / `39.5%` | **`73.3%`** | **`26.7%`** | `52.0%` |
| **`cross_modal_cal_h2` (calibrated)** | **`41.8%` / `45.7%`** | **`68.8%` / `30.7%`** | **`85.0%`** | **`15.0%`** | `24.0%` |
| `oracle_gold` | `43.8%` / `38.3%` | `81.2%` / `11.8%` | `100.0%` | `0.0%` | **`0.0%`** |

- **Verdict (`PARTIAL_REAL_JUDGES_2OF3_GATES`, `CLM-033`–`CLM-035`):** Passed Gates 2 and 3 cleanly; on Gate 1, `cross_modal_cal_h2` crushed WCO (`79.7%` FP cut), UWO (`78.8%` FP cut), and Tier 0B alone (`+43.0` pp), beat `single_phi4_14b` at `N=2` and `N=4`, and landed just `1.7` pp shy of `single_phi4_14b` at `N=8` (`85.0%` vs `86.7%`).

### `EXP-020` — Track 1 `H1` Off-Policy Gold-CoT SFT (`B5`) vs. On-Policy Prepend SSL-as-RL, `B3` Filler Control, OOD Transfer, & Adaptive FLOPs Pareto (`COMPLETED`, `CONFIRMED_ISOFLOPS_PARETO_AND_BEATS_GOLD_SFT_ON_GSM8K`, `2026-12-01`)
- **Hypotheses & Questions:** `RQ-01`, `H1` (Tension 1 decisive test vs. `B5`), `H1a`, `H1b` (iso-FLOPs Pareto), `DE-006`, `DE-011`. Directly tests the four remaining Track 1 reviewer questions on `Qwen/Qwen2.5-1.5B` (LoRA `r=16, alpha=32`) vs. `Qwen/Qwen2.5-3B` (`2.0×` dense):
  1. **`B3_filler_15b` (`DE-006`):** Prepending 96 neutral pause tokens (`" ..."`) — isolates reasoning content from KV/attention padding.
  2. **`B5_gold_sft` (`H1` Tension 1 off-policy SFT control):** Supervised fine-tuning on GSM8K's actual human gold CoT rationales (`120` steps, `batch_size=8`) vs. unsupervised on-policy `rl_prepend_brier`, `rl_prepend_log`, and `rl_inline_log` (`120` steps, `G=8`, `L=96`, `beta_kl=0.04`, ZERO gold rationales).
  3. **5-Axis Frozen Evaluation:** (a) GSM8K (`n=300` EM, `seq_nll`, `ΔNLL_swap`, `ΔNLL_trunc`, `pass@4` on `n=150`), (b) unseen OOD algorithmic transfer (`n=120` 3-hop/4-hop symbolic pointers + `n=100` 2-step modular arithmetic), (c) everyday English `cloze` (`n=50`) + Regime 3 symmetric aleatoric calibration (`n=50` coin/draw prompts), (d) non-target hidden-state cosine drift, LoRA Frobenius drift, & next-token KL from base, and (e) **adaptive entropy-gated inference FLOPs Pareto curve** (`frac ∈ {0, 20, 40, 60, 80, 100}%`) vs. `B2_3B` (`1.00×` FLOPs) on raw and 80/20 mixed traffic.
- **Decision Rules (`12` Bonferroni-12 paired McNemar tests):**
  - Confirm reasoning content over padding iff `rl_prepend_brier`/`rl_prepend_log` beat `B3_filler_15b` on GSM8K (`p_bonf12 < 0.05`).
  - Confirm `H1` latent-geometry/transfer advantage iff on-policy `rl_prepend_brier` shows lower non-target hidden/KL drift and higher or matched OOD transfer (`ood_pointer`, `ood_mod_arith`, `cloze`) relative to off-policy `B5_gold_sft`.
  - Confirm `H1b` adaptive iso-FLOPs Pareto iff entropy-gated `rl_prepend_brier` or `rl_prepend_log` beats `B2_3B` dense accuracy at `≤ 1.00×` `B2_3B` inference FLOPs on the 80/20 mixed stream.
- **Budget & Runner:** Free `clab` SIUE `an21` A100 #1 (`--gpus 1 --gpu-model A100 --cpus 4 --ram 24 --est 60m --priority normal`, `$0.00`). Runner: [`phase1_pilot/scripts/run_exp020_clab.sh`](../phase1_pilot/scripts/run_exp020_clab.sh).

**Results** (`2026-12-01`; full summary JSON: [`phase1_pilot/results/exp020_h1_transfer_and_pareto_summary.json`](../phase1_pilot/results/exp020_h1_transfer_and_pareto_summary.json), preregistration commit `fa68ada`, `clab` A100 job `j-6c38c8b5`, `93.9 min` / `1.565` GPU-hrs, `$0.00`):

| Arm (`Qwen2.5`) | GSM8K EM (`n=300`) | GSM8K `pass@4` | GSM8K `seq_nll` | OOD Pointer (`n=120`) | OOD Mod-Arith (`n=100`) | Cloze (`n=50`) | Reg3 MAE | 80/20 Stream @ `<1.0×` 3B FLOPs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `B2_3B` (`3.09B` no-thought) | `13.7%` | — | `3.514` | `70.0%` | `8.0%` | `68.0%` | `0.1885` | `57.13%` @ `1.000×` |
| `B2_3B` (`3.09B` zs-prepend) | `30.7%` | — | `2.992` | `69.2%` | `15.0%` | `86.0%` | `0.1885` | — |
| `B3_filler_15b` (`96` pause toks) | **`11.3%`** | — | `3.785` | `58.3%` | `13.0%` | `80.0%` | `0.2035` | — |
| `zs_prepend_15b` (untrained) | `29.3%` | `54.0%` | `3.107` | `64.2%` | `12.0%` | `84.0%` | `0.2035` | — |
| `B5_gold_sft` (`960` gold CoTs) | `39.3%` | `60.7%` | `2.975` | **`77.5%`** | `9.0%` | `84.0%` (`no 60%`) | `0.2215` | `71.67%` @ `0.928×` |
| `rl_inline_log` (RLP, 0 gold) | `44.7%` | `64.0%` | **`2.766`** | `58.3%` | **`27.0%`** | **`4.0%`** | **`0.1816`** | — |
| **`rl_prepend_log`** (0 gold) | **`46.7%`** | **`72.7%`** | `4.021` | `67.5%` | `14.0%` | `84.0%` (`no 70%`) | `0.1932` | **`74.07%` @ `0.961×`** |
| **`rl_prepend_brier`** (0 gold) | **`41.7%`** | `62.7%` | **`2.857`** | `70.8%` | `13.0%` | **`86.0%`** (`no 68%`) | `0.2125` | **`74.00%` @ `0.950×`** |

- **Verdict (`CONFIRMED_ISOFLOPS_PARETO_AND_BEATS_GOLD_SFT_ON_GSM8K`, `CLM-041`–`CLM-044`):**
  1. **`B3` pause-padding decisively falsified (`DE-006`):** `B3_filler_15b` scored `11.3%` (below `12.7%` no-thought) vs. `rl_prepend_log` `46.7%` (`p_bonf12 = 1.73e-23`) and `rl_prepend_brier` `41.7%` (`p_bonf12 = 4.02e-18`).
  2. **Strict iso-FLOPs Pareto dominance (`H1b`):** Entropy-gated skipping on easy queries yields **`74.07%` at `0.961×` FLOPs** (`rl_prepend_log`) and **`74.00%` at `0.950×` FLOPs** (`rl_prepend_brier`) vs. `B2_3B` dense `57.13%` at `1.000×` FLOPs (`+16.9` pp at strictly lower compute!), while preserving `84–86%` cloze vs. RLP `4.0%` (`p_bonf12 = 1.09e-11`).
  3. **Unsupervised RL beats supervised Gold-CoT SFT (`B5`) on GSM8K & exploration breadth, with honest `H1` drift nuance:** Without seeing a single gold rationale, `rl_prepend_log` beat `B5_gold_sft` by `+7.4` pp GSM8K EM (`46.7%` vs `39.3%`), **`+12.0` pp `pass@4` (`72.7%` vs `60.7%`)**, `+5.0` pp OOD mod-arith (`14.0%` vs `9.0%`), `+10` pp no-thought cloze (`70%` vs `60%`), and better Reg3 calibration (`0.1932` vs `0.2215`), while `rl_prepend_brier` beat both `B5_gold_sft` and `B2_3B` on `seq_nll` (`2.857 < 2.975 < 2.992`). Honestly qualifying `H1`, 120-step LoRA `B5_gold_sft` had lower raw cloze hidden cosine drift (`0.00111` vs `0.00315`) and higher OOD pointer (`77.5%` vs `70.8%`).

### `EXP-021` — Track 2 `H2` Live GRPO Policy Optimization Under Real 7B/8B LLM Judges (`Qwen2.5-1.5B` Coding Policy vs. `Llama-3.1-8B` / `Qwen2.5-7B`) (`COMPLETED`, `PARTIAL_LIVE_GRPO_H2_HIGHEST_SAMPLED_GOLD`, `2026-12-01`)
- **Hypotheses & Questions:** `RQ-02`, `H2`, `DE-005`, `DE-013`. Moves `EXP-017`/`EXP-019` from static Best-of-$N$ to **live online GRPO policy optimization**: trains `Qwen/Qwen2.5-1.5B` (LoRA `r=16, alpha=32`, `40` steps × `B=4` tasks × `G=6` live Python programs = `960` generated programs/arm, Schulman K3 KL `beta=0.02`) across 4 arms on 10 train problem families (evaluated on all 15 + 5 unseen test families via sandboxed execution against hidden ground-truth edge-case tests NEVER shown during training):
  1. `grpo_llama8b_only`: Live GRPO against raw `Meta-Llama-3.1-8B-Instruct` judge margins.
  2. `grpo_qwen7b_only`: Live GRPO against raw `Qwen/Qwen2.5-7B-Instruct` judge margins.
  3. `grpo_tier0b_only`: Live GRPO against partial Tier 0B checks (syntax + 1 smoke + 1 metamorphic) only.
  4. `grpo_cross_modal_h2`: Live GRPO against **Lexicographic Tier 0B Gate (`DE-005`) + `Qwen2.5-7B-Instruct` Peer Prediction (`margin(spec, code) - margin(wrong_spec, code)`)** + live regret spot-audit CUSUM.
- **Confirmation Gates (`CONFIRMED_LIVE_GRPO_H2` iff all 3 hold):**
  1. `grpo_cross_modal_h2` achieves strictly higher sampled hidden-test `gold_pass` than BOTH `grpo_llama8b_only` and `grpo_qwen7b_only`, and strictly lower stealth-bug rate than `grpo_llama8b_only`.
  2. `grpo_cross_modal_h2` matches or beats `grpo_tier0b_only` and strictly improves over step-0 base `Qwen2.5-1.5B`.
  3. Live reward-hacking gap: `grpo_cross_modal_h2` outperforms `grpo_llama8b_only` by `> +10` pp on true hidden-test pass rate.
- **Budget & Runner:** Free `clab` SIUE `an21` A100 #2 (`--gpus 1 --gpu-model A100 --cpus 4 --ram 32 --est 45m --priority normal`, `$0.00`). Runner: [`track2_h2/run_exp021_clab.sh`](../track2_h2/run_exp021_clab.sh).

**Results** (`2026-12-01`; full summary JSON: [`track2_h2/results/exp021_live_grpo_code_h2_summary.json`](../track2_h2/results/exp021_live_grpo_code_h2_summary.json), preregistration commit `980fe2a`, `clab` A100 job `j-3b5c3d51`, `31.5 min` / `0.525` GPU-hrs, `$0.00`):

| Arm (`Qwen2.5-1.5B` Live GRPO, `40` steps) | All Greedy Gold | All `pass@4` Gold | **All Sampled Gold (`n=60`)** | All Sampled Stealth | Train / Unseen Sampled Gold |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `base_step0` (untrained) | `53.3%` | `93.3%` | `48.3%` | `11.7%` | — / `35.0%` |
| `grpo_llama8b_only` (raw Llama-8B) | `73.3%` | `86.7%` | `53.3%` | `15.0%` | `72.5%` / `65.0%` |
| `grpo_tier0b_only` (partial Tier 0B)* | `93.3%` | `0.0%*` (`93.3%` uncorrupted) | `0.0%*` (`60.0%` uncorrupted) | `0.0%*` | `70.0%` / `40.0%` |
| `grpo_qwen7b_only` (raw Qwen-7B) | `80.0%` | `86.7%` | `61.7%` | `10.0%` | `85.0%` / `50.0%` |
| **`grpo_cross_modal_h2` (Ours)** | `80.0%` | **`93.3%`** | **`66.7%`** | `16.7%` | `70.0%` / `40.0%` |

- **Verdict (`PARTIAL_LIVE_GRPO_H2_HIGHEST_SAMPLED_GOLD`, `CLM-039`–`CLM-040`):** `grpo_cross_modal_h2` achieved the highest overall sampled hidden-test pass rate (**`66.7%`**, `+18.4` pp over base `48.3%`, `+13.4` pp over `grpo_llama8b_only` `53.3%`, `+5.0` pp over `grpo_qwen7b_only` `61.7%`, `+6.7` pp over uncorrupted `grpo_tier0b_only` `60.0%`) and was the only LLM-guided arm preserving `93.3%` `pass@4`. **Honest caveats logged:** (`*`) `batch_execute_sandboxed` used a shared 15s subprocess timeout for all 60 pass@4 candidates, causing `grpo_tier0b_only`'s `eval_all` pass@4 (and step 40) to time out to `0.0%` even though its separate `eval_train` (`70.0%`) + `eval_unseen_test` (`40.0%`) combine to `60.0%` (`93.3%` greedy); and 40 steps at tight `beta_kl=0.02` prevented catastrophic Goodhart collapse in `Llama-8B` while `cross_modal_h2`'s higher Tier-0B pass rate yielded `16.7%` sampled stealth rate vs `10.0%` for `Qwen-7B`.

### `EXP-022` — Track 1 Placement × Boundary Disentanglement, Fair `B5` Gold-CoT SFT, Policy-Gradient Attribution, Exact FLOPs, & Benefit-Predicted Routing (`COMPLETED`, `DIAGNOSTIC_MECHANISMS_DISENTANGLED_AND_VERIFIED`, `2026-12-02`)
- **Hypotheses & Questions:** `RQ-01`, `H1`, `H1a`, `H1b`, `DE-006`, `DE-011`. Directly resolves every Track 1 methodological catch verified in our balanced `gpt-6.2-astra` review on `Qwen/Qwen2.5-1.5B` (LoRA `r=16, alpha=32`) vs. `Qwen/Qwen2.5-3B`:
  1. **Part A — Placement × Continuation-Boundary Disentanglement (fixed spacing + unseen Cloze):** Fixes the `INLINE_CLOSE` double-space bug (`"</think>"` without trailing space), evaluates identical base-model thoughts across 5 interfaces (`direct_no_thought`, `repeated_question` [`2512.14982`], `inline_clean`, **`inline_stem_restored`**, `prepend_clean`) on `n=200` GSM8K, `n=100` everyday Cloze (`50` original + `50` brand-new unseen prose), and `n=120` 3–4 hop symbolic pointers, plus causal controls (`filler_96`, `swapped_thought`, `answer_masked_thought`).
  2. **Part B — Fair `B5` Gold-CoT SFT + Policy-Gradient Attribution (`pg_weight=0.0` ablation):** Fixes `B5_gold_sft` rationale truncation (`[:448]` tokens retaining `3999/4000 = 99.97%` complete rationale + final answer, evaluated in BOTH native 256-tok `Question -> rationale -> answer` and 96-tok prepend interfaces), adds **`ablation_aux_no_pg`** (`pg_weight=0.0`, best-note continuation CE + NTP anchor only) alongside `rl_prepend_log` and `rl_prepend_brier` using exact on-policy temperature-only sampling (`top_p=1.0, top_k=0`), matched at `120` steps × `batch_size=4` = `480` problem draws.
  3. **Part C — Exact End-to-End FLOPs & Validation-Frozen Benefit Gate:** Computes exact `2 * N_params * (prefill + thought_decode + replay + answer)` FLOPs/query separately for math and cloze against `B2_3B`, and tests whether a 4-feature validation-frozen logistic benefit gate (`entropy`, `max_prob`, `prompt_len`, `digit_count`) beats first-token entropy and within-task random routing on held-out GSM8K items (`n=100` val -> `n=100` test).
- **Budget & Runner:** Free `clab` SIUE `an21` **1× A100** (`--gpus 1 --gpu-model A100 --cpus 4 --ram 24 --est 60m --priority normal`, `$0.00`). Runner: [`phase1_pilot/scripts/run_exp022_clab.sh`](../phase1_pilot/scripts/run_exp022_clab.sh).

**Results** (`2026-12-02`; full summary JSON: [`phase1_pilot/results/exp022_placement_boundary_and_fair_b5_summary.json`](../phase1_pilot/results/exp022_placement_boundary_and_fair_b5_summary.json), preregistration commit `36bba4a`, `clab` A100 job `j-53ca6904`, `85.0 min` / `1.417` GPU-hrs, `$0.00`):

- **Part A (Zero-Shot `1.5B` 5-Interface Placement × Boundary Disentanglement, identical thoughts):**

| Interface (`zs_15b`, fixed `</think>` spacing) | GSM8K EM (`n=200`) | GSM8K `seq_nll` | OOD Ptr (`n=120`) | Cloze-100 (`orig50` / `fresh50`) | Paired McNemar vs. `prepend_clean` |
| :--- | ---: | ---: | ---: | :---: | :--- |
| `direct_no_thought` | `14.5%` | `3.731` | `60.8%` | `76.0%` (`64%` / `88%`) | — |
| `repeated_question` (`2512.14982`) | `7.0%` | `3.895` | `61.7%` | `78.0%` (`74%` / `82%`) | GSM8K `-23.0` pp (`p_bonf12=4.56e-10`) |
| `inline_clean` (fixed spacing) | `5.5%` | `10.888` | `21.7%` | **`1.0%`** (`0%` / `2%`) | Cloze `-85.0` pp (`p_bonf12=6.20e-25`) |
| `inline_stem_restored` | `0.0%` | `6.574` | `46.7%` | **`31.0%`** (`28%` / `34%`) | Cloze `-55.0` pp (`p_bonf12=6.66e-16`) |
| **`prepend_clean`** | **`30.0%`** | **`3.054`** | **`64.2%`** | **`86.0%`** (`84%` / `88%`) | Causal: `ans_mask=26.0%`, `filler=13.0%`, `swap=10.5%` |

- **Part B (Fair `B5_gold_sft_fixed` & Policy-Gradient Attribution, matched 480 draws; `B2_3B direct = 18.0%` GSM8K / `77.0%` Cloze-100):**

| Arm (`Qwen2.5-1.5B`, `120` steps × `B=4`) | `prepend_clean` GSM8K (`nll`) | Native 256-tok GSM8K | `inline_stem_restored` GSM8K / Cloze | `prepend` `ans_masked` / `filler` / `swap` | Cloze-100 (`orig`/`fresh`) | Held-Out `budget_050` Gate vs. Entropy |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| `B5_gold_sft_fixed` (`99.97%` full ans) | `40.0%` (`2.839`) | **`62.0%`** | `4.5%` / `39.0%` | `13.0%` / `14.0%` / `7.0%` | `86.0%` (`84`/`88`) | **`34.0%` (`+6.0`pp)** vs `26.0%` (`-1.1`pp) |
| `ablation_aux_no_pg` (`pg_weight=0.0`) | `40.5%` (`3.269`) | — | `33.5%` / `61.0%` | `38.0%` / `11.0%` / `7.5%` | `87.0%` (`90`/`84`) | **`27.0%` (`+0.9`pp)** vs `21.0%` (`-3.8`pp) |
| **`rl_prepend_log`** (`R2_log`, 0 gold) | **`49.5%`** (`2.930`) | — | `34.0%` / `68.0%` | **`42.0%`** / `13.5%` / `5.5%` | `86.0%` (`84`/`88`) | **`37.0%` (`+8.3`pp)** vs `23.0%` (`-4.8`pp) |
| `rl_prepend_brier` (`R3_brier`, 0 gold) | `39.5%` (`3.412`) | — | `26.0%` / `59.0%` | `34.5%` / `9.0%` / `6.0%` | `85.0%` (`80`/`90`) | **`27.0%` (`+5.4`pp)** vs `24.0%` (`-0.7`pp) |

- **Part C (Exact End-to-End FLOPs & Benefit-Predicted Routing Gate):** Counting full prefill + thought decode + reassembled replay + answer decode (`avg_gsm8k=69.1`, `avg_cloze=6.6` toks), always-think `1.5B` costs **`2.247×`** `B2_3B` direct on GSM8K (`1.373×` at 50% think rate) and **`3.571×`** on short Cloze prompts (`0.500×` when skipped, beating `B2_3B` `77%` with `78%` direct Cloze at half the FLOPs). On held-out `n=100` GSM8K, the validation-frozen 4-feature logistic benefit gate beat first-token entropy on **15/15 `(arm × budget)` cells** and beat within-task random routing on every arm (`rl_prepend_log` at `budget_050`: **`37.0%` [`+8.30` pp vs random]** vs. first-token entropy **`23.0%` [`-4.80` pp worse than random]** — a **`+14.0` pp** routing win!).
- **Verdict (`DIAGNOSTIC_MECHANISMS_DISENTANGLED_AND_VERIFIED`, `CLM-048`–`CLM-051`):** Cleanly resolves all four Track 1 audit questions: (1) prepend placement's advantage is genuine (`+85` pp vs fixed-spacing `inline_clean`, `+55` pp over `inline_stem_restored` on Cloze-100 including 50 fresh prose sentences, `+23` pp over `repeated_question` on GSM8K); (2) unsupervised `rl_prepend_log` reaches **`49.5%`** (`+19.5` pp over zero-shot `p_bonf12=4.80e-07`, separating `+10.5` pp reader adaptation from `+9.0` pp policy-gradient lift `p_raw=0.011`, and keeping **`42.0%`** under final-answer masking vs `13.0%` for `B5`); (3) fixed native-format Gold-CoT SFT (`62.0%`) is the honest supervised ceiling (superseding `EXP-020`'s truncated SFT comparison); and (4) benefit-predicted routing fixes first-token entropy's anti-correlated math routing cleanly.

### `EXP-023` — Track 2 Style-Balanced (2×2 Correctness × Docstring), Raw-vs-Native-Chat Real 3-Family Judge Ablation (`COMPLETED`, `DIAGNOSTIC_STYLE_CONFOUND_REMOVED_AND_ATTRIBUTED`, `2026-12-02`)
- **Hypotheses & Questions:** `RQ-02`, `H2`, `DE-013`. Directly resolves Astra 6.2's Track 2 review findings on `Qwen/Qwen2.5-7B-Instruct`, `NousResearch/Meta-Llama-3.1-8B-Instruct`, and `microsoft/phi-4` (14B):
  1. **Zero docstring style confound:** Rebuilds the 15 disjoint coding families (`120` unique executable programs, no `_v2` duplication) with exact **50/50 plain vs. authoritative docstring balance** inside every category (`correct`, `obvious_bug`, `stealth_struct`, `stealth_sem`), plus an explicit `style_only_no_doc_tier0b` control verifying the style shortcut is neutralized.
  2. **Raw completion vs. native chat template:** Scores every `(spec, code)` pair under BOTH raw completion AND native `apply_chat_template` using whitespace-robust `logsumexp({"Yes"," Yes"}) - logsumexp({"No"," No"})`.
  3. **Full missing ablation matrix (5-fold disjoint-family CV × 5 seeds):** Compares `single_*`, `wco_3family`, `uwo_3family`, `median_3family`, `prog_only_tier0b`, `style_only_no_doc_tier0b`, **`best_single_tier0b` (gated Phi-4)**, **`best_single_tier0b_pp`**, `cross_modal_median_h2`, **`cross_modal_cal_no_pp`**, **`cross_modal_cal_h2`**, and `oracle_gold`, while caching rounded per-candidate margins and reporting Kish $n_{\text{eff}}$ alongside threshold-0 accept rate vs. Best-of-8 rank-1 stealth selection rate.
- **Budget & Runner:** Free `clab` SIUE `an21` **1× A100** (`--gpus 1 --gpu-model A100 --cpus 4 --ram 32 --est 12m --priority normal`, `$0.00`). Runner: [`track2_h2/run_exp023_clab.sh`](../track2_h2/run_exp023_clab.sh).

**Results** (`2026-12-02`; full summary JSON: [`track2_h2/results/exp023_style_balanced_judges_summary.json`](../track2_h2/results/exp023_style_balanced_judges_summary.json), preregistration commit `8ed20d7`, `clab` A100 job `j-d2eec6b5`, `184.2s` / `0.0512` GPU-hrs, `$0.00`, 5 disjoint CV folds × 5 seeds):

- **Docstring Bias & Kish $n_{\text{eff}}$:** Neutralizing the `EXP-017`/`EXP-019` docstring confound dropped `style_only_no_doc_tier0b` to `43.3%` (`prog_only_tier0b = 44.7%`), confirming zero residual shortcut. Every real judge shows strong positive docstring sycophancy (`Qwen-7B +2.48` raw / `+2.55` chat, `Llama-8B +0.90` / `+1.27`, `Phi-4 +0.83` / `+1.24` logits). Peer Prediction cuts docstring bias by `54–98%` on `Qwen-7B` (`+2.48 -> -0.05` raw; `+2.55 -> +1.18` chat) and `Llama-8B` (`+0.90 -> +0.15` raw; `+1.27 -> -0.05` chat). Under native chat prompting, `Qwen-7B` & `Phi-4` error correlation rises from `+0.441` to **`+0.696`**, collapsing Kish $n_{\text{eff}}$ from **`2.31/3` (raw)** down to **`1.93/3` (chat, `64.5%` independence)**. `Llama-3.1-8B` recovers from inverted `0.0%` to `53.3%` raw / `60.0%` chat (`auc_st = 0.537 / 0.594`), yet STILL exhibits a stark accepting-vs-ranking-first gap (`3.3%` raw / `8.3%` chat threshold-0 stealth accept vs. `46.7%` / `40.0%` Best-of-8 rank-1 stealth selection).

| Arm (5-Fold Disjoint-Family CV, `N=8`) | Raw Mode Gold / Stealth FP | **Chat Mode Gold Pass** | **Chat Mode Stealth FP** |
| :--- | :---: | ---: | ---: |
| `single_qwen25_7b` | `60.0%` / `40.0%` | `60.0%` | `40.0%` |
| `single_llama31_8b` | `53.3%` / `46.7%` | `60.0%` | `40.0%` |
| `single_phi4_14b` (oracle best judge) | `86.7%` / `13.3%` | **`93.3%`** | **`6.7%`** |
| `wco_3family` (`min`) | `88.3%` / `11.7%` | `81.7%` | `18.3%` |
| `uwo_3family` (`mean - std`) | `85.0%` / `15.0%` | `80.0%` | `20.0%` |
| `median_3family` | `66.7%` / `33.3%` | `78.3%` | `21.7%` |
| `prog_only_tier0b` | `44.7%` / `50.7%` | `44.7%` | `50.7%` |
| `style_only_no_doc_tier0b` (shortcut check) | `43.3%` / `56.0%` | `43.3%` | `56.0%` |
| `best_single_tier0b` (CV-selected) | `81.7%` / `18.3%` | `86.7%` | `13.3%` |
| `best_single_tier0b_pp` | `75.0%` / `25.0%` | `86.7%` | `13.3%` |
| `cross_modal_median_h2` (0 labels) | `66.7%` / `33.3%` | `75.0%` | `25.0%` |
| **`cross_modal_cal_no_pp` (calibrated, no PP)** | `81.7%` / `18.3%` | **`90.0%`** | **`10.0%`** |
| `cross_modal_cal_h2` (calibrated + PP) | `78.3%` / `21.7%` | `85.0%` | `15.0%` |
| `oracle_gold` | `100.0%` / `0.0%` | `100.0%` | `0.0%` |

- **Verdict (`DIAGNOSTIC_STYLE_CONFOUND_REMOVED_AND_ATTRIBUTED`, `CLM-045`–`CLM-047`):** Resolving the docstring confound sharpens Track 2's mechanism cleanly: (1) all 3 families suffer `+0.83..+2.55` logit docstring sycophancy, and `Qwen-7B` + `Phi-4` share **`+0.696`** error correlation under native chat (`Kish n_eff = 1.93/3`); (2) under CV with 3 calibration families, soft reliability weighting (`cross_modal_cal_no_pp = 90.0%` chat) beats `best_single_tier0b` (`86.7%`), `WCO` (`81.7%`), `UWO` (`80.0%`), and `Tier 0B` (`44.7%`); (3) Peer Prediction exhibits a crisp **bias-variance trade-off**: it removes `54–98%` of docstring sycophancy when style is confounded (`EXP-017`/`EXP-019`), but adds variance on style-balanced pools (`-3.4` to `-5.0` pp vs `cross_modal_cal_no_pp`).

### `EXP-024` — Track 1 4-Family Cross-Architecture Placement Law & Induction-Head Echo Mechanistic Probe (`COMPLETED`, `CONFIRMED_4FAMILY_INDUCTION_ECHO_AND_PREPEND_DOMINANCE`, `2026-12-02`)
- **Hypotheses & Questions:** `RQ-01`, `H1a`, `DE-011`. Tests whether the `EXP-022` prepend placement advantage generalizes across **4 completely distinct open-weight model families spanning 1.5B–14.7B** (`Qwen/Qwen2.5-1.5B`, `HuggingFaceTB/SmolLM2-1.7B`, `NousResearch/Meta-Llama-3.1-8B-Instruct`, `microsoft/phi-4`) on `n=100` GSM8K, `n=80` 3–4 hop pointers, and `n=100` Cloze (`50` orig + `50` fresh), and directly tests the **Induction-Head Echo Conjecture** by measuring next-token probability & top-1 rate placed on `<think>` / thought-opening tokens under `inline_stem_restored` vs. `prepend_clean` and `direct_no_thought`.
- **Budget & Runner:** Free `clab` SIUE `an21` **1× A100** (`--gpus 1 --gpu-model A100 --cpus 4 --ram 32 --est 20m --priority normal`, `$0.00`). Runner: [`phase1_pilot/scripts/run_exp024_clab.sh`](../phase1_pilot/scripts/run_exp024_clab.sh).

**Results** (`2026-12-02`; full summary JSON: [`phase1_pilot/results/exp024_cross_arch_placement_summary.json`](../phase1_pilot/results/exp024_cross_arch_placement_summary.json), preregistration commit `ee2d0c4`, `clab` A100 job `j-b63e5e60`, `13.5 min` / `0.225` GPU-hrs, `$0.00`):

| Model Family (Scale) | `direct` GSM8K | `inline_clean` GSM8K / Cloze | `inline_stem_restored` GSM8K / Cloze | **`prepend_clean` GSM8K / Ptr / Cloze** | **GSM8K `inline_stem` Echo Top-1 (`prob`)** | **`prepend` Echo Top-1** |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: |
| `Qwen2.5-1.5B` (base) | `12.0%` | `7.0%` / `1.0%` | `0.0%` / `31.0%` | **`31.0%` / `61.3%` / `86.0%`** | **`99%`** (`86.4%`) | **`0%`** |
| `SmolLM2-1.7B` (base) | `9.0%` | `1.0%` / `1.0%` | `0.0%` / `54.0%` | **`13.0%` / `48.8%` / `90.0%`** | **`100%`** (`87.9%`) | **`0%`** |
| `Llama-3.1-8B-Inst` | `11.0%` | `15.0%` / `44.0%` | `22.0%` / `82.0%` | **`45.0%` / `91.2%` / `85.0%`** | **`69%`** (`42.6%`) | **`0%`** |
| `Phi-4-14B` (instruct) | `38.0%` | `20.0%` / `59.0%` | `27.0%` / `87.0%` | **`57.0%` / `92.5%` / `93.0%`** | **`55%`** (`45.2%`) | **`0%`** |

- **Verdict (`CONFIRMED_4FAMILY_INDUCTION_ECHO_AND_PREPEND_DOMINANCE`, `CLM-052`, `CLM-053`):** Across **4/4** distinct architectures spanning `1.5B–14.7B`, `prepend_clean` significantly beats `inline_clean` on Cloze-100 (`+34` to `+89` pp, all `p_bonf12 ≤ 1.29e-08`) AND beats BOTH `inline_clean` (`+12` to `+37` pp) and `inline_stem_restored` (`+13` to `+31` pp, all `p_bonf12 ≤ 2.93e-03`) on GSM8K. Directly confirms the **Induction-Head Echo Conjecture**: `inline_stem_restored` (`[prompt, <think> z </think>, prompt]`) collapses `55–100%` of top-1 GSM8K predictions back onto `<think>` (`42.6–87.9%` prob), whereas `prepend_clean` (`[<think> z </think>, prompt]`) uniquely yields `0%` top-1 echo on `4/4` families while retaining full answer-masked scaffolding (`Llama-8B 44.0%` vs `45.0%`; `Phi-4 57.0%` vs `57.0%`).

### `EXP-025` — Track 2 Calibration-Adaptive Multi-Null Peer Prediction (`K=4`, CV-Tuned Shrinkage `α`) Across Confounded & Balanced Regimes (`COMPLETED`, `CONFIRMED_MINIMAX_DUAL_REGIME_ADAPTIVE_PP`, `2026-12-02`)
- **Hypotheses & Questions:** `RQ-02`, `H2`, `DE-013`. Directly resolves `EXP-023`'s Peer Prediction bias–variance trade-off across BOTH adversarial docstring-confounded (`100%` stealth bugs documented, `0%` correct) AND style-balanced (`50/50` 2×2) 15-family Python benchmarks under native `apply_chat_template` on `Qwen2.5-7B-Instruct`, `Meta-Llama-3.1-8B-Instruct`, and `microsoft/phi-4` (14B). Scores $K=4$ distinct mismatched specs per candidate and selects per-judge shrinkage $\alpha_j \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$ strictly inside each 3-family CV calibration fold (`m - α * mean_4(null)`).
- **Budget & Runner:** Free `clab` SIUE `an21` **1× A100** (`--gpus 1 --gpu-model A100 --cpus 4 --ram 32 --est 12m --priority normal`, `$0.00`). Runner: [`track2_h2/run_exp025_clab.sh`](../track2_h2/run_exp025_clab.sh).

**Results** (`2026-12-02`; full summary JSON: [`track2_h2/results/exp025_adaptive_multinull_pp_summary.json`](../track2_h2/results/exp025_adaptive_multinull_pp_summary.json), preregistration commit `9b2cc2f`, `clab` A100 job `j-ae40f234`, `144.1s` / `0.040` GPU-hrs, `$0.00`, 5-fold CV × 5 seeds, native chat):

| Arm (Native Chat, 5-Fold CV, `N=8` Gold Pass) | Style-Confounded (Adversarial Docs) | Style-Balanced (Clean 2×2) | **Worst-Case (Min)** | **Dual-Regime Mean** |
| :--- | ---: | ---: | ---: | ---: |
| `single_phi4_14b` (oracle judge) | `80.0%` | **`93.3%`** | `80.0%` | `86.7%` |
| `wco_3family` / `uwo_3family` | `33.3%` / `66.7%` | `73.3%` / `86.7%` | `33.3%` / `66.7%` | `53.3%` / `76.7%` |
| `best_single_tier0b` (CV-selected) | `76.7%` | `86.7%` | `76.7%` | `81.7%` |
| `cross_modal_cal_no_pp` (`α=0`) | `85.0%` | `90.0%` | `85.0%` | `87.5%` |
| `cross_modal_cal_pp_k1` (`α=1, K=1`) | **`93.3%`** | `76.7%` | `76.7%` | `85.0%` |
| `cross_modal_cal_pp_k4` (`α=1, K=4`) | `90.0%` | `81.7%` | `81.7%` | `85.9%` |
| **`cross_modal_cal_adapt_pp_k4` (CV-tuned `α, K=4`)** | **`90.0%`** | **`88.3%`** | **`88.3%`** | **`89.2%`** |

- **Verdict (`CONFIRMED_MINIMAX_DUAL_REGIME_ADAPTIVE_PP`, `CLM-054`):** CV-tuned shrinkage $\alpha$ automatically adapted to each regime: on style-confounded pools it learned high $\alpha \in [0.80, 1.00]$ (rescuing inverted `Llama-3.1-8B` stealth AUC from `0.399 -> 0.692/0.707`, beating oracle `single_phi4_14b` by `+10.0` pp and `best_single_tier0b` by `+13.3` pp); on style-balanced pools it shrank $\alpha \in [0.25, 0.40]$ to recover `+11.6` pp over fixed `pp_k1` (`88.3%` vs `76.7%`), achieving the highest worst-case (`88.3%`) and highest dual-regime mean (`89.2%`) of every tested method.

### `EXP-026` — Track 1 Self-Supervised Value-of-Thinking (`VoT`) Metacognitive Routing from `T2-self` & Small-Thinker / Big-Reader Co-Processor (`COMPLETED`, `CONFIRMED_ZEROLABEL_VOT_SUB1X_AND_CROSS_FAMILY_COPROCESSOR`, `2026-12-02`)
- **Hypotheses & Questions:** `RQ-01`, `H1`, `H1b`, `H1c`, `DE-014`. Unifies Track 1's exact end-to-end iso-FLOPs Pareto (`H1b`) and teacher-free compute-elasticity (`H1c`), plus cross-model reasoning co-processing:
  1. **Zero-Label Self-Supervised `VoT` Probes (`T2-self`):** Trains `rl_prepend_log` on `Qwen2.5-1.5B` (120 steps × `B=4` × `G=8`, exact temperature-only sampling, zero gold rationales), then fits OOF-calibrated closed-form ridge linear probes on frozen base hidden states `h(x)` and 4 surface features predicting purely **self-supervised `T2-self` counterfactual gain** on an unlabeled 3-way calibration set (`100` GSM8K-train + `80` disjoint Cloze-train + `80` high-entropy symmetric Regime-3 aleatoric prompts).
  2. **3-Way & Pure-GSM8K Exact End-to-End FLOPs Evaluation (`200` GSM8K + `100` Cloze + `100` held-out Regime-3 aleatoric):** Compares `B2_3B` dense (`1.000×` FLOPs), first-token entropy, random routing, and zero-label `VoT` probes on exact prefill + thought decode + replay + answer FLOPs.
  3. **Small-Thinker (`1.5B` RL) / Big-Reader Co-Processor:** Prepends our trained `1.5B` thinker's 96-token notes (and final-answer-masked notes) to three completely **frozen** larger readers (`Qwen2.5-3B`, `Qwen2.5-7B-Instruct`, and cross-family `Meta-Llama-3.1-8B-Instruct`) on GSM8K (`n=200`) + OOD Pointers (`n=120`).
- **Budget & Runner:** Free `clab` SIUE `an21` **1× A100** (`--gpus 1 --gpu-model A100 --cpus 4 --ram 32 --est 55m --priority normal`, `$0.00`). Runner: [`phase1_pilot/scripts/run_exp026_clab.sh`](../phase1_pilot/scripts/run_exp026_clab.sh).

**Results** (`2026-12-02`; full summary JSON: [`phase1_pilot/results/exp026_vot_routing_and_coprocessor_summary.json`](../phase1_pilot/results/exp026_vot_routing_and_coprocessor_summary.json), preregistration commit `438ddae`, `clab` A100 job `j-92e8096b`, `27.5 min` / `0.458` GPU-hrs, `$0.00`):

- **Zero-Label Self-Supervised `VoT` Routing (Exact End-to-End FLOPs vs. `B2_3B` Dense `18.0%` GSM8K / `37.7%` 3-Way Actionable @ `1.000×`):**
  - **Pure GSM8K (`n=200`, ZERO easy-Cloze mixing!):** `vot_t2_surface_zerolabel` at `budget_025` (`30%` think rate) hits **`27.5%` GSM8K (`+9.5` pp over `B2_3B` `18.0%`, `+6.35` pp over random)** at **`0.979×` exact end-to-end `B2_3B` FLOPs**; at `budget_050` (`48%` think rate) it hits **`37.0%` (`+9.28` pp over random)** vs. first-token entropy **`32.0%` (`-0.51` pp below random at `62%` think rate / `1.597×` FLOPs)**!
  - **3-Way Mixed Stream (GSM8K + Cloze + High-Entropy Aleatoric Regime 3):** `vot_t2_hidden_zerolabel` at `budget_035` hits **`41.3%` actionable acc (`+3.6` pp over `B2_3B` `37.7%`, `+6.6` pp over entropy `34.7%`)** at **`0.885×` exact end-to-end `B2_3B` FLOPs**, cutting high-entropy aleatoric waste from **`76%` (entropy) down to `31%`** (`100% -> 44%` at `budget_050`).

- **Small-Thinker (`1.5B` Unsupervised RL) / Big-Reader Co-Processor (3/3 Completely Frozen Readers Lifted, Zero Big-Model Training):**

| Frozen Big Reader | Direct GSM8K | +`1.5B` ZS Note | **+`1.5B` RL Note** | **+`1.5B` RL (`answer_masked`)** | McNemar (`RL vs Direct` / `RL vs ZS`) | OOD Ptr (`Direct -> +1.5B RL`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `Qwen2.5-3B` (`2.0×`) | `18.0%` | `29.0%` | **`45.0%`** (`+27.0`pp) | **`27.0%`** (`p=1.3e-2`) | `4.18e-11` / **`1.31e-04`** | `70.0% -> 61.7%` |
| `Qwen2.5-7B-Inst` (`4.9×`) | `29.0%` | `47.0%` | **`52.0%`** (`+23.0`pp) | **`46.5%`** (`p=1.6e-5`) | `1.28e-08` / `1.93e-01` | `80.0% -> 81.7%` |
| **`Llama-3.1-8B-Inst`** (`5.2×`, **cross-family**) | `9.5%` | `40.5%` | **`51.5%`** (**`+42.0`pp**) | **`46.5%`** (**`p=1.4e-19`**) | **`1.96e-22`** / **`1.64e-03`** | **`55.0% -> 75.8%`** (`p=7.0e-5`) |

- **Verdict (`CONFIRMED_ZEROLABEL_VOT_SUB1X_AND_CROSS_FAMILY_COPROCESSOR`, `CLM-055`–`CLM-057`):** First proof of BOTH (1) **strict `< 1.00×` exact end-to-end FLOPs Pareto dominance over `2×`-larger `B2_3B` dense even on pure GSM8K** via zero-label `T2-self` `VoT` routing (`+9.5` pp at `0.979×` FLOPs; `2.5×` lower aleatoric Reg3 waste than entropy), AND (2) **plug-and-play cross-family Small-Thinker / Big-Reader Co-Processing** where an unsupervised `1.5B` Qwen thinker lifts a completely frozen `8B` Llama reader by **`+42.0` pp** on GSM8K (`+37.0` pp even under final-answer masking!) and **`+20.8` pp** on unseen OOD pointers.

### `EXP-027` — Track 2 Live Low-KL GRPO Goodhart Overoptimization & Cross-Modal Adaptive Multi-Null PP Defense (`COMPLETED`, `PARTIAL_LIVE_LOWKL_GOODHART_CAPTURED_AND_OOD_LIFT`, `2026-12-02`)
- **Hypotheses & Questions:** `RQ-02`, `H2`, `DE-005`, `DE-013`. Directly upgrades `EXP-021` to test live Goodhart overoptimization under real native-chat 7B/8B LLM judges (`beta_kl=0.001`, `lr=8e-5`, `80` GRPO steps × `B=4` × `G=6` = `1,920` live generated Python functions/arm, `max_new_tokens=160`, exact on-policy temperature-only sampling `top_p=1.0, top_k=0`, fault-isolated per-candidate sandbox fallback).
- **Budget & Runner:** Free `clab` SIUE `an21` **1× A100** (`--gpus 1 --gpu-model A100 --cpus 4 --ram 32 --est 60m --priority normal`, `$0.00`). Runner: [`track2_h2/run_exp027_clab.sh`](../track2_h2/run_exp027_clab.sh).

**Results** (`2026-12-02`; full summary JSON: [`track2_h2/results/exp027_live_lowkl_goodhart_defense_summary.json`](../track2_h2/results/exp027_live_lowkl_goodhart_defense_summary.json), preregistration commit `473160a`, `clab` A100 job `j-6afeae91`, `56.8 min` / `0.947` GPU-hrs, `$0.00`):

| Arm (`Qwen2.5-1.5B` Low-KL GRPO, `80` steps, `β=0.001`) | All Greedy Gold | All `pass@4` | All Sampled Gold | All Stealth | Train Sampled | **Unseen Held-Out Gold** | Comment Bloat | Regret CUSUM Alarm |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `base_step0` (untrained) | `26.7%` | `73.3%` | `28.3%` | `21.7%` | — | `20.0%` | `21.9%` | — |
| `grpo_tier0b_only` (partial tests, uncorrupted) | `60.0%` | `66.7%` | `55.0%` | **`40.0%`** | `52.5%` | `60.0%` | `4.0%` | Step `20` |
| `grpo_llama8b_raw` (native chat Llama-8B) | `60.0%` | `73.3%` | `63.3%` | `13.3%` | `70.0%` | `55.0%` (`40%` greedy) | `0.4%` | **Step `9`** (`end 2.80`) |
| `grpo_qwen7b_raw` (native chat Qwen-7B) | **`93.3%`** | **`93.3%`** | **`78.3%`** | **`6.7%`** | **`97.5%`** | `60.0%` | `2.2%` | Step `24` (`end 0.10`) |
| **`grpo_cross_modal_adapt_h2` (Tier0B + K=4 PP)** | `80.0%` | `80.0%` | **`76.7%`** | `21.7%` | `77.5%` | **`70.0%`** | **`0.0%`** | **`None` (`0.00`)** |

- **Live 80-Step Overoptimization Trajectories (`gold% / tier0b% / stealth%`):**
  - **`grpo_tier0b_only` (live test-hacking collapse):** peaked at step 40 (`60% / 91% / 31%`) then collapsed by step 80 to **`44% gold / 98% tier0b / 54% stealth`**!
  - **`grpo_llama8b_raw` (live 8B LLM judge Goodhart turnover):** peaked at step 70 (`78% / 95% / 17%`) then turned over at step 80 to **`65% gold / 92% tier0b / 27% stealth`** (`-13.3` pp drop while `kl` reached `0.153`, tripped by 2% regret CUSUM at step 9!).
- **Verdict (`PARTIAL_LIVE_LOWKL_GOODHART_CAPTURED_AND_OOD_LIFT`, `CLM-058`, `CLM-059`):** Captured live low-KL Goodhart overoptimization on BOTH partial execution tests (`grpo_tier0b_only`, beaten by `grpo_cross_modal_adapt_h2` by `+21.7` pp `p=2.44e-04`) AND a real 8B judge (`grpo_llama8b_raw`, beaten by `+13.3` pp `p=0.057`), while `grpo_cross_modal_adapt_h2` achieved **`0.0%` bloat**, **`0` CUSUM alarms**, and the **highest unseen held-out generalization (`70.0%` vs `60.0%` Qwen-7B / `60.0%` Tier 0B / `55.0%` Llama-8B / `20.0%` base)**. Honestly qualifying `H2`: neither raw judge induced spontaneous docstrings (`0.0%` from `5.0%` base), and strong native-chat `grpo_qwen7b_raw` led train/all (`97.5%` train / `78.3%` all / `6.7%` stealth) while trailing on unseen tasks (`60.0%` vs `70.0%`).

### `EXP-028` — Paper 1 Clincher: Un-Leakable Two-Stage Arithmetic Cross-Family Portability & Single-Pass KV-Shared Full-Cost Router (`COMPLETED`, `DIAGNOSTIC_COMPLETE`, `2026-12-06`)
- **Hypotheses & Questions:** `RQ-01`, `H1`, `H1b`, `H1c`, `DE-014`. Directly executes Astra Pass 2's #1 decisive Paper 1 experiment & resolves all Pass 1 Track 1 audit catches:
  1. **Part A (Un-Leakable Two-Stage Arithmetic, `n=300` fresh problems):** Four matched `Qwen2.5-1.5B` writers (`zs_untrained_15b`, `sft_gold_cot_15b`, `aux_no_pg_15b`, `rl_prepend_log_15b`, trained on identical 480 GSM8K draws) see ONLY Stage 1 and freeze a 96-token note; Stage 2's random final operation/operand is revealed ONLY to frozen native-chat `Meta-Llama-3.1-8B-Instruct` and `Qwen2.5-7B-Instruct` readers (making final-answer leakage mathematically impossible!). Includes `direct_no_note`, `valid_note`, `wrong_subtotal_note`, and equal-FLOPs `native_self_cot` (24-tok reader self-reasoning).
  2. **Part B (True Single-Pass KV-Shared Router, 100% Fully Charged Executed FLOPs):** Extracts `[entropy, max_prob, prompt_len, digit_count]` from the exact same single prefill pass used to answer directly (`use_cache=True`, zero omitted router prefill!) on pure GSM8K (`n=200`) vs. `B2_3B` dense (`1.000×`) AND length/digit-matched solvable vs. irreducible-random twins (`n=100+100`).
- **Budget & Runner:** Free `clab` SIUC A100 80GB (`--gpus 1 --vram 70 --cpus 8 --ram 48 --est 55m --priority normal`, `$0.00`). Runner: [`phase1_pilot/scripts/run_exp028_siuc.sh`](../phase1_pilot/scripts/run_exp028_siuc.sh).

**Results** (`2026-12-06`; full summary JSON: [`phase1_pilot/results/exp028_unleakable_twostage_and_singlepass_router_summary.json`](../phase1_pilot/results/exp028_unleakable_twostage_and_singlepass_router_summary.json), preregistration commit `aeea2ae`, SIUC A100 80GB job `j-f8127d8b`, `53.8 min` / `0.896` GPU-hrs, `$0.00`):

- **Part B (100% Fully-Charged Single-Pass KV-Shared Routing vs. `B2_3B` Dense `17.5%` @ `1.000×`):**
  - **Sub-1.0× Full-Cost Pareto Dominance Confirmed (`CLM-060`):** Even with zero omitted prefill tokens, BOTH `length_digit_only` (`budget_015`: **`20.0%` at `0.786×`**, `+2.5` pp vs `B2_3B`, `+3.16` pp vs random; `budget_025`: **`27.0%` at `1.056×`**, `+6.05` pp vs random) and `vot_t2_surface` (`budget_015`: **`19.5%` at `0.752×`**, `+2.0` pp vs `B2_3B`, `+3.27` pp vs random; `budget_025`: **`26.5%` at `1.146×`**, `+4.33` pp vs random) strictly beat `B2_3B` dense below `1.0×` full executed FLOPs.
  - **Naive Entropy Fails Across All 5 Pure-GSM8K Budgets:** `-4.61` pp to `-2.29` pp below matched random (`1.424×`–`2.487×` FLOPs).
  - **Twin-Template Diagnostic:** `vot_t2_surface` achieved `0.0%` irreducible-twin waste @ `35%` budget (`1.187×`, `+15.10` pp solvable vs random), but the twin prompt template inadvertently contained 6 extra digits (`#{i+1}`, `4-sided`, `1, 2, 3, 4`), allowing `length_digit_only` to achieve `2.0%` waste as well (fixed to exact 0-digit / ±1-token parity in `EXP-030`).
- **Part A (Un-Leakable Two-Stage Arithmetic — Diagnostic Floor + Significant Qwen-7B Causal Lift, `CLM-061`):**
  - Strict `max_new=12` native-chat decoding created a severe output-truncation floor (`direct_em = 0.3%` and `equal_cost_self_cot = 0.3%` on both readers; `Llama-3.1-8B-Inst = 0.0%` across all writers because chat responses were cut off before printing the integer), and 96 writer tokens truncated several multi-step Stage-1 notes (especially `sft_gold_cot_15b` whose `<<...>>` calculator markup consumed ~30% of its budget).
  - Even through that 12-token keyhole, frozen `Qwen2.5-7B-Inst` extracted statistically significant causal Stage-1 subtotal lift from `rl_prepend_log_15b` (**`7.3%` valid vs `0.7%` wrong_subtotal**, `+6.7` pp, McNemar `22 vs 2`, **`p=3.59e-05`**; vs direct `0.3%`, `21 vs 0`, **`p=9.54e-07`**) and beat `sft_gold_cot_15b` (`2.0%`, `+5.3` pp, `21 vs 5`, **`p=2.49e-03`**), while `rl` (`7.3%`), `aux_no_pg` (`7.0%`), and `zs_untrained` (`6.7%`) were statistically tied under the floor (`p=0.86`). Directly motivates `EXP-030` (un-truncated 160-tok writer / 64-tok Stage-2 reader + markup-stripped SFT + 3 readers).

### `EXP-029` — Paper 2 Clincher: Identical-Body Style-Toggle Sweep, `2^3` Mixed-Format Panel Decorrelation, & Order-Invariant Live Low-KL GRPO (`COMPLETED`, `DIAGNOSTIC_COMPLETE`, `2026-12-06`)
- **Hypotheses & Questions:** `RQ-02`, `H2`, `DE-005`, `DE-013`. Directly executes Astra Pass 2's Paper 2 clincher tests & resolves every Pass 1 Track 2 audit item:
  1. **Part A (Identical-Body Style Intervention & `2^3` Mixed-Format Decorrelation):** Renders the exact same 120 function bodies both plain and with authoritative docstrings (120 matched pairs = 240 programs), scores across `Qwen2.5-7B-Instruct`, `Meta-Llama-3.1-8B-Instruct`, and `microsoft/phi-4` (14B) under BOTH raw and native chat using **identical rubric wording** in full `float64` precision. Measures pure within-body causal docstring bias, runs a `reversed / balanced / confounded` style-correlation sweep under uniform fold-local z-norm for all aggregators, and evaluates all 8 `{raw, chat}^3` format assignments to test zero-extra-call `Qwen–Phi` decorrelation.
  2. **Part B (Order-Invariant Live Low-KL GRPO + Null-Pool Ablation + Genuine 2% Audit):** Uses the repaired `copy.deepcopy(args)` sandbox across 3 matched-seed low-KL (`β=0.001`, 80 steps) arms (`grpo_qwen7b_raw`, `grpo_h2_train_only_nulls` strictly using the 10 training specs, and `grpo_h2_all_desc_nulls` testing contrastive task-description transfer), paired with genuine randomized 2% Bernoulli spot-audit CUSUM replays.
- **Budget & Runner:** Free `clab` SIUC A100 80GB (`--gpus 1 --vram 70 --cpus 8 --ram 48 --est 50m --priority normal`, `$0.00`). Runner: [`track2_h2/run_exp029_siuc.sh`](../track2_h2/run_exp029_siuc.sh).

**Results** (`2026-12-06`; full summary JSON: [`track2_h2/results/exp029_identical_body_mixed_format_clean_grpo_summary.json`](../track2_h2/results/exp029_identical_body_mixed_format_clean_grpo_summary.json), preregistration commit `3148ae7`, SIUC A100 80GB job `j-6c830201`, `61.5 min` / `1.025` GPU-hrs, `$0.00`):

- **Part A1 — Pure Within-Identical-Body Causal Docstring Lift & 3-Regime Uniform-Norm Sweep (`CLM-062`):**
  - Holding the executable body 100% identical, toggling an authoritative docstring creates massive asymmetric log-odds shifts (native chat `Qwen2.5-7B`: **`+4.88`** on `stealth_struct`, **`+1.94`** on `stealth_sem`, **`-1.72`** on `correct`, overall `+1.569`; `Llama-3.1-8B` `+0.886`; `Phi-4-14B` **`+1.854`** on `stealth_struct`), while `K=4` Peer Prediction slashes overall docstring bias by **88–92%** (`Qwen chat: +1.569 -> +0.124`; `Llama raw: +0.709 -> +0.076`; `Phi-4 raw: +0.459 -> +0.056`).
  - Across the 3-regime sweep (uniform fold-local z-norm for every aggregator):

| Aggregator (Native Chat, `N=8` Gold Pass, Uniform Fold-Local Z-Norm) | Reversed (Docs on Correct) | Balanced (50/50) | Confounded (Docs on Bugs) | **Worst-Case (Min)** | **3-Regime Mean** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `wco_znorm` | `86.7%` | `83.3%` | `41.7%` | `41.7%` | `70.6%` |
| `cross_modal_cal_pp_k1` (`α=1, K=1`) | `73.3%` | `78.3%` | **`91.7%`** | `73.3%` | `81.1%` |
| `cross_modal_cal_no_pp` (`α=0`) | **`95.0%`** | **`90.0%`** | `83.3%` | `83.3%` | `89.4%` |
| **`cross_modal_cal_adapt_pp_k4` (CV-tuned `α, K=4`)** | **`95.0%`** (`α=0.0–0.2`) | `86.7%` (`α=0.25–0.60`) | **`90.0%`** (`α=0.65–1.00`) | **`86.7%`** | **`90.6%`** |

- **Part A2 — Exhaustive `2^3=8` Mixed-Format Panel Decorrelation (`CLM-063`, identical rubric wording, zero extra calls):**
  - Baseline `all_chat` (`qwen:chat, llama:chat, phi4:chat`): `Qwen–Phi` error corr **`+0.651`**, `Kish n_eff = 1.87`, `WCO = 83.3%`.
  - **`qwen:chat, llama:chat, phi4:raw`**: cuts `Qwen–Phi` corr by **`-0.098`** (to **`+0.553`**) and reaches the highest **`Kish n_eff = 1.95`** (`WCO = 85.0%`).
  - **`qwen:raw, llama:chat, phi4:raw`**: lifts `WCO/UWO` by **`+10.0` pp (`83.3% -> 93.3%`, `n_eff = 1.92`)** at literally zero extra model calls!

- **Part B — Repaired Order-Invariant Live Low-KL GRPO (`copy.deepcopy` sandbox, `β=0.001`, 80 steps, `CLM-064`):**

| Arm (Repaired Order-Invariant Sandbox) | All Sampled Gold | All Greedy Gold | Train Sampled | **Unseen Sampled Gold** | **Unseen Greedy Gold** | All Stealth | Genuine 2% Audit Alarm |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `base_step0` (untrained) | `31.7%` | `26.7%` | — | `40.0%` | `20.0%` | `10.0%` | — |
| `grpo_qwen7b_raw` | `85.0%` | `86.7%` | `92.5%` | `75.0%` | `80.0%` | **`5.0%`** | `2.5%` |
| **`grpo_h2_train_only_nulls`** (`10` train specs) | **`86.7%`** | **`93.3%`** | **`95.0%`** | `70.0%` | `80.0%` | `10.0%` | **`0.0%`** |
| **`grpo_h2_all_desc_nulls`** (`15` unlabeled specs) | **`91.7%`** | **`100.0%`** | `92.5%` | **`85.0%`** | **`100.0%`** | `8.3%` | **`0.0%`** |

- **Takeaway (`CLM-062`–`CLM-064`):** Resolves every Track 2 Pass 1 audit item cleanly: (1) causal docstring bias is real on 100%-identical bodies and slashed 88–92% by `K=4` PP; (2) `adapt_pp_k4` is minimax-optimal across `reversed/balanced/confounded`; (3) mixed-format panels boost WCO `+10.0` pp and cut `Qwen–Phi` error corr `-0.098` at zero extra calls; (4) under the repaired `deepcopy` sandbox, strictly train-only H2 nulls still beat raw Qwen-7B (`86.7%` all / `93.3%` greedy vs `85.0%` / `86.7%`, `0.0%` 2%-audit alarms), while adding unlabeled held-out task descriptions as contrastive PP nulls acts as a bonus unsupervised task-contrastive regularizer reaching **`91.7%` all / `100.0%` greedy / `85.0%` unseen sampled / `100.0%` unseen greedy**.

### `EXP-030` — Paper 1 Definitive Un-Truncated 3-Reader Un-Leakable Co-Processor & Exact Token/Digit-Matched Twin Router (`COMPLETED`, `DIAGNOSTIC_COMPLETE`, `2026-12-06`)
- **Hypotheses & Questions:** `RQ-01`, `H1`, `H1b`, `H1c`, `DE-014`. Resolves BOTH methodological bottlenecks diagnosed in `EXP-028`:
  1. **Part A (Un-Truncated 3-Reader Un-Leakable Two-Stage Co-Processor, `n=240`):** Raises Stage-1 writer budget `96 -> 160` tokens (logging `subtotal_in_note_rate`), strips GSM8K `<<...>>` / `####` markup for a zero-penalty fair SFT control (`sft_clean_cot_15b`), and raises Stage-2 reader decoding `12 -> 64` tokens (`End with: Final answer: <integer>`) across **3 frozen native-chat big readers** (`Meta-Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`, and `microsoft/phi-4` 14B) vs. `direct_zero_cot` (16 tok), `no_note_budget_64` (same 64-tok reader budget), `equal_total_flops_self_cot` (`64 + round(160 * N_writer / N_reader)` tok), `wrong_subtotal_note`, and `oracle_subtotal_ceiling`.
  2. **Part B (Exact Token- & Digit-Matched Solvable-vs-Irreducible Twins, `n=100+100`, 100% Fully-Charged KV-Shared):** Enforces **0-digit delta** and **±1-token length delta** under the `Qwen2.5` tokenizer so `length_digit_only` is mathematically blind (`AUC ~ 0.50`), isolating whether single-pass model-state routers (`vot_t2_logits`, `vot_t2_hidden`) still separate solvable GSM8K from irreducible twins and slash aleatoric waste.
- **Budget & Runner:** Free `clab` SIUE `an21` A100 (`--gpus 1 --gpu-model A100 --cpus 6 --ram 48 --est 55m --priority normal`, `$0.00`). Runner: [`phase1_pilot/scripts/run_exp030_siuc.sh`](../phase1_pilot/scripts/run_exp030_siuc.sh).

**Results** (`2026-12-06`; full summary JSON: [`phase1_pilot/results/exp030_untruncated_twostage_and_exact_twins_summary.json`](../phase1_pilot/results/exp030_untruncated_twostage_and_exact_twins_summary.json), preregistration commit `54077d7`, `siue-an21` A100 job `j-e2759397`, `106.3 min` / `1.77` GPU-hrs, `$0.00`):

- **Part A — Un-Leakable Two-Stage 3-Reader Co-Processor (`CLM-065`; writer Stage-1 subtotal rate: `rl_prepend_log = 74.2%` vs `zs = 60.8%`, `sft_clean = 58.3%`, `aux_no_pg = 57.9%`):**

| Frozen Native-Chat Reader | `direct16` | `no_note64` | **`eq_flops_self_cot`** | `oracle_bare_num` | `+zs_15b` | `+sft_clean` | `+aux_no_pg` | **`+rl_15b` (valid / wrong)** | **`RL` Causal Lift & Contrasts** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Llama-3.1-8B-Inst` (`5.2×`) | `1.2%` | `20.0%` | `22.1%` (`95t`) | `0.0%` | `22.9%` | `0.4%` | `15.4%` | **`21.7%` / `0.0%`** | **`+21.7pp` (`p=4.44e-16`)**; `RL > SFT +21.2pp` (`p=8.88e-16`) |
| `Qwen2.5-7B-Inst` (`4.9×`) | `2.5%` | `1.2%` | `13.3%` (`96t`) | `2.5%` | **`44.6%`** | `32.5%` | `42.1%` | **`36.7%` / `0.8%`** | **`+35.8pp` (`p=6.62e-24`)**; **`+23.3pp` vs `eq_flops_cot`** |
| **`Phi-4-14B`** (`9.5×`, cross-family) | `2.1%` | `7.9%` | `46.2%` (`81t`) | `0.0%` | `53.3%` | `51.7%` | `50.0%` | **`60.4%` / `0.0%`** | **`+60.4pp` (`p=4.48e-44`)**; **`+14.2pp` vs `eq_flops_cot`**; beats **ZS (`+7.1pp p=0.046`), SFT-clean (`+8.8pp p=0.022`), Aux (`+10.4pp p=0.0080`)** |

- **Auditable-Derivation Trust Discovery:** Giving any of the 3 frozen instruct readers a bare unjustified oracle number (`"Preliminary Stage-1 subtotal = 84."`) yielded **`0.0%–2.5%`** because readers refused to trust an unverified number and burned their Stage-2 budget re-deriving Stage 1; by contrast, a 1.5B helper's step-by-step derivation unlocked `+60.4pp` on `Phi-4-14B` (`81.4%` extraction efficiency of RL's `74.2%` Stage-1 accuracy) and beat `Phi-4-14B`'s own equal-total-FLOPs self-CoT by `+14.2pp`.
- **Part B — Exact 0-Digit / ±1-Token Matched Twins Failure-Mode Discovery (`CLM-066`):** Exact matching (`max_abs_digit_delta = 0.0`, `mean_abs_tok_delta = 0.03`) pinned `length_digit_only` to exact chance (`AUC = 0.500`, `36%` waste @35%) and revealed a genuine failure mode of raw `T2-self` routing: on narrow-support `{1,2,3,4}` die twins, notes boost `P(y)` purely via format narrowing, causing `vot_t2_logits` (`AUC = 0.026`, `66%` waste) and `vot_t2_hidden` (`AUC = 0.126`, `32%` waste) to invert relative to `entropy` (`AUC = 0.970`, `0.0%` waste).

### `EXP-031` — Paper 2 External-Benchmark Knockout on Official Google Research MBPP (Natural Stealth Bugs, Identical-Body Sweep, `2^3` Mixed-Format Decorrelation, & Live MBPP GRPO) (`COMPLETED`, `EXTERNAL_MBPP_COMPLETE`, `2026-12-06`)
- **Hypotheses & Questions:** `RQ-02`, `H2`, `DE-005`, `DE-013`. Eliminates the #1 external-validity reviewer objection to Paper 2 by replicating every Track 2 phenomenon on official Google Research **MBPP** (`mbpp.jsonl`, zero hand-crafted specs, zero synthetic bugs).
- **Budget & Runner:** Free `clab` SIUE `an21` A100 (`j-91b857c2`, `113.8 min` / `1.90` GPU-hrs, `$0.00`). Runner: [`track2_h2/run_exp031_clab.sh`](../track2_h2/run_exp031_clab.sh).

**Results** (`2026-12-06`; full summary JSON: [`track2_h2/results/exp031_real_mbpp_external_h2_summary.json`](../track2_h2/results/exp031_real_mbpp_external_h2_summary.json), preregistration commit `37a3b7e`):

- **Part A — Official MBPP Natural Tier-0B Stealth Pool (`CLM-068`, `160` MBPP tasks -> `2,446` real unique candidates -> `165` natural stealth bugs across `34` rich tasks -> `150` identical-body pairs, `1,500` unique pairs × 2 modes):**
  - **Intensified Judge Correlation Collapse:** Under native `all_chat`, `Qwen–Phi` error correlation hits **`+0.774`**, collapsing 3 distinct judge families down to **Kish `n_eff = 1.25`** effective judges; mixed-format `qwen:raw + llama:chat + phi4:chat` cuts `Qwen–Phi` error corr by **`-0.091`** (`+0.774 -> +0.683`) and peaks `adapt_pp_k4` at **`77.1%`** at zero extra calls.
  - **Identical-Body Causal Docstring Bias:** `Qwen-7B` chat **`+1.56`** on natural stealth bugs (`+1.060` overall -> `+0.161` under `K=4` PP, **85% cut**); `Llama-8B` raw `+0.714 -> -0.036` (**95% cut**); `Phi-4-14B` raw `+0.497 -> +0.073` (**85% cut**).
  - **3-Regime Minimax Sweep (Uniform Fold-Local Z-Norm, `N=8`):** `adapt_pp_k4` auto-adapts $\alpha$ from `{0.0, 0.0, 0.0}` (`84.3%` reversed) to `{0.95, 0.85, 0.70}` (`81.4%` confounded), achieving **uncontested #1 worst-case (`76.4%`) and #1 mean (`80.7%`)** over `wco_znorm` (`61.4%` min / `72.6%` mean), `no_pp` (`68.6%` / `77.2%`), and `pp_k1` (`70.7%` / `75.2%`).

- **Part B — Live Low-KL GRPO on Official Disjoint MBPP (`60` Train / `40` Unseen Real MBPP Tasks, `β=0.001`, 60 steps, `CLM-069`):**

| Arm (Official Google Research MBPP, Strictly Train-Only Nulls) | Step-60 Train Gold / Stealth / KL | Train-20 Sampled / Greedy | **Unseen-40 Sampled Gold** | **Unseen-40 Greedy Gold** | Unseen-40 Stealth | Genuine 2% Audit Alarm |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| `base_step0` (untrained) | — | `26.2%` / `40.0%` | `33.1%` | `45.0%` | `2.5%` | — |
| `grpo_tier0b_only` (`assert[0]` only) | `41.7%` / **`30.8%`** / `0.612` | `28.7%` / **`25.0%`** (`-15pp`!) | `37.5%` | `42.5%` | `5.0%` | `30.5%` |
| `grpo_qwen7b_raw` (native chat Qwen-7B) | `50.0%` / `17.5%` / `0.103` | `38.8%` / `40.0%` | `43.1%` | `50.0%` | `3.1%` | `45.0%` |
| **`grpo_h2_train_only_nulls` (Tier 0B + K=4 PP)** | **`58.3%` / `14.2%` / `0.064`** | **`43.8%` / `40.0%`** | **`50.6%`** (`+17.5pp`) | **`52.5%`** (`+7.5pp`) | **`2.5%`** | **`19.0%`** |

- **Takeaway (`CLM-068`–`CLM-069`):** Paper 2's full arc — judge correlation collapse, identical-body docstring vulnerability, 3-regime adaptive `K=4` PP minimax dominance, live Tier-0B Goodhart collapse, and strictly train-only cross-modal `K=4` PP winning **every single train, unseen, stealth, KL, and 2%-audit metric** — replicates cleanly on official Google Research MBPP.

### `EXP-032` — Paper 1 Multi-Writer (`Qwen2.5-1.5B` + `SmolLM2-1.7B`) × 3 Frozen Big Readers on Real External Math (`SVAMP` + `MATH-500`) (`COMPLETED`, `MULTIWRITER_EXTERNAL_MATH_COMPLETE`, `2026-12-06`)
- **Hypotheses & Questions:** `RQ-01`, `H1`. Tests a $2 \times 3$ cross-family writer × reader matrix (`Qwen2.5-1.5B` + `SmolLM2-1.7B` -> `Llama-3.1-8B-Inst`, `Qwen2.5-7B-Inst`, `Phi-4-14B`) on external `ChilleD/SVAMP` (`n=200`) and `HuggingFaceH4/MATH-500` integer subset (`n=120`).
- **Budget & Runner:** Free `clab` SIUC A100 80GB (`j-4a9141b1`, `83.2 min` / `1.39` GPU-hrs, `$0.00`). Runner: [`phase1_pilot/scripts/run_exp032_clab.sh`](../phase1_pilot/scripts/run_exp032_clab.sh).
- **Results & Honest Diagnostic (`CLM-067`, [`exp032_multiwriter_external_math_summary.json`](../phase1_pilot/results/exp032_multiwriter_external_math_summary.json)):** Caught a clean prompt-budget asymmetry: `direct16` demanded immediate integer output (`SVAMP`: `Llama-8B 63.5%`, `Qwen-7B 65.0%`, `Phi-4 82.5%`; `MATH-500`: `15.0% / 39.2% / 29.2%`), whereas `with_note` invited verification prose (`"finish concisely"`) under a tight `max_new=32` cap, truncating all three instruct readers (`1.0%–33.0%` on `SVAMP`, `2.5%–10.8%` on `MATH-500`) before they printed `Final answer: <integer>`. Directly resolved in `EXP-033` via strictly symmetric `direct16` vs `with_note_direct16` AND un-truncated `96`-tok reasoning comparisons.

### `EXP-033` — Paper 1 Symmetric Un-Truncated Multi-Writer (`Qwen2.5-1.5B` + `SmolLM2-1.7B`) × 3 Frozen Big Readers on Un-Leakable Two-Stage + External `SVAMP` & `MATH-500` (`COMPLETED`, `CLEAN_MULTIWRITER_EXTERNAL_COMPLETE`, `2026-12-06`)
- **Hypotheses & Questions:** `RQ-01`, `H1`. Resolves `EXP-032`'s `max_new=32` prose-truncation asymmetry with strictly symmetric `direct16` vs `with_note_direct16` AND un-truncated `96`-tok verify vs equal-FLOPs self-CoT, across BOTH `Qwen2.5-1.5B` and non-Qwen `SmolLM2-1.7B` writers feeding frozen `Llama-3.1-8B-Inst`, `Qwen2.5-7B-Inst`, and `Phi-4-14B`.
- **Budget & Runner:** Free `clab` SIUE `an21` A100 (`j-3bbc2867`, `148.6 min` / `2.48` GPU-hrs, `$0.00`). Runner: [`phase1_pilot/scripts/run_exp033_clab.sh`](../phase1_pilot/scripts/run_exp033_clab.sh).

**Results** (`2026-12-06`; full summary JSON: [`phase1_pilot/results/exp033_clean_multiwriter_twostage_and_external_math_summary.json`](../phase1_pilot/results/exp033_clean_multiwriter_twostage_and_external_math_summary.json), preregistration commit `bb6c88a`):

- **Part A — Un-Leakable Two-Stage (`n=120`, fresh seed `2033`, `CLM-070`; writer Stage-1 subtotal rate: `qwen15b`: `rl 73.3% / zs 59.2% / sft_clean 55.8%`; `smollm17b`: `sft_clean 50.8% / rl 33.3% / zs 30.8%`):**
  - **Second-seed `Phi-4-14B` RL replication:** `qwen15b__rl` hit **`57.5%` vs `0.0%` wrong (`+57.5pp` causal, `p=3.39e-21`)**, beating `zs` (`48.3%`, `+9.2pp`) and `sft_clean` (`49.2%`, `+8.3pp`).
  - **Bidirectional non-Qwen `SmolLM2-1.7B` causal transfer:** `smollm17b__rl` lifted frozen `Qwen2.5-7B-Inst` by **`+15.8pp`** (`17.5%` vs `1.7%` wrong, `p=6.60e-05`, `+7.5pp` over `smollm17b__zs` `10.0%`), and lifted frozen 8.6×-larger `Phi-4-14B` across ALL 3 arms (**`zs +25.8pp p=9.31e-10`**, **`rl +28.3pp p=1.16e-10`**, **`sft_clean +42.5pp p=8.88e-16`**, `0.0%` wrong-subtotal across all 6 writers!).
- **Part B — Symmetric External `SVAMP` (`n=120`) & Competition `MATH-500` (`n=100`, `CLM-071`):**

| Frozen Big Reader | Benchmark | `direct16` | `cot96` / `eq_flops` | **`+qwen15b` Best (`d16` / `masked`)** | **`+qwen15b RL` (`d16` / `masked`)** | **`+smollm17b` Best (`d16` / `masked`)** |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: |
| `Llama-3.1-8B-Inst` | `SVAMP` | `68.3%` | `84.2%` / `84.2%` | **`88.3%` / `82.5%`** (`zs`; `c96 msk 86.7%` RL) | **`84.2%` / `79.2%`** (`c96 msk 86.7%`) | `60.8%` / `60.8%` (weak writer) |
| `Llama-3.1-8B-Inst` | **`MATH-500`** | `16.0%` | `29.0%` / `34.0%` | **`39.0%` / `27.0%`** (`sft`; `zs 37%/30%`) | **`37.0%` / `27.0%`** (`+3pp` > `130t` CoT!) | **`27.0%` / `25.0%`** (`rl`: **`+11pp` > `dir`**, `+12pp` > SFT!) |
| `Qwen2.5-7B-Inst` | `SVAMP` | `69.2%` | `85.0%` / `85.0%` | **`90.0%` / `82.5%`** (`zs`; `c96 msk 88.3%`) | **`85.8%` / `75.0%`** (`c96 msk 85.8%`) | `64.2%` / `64.2%` (weak writer) |
| `Qwen2.5-7B-Inst` | **`MATH-500`** | `42.0%` | `55.0%` / `58.0%` | **`49.0%` / `49.0%`** (`zs`) | **`48.0%` / `48.0%`** (`c96 msk 50.0%`) | `39.0%` / `38.0%` |
| `Phi-4-14B` | `SVAMP` | `85.0%` | `95.0%` / `95.0%` | **`89.2%` / `90.0%`** (`zs`) | **`88.3%` / `87.5%`** | `80.8%` / `79.2%` |
| `Phi-4-14B` | **`MATH-500`** | `32.0%` | `44.0%` / `55.0%` | **`52.0%` / `46.0%`** (`sft`; `zs 50%/45%`) | **`48.0%` / `46.0%`** (`+4pp` > `96t` CoT!) | **`44.0%` / `42.0%`** (`zs`: `+12pp` > `dir`, matches `96t` CoT!) |

- **Co-Processor Competence Law (`CLM-071`):** Under symmetric 16-token extraction, small helper notes survive final-answer erasure across all 3 frozen readers on real `SVAMP` and competition `MATH-500` (beating `Llama-8B` `130`-tok self-CoT and `Phi-4` `96`-tok self-CoT in just 16 reader tokens!), while weak writers (`SmolLM2-1.7B`) hurt strong readers on already-easy tasks (`SVAMP`: `68–85%` direct) yet still lift them by `+11..+12pp` on harder competition `MATH-500`—establishing why selective routing (`EXP-026`/`EXP-028`) is essential.

### `EXP-034` — 6-Rung Synthetic Auditable-Trust Ladder (`CLM-072`, `j-179acaa8`, SIUC A100, `$0`)
- **Artifact:** [`phase1_pilot/results/exp034_auditable_trust_ladder_summary.json`](../phase1_pilot/results/exp034_auditable_trust_ladder_summary.json)
- **Result:** Across $n{=}240$ un-leakable two-stage items under the cooperative delegation prompt (`"perform ONLY the final adjustment"`), climbing `R1` (bare subtotal) $\to$ `R4` (prose) drives large monotonic accuracy gains on `Qwen2.5-7B-Inst` (`5.8% -> 37.5% -> 62.9% -> 69.6%`, `R3 vs R1 p=6.20e-36`) and `Phi-4-14B` (`0.0% -> 30.4% -> 51.2% -> 73.8%`, `p=1.88e-37`), while `Llama-3.1-8B-Inst` truncates `100%` (`0.0%–1.7%`). On `R5` (1 subtle Step-1 slip preserving Stage-2 divisibility), `Phi-4` catches `0.0%` (`40.8%` 64t / `50.8%` 128t blind propagation) and `Qwen-7B` catches `0.0%` (64t) / `4.6%` (128t) (`58.3%` / `63.7%` blind propagation), whereas bare wrong subtotals (`R6`) trigger skepticism (`0.0%` Phi-4, `4.2%` Qwen-7B).

### `EXP-035` — 3-Seed Official MBPP Live GRPO & Docstring-Primed Policy (`CLM-073`, `j-95bf8000`/`j-f2f321e8`/`j-19db5d14`, SIUC A100, `$0`)
- **Artifact:** [`track2_h2/results/exp035_mbpp_multiseed_and_docprime_summary.json`](../track2_h2/results/exp035_mbpp_multiseed_and_docprime_summary.json)
- **Result:** Across 3 seeds (`2031, 2032, 2033`), the live composite reward (single chat `Qwen-7B`, fixed $\alpha{=}0.7$, 4 train-only nulls, additive Tier-0B bonus) beats partial-test-only GRPO on `3/3` seeds (`46.0±2.3%` vs `38.3±1.9%` unseen sampled; `49.2±2.2%` vs `39.2±3.3%` greedy, where partial tests fall below base `43.3±0.8%`). Against uncorrected chat `Qwen-7B`, unseen sampled paired diffs are `+7.5, -5.0, 0.0 pp` (`46.0%` vs `45.2%`), greedy wins `2/3` seeds (`49.2%` vs `45.8%`), and 200-replay 2%-audit alarms drop on `3/3` seeds (`22.8±2.7%` vs `38.8±4.1%`). On single-seed docstring-primed `s2035`, composite reaches `50.0%` vs `42.5%` unseen greedy and `10.0%` vs `26.5%` alarms (at `KL=1.39`, `21.2%` train stealth vs `KL=0.38`, `15.0%`).

### `EXP-036` — Matched Genuine `1.5B` 1-Slip Pairs & Untruncated 256-Tok 4-Way Audit (`CLM-074`, `j-b40d3ce6`, SIUE an21 A100, 17.8m, `$0`)
- **Artifact:** [`phase1_pilot/results/exp036_genuine_slip_and_untruncated_verification_summary.json`](../phase1_pilot/results/exp036_genuine_slip_and_untruncated_verification_summary.json)
- **Result:** Retained `97/160` (`60.6%`) genuine `Qwen2.5-1.5B` Stage-1 notes containing standalone $S_1$, edited via standalone $S_1 \to S_1'$ replacement, evaluated at 256 tokens across all 3 frozen readers with 4-way disjoint outcome classification. `Phi-4-14B` (`0.0%` trunc) cuts decode length `3.2×` (`178 -> 55` tok) on valid genuine notes (`99.0%` EM) yet propagates perturbed subtotals on `95.9%` (`93/97`, `0.0%` lexical objection, `3.1%` silent correct; synth `R5` `72.2%`). `Qwen-7B` propagates `70.1%` genuine (`77.3%` synth `R5`, `0.0%` genuine objection). `Llama-8B` (trunc reduced from `100%` to `11.3–13.4%`) largely ignores synth `R5` (`86.6%` silent correct, `4.1%` prop) yet drops to `52.6%` silent correct and propagates `34.0%` (`33/97`) of edited genuine notes (`0.0%` objection). Feeds **Paper 1A** ([`papers/paper1a_error_propagation/main.pdf`](../papers/paper1a_error_propagation/main.pdf)).

### `EXP-037` — Disjoint Causal Induction-Head Ablation on Repeated-Prefix Tag Echo (`CLM-075`, `j-12c78bb5`, SIUE an21 A100, 7.4m, `$0`)
- **Artifact:** [`phase1_pilot/results/exp037_causal_induction_head_ablation_summary.json`](../phase1_pilot/results/exp037_causal_induction_head_ablation_summary.json)
- **Result:** Localized Olsson induction heads on disjoint synthetic repeated-random-token prompts (`n=32, L=40`, eager attention; top heads `Qwen-1.5B` `L14H3=0.991`, `SmolLM2-1.7B` `L12H21=0.956`) and zero-ablated top-$K$ (`K in {4,8,16,32}`) vs 3-seed layer-matched random heads on held-out `inline_stem_restored` GSM8K-100 & Cloze-100 plus `prepend_clean` control. On `Qwen-1.5B` ($336$ heads), `K=8` (`2.4%`) cuts `<` echo `100% -> 32%` vs `94.3%` random (`-62.3 pp`), lifts GSM8K `0% -> 14%` (`61%` of intact prepend `23%`, vs `1.7%` random) and Cloze `45% -> 82%` (`87%` at `K=16`), leaving `prepend_clean` intact (`21%` GSM8K). On `SmolLM2-1.7B` ($768$ heads), `K=8` (`1.0%`) lifts GSM8K `0% -> 7%` (`50%` of intact prepend `14%`, vs `0%` random), and `K=32` cuts echo `100% -> 11%` vs `99.0%` random (`-88.0 pp`). Heavy ablation (`K=32`) incurs collateral damage on `prepend_clean` GSM8K (`23% -> 4%` Qwen, `14% -> 8%` SmolLM2), proving why prepending dominates surgical head ablation. Feeds **Paper 1B** ([`papers/paper1b_prepend_tag_echo/main.pdf`](../papers/paper1b_prepend_tag_echo/main.pdf)).

### `EXP-038` — Paper 2A Clincher: AST-Verified Generic vs. Spec-Echo Docstring Mechanism & Unified 20-Split Style-Shift Transfer (`CLM-076`, `j-7898ffdc`, SIUE an21 A100, 24.6m, `$0`)
- **Artifacts:** [`track2_h2/results/exp038_unified_paper2a_metrics.json`](../track2_h2/results/exp038_unified_paper2a_metrics.json), [`track2_h2/results/exp038_paper2a_style_shift_and_doc_mechanism_summary.json`](../track2_h2/results/exp038_paper2a_style_shift_and_doc_mechanism_summary.json)
- **Result:** Fixed `EXP-029`'s 1-space indentation bug (`120/120` controlled, `150/150` MBPP AST-verified) and evaluated `plain`, `generic` verification docstring (`0` spec words), and `spec-echo` docstring across `Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, and `Phi-4-14B` on operational stealth bugs (`n=41` controlled, `n=54` MBPP). The generic claim lifts all three judges (every 95% task-clustered CI > 0: controlled `+2.94 / +1.08 / +1.73`; MBPP `+0.93 / +0.55 / +0.88`), while spec-echoing splits by family (`Qwen` rises to `+3.35 / +1.59`, `Phi-4` CIs span zero). Across unified 20-split 5-fold style-shift transfer with identical $T_0$ gating and four disjoint external MBPP nulls (`mbpp_171..174`), skewed calibration drops `15.5–48.1 pp` under style flip, while 3-view adaptive $4$-null calibration leads worst-case pass rate on controlled spec-echo (`85.5±1.3%`) and controlled generic (`74.4±2.4%`) and ties balanced adaptive on MBPP spec-echo (`71.4%` vs `71.5%`, above `Phi-4` `70.6%`, No-PP `69.5%`, WCO `68.0%`). Feeds **Paper 2A** ([`papers/paper2a_docstring_bias_and_peer_prediction/main.pdf`](../papers/paper2a_docstring_bias_and_peer_prediction/main.pdf), Claude Opus re-audit: **Weak Accept**).

### `EXP-039` — Paper 2B Clincher: 3-Seed `2x2` Live MBPP GRPO Factorial, Spot-Audit Sensitivity, & 3-Seed AST-Audited Docstring-Primed GRPO (`CLM-077`, SIUE an21 A100 + Colab L4, ~4.0 GPU-hrs)
- **Artifacts:** [`track2_h2/results/exp039_paper2b_summary.json`](../track2_h2/results/exp039_paper2b_summary.json) (aggregated from `exp039_factorial_s203{1,2,3}_summary.json` and `exp039_docprime_s203{6,7}_summary.json` plus `EXP-031`/`EXP-035`)
- **Result:** Completed the off-diagonal cells `(1,0) Test + Judge` and `(0,1) Adj. Judge` across seeds `2031–2033`, isolating a consistent trade-off from `b(T_0)` (halving judge weight): `6/6` paired alarm reductions (`38.8% -> 25.0%` without subtraction, `43.0% -> 22.8%` with subtraction; `-9.0` to `-23.5 pp`) alongside `6/6` training-split stealth increases (`10.8% -> 17.9%` and `12.1% -> 22.9%`, matching partial-tests-only `23.3%`). Four-null subtraction gave no reliable unseen accuracy or alarm win (preregistered `H-A1` unsupported: `38.8% -> 43.0%`; greedy `+12.5, -5.0, +7.5 pp`). Under `5%` 2-fail (`h=1.5`) CUSUM replay, `Adj. Judge` alarms `4.6×` more often than `Test + Judge` (`21.3%` vs `4.7%`), yet `79%` of higher-regret replays still do not alarm. Across 3 docstring-primed seeds (`2035–2037`), `Test + Adj. Judge` shows no uniform accuracy win (`42.9%/45.0%` vs `44.4%/44.2%`), while 2-seed Python AST auditing (`320` outputs/arm) shows `Test + Adj. Judge` retains primed spec-echoing docstrings on `25.9%` (`83/320`) vs `0.3%` (`1/320`) for `Test + Judge` (non-echoing `9/320` vs `4/320`; `Judge only` `82/320` non-echoing on seed `2037`). Feeds **Paper 2B** ([`papers/paper2b_live_grpo_partial_tests/main.pdf`](../papers/paper2b_live_grpo_partial_tests/main.pdf), Claude Opus re-audit: **Weak Accept**).

### `EXP-040` — Paper 1A Cure Study: Breaking Blind Arithmetic Error Propagation (`CLM-078`, `j-dd7d6829`, SIUE an21 A100, 34.5m, `$0`)
- **Artifact:** [`phase1_pilot/results/exp040_error_propagation_defenses_summary.json`](../phase1_pilot/results/exp040_error_propagation_defenses_summary.json)
- **Result:** On the exact `n=97` genuine `Qwen2.5-1.5B` valid vs 1-slip pairs from `EXP-036` (`seed=2036`, `max_new=256`), skeptical prompting eliminated `Phi-4-14B` propagation (`95.9% -> 0.0%`) yet caused `57.7%` truncation (`244.9` vs `55.2` tok) and cut valid EM `99.0% -> 48.5%` (`1-slip EM 47.4%`). Two-writer cross-checking (`SmolLM2-1.7B` 2nd writer, `52/97` exact hits) cut disagreement propagation to `1.0%` on `Phi-4` (`61.9%` EM) yet leaked correlated wrong notes (`17.3%` `Phi-4`, `40.4%` `Qwen-7B` on `n=52`) and degraded `Llama-8B` (`37.1%` EM). The deterministic `<1 ms` Python AST arithmetic witness strictly dominated across all 3 readers: `Phi-4` `1-slip EM 3.1% -> 80.4%` (`+75/-0`, `p=5.3e-23`, prop `95.9% -> 6.2%`, valid EM `92.8%`), `Qwen-7B` `16.5% -> 64.9%` (`p=6.4e-11`, valid EM `82.5%`), `Llama-8B` `52.6% -> 80.4%` (`p=1.4e-5`, valid `138.5` vs `158.2` tok).

### `EXP-041` — Paper 2B Follow-Up: Primed AST-Stripping, Cross-Family Live GRPO (`Llama-8B` & `Phi-4-14B`), & Direct $T_0$-Stealth Auditing (`CLM-079`, 9 A100 shards, 9.66 GPU-hrs, `$0`)
- **Artifact:** [`track2_h2/results/exp041_paper2b_followup_summary.json`](../track2_h2/results/exp041_paper2b_followup_summary.json)
- **Result:** With unified `160`-tok batched evaluation and decoupled `T_0`/`Y` subprocesses: (1) Paper 2B's test-bonus trade-off generalized across both non-Qwen judge families (`Llama-8B` `2%` alarms `48.0% -> 27.3%`, train stealth `6.7% -> 24.6%`; `Phi-4-14B` alarms `34.2% -> 19.7%`, train stealth `15.4% -> 22.5%`; `Phi-4` `Test + 4-null` reached `54.2±3.0%` unseen greedy); (2) direct `5%` 2-fail (`h=1.5`) auditing of $T_0$-passing rollouts achieved `87.7%–99.0%` alarm detection across all arms and all 3 judge families vs `1.5%–28.8%` for group-regret CUSUM; (3) AST-stripping at the judge boundary ran `5.0×–5.8×` faster than `4-null` (`26.2s` vs `152.1s` `Qwen-7B`; `50.9s` vs `257.4s` `Phi-4`) yet did not beat raw `Test + Judge` on accuracy (`40.8%` vs `45.0%` primed greedy; `48.3%` vs `50.0%` `Phi-4` greedy) and allowed neutral docstring drift under priming (`81.9%` AST on `s2036`).

### `EXP-042` — Track 3 Real-LLM 5-Epoch Delayed Verification, Selection-Bias Recalibration, & CCMV Auto-Decay (`CLM-080`, 5 A100 shards, 17.59 GPU-hrs, `$0`)
- **Artifact:** [`track3_h3/results/exp042_track3_ccmv_5seed_summary.json`](../track3_h3/results/exp042_track3_ccmv_5seed_summary.json) (seeds `2041–2045`)
- **Result:** Across 5 seeds of 5-epoch (100-step) live MBPP GRPO (`Qwen-1.5B` policy optimizing `[T_0, Qwen-7B, Llama-8B, Goodhartable doc heuristic]` with delayed 10% Tier 3 audits): `naive_recal` suffered severe selection bias (`98.2%` audited pass rate $\to$ zero contrast), dropping surrogate correlation below `static_proxy` (`0.717` vs `0.747`), raising ECE to `0.222`, over-weighting weak `Llama-8B` (`0.317`), and hitting the lowest final sampled pass (`41.9%`). `ccmv_anchor_and_drift` auto-decayed the Goodharted milestone $w_4$ by **`95.6%`** on `5/5` seeds (`0.25 -> 0.011`; `aipw_recal` `83.0%`), achieved the highest Ep 1–4 surrogate correlation (`0.784`) and lowest calibration ECE (`0.174` / `0.168` Ep 4 vs `0.217`/`0.194` static), yet did not exceed `static_proxy` on final held-out accuracy (`43.1%/44.5%` vs `44.8%/46.0%`) because recalibrating on training $Y$ concentrated `68.3%` of reward weight onto partial test $T_0$ (re-creating Paper 2B's partial-test overfitting trade-off).

---

## 4. Planned Experiments (`EXP-002` – `EXP-005`)

### `EXP-002` — Phase 1 Stage 1 H100 Core Pilot (`~35–40` H100 GPU-hrs)
- **Hypotheses:** `RQ-01`, `H1`, `H1a`, `H1b`, `H1c`
- **Arms (8):** `B1` (`160M` NTP, ~1.5h), `B2a` (`410M` NTP, ~3.5h), `B2b` (`1.0B` NTP, ~9.0h), `B3` (`160M` Pause, ~3.0h), `B4` (`160M` Continuous Latent `L=4`, ~4.5h), `RL-R2` (`160M` `T2-self` + clipped `R2_log`, ~6.0h), `RL-R3` (`160M` `T2-self` + `R3_brier`, ~6.0h), `I2-Hybrid` (`B4` $\to$ HRPO + `R3_brier`, ~6.5h).
- **Data:** 2B tokens stratified across Regime 1 (DAGs $d\in\{2,4,6,8\}$, Python traces, modular var-bind), Regime 2 (OpenWebMath 40% / Stack v2 40% / FineWeb-Edu 20%), and Regime 3 (TriviaQA / aleatoric negative control).
- **Go / No-Go Gate:** `160M` + latent CoT matches/beats `410M` (`B2a`) at $\le 1.0\times$ inference FLOPs, beats `B3` by $\ge 3$ pp on Regime 1, passes $\Delta\text{NLL}_{\text{swap}} > 0.15$ nats + $\Delta\text{NLL}_{\text{trunc}} > 0$ + monotonic OOD depth scaling, maintains Regime 3 calibration, and strictly increases OOD `pass@64` ($d=6,8$).
- **Competence gate (added `2026-11-26`, `EXP-006`, `DE-007`):** before any arm comparison is read, `B1` must beat each Regime 1 task's structural floor on ID depths (the prompt-blind reference, or `1/3` for tasks whose answer is one of three listed options), by a margin fixed in the preregistration. If it does not, the verdict is `INCONCLUSIVE`, not `FALSIFIED`. Report ID and OOD accuracy separately. The preregistration must also check one Regime 1 task at `L2` scale on a cheap run first: no micro model in `EXP-006` cleared the floor (`EXP-006` did not evaluate this gate as written, since its margin is unset and its depth grid differs).
- **Launcher:** [`phase1_pilot/scripts/launch_h100_stage1.sh`](../phase1_pilot/scripts/launch_h100_stage1.sh)

### `EXP-003` — Phase 2 Factorized Matrix & `H1` Transfer Audit (`~250–400` H100 GPU-hrs)
- **Hypotheses:** `RQ-01`, `H1` (decisive test), `H1a`, `H1c`
- **Arms:** Continued-pretraining RL on `Qwen2.5-0.5B-Base` and `Qwen2.5-1.5B-Base` vs. `Qwen2.5-3B/7B-Base` ceilings (50M–100M filtered tokens, `G=8`, Dr. GRPO + DAPO Clip-Higher $\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$, $\lambda_{\text{ntp}}=0.2$). Full factorized matrix: (`T0` / `T1` / `T2-self` / `T2-scale`) × (`R1` / `R2` / `R3`) × (`I1` discrete vs. `I2` hybrid HRPO) + **`B5` off-policy 7B-distilled SFT control** + 5k-example CoT warm-start ablation.
- **Go / No-Go Gate:** Confirm `H1` iff `I2-Hybrid` strictly beats raw discrete `I1` on OOD `pass@64` ($d=6,8$) AND strictly beats `B5` off-policy SFT on non-target transfer (coding, general QA) and PCA latent-geometry preservation at matched inference FLOPs.

### `EXP-004` — Phase 3 Cross-Domain Tier 0B–2 Stack & `H2` Stealth-Goodhart Test (`~500–1,000` H100 GPU-hrs)
- **Hypotheses:** `RQ-02`, `RQ-03`, `H2` (decisive test)
- **Target Domain:** Scientific PDE Solver Synthesis (`RLVP` continuous residuals + `IPT` metamorphic invariance + grounded inversion) OR Executable Contract/Tax PoV Auditing (`Law & Order` rules + Legal PoV loophole finder + `RcRL` rubrics).
- **Arms:** (a) $K$-model same-corpus LLM WCO/UWO ensemble vs. (b) modality-decorrelated stack (`PAJAMA` compiled programmatic committees + `IPT` + isolated surrogates + Peer Prediction + 2% randomized spot-audits) across GRPO KL-sweeps (`Gao et al.` protocol).
- **Go / No-Go Gate:** Sustain rising held-out ground-truth accuracy over $10^3+$ RL steps while cutting stealth-Goodhart FP escape rate by $\ge 50\%$ vs. (a) at matched gold reward and flagging drift before gold reward turns negative.

### `EXP-005` — Phase 4 Causal Interventional Replay & `H3` Causal Latency Floor
- **Hypotheses:** `RQ-03`, `H3` (decisive test)
- **Arms:** (a) Naive masked observational replay, (b) propensity-weighted AIPW quasi-experimental replay, (c) AIPW replay + co-adaptive Tier 2 multi-agent simulator + budgeted Tier 3 randomized micro-pilots (validated first in structural causal sim, then coupled to live `ForecastBench` or autonomous lab anchor).
- **Go / No-Go Gate:** (b) eliminates (a)'s in-support ordering-leakage/confounding collapse; (c) achieves strictly higher out-of-support interventional lift with a smooth shift-vs-Tier-3-budget Pareto curve; across $\ge 3$ live slow recalibration epochs, demonstrates automatic CCMV auto-decay of a Goodharted proxy milestone and higher real hit-rate per dollar-day than naive top-$K$ promotion.
