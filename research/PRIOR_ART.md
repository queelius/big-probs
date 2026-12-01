# Prior Art, Related Work & Novelty Positioning (Audited 2026-11-30)

> **Purpose:** Records verified 2022–2026 literature across Tracks 1–3 and pins down the exact **novelty gap** for each proposed mechanism before committing larger GPU budgets or drafting papers.

---

## 1. Track 1 — Ephemeral Prepended Background Context & SSL-as-RL (`RQ-01`, `H1`)

### Closest Existing Work
| Paper | Venue / ID | What It Does | Key Structural Difference From Our Work |
| :--- | :--- | :--- | :--- |
| **Quiet-STaR** (Zelikman et al.) | COLM 2024 (`arXiv:2403.09629`) | Generates per-token thoughts on raw text and optimizes via REINFORCE with a learned mixing head. | Places thoughts **inline** between prefix and target: `[x_{<t}, <think> z_t </think>] -> x_t`. Requires a mixing head to survive inline OOD disruption. |
| **RPT** (Reinforcement Pre-Training) | 2025 (`arXiv:2506.08007`) | Reframes next-token prediction as GRPO next-token reasoning on web text. | Relies on an already-distilled `14B` reasoning init and places thoughts **inline** before `x_t`; uses binary exact-match reward (`R1`, which we showed hits `sigma=0` starvation on small base models, `DE-001`). |
| **RLPT** (Li et al., Tencent) | Sept 2025 (`arXiv:2509.19249`) | Next-segment reasoning RL on general pre-training data without external verifiers. | Places thoughts **inline** between context and target segment. |
| **RLP** (NVlabs) | ICLR 2026 (`arXiv:2510.01265`) | Pretraining RL with EMA information-gain reward (`log p(x_t | x_{<t}, c_t) - log p_EMA(x_t | x_{<t})`). | Closest overall RL objective—**crucially, RLP still evaluates `(x_{<t}, c_t) -> x_t` inline** (wedged between context and next token), whereas we **relocate** `z_t` *before* the prefix (`[z_t, x_{<t}] -> x_t`) and use bounded strictly proper Brier gain (`R3`) against a frozen anchor (`DE-002`). |
| **GenRead** (Yu et al.) | ICLR 2023 (`arXiv:2209.10063`) | Generates a background document from a QA query and prepends it to the question before answering. | Static prompting/SFT for open-domain QA only—no per-token ephemeral erasure, no unsupervised next-token RL, no hard-token filtering. |
| **Coconut** (Hao et al.) / **LT-Tuning** (Liu et al.) | COLM 2025 (`arXiv:2412.06769`) / Feb 2026 (`arXiv:2602.10229`) | Continuous hidden-state latent reasoning + Context-Prediction-Fusion to stabilize recurrent hidden states. | Continuous latent vectors inserted after the prefix (our `EXP-011` `DE-010` showed fixed continuous steps from random init block induction heads unless warm-started from `B1`, verified in `EXP-012`). |
| **LoopRPT** (Tang et al.) | Mar 2026 (`arXiv:2603.19714`) | Reinforcement pre-training specifically for Looped LMs (e.g., Ouro) assigning stepwise RL rewards to recurrent latent loops via EMA teacher. | Validates our Track 1 looped-vs-discrete comparison (`EXP-012`); orthogonal to our discrete prepended-context placement discovery. |
| **Beginning Lock-In Effect (BLE)** | AAAI 2026 | Shows reasoning models suffer strong path dependence from early prefix tokens. | Reinforces why optimizing ephemeral prepended context via RL—and **erasing** it after each hard token—prevents prefix pollution from poisoning downstream text. |

### Clear Novelty Gap (Track 1)
Every major SSL-as-RL / Reinforcement Pre-Training method (**Quiet-STaR**, **RPT**, **RLPT**, **RLP**) evaluates `(x_{<t}, z_t) -> x_t` **inline**, breaking the natural `x_{<t} -> x_t` boundary of pretrained base models (`DE-011`). Conversely, **GenRead** prepends generated context only for static QA without per-token RL or erasure.

**Our contribution — Ephemeral Prepended Background Context SSL-as-RL:** Generate $z_t \sim \pi_\theta(\cdot \mid x_{<t})$ so the thought sees the full prompt, **relocate $z_t$ to the start of the sequence** (`[z_t, x_{<t}] -> x_t`) so the pretrained continuation boundary stays 100% intact, train with bounded strictly proper Brier gain anchored to a frozen reference model, and **erase $z_t$** before advancing. `EXP-012` (`1M`) and `EXP-014` (`Qwen2.5-0.5B`) already show this eliminates inline zero-shot collapse (`+34.5` to `+40.6` pp), beats inline `<think>` RL by `+43.8` pp (`79.8%` vs. `36.0%`), preserves everyday English (`70–72%` vs. `0.0%` for both inline framings), and induces spontaneous, causally faithful multi-hop thoughts (`ΔNLL_swap = +1.28` to `+1.88` nats).

---

## 2. Track 2 — Cross-Modal Defense Against Correlated-Prior Stealth Goodharting (`RQ-02`, `H2`)

### Closest Existing Work
| Paper | Venue / ID | What It Does | Relation to Our Work |
| :--- | :--- | :--- | :--- |
| **Nine Judges, Two Effective Votes** (Kohli, Apple) | May 2026 (`arXiv:2605.29800`) | Proves empirically across 9 frontier LLMs (7 families) that correlated errors collapse a 9-judge panel to **1.9–2.5 effective votes** (Kish $n_{\text{eff}}$); aggregation fixes $\le 11\%$ of the gap. | **Directly motivates `H2`:** proves empirically that same-modality LLM panels lack independence. |
| **Evaluator Ensembles Under Reward Hacking** (Afrin & Shihab) | Aug 2026 (`arXiv:2608.08002`) | Theoretical covariance-geometry analysis proving ensemble means retain **common-mode error** along the all-ones direction while cross-judge disagreement only sees orthogonal noise. | **Exact mathematical diagnosis** of the failure mode we reproduced in `EXP-013` (where WCO/UWO variance shrank `4.1×` at $\rho=0.9$ while stealth FPs hit `58%`). |
| **WCO / UWO Ensembles** (Coste et al.) | ICLR 2024 (`arXiv:2310.02743`) | Min / uncertainty-penalized reward model ensembles against Gao et al. (`2210.10760`) overoptimization. | Our baseline control: works at $\rho=0.0$, breaks at $\rho \ge 0.4$ (`EXP-013`). |
| **Peer Prediction Inverse Scaling** (Qiu, Carroll, & Allen) | Jan 2026 (`arXiv:2601.20299`) | Peer prediction resists deception better as capability gap widens (`0.135B` supervising `8B`). | One orthogonal modality inside our `H2` composite stack (cancels context-independent decoys). |
| **PAJAMA** (`2607.22561`) / **IPT** (`2604.15149`) / **EvilGenie** (`2511.21654`) / **Dynalize** (`2610.13601`) | 2025–2026 | Programmatic judge committees, metamorphic invariance tests, coding reward-hacking benchmarks, and dynamic penalty evolution. | Complementary defenses; none combines partial deterministic checks + isolated surrogate + Peer Prediction + 2% out-of-band CUSUM spot-audits against correlated-prior stealth Goodharting. |
| **Alex's Sister Repo (`verifier-rl`)** | Local (`github.com/queelius/expert-iteration`) | Verifier-anchored RL reducing the Goodhart attack surface (with Hiroshi Fujinoki). | Direct internal synergy to cross-pollinate when scaling `H2` to real LLM judges (`EXP-004`). |

### Clear Novelty Gap (Track 2)
Kohli (`2605.29800`) and Afrin & Shihab (`2608.08002`) establish *why* correlated LLM-judge panels fail via common-mode error. **Our contribution (`H2`)** is an operational, cross-modal cure—combining orthogonal checks (partial programmatic invariants + isolated surrogate + Peer Prediction + 2% randomized out-of-band CUSUM spot-audits)—that cuts stealth FP escape by `91%` and halts overoptimization before true quality turns negative (`EXP-013`). Next validation step: real multi-family LLM judges (`Qwen2.5-7B` + `Llama-3.1-8B` + `Phi-4`).

---

## 3. Track 3 — Causal Interventional Replay & Auto-Decaying Milestones (`RQ-03`, `H3`)

### Closest Existing Work
| Paper | Venue / ID | What It Does | Relation to Our Work |
| :--- | :--- | :--- | :--- |
| **HINDCAST** (Ye et al.) | Jul 2026 (`arXiv:2607.14051`) | Leak-free historical replay of Polymarket prediction markets using frozen pre-$t_0$ snapshots. | Solves **passive prediction** replay; does not address active causal intervention or Lucas strategic shift. |
| **Outcome-Based Forecasting RL** (Turtel et al. `2505.17989`; OpenForecaster `2512.25070`; Levy et al. Oxford 2026) | 2025–2026 | GRPO / proper-scoring-rule RL on historical forecasting archives. | Passive price-taker forecasting; breaks when actions alter outcomes or push outside historical support. |
| **Predictions as Surrogates** (Ji, Lei, & Zrnic) | *Biometrika* 2026 | Revisits classical Prentice surrogate endpoints via Prediction-Powered Inference (PPI) with AI proxies. | **Static** statistical estimation & confidence intervals—does not handle **adaptive RL optimization** hacking a historically valid surrogate endpoint. |
| **PAVs** (Setlur et al., `2410.08146`) / **Multi-Fidelity GFlowNets** (`2306.11715`) | 2023–2024 | Step-level progress advantages and diversity-preserving multi-fidelity active promotion. | Static process verifiers without closed-loop Prentice auto-decay when slow ground truth resolves. |

### Clear Novelty Gap (Track 3)
Existing LLM replay work (**HINDCAST**, **OpenForecaster**, **Turtel et al.**) handles *passive prediction*, while **PPI / Predictions as Surrogates** handles *static* observational inference. **Our contribution (`H3` + `CCMV`)** targets **active RL under delayed feedback**: unifying propensity-logged AIPW replay (in-support), co-adaptive simulation + budgeted randomized micro-pilots (quantifying an irreducible **Causal Latency Floor** outside support), and **Prentice-criterion auto-decaying milestone weights (CCMV)** that automatically quarantine a surrogate endpoint the moment slow Tier 3 outcomes reveal it is being Goodharted (`EXP-015`).
