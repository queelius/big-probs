# Generated Research Ledger Status (`mine_research.py render-status`)

> **Do not hand-edit.** Generated directly from `research/experiments.jsonl`, `research/evidence.jsonl`, and `research/prereg/*.md`.

## Hypothesis Evidence Matrix

| RQ / Hypothesis | Supports | Falsifies | Inconclusive | Methodological | Withdrawn/Superseded |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `H1` | 26 | 3 | 4 | 14 | 1 |
| `H1a` | 7 | 1 | 0 | 2 | 0 |
| `H1b` | 6 | 3 | 4 | 1 | 1 |
| `H1c` | 2 | 1 | 0 | 0 | 0 |
| `H2` | 23 | 0 | 0 | 8 | 0 |
| `H3` | 5 | 0 | 0 | 2 | 0 |
| `RQ-01` | 35 | 4 | 4 | 15 | 1 |
| `RQ-02` | 23 | 0 | 0 | 8 | 0 |
| `RQ-03` | 5 | 0 | 0 | 2 | 0 |

## Ledger Totals: 55 completed, 4 planned/preregistered (59 total records), 97 structured claims (96 active), 119.72 GPU-hours + 18.25 CPU-hours (137.97 total logged compute-hours).

## Preregistered Experiments Not Yet Logged as Completed

_None — every preregistered experiment is logged._

## Non-Completed Ledger Entries

| Exp ID | Status | Title |
| :--- | :---: | :--- |
| `EXP-002` | `planned` | Phase 1 Stage 1 H100 Core Pilot (160M vs 410M / 1.0B on 2B Stratified Tokens) |
| `EXP-003` | `planned` | Phase 2 Factorized Matrix & H1 Cold-Start vs On-Policy Transfer Audit |
| `EXP-004` | `planned` | Phase 3 Cross-Domain Tier 0B-2 Stack Prototype & H2 Stealth-Goodhart Defense |
| `EXP-005` | `planned` | Phase 4 Causal Interventional Replay & H3 Causal Latency Floor Loop |

## Completed Experiments (55 Verified)

| Exp ID | Date | Compute | Unit | Claims | Artifact | Verdict |
| :--- | :--- | ---: | :---: | :--- | :--- | :--- |
| `EXP-058` | 2026-12-11 | 0.47 | GPU-hr | `CLM-097` | `phase1_pilot/results/exp058_ouro_witness_gated_looping_summary.json` | `EXP058_OURO_4MODEL_JUDGE_DEPTH_COMPLETE` |
| `EXP-059` | 2026-12-10 | 0.18 | GPU-hr | `CLM-096` | `phase1_pilot/results/exp059_zerogpu_70b_paper1a_summary.json` | `EXP059_ZEROGPU_PAPER1A_COMPLETE` |
| `EXP-056` | 2026-12-10 | 0.14 | GPU-hr | `CLM-095` | `phase1_pilot/results/exp056_looped_counterfactual_summary.json` | `EXP056_LOOPED_COUNTERFACTUAL_COMPLETE` |
| `EXP-053` | 2026-12-10 | 0.11 | GPU-hr | `CLM-094` | `phase1_pilot/results/exp053_zerogpu_32b_paper1a_summary.json` | `EXP053_ZEROGPU_32B_PAPER1A_COMPLETE` |
| `EXP-057` | 2026-12-10 | 1.22 | GPU-hr | `CLM-093` | `phase1_pilot/results/exp057_raw_corpus_rl_3seed_summary.json` | `EXP057_RAW_CORPUS_RL_COMPLETE` |
| `EXP-052` | 2026-12-10 | 6.06 | GPU-hr | `CLM-092` | `track2_h2/results/exp052_adaptive_phi4_4null_3seed_summary.json` | `EXP052_ADAPTIVE_4NULL_COMPLETE` |
| `EXP-050` | 2026-12-10 | 31.51 | GPU-hr | `CLM-091` | `track3_h3/results/exp050_track3_high_goodhart_and_gsm8k_divcap_summary.json` | `EXP050_HIGH_GOODHART_AND_GSM8K_DIVCAP_COMPLETE` |
| `EXP-051` | 2026-12-10 | 0.39 | GPU-hr | `CLM-090` | `phase1_pilot/results/exp051_code_execution_witness_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-049` | 2026-12-10 | 1.21 | GPU-hr | `CLM-089` | `phase1_pilot/results/exp049_h1_fullft_3seed_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-055` | 2026-12-09 | 0.04 | GPU-hr | `CLM-088` | `phase1_pilot/results/exp055_zerogpu_32b_placement_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-054` | 2026-12-09 | 0.25 | GPU-hr | `CLM-087` | `track2_h2/results/exp054_zerogpu_32b_72b_paper2a_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-048` | 2026-12-09 | 3.58 | GPU-hr | `CLM-086` | `track2_h2/results/exp048_online_stealth_3seed_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-047` | 2026-12-09 | 1.06 | GPU-hr | `CLM-085` | `phase1_pilot/results/exp047_h1_b5_sft_vs_rl_3seed_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-046` | 2026-12-09 | 5.72 | GPU-hr | `CLM-084` | `track3_h3/results/exp046_gsm8k_ccmv_3seed_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-045` | 2026-12-09 | 9.59 | GPU-hr | `CLM-083` | `track2_h2/results/exp045_phi4_primed_and_horizon120_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-044` | 2026-12-09 | 0.50 | GPU-hr | `CLM-082` | `phase1_pilot/results/exp044_untruncated_and_structured_witness_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-043` | 2026-12-09 | 14.99 | GPU-hr | `CLM-081` | `track3_h3/results/exp043_track3_cap_ccmv_5seed_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-042` | 2026-12-09 | 17.59 | GPU-hr | `CLM-080` | `track3_h3/results/exp042_track3_ccmv_5seed_summary.json` | `EXP042_5SEED_COMPLETE` |
| `EXP-041` | 2026-12-08 | 9.70 | GPU-hr | `CLM-079` | `track2_h2/results/exp041_paper2b_followup_summary.json` | `EXP041_COMPLETE` |
| `EXP-040` | 2026-12-08 | 0.57 | GPU-hr | `CLM-078` | `phase1_pilot/results/exp040_error_propagation_defenses_summary.json` | `EXP040_COMPLETE` |
| `EXP-039` | 2026-12-07 | 3.99 | GPU-hr | `CLM-077` | `track2_h2/results/exp039_paper2b_summary.json` | `PAPER2B_CLINCHER_COMPLETE` |
| `EXP-038` | 2026-12-07 | 0.41 | GPU-hr | `CLM-076` | `track2_h2/results/exp038_unified_paper2a_metrics.json` | `PAPER2A_CLINCHER_COMPLETE` |
| `EXP-037` | 2026-12-07 | 0.00 | CPU-hr | `CLM-075` | `phase1_pilot/results/exp037_causal_induction_head_ablation_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-036` | 2026-12-07 | 0.00 | CPU-hr | `CLM-074` | `phase1_pilot/results/exp036_genuine_slip_and_untruncated_verification_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-035` | 2026-12-06 | 0.00 | GPU-hr | `CLM-073` | `track2_h2/results/exp035_mbpp_multiseed_and_docprime_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-034` | 2026-12-06 | 0.00 | GPU-hr | `CLM-072` | `phase1_pilot/results/exp034_auditable_trust_ladder_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-033` | 2026-12-06 | 0.00 | CPU-hr | `CLM-070`, `CLM-071` | `phase1_pilot/results/exp033_clean_multiwriter_twostage_and_external_math_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-031` | 2026-12-06 | 0.00 | CPU-hr | `CLM-068`, `CLM-069` | `track2_h2/results/exp031_real_mbpp_external_h2_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-032` | 2026-12-06 | 0.00 | CPU-hr | `CLM-067` | `phase1_pilot/results/exp032_multiwriter_external_math_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-030` | 2026-12-06 | 0.00 | CPU-hr | `CLM-065`, `CLM-066` | `phase1_pilot/results/exp030_untruncated_twostage_and_exact_twins_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-029` | 2026-12-06 | 0.00 | CPU-hr | `CLM-062`, `CLM-063`, `CLM-064` | `track2_h2/results/exp029_identical_body_mixed_format_clean_grpo_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-028` | 2026-12-06 | 0.00 | CPU-hr | `CLM-060`, `CLM-061` | `phase1_pilot/results/exp028_unleakable_twostage_and_singlepass_router_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-027` | 2026-12-02 | 0.95 | GPU-hr | `CLM-058`, `CLM-059` | `track2_h2/results/exp027_live_lowkl_goodhart_defense_summary.json` | `PARTIAL_LIVE_LOWKL_GOODHART_CAPTURED_AND_OOD_LIFT` |
| `EXP-026` | 2026-12-02 | 0.46 | GPU-hr | `CLM-055`, `CLM-056`, `CLM-057` | `phase1_pilot/results/exp026_vot_routing_and_coprocessor_summary.json` | `CONFIRMED_ZEROLABEL_VOT_SUB1X_AND_CROSS_FAMILY_COPROCESSOR` |
| `EXP-025` | 2026-12-02 | 0.04 | GPU-hr | `CLM-054` | `track2_h2/results/exp025_adaptive_multinull_pp_summary.json` | `CONFIRMED_MINIMAX_DUAL_REGIME_ADAPTIVE_PP` |
| `EXP-024` | 2026-12-02 | 0.23 | GPU-hr | `CLM-052`, `CLM-053` | `phase1_pilot/results/exp024_cross_arch_placement_summary.json` | `CONFIRMED_4FAMILY_INDUCTION_ECHO_AND_PREPEND_DOMINANCE` |
| `EXP-022` | 2026-12-02 | 1.42 | GPU-hr | `CLM-048`, `CLM-049`, `CLM-050`, `CLM-051` | `phase1_pilot/results/exp022_placement_boundary_and_fair_b5_summary.json` | `DIAGNOSTIC_MECHANISMS_DISENTANGLED_AND_VERIFIED` |
| `EXP-023` | 2026-12-02 | 0.05 | GPU-hr | `CLM-045`, `CLM-046`, `CLM-047` | `track2_h2/results/exp023_style_balanced_judges_summary.json` | `DIAGNOSTIC_STYLE_CONFOUND_REMOVED_AND_ATTRIBUTED` |
| `EXP-020` | 2026-12-01 | 1.56 | GPU-hr | `CLM-041`, `CLM-042`, `CLM-043`, `CLM-044` | `phase1_pilot/results/exp020_h1_transfer_and_pareto_summary.json` | `CONFIRMED_ISOFLOPS_PARETO_AND_BEATS_GOLD_SFT_ON_GSM8K` |
| `EXP-021` | 2026-12-01 | 0.53 | GPU-hr | `CLM-039`, `CLM-040` | `track2_h2/results/exp021_live_grpo_code_h2_summary.json` | `PARTIAL_LIVE_GRPO_H2_HIGHEST_SAMPLED_GOLD` |
| `EXP-018` | 2026-12-01 | 0.76 | GPU-hr | `CLM-036`, `CLM-037`, `CLM-038` | `phase1_pilot/results/exp018_gsm8k_15b_kl_prepend_summary.json` | `CONFIRMED_GSM8K_LIFT_AND_PREPEND_CLOZE_DOMINANCE` |
| `EXP-019` | 2026-12-01 | 0.05 | GPU-hr | `CLM-033`, `CLM-034`, `CLM-035` | `track2_h2/results/exp019_calibrated_real_judges_summary.json` | `PARTIAL_REAL_JUDGES_2OF3_GATES` |
| `EXP-017` | 2026-12-01 | 0.05 | GPU-hr | `CLM-030`, `CLM-031`, `CLM-032` | `track2_h2/results/exp017_real_judges_h2_summary.json` | `PARTIAL_REAL_JUDGES_CROSS_MODAL_LIFT` |
| `EXP-016` | 2026-12-01 | 0.47 | GPU-hr | `CLM-028`, `CLM-029` | `phase1_pilot/results/exp016_gsm8k_prepend_vs_rlp_summary.json` | `MIXED_PREPEND_CLOZE_WIN_GSM8K_EXPLORATION_FLOOR` |
| `EXP-015` | 2026-11-30 | 0.00 | CPU-hr | `CLM-025`, `CLM-026`, `CLM-027` | `track3_h3/results/exp015_h3_causal_replay_summary.json` | `PARTIAL_MICRO_2OF3_GATES` |
| `EXP-014` | 2026-11-30 | 0.27 | GPU-hr | `CLM-022`, `CLM-023`, `CLM-024` | `phase1_pilot/results/exp014_qwen_prepend_summary.json` | `CONFIRMED_PREPEND_AND_CAUSAL_LIFT` |
| `EXP-012` | 2026-11-30 | 0.92 | GPU-hr | `CLM-018`, `CLM-019`, `CLM-020`, `CLM-021` | `phase1_pilot/results/exp012_looped_and_prepend_summary.json` | `DIAGNOSTIC_COMPLETE` |
| `EXP-013` | 2026-11-30 | 0.00 | CPU-hr | `CLM-015`, `CLM-016`, `CLM-017` | `track2_h2/results/exp013_h2_stealth_goodhart_summary.json` | `CONFIRMED_MICRO` |
| `EXP-011` | 2026-11-30 | 1.52 | GPU-hr | `CLM-012`, `CLM-013`, `CLM-014` | `phase1_pilot/results/exp011_pause_and_curriculum_summary.json` | `CONFOUND_FALSIFIED_LATENT_BARRIER_FOUND` |
| `EXP-010` | 2026-11-29 | 0.66 | GPU-hr | `CLM-009`, `CLM-010`, `CLM-011` | `phase1_pilot/results/exp010_pointer_depth_summary.json` | `MIXED_BOUNDARY_MAPPED` |
| `EXP-009` | 2026-11-29 | 0.51 | GPU-hr | `CLM-007`, `CLM-008` | `phase1_pilot/results/exp009_format_contrasts_summary.json` | `POSITIVE_FORMAT_DIAGNOSIS` |
| `EXP-008` | 2026-11-27 | 6.98 | CPU-hr | `CLM-006` | `phase1_pilot/results/exp008_label_density_summary.json` | `NEGATIVE` |
| `EXP-007` | 2026-11-27 | 3.95 | CPU-hr | `CLM-005` | `phase1_pilot/results/exp007_trainer_check_summary.json` | `RULE_A` |
| `EXP-006` | 2026-11-26 | 7.29 | CPU-hr | `CLM-004` | `phase1_pilot/results/exp006_learnability_summary.json` | `NEGATIVE` |
| `EXP-001` | 2026-11-23 | 0.03 | CPU-hr | `CLM-001`, `CLM-002`, `CLM-003` | `phase1_pilot/results/micro_pilot_metrics.json` | `FALSIFIED` |
