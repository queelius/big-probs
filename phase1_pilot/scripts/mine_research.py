#!/usr/bin/env python3
"""Audit, query, and mine the big-probs research ledger and structured evidence graph.

Verifies that every experiment in `research/experiments.jsonl` and every claim in
`research/evidence.jsonl` resolves cleanly to existing artifacts, Git commits,
registered RQs/hypotheses (`research/QUESTIONS.md`), dead ends (`research/BACKLOG.md`),
and exact metric paths inside raw JSON artifacts.

Usage examples (run from phase1_pilot/ or repo root):
  uv run python scripts/mine_research.py audit
  uv run python scripts/mine_research.py summary
  uv run python scripts/mine_research.py query --rq H1 --active-only
  uv run python scripts/mine_research.py query --polarity falsifies --format latex
  uv run python scripts/mine_research.py query --search "delimiter" --format json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER = REPO_ROOT / "research" / "experiments.jsonl"
DEFAULT_EVIDENCE = REPO_ROOT / "research" / "evidence.jsonl"
DEFAULT_QUESTIONS = REPO_ROOT / "research" / "QUESTIONS.md"
DEFAULT_BACKLOG = REPO_ROOT / "research" / "BACKLOG.md"

VALID_POLARITIES = frozenset({"supports", "falsifies", "inconclusive", "methodological", "withdrawn"})
VALID_EXP_STATUSES = frozenset({"planned", "preregistered", "running", "completed", "aborted", "superseded"})

_RQ_HEADING_RE = re.compile(r"^###\s+`((?:RQ-\d+|H\d+[a-z]?))`", re.MULTILINE)
_DE_HEADING_RE = re.compile(r"^###\s+`(DE-\d+)`", re.MULTILINE)
_SEGMENT_RE = re.compile(r"^([^\[\]]+)(?:\[(.+)\])?$")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_no}, got {type(obj).__name__}")
        rows.append(obj)
    return rows


def registered_rq_ids(questions_md: Path = DEFAULT_QUESTIONS) -> set[str]:
    if not questions_md.exists():
        return set()
    return set(_RQ_HEADING_RE.findall(questions_md.read_text(encoding="utf-8")))


def registered_dead_end_ids(backlog_md: Path = DEFAULT_BACKLOG) -> set[str]:
    if not backlog_md.exists():
        return set()
    return set(_DE_HEADING_RE.findall(backlog_md.read_text(encoding="utf-8")))


def git_commit_exists(sha: str, repo_root: Path = REPO_ROOT) -> bool:
    try:
        subprocess.check_call(
            ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
            cwd=repo_root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def resolve_json_path(obj: Any, path: str) -> Any:
    """Resolve a structured path inside a parsed JSON document.

    Supports:
      - dotted keys: `arms.I2-Hybrid.pareto.hard_bpb`
      - list index:  `arms[0].final_test_acc`
      - list filter: `arms[arm=F8].primary_d0.acc` or `mcnemar_tests[arm_a=F5,arm_b=F8].p_bonf10`
    """
    cur = obj
    for seg in path.split("."):
        m = _SEGMENT_RE.match(seg)
        if not m:
            raise KeyError(f"Malformed path segment {seg!r} in {path!r}")
        key, bracket = m.group(1), m.group(2)
        if not isinstance(cur, dict) or key not in cur:
            raise KeyError(f"Key {key!r} not found while resolving {path!r}")
        cur = cur[key]
        if bracket is not None:
            if not isinstance(cur, list):
                raise KeyError(f"Expected list at {key!r} while resolving {path!r}")
            if bracket.isdigit():
                idx = int(bracket)
                if not (0 <= idx < len(cur)):
                    raise KeyError(f"Index {idx} out of range at {key!r} in {path!r}")
                cur = cur[idx]
            else:
                preds = [tuple(part.split("=", 1)) for part in bracket.split(",")]
                matches = [
                    item for item in cur
                    if isinstance(item, dict) and all(str(item.get(k)) == v for k, v in preds)
                ]
                if len(matches) != 1:
                    raise KeyError(
                        f"Filter [{bracket}] matched {len(matches)} items (expected 1) at {key!r} in {path!r}"
                    )
                cur = matches[0]
    return cur


def _values_match(actual: Any, expected: Any, tol: float = 1e-4) -> bool:
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            return False
        if math.isnan(expected) or math.isinf(expected):
            return False
        return abs(float(actual) - float(expected)) <= max(tol, tol * abs(float(expected)))
    return actual == expected


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_last_commit_for_path(rel_path: str, repo_root: Path = REPO_ROOT) -> str | None:
    proc = subprocess.run(
        ["git", "log", "-n", "1", "--format=%h", "--", rel_path],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else None


def is_cpu_hardware(hw: str | None) -> bool:
    s = (hw or "").lower()
    if any(k in s for k in ("gpu", "a100", "h100", "h200", "l4", "t4", "blackwell", "zerogpu", "rtx", "cuda")):
        return False
    return "cpu" in s


def audit_research(
    *,
    repo_root: Path = REPO_ROOT,
    ledger_path: Path = DEFAULT_LEDGER,
    evidence_path: Path = DEFAULT_EVIDENCE,
    questions_path: Path = DEFAULT_QUESTIONS,
    backlog_path: Path = DEFAULT_BACKLOG,
    check_git: bool = True,
    reject_moving_refs: bool = True,
) -> list[str]:
    """Return a list of audit error messages (empty list == 100% consistent)."""
    errors: list[str] = []
    valid_rqs = registered_rq_ids(questions_path)
    valid_des = registered_dead_end_ids(backlog_path)

    # 1. Audit research/experiments.jsonl
    try:
        experiments = load_jsonl(ledger_path)
    except ValueError as exc:
        return [str(exc)]

    exp_ids: set[str] = set()
    for idx, exp in enumerate(experiments, start=1):
        eid = exp.get("exp_id")
        if not isinstance(eid, str) or not eid.strip():
            errors.append(f"experiments.jsonl:{idx}: missing or invalid exp_id")
            continue
        if eid in exp_ids:
            errors.append(f"experiments.jsonl:{idx}: duplicate exp_id {eid!r}")
        exp_ids.add(eid)

        status = exp.get("status")
        if status not in VALID_EXP_STATUSES:
            errors.append(f"{eid}: invalid status {status!r}")
        if status == "completed" and exp.get("verdict") in (None, "", "UNKNOWN", "PENDING"):
            errors.append(f"{eid}: completed experiment has invalid verdict {exp.get('verdict')!r}")

        for rq in exp.get("rq_ids") or []:
            if valid_rqs and rq not in valid_rqs:
                errors.append(f"{eid}: unregistered rq_id {rq!r} (not in {questions_path.name})")

        sup = exp.get("supersedes")
        if sup and sup not in exp_ids:
            errors.append(f"{eid}: supersedes {sup!r} which does not precede it in ledger")

        artifacts = exp.get("artifacts") or {}
        if isinstance(artifacts, dict):
            for path_key in ("local_metrics", "local_report", "launcher"):
                rel = artifacts.get(path_key)
                if rel and not (repo_root / rel).exists():
                    errors.append(f"{eid}: missing artifact {path_key}={rel!r}")
            if check_git:
                for sha_key in ("git_sha", "preregistration_commit"):
                    sha = artifacts.get(sha_key)
                    if sha and not git_commit_exists(str(sha), repo_root):
                        errors.append(f"{eid}: {sha_key}={sha!r} not found in Git history")

    # 2. Audit research/evidence.jsonl
    try:
        claims = load_jsonl(evidence_path)
    except ValueError as exc:
        errors.append(str(exc))
        return errors

    json_cache: dict[str, Any] = {}
    claim_ids: set[str] = set()
    for idx, clm in enumerate(claims, start=1):
        cid = clm.get("claim_id")
        if not isinstance(cid, str) or not cid.strip():
            errors.append(f"evidence.jsonl:{idx}: missing or invalid claim_id")
            continue
        if cid in claim_ids:
            errors.append(f"evidence.jsonl:{idx}: duplicate claim_id {cid!r}")
        claim_ids.add(cid)

        eid = clm.get("exp_id")
        if eid not in exp_ids:
            errors.append(f"{cid}: exp_id {eid!r} not found in experiments.jsonl")

        pol = clm.get("polarity")
        if pol not in VALID_POLARITIES:
            errors.append(f"{cid}: invalid polarity {pol!r}")

        for rq in clm.get("rq_ids") or []:
            if valid_rqs and rq not in valid_rqs:
                errors.append(f"{cid}: unregistered rq_id {rq!r}")

        for de in clm.get("dead_end_ids") or []:
            if valid_des and de not in valid_des:
                errors.append(f"{cid}: unregistered dead_end_id {de!r}")

        sup = clm.get("supersedes")
        if sup and sup not in claim_ids:
            errors.append(f"{cid}: supersedes {sup!r} not found earlier in evidence.jsonl")

        ev = clm.get("evidence")
        if not isinstance(ev, dict):
            errors.append(f"{cid}: missing structured 'evidence' object")
            continue

        rel_art = ev.get("artifact")
        if not rel_art:
            errors.append(f"{cid}: evidence.artifact is required")
            continue
        art_path = repo_root / rel_art
        if not art_path.exists():
            errors.append(f"{cid}: evidence.artifact {rel_art!r} does not exist")
            continue

        if check_git:
            for sha_field in ("git_commit", "code_commit", "artifact_commit"):
                sha = ev.get(sha_field)
                if not sha:
                    continue
                if reject_moving_refs and str(sha).strip().upper() == "HEAD":
                    errors.append(f"{cid}: evidence.{sha_field} uses moving ref 'HEAD' (pin an immutable commit SHA)")
                elif not git_commit_exists(str(sha), repo_root):
                    errors.append(f"{cid}: evidence.{sha_field} {sha!r} not found in Git history")

        expected_sha256 = ev.get("artifact_sha256")
        if expected_sha256:
            actual_sha256 = file_sha256(art_path)
            if actual_sha256 != str(expected_sha256).strip().lower():
                errors.append(
                    f"{cid}: artifact SHA-256 mismatch on {rel_art!r} — expected {expected_sha256}, got {actual_sha256}"
                )

        if rel_art.endswith(".json"):
            if rel_art not in json_cache:
                try:
                    json_cache[rel_art] = json.loads(art_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    errors.append(f"{cid}: invalid JSON in {rel_art!r}: {exc}")
                    continue
            payload = json_cache[rel_art]
            checks = ev.get("checks") or []
            if not checks and ev.get("metric_path"):
                checks = [{"path": ev["metric_path"], **({"expected": ev["expected"]} if "expected" in ev else {})}]
            for chk in checks:
                mpath = chk.get("path")
                if not mpath:
                    errors.append(f"{cid}: check missing 'path'")
                    continue
                try:
                    actual = resolve_json_path(payload, mpath)
                except KeyError as exc:
                    errors.append(f"{cid}: {exc} in {rel_art!r}")
                    continue
                if "expected" in chk and not _values_match(actual, chk["expected"], tol=chk.get("tol", 1e-4)):
                    errors.append(
                        f"{cid}: metric drift at {rel_art}:{mpath} — expected {chk['expected']!r}, got {actual!r}"
                    )

    return errors


def filter_claims(
    claims: list[dict[str, Any]],
    *,
    rq: str | None = None,
    exp: str | None = None,
    polarity: str | None = None,
    dead_end: str | None = None,
    search: str | None = None,
    active_only: bool = False,
) -> list[dict[str, Any]]:
    superseded = {c["supersedes"] for c in claims if c.get("supersedes")}
    out: list[dict[str, Any]] = []
    q = search.lower() if search else None
    for c in claims:
        if active_only and (c.get("claim_id") in superseded or c.get("polarity") == "withdrawn"):
            continue
        if rq and rq not in (c.get("rq_ids") or []):
            continue
        if exp and c.get("exp_id") != exp:
            continue
        if polarity and c.get("polarity") != polarity:
            continue
        if dead_end and dead_end not in (c.get("dead_end_ids") or []):
            continue
        if q and q not in json.dumps(c, ensure_ascii=False).lower():
            continue
        out.append(c)
    return out


def _escape_latex(text: str) -> str:
    for ch, rep in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                    ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                    ("^", r"\textasciicircum{}")):
        text = text.replace(ch, rep)
    return text


def render_claims_markdown(claims: list[dict[str, Any]]) -> str:
    lines = [
        "| Claim | Exp | Polarity | RQs | Dead Ends | Scope | Claim & Provenance |",
        "| :--- | :--- | :---: | :--- | :--- | :--- | :--- |",
    ]
    for c in claims:
        rqs = ", ".join(f"`{r}`" for r in c.get("rq_ids") or []) or "—"
        des = ", ".join(f"`{d}`" for d in c.get("dead_end_ids") or []) or "—"
        art = c.get("evidence", {}).get("artifact", "—")
        sha = c.get("evidence", {}).get("git_commit")
        prov = f"`{art}`" + (f" (`{sha}`)" if sha else "")
        lines.append(
            f"| `{c['claim_id']}` | `{c['exp_id']}` | `{c['polarity']}` | {rqs} | {des} "
            f"| {c.get('scope', '—')} | {c.get('claim', '')} [{prov}] |"
        )
    return "\n".join(lines)


def render_claims_latex(claims: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{tabular}{llllp{6.5cm}}",
        r"\toprule",
        r"Claim & Exp & Polarity & RQs & Finding \\",
        r"\midrule",
    ]
    for c in claims:
        rqs = ", ".join(c.get("rq_ids") or [])
        lines.append(
            f"{_escape_latex(c['claim_id'])} & {_escape_latex(c['exp_id'])} & "
            f"{_escape_latex(c['polarity'])} & {_escape_latex(rqs)} & "
            f"{_escape_latex(c.get('claim', ''))} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def render_summary_markdown(
    experiments: list[dict[str, Any]],
    claims: list[dict[str, Any]],
    questions_path: Path = DEFAULT_QUESTIONS,
) -> str:
    superseded = {c["supersedes"] for c in claims if c.get("supersedes")}
    by_rq: dict[str, Counter[str]] = defaultdict(Counter)
    all_rqs = sorted(registered_rq_ids(questions_path))
    for c in claims:
        is_sup = c.get("claim_id") in superseded
        pol = "withdrawn" if (is_sup or c.get("polarity") == "withdrawn") else c.get("polarity", "unknown")
        for rq in c.get("rq_ids") or []:
            by_rq[rq][pol] += 1

    lines = [
        "## Hypothesis Evidence Matrix",
        "",
        "| RQ / Hypothesis | Supports | Falsifies | Inconclusive | Methodological | Withdrawn/Superseded |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rq in all_rqs:
        cnt = by_rq[rq]
        lines.append(
            f"| `{rq}` | {cnt['supports']} | {cnt['falsifies']} | {cnt['inconclusive']} "
            f"| {cnt['methodological']} | {cnt['withdrawn']} |"
        )

    completed = [e for e in experiments if e.get("status") == "completed"]
    planned = [e for e in experiments if e.get("status") in ("planned", "preregistered")]
    gpu_hrs = sum(float(e.get("compute_hours") or 0.0) for e in completed if not is_cpu_hardware(e.get("hardware")))
    cpu_hrs = sum(float(e.get("compute_hours") or 0.0) for e in completed if is_cpu_hardware(e.get("hardware")))
    total_hrs = gpu_hrs + cpu_hrs
    lines.extend([
        "",
        f"## Ledger Totals: {len(completed)} completed, {len(planned)} planned/preregistered "
        f"({len(experiments)} total records), "
        f"{len(claims)} structured claims ({len(claims) - len(superseded)} active), "
        f"{gpu_hrs:.2f} GPU-hours + {cpu_hrs:.2f} CPU-hours ({total_hrs:.2f} total logged compute-hours).",
    ])
    return "\n".join(lines)


def render_ledger_status_markdown(
    experiments: list[dict[str, Any]],
    claims: list[dict[str, Any]],
    *,
    repo_root: Path = REPO_ROOT,
    questions_path: Path = DEFAULT_QUESTIONS,
) -> str:
    """Auto-generate a drift-free status dashboard directly from JSONL registries and prereg files."""
    exp_by_id = {e["exp_id"]: e for e in experiments if e.get("exp_id")}
    claims_by_exp: dict[str, list[str]] = defaultdict(list)
    for c in claims:
        if c.get("exp_id") and c.get("claim_id"):
            claims_by_exp[c["exp_id"]].append(c["claim_id"])

    prereg_dir = repo_root / "research" / "prereg"
    prereg_ids = sorted(p.stem for p in prereg_dir.glob("EXP-*.md")) if prereg_dir.exists() else []
    unlogged_prereg = [pid for pid in prereg_ids if pid not in exp_by_id]

    lines = [
        "# Generated Research Ledger Status (`mine_research.py render-status`)",
        "",
        "> **Do not hand-edit.** Generated directly from `research/experiments.jsonl`, `research/evidence.jsonl`, and `research/prereg/*.md`.",
        "",
        render_summary_markdown(experiments, claims, questions_path),
        "",
        "## Preregistered Experiments Not Yet Logged as Completed",
        "",
    ]
    if unlogged_prereg:
        lines.append("| Exp ID | Preregistration File | Ledger Status |")
        lines.append("| :--- | :--- | :---: |")
        for pid in unlogged_prereg:
            lines.append(f"| `{pid}` | `research/prereg/{pid}.md` | `preregistered / queued` |")
    else:
        lines.append("_None — every preregistered experiment is logged._")

    planned_rows = [e for e in experiments if e.get("status") != "completed"]
    if planned_rows:
        lines.extend(["", "## Non-Completed Ledger Entries", "", "| Exp ID | Status | Title |", "| :--- | :---: | :--- |"])
        for e in planned_rows:
            lines.append(f"| `{e['exp_id']}` | `{e.get('status')}` | {e.get('title', '—')} |")

    completed = [e for e in experiments if e.get("status") == "completed"]
    lines.extend([
        "",
        f"## Completed Experiments ({len(completed)} Verified)",
        "",
        "| Exp ID | Date | Compute | Unit | Claims | Artifact | Verdict |",
        "| :--- | :--- | ---: | :---: | :--- | :--- | :--- |",
    ])
    for e in reversed(completed):
        eid = e["exp_id"]
        unit = "CPU-hr" if is_cpu_hardware(e.get("hardware")) else "GPU-hr"
        hrs = float(e.get("compute_hours") or 0.0)
        cids = ", ".join(f"`{x}`" for x in claims_by_exp.get(eid, [])) or "—"
        art = (e.get("artifacts") or {}).get("local_metrics") or "—"
        lines.append(f"| `{eid}` | {e.get('date', '—')} | {hrs:.2f} | {unit} | {cids} | `{art}` | `{e.get('verdict', '—')}` |")
    return "\n".join(lines) + "\n"


def pin_evidence_provenance(
    *,
    repo_root: Path = REPO_ROOT,
    evidence_path: Path = DEFAULT_EVIDENCE,
) -> tuple[int, int]:
    """Backfill immutable `artifact_sha256` and replace moving `HEAD` refs with exact artifact commits."""
    claims = load_jsonl(evidence_path)
    n_sha_added = 0
    n_head_fixed = 0
    for c in claims:
        ev = c.get("evidence")
        if not isinstance(ev, dict):
            continue
        rel = ev.get("artifact")
        if not rel:
            continue
        art_path = repo_root / rel
        if art_path.exists():
            digest = file_sha256(art_path)
            if ev.get("artifact_sha256") != digest:
                ev["artifact_sha256"] = digest
                n_sha_added += 1
        art_commit = git_last_commit_for_path(rel, repo_root)
        if art_commit and not ev.get("artifact_commit"):
            ev["artifact_commit"] = art_commit
        if str(ev.get("git_commit") or "").strip().upper() == "HEAD":
            if art_commit:
                ev["git_commit"] = art_commit
                n_head_fixed += 1
    with evidence_path.open("w", encoding="utf-8") as f:
        for c in claims:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return n_sha_added, n_head_fixed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit, query, and mine the big-probs research memory.")
    p.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    p.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    p.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    p.add_argument("--backlog", type=Path, default=DEFAULT_BACKLOG)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Verify ledger, evidence graph, Git commits, and JSON metric paths")
    p_aud.add_argument("--no-git", action="store_true", help="Skip Git commit existence checks")

    sub.add_parser("summary", help="Print the hypothesis evidence matrix and compute totals")

    p_rs = sub.add_parser("render-status", help="Auto-generate drift-free LEDGER_STATUS.md from JSONL + prereg")
    p_rs.add_argument("--output", type=Path, default=REPO_ROOT / "research" / "LEDGER_STATUS.md")

    sub.add_parser("pin-evidence", help="Pin artifact_sha256 and replace moving HEAD refs in evidence.jsonl")

    p_q = sub.add_parser("query", help="Filter and export structured evidence claims")
    p_q.add_argument("--rq", default=None, help="Filter by RQ or hypothesis ID (e.g., H1, RQ-01)")
    p_q.add_argument("--exp", default=None, help="Filter by experiment ID (e.g., EXP-010)")
    p_q.add_argument("--polarity", choices=sorted(VALID_POLARITIES), default=None)
    p_q.add_argument("--dead-end", default=None, help="Filter by Dead-End ID (e.g., DE-008)")
    p_q.add_argument("--search", default=None, help="Case-insensitive substring search across claim records")
    p_q.add_argument("--active-only", action="store_true", help="Exclude withdrawn and superseded claims")
    p_q.add_argument("--format", choices=("markdown", "json", "latex"), default="markdown")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cmd == "audit":
        errs = audit_research(
            ledger_path=args.ledger,
            evidence_path=args.evidence,
            questions_path=args.questions,
            backlog_path=args.backlog,
            check_git=not args.no_git,
        )
        if errs:
            print(f"AUDIT FAILED ({len(errs)} error(s)):", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        exps = load_jsonl(args.ledger)
        clms = load_jsonl(args.evidence)
        print(f"AUDIT PASSED: {len(exps)} experiments, {len(clms)} verified claims, 0 errors.")
        return 0

    exps = load_jsonl(args.ledger)
    clms = load_jsonl(args.evidence)
    if args.cmd == "summary":
        print(render_summary_markdown(exps, clms, args.questions))
        return 0
    if args.cmd == "render-status":
        md = render_ledger_status_markdown(exps, clms, questions_path=args.questions)
        args.output.write_text(md, encoding="utf-8")
        print(f"Wrote {args.output} ({len(exps)} records, {len(clms)} claims)")
        return 0
    if args.cmd == "pin-evidence":
        n_sha, n_head = pin_evidence_provenance(evidence_path=args.evidence)
        print(f"Pinned {n_sha} artifact_sha256 digests and replaced {n_head} moving HEAD refs in {args.evidence}")
        return 0

    matched = filter_claims(
        clms, rq=args.rq, exp=args.exp, polarity=args.polarity,
        dead_end=args.dead_end, search=args.search, active_only=args.active_only,
    )
    if args.format == "json":
        print(json.dumps(matched, indent=2, ensure_ascii=False))
    elif args.format == "latex":
        print(render_claims_latex(matched))
    else:
        print(render_claims_markdown(matched))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
