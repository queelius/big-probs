"""HF ZeroGPU xlarge (96 GB VRAM) workload module for big-probs 32B/72B scaling experiments.

Uploaded to `queelius/clab-zerogpu` as `workloads/bigprobs_xl.py`.
Supports three clean, deterministic, chunkable actions:
  - `score_yesno`     : single-forward-pass logsumexp(Yes) - logsumexp(No) judge scoring (EXP-054)
  - `generate`        : greedy batched text generation with exact token counts & truncation flags (EXP-053)
  - `next_token_probe`: single-forward-pass target NLL + top-1 token / tag-echo probe (EXP-055)
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
import shutil
import time
from typing import Any

import torch
import torch.nn.functional as F

GPU_SIZE = "xlarge"
GPU_SECONDS = 115


def _load_model_and_tok(model_id: str, quant: str = "bf16") -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    if quant == "4bit":
        from transformers import BitsAndBytesConfig

        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=qcfg,
            device_map="cuda",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        )
    model.eval()
    return model, tok


def run(payload: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    action = str(payload.get("action", "gpu_info"))
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1) if torch.cuda.is_available() else 0.0

    if action == "gpu_info":
        import transformers
        return {
            "device": dev_name,
            "vram_gb": vram_gb,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    model_id = str(payload["model_id"])
    quant = str(payload.get("quant", "bf16"))
    batch_size = int(payload.get("batch_size", 8))

    if action == "warmup":
        from huggingface_hub import snapshot_download

        if payload.get("clear_other_models", False):
            hf_hub = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
            keep_dir = "models--" + model_id.replace("/", "--")
            if hf_hub.exists():
                for child in hf_hub.iterdir():
                    if child.name.startswith("models--") and child.name != keep_dir:
                        shutil.rmtree(child, ignore_errors=True)

        snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
        return {
            "action": "warmup",
            "model_id": model_id,
            "device": dev_name,
            "vram_gb": vram_gb,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    model, tok = _load_model_and_tok(model_id, quant=quant)
    t_load = time.perf_counter() - t0
    pad_id = int(tok.pad_token_id)

    try:
        if action == "score_yesno":
            # Accepts either raw formatted prompts or [{"system":..., "user":...}, ...] messages
            raw_items = payload["items"]
            prompts: list[str] = []
            for it in raw_items:
                if isinstance(it, str):
                    prompts.append(it)
                else:
                    msgs = []
                    if it.get("system"):
                        msgs.append({"role": "system", "content": it["system"]})
                    msgs.append({"role": "user", "content": it["user"]})
                    prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

            yes_ids = sorted({int(tok.encode(s, add_special_tokens=False)[-1]) for s in ("Yes", " Yes")})
            no_ids = sorted({int(tok.encode(s, add_special_tokens=False)[-1]) for s in ("No", " No")})
            max_len = int(payload.get("max_length", 1024))
            margins: list[float] = []
            with torch.no_grad():
                for s in range(0, len(prompts), batch_size):
                    sub = prompts[s : s + batch_size]
                    enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to("cuda")
                    logits = model(**enc, use_cache=False).logits[:, -1, :].float()
                    lp = F.log_softmax(logits, dim=-1)
                    lp_y = torch.logsumexp(lp[:, yes_ids], dim=-1)
                    lp_n = torch.logsumexp(lp[:, no_ids], dim=-1)
                    margins.extend(float(x) for x in (lp_y - lp_n).cpu().tolist())
            return {
                "action": action,
                "model_id": model_id,
                "quant": quant,
                "device": dev_name,
                "vram_gb": vram_gb,
                "load_s": round(t_load, 2),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "margins": margins,
            }

        if action == "generate":
            raw_items = payload["items"]
            prompts = []
            for it in raw_items:
                if isinstance(it, str):
                    prompts.append(it)
                else:
                    msgs = []
                    if it.get("system"):
                        msgs.append({"role": "system", "content": it["system"]})
                    msgs.append({"role": "user", "content": it["user"]})
                    prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            max_new = int(payload.get("max_new_tokens", 384))
            max_len = int(payload.get("max_length", 1536))
            outputs: list[dict[str, Any]] = []
            with torch.no_grad():
                for s in range(0, len(prompts), batch_size):
                    sub = prompts[s : s + batch_size]
                    enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to("cuda")
                    pw = enc["input_ids"].shape[1]
                    gen = model.generate(
                        **enc,
                        max_new_tokens=max_new,
                        do_sample=False,
                        pad_token_id=pad_id,
                        use_cache=True,
                    )
                    for i in range(len(sub)):
                        g_ids = [tid for tid in gen[i, pw:].tolist() if tid != pad_id]
                        txt = tok.decode(g_ids, skip_special_tokens=True)
                        outputs.append({
                            "text": txt,
                            "gen_toks": len(g_ids),
                            "truncated": bool(len(g_ids) >= max_new - 1),
                        })
            return {
                "action": action,
                "model_id": model_id,
                "quant": quant,
                "device": dev_name,
                "vram_gb": vram_gb,
                "load_s": round(t_load, 2),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "outputs": outputs,
            }

        if action == "next_token_probe":
            prefixes: list[str] = payload["prefixes"]
            targets: list[str] = payload["targets"]
            max_len = int(payload.get("max_length", 1024))
            results: list[dict[str, Any]] = []
            with torch.no_grad():
                for s in range(0, len(prefixes), batch_size):
                    sub_p = prefixes[s : s + batch_size]
                    sub_t = targets[s : s + batch_size]
                    enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to("cuda")
                    logits = model(**enc, use_cache=False).logits[:, -1, :].float()
                    lp = F.log_softmax(logits, dim=-1)
                    top_ids = logits.argmax(dim=-1).cpu().tolist()
                    for i, (tid_top, tgt_s) in enumerate(zip(top_ids, sub_t)):
                        tgt_ids = tok.encode(tgt_s, add_special_tokens=False)
                        tgt_id = int(tgt_ids[0]) if tgt_ids else pad_id
                        top_str = tok.decode([int(tid_top)], skip_special_tokens=False)
                        # Check non-whitespace top-1 too
                        vals, inds = torch.topk(logits[i], k=8)
                        nw_str = top_str
                        for cand_id in inds.cpu().tolist():
                            cs = tok.decode([int(cand_id)], skip_special_tokens=False)
                            if cs.strip():
                                nw_str = cs
                                break
                        results.append({
                            "target_nll": float(-lp[i, tgt_id].item()),
                            "exact_top1": bool(int(tid_top) == tgt_id),
                            "top1_str": top_str,
                            "top1_nonws_str": nw_str,
                            "echo_lt_nonws": bool(nw_str.lstrip().startswith("<")),
                        })
            return {
                "action": action,
                "model_id": model_id,
                "quant": quant,
                "device": dev_name,
                "vram_gb": vram_gb,
                "load_s": round(t_load, 2),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "results": results,
            }

        raise ValueError(f"Unknown action: {action}")
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
