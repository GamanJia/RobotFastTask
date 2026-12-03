#!/usr/bin/env python3
"""Closed-Loop Dev-14 Audit for Fine-Tuned `Visual Jev-0.8B` LoRA (STRICTLY ZERO blind12!)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import string
import sys

import av
import cv2
import numpy as np
from PIL import Image
import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

ROOT = Path("/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff")
sys.path.insert(0, str(ROOT / "experiments/visual_jev_20261130"))
from train_visual_jev_lora import JEV_RESIZE_WH, JEV_ROI_XYXY, QUESTION_SPECS, build_prompt


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora-dir", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    args = parser.parse_args()

    cal = json.loads((args.lora_dir / "jev_calibration.json").read_text(encoding="utf-8"))
    base_model_dir = cal["base_model"]
    temps = cal["temperatures"]
    device = torch.device("cuda:0")

    processor = AutoProcessor.from_pretrained(base_model_dir)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        base_model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model = PeftModel.from_pretrained(base, str(args.lora_dir)).to(device).eval()

    qkeys = ["Q2_cloth_subgoal", "Q2_cloth_garment", "Q3_cloth_flat_done"]
    letter_ids = {}
    for qk in qkeys:
        opts = QUESTION_SPECS[qk]["options"]
        labels = list(string.ascii_uppercase[: len(opts)])
        letter_ids[qk] = torch.tensor(
            [processor.tokenizer.encode(x, add_special_tokens=False)[0] for x in labels], device=device
        )

    eval_dirs = [
        ("iwam_soup_expert6", ROOT / "experiments/imagewam_20261127/eval_soup_B2s2000_50_S12_50_ode4_d6_expert6"),
        ("iwam_soup_hard8", ROOT / "experiments/imagewam_20261127/eval_soup_B2s2000_50_S12_50_ode4_d6_hard8"),
        ("p10_ema_expert6", ROOT / "experiments/ur3_cov65_20261127/eval_p10_ema_ur3cas_expert6"),
        ("p10_ema_hard8", ROOT / "experiments/ur3_cov65_20261127/eval_p10_ema_ur3cas_hard8"),
    ]
    ctx = {"workstation": "UR3_dual_arm_conveyor_0.05ms", "camera": "main_d435i_roi"}
    processor.tokenizer.padding_side = "left"

    rows = []
    for tag, edir in eval_dirs:
        sd = json.loads((edir / "summary.json").read_text())
        bc_map = {str(c["seed"]): (float(c["endpoint_body_coverage"]), str(c["garment_type"])) for c in sd["cases"]}
        for cdir in sorted((edir / "cases").iterdir()):
            if cdir.name not in bc_map:
                continue
            true_bc, gtype = bc_map[cdir.name]
            with av.open(str(cdir / "main.mp4")) as cont:
                frs = [f.to_ndarray(format="rgb24") for f in cont.decode(cont.streams.video[0])]
            rgb = frs[min(150, len(frs) - 1)]
            x0, y0, x1, y1 = JEV_ROI_XYXY
            roi = cv2.resize(rgb[y0:y1, x0:x1], JEV_RESIZE_WH, interpolation=cv2.INTER_AREA)
            pil_im = Image.fromarray(roi)

            prompts = [build_prompt(ctx, QUESTION_SPECS[qk]["question"], QUESTION_SPECS[qk]["options"]) for qk in qkeys]
            inputs = processor(text=prompts, images=[pil_im] * len(qkeys), return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**inputs, use_cache=False, logits_to_keep=1)
            v_logits = out.logits[:, -1, :].float()

            preds = {}
            for i, qk in enumerate(qkeys):
                opts = QUESTION_SPECS[qk]["options"]
                t = float(temps.get(qk, 1.0))
                probs = (v_logits[i, letter_ids[qk]] / t).softmax(dim=-1).cpu().tolist()
                best = int(np.argmax(probs))
                preds[qk] = {"answer": opts[best], "probs": {o: round(p, 4) for o, p in zip(opts, probs)}}

            rows.append({
                "tag": tag,
                "seed": cdir.name,
                "garment_type": gtype.upper(),
                "true_body_cov": round(true_bc, 4),
                "true_flat": true_bc >= 0.70,
                "q3_answer": preds["Q3_cloth_flat_done"]["answer"],
                "q3_p_yes": preds["Q3_cloth_flat_done"]["probs"]["YES"],
                "q2_subgoal": preds["Q2_cloth_subgoal"]["answer"],
                "q2_garment": preds["Q2_cloth_garment"]["answer"],
            })

    # Compute accuracy & sweep P(YES) threshold on all-28 and iwam-14
    all_garment_acc = sum(1 for r in rows if r["q2_garment"] == r["garment_type"]) / len(rows)
    all_q3_acc = sum(1 for r in rows if (r["q3_answer"] == "YES") == r["true_flat"]) / len(rows)
    u = [r for r in rows if not r["true_flat"]]
    f = [r for r in rows if r["true_flat"]]
    tp_u = sum(1 for r in u if r["q3_answer"] == "NO")
    fp_f = sum(1 for r in f if r["q3_answer"] == "NO")

    iw = [r for r in rows if r["tag"].startswith("iwam_soup_")]
    iw_u = [r for r in iw if not r["true_flat"]]
    iw_f = [r for r in iw if r["true_flat"]]
    iw_tp = sum(1 for r in iw_u if r["q3_answer"] == "NO")
    iw_fp = sum(1 for r in iw_f if r["q3_answer"] == "NO")

    summary = {
        "lora_dir": str(args.lora_dir),
        "total_dev14_rollouts": len(rows),
        "all28_garment_type_acc": round(all_garment_acc, 4),
        "all28_q3_acc": round(all_q3_acc, 4),
        "all28_tp_unflat": f"{tp_u}/{len(u)}",
        "all28_fp_on_flat": f"{fp_f}/{len(f)}",
        "iwam14_tp_unflat": f"{iw_tp}/{len(iw_u)}",
        "iwam14_fp_on_flat": f"{iw_fp}/{len(iw_f)}",
        "rows": rows,
    }
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    print("\n--- ImageWAM soup_B2s2000_50_S12_50 Dev-14 per-episode ---")
    for r in iw:
        print(f"  {r['seed']} {r['garment_type']:5s} true={r['true_body_cov']:.4f} ({'FLAT  ' if r['true_flat'] else 'UNFLAT'}) | Jev Q3={r['q3_answer']:3s} (p_yes={r['q3_p_yes']:.3f}) Q2={r['q2_subgoal']:15s} gar={r['q2_garment']}")


if __name__ == "__main__":
    main()
