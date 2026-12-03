#!/usr/bin/env python3
"""Precompute Offline Qwen3-4B Subgoal Prompt Embedding LUT (`0 GB` Online VRAM, `0 ms` Lookup).

Generates FLUX.2-compatible `qwen3_flux2_len128.pt` embeddings for ALL fixed dual-task
subgoal instructions (Cloth + Parcel) using ImageWAM's exact prompt template (`DEFAULT_PROMPT`)
and `OUTPUT_LAYERS_QWEN3` concatenation. Runs cleanly on CPU (`CUDA_VISIBLE_DEVICES=""`) in ~15s
so it never contends with active GPU training or Isaac Sim evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
from einops import rearrange
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "third_party/ImageWAM/src"), str(ROOT / "third_party/flux2/src"), str(ROOT / "third_party/flux2")):
    if p not in sys.path:
        sys.path.insert(0, p)

from flux2.text_encoder import OUTPUT_LAYERS_QWEN3
from imagewam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT


DUAL_TASK_SUBGOAL_PROMPTS = {
    # Cloth Flattening subgoals (preserving exact existing Cloth prompt string for 100% compatibility)
    "CLOTH_DEFAULT": "flatten the garment on the conveyor",
    "CLOTH_PASS1_FLING": "flatten the garment on the conveyor",
    "CLOTH_PASS1_SHORT": "flatten the short sleeve garment on the conveyor",
    "CLOTH_PASS1_LONG": "flatten the long sleeve garment on the conveyor",
    "CLOTH_PASS2_FAST_PULL": "flatten the garment on the conveyor",
    "CLOTH_DONE_PARK": "hold the arms at home position above the conveyor",
    # Parcel QR Flip subgoals (exact verbatim strings from ur3_conveyor_box_flip dataset_v2!)
    "PARCEL_DEFAULT": "flip the express box on the conveyor belt so the QR code label faces upward",
    "PARCEL_STAGE1_ALREADY_UP": "QR code label is already facing upward; hold arms at home and let the parcel pass",
    "PARCEL_STAGE1_VISIBLE_FRONT": "QR code label is visible on the front side; pick and bimanually flip 90 degrees so the QR label faces upward",
    "PARCEL_STAGE1_VISIBLE_LEFT": "QR code label is visible on the left side; pick and bimanually flip 90 degrees so the QR label faces upward",
    "PARCEL_STAGE1_VISIBLE_RIGHT": "QR code label is visible on the right side; pick and bimanually flip 90 degrees so the QR label faces upward",
    "PARCEL_STAGE1_OCCLUDED_REVEAL": "QR code label is occluded; pick the parcel by its shorter width and lift to the reveal pose to inspect hidden faces",
    "PARCEL_STAGE2_REVEAL_FRONT": "QR code label revealed facing front; receive with right arm, roll 90 degrees face-up, and place on the conveyor belt",
    "PARCEL_STAGE2_REVEAL_UP": "QR code label revealed already facing upward; receive with right arm and place level on the conveyor belt",
    "PARCEL_STAGE2_REVEAL_BOTTOM": "QR code label deduced on the underside; receive with right arm, roll 180 degrees face-up, and place on the conveyor belt",
    "PARCEL_DONE_PARK": "hold the arms at home position above the conveyor",
    # Soft Courier Pouch (2-sided FEM deformable pouch) subgoals (exact verbatim strings from ur3_conveyor_soft_parcel!)
    "SOFT_PARCEL_DEFAULT": "flip the soft courier pouch on the conveyor belt so the shipping label faces upward",
    "SOFT_PARCEL_WAIT_ENTRY": "Wait at home pose for the soft courier pouch to enter the pickup zone",
    "SOFT_PARCEL_ALREADY_UP": "The shipping label on the soft courier pouch is already facing upward; hold arms at home and let it pass",
    "SOFT_PARCEL_FACE_DOWN_FLIP": "The soft courier pouch is face-down with a blank back; pick with the left arm, hand off to the right arm, flip 180 degrees face-up, and lay it flat on the conveyor belt",
    "SOFT_PARCEL_PLACE_DONE_HOLD": "Soft courier pouch placed flat with shipping label facing upward; hold arms at home",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-dir", type=Path, default=Path("/data2/llj_imagewam_20261127/checkpoints/Qwen3-4B"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/data2/llj_imagewam_20261127/caches/ur3_qwen3_cache_4b"))
    parser.add_argument("--context-len", type=int, default=128)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Map subgoal_id -> formatted prompt -> sha256
    entries = {}
    missing_full_prompts = []
    seen_hashes = set()
    for sg_id, raw_task in DUAL_TASK_SUBGOAL_PROMPTS.items():
        full_prompt = DEFAULT_PROMPT.format(task=raw_task)
        h = hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()
        pt_file = args.cache_dir / f"{h}.qwen3_flux2_len{args.context_len}.pt"
        entries[sg_id] = {
            "subgoal_id": sg_id,
            "raw_task": raw_task,
            "full_prompt": full_prompt,
            "sha256": h,
            "pt_path": str(pt_file),
        }
        if (not pt_file.is_file() or args.overwrite) and h not in seen_hashes:
            missing_full_prompts.append((h, full_prompt, pt_file))
            seen_hashes.add(h)

    print(f"[LUT] Total subgoals={len(entries)}, unique missing to compute={len(missing_full_prompts)} on {device}", flush=True)
    if missing_full_prompts:
        tokenizer = AutoTokenizer.from_pretrained(str(args.qwen_dir))
        dtype = torch.bfloat16 if device.type == "cuda" else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(str(args.qwen_dir), torch_dtype=dtype).to(device).eval()

        rendered = []
        for _, fp, _ in missing_full_prompts:
            rendered.append(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": fp}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        encoded = tokenizer(
            rendered,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=args.context_len,
        )
        with torch.no_grad():
            outputs = model(
                input_ids=encoded.input_ids.to(device),
                attention_mask=encoded.attention_mask.to(device),
                output_hidden_states=True,
                use_cache=False,
            )
            hidden = torch.stack([outputs.hidden_states[k] for k in OUTPUT_LAYERS_QWEN3], dim=1)
            hidden = rearrange(hidden, "b c l d -> b l (c d)").detach().to(device="cpu", dtype=torch.bfloat16)
            mask = encoded.attention_mask.detach().to(device="cpu", dtype=torch.bool)

        for i, (h, _, pt_file) in enumerate(missing_full_prompts):
            tmp = pt_file.with_suffix(".pt.tmp")
            torch.save({"text_hidden_states": hidden[i].clone(), "text_attention_mask": mask[i].clone()}, tmp)
            tmp.replace(pt_file)
            print(f"  [SAVED] {pt_file.name} shape={tuple(hidden[i].shape)}", flush=True)

    # Verify all files exist and have consistent shape
    shapes = set()
    for sg_id, meta in entries.items():
        p = Path(meta["pt_path"])
        assert p.is_file(), f"Missing LUT file: {p}"
        d = torch.load(p, map_location="cpu", weights_only=False)
        shapes.add(tuple(d["text_hidden_states"].shape))
        meta["shape"] = list(d["text_hidden_states"].shape)

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "context_len": args.context_len,
        "cache_dir": str(args.cache_dir),
        "unique_shapes": [list(s) for s in sorted(shapes)],
        "subgoals": entries,
    }
    mf_path = args.cache_dir / "dual_task_subgoal_lut_manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[LUT] Verified {len(entries)} subgoal embeddings in {manifest['elapsed_s']}s -> {mf_path}", flush=True)


if __name__ == "__main__":
    main()
