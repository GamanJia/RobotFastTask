#!/usr/bin/env python3
"""Standalone Lightweight Real-Robot Online RL Policy Server (< 0.6 GB VRAM, Zero ImageWAM-4B).

Serves both Cloth (Frozen DINOv2-Small + Frozen DensePairQNet Backbone + 1.03 KB Residual Head)
and Parcel (7.3 KB 6-Arm Contextual Residual Head) over a single local AF_UNIX socket, with live
sim-to-real prior discounting, < 0.1 ms 1-step updates, rollback, atomic checkpoints & JSONL logging.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing.connection import Listener
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModel

PROJ_ROOT = Path(__file__).resolve().parents[2]
CLOTH_SRC = PROJ_ROOT / "src/rl/cloth_v9"
if str(CLOTH_SRC) not in sys.path:
    sys.path.insert(0, str(CLOTH_SRC))

from v9_dense_pair import DensePairQNet  # noqa: E402
from real_online_rl_engine import RealClothResidualHead, RealParcelResidualHead  # noqa: E402


DEFAULT_WARMSTART = PROJ_ROOT / "models/rl/cloth_v9/learning_curve/v9_dense_pair_warmstart.pt"
DEFAULT_DINOV2 = PROJ_ROOT / "models/pretrained_base/dinov2-small"
DEFAULT_CLOTH_HEAD = PROJ_ROOT / "runs/unified_bayes_exp/bayes_heads/ub_inv_core10_ls30.pt"
DEFAULT_PARCEL_HEAD = PROJ_ROOT / "models/rl/parcel_v3/parcel_v3_champion.pt"


class UnifiedRealRLService:
    """In-process or RPC-served lightweight real-robot RL service (0 ImageWAM-4B dependency)."""

    def __init__(
        self,
        *,
        warmstart_ckpt: str | Path = DEFAULT_WARMSTART,
        dinov2_dir: str | Path = DEFAULT_DINOV2,
        cloth_head_ckpt: str | Path = DEFAULT_CLOTH_HEAD,
        parcel_head_ckpt: str | Path = DEFAULT_PARCEL_HEAD,
        device: str = "auto",
        save_dir: str | Path | None = None,
    ):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.lock = threading.Lock()
        self.save_dir = Path(save_dir) if save_dir is not None else Path(__file__).resolve().parent / "live_heads"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.history_jsonl = self.save_dir / "real_rl_history.jsonl"

        # 1) Frozen DINOv2-Small visual encoder (85 MB)
        self.dino = AutoModel.from_pretrained(str(dinov2_dir), local_files_only=True).to(self.device).eval()
        for p in self.dino.parameters():
            p.requires_grad_(False)
        self.dino_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.dino_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        # 2) Frozen Offline-Pretrained DensePairQNet Backbone (10.5 MB)
        ck = torch.load(str(warmstart_ckpt), map_location="cpu", weights_only=False)
        sd = ck["model_state"] if "model_state" in ck else ck
        self.backbone = DensePairQNet().to(self.device).eval()
        self.backbone.load_state_dict(sd, strict=False)
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        # 3) Unified 1-Step Analytical Residual Heads (Cloth 1.03 KB + Parcel 7.3 KB)
        self.cloth_head = RealClothResidualHead.load(cloth_head_ckpt)
        self.parcel_head = RealParcelResidualHead.load(parcel_head_ckpt)
        self.mode = "deploy_lcb"
        self.cloth_lat_ms: list[float] = []

    def _append_jsonl(self, rec: dict[str, Any]) -> None:
        with self.history_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def prepare_real_adaptation(self, gamma_cloth: float = 0.15, gamma_parcel: float = 0.25) -> dict[str, Any]:
        with self.lock:
            rc = self.cloth_head.discount_sim_prior(gamma_cloth)
            rp = self.parcel_head.discount_sim_prior(gamma_parcel)
            if rc.get("applied"):
                self.cloth_head.save_atomic(self.save_dir / "cloth_real_online.pt")
            if rp.get("applied"):
                self.parcel_head.save_atomic(self.save_dir / "parcel_real_online.pt")
            return {"ok": True, "cloth": rc, "parcel": rp}

    def select_cloth_pair(
        self,
        bev: np.ndarray,
        dino_rgb: np.ndarray,
        pL_norm: np.ndarray,
        pR_norm: np.ndarray,
        pair_geom: np.ndarray,
        *,
        mode: str | None = None,
        beta_epi: float = 0.10,
        beta_obs: float = 0.15,
        beta_exp: float = 0.80,
    ) -> dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            m = mode or self.mode
            with torch.inference_mode():
                t_img = torch.from_numpy(np.asarray(dino_rgb, dtype=np.uint8)).to(self.device, dtype=torch.float32)
                t_img = (t_img.permute(2, 0, 1).unsqueeze(0) / 255.0 - self.dino_mean) / self.dino_std
                d_out = self.dino(pixel_values=t_img).last_hidden_state[:, 1:, :]
                dino_tok = d_out.transpose(1, 2).reshape(1, -1, 16, 16)

                bev_t = torch.from_numpy(np.asarray(bev, dtype=np.float32)).to(self.device).unsqueeze(0)
                pL_t = torch.from_numpy(np.asarray(pL_norm, dtype=np.float32)).to(self.device).unsqueeze(0)
                pR_t = torch.from_numpy(np.asarray(pR_norm, dtype=np.float32)).to(self.device).unsqueeze(0)
                pg_t = torch.from_numpy(np.asarray(pair_geom, dtype=np.float32)).to(self.device).unsqueeze(0)

                fmap, aux = self.backbone.encode(bev_t, dino_tok)
                out = self.backbone.score_pairs(fmap, aux, pL_t, pR_t, pg_t, fg_mask_bev=bev_t[:, 3])
                qt_raw = out["q_teacher"][0].float().cpu().numpy()
                qt_m = qt_raw.mean(axis=-1) if qt_raw.ndim == 2 else qt_raw
                qt_s = qt_raw.std(axis=-1) if qt_raw.ndim == 2 else np.zeros_like(qt_m)
                ok_l = out["grasp_ok_logit"][0].float().cpu().numpy()
                p_ok = 1.0 / (1.0 + np.exp(-np.clip(ok_l, -20.0, 20.0)))
                pf_np = out["pair_feat"][0].float().cpu().numpy()

            res = self.cloth_head.score_candidates(
                pf_np, qt_m, qt_s, p_ok, ok_l,
                mode=m, beta_epi=beta_epi, beta_obs=beta_obs, beta_exp=beta_exp,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            self.cloth_lat_ms.append(wall_ms)
            res["wall_ms"] = float(wall_ms)
            return res

    def select_parcel_arm(
        self,
        kind: str,
        phi4: np.ndarray,
        *,
        mode: str | None = None,
        lcb_beta: float = 0.80,
    ) -> dict[str, Any]:
        with self.lock:
            m = mode or self.mode
            return self.parcel_head.select_arm(kind, phi4, mode=m, lcb_beta=lcb_beta)

    def record_cloth_outcome(
        self,
        phi: np.ndarray,
        q0: float,
        reward: float,
        sigma_obs: float,
        *,
        auto_save: bool = True,
        auto_discount_gamma: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if auto_discount_gamma is not None and not self.cloth_head.sim_prior_discounted:
                self.cloth_head.discount_sim_prior(float(auto_discount_gamma))
            rec = self.cloth_head.record_and_update(phi, q0, reward, sigma_obs, variance_weighted=True)
            if meta:
                rec = {**rec, **meta}
            self._append_jsonl(rec)
            if auto_save:
                self.cloth_head.save_atomic(self.save_dir / "cloth_real_online.pt")
            return rec

    def record_parcel_outcome(
        self,
        kind: str,
        arm_idx: int,
        phi4: np.ndarray,
        reward: float,
        *,
        auto_save: bool = True,
        auto_discount_gamma: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if auto_discount_gamma is not None and not self.parcel_head.sim_prior_discounted:
                self.parcel_head.discount_sim_prior(float(auto_discount_gamma))
            rec = self.parcel_head.record_and_update(kind, arm_idx, phi4, reward)
            if meta:
                rec = {**rec, **meta}
            self._append_jsonl(rec)
            if auto_save:
                self.parcel_head.save_atomic(self.save_dir / "parcel_real_online.pt")
            return rec

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = str(req.get("cmd", ""))
        if cmd == "ping":
            return {"ok": True, "device": str(self.device), "mode": self.mode}
        if cmd == "set_mode":
            self.mode = str(req["mode"])
            return {"ok": True, "mode": self.mode}
        if cmd == "prepare_real_adaptation":
            return self.prepare_real_adaptation(
                gamma_cloth=float(req.get("gamma_cloth", 0.15)),
                gamma_parcel=float(req.get("gamma_parcel", 0.25)),
            )
        if cmd == "rollback_last_update":
            task = str(req.get("task", "cloth"))
            with self.lock:
                if task == "cloth":
                    r = self.cloth_head.rollback_last_update()
                    if r.get("ok"):
                        self.cloth_head.save_atomic(self.save_dir / "cloth_real_online.pt")
                    return r
                r = self.parcel_head.rollback_last_update()
                if r.get("ok"):
                    self.parcel_head.save_atomic(self.save_dir / "parcel_real_online.pt")
                return r
        if cmd == "init_cold_online":
            with self.lock:
                # Archive previous session's JSONL log so `plot` shows a clean curve for the new cold demo!
                archived_log = None
                if self.history_jsonl.is_file() and self.history_jsonl.stat().st_size > 0:
                    ts_tag = time.strftime("%Y%m%d_%H%M%S")
                    arch = self.save_dir / f"real_rl_history_{ts_tag}.jsonl"
                    self.history_jsonl.replace(arch)
                    archived_log = str(arch)
                rc = self.cloth_head.init_cold_online(
                    lam_bias=float(req.get("lam_bias", 0.25)),
                    lam_slope=float(req.get("lam_slope", 30.0)),
                )
                rp = self.parcel_head.init_cold_online(lam_prior=float(req.get("lam_prior", 1.0)))
                self.cloth_head.save_atomic(self.save_dir / "cloth_real_online.pt")
                self.parcel_head.save_atomic(self.save_dir / "parcel_real_online.pt")
                return {"ok": True, "cloth": rc, "parcel": rp, "archived_log": archived_log}
        if cmd == "reset_to_sim_prior":
            with self.lock:
                return {
                    "ok": True,
                    "cloth": self.cloth_head.reset_to_sim_prior(),
                    "parcel": self.parcel_head.reset_to_sim_prior(),
                }
        if cmd == "select_cloth_pair":
            return self.select_cloth_pair(
                req["bev"], req["dino_rgb"], req["pL_norm"], req["pR_norm"], req["pair_geom"],
                mode=req.get("mode"),
                beta_epi=float(req.get("beta_epi", 0.10)),
                beta_obs=float(req.get("beta_obs", 0.15)),
                beta_exp=float(req.get("beta_exp", 0.80)),
            )
        if cmd == "select_parcel_arm":
            return self.select_parcel_arm(
                req["kind"], req["phi4"], mode=req.get("mode"), lcb_beta=float(req.get("lcb_beta", 0.80))
            )
        if cmd == "record_cloth_outcome":
            return self.record_cloth_outcome(
                req["phi"], float(req["q0"]), float(req["reward"]), float(req["sigma_obs"]),
                auto_discount_gamma=req.get("auto_discount_gamma"),
                meta=req.get("meta"),
            )
        if cmd == "record_parcel_outcome":
            return self.record_parcel_outcome(
                req["kind"], int(req["arm_idx"]), req["phi4"], float(req["reward"]),
                auto_discount_gamma=req.get("auto_discount_gamma"),
                meta=req.get("meta"),
            )
        if cmd == "get_stats":
            return {
                "ok": True,
                "mode": self.mode,
                "cloth_n_online": self.cloth_head.n_online,
                "cloth_n_real": self.cloth_head.n_real_updates,
                "cloth_discounted": self.cloth_head.sim_prior_discounted,
                "parcel_n_real": self.parcel_head.n_real_updates,
                "parcel_discounted": self.parcel_head.sim_prior_discounted,
                "cloth_lat_ms_med": float(np.median(self.cloth_lat_ms)) if self.cloth_lat_ms else 0.0,
                "history_jsonl": str(self.history_jsonl),
            }
        return {"error": f"Unknown cmd: {cmd}"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Real-Robot Online RL Policy Server")
    ap.add_argument("--socket", type=str, default="/tmp/real_online_rl.sock")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--cloth-head", type=str, default=str(DEFAULT_CLOTH_HEAD))
    ap.add_argument("--parcel-head", type=str, default=str(DEFAULT_PARCEL_HEAD))
    ap.add_argument("--save-dir", type=str, default=None)
    args = ap.parse_args()

    sock = Path(args.socket)
    if sock.exists():
        sock.unlink()
    svc = UnifiedRealRLService(
        cloth_head_ckpt=args.cloth_head,
        parcel_head_ckpt=args.parcel_head,
        device=args.device,
        save_dir=args.save_dir,
    )
    print(f"[REAL_RL_SERVER] Ready on {sock} (device={svc.device})", flush=True)
    def _serve_client(conn: Any) -> None:
        try:
            while True:
                req = conn.recv()
                conn.send(svc.handle_request(req))
        except (EOFError, BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()

    with Listener(str(sock), family="AF_UNIX", authkey=b"real-online-rl-v1") as listener:
        while True:
            conn = listener.accept()
            threading.Thread(target=_serve_client, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    main()
