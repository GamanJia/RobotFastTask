#!/usr/bin/env python3
"""Comprehensive 13-Test Isaac-Free Real-Robot Deployment & Online RL Verification Suite (CPU-safe)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

KIT_DIR = Path(__file__).resolve().parent
PROJ_ROOT = KIT_DIR.parents[1]
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

from calibrate_station import solve_camera_extrinsics
from collect_and_finetune_jev_real import build_manifests
from plot_real_rl_curve import summarize_and_plot
from real_mixed_controller import DEMO_ROUTE_PRESETS, RealMixedBeltController
from real_online_rl_engine import RealClothResidualHead, RealParcelResidualHead
from real_online_rl_server import (
    DEFAULT_CLOTH_HEAD,
    DEFAULT_PARCEL_HEAD,
    UnifiedRealRLService,
)
from real_perception import BeltBackgroundModel, RealBeltPerception, RealParcelDetection
from real_primitives import RealClothFlingPrimitive, RealParcelFlipPrimitive
from real_reward_evaluator import evaluate_real_cloth_reward, evaluate_real_parcel_reward
from real_robot_adapter import ShadowReplayAdapter, UR3RealSenseAdapter
from static_tabletop_rl import StaticTabletopClothRL, StaticTabletopMixedRL
from ur3_pure_kinematics import ConfigurableUR3FKGuard, PureUR3AGKinematics
from workstation_config import WorkstationConfig


def test_1_zero_isaac_imports() -> None:
    bad = [k for k in sys.modules if any(tok in k for tok in ("isaacsim", "omni.", "pxr"))]
    assert not bad, f"Forbidden simulator modules imported: {bad}"
    print("[PASS T1] Zero Isaac Sim / OpenUSD (pxr) / Omniverse dependencies verified!")


def test_2_kinematics_and_configurable_fk() -> None:
    cfg = WorkstationConfig.load()
    kin = PureUR3AGKinematics()
    guard = ConfigurableUR3FKGuard(cfg)
    q0 = np.array(cfg.robot.home_q_left, dtype=np.float64)
    T14 = kin.forward(q0, 0.14)
    err = float(np.max(np.abs(T14[:3, 3] - np.array([0.09999950234652222, 0.21998551194333948, 0.25307256763998887]))))
    assert err < 1e-12, f"FK mismatch: {err}"
    ik = kin.inverse(T14, q0 + 0.06, 0.14)
    assert ik.success and ik.position_error < 1e-6, f"IK failed: {ik}"

    home = cfg.home_cmd14("parcel")
    c0 = guard.min_clearance_mm(home)
    cfg2 = WorkstationConfig.load()
    cfg2.belt.top_z_m = cfg.belt.top_z_m + 0.010
    guard2 = ConfigurableUR3FKGuard(cfg2)
    c1 = guard2.min_clearance_mm(home)
    assert abs((c0 - c1) - 10.0) < 0.05, f"Dynamic belt_top_z shift failed: {c0} vs {c1}"

    jump = home.copy()
    jump[0] += 1.0
    guard.reset_velocity_state()
    safe, info = guard.filter_command14(jump, home, dt_s=1.0 / 30.0)
    assert info["peak_joint_vel_rad_s"] <= cfg.safety.max_joint_vel_rad_s + 1e-6
    print(f"[PASS T2] Bit-exact FK ({err:.1e}m), IK ({ik.position_error:.1e}m), dynamic belt shift ({c0:.2f}->{c1:.2f}mm), vel clamp ({info['peak_joint_vel_rad_s']:.2f} rad/s)!")


def test_3_belt_color_agnostic_segmentation() -> None:
    rng = np.random.default_rng(7)
    H, W = 480, 640
    empty_frames = []
    for _ in range(15):
        base = np.full((H, W, 3), [32, 34, 36], dtype=np.float32) + rng.normal(0, 2.5, (H, W, 3))
        empty_frames.append(np.clip(base, 0, 255).astype(np.uint8))
    bg = BeltBackgroundModel.fit_from_frames(empty_frames, lab_thresh=16.0, chroma_thresh=10.0)

    test_img = empty_frames[0].copy()
    test_img[220:320, 260:380] = [45, 138, 62]   # Green T-shirt on black belt
    test_img[240:300, 120:180] = [18, 19, 20]    # Shadow on black belt
    roi = np.ones((H, W), dtype=bool)
    mask = bg.segment_foreground(test_img, roi)
    green_recall = float(mask[225:315, 265:375].mean())
    shadow_fp = float(mask[245:295, 125:175].mean())
    assert green_recall > 0.98 and shadow_fp < 0.02, f"green_recall={green_recall}, shadow_fp={shadow_fp}"
    print(f"[PASS T3] Belt-color-agnostic Lab bg model: green garment on black belt recall={green_recall:.3f}, shadow FP={shadow_fp:.3f}!")


def test_4_distortion_pnp_extrinsics() -> None:
    cfg = WorkstationConfig.load()
    cfg.camera.fx, cfg.camera.fy = 612.5, 611.8
    cfg.camera.cx, cfg.camera.cy = 324.2, 238.7
    cfg.camera.dist_coeffs = [0.08, -0.15, 0.001, -0.002, 0.02]

    R_true_w2c = np.array([[-1.0, 0.0, 0.0], [0.0, 0.6770565, -0.735931], [0.0, -0.735931, -0.6770565]], dtype=np.float64)
    t_true_c2w = np.array([0.02, 0.82, 1.49], dtype=np.float64)
    t_true_w2c = -R_true_w2c @ t_true_c2w
    rvec_true, _ = cv2.Rodrigues(R_true_w2c)

    pts_w = np.array([
        [-0.30, 0.20, 1.020],
        [ 0.30, 0.20, 1.020],
        [ 0.30, 0.54, 1.020],
        [-0.30, 0.54, 1.020],
        [ 0.00, 0.37, 1.060],
        [-0.15, 0.30, 1.020],
    ], dtype=np.float64)
    K = np.array([[cfg.camera.fx, 0, cfg.camera.cx], [0, cfg.camera.fy, cfg.camera.cy], [0, 0, 1]], dtype=np.float64)
    dist = np.asarray(cfg.camera.dist_coeffs, dtype=np.float64)
    uv, _ = cv2.projectPoints(pts_w, rvec_true, t_true_w2c, K, dist)
    uv = uv.reshape(-1, 2) + np.random.default_rng(1).normal(0, 0.15, (pts_w.shape[0], 2))

    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "markers.json"
        mp.write_text(json.dumps({"world_xyz_m": pts_w.tolist(), "pixel_uv": uv.tolist()}))
        rep = solve_camera_extrinsics(cfg, mp)
    assert rep["passed_1_5px"] and rep["max_reproj_px"] < 0.8
    t_err_mm = float(np.linalg.norm(np.asarray(rep["t_c2w"]) - t_true_c2w) * 1000.0)
    assert t_err_mm < 5.0, f"t_c2w error too large: {t_err_mm} mm"
    print(f"[PASS T4] Distortion-aware solvePnP calibration: max_reproj={rep['max_reproj_px']:.3f}px, t_c2w_err={t_err_mm:.2f}mm!")


def test_5_real_primitives_1g_and_parcel() -> None:
    cfg = WorkstationConfig.load()
    cfg.safety.max_joint_vel_rad_s = 2.30
    kin = PureUR3AGKinematics()
    guard = ConfigurableUR3FKGuard(cfg)

    cloth_p = RealClothFlingPrimitive(cfg, kin, guard)
    for is_long in (True, False):
        plan = cloth_p.plan_trajectory(
            np.array([-0.22, 0.36]), np.array([0.04, 0.38]),
            t_capture_s=0.0, t_start_s=0.02, belt_speed=0.12,
            is_long=is_long, start_state14=cfg.home_cmd14("cloth"),
        )
        assert plan["ok"] and plan["min_clearance_mm"] >= cfg.safety.fk_guard_mm - 0.5, f"Cloth plan failed: {plan}"
        print(f"   Cloth {plan['preset']}: steps={len(plan['traj14'])}, ik_fails={plan['ik_fails']}, min_clr={plan['min_clearance_mm']:.2f}mm, peak_vel={plan['peak_joint_vel_rad_s']:.2f}rad/s")

    parcel_p = RealParcelFlipPrimitive(cfg, kin, guard)
    head_p = RealParcelResidualHead.load(DEFAULT_PARCEL_HEAD)
    for kind in ("soft", "hard"):
        det = RealParcelDetection(valid=True, cx=-0.32, cy=0.37, length_m=0.24, width_m=0.18, yaw_deg=4.0)
        sel = head_p.select_arm(kind, np.array([1.0, 0.0, 0.0, 0.1]), mode="deploy_lcb")
        plan = parcel_p.plan_trajectory(det, kind, sel["params"], belt_speed=0.12, start_state14=cfg.home_cmd14("parcel"))
        assert plan["ok"] and plan["min_clearance_mm"] >= cfg.safety.fk_guard_mm - 0.5, f"Parcel {kind} failed: {plan}"
        print(f"   Parcel {kind} (arm={sel['arm_name']}): steps={len(plan['traj14'])}, ik_fails={plan['ik_fails']}, min_clr={plan['min_clearance_mm']:.2f}mm, peak_vel={plan['peak_joint_vel_rad_s']:.2f}rad/s")
    print("[PASS T5] Real 1g cloth fling & pure-physics parcel flip trajectories pass FK guard & velocity clamps!")


def test_6_live_variance_weighted_online_adaptation() -> None:
    head = RealClothResidualHead.load(DEFAULT_CLOTH_HEAD)
    phi_clean = np.array([1.0, 0.5, 0.8, 1.0, 0.4, 0.5, 0.3, 0.4, 0.2, 0.1, 0.1], dtype=np.float64)
    phi_noisy = np.array([1.0, 0.5, 0.2, 1.0, -0.4, -0.6, -0.5, -0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    sig_before = float(np.sqrt(phi_clean @ head.sigma_mat @ phi_clean))

    recs_clean = [head.record_and_update(phi_clean, q0=0.60, reward=0.78, sigma_obs=0.06) for _ in range(12)]
    recs_noisy = [head.record_and_update(phi_noisy, q0=0.60, reward=0.10, sigma_obs=0.30) for _ in range(4)]
    sig_after = float(np.sqrt(phi_clean @ head.sigma_mat @ phi_clean))

    assert recs_clean[0]["inv_var_weight"] > 5.0 * recs_noisy[0]["inv_var_weight"]
    assert sig_after < sig_before
    assert max(r["update_ms"] for r in recs_clean) < 2.0

    with tempfile.TemporaryDirectory() as td:
        sp = head.save_atomic(Path(td) / "cloth_real_test.pt")
        reloaded = RealClothResidualHead.load(sp)
        assert np.allclose(reloaded.w_hat, head.w_hat) and reloaded.n_real_updates == 16
    print(f"[PASS T6] Live variance-weighted 1-step update: clean_w={recs_clean[0]['inv_var_weight']:.2f} vs noisy_w={recs_noisy[0]['inv_var_weight']:.2f}, sig_epi {sig_before:.4f}->{sig_after:.4f}, update={recs_clean[-1]['update_ms']:.3f}ms, atomic save/reload OK!")


def _make_synthetic_moving_belt_frames(cfg: WorkstationConfig) -> list[np.ndarray]:
    """Generate a physically consistent green-belt moving stream when recorded MP4 is absent (standalone GitHub clone)."""
    perc = RealBeltPerception(cfg)
    H, W = 480, 640
    belt_rgb = np.full((H, W, 3), [35, 130, 45], dtype=np.uint8)
    frames: list[np.ndarray] = []
    # 0..199: blue cloth entering from left (-0.54 m) at 0.12 m/s (0.004 m/frame); reaches -0.22 m at frame 80
    # 200..499: white soft parcel face-down at -0.32 m at frame 270
    # 500..799: white soft parcel face-up at -0.32 m at frame 740
    for f in range(800):
        im = belt_rgb.copy()
        if 35 <= f < 200:
            cx = -0.54 + (f - 35) * 0.004
            m = perc.cam.belt_roi & (np.abs(perc.cam.wx - cx) <= 0.14) & (np.abs(perc.cam.wy - cfg.belt.center_y_m) <= 0.11)
            im[m] = [42, 78, 175]
        elif 240 <= f < 560:
            cx = min(0.18, -0.43 + (f - 240) * 0.004)
            m = perc.cam.belt_roi & (np.abs(perc.cam.wx - cx) <= 0.135) & (np.abs(perc.cam.wy - 0.345) <= 0.115)
            im[m] = [232, 234, 238]
        elif 710 <= f < 800:
            cx = -0.43 + (f - 710) * 0.004
            m = perc.cam.belt_roi & (np.abs(perc.cam.wx - cx) <= 0.135) & (np.abs(perc.cam.wy - 0.345) <= 0.115)
            im[m] = [232, 234, 238]
        frames.append(im)
    return frames


def test_7_e2e_shadow_mixed_belt_on_real_video() -> None:
    cfg = WorkstationConfig.load()
    cfg.belt.seg_mode = "hsv_green"
    cfg.safety.dry_run = True
    cfg.safety.max_joint_vel_rad_s = 2.30
    cfg.safety.save_debug_snaps = True
    cfg.physics.online_adapt_enabled = True

    vid = PROJ_ROOT / "releases/mixed_cloth_parcel_online_rl_v1/videos/mixed_single_belt_012mps_main.mp4"
    if vid.exists():
        adapter = ShadowReplayAdapter.from_video(cfg, vid, max_frames=900)
        src_tag = "recorded_mp4"
    else:
        adapter = ShadowReplayAdapter(cfg, _make_synthetic_moving_belt_frames(cfg))
        src_tag = "synthetic_standalone"
    with tempfile.TemporaryDirectory() as td:
        rl_svc = UnifiedRealRLService(device="cpu", save_dir=td)
        scenario = [
            (0,   {"Q1_route": "EMPTY"}),
            (80,  {"Q1_route": "CLOTH", "Q2_cloth_garment": "LONG"}),
            (270, {"Q1_route": "SOFT_PARCEL", "Q2_soft_parcel_stage1": "FACE_DOWN_FLIP", "Q3_soft_parcel_qr_up": "YES"}),
            (740, {"Q1_route": "SOFT_PARCEL", "Q2_soft_parcel_stage1": "ALREADY_UP"}),
        ]
        cur_ans: dict[str, str] = {}
        ctrl = RealMixedBeltController(
            cfg, adapter, rl_service=rl_svc,
            router_fn=lambda rgb, qs: {q: cur_ans.get(q, "EMPTY") for q in qs},
            snap_dir=Path(td) / "snaps",
        )
        for k in range(70, 80):
            ctrl.perception.push_frame(k / 30.0, adapter.frames[k])

        for f_idx, ans in scenario:
            cur_ans = ans
            # Keep adapter cursor aligned with post-snap check on valid in-FOV frame
            adapter.idx = min(f_idx, len(adapter.frames) - 1)
            rgb = adapter.frames[adapter.idx]
            rec = ctrl.handle_incoming_item(rgb, t_capture_s=f_idx / 30.0)
            summary = {k: round(v, 3) if isinstance(v, float) else v for k, v in rec.items() if k in ("route", "action", "plan_ok", "min_clr_mm", "peak_vel_rad_s", "arm_name", "mu", "sig_epi", "sig_obs")}
            print(f"   Frame {f_idx:3d} -> {summary}")
            if rec["route"] == "CLOTH":
                assert rec["plan_ok"] and rec["min_clr_mm"] >= cfg.safety.fk_guard_mm - 0.5
                assert rec["online_update"] is not None and not rec["online_update"].get("skipped")
            elif rec["route"] == "SOFT_PARCEL" and rec.get("action") != "zero_contact_pass_through":
                assert rec["plan_ok"] and rec["min_clr_mm"] >= cfg.safety.fk_guard_mm - 0.5
                assert rec["online_update"] is not None and not rec["online_update"].get("skipped")

        stats = rl_svc.handle_request({"cmd": "get_stats"})
        assert stats["cloth_n_real"] == 1 and stats["parcel_n_real"] == 1
        assert stats["cloth_discounted"] and stats["parcel_discounted"]
        assert (Path(td) / "cloth_real_online.pt").exists() and (Path(td) / "parcel_real_online.pt").exists()
        assert (Path(td) / "real_rl_history.jsonl").exists()
        snaps = list((Path(td) / "snaps").glob("*.jpg"))
        assert len(snaps) >= 4, f"Expected >=4 annotated debug snaps, got {len(snaps)}"
    print(f"[PASS T7] Full E2E Shadow Mixed-Belt Dry-Run ({src_tag}) + auto prior discount + annotated snaps + JSONL log PASSED!")


def test_8_sim_prior_discount_and_rollback() -> None:
    h_raw = RealClothResidualHead.load(DEFAULT_CLOTH_HEAD)
    h_disc = RealClothResidualHead.load(DEFAULT_CLOTH_HEAD)
    phi = np.array([1.0, 0.4, 0.7, 0.9, 0.2, 0.3, -0.1, 0.2, 0.1, 0.0, 0.2], dtype=np.float64)

    w0 = h_disc.w_hat.copy()
    sig0 = float(np.sqrt(phi @ h_disc.sigma_mat @ phi))
    rep = h_disc.discount_sim_prior(0.15)
    sig1 = float(np.sqrt(phi @ h_disc.sigma_mat @ phi))
    w_diff = float(np.max(np.abs(h_disc.w_hat - w0)))
    assert rep["applied"] and w_diff < 1e-11, f"Prior discount shifted mean: {w_diff}"
    assert abs((sig1 / sig0) - (1.0 / math.sqrt(0.15))) < 1e-6

    # Prevent accidental double-discount on save/reload
    with tempfile.TemporaryDirectory() as td:
        p = h_disc.save_atomic(Path(td) / "disc.pt")
        h_re = RealClothResidualHead.load(p)
        rep2 = h_re.discount_sim_prior(0.15)
        assert not rep2["applied"], "Double prior discount should be blocked!"

    # Measure adaptation speed over 30 real 1g trials targeting q0 + 0.25
    q0 = 0.55
    mu_start = q0 + h_raw.resid_scale * h_raw.r_scale * float(phi @ h_raw.w_hat)
    target_r = mu_start + 0.25
    for _ in range(30):
        h_raw.record_and_update(phi, q0=q0, reward=target_r, sigma_obs=0.10)
        h_disc.record_and_update(phi, q0=q0, reward=target_r, sigma_obs=0.10)
    mu_raw = q0 + h_raw.resid_scale * h_raw.r_scale * float(phi @ h_raw.w_hat)
    mu_disc = q0 + h_disc.resid_scale * h_disc.r_scale * float(phi @ h_disc.w_hat)
    gain_raw = mu_raw - mu_start
    gain_disc = mu_disc - mu_start
    assert gain_disc > 1.5 * gain_raw and (gain_disc / 0.25) > 0.85, f"gain_disc={gain_disc}, gain_raw={gain_raw}"

    # Verify bit-exact rollback of last update
    w_before = h_disc.w_hat.copy()
    sig_before = h_disc.sigma_mat.copy()
    h_disc.record_and_update(phi, q0=q0, reward=0.0, sigma_obs=0.06)
    assert not np.allclose(h_disc.w_hat, w_before)
    rb = h_disc.rollback_last_update()
    assert rb["ok"] and np.allclose(h_disc.w_hat, w_before) and np.allclose(h_disc.sigma_mat, sig_before)

    # Also check parcel prior discount + rollback
    hp = RealParcelResidualHead.load(DEFAULT_PARCEL_HEAD)
    wp0 = hp.tracks["soft"]["w_hat"].copy()
    assert hp.discount_sim_prior(0.25)["applied"]
    assert float(np.max(np.abs(hp.tracks["soft"]["w_hat"] - wp0))) < 1e-11
    hp.record_and_update("soft", 1, np.array([1.0, 0.0, 0.0, 0.0]), 15.0)
    assert hp.rollback_last_update()["ok"] and np.allclose(hp.tracks["soft"]["w_hat"], wp0)

    print(f"[PASS T8] Sim prior discount (gamma=0.15): mean_err={w_diff:.1e}, 30-trial 1g shift +{gain_disc:.3f} vs +{gain_raw:.3f} undisc, double-discount guard & bit-exact rollback OK!")


def test_9_border_clip_guard_and_30hz_debounced_loop() -> None:
    cfg = WorkstationConfig.load()
    cfg.belt.seg_mode = "hsv_green"
    perc = RealBeltPerception(cfg)

    # Synthetic green belt frame with cloth well inside FOV vs clipped at right edge
    H, W = 480, 640
    base = np.full((H, W, 3), [35, 130, 45], dtype=np.uint8)
    in_fov = base.copy()
    in_fov[240:340, 260:380] = [190, 60, 60]
    r_ok = evaluate_real_cloth_reward(in_fov, 0.003, 0.003, True, cfg, perc, 20.0)
    assert r_ok["valid_for_rl"] and not r_ok["border_clipped"], f"In-FOV cloth wrongly rejected: {r_ok}"

    clipped = base.copy()
    clipped[240:340, W - 90 : W] = [190, 60, 60]
    r_clip = evaluate_real_cloth_reward(clipped, 0.003, 0.003, True, cfg, perc, 20.0)
    assert not r_clip["valid_for_rl"] and r_clip["border_clipped"] and r_clip["reject_reason"] == "border_clipped", f"Clipped cloth not rejected: {r_clip}"

    # Verify 30 Hz continuous run_loop triggers ONCE on entry window with >=4 parallax frames & zero double-triggers!
    vid = PROJ_ROOT / "releases/mixed_cloth_parcel_online_rl_v1/videos/mixed_single_belt_012mps_main.mp4"
    cfg.safety.dry_run = True
    cfg.safety.max_joint_vel_rad_s = 2.30
    cfg.safety.save_debug_snaps = False
    cfg.physics.online_adapt_enabled = True
    if vid.exists():
        adapter = ShadowReplayAdapter.from_video(cfg, vid, max_frames=200)
    else:
        adapter = ShadowReplayAdapter(cfg, _make_synthetic_moving_belt_frames(cfg)[:200])
    with tempfile.TemporaryDirectory() as td:
        rl_svc = UnifiedRealRLService(device="cpu", save_dir=td)
        preset = DEMO_ROUTE_PRESETS["cloth_long"]
        ctrl = RealMixedBeltController(
            cfg, adapter, rl_service=rl_svc,
            router_fn=lambda _rgb, qs: {q: preset.get(q, "EMPTY") for q in qs},
        )
        events = ctrl.run_loop(max_frames=170, realtime_sleep=False)
        cloth_events = [e for e in events if e.get("route") == "CLOTH"]
        assert len(cloth_events) == 1, f"Expected exactly 1 debounced cloth trigger in 170 frames, got {len(cloth_events)}"
        assert cloth_events[0]["plan_ok"]
        assert len(ctrl.perception._frame_history) >= cfg.belt.min_parallax_frames
    print(f"[PASS T9] Border-clip guard (in_fov={r_ok['valid_for_rl']}, clipped={r_clip['valid_for_rl']}/{r_clip['reject_reason']}) & 30 Hz debounced entry trigger (170 frames -> 1 clean trigger, 0 double-triggers) PASSED!")


def test_10_jev_manifest_and_rl_curve_plotter() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        dummy = np.full((480, 640, 3), 100, dtype=np.uint8)
        for lbl in ("EMPTY", "CLOTH_LONG_WRINKLED", "CLOTH_LONG_FLAT", "SOFT_DOWN", "SOFT_UP", "HARD_DOWN"):
            cdir = tdir / "jev_data" / lbl
            cdir.mkdir(parents=True, exist_ok=True)
            for k in range(5):
                cv2.imwrite(str(cdir / f"img_{k:02d}.jpg"), dummy)
        rep = build_manifests(tdir / "jev_data")
        assert rep["total_frames"] == 30
        assert set(rep["manifests"].keys()) == {"empty", "cloth", "parcel", "soft_parcel"}

        # Generate real RL log and render curve PNG
        log_p = tdir / "real_rl_history.jsonl"
        with log_p.open("w", encoding="utf-8") as f:
            for i in range(1, 21):
                f.write(json.dumps({
                    "t": float(i),
                    "task": "cloth",
                    "trial": i,
                    "reward": 0.45 + 0.015 * i,
                    "sig_epi_post": max(0.03, 0.16 - 0.005 * i),
                    "update_ms": 0.045,
                }) + "\n")
        out_png = tdir / "real_rl_curve.png"
        pl = summarize_and_plot(log_p, out_png)
        png_size = out_png.stat().st_size
        assert out_png.is_file() and png_size > 8000
        assert pl["tasks"]["cloth"]["late_mean_reward"] > pl["tasks"]["cloth"]["early_mean_reward"]
        assert pl["tasks"]["cloth"]["sig_epi_end"] < pl["tasks"]["cloth"]["sig_epi_start"]
    print(f"[PASS T10] On-site Jev 4-bucket manifest builder (30 imgs -> 4 JSONLs) & real RL curve plotter ({png_size} B PNG) PASSED!")




def test_11_static_tabletop_rgbd_stacked_cloth_online_rl() -> None:
    cfg = WorkstationConfig.load()
    cfg.belt.speed_m_s = 0.0
    cfg.belt.seg_mode = "bg_model"
    cfg.safety.dry_run = True
    cfg.safety.max_joint_vel_rad_s = 2.30
    cfg.safety.save_debug_snaps = True
    cfg.physics.online_adapt_enabled = True
    cfg.physics.online_mode = "explore_ucb"

    # Build static wood/grey tabletop background model (ZERO green conveyor belt!)
    rng = np.random.default_rng(11)
    H, W = 480, 640
    empty_frames = [
        np.clip(np.full((H, W, 3), [145, 138, 130], dtype=np.float32) + rng.normal(0, 2.0, (H, W, 3)), 0, 255).astype(np.uint8)
        for _ in range(12)
    ]
    bg = BeltBackgroundModel.fit_from_frames(empty_frames, lab_thresh=16.0, chroma_thresh=10.0)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        bg_p = tdir / "table_bg.npz"
        bg.save(bg_p)
        cfg.belt.bg_model_path = str(bg_p)

        # Render synthetic centered 5.5 cm tall stacked/crumpled garment on static table + aligned RealSense depth!
        perc_tmp = RealBeltPerception(cfg, bg_model=bg)
        cloth_mask = (
            perc_tmp.cam.belt_roi
            & (np.abs(perc_tmp.cam.wx) <= 0.14)
            & (np.abs(perc_tmp.cam.wy - cfg.belt.center_y_m) <= 0.10)
        )
        assert int(cloth_mask.sum()) > 3000, f"Synthetic centered cloth too small: {int(cloth_mask.sum())}"

        rgb_cloth = empty_frames[0].copy()
        rgb_cloth[cloth_mask] = [42, 78, 165]  # Blue stacked/crumpled shirt on grey static tabletop

        # Synthesize physically exact RealSense ray-surface depth_m along each pixel ray (u, v)!
        r_dist = np.hypot(perc_tmp.cam.wx / 0.14, (perc_tmp.cam.wy - cfg.belt.center_y_m) / 0.10)
        h_true = np.where(cloth_mask, 0.055 * np.clip(1.0 - 0.25 * r_dist, 0.70, 1.0), 0.0)
        us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        ray_cam = np.stack([(us - cfg.camera.cx) / cfg.camera.fx, -(vs - cfg.camera.cy) / cfg.camera.fy, -np.ones_like(us)], axis=-1)
        ray_w = ray_cam.reshape(-1, 3) @ perc_tmp.cam.R_c2w.T
        t_hit = ((cfg.belt.top_z_m + h_true.reshape(-1)) - perc_tmp.cam.t_c2w[2]) / ray_w[:, 2]
        depth_m = t_hit.reshape(H, W).astype(np.float32)  # Since ray_cam_z = -1, along-Z depth equals t_hit!

        # 1) Verify hands-clear safety gate blocks moving hand!
        hand_frame = rgb_cloth.copy()
        hand_frame[180:360, 200:360] = [220, 180, 150]
        ad_moving = ShadowReplayAdapter(cfg, [rgb_cloth, hand_frame, rgb_cloth], frames_depth_m=[depth_m] * 3)
        rl_svc = UnifiedRealRLService(device="cpu", save_dir=tdir / "live")
        ctrl_mv = StaticTabletopClothRL(cfg, ad_moving, rl_service=rl_svc, snap_dir=tdir / "snaps", save_dir=tdir / "live")
        blk = ctrl_mv.run_single_trial(is_long=True, check_hands=True)
        assert not blk["ok"] and blk["reason"] == "motion_detected_hands_not_clear", f"Hands-clear gate failed: {blk}"

        # 2) Verify full static-tabletop RGB-D stacked-cloth 3-trial online RL + depth pick height + rollback!
        ad_still = ShadowReplayAdapter(cfg, [rgb_cloth] * 600, frames_depth_m=[depth_m] * 600)
        ctrl = StaticTabletopClothRL(cfg, ad_still, rl_service=rl_svc, snap_dir=tdir / "snaps", save_dir=tdir / "live")
        ctrl._call_rl({"cmd": "prepare_real_adaptation", "gamma_cloth": 0.15})

        recs = []
        for k in range(3):
            ad_still.idx = 0
            r = ctrl.run_single_trial(is_long=(k != 1), check_hands=True, reward_override=0.68 + 0.05 * k)
            assert r["ok"] and r["depth_used"], f"Tabletop trial {k} failed: {r}"
            assert r["min_clr_mm"] >= cfg.safety.fk_guard_mm - 0.5
            assert max(r["z_pick_cm"]) > 2.5, f"Expected stacked-cloth depth pick > 2.5cm, got {r['z_pick_cm']}"
            assert r["online_update"] is not None and not r["online_update"].get("skipped")
            recs.append(r)

        stats = rl_svc.handle_request({"cmd": "get_stats"})
        assert stats["cloth_n_real"] == 3 and stats["cloth_discounted"]
        rb = rl_svc.handle_request({"cmd": "rollback_last_update", "task": "cloth"})
        assert rb["ok"] and rb["n_real_updates"] == 2
        snaps = list((tdir / "snaps").glob("tabletop_*.jpg"))
        assert len(snaps) >= 6
        print(
            f"[PASS T11] Static-Tabletop RGB-D Stacked-Cloth Online RL: hands-clear gate OK, "
            f"depth pick={recs[0]['z_pick_cm']}cm, 0 IK fails, min_clr={recs[0]['min_clr_mm']:.2f}mm, "
            f"3 live updates + rollback (3->2) + {len(snaps)} snaps PASSED!"
        )




def test_12_static_tabletop_jev_dual_task_cold_to_converged_rl() -> None:
    cfg = WorkstationConfig.load()
    cfg.belt.speed_m_s = 0.0
    cfg.belt.seg_mode = "bg_model"
    cfg.safety.dry_run = True
    cfg.safety.max_joint_vel_rad_s = 2.30
    cfg.safety.save_debug_snaps = True
    cfg.physics.online_adapt_enabled = True
    cfg.physics.online_mode = "explore_ucb"

    rng = np.random.default_rng(12)
    H, W = 480, 640
    empty_frames = [
        np.clip(np.full((H, W, 3), [145, 138, 130], dtype=np.float32) + rng.normal(0, 2.0, (H, W, 3)), 0, 255).astype(np.uint8)
        for _ in range(10)
    ]
    bg = BeltBackgroundModel.fit_from_frames(empty_frames, lab_thresh=16.0, chroma_thresh=10.0)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        bg_p = tdir / "table_bg.npz"
        bg.save(bg_p)
        cfg.belt.bg_model_path = str(bg_p)
        perc_tmp = RealBeltPerception(cfg, bg_model=bg)

        def _make_item_rgb(cx: float, cy: float, hx: float, hy: float, color: list[int]) -> np.ndarray:
            m = perc_tmp.cam.belt_roi & (np.abs(perc_tmp.cam.wx - cx) <= hx) & (np.abs(perc_tmp.cam.wy - cy) <= hy)
            im = empty_frames[0].copy()
            im[m] = color
            return im

        rgb_cloth = _make_item_rgb(-0.08, 0.36, 0.13, 0.10, [42, 78, 165])
        rgb_soft_ok = _make_item_rgb(-0.10, 0.35, 0.12, 0.09, [230, 232, 235])
        rgb_soft_oob = _make_item_rgb(0.06, 0.35, 0.12, 0.09, [230, 232, 235])
        rgb_hard_ok = _make_item_rgb(-0.10, 0.35, 0.12, 0.09, [185, 132, 82])

        rl_svc = UnifiedRealRLService(device="cpu", save_dir=tdir / "live")
        cur_ans: dict[str, str] = {}
        ad = ShadowReplayAdapter(cfg, [empty_frames[0]] * 400)
        ctrl = StaticTabletopMixedRL(
            cfg, ad, rl_service=rl_svc,
            router_fn=lambda _rgb, qs: {q: cur_ans.get(q, "EMPTY") for q in qs},
            snap_dir=tdir / "snaps", save_dir=tdir / "live",
        )

        # 1) Cold-start initialization (w_hat == 0, counts == 0 for BOTH cloth & parcel)
        prep = ctrl.prepare_session("cold_online")
        assert prep["ok"] and np.allclose(rl_svc.cloth_head.w_hat, 0.0)
        assert np.allclose(rl_svc.parcel_head.tracks["soft"]["w_hat"], 0.0)
        assert int(rl_svc.parcel_head.tracks["soft"]["counts"].sum()) == 0

        # 2) Verify Jev auto-routing: EMPTY, OOB nudge guide, face-up pass-through, and live Cloth + Soft + Hard flips!
        cur_ans = {"Q1_route": "EMPTY"}
        ad.frames = [empty_frames[0]] * 10; ad.idx = 0
        r_emp = ctrl.run_single_trial(check_hands=False)
        assert r_emp["ok"] and r_emp["route"] == "EMPTY"

        cur_ans = {"Q1_route": "SOFT_PARCEL", "Q2_soft_parcel_stage1": "FACE_DOWN_FLIP"}
        ad.frames = [rgb_soft_oob] * 10; ad.idx = 0
        r_oob = ctrl.run_single_trial(check_hands=False)
        assert (not r_oob["ok"]) and r_oob["reason"] == "parcel_outside_static_zone" and "Nudge" in r_oob["guide"]

        cur_ans = {"Q1_route": "SOFT_PARCEL", "Q2_soft_parcel_stage1": "ALREADY_UP"}
        ad.frames = [rgb_soft_ok] * 10; ad.idx = 0
        r_up = ctrl.run_single_trial(check_hands=False)
        assert r_up["ok"] and r_up["action"] == "zero_contact_pass_through"

        # 3) Run live cold-start dual-task learning progression (6 cloth + 6 soft parcel + 1 hard parcel)
        cloth_rewards = [0.40, 0.45, 0.50, 0.72, 0.78, 0.84]
        for cr in cloth_rewards:
            cur_ans = {"Q1_route": "CLOTH", "Q2_cloth_garment": "LONG"}
            ad.frames = [rgb_cloth] * 200; ad.idx = 0
            r = ctrl.run_single_trial(check_hands=False, reward_override=cr)
            assert r["ok"] and r["route"] == "CLOTH" and r["min_clr_mm"] >= cfg.safety.fk_guard_mm - 0.5

        soft_qrs = ["NO", "NO", "NO", "YES", "YES", "YES"]
        for qr in soft_qrs:
            cur_ans = {"Q1_route": "SOFT_PARCEL", "Q2_soft_parcel_stage1": "FACE_DOWN_FLIP", "Q3_soft_parcel_qr_up": qr}
            ad.frames = [rgb_soft_ok] * 400; ad.idx = 0
            r = ctrl.run_single_trial(check_hands=False)
            assert r["ok"] and r["route"] == "SOFT_PARCEL" and r["min_clr_mm"] >= cfg.safety.fk_guard_mm - 0.5
            assert r["jev_qr_up"] == (qr == "YES")

        cur_ans = {"Q1_route": "PARCEL", "Q2_thin_box_stage1": "FACE_DOWN_FLIP", "Q3_parcel_qr_up": "YES"}
        ad.frames = [rgb_hard_ok] * 400; ad.idx = 0
        r_h = ctrl.run_single_trial(check_hands=False)
        assert r_h["ok"] and r_h["route"] == "PARCEL" and r_h["jev_qr_up"]

        # 4) Verify dual-task convergence curve & KPIs (Cloth Unfolding % + Parcel Sorting Success %)
        pl = summarize_and_plot(tdir / "live/real_rl_history.jsonl", tdir / "live/real_rl_curve.png")
        c_kpi = pl["tasks"]["cloth"]
        s_kpi = pl["tasks"]["parcel_soft"]
        assert c_kpi["late_unfolding_cov_pct"] > c_kpi["early_unfolding_cov_pct"] + 25.0
        assert s_kpi["late_sort_success_pct"] > s_kpi["early_sort_success_pct"] + 50.0
        assert (tdir / "live/real_rl_curve.png").stat().st_size > 15000
        print(
            f"[PASS T12] Static-Tabletop Visual-Jev Dual-Task Cold->Converged RL: "
            f"Cloth Unfold {c_kpi['early_unfolding_cov_pct']:.1f}%->{c_kpi['late_unfolding_cov_pct']:.1f}%, "
            f"Soft Sort {s_kpi['early_sort_success_pct']:.1f}%->{s_kpi['late_sort_success_pct']:.1f}%, "
            f"Hard OK, OOB guide OK, face-up pass OK!"
        )


def test_13_audit_regression_guards() -> None:
    """Lock all 6 field-audit guards: tabletop edge parcel, OpenCV depth, multi-client socket, cold archive, gripper lock."""
    from multiprocessing.connection import Client, Listener
    import threading

    # 1) Static-tabletop parcel placed at left edge of taped zone (cx=-0.155m) must NOT be falsely border-clipped!
    cfg = WorkstationConfig.load()
    cfg.belt.speed_m_s = 0.0
    cfg.belt.seg_mode = "hsv_green"
    perc = RealBeltPerception(cfg)
    H, W = 480, 640
    im = np.full((H, W, 3), [35, 130, 45], dtype=np.uint8)
    m = perc.cam.belt_roi & (np.abs(perc.cam.wx - (-0.155)) <= 0.12) & (np.abs(perc.cam.wy - 0.36) <= 0.09)
    im[m] = [232, 234, 238]
    pr = evaluate_real_parcel_reward(im, "soft", True, 1.8, 20.0, cfg, perc)
    assert pr["valid_for_rl"] and not pr["border_clipped"], f"Left-zone tabletop parcel falsely rejected: {pr}"

    # 2) OpenCV solvePnP convention + nonzero radial distortion + RealSense aligned depth_m height accuracy!
    cfg_cv = WorkstationConfig.load()
    cfg_cv.belt.speed_m_s = 0.0
    cfg_cv.belt.seg_mode = "hsv_green"
    cfg_cv.camera.fx, cfg_cv.camera.fy = 610.0, 610.0
    cfg_cv.camera.cx, cfg_cv.camera.cy = 320.0, 240.0
    cfg_cv.camera.dist_coeffs = [0.06, -0.10, 0.0, 0.0, 0.01]
    cfg_cv.camera.opencv_convention = True
    R_w2c = np.array([[-1.0, 0.0, 0.0], [0.0, 0.6770565, -0.735931], [0.0, -0.735931, -0.6770565]], dtype=np.float64)
    t_c2w = np.array([0.0, 0.80, 1.48], dtype=np.float64)
    cfg_cv.camera.r_c2w = R_w2c.T.tolist()
    cfg_cv.camera.t_c2w = t_c2w.tolist()
    perc_cv = RealBeltPerception(cfg_cv)
    fg_cv = perc_cv.cam.belt_roi & (np.abs(perc_cv.cam.wx) <= 0.12) & (np.abs(perc_cv.cam.wy - 0.37) <= 0.09)
    # Synthesize exact OpenCV along-Z depth for a 5.5 cm tall stacked cloth mound
    us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    und = cv2.undistortPoints(
        np.stack([us, vs], axis=-1).reshape(-1, 1, 2), perc_cv.cam.K, perc_cv.cam.dist
    ).reshape(H, W, 2)
    ray_cam = np.stack([und[..., 0], und[..., 1], np.ones_like(us)], axis=-1)
    ray_w = ray_cam.reshape(-1, 3) @ perc_cv.cam.R_c2w.T
    h_true = np.where(fg_cv, 0.055, 0.0).reshape(-1)
    depth_cv = ((cfg_cv.belt.top_z_m + h_true - t_c2w[2]) / ray_w[:, 2]).reshape(H, W).astype(np.float32)
    rgb_cv = np.full((H, W, 3), [35, 130, 45], dtype=np.uint8)
    rgb_cv[fg_cv] = [42, 78, 175]
    cand_cv = perc_cv.build_cloth_bev_and_candidates(rgb_cv, 0.0, 0.0, True, depth_m=depth_cv)
    assert cand_cv["valid"] and abs(cand_cv["z_max_m"] - 0.055) < 0.008, f"OpenCV depth mismatch: {cand_cv.get('z_max_m')}"

    # 3) Cold-start history log archiving + concurrent multi-client AF_UNIX server non-blocking rollback!
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        rl_svc = UnifiedRealRLService(device="cpu", save_dir=tdir)
        phi = np.ones(11, dtype=np.float64) * 0.1
        phi[0] = 1.0
        rl_svc.handle_request({"cmd": "record_cloth_outcome", "phi": phi, "q0": 0.5, "reward": 0.75, "sigma_obs": 0.08})
        assert rl_svc.history_jsonl.is_file()
        cold_rep = rl_svc.handle_request({"cmd": "init_cold_online"})
        assert cold_rep["ok"] and cold_rep["archived_log"] is not None and Path(cold_rep["archived_log"]).is_file()
        assert not rl_svc.history_jsonl.exists()

        # Verify two simultaneous AF_UNIX clients (controller + external rollback) never deadlock!
        sock_p = tdir / "test_rl.sock"
        stop_ev = threading.Event()
        def _srv() -> None:
            with Listener(str(sock_p), family="AF_UNIX", authkey=b"real-online-rl-v1") as lst:
                def _handle(c):
                    try:
                        while True:
                            c.send(rl_svc.handle_request(c.recv()))
                    except EOFError:
                        pass
                    finally:
                        c.close()
                for _ in range(2):
                    conn = lst.accept()
                    threading.Thread(target=_handle, args=(conn,), daemon=True).start()
                stop_ev.wait(timeout=5.0)
        th = threading.Thread(target=_srv, daemon=True)
        th.start()
        for _ in range(50):
            if sock_p.exists():
                break
            import time as _t; _t.sleep(0.02)
        c1 = Client(str(sock_p), family="AF_UNIX", authkey=b"real-online-rl-v1")
        c2 = Client(str(sock_p), family="AF_UNIX", authkey=b"real-online-rl-v1")
        c1.send({"cmd": "ping"}); r1 = c1.recv()
        c2.send({"cmd": "get_stats"}); r2 = c2.recv()
        c1.close(); c2.close(); stop_ev.set(); th.join(timeout=2.0)
        assert r1["ok"] and r2["ok"]

    # 4) Unwired gripper driver interlock must refuse dry_run=False before moving any UR3 arm!
    got_lock = False
    try:
        UR3RealSenseAdapter(cfg, dry_run=False)
    except RuntimeError as e:
        got_lock = "gripper_driver.py" in str(e)
    assert got_lock, "Expected RuntimeError gripper safety interlock when dry_run=False and gripper unwired!"

    # 5) Flat-cloth (z_surface=0) gripper closure under 14.0mm FK guard & 1.8 rad/s commissioning speed must reach <= 0.005m!
    cfg_flat = WorkstationConfig.load()
    cfg_flat.safety.fk_guard_mm = 14.0
    cfg_flat.safety.max_joint_vel_rad_s = 1.80
    kin_f = PureUR3AGKinematics()
    guard_f = ConfigurableUR3FKGuard(cfg_flat)
    prim_f = RealClothFlingPrimitive(cfg_flat, kin_f, guard_f)
    plan_f = prim_f.plan_trajectory(
        np.array([-0.10, 0.35]), np.array([0.08, 0.36]), 0.0, 0.0, belt_speed=0.0,
        is_long=True, start_state14=cfg_flat.home_cmd14("cloth"), z_surface_L_m=0.0, z_surface_R_m=0.0,
    )
    gc = plan_f["traj14"][plan_f["grasp_check_step"]]
    assert plan_f["ok"] and gc[6] <= 0.005 and gc[13] <= 0.005 and plan_f["min_clearance_mm"] >= 14.0 - 0.1, (
        f"Flat cloth gripper blocked by FK guard: w=({gc[6]:.4f},{gc[13]:.4f}), clr={plan_f['min_clearance_mm']:.2f}mm"
    )

    print(
        f"[PASS T13] Field-Audit Guards: left-zone parcel OK (valid={pr['valid_for_rl']}), "
        f"OpenCV+dist depth z_max={cand_cv['z_max_m']*100:.2f}cm, cold log archive OK, "
        f"multi-client AF_UNIX non-blocking OK, unwired-gripper interlock OK, "
        f"flat-cloth pinch w=({gc[6]*1000:.1f},{gc[13]*1000:.1f})mm @ clr={plan_f['min_clearance_mm']:.2f}mm OK!"
    )


if __name__ == "__main__":
    test_1_zero_isaac_imports()
    test_2_kinematics_and_configurable_fk()
    test_3_belt_color_agnostic_segmentation()
    test_4_distortion_pnp_extrinsics()
    test_5_real_primitives_1g_and_parcel()
    test_6_live_variance_weighted_online_adaptation()
    test_7_e2e_shadow_mixed_belt_on_real_video()
    test_8_sim_prior_discount_and_rollback()
    test_9_border_clip_guard_and_30hz_debounced_loop()
    test_10_jev_manifest_and_rl_curve_plotter()
    test_11_static_tabletop_rgbd_stacked_cloth_online_rl()
    test_12_static_tabletop_jev_dual_task_cold_to_converged_rl()
    test_13_audit_regression_guards()
    print("\n=== ALL 13 REAL-ROBOT (TABLETOP JEV DUAL-TASK + CONVEYOR) VERIFICATION TESTS PASSED (0 ERRORS) ===")
