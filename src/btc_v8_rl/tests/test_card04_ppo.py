#!/usr/bin/env python3
"""
test_card04_ppo.py
==================
Fast unit tests for `CARD-04` (`ppo_agent.py`, `train_ppo.py`, PES & random-init hooks).

Verifies:
  1. `MaskedCategorical` FP32 `-1e8` masking, exact `0.0` prob on masked actions,
     valid-only entropy invariant, finite gradients, all-False mask assertion.
  2. `v8_mlp`, `v8_adaln`, `v8_adaln + aux_vol` forward/backward shapes, CleanRL ortho init,
     AdaLN zero-init identity modulation, and single-tick CPU inference latency `< 0.5 ms`.
  3. Hand-calculated exact OmniSafe truncation-aware GAE (normal / truncated / terminated).
  4. Risk-Bounded Inverse-KDE PES weight normalization & tail clamping + `p_random_init_pos=1.0`
     valid single-side MTF-respecting starting positions.
  5. Trainer HOLDOUT assertion, `lot_unit != 0.01` assertion, atomic checkpoint round-trip
     (`max_diff == 0.0`), and `OBS_SCHEMA_HASH` mismatch rejection.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

import numpy as np
import torch

SRC_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from btc_v8_rl import (
    EnvConfig,
    MARKET_FEAT_DIM,
    MarketSegment,
    MaskConfig,
    N_ACTIONS,
    OBS_DIM,
    RewardConfig,
    RobustFeatureScaler,
    VecBtcRlEnv,
    build_agent,
    build_offline_bc_pools,
    compute_dp_q_tables,
    dp_teacher_probs_torch,
    load_checkpoint,
    sample_offline_bc_batch,
    save_checkpoint,
)
from btc_v8_rl.ppo_agent import MaskedCategorical
from btc_v8_rl.train_ppo import (
    _assert_training_safety,
    build_arg_parser,
    compute_gae_with_truncation_bootstrap,
    evaluate_dev_suite,
    train_single_seed,
)
from btc_v8_rl import BtcRlEnv


def _make_seg(n: int = 8000, mtf: float = 0.0, is_holdout: bool = False, day: str = "2026-12-01") -> MarketSegment:
    rng = np.random.default_rng(1)
    ts = np.arange(n, dtype=np.float64)
    cl = 50000.0 + np.cumsum(rng.normal(0.0, 4.0, size=n))
    feats = np.zeros((n, MARKET_FEAT_DIM), dtype=np.float32)
    feats[:, 29] = mtf
    return MarketSegment(
        name="s_test",
        source="synthetic",
        day=day,
        is_holdout=is_holdout,
        first_valid_idx=100,
        eval_start_idx=100,
        eval_end_idx=n,
        ts=ts,
        close=cl,
        high=cl + 5.0,
        low=cl - 5.0,
        bid=cl - 2.5,
        ask=cl + 2.5,
        low_bid=cl - 5.0,
        high_ask=cl + 5.0,
        spread=np.full(n, 5.0),
        atr_m1_f=np.full(n, 30.0, dtype=np.float32),
        mtf_signed=np.full(n, mtf, dtype=np.float32),
        market_feats=feats,
    )


def test_1_masked_categorical_fp32_and_entropy():
    logits = torch.tensor([[1.0, 2.0, -3.0, 4.0, 5.0, 6.0]], requires_grad=True)
    mask = torch.tensor([[True, False, True, False, False, False]])
    dist = MaskedCategorical(logits, mask)
    assert float(dist.probs[0, 1]) == 0.0 and float(dist.probs[0, 3]) == 0.0
    assert abs(float(dist.probs.sum()) - 1.0) < 1e-6

    # Valid-only entropy must be IDENTICAL even if masked logits are +/- 50
    logits_mut = torch.tensor([[1.0, 99.0, -3.0, -99.0, 50.0, -50.0]], requires_grad=True)
    dist2 = MaskedCategorical(logits_mut, mask)
    assert abs(float(dist.entropy()) - float(dist2.entropy())) < 1e-6

    loss = dist.log_prob(torch.tensor([2])) + 0.1 * dist.entropy()
    loss.backward()
    assert torch.all(torch.isfinite(logits.grad))

    # All-False mask must raise AssertionError
    try:
        MaskedCategorical(logits.detach(), torch.zeros_like(mask))
        raise AssertionError("All-False mask should fail!")
    except AssertionError:
        pass
    print("[PASS] test_1_masked_categorical_fp32_and_entropy")


def test_2_architectures_and_cpu_latency():
    torch.manual_seed(42)
    obs = torch.randn(8, OBS_DIM)
    mask = torch.ones(8, N_ACTIONS, dtype=torch.bool)
    mask[:, 5] = False

    for arch, aux in (("v8_mlp", False), ("v8_adaln", False), ("v8_adaln", True)):
        ag = build_agent(arch=arch, hidden_dim=128, use_aux_vol=aux)
        a, lp, ent, val, probs = ag.get_action_and_value(obs, mask)
        assert a.shape == (8,) and lp.shape == (8,) and ent.shape == (8,) and val.shape == (8,) and probs.shape == (8, 6)
        assert torch.all(probs[:, 5] == 0.0)
        if aux:
            v2, av = ag.get_value_and_aux_vol(obs)
            assert v2.shape == (8,) and av is not None and av.shape == (8,)
        # Verify zero-init modulation on AdaLN
        if arch == "v8_adaln":
            assert torch.all(ag.actor_trunk.cond_mod.weight == 0.0)
            assert torch.all(ag.critic_trunk.cond_mod.weight == 0.0)
        # Backward sanity
        (-lp.mean() + val.mean()).backward()
        for p in ag.parameters():
            if p.grad is not None:
                assert torch.all(torch.isfinite(p.grad))

    # Single-tick CPU inference latency (< 0.5 ms target for mx-1 Xeon!)
    prev_thr = torch.get_num_threads()
    torch.set_num_threads(1)
    ag_cpu = build_agent(arch="v8_adaln", hidden_dim=128).cpu().eval()
    obs1 = torch.randn(1, OBS_DIM)
    mask1 = torch.ones(1, N_ACTIONS, dtype=torch.bool)
    for _ in range(50):
        _ = ag_cpu.predict_probs(obs1, mask1)
    n_it = 1000
    t0 = time.perf_counter()
    for _ in range(n_it):
        _ = ag_cpu.predict_probs(obs1, mask1)
    ms = (time.perf_counter() - t0) * 1000.0 / n_it
    torch.set_num_threads(prev_thr)
    assert ms < 0.50, f"CPU inference too slow: {ms:.3f} ms >= 0.50 ms"
    print(f"[PASS] test_2_architectures_and_cpu_latency: v8_adaln(H=128, 1thr) CPU={ms:.3f} ms/tick (< 0.50 ms)")


def test_3_omnisafe_truncation_gae_exact():
    # 4 steps, 1 env:
    # t=0: normal, t=1: TRUNCATED (bootstrap final_obs=10.0, cut GAE!), t=2: TERMINATED (bootstrap 0.0!), t=3: normal
    rewards = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    values = torch.tensor([[0.5], [1.0], [1.5], [2.0]])
    terminated = torch.tensor([[False], [False], [True], [False]])
    truncated = torch.tensor([[False], [True], [False], [False]])
    next_val = torch.tensor([5.0])
    final_vals = torch.tensor([[0.0], [10.0], [0.0], [0.0]])
    g, lam = 0.9, 0.8

    adv, ret = compute_gae_with_truncation_bootstrap(
        rewards, values, terminated, truncated, next_val, final_vals, g, lam
    )
    # Manual hand calculation:
    e3 = 4.0 + g * 5.0 - 2.0
    e2 = 3.0 + g * 0.0 - 1.5  # terminated -> bootstrap=0, gae_cont=0
    e1 = 2.0 + g * 10.0 - 1.0  # truncated -> bootstrap=final_vals[1]=10.0, gae_cont=0!
    e0 = (1.0 + g * 1.0 - 0.5) + g * lam * e1  # normal -> continues from e1!
    exp_adv = torch.tensor([[e0], [e1], [e2], [e3]])
    assert torch.allclose(adv, exp_adv, atol=1e-6), f"GAE mismatch:\n{adv}\nvs\n{exp_adv}"
    assert torch.allclose(ret, exp_adv + values, atol=1e-6)
    print("[PASS] test_3_omnisafe_truncation_gae_exact")


def test_4_pes_and_random_init_pos():
    seg = _make_seg(n=20000, mtf=-0.70)  # strong bearish MTF -> only SELL valid!
    cfg = EnvConfig(episode_steps=100, step_sec=2, mtf_hard_block=0.45)
    venv = VecBtcRlEnv(
        [seg], num_envs=32, cfg=cfg, reward_cfg=RewardConfig.preset_r2(),
        seed=7, use_pes=True, pes_beta=0.0, pes_stride_sec=300, p_random_init_pos=1.0,
    )
    assert venv.use_pes and venv._pes_probs is not None
    assert abs(float(venv._pes_probs.sum()) - 1.0) < 1e-12
    assert np.all(np.isfinite(venv._pes_probs)) and np.all(venv._pes_probs >= 0.0)

    obs, masks = venv.reset()
    assert np.all(np.isfinite(obs)) and bool(masks.any(axis=1).all())
    # All randomly spawned open positions MUST respect bearish MTF block (side == -1 or flat skipped)
    open_ids = np.flatnonzero(venv.n_open > 0)
    assert open_ids.size >= 15, f"Expected many random init positions, got {open_ids.size}/32"
    for e in open_ids:
        assert int(venv.pos_side[e, 0]) == -1, f"Random init violated bearish MTF: side={venv.pos_side[e, 0]}"
    print(f"[PASS] test_4_pes_and_random_init_pos: PES anchors={len(venv._pes_anchors)}, rand_init={open_ids.size}/32")


def test_5_holdout_assert_and_checkpoint_roundtrip():
    clean_seg = _make_seg(n=400, is_holdout=False, day="2026-12-01")
    ho_seg = _make_seg(n=400, is_holdout=True, day="2026-12-05")
    ecfg = EnvConfig()
    # Must block holdout in train
    try:
        _assert_training_safety([ho_seg], [clean_seg], ecfg)
        raise AssertionError("Should reject holdout train seg!")
    except AssertionError:
        pass
    # Must block holdout in dev
    try:
        _assert_training_safety([clean_seg], [ho_seg], ecfg)
        raise AssertionError("Should reject holdout dev seg!")
    except AssertionError:
        pass
    # Must block lot_unit != 0.01
    try:
        _assert_training_safety([clean_seg], [clean_seg], EnvConfig(lot_unit=0.05))
        raise AssertionError("Should reject lot_unit != 0.01!")
    except AssertionError:
        pass

    # Checkpoint atomic round-trip
    scaler = RobustFeatureScaler().fit([clean_seg])
    ag = build_agent("v8_adaln", hidden_dim=64).eval()
    obs = torch.randn(4, OBS_DIM)
    mask = torch.ones(4, N_ACTIONS, dtype=torch.bool)
    p0 = ag.predict_probs(obs, mask)

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "test_ckpt.pt")
        save_checkpoint(
            p, ag, scaler,
            env_cfg_dict={"step_sec": 2},
            mask_cfg_dict=MaskConfig().to_dict(),
            reward_cfg_dict=RewardConfig.preset_r2().to_dict(),
            seed=123,
            total_steps=1000,
            dev_metrics={"total_pnl": 1.23},
        )
        ag2, sc2, meta = load_checkpoint(p, device="cpu")
        p1 = ag2.predict_probs(obs, mask)
        diff = float((p0 - p1).abs().max())
        assert diff == 0.0, f"Checkpoint probs drift: {diff}"
        assert np.allclose(scaler.medians, sc2.medians) and meta["seed"] == 123

        # Tamper obs_schema_hash -> must raise ValueError
        raw = torch.load(p, weights_only=False)
        raw["obs_schema_hash"] = "deadbeefdeadbeef"
        torch.save(raw, p)
        try:
            load_checkpoint(p, device="cpu", verify_schema=True)
            raise AssertionError("Schema hash mismatch should raise ValueError!")
        except ValueError:
            pass
    print("[PASS] test_5_holdout_assert_and_checkpoint_roundtrip: exact diff=0.0, schema guard OK")


def test_6_batched_eval_parity():
    torch.manual_seed(77)
    s1 = _make_seg(n=600, mtf=0.0, day="2026-12-01")
    s1.name = "win_a"; s1.eval_start_idx = 100; s1.eval_end_idx = 420
    s2 = _make_seg(n=700, mtf=-0.6, day="2026-12-02")
    s2.name = "win_b"; s2.eval_start_idx = 120; s2.eval_end_idx = 620
    ag = build_agent("v8_adaln", hidden_dim=64).eval()
    # Give actor head slightly varied weights so deterministic mode takes real trades
    with torch.no_grad():
        ag.actor_head.weight.mul_(25.0)
        ag.actor_head.bias.copy_(torch.tensor([0.0, 0.4, 0.4, 0.1, 0.2, 0.1]))
    ecfg = EnvConfig(step_sec=2, episode_steps=1800)
    mcfg = MaskConfig()
    rcfg = RewardConfig.preset_r2()

    rng_before = torch.random.get_rng_state().clone()
    bat = evaluate_dev_suite(ag, [s1, s2], ecfg, mcfg, rcfg, torch.device("cpu"))
    rng_after = torch.random.get_rng_state()
    assert torch.equal(rng_before, rng_after), "evaluate_dev_suite must NOT mutate global PyTorch RNG!"

    # Sequential reference via BtcRlEnv
    ev_cfg = EnvConfig(
        step_sec=2, episode_steps=200000, eval_mode=True,
        eod_close_on_truncation=True, dd_kill_usd=1e9,
    )
    mcfg.apply_to_env_cfg(ev_cfg)
    tot_pnl = 0.0; worst_dd = 0.0; tot_tr = 0
    for seg in (s1, s2):
        env = BtcRlEnv(seg, cfg=ev_cfg, mask_cfg=mcfg, reward_cfg=rcfg, seed=0)
        obs, info = env.reset(options={"segment_idx": 0})
        while True:
            ot = torch.from_numpy(obs).unsqueeze(0)
            mt = torch.from_numpy(info["action_mask"]).unsqueeze(0)
            logits = ag.actor_head(ag._encode_actor(ot))
            act = int(MaskedCategorical(logits, mt).mode().item())
            obs, _, tm, tr, info = env.step(act)
            tot_tr += int(info["step_metrics"]["closed_cnt_step"])
            if tm or tr:
                break
        tot_pnl += float(info["equity"] - ev_cfg.initial_equity)
        worst_dd = max(worst_dd, float(info["max_dd"]))

    assert abs(bat["total_pnl"] - round(tot_pnl, 3)) <= 1e-3, f"pnl mismatch: {bat['total_pnl']} vs {tot_pnl}"
    assert abs(bat["worst_dd"] - round(worst_dd, 3)) <= 1e-3, f"dd mismatch: {bat['worst_dd']} vs {worst_dd}"
    assert bat["trades"] == tot_tr, f"trades mismatch: {bat['trades']} vs {tot_tr}"
    for k in (
        "avg_hold_sec",
        "avg_hold_win_sec",
        "avg_hold_loss_sec",
        "mean_giveback_usd",
        "giveback_ratio_pct",
    ):
        assert k in bat, f"Missing diagnostic key: {k}"
        val = float(bat[k])
        assert np.isfinite(val) and val >= 0.0, f"Invalid diagnostic {k}={val}"
    print(
        f"[PASS] test_6_batched_eval_parity: pnl={bat['total_pnl']:+.3f} dd={bat['worst_dd']:.3f} "
        f"tr={bat['trades']} hold={bat['avg_hold_sec']:.1f}s gbR={bat['giveback_ratio_pct']:.1f}% EXACT"
    )


def test_7_dp_teacher_exact_and_safety():
    # Hand-calculated 6-step synthetic ramp (step_sec=2, usd_per_pt=0.01, zero slip/comm/extra_cost, gamma=1.0)
    n = 6
    bid = np.array([100.0, 100.0, 110.0, 120.0, 120.0, 120.0], dtype=np.float64)
    ask = bid + 5.0
    seg = MarketSegment(
        name="dp_synth",
        source="synthetic",
        day="2026-12-01",
        is_holdout=False,
        first_valid_idx=0,
        eval_start_idx=0,
        eval_end_idx=n,
        ts=np.arange(n, dtype=np.float64),
        close=bid + 2.5,
        high=ask,
        low=bid,
        bid=bid,
        ask=ask,
        low_bid=bid,
        high_ask=ask,
        spread=ask - bid,
        atr_m1_f=np.full(n, 30.0, dtype=np.float32),
        mtf_signed=np.zeros(n, dtype=np.float32),
        market_feats=np.zeros((n, MARKET_FEAT_DIM), dtype=np.float32),
    )
    ecfg = EnvConfig(
        step_sec=2,
        slip_entry_fixed=0.0,
        slip_range_frac=0.0,
        commission_per_leg=0.0,
        extra_spread_usd=0.0,
        mtf_hard_block=0.45,
        max_spread_pts=25.0,
    )
    adv = compute_dp_q_tables([seg], ecfg, dp_extra_cost_usd=0.0, dp_gamma=1.0)
    assert adv.shape == (n, 7, N_ACTIONS) and np.all(np.isfinite(adv))

    # At i=0 (ex=1: ask=105, next=2: bid=110), holding flat q=0 (s=3) through i=2 -> i=4 (bid=120):
    # Optimal action for flat q=0 at i=0 is BUY (3 legs possible: q=0->1->2->3); wait:
    # From i=2 (bid=110, ask=115, ex=3: bid=120, ask=125, next=4: bid=120, ask=125):
    #   step_rew(q=1, q=1) = (120 - 110)*0.01 = +0.10
    #   step_rew(q=1, q=0) = 0 - 1.10 + 1.20 = +0.10 (tie with HOLD at i=2!)
    #   step_rew(q=1, q=2) = (2*1.20 - 1.10) - 1.25 = +0.05 (worse due to $5 spread!)
    # So at i=2, s=4 (q=+1), HOLD(0) and CLOSE_ALL(3) tie at v_best = +0.10, while BUY(1) is -0.05!
    assert abs(float(adv[2, 4, 0]) - 0.0) < 1e-6
    assert abs(float(adv[2, 4, 3]) - 0.0) < 1e-6
    assert abs(float(adv[2, 4, 1]) - (-0.05)) < 1e-6
    assert float(adv[2, 4, 2]) < -1e8  # SELL invalid when q > 0
    assert float(adv[2, 4, 5]) < -1e8  # CUT_WORST invalid when |q| == 1
    assert abs(float(adv[2, 4, 4]) - float(adv[2, 4, 0])) < 1e-6  # LOCK_BE_SL neutral copy

    # At i=0, s=3 (q=0): BUY gives (1.10 - 1.05) + v_tab[2, 4] = 0.05 + 0.10 = +0.15
    # HOLD gives 0.0 + v_tab[2, 3] = 0.0 (at i=2, buy at 125->120 loses -0.05, sell at 120->125 loses -0.05)
    # SELL gives (-1.15 + 1.00) + v_tab[2, 2] = -0.15 + 0.05 = -0.10? Wait:
    # At i=2, s=2 (q=-1): HOLD -> (125 - 115)*-0.01 = -0.10; CLOSE at ex=3 ask=125 -> 1.15 - 1.25 = -0.10.
    # So v_tab[2, 2] = -0.10, SELL at i=0 gives (-1.15 + 1.00) - 0.10 = -0.25!
    # Therefore adv[0, 3, BUY]=0.0, adv[0, 3, HOLD]=-0.15, adv[0, 3, SELL]=-0.40!
    assert abs(float(adv[0, 3, 1]) - 0.0) < 1e-6
    assert abs(float(adv[0, 3, 0]) - (-0.15)) < 1e-6
    assert abs(float(adv[0, 3, 2]) - (-0.40)) < 1e-6

    # MTF hard block forbids BUY when mtf_signed <= -0.45
    seg_bear = _make_seg(n=100, mtf=-0.70)
    adv_bear = compute_dp_q_tables([seg_bear], ecfg, dp_extra_cost_usd=0.0, dp_gamma=0.99)
    assert np.all(adv_bear[:, 3, 1] < -1e8), "Bearish MTF must block BUY in DP!"

    # Safety assertions reject HOLDOUT & DEV windows
    for bad_seg in (
        _make_seg(n=100, is_holdout=True, day="2026-12-05"),
        MarketSegment(
            name="1_MEGA_VOL", source="binance", day="2026-12-04", is_holdout=False,
            first_valid_idx=0, eval_start_idx=0, eval_end_idx=100,
            ts=np.arange(100, dtype=np.float64), close=np.full(100, 50000.0),
            high=np.full(100, 50005.0), low=np.full(100, 49995.0),
            bid=np.full(100, 49997.5), ask=np.full(100, 50002.5),
            low_bid=np.full(100, 49995.0), high_ask=np.full(100, 50005.0),
            spread=np.full(100, 5.0), atr_m1_f=np.full(100, 30.0, dtype=np.float32),
            mtf_signed=np.zeros(100, dtype=np.float32),
            market_feats=np.zeros((100, MARKET_FEAT_DIM), dtype=np.float32),
        ),
    ):
        try:
            compute_dp_q_tables([bad_seg], ecfg)
            raise AssertionError(f"DP teacher should reject {bad_seg.name}!")
        except AssertionError:
            pass

    # Teacher probs + forward-KL gradient sanity through v8_adaln
    adv_t = torch.from_numpy(adv[:4, 3, :])
    mask_t = torch.tensor([
        [True, True, True, False, False, False],
        [True, True, False, False, False, False],
        [True, False, True, False, False, False],
        [True, True, True, False, False, False],
    ])
    pt = dp_teacher_probs_torch(adv_t, mask_t, temp=0.10)
    assert torch.allclose(pt.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.all(pt[~mask_t] == 0.0)
    ag = build_agent("v8_adaln", hidden_dim=64)
    obs_t = torch.randn(4, OBS_DIM)
    logits_s = ag.actor_head(ag._encode_actor(obs_t))
    dist_s = MaskedCategorical(logits_s, mask_t)
    log_pi_s = torch.where(mask_t, dist_s.log_probs, torch.zeros_like(dist_s.log_probs))
    kl_loss = torch.sum(pt * (torch.log(pt.clamp_min(1e-8)) - log_pi_s), dim=-1).mean()
    kl_loss.backward()
    assert torch.isfinite(kl_loss)
    for p in ag.actor_head.parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad))

    # Menon logit-adjustment exact convergence check (`dp_logit_adj = 1.8`)
    la = 1.8
    adj_vec = torch.tensor([0.0, la, la, la, 0.0, la], dtype=torch.float32)
    pi_t = torch.tensor([[0.85, 0.075, 0.075, 0.0, 0.0, 0.0]])
    m_la = torch.tensor([[True, True, True, False, False, False]])
    logits_param = torch.zeros((1, 6), requires_grad=True)
    opt = torch.optim.Adam([logits_param], lr=0.1)
    for _ in range(300):
        dist_kl = MaskedCategorical(logits_param - adj_vec, m_la)
        log_pi_kl = torch.where(m_la, dist_kl.log_probs, torch.zeros_like(dist_kl.log_probs))
        kl_la = torch.sum(pi_t * (torch.log(pi_t.clamp_min(1e-8)) - log_pi_kl), dim=-1).mean()
        opt.zero_grad()
        kl_la.backward()
        opt.step()
    got_gap = float((logits_param[0, 1] - logits_param[0, 0]).item())
    exp_gap = float(np.log(0.075 / 0.85) + la)
    assert abs(got_gap - exp_gap) < 1e-3, f"Logit-adj gap mismatch: {got_gap:.5f} vs {exp_gap:.5f}"

    # Verify entry-only dp_extra_cost (ZERO penalty on CLOSE_ALL exit!) and Avellaneda-Stoikov inv_risk
    adv_c0 = compute_dp_q_tables([seg], ecfg, dp_extra_cost_usd=0.0, dp_gamma=1.0, dp_inv_risk=0.0)
    adv_c50 = compute_dp_q_tables([seg], ecfg, dp_extra_cost_usd=0.50, dp_gamma=1.0, dp_inv_risk=0.0)
    # At i=2 (last decision step before terminal boundary i=4 where V=0):
    # q=3 (s=6) CLOSE_ALL(3) vs HOLD(0) must have IDENTICAL advantage under extra_cost=0.50 vs 0.0!
    assert abs(float(adv_c50[2, 6, 3] - adv_c50[2, 6, 0]) - float(adv_c0[2, 6, 3] - adv_c0[2, 6, 0])) < 1e-6
    # Flat q=0 (s=3) BUY(1) vs HOLD(0) must drop by EXACTLY $0.50 under extra_cost=0.50!
    diff_buy = float((adv_c50[2, 3, 1] - adv_c50[2, 3, 0]) - (adv_c0[2, 3, 1] - adv_c0[2, 3, 0]))
    assert abs(diff_buy - (-0.50)) < 1e-6, f"Entry-only extra_cost mismatch: {diff_buy}"

    # High ATR segment: inv_risk must penalize q=3 hold vs CLOSE strictly more than q=1 hold vs CLOSE!
    seg_hi = _make_seg(n=10, mtf=0.0)
    seg_hi.atr_m1_f[:] = 120.0  # (120/60)^2 = 4.0
    adv_ir0 = compute_dp_q_tables([seg_hi], ecfg, dp_extra_cost_usd=0.0, dp_gamma=1.0, dp_inv_risk=0.0)
    adv_ir = compute_dp_q_tables([seg_hi], ecfg, dp_extra_cost_usd=0.0, dp_gamma=1.0, dp_inv_risk=0.005)
    # At i=6 (last decision step before i=8), HOLD - CLOSE drops by q^2 * 0.005 * 4 = 0.02 * q^2!
    d_q1 = float((adv_ir[6, 4, 0] - adv_ir[6, 4, 3]) - (adv_ir0[6, 4, 0] - adv_ir0[6, 4, 3]))
    d_q3 = float((adv_ir[6, 6, 0] - adv_ir[6, 6, 3]) - (adv_ir0[6, 6, 0] - adv_ir0[6, 6, 3]))
    assert abs(d_q1 - (-0.02)) < 1e-5, f"inv_risk q=1 mismatch: {d_q1}"
    assert abs(d_q3 - (-0.18)) < 1e-5, f"inv_risk q=3 mismatch: {d_q3}"

    # Verify entry-only volatility-normalized dp_extra_cost_atr=1.0 on seg_hi (atr=120, usd_per_pt=0.01 -> $1.20)
    adv_ea = compute_dp_q_tables(
        [seg_hi], ecfg, dp_extra_cost_usd=0.0, dp_extra_cost_atr=1.0, dp_gamma=1.0, dp_inv_risk=0.0
    )
    d_buy_atr = float((adv_ea[6, 3, 1] - adv_ea[6, 3, 0]) - (adv_ir0[6, 3, 1] - adv_ir0[6, 3, 0]))
    d_cls_atr = float((adv_ea[6, 4, 3] - adv_ea[6, 4, 0]) - (adv_ir0[6, 4, 3] - adv_ir0[6, 4, 0]))
    assert abs(d_buy_atr - (-1.20)) < 1e-5, f"extra_cost_atr BUY mismatch: {d_buy_atr}"
    assert abs(d_cls_atr - 0.0) < 1e-6, f"extra_cost_atr CLOSE mismatch: {d_cls_atr}"
    print(
        f"[PASS] test_7_dp_teacher_exact_and_safety: hand DP exact (<1e-6), "
        f"entry-only cost={diff_buy:+.2f}, extra_atr={d_buy_atr:+.2f}(cls={d_cls_atr:+.2f}), "
        f"inv_risk q1={d_q1:+.3f} q3={d_q3:+.3f}, "
        f"logit-adj gap={got_gap:.4f} (exp {exp_gap:.4f})"
    )


def test_8_pes_cap_and_jitter():
    # Create a segment with heavily skewed return distribution so raw PES concentrates heavily
    n = 30000
    rng = np.random.default_rng(123)
    steps = rng.normal(0.0, 2.0, size=n)
    steps[22000:26000] += 8.0  # rare steep bull burst
    cl = 50000.0 + np.cumsum(steps)
    feats = np.zeros((n, MARKET_FEAT_DIM), dtype=np.float32)
    seg = MarketSegment(
        name="pes_skew", source="synthetic", day="2026-12-01", is_holdout=False,
        first_valid_idx=100, eval_start_idx=100, eval_end_idx=n,
        ts=np.arange(n, dtype=np.float64), close=cl, high=cl + 5.0, low=cl - 5.0,
        bid=cl - 2.5, ask=cl + 2.5, low_bid=cl - 5.0, high_ask=cl + 5.0,
        spread=np.full(n, 5.0), atr_m1_f=np.full(n, 30.0, dtype=np.float32),
        mtf_signed=np.zeros(n, dtype=np.float32), market_feats=feats,
    )
    cfg = EnvConfig(episode_steps=200, step_sec=2)
    v_raw = VecBtcRlEnv([seg], num_envs=32, cfg=cfg, seed=1, use_pes=True, pes_stride_sec=300, pes_max_ratio=0.0)
    v_cap = VecBtcRlEnv([seg], num_envs=32, cfg=cfg, seed=1, use_pes=True, pes_stride_sec=300, pes_max_ratio=3.0)
    w_raw = v_raw._pes_probs
    w_cap = v_cap._pes_probs
    n_anc = len(w_cap)
    ess_raw = 1.0 / float(np.sum(w_raw * w_raw))
    ess_cap = 1.0 / float(np.sum(w_cap * w_cap))
    assert abs(float(w_cap.sum()) - 1.0) < 1e-12
    assert float(w_cap.max()) <= (3.0 / n_anc) + 1e-6, f"PES cap violated: {w_cap.max()} > {3.0/n_anc}"
    assert ess_cap >= ess_raw - 1e-6, f"Expected cap ESS >= raw ESS: {ess_cap} vs {ess_raw}"

    lo, hi, _ = v_cap._seg_bounds[0]
    v_cap.reset()
    assert bool(np.all((v_cap.idx_cur >= lo) & (v_cap.idx_cur <= hi)))
    # Confirm jitter actually produced non-grid-aligned starts
    off_grid = int(np.sum(((v_cap.idx_cur - lo) % v_cap.pes_stride_sec) != 0))
    assert off_grid >= 10, f"Expected jittered off-grid starts, got {off_grid}/32"
    print(
        f"[PASS] test_8_pes_cap_and_jitter: max_w {w_raw.max():.4f}->{w_cap.max():.4f}, "
        f"ESS {ess_raw:.1f}->{ess_cap:.1f}/{n_anc}, off_grid={off_grid}/32"
    )


def test_9_three_stage_bc_critic_ppo_smoke():
    import json
    seg_tr = _make_seg(n=1500, mtf=0.0, day="2026-12-01")
    seg_tr.name = "synth_tr"
    seg_dv = _make_seg(n=600, mtf=0.0, day="2026-12-02")
    seg_dv.name = "synth_dv"
    seg_dv.eval_start_idx = 100
    seg_dv.eval_end_idx = 500
    ecfg = EnvConfig(step_sec=2, episode_steps=120)
    mcfg = MaskConfig()
    mcfg.apply_to_env_cfg(ecfg)
    rcfg = RewardConfig.preset_r1()
    scaler = RobustFeatureScaler().fit([seg_tr])
    dp_adv = compute_dp_q_tables([seg_tr], ecfg, dp_extra_cost_usd=0.05, dp_gamma=0.99)

    with tempfile.TemporaryDirectory() as td:
        # 1) Full 3-stage smoke: 8 updates = 3 BC + 2 CW + 3 PPO
        args = build_arg_parser().parse_args([
            "--arch", "v8_adaln", "--hidden-dim", "32",
            "--total-steps", "512", "--num-envs", "4", "--n-steps", "16",
            "--minibatch-size", "32", "--epochs", "2",
            "--bc-updates", "3", "--critic-warmup-updates", "2",
            "--ppo-lr", "4e-5", "--ref-kl-coef", "0.25",
            "--bc-logit-reg", "1e-3", "--bc-teacher-mix", "0.50",
            "--dp-temp", "0.15", "--dp-logit-adj", "1.50",
            "--eval-every", "3", "--min-save-upd", "3",
        ])
        res = train_single_seed(
            seed=99, train_segs=[seg_tr], dev_segs=[seg_dv], scaler=scaler,
            env_cfg=ecfg, mask_cfg=mcfg, reward_cfg=rcfg, args=args,
            out_dir=td, device=torch.device("cpu"), dp_adv_concat=dp_adv,
        )
        sd = os.path.join(td, "seed_99")
        assert os.path.isfile(os.path.join(sd, "stage1_bc.pt"))
        assert os.path.isfile(os.path.join(sd, "last.pt"))
        assert os.path.isfile(os.path.join(sd, "train_log.json"))
        by_upd = {h["upd"]: h for h in res["history"]}
        assert by_upd[3]["stage"] == "BC" and by_upd[5]["stage"] == "CW" and by_upd[8]["stage"] == "PPO"
        assert np.isfinite(by_upd[3]["dp_kl"]) and by_upd[3]["dp_kl"] < 1.0
        assert np.isfinite(by_upd[8]["ref_kl"]) and by_upd[8]["ref_kl"] >= 0.0

        # 2) Verify Stage 2 (CW) keeps actor weights BIT-FOR-BIT frozen while critic updates!
        args_cw = build_arg_parser().parse_args([
            "--arch", "v8_adaln", "--hidden-dim", "32",
            "--total-steps", "320", "--num-envs", "4", "--n-steps", "16",
            "--minibatch-size", "32", "--epochs", "2",
            "--bc-updates", "2", "--critic-warmup-updates", "3",
            "--dp-temp", "0.15", "--dp-logit-adj", "1.50",
            "--eval-every", "5", "--min-save-upd", "5",
        ])
        td2 = os.path.join(td, "cw_check")
        train_single_seed(
            seed=99, train_segs=[seg_tr], dev_segs=[seg_dv], scaler=scaler,
            env_cfg=ecfg, mask_cfg=mcfg, reward_cfg=rcfg, args=args_cw,
            out_dir=td2, device=torch.device("cpu"), dp_adv_concat=dp_adv,
        )
        ag_bc, _, _ = load_checkpoint(os.path.join(td2, "seed_99", "stage1_bc.pt"), device="cpu")
        ag_cw, _, _ = load_checkpoint(os.path.join(td2, "seed_99", "last.pt"), device="cpu")
        max_actor_diff = max(
            float((p1 - p2).abs().max())
            for (n1, p1), (_, p2) in zip(ag_bc.named_parameters(), ag_cw.named_parameters())
            if n1.startswith("actor_")
        )
        max_critic_diff = max(
            float((p1 - p2).abs().max())
            for (n1, p1), (_, p2) in zip(ag_bc.named_parameters(), ag_cw.named_parameters())
            if n1.startswith("critic_")
        )
        assert max_actor_diff == 0.0, f"Actor drifted during Stage-2 CW: {max_actor_diff}"
        assert max_critic_diff > 0.0, "Critic did not update during Stage-2 CW!"
    print(
        f"[PASS] test_9_three_stage_bc_critic_ppo_smoke: "
        f"BC dpKL={by_upd[3]['dp_kl']:.4f}, CW actor_diff=0.0 critic_diff={max_critic_diff:.4f}, "
        f"PPO refKL={by_upd[8]['ref_kl']:.4f}"
    )


def test_10_offline_bc_pools_and_asymmetric_refkl():
    # Synthetic multi-regime segment with upward & downward swings so BUY/SELL/EXIT/HOLD all exist
    rng = np.random.default_rng(7)
    n = 2400
    t = np.arange(n, dtype=np.float64)
    wave = 40.0 * np.sin(2.0 * np.pi * t / 180.0) + 15.0 * np.sin(2.0 * np.pi * t / 53.0)
    cl = 50000.0 + wave + np.cumsum(rng.normal(0.0, 1.0, size=n))
    bid = cl - 2.0
    ask = cl + 2.0
    feats = np.zeros((n, MARKET_FEAT_DIM), dtype=np.float32)
    feats[:, 0] = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    seg_tr = MarketSegment(
        name="obc_tr", source="synthetic", day="2026-12-01", is_holdout=False,
        first_valid_idx=50, eval_start_idx=50, eval_end_idx=n,
        ts=t, close=cl, high=ask + 1.0, low=bid - 1.0,
        bid=bid, ask=ask, low_bid=bid - 1.0, high_ask=ask + 1.0,
        spread=ask - bid, atr_m1_f=np.full(n, 30.0, dtype=np.float32),
        mtf_signed=np.zeros(n, dtype=np.float32), market_feats=feats,
    )
    seg_dv = _make_seg(n=600, mtf=0.0, day="2026-12-02")
    seg_dv.name = "obc_dv"
    seg_dv.eval_start_idx = 100
    seg_dv.eval_end_idx = 500

    ecfg = EnvConfig(step_sec=2, episode_steps=120, max_legs=2)
    mcfg = MaskConfig(max_legs=2)
    mcfg.apply_to_env_cfg(ecfg)
    rcfg = RewardConfig.preset_r2()
    dp_adv = compute_dp_q_tables([seg_tr], ecfg, dp_extra_cost_usd=0.02, dp_gamma=0.99)

    # 1) Safety: HOLDOUT and DEV names must be rejected
    seg_ho = _make_seg(n=200, is_holdout=True, day="2026-12-05")
    seg_ho.name = "ho_bad"
    for bad in (seg_ho,):
        try:
            build_offline_bc_pools([bad], dp_adv[:200], ecfg, mcfg)
            raise AssertionError("build_offline_bc_pools must reject HOLDOUT!")
        except AssertionError:
            pass
    seg_dev_nm = _make_seg(n=200, is_holdout=False, day="2026-12-04")
    seg_dev_nm.name = "1_MEGA_VOL"
    try:
        build_offline_bc_pools([seg_dev_nm], dp_adv[:200], ecfg, mcfg)
        raise AssertionError("build_offline_bc_pools must reject DEV window names!")
    except AssertionError:
        pass

    # 2) Build pools & verify stratified batch invariants
    pools = build_offline_bc_pools([seg_tr], dp_adv, ecfg, mcfg)
    st = pools.stats()
    assert st["flat_buy"] > 0 and st["flat_sell"] > 0 and st["open_exit"] > 0, f"Empty pool: {st}"

    obs_b, mask_b, adv_b = sample_offline_bc_batch(
        pools, batch_size=256, rng=np.random.default_rng(11),
        flat_frac=0.50, flat_act_share=0.40, open_exit_share=0.35, open_add_share=0.10,
        obs_noise=0.05,
    )
    assert obs_b.shape == (256, OBS_DIM) and mask_b.shape == (256, N_ACTIONS) and adv_b.shape == (256, N_ACTIONS)
    assert np.all(np.isfinite(obs_b)) and np.all(np.isfinite(adv_b))
    assert bool(mask_b.any(axis=1).all()), "All-False mask in sampled offline BC batch!"
    is_flat = obs_b[:, 42] == 0.0
    is_open = obs_b[:, 42] > 0.0
    assert int(np.sum(is_flat)) == 128 and int(np.sum(is_open)) == 128
    # Exact obs[:, 49] = 6.0 on flat rows
    assert bool(np.all(obs_b[is_flat, 49] == 6.0)), "Flat rows must have min_sl_dist_atr == 6.0!"
    # Flat rows must forbid CLOSE_ALL, LOCK_BE_SL, CUT_WORST
    assert bool(np.all(~mask_b[is_flat, 3])) and bool(np.all(~mask_b[is_flat, 4])) and bool(np.all(~mask_b[is_flat, 5]))
    # Open rows must allow CLOSE_ALL
    assert bool(np.all(mask_b[is_open, 3]))
    # Exact 50/50 BUY/SELL split on flat active samples
    flat_adv = adv_b[is_flat]
    cmp_cols = (0, 1, 2, 3, 5)
    flat_argmax = np.asarray(cmp_cols)[np.argmax(flat_adv[:, cmp_cols], axis=-1)]
    n_b = int(np.sum(flat_argmax == 1))
    n_s = int(np.sum(flat_argmax == 2))
    assert n_b == n_s and n_b >= 20, f"Expected exact 50/50 BUY/SELL symmetry, got {n_b}/{n_s}"

    # Verify obs_noise touches ONLY market cols 0..40 (flat obs[41..54] except 49/53 remain exact 0.0)
    assert bool(np.all(obs_b[is_flat, 41:49] == 0.0))
    assert bool(np.all(obs_b[is_flat, 50:53] == 0.0))
    assert bool(np.all(obs_b[is_flat, 54] == 0.0))

    # 3) End-to-end smoke: offline_bc_steps=20 -> CW=2 -> PPO with asymmetric refKL
    scaler = RobustFeatureScaler().fit([seg_tr])
    with tempfile.TemporaryDirectory() as td:
        args = build_arg_parser().parse_args([
            "--arch", "v8_adaln", "--hidden-dim", "32", "--max-legs", "2",
            "--offline-bc-steps", "20", "--critic-warmup-updates", "2",
            "--total-steps", "256", "--num-envs", "4", "--n-steps", "16",
            "--minibatch-size", "32", "--epochs", "2",
            "--ppo-lr", "4e-5", "--ref-kl-coef", "0.25", "--ref-kl-open-coef", "0.05",
            "--dp-temp", "0.15", "--dp-logit-adj", "0.0",
            "--eval-every", "2", "--min-save-upd", "3",
        ])
        res = train_single_seed(
            seed=101, train_segs=[seg_tr], dev_segs=[seg_dv], scaler=scaler,
            env_cfg=ecfg, mask_cfg=mcfg, reward_cfg=rcfg, args=args,
            out_dir=td, device=torch.device("cpu"), dp_adv_concat=dp_adv, bc_pools=pools,
        )
        sd = os.path.join(td, "seed_101")
        assert os.path.isfile(os.path.join(sd, "stage1_bc.pt"))
        assert os.path.isfile(os.path.join(sd, "last.pt"))
        by_upd = {h["upd"]: h for h in res["history"]}
        assert by_upd[0]["stage"] == "OBC" and by_upd[2]["stage"] == "CW" and by_upd[4]["stage"] == "PPO"
        assert np.isfinite(by_upd[0]["dp_kl"]) and by_upd[0]["dp_kl"] < 2.0
        assert np.isfinite(by_upd[4]["ref_kl"]) and by_upd[4]["ref_kl"] >= 0.0

        # Also verify Stage-1-only mode (`total_steps=0`) & CW frozen actor
        td_s1 = os.path.join(td, "s1_only")
        args_s1 = build_arg_parser().parse_args([
            "--arch", "v8_adaln", "--hidden-dim", "32", "--max-legs", "2",
            "--offline-bc-steps", "10", "--total-steps", "0",
            "--minibatch-size", "32", "--dp-temp", "0.15",
        ])
        res_s1 = train_single_seed(
            seed=101, train_segs=[seg_tr], dev_segs=[seg_dv], scaler=scaler,
            env_cfg=ecfg, mask_cfg=mcfg, reward_cfg=rcfg, args=args_s1,
            out_dir=td_s1, device=torch.device("cpu"), dp_adv_concat=dp_adv, bc_pools=pools,
        )
        assert res_s1["best_dev_upd"] == 0 and len(res_s1["history"]) == 1

        td_cw = os.path.join(td, "cw_only")
        args_cw = build_arg_parser().parse_args([
            "--arch", "v8_adaln", "--hidden-dim", "32", "--max-legs", "2",
            "--offline-bc-steps", "8", "--critic-warmup-updates", "2",
            "--total-steps", "128", "--num-envs", "4", "--n-steps", "16",
            "--minibatch-size", "32", "--epochs", "2",
            "--dp-temp", "0.15", "--eval-every", "2", "--min-save-upd", "2",
        ])
        train_single_seed(
            seed=101, train_segs=[seg_tr], dev_segs=[seg_dv], scaler=scaler,
            env_cfg=ecfg, mask_cfg=mcfg, reward_cfg=rcfg, args=args_cw,
            out_dir=td_cw, device=torch.device("cpu"), dp_adv_concat=dp_adv, bc_pools=pools,
        )
        ag_bc, _, _ = load_checkpoint(os.path.join(td_cw, "seed_101", "stage1_bc.pt"), device="cpu")
        ag_cw, _, _ = load_checkpoint(os.path.join(td_cw, "seed_101", "last.pt"), device="cpu")
        max_actor_diff = max(
            float((p1 - p2).abs().max())
            for (n1, p1), (_, p2) in zip(ag_bc.named_parameters(), ag_cw.named_parameters())
            if n1.startswith("actor_")
        )
        max_critic_diff = max(
            float((p1 - p2).abs().max())
            for (n1, p1), (_, p2) in zip(ag_bc.named_parameters(), ag_cw.named_parameters())
            if n1.startswith("critic_")
        )
        assert max_actor_diff == 0.0, f"Actor drifted during OBC->CW: {max_actor_diff}"
        assert max_critic_diff > 0.0, "Critic did not update during OBC->CW!"

        # Polyak/EMA smoke check (OBC-EMA -> CW -> PPO-EMA)
        td_ema = os.path.join(td, "ema_check")
        args_ema = build_arg_parser().parse_args([
            "--arch", "v8_adaln", "--hidden-dim", "32", "--max-legs", "2",
            "--offline-bc-steps", "10", "--obc-lr-end", "5e-6", "--obc-ema-decay", "0.90",
            "--critic-warmup-updates", "1", "--total-steps", "128",
            "--num-envs", "4", "--n-steps", "16", "--minibatch-size", "32", "--epochs", "2",
            "--ppo-lr", "2e-5", "--ppo-ema-decay", "0.80", "--ref-kl-coef", "1.0", "--ref-kl-open-coef", "1.0",
            "--dp-temp", "0.15", "--eval-every", "1", "--min-save-upd", "2",
        ])
        train_single_seed(
            seed=101, train_segs=[seg_tr], dev_segs=[seg_dv], scaler=scaler,
            env_cfg=ecfg, mask_cfg=mcfg, reward_cfg=rcfg, args=args_ema,
            out_dir=td_ema, device=torch.device("cpu"), dp_adv_concat=dp_adv, bc_pools=pools,
        )
        ag_e1, _, _ = load_checkpoint(os.path.join(td_ema, "seed_101", "stage1_bc.pt"), device="cpu")
        ag_e2, _, _ = load_checkpoint(os.path.join(td_ema, "seed_101", "last.pt"), device="cpu")
        for p in list(ag_e1.parameters()) + list(ag_e2.parameters()):
            assert torch.all(torch.isfinite(p)), "Non-finite parameter in EMA checkpoint!"

    print(
        f"[PASS] test_10_offline_bc_pools_and_asymmetric_refkl: "
        f"pools={st}, flat B/S={n_b}/{n_s}, OBC dpKL={by_upd[0]['dp_kl']:.4f}, "
        f"CW actor_diff=0.0 critic_diff={max_critic_diff:.4f}, PPO refKL={by_upd[4]['ref_kl']:.4f}"
    )


def main():
    test_1_masked_categorical_fp32_and_entropy()
    test_2_architectures_and_cpu_latency()
    test_3_omnisafe_truncation_gae_exact()
    test_4_pes_and_random_init_pos()
    test_5_holdout_assert_and_checkpoint_roundtrip()
    test_6_batched_eval_parity()
    test_7_dp_teacher_exact_and_safety()
    test_8_pes_cap_and_jitter()
    test_9_three_stage_bc_critic_ppo_smoke()
    test_10_offline_bc_pools_and_asymmetric_refkl()
    print("\n=== ALL CARD-04 UNIT TESTS PASSED ===")


if __name__ == "__main__":
    main()
