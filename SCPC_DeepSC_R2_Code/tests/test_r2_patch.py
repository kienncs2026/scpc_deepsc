"""R2 run-time extensions tested against the bundled legacy code (needs torch).

    python -m pytest -q tests/test_r2_patch.py
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEGACY = os.path.join(ROOT, "legacy_full_scpc")
sys.path.insert(0, ROOT)
from r2.channel_override import OverrideContext, apply_state_overrides, quantize, token_fading_ratio  # noqa: E402


def _legacy_channel():
    """Import the legacy channel module in isolation (the v6 copy has the same name)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("legacy_pc", os.path.join(LEGACY, "reviewer_revision", "physical_channel.py"))
    sys.path.insert(0, LEGACY)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m  # Python 3.10 dataclasses need the module registered (string annotations)
    spec.loader.exec_module(m)
    cfgspec = importlib.util.spec_from_file_location("legacy_cfg", os.path.join(LEGACY, "reviewer_revision", "config.py"))
    c = importlib.util.module_from_spec(cfgspec)
    sys.modules[cfgspec.name] = c
    cfgspec.loader.exec_module(c)
    return m, c


def _state(n=64, snr=5.0):
    pc, c = _legacy_channel()
    ch = pc.PilotAidedBlockFadingChannel(c.ChannelConfig(channel="Rayleigh", pilot_symbols=8, feedback_bits=4))
    torch.manual_seed(0)
    return ch, ch.sample_state(n, snr, torch.device("cpu"), torch.float32)


def test_quantizer_equals_legacy():
    ch, st = _state()
    assert torch.equal(quantize(st.h_rx, 4), ch._quantize(st.h_rx, 4))
    assert torch.equal(st.h_tx, quantize(st.h_rx, 4))


def test_rng_untouched_and_modes():
    _, st = _state()
    h = st.h_true.clone()
    rng = torch.get_rng_state()
    apply_state_overrides(st, OverrideContext({"pilots": "perfect", "tx_csi": "true"}))
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(st.h_rx, h) and torch.equal(st.h_tx, h)
    apply_state_overrides(st, OverrideContext({"tx_csi": "zero"}))
    assert torch.count_nonzero(st.h_tx) == 0
    _, st = _state()
    q = quantize(st.h_rx, 4)
    apply_state_overrides(st, OverrideContext({"tx_csi": "shuffle"}))
    assert not torch.equal(st.h_tx, q) and sorted(st.h_tx.real.tolist()) == sorted(q.real.tolist())


def test_pilot_variance_and_delay():
    _, st = _state(n=20000, snr=0.0)
    apply_state_overrides(st, OverrideContext({"pilots": 4}))
    err = (st.h_rx - st.h_true).abs().square().mean().item()
    s2 = 2 * st.noise_std[0].item() ** 2
    assert abs(err - s2 / 4) / (s2 / 4) < 0.05
    _, st = _state(n=20000)
    apply_state_overrides(st, OverrideContext({"pilots": "perfect", "fb_bits": "inf", "fb_delay": 4, "fb_rho": 0.5, "channel": "Rayleigh"}))
    assert abs((st.h_tx * st.h_true.conj()).mean().real.item() - 0.5 ** 4) < 0.03


def test_token_ratio_identity():
    g = torch.Generator().manual_seed(1)
    h = torch.complex(torch.randn(8), torch.randn(8))
    r = token_fading_ratio(h, 40, 8, 1.0, g)
    assert torch.allclose(r, torch.ones_like(r))


PROBE = textwrap.dedent('''
    import argparse, json, sys, torch
    METHODS = {"baseline": {}, "scpc_full": {}}
    p = argparse.ArgumentParser(); p.add_argument("--out"); p.add_argument("--method", choices=METHODS, default="baseline")
    a = p.parse_args()
    import reviewer_revision.model as rm, reviewer_revision.pipeline as pl
    from reviewer_revision.config import ModelConfig, ChannelConfig
    mc = ModelConfig(num_layers=1, d_model=32, dff=64, num_heads=4, alpha=0.4, confidence_threshold=0.6)
    m = rm.ReviewerRevisionDeepSC(50, 50, mc, ChannelConfig(), use_protection=True, use_corrector=True)
    m.load_state_dict(m.state_dict())
    src = torch.randint(4, 50, (3, 10)); src[:, 0] = 1
    mem, aux = m.encode_and_transmit(src, src.eq(0).unsqueeze(-2).float(), 0, 10.0)
    m.train()
    crit = torch.nn.CrossEntropyLoss(reduction="none")
    out = pl.teacher_forcing_forward(m, src, src, 10.0, 0, crit, 0.5, 0.0, 0.01)
    json.dump({"tau": m.semantic_corrector.confidence_threshold, "alpha": m.semantic_protection.alpha,
               "film": hasattr(m, "r2_tx_film"), "method_ok": a.method, "loss": float(out.total),
               "scale_std": float(aux["scale"].std())}, open(a.out, "w"))
''')


def _run(tmp_path, ov, extra=()):
    script = tmp_path / "probe_script.py"
    script.write_text(PROBE)
    out = tmp_path / "out.json"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "r2", "run_legacy.py"), "--legacy-root", LEGACY,
                        "--script", str(script), "--overrides", json.dumps(ov), "--report", str(tmp_path / "rep.json"),
                        "--", "--out", str(out), *extra], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.load(open(out)), json.load(open(tmp_path / "rep.json"))


def test_gate_and_alpha(tmp_path):
    d, _ = _run(tmp_path, {"tau": 0.0, "alpha": 0.0})
    assert d["tau"] == 0.0 and d["alpha"] == 0.0
    assert d["scale_std"] < 1e-6                    # alpha = 0 -> s_i = 1 on the real protection block


def test_film_methods_at(tmp_path):
    d, rep = _run(tmp_path, {"film": True, "r2_methods": True, "at_eps": 0.05}, ["--method", "r2_deepsc_csi"])
    assert d["film"] and d["method_ok"] == "r2_deepsc_csi"
    assert rep["counters"].get("adversarial_steps", 0) == 1
    assert d["loss"] == d["loss"]                   # finite


def test_plain_is_untouched(tmp_path):
    d, rep = _run(tmp_path, {})
    assert d["tau"] == 0.6 and abs(d["alpha"] - 0.4) < 1e-12 and not d["film"]
    assert d["scale_std"] > 0                       # protection active with the locked alpha
