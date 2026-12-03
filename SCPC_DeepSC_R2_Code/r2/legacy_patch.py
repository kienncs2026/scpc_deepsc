"""Run-time extensions of the locked legacy full-SCPC code (no legacy file is modified).

Written against legacy_full_scpc (SHA-256 manifest verified, 16 files):
  reviewer_revision/model.py              ReviewerRevisionDeepSC (children: base, context_encoder,
                                          semantic_protection, semantic_corrector, physical_channel)
  reviewer_revision/semantic_protection.py CausalTokenProtection (attribute alpha)
  reviewer_revision/semantic_corrector.py  CalibratedReliabilityCorrector (attribute confidence_threshold)
  reviewer_revision/physical_channel.py    PilotAidedBlockFadingChannel.sample_state / transmit,
                                          module function normalize_complex_power
  reviewer_revision/pipeline.py            teacher_forcing_forward, LossOutput
  scripts/reviewer_revision/train_revision.py  METHODS table (baseline, tx_only, rx_only,
                                          no_context_full, scpc_full)

Installed by r2/run_legacy.py. Overrides come from R2_OVERRIDES (JSON); a report of
every patch applied is written to R2_REPORT.

Keys
  pilots, fb_bits, fb_delay, fb_rho, tx_csi, channel, seed   -> r2.channel_override (private RNG)
  token_rho      intra-sentence AR(1) fading between tokens (Tier 3)
  tau            hard confidence threshold of the receiver gate (0: never opens, 1: always open)
  alpha          protection strength (0: s_i = 1, protection disabled)
  record_energy  .npz path: per-token transmit energy after power normalization, protection
                 scale s_i and source padding mask (one row per encoder call)
  pad_idx        padding index (default 0)
  r2_methods     true: add r2_deepsc_csi / r2_deepsc_at to the legacy METHODS table
  film           true: build ReviewerRevisionDeepSC with the R2 FiLM side-information path
  at_eps         > 0: FGSM adversarial training on the source embedding (train only)
  two_pass       true with at_eps = 0: same two passes per batch as at_eps > 0, without perturbation (control)
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import sys
import threading

import torch
import torch.nn as nn

from r2.channel_override import OverrideContext, apply_state_overrides, needs_state_override, token_fading_ratio

OV: dict = json.loads(os.environ.get("R2_OVERRIDES", "{}") or "{}")
REPORT_PATH = os.environ.get("R2_REPORT", "")
REPORT: dict = {"overrides": OV, "patched": [], "warnings": [], "counters": {}}
_CTX = OverrideContext(OV)
_TLS = threading.local()

R2_METHODS = {
    # DeepSC with the same transmitter/receiver side information as SCPC (raw 9-dim descriptors), FiLM only
    "r2_deepsc_csi": {"use_protection": False, "use_corrector": False, "context_mode": "causal"},
    # DeepSC with FGSM adversarial training of the source embedding (R-DeepSC-style training component)
    "r2_deepsc_at": {"use_protection": False, "use_corrector": False, "context_mode": "zero"},
    # control of r2_deepsc_at: the same two forward/backward passes per batch, no perturbation (eps = 0)
    "r2_deepsc_2pass": {"use_protection": False, "use_corrector": False, "context_mode": "zero"},
}


def _note(kind: str, what: str) -> None:
    REPORT["patched"].append({"kind": kind, "what": what})


def _count(key: str, inc: int = 1) -> None:
    REPORT["counters"][key] = REPORT["counters"].get(key, 0) + inc


def _write_report() -> None:
    if REPORT_PATH:
        os.makedirs(os.path.dirname(os.path.abspath(REPORT_PATH)), exist_ok=True)
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(REPORT, f, indent=2, default=str)


atexit.register(_write_report)


# ------------------------------------------------------------------ channel ---
def _csi_stats(state):
    """Accumulate E|h_rx-h|^2, E|h_tx-h|^2, E|h|^2 per nominal SNR (ratio-of-means NMSE)."""
    snr = float(state.nominal_snr_db.reshape(-1)[0])
    d = REPORT.setdefault("csi_stats", {}).setdefault(f"{snr:g}", {"err_rx": 0.0, "err_tx": 0.0, "pow_h": 0.0, "n": 0})
    d["err_rx"] += float((state.h_rx - state.h_true).abs().square().sum())
    d["err_tx"] += float((state.h_tx - state.h_true).abs().square().sum())
    d["pow_h"] += float(state.h_true.abs().square().sum())
    d["n"] += int(state.h_true.numel())
    return state


def _patch_channel() -> None:
    import reviewer_revision.physical_channel as pc

    cls = pc.PilotAidedBlockFadingChannel
    orig_sample = cls.sample_state

    def sample_state(self, *a, **k):
        state = orig_sample(self, *a, **k)
        if needs_state_override(OV):
            ov = dict(OV)
            ov.setdefault("channel", self.config.channel)
            ov.setdefault("rician_k", self.config.rician_k)
            _CTX.ov = ov
            state = apply_state_overrides(state, _CTX)
            _count("sample_state_overridden")
        return _csi_stats(state)

    cls.sample_state = sample_state
    _note("channel", f"sample_state: CSI override {({k: OV[k] for k in ('pilots', 'fb_bits', 'fb_delay', 'fb_rho', 'tx_csi') if k in OV})} + ratio-of-means NMSE")

    orig_tx = cls.transmit

    def transmit(self, x, state, *a, **k):
        _TLS.state = state
        try:
            return orig_tx(self, x, state, *a, **k)
        finally:
            _TLS.state = None

    cls.transmit = transmit
    orig_norm = pc.normalize_complex_power

    def normalize_complex_power(x, *a, **k):
        out, actual = orig_norm(x, *a, **k)
        if OV.get("record_energy"):
            _REC.energy(out)
        rho = OV.get("token_rho")
        st = getattr(_TLS, "state", None)
        if rho is not None and float(rho) < 1.0 and st is not None:
            shape = out.shape
            xc = torch.view_as_complex(out.reshape(shape[0], -1, 2).contiguous())
            ratio = token_fading_ratio(st.h_true, xc.size(1), shape[-1] // 2, float(rho), _CTX.generator(out.device))
            out = torch.view_as_real(xc * ratio.to(xc.dtype)).reshape(shape)
            _count("token_fading_applied")
        return out, actual

    pc.normalize_complex_power = normalize_complex_power
    _note("channel", "normalize_complex_power wrapped (energy record / intra-sentence fading)")


# ----------------------------------------------------------- energy record ---
class _Recorder:
    """One row per encoder call: source pad mask, protection scale s_i, per-token energy after normalization."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def start(self, src):
        self.rows.append({"pad": src.detach().eq(int(OV.get("pad_idx", 0))).cpu()})

    def scale(self, s):
        if self.rows:
            self.rows[-1]["scale"] = s.detach().float().cpu()

    def energy(self, x):
        if not self.rows:
            return
        shape = x.shape
        xc = torch.view_as_complex(x.detach().float().reshape(shape[0], shape[1], -1, 2).contiguous())
        self.rows[-1]["energy"] = xc.abs().square().mean(dim=-1).cpu()

    def save(self) -> None:
        path = OV.get("record_energy")
        rows = [r for r in self.rows if "energy" in r]
        if not path or not rows:
            return
        import numpy as np
        T = max(r["energy"].shape[1] for r in rows)

        def pad(t, fill):
            out = torch.full((t.shape[0], T), fill, dtype=torch.float32)
            out[:, : t.shape[1]] = t.float()
            return out
        e = torch.cat([pad(r["energy"], float("nan")) for r in rows]).numpy()
        m = torch.cat([pad(r["pad"].float(), 1.0) for r in rows]).numpy() > 0.5
        s = torch.cat([pad(r["scale"], float("nan")) if "scale" in r else torch.ones(r["energy"].shape[0], T)
                       for r in rows]).numpy()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, energy=e, pad=m, scale=s)
        REPORT["energy_record"] = {"path": path, "rows": len(rows), "sentences": int(e.shape[0])}


_REC = _Recorder()


def _patch_record() -> None:
    import models.transceiver as tr
    import reviewer_revision.semantic_protection as sp

    orig_enc = tr.Encoder.forward

    def enc_forward(self, x, src_mask, *a, **k):
        _REC.start(x)
        return orig_enc(self, x, src_mask, *a, **k)

    tr.Encoder.forward = enc_forward
    orig_prot = sp.CausalTokenProtection.forward

    def prot_forward(self, hidden, tx_context, padding_mask=None):
        out, aux = orig_prot(self, hidden, tx_context, padding_mask)
        _REC.scale(aux["scale"])
        return out, aux

    sp.CausalTokenProtection.forward = prot_forward
    atexit.register(_REC.save)
    _note("record", "Encoder.forward (pad mask), CausalTokenProtection.forward (s_i), normalize_complex_power (energy)")


# ------------------------------------------------------ gate / alpha override ---
def _apply_gate_alpha(model) -> None:
    if OV.get("tau") is not None and hasattr(model, "semantic_corrector"):
        model.semantic_corrector.confidence_threshold = float(OV["tau"])
    if OV.get("alpha") is not None and hasattr(model, "semantic_protection"):
        model.semantic_protection.alpha = float(OV["alpha"])


# ------------------------------------------------------------- R2 model class ---
class _FiLM(nn.Module):
    """f' = f (1 + g gamma(u)) + g beta(u). The scalar g starts at 0 (identity) and is
    1-D, so the legacy Xavier initializer (dim > 1 only) leaves it at 0."""

    def __init__(self, in_dim: int, feat_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 2 * feat_dim))
        self.g = nn.Parameter(torch.zeros(1))

    def forward(self, f, u):
        gamma, beta = self.net(u).unsqueeze(1).chunk(2, dim=-1)
        return f * (1.0 + self.g * gamma) + self.g * beta


def _patch_model_class() -> None:
    import reviewer_revision.model as rm

    Base = rm.ReviewerRevisionDeepSC

    class R2ReviewerRevisionDeepSC(Base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.r2_film = bool(OV.get("film"))
            if self.r2_film:
                d = self.model_config.d_model
                self.r2_tx_film = _FiLM(9, d)
                self.r2_rx_film = _FiLM(9, d)

        def load_state_dict(self, *a, **k):
            res = super().load_state_dict(*a, **k)
            _apply_gate_alpha(self)
            return res

        def encode_and_transmit(self, src, src_mask, pad_idx, snr_db, context_mode="causal", fixed_state=None):
            _apply_gate_alpha(self)  # the evaluator may set calibration after load
            if not self.r2_film:
                return super().encode_and_transmit(src, src_mask, pad_idx, snr_db, context_mode, fixed_state)
            feats = self.base.encoder(src, src_mask)
            state = fixed_state if fixed_state is not None else self.sample_channel_state(src.size(0), snr_db, src.device, feats.dtype)
            ctx = self.context_encoder(state, self.channel_config, context_mode="causal")
            feats = self.r2_tx_film(feats, ctx["tx_raw"])  # same 9-dim transmitter descriptor as SCPC
            obs = self.physical_channel.transmit(self.base.channel_encoder(feats), state)
            memory = self.r2_rx_film(self.base.channel_decoder(obs.equalized_signal), ctx["rx_raw"])
            valid = (~src.eq(pad_idx)).to(feats.dtype)
            pilot = 0 if self.channel_config.csi_mode == "perfect" else self.channel_config.pilot_symbols
            aux = {**ctx, "protection_score_logits": torch.zeros_like(valid),
                   "protection_score_weights": valid / valid.sum(dim=1, keepdim=True).clamp_min(1.0),
                   "protection_response": torch.zeros_like(valid), "scale": torch.ones_like(valid),
                   "scale_mean": torch.ones(src.size(0), device=src.device), "scale_std": torch.zeros(src.size(0), device=src.device),
                   **obs.detached_diagnostics(), "data_channel_uses": obs.channel_uses, "pilot_channel_uses": pilot,
                   "forward_channel_uses_total": obs.channel_uses + pilot,
                   "feedback_bits_total": 2 * self.channel_config.feedback_bits if self.channel_config.csi_mode == "estimated" else 0,
                   "h_true": state.h_true, "h_rx": state.h_rx, "h_tx": state.h_tx}
            return memory, aux

    rm.ReviewerRevisionDeepSC = R2ReviewerRevisionDeepSC
    _note("model", f"ReviewerRevisionDeepSC subclassed (film={bool(OV.get('film'))}, tau={OV.get('tau')}, alpha={OV.get('alpha')})")


def _patch_adversarial() -> None:
    eps = float(OV.get("at_eps") or 0.0)
    two_pass = bool(OV.get("two_pass"))
    if eps <= 0 and not two_pass:
        return
    import reviewer_revision.pipeline as pl

    orig = pl.teacher_forcing_forward

    def tff(model, src, trg, snr_db, padding_idx, criterion, lambda_correction, lambda_protection, lambda_gate,
            context_mode="causal", fixed_state=None):
        if not (torch.is_grad_enabled() and model.training):
            return orig(model, src, trg, snr_db, padding_idx, criterion, lambda_correction, lambda_protection,
                        lambda_gate, context_mode=context_mode, fixed_state=fixed_state)
        state = fixed_state if fixed_state is not None else model.sample_channel_state(src.size(0), snr_db, src.device, torch.float32)
        box = {"delta": None, "out": None}

        def hook(module, inputs, output):
            if box["delta"] is not None:
                return output + box["delta"]
            output.retain_grad()
            box["out"] = output
            return output

        if eps <= 0:  # two-pass control: identical schedule, no perturbation, no input gradient
            clean = orig(model, src, trg, snr_db, padding_idx, criterion, lambda_correction, lambda_protection,
                         lambda_gate, context_mode=context_mode, fixed_state=state)
            adv = orig(model, src, trg, snr_db, padding_idx, criterion, lambda_correction, lambda_protection,
                       lambda_gate, context_mode=context_mode, fixed_state=state)
            _count("two_pass_steps")
            return pl.LossOutput(total=0.5 * (clean.total + adv.total), base=0.5 * (clean.base + adv.base),
                                 correction=clean.correction, protection=clean.protection, gate=clean.gate, aux=clean.aux)
        h = model.base.encoder.embedding.register_forward_hook(hook)
        try:
            clean = orig(model, src, trg, snr_db, padding_idx, criterion, lambda_correction, lambda_protection,
                         lambda_gate, context_mode=context_mode, fixed_state=state)
            g = torch.autograd.grad(clean.total, box["out"], retain_graph=True)[0]
            box["delta"] = (eps * box["out"].detach().pow(2).mean().sqrt() * g.sign()).detach()
            adv = orig(model, src, trg, snr_db, padding_idx, criterion, lambda_correction, lambda_protection,
                       lambda_gate, context_mode=context_mode, fixed_state=state)
        finally:
            h.remove()
        _count("adversarial_steps")
        return pl.LossOutput(total=0.5 * (clean.total + adv.total), base=0.5 * (clean.base + adv.base),
                             correction=clean.correction, protection=clean.protection, gate=clean.gate, aux=clean.aux)

    pl.teacher_forcing_forward = tff
    _note("train", f"teacher_forcing_forward: two passes per batch, FGSM eps={eps} (relative to embedding RMS; 0 = control)")


def _patch_methods() -> None:
    if not OV.get("r2_methods"):
        return
    orig_parse = argparse.ArgumentParser.parse_args

    def parse_args(self, *a, **k):
        g = sys._getframe(1).f_globals
        table = g.get("METHODS")
        if isinstance(table, dict) and "scpc_full" in table:
            for name, flags in R2_METHODS.items():
                table.setdefault(name, dict(flags))
            REPORT["methods_injected"] = sorted(R2_METHODS)
        return orig_parse(self, *a, **k)

    argparse.ArgumentParser.parse_args = parse_args
    _note("train", "METHODS extended with " + ", ".join(R2_METHODS))


def install() -> None:
    _patch_methods()
    _patch_channel()
    if OV.get("record_energy"):
        _patch_record()
    _patch_model_class()
    _patch_adversarial()
    _write_report()
