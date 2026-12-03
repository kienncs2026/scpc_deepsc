"""CSI-path overrides shared by the legacy patch and the R2 evaluator.

Design rule: every random quantity introduced here is drawn from a *private*
``torch.Generator``. The global RNG stream that produces the fading coefficient,
the pilot noise of the original estimator and the data noise is therefore not
touched, so the same sentence sees the same h and the same data noise under every
CSI setting. Differences between settings are paired by construction.

Supported keys of the override dictionary ``ov`` (all optional):
  pilots       int >= 1 or "perfect"  receiver LS estimate from N_p unit pilots
  fb_bits      int >= 1 or "inf"      bits per real dimension of the feedback (I and Q)
  fb_delay     int >= 0               feedback delay in blocks (AR(1) aging)
  fb_rho       float in [0, 1]        one-block correlation of the AR(1) model
  channel      AWGN|Rayleigh|Rician   fading mean used by the mean-preserving aging (as in the legacy code)
  rician_k     float                  Rician K factor (default 3)
  tx_csi       default|true|zero|shuffle|unquantized
  token_rho    float in (0, 1]        intra-sentence AR(1) fading between tokens
  seed         int                    base seed of the private generator
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

DEFAULT_FB_BITS = 4
FB_CLIP = 2.5
CSI_KEYS = ("pilots", "fb_bits", "fb_delay", "fb_rho", "tx_csi")


def needs_state_override(ov: dict) -> bool:
    return any(k in ov and ov[k] is not None for k in CSI_KEYS)


@dataclass
class OverrideContext:
    ov: dict
    calls: int = 0
    log: list = field(default_factory=list)

    def generator(self, device: torch.device) -> torch.Generator:
        g = torch.Generator(device=device)
        g.manual_seed(int(self.ov.get("seed", 20261124)) * 1000003 + self.calls)
        self.calls += 1
        return g


def cnormal(shape, generator: torch.Generator, device, dtype=torch.float32) -> torch.Tensor:
    """Unit-variance circular complex Gaussian samples, CN(0, 1)."""
    re = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    im = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    return torch.complex(re, im) / math.sqrt(2.0)


def quantize(value: torch.Tensor, bits, clip: float = FB_CLIP) -> torch.Tensor:
    """Uniform mid-rise scalar quantizer applied to I and Q separately (same as the code base)."""
    if bits in (None, "inf", "none"):
        return value
    bits = int(bits)
    if bits <= 0:
        return torch.zeros_like(value)
    levels = max(2, 2 ** bits)
    step = (2.0 * clip) / (levels - 1)
    re = torch.clamp(value.real, -clip, clip)
    im = torch.clamp(value.imag, -clip, clip)
    return torch.complex(torch.round((re + clip) / step) * step - clip,
                         torch.round((im + clip) / step) * step - clip)


def _get(state, *names):
    for n in names:
        if hasattr(state, n):
            return getattr(state, n), n
    raise AttributeError(f"Channel state has none of {names}")


def _set(state, name, value) -> None:
    try:
        setattr(state, name, value)
    except Exception:  # frozen dataclass
        object.__setattr__(state, name, value)


def apply_state_overrides(state, ctx: OverrideContext):
    """Rewrite h_rx / h_tx of a sampled channel state in place and return it.

    Requires the attributes h_true, h_rx, h_tx and noise_std (checked by CP0).
    The noise standard deviation follows the code base convention: each complex
    noise sample is sigma*(n_I + j n_Q) with n_I, n_Q ~ N(0, 1).
    """
    ov = ctx.ov
    if not needs_state_override(ov):
        return state
    h_true, _ = _get(state, "h_true")
    h_rx, _ = _get(state, "h_rx")
    sigma, _ = _get(state, "noise_std")
    dev = h_true.device
    g = ctx.generator(dev)
    n = h_true.numel()
    sigma = sigma.reshape(-1).to(h_true.real.dtype)

    pilots = ov.get("pilots")
    if pilots is not None:
        if str(pilots) == "perfect":
            h_rx = h_true.clone()
        else:
            npil = int(pilots)
            # mean of N_p noisy unit pilots: h + sigma*(n_I + j n_Q)/sqrt(N_p)
            noise = cnormal((n,), g, dev) * math.sqrt(2.0)
            h_rx = h_true + (sigma / math.sqrt(npil)) * noise
        _set(state, "h_rx", h_rx)

    mode = ov.get("tx_csi") or "default"
    bits = ov.get("fb_bits", DEFAULT_FB_BITS)
    if bits is None:
        bits = DEFAULT_FB_BITS
    delay = int(ov.get("fb_delay", 0) or 0)
    rho = float(ov.get("fb_rho", 0.95))
    aged = h_rx
    if delay > 0:
        # mean-preserving Gauss-Markov aging of the diffuse part, identical to the legacy _feedback_csi
        r = rho ** delay
        ch = ov.get("channel", "Rayleigh")
        if ch == "AWGN":
            mean, dstd = 1.0, 0.0
        elif ch == "Rician":
            k = float(ov.get("rician_k", 3.0))
            mean, dstd = math.sqrt(k / (k + 1.0)), math.sqrt(1.0 / (k + 1.0))
        else:
            mean, dstd = 0.0, 1.0
        aged = mean + r * (h_rx - mean) + math.sqrt(max(0.0, 1.0 - r * r)) * dstd * cnormal((n,), g, dev)
    if mode == "default":
        h_tx = quantize(aged, bits)
    elif mode == "unquantized":
        h_tx = aged
    elif mode == "true":
        h_tx = h_true.clone()
    elif mode == "zero":
        h_tx = torch.zeros_like(h_rx)
    elif mode == "shuffle":
        base = quantize(aged, bits)
        # random cyclic shift: a derangement, so no sentence keeps its own CSI (n > 1)
        shift = int(torch.randint(1, max(n, 2), (1,), generator=g, device=dev).item()) if n > 1 else 0
        perm = (torch.arange(n, device=dev) + shift) % max(n, 1)
        h_tx = base[perm]
    else:
        raise ValueError(f"Unknown tx_csi mode {mode}")
    _set(state, "h_tx", h_tx.to(state.h_rx.dtype))

    if hasattr(state, "csi_nmse"):
        _set(state, "csi_nmse", (state.h_rx - h_true).abs().square() / h_true.abs().square().clamp_min(1e-8))
    if hasattr(state, "feedback_mse"):
        _set(state, "feedback_mse", (state.h_tx - h_true).abs().square())
    return state


def token_fading_ratio(h_true: torch.Tensor, n_symbols: int, symbols_per_token: int,
                       token_rho: float, generator: torch.Generator) -> torch.Tensor:
    """Per-symbol ratio h_k / h_0 for AR(1) fading that evolves once per token.

    h_0 = h_true (the coefficient seen by the pilots). h_k = rho h_{k-1} + sqrt(1-rho^2) w_k.
    Returns a [B, n_symbols] complex tensor; multiplying the normalized transmit
    symbols by it and then by h_true reproduces h_k for every symbol of token k.
    """
    b = h_true.numel()
    n_tok = int(math.ceil(n_symbols / symbols_per_token))
    h = [h_true.reshape(-1)]
    rho = float(token_rho)
    for _ in range(1, n_tok):
        h.append(rho * h[-1] + math.sqrt(max(0.0, 1 - rho * rho)) * cnormal((b,), generator, h_true.device))
    seq = torch.stack(h, dim=1).repeat_interleave(symbols_per_token, dim=1)[:, :n_symbols]
    denom = h_true.reshape(-1, 1)
    small = denom.abs() < 1e-6
    denom = torch.where(small, torch.full_like(denom, 1e-6), denom)
    return seq / denom
