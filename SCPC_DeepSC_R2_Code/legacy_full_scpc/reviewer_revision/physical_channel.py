from __future__ import annotations

from dataclasses import dataclass

import torch

from reviewer_revision.config import ChannelConfig


@dataclass
class ChannelState:
    h_true: torch.Tensor
    h_rx: torch.Tensor
    h_tx: torch.Tensor
    nominal_snr_db: torch.Tensor
    effective_snr_db: torch.Tensor
    csi_nmse: torch.Tensor
    feedback_mse: torch.Tensor
    noise_std: torch.Tensor


@dataclass
class ChannelObservation:
    equalized_signal: torch.Tensor
    transmitted_signal: torch.Tensor
    state: ChannelState
    tx_power: torch.Tensor
    rx_power: torch.Tensor
    channel_uses: int

    @property
    def h_true(self) -> torch.Tensor:
        return self.state.h_true

    @property
    def h_rx(self) -> torch.Tensor:
        return self.state.h_rx

    @property
    def h_tx(self) -> torch.Tensor:
        return self.state.h_tx

    @property
    def nominal_snr_db(self) -> torch.Tensor:
        return self.state.nominal_snr_db

    @property
    def effective_snr_db(self) -> torch.Tensor:
        return self.state.effective_snr_db

    @property
    def csi_nmse(self) -> torch.Tensor:
        return self.state.csi_nmse

    @property
    def feedback_mse(self) -> torch.Tensor:
        return self.state.feedback_mse

    def detached_diagnostics(self) -> dict[str, torch.Tensor | int]:
        return {
            "tx_power": self.tx_power.detach(),
            "rx_power": self.rx_power.detach(),
            "csi_nmse": self.csi_nmse.detach(),
            "feedback_mse": self.feedback_mse.detach(),
            "effective_snr_db": self.effective_snr_db.detach(),
            "channel_uses": self.channel_uses,
        }


def normalize_complex_power(
    x: torch.Tensor,
    target_power: float = 1.0,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize every sentence to the same average complex-symbol power."""
    if x.size(-1) % 2 != 0:
        raise ValueError("The channel-encoder output dimension must be even")
    shape = x.shape
    xc = torch.view_as_complex(x.reshape(shape[0], -1, 2).contiguous())
    power = xc.abs().square().mean(dim=1, keepdim=True).clamp_min(eps)
    target = torch.as_tensor(target_power, device=x.device, dtype=x.dtype)
    gain = torch.sqrt(target / power)
    xc_norm = xc * gain
    out = torch.view_as_real(xc_norm).reshape(shape)
    actual = xc_norm.abs().square().mean(dim=1)
    return out, actual


class PilotAidedBlockFadingChannel:
    """SISO complex block-fading channel with causal CSI acquisition.

    One fading coefficient is drawn per sentence. Receiver CSI is estimated
    from repeated unit pilots. Transmitter CSI is a delayed and quantized
    version of the receiver estimate. The state can be sampled before semantic
    protection, which makes the transmitter adaptation path causal and explicit.
    """

    def __init__(self, config: ChannelConfig) -> None:
        config.validate()
        self.config = config

    @staticmethod
    def _as_batch_snr(
        snr_db: float | torch.Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        value = torch.as_tensor(snr_db, device=device, dtype=dtype).reshape(-1)
        if value.numel() == 1:
            value = value.expand(batch_size)
        if value.numel() != batch_size:
            raise ValueError("snr_db must be scalar or have one value per sample")
        return value

    def _sample_fading(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        cdtype = (
            torch.complex64
            if dtype in {torch.float16, torch.float32, torch.bfloat16}
            else torch.complex128
        )
        if self.config.channel == "AWGN":
            return torch.ones(batch_size, device=device, dtype=cdtype)

        real = torch.randn(batch_size, device=device, dtype=dtype)
        imag = torch.randn(batch_size, device=device, dtype=dtype)
        diffuse = torch.complex(real, imag) / (2.0**0.5)
        if self.config.channel == "Rayleigh":
            return diffuse.to(cdtype)

        k = float(self.config.rician_k)
        los = torch.ones(batch_size, device=device, dtype=cdtype)
        return (
            ((k / (k + 1.0)) ** 0.5) * los
            + ((1.0 / (k + 1.0)) ** 0.5) * diffuse.to(cdtype)
        )

    @staticmethod
    def _complex_noise(
        shape: torch.Size,
        sigma: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        real = torch.randn(shape, device=device, dtype=dtype)
        imag = torch.randn(shape, device=device, dtype=dtype)
        view_shape = (-1,) + (1,) * (len(shape) - 1)
        return torch.complex(real, imag) * sigma.reshape(view_shape)

    def _estimate_from_pilots(
        self,
        h: torch.Tensor,
        sigma: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        batch_size = h.numel()
        n_p = self.config.pilot_symbols
        noise = self._complex_noise(
            torch.Size([batch_size, n_p]), sigma, h.device, dtype
        )
        return (h.unsqueeze(1) + noise).mean(dim=1)

    @staticmethod
    def _quantize(value: torch.Tensor, bits: int, clip: float = 2.5) -> torch.Tensor:
        if bits <= 0:
            return torch.zeros_like(value)
        levels = max(2, 2**bits)
        step = (2.0 * clip) / (levels - 1)
        real = torch.clamp(value.real, -clip, clip)
        imag = torch.clamp(value.imag, -clip, clip)
        real_q = torch.round((real + clip) / step) * step - clip
        imag_q = torch.round((imag + clip) / step) * step - clip
        return torch.complex(real_q, imag_q)

    def _fading_mean_and_diffuse_std(self) -> tuple[float, float]:
        """Return (LOS mean, diffuse std) of the fading distribution."""
        if self.config.channel == "AWGN":
            return 1.0, 0.0
        if self.config.channel == "Rayleigh":
            return 0.0, 1.0
        k = float(self.config.rician_k)
        return (k / (k + 1.0)) ** 0.5, (1.0 / (k + 1.0)) ** 0.5

    def _diffuse_innovation(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        cdtype = (
            torch.complex64
            if dtype in {torch.float16, torch.float32, torch.bfloat16}
            else torch.complex128
        )
        real = torch.randn(batch_size, device=device, dtype=dtype)
        imag = torch.randn(batch_size, device=device, dtype=dtype)
        return (torch.complex(real, imag) / (2.0**0.5)).to(cdtype)

    def _feedback_csi(
        self,
        h_hat: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.config.csi_mode == "none":
            return torch.zeros_like(h_hat)
        if self.config.csi_mode == "perfect":
            return h_hat

        delay = self.config.feedback_delay
        if delay > 0:
            # Mean-preserving Gauss-Markov aging applied to the diffuse
            # component only. The LOS mean is deterministic and does not age;
            # the innovation is zero-mean with the diffuse variance. This
            # keeps E[h_tx] equal to the fading mean for AWGN/Rician and
            # matches the standard first-order aging model for Rayleigh.
            rho = float(self.config.temporal_rho) ** delay
            mean, diffuse_std = self._fading_mean_and_diffuse_std()
            innovation = self._diffuse_innovation(h_hat.numel(), h_hat.device, dtype)
            delayed = (
                mean
                + rho * (h_hat - mean)
                + ((1.0 - rho**2) ** 0.5) * diffuse_std * innovation
            )
        else:
            delayed = h_hat
        return self._quantize(delayed, self.config.feedback_bits)

    def sample_state(
        self,
        batch_size: int,
        snr_db: float | torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> ChannelState:
        snr = self._as_batch_snr(snr_db, batch_size, device, dtype)
        snr_linear = torch.pow(
            torch.tensor(10.0, device=device, dtype=dtype), snr / 10.0
        )
        sigma = torch.sqrt(
            torch.tensor(self.config.target_power, device=device, dtype=dtype)
            / (2.0 * snr_linear)
        )
        h_true = self._sample_fading(batch_size, device, dtype)
        h_rx = (
            h_true
            if self.config.csi_mode == "perfect"
            else self._estimate_from_pilots(h_true, sigma, dtype)
        )
        h_tx = self._feedback_csi(h_rx, dtype)
        csi_nmse = (h_rx - h_true).abs().square() / h_true.abs().square().clamp_min(1e-8)
        feedback_mse = (h_tx - h_true).abs().square()
        effective_snr = snr_linear * h_true.abs().square()
        effective_snr_db = 10.0 * torch.log10(effective_snr.clamp_min(1e-12))
        return ChannelState(
            h_true=h_true,
            h_rx=h_rx,
            h_tx=h_tx,
            nominal_snr_db=snr,
            effective_snr_db=effective_snr_db,
            csi_nmse=csi_nmse,
            feedback_mse=feedback_mse,
            noise_std=sigma,
        )

    def transmit(
        self,
        channel_encoder_output: torch.Tensor,
        state: ChannelState,
    ) -> ChannelObservation:
        shape = channel_encoder_output.shape
        if len(shape) != 3 or shape[-1] % 2 != 0:
            raise ValueError("Expected [B, T, D] with an even D")
        batch_size = shape[0]
        if state.h_true.numel() != batch_size:
            raise ValueError("Channel state batch size mismatch")

        tx, tx_power = normalize_complex_power(
            channel_encoder_output, self.config.target_power
        )
        tx_complex = torch.view_as_complex(
            tx.reshape(batch_size, -1, 2).contiguous()
        )
        noise = self._complex_noise(
            tx_complex.shape,
            state.noise_std,
            tx.device,
            tx.dtype,
        )
        received = state.h_true.unsqueeze(1) * tx_complex + noise
        rx_power = received.abs().square().mean(dim=1)

        denom = state.h_rx.abs().square() + self.config.equalizer_eps
        equalized = (
            received * state.h_rx.conj().unsqueeze(1) / denom.unsqueeze(1)
        )
        equalized_real = torch.view_as_real(equalized).reshape(shape)
        return ChannelObservation(
            equalized_signal=equalized_real,
            transmitted_signal=tx,
            state=state,
            tx_power=tx_power,
            rx_power=rx_power,
            channel_uses=tx_complex.size(1),
        )

    def __call__(
        self,
        channel_encoder_output: torch.Tensor,
        snr_db: float | torch.Tensor,
    ) -> ChannelObservation:
        state = self.sample_state(
            channel_encoder_output.size(0),
            snr_db,
            channel_encoder_output.device,
            channel_encoder_output.dtype,
        )
        return self.transmit(channel_encoder_output, state)
