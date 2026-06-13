import numpy as np


class UnderwaterAcousticChannel:
    def __init__(
        self,
        num_paths: int = 5,
        max_delay_spread: int = 15,
        doppler_shift: float = 0.002,
        coherence_length: int = 80,
        fading_seed: int | None = None,
        turbulence_enabled: bool = False,
        turbulence_strength: float = 0.5,
        phase_jitter_std: float = 0.08,
        delay_jitter_std: float = 0.3,
        doppler_spread: float = 0.0005,
    ):
        self.num_paths = num_paths
        self.max_delay_spread = max_delay_spread
        self.doppler_shift = doppler_shift
        self.coherence_length = coherence_length
        self.rng = np.random.default_rng(fading_seed)

        self.turbulence_enabled = turbulence_enabled
        self.turbulence_strength = turbulence_strength
        self.phase_jitter_std = phase_jitter_std
        self.delay_jitter_std = delay_jitter_std
        self.doppler_spread = doppler_spread

        self._cached_delays = None
        self._cached_power_profile = None

    def _generate_delays(self, regenerate: bool = False) -> np.ndarray:
        if self._cached_delays is not None and not regenerate:
            return self._cached_delays
        delays = np.sort(self.rng.integers(0, self.max_delay_spread + 1, size=self.num_paths))
        delays[0] = 0
        self._cached_delays = delays
        return delays

    def _generate_power_profile(self, regenerate: bool = False) -> np.ndarray:
        if self._cached_power_profile is not None and not regenerate:
            return self._cached_power_profile
        profile = np.exp(-0.5 * np.arange(self.num_paths))
        self._cached_power_profile = profile / np.sum(profile)
        return self._cached_power_profile

    def _generate_rayleigh_taps_block(self, length: int) -> np.ndarray:
        n_blocks = int(np.ceil(length / self.coherence_length))
        gains_per_block = np.zeros((self.num_paths, n_blocks))
        for p in range(self.num_paths):
            real_part = self.rng.rayleigh(scale=1.0, size=n_blocks)
            imag_part = self.rng.rayleigh(scale=1.0, size=n_blocks)
            gains_per_block[p, :] = np.sqrt(real_part**2 + imag_part**2)
        total_power = np.sum(gains_per_block**2, axis=0, keepdims=True)
        gains_per_block = gains_per_block / np.sqrt(total_power + 1e-12)
        block_indices = np.arange(length) // self.coherence_length
        gains = gains_per_block[:, block_indices]
        return gains

    def _generate_phase_jitter(self, length: int) -> np.ndarray:
        """Generate per-path phase jitter via Brownian motion (Wiener process).
        Each path's phase evolves as dphi ~ N(0, phase_jitter_std) per sample.
        This models the integrated effect of turbulent refractive index fluctuations."""
        phase_drift = np.zeros((self.num_paths, length), dtype=np.float64)
        for p in range(self.num_paths):
            increments = self.rng.normal(0, self.phase_jitter_std, size=length)
            phase_drift[p, :] = np.cumsum(increments)
        return phase_drift

    def _generate_delay_fluctuations(self, length: int) -> np.ndarray:
        """Generate per-path delay fluctuations (fractional sample).
        Models small-scale path-length variations from turbulent eddies."""
        smooth_len = max(5, self.coherence_length // 4)
        delay_fluct = np.zeros((self.num_paths, length), dtype=np.float64)
        for p in range(self.num_paths):
            raw = self.rng.normal(0, self.delay_jitter_std, size=length + smooth_len)
            kernel = np.ones(smooth_len) / smooth_len
            smoothed = np.convolve(raw, kernel, mode="valid")[:length]
            delay_fluct[p, :] = smoothed
        return delay_fluct

    def _generate_turbulence_amplitude_fluct(self, length: int) -> np.ndarray:
        """Generate turbulence-induced amplitude fluctuations using Kolmogorov f^(-5/3) spectrum.
        Physical model: acoustic intensity scintillation from sound-speed perturbations."""
        amp_fluct = np.zeros((self.num_paths, length), dtype=np.float64)
        for p in range(self.num_paths):
            white = self.rng.normal(0, 1, size=length)
            f = np.fft.fftfreq(length)
            spectrum = np.zeros_like(f)
            positive = np.abs(f) > 1.0 / length
            spectrum[positive] = np.abs(f[positive]) ** (-5.0 / 6.0)
            spectrum[0] = 0.0
            spectrum = spectrum / (np.sqrt(np.mean(spectrum**2)) + 1e-12)
            colored = np.fft.ifft(np.fft.fft(white) * spectrum).real
            colored = colored / (np.std(colored) + 1e-12)
            amp_fluct[p, :] = 1.0 + self.turbulence_strength * colored
        return np.clip(amp_fluct, 0.1, 3.0)

    def _generate_doppler_spread_phase(self, length: int) -> np.ndarray:
        """Generate time-varying Doppler phase per path.
        Sum of constant shift + random walk (Brownian) for spread effect."""
        doppler_phase = np.zeros((self.num_paths, length), dtype=np.float64)
        t = np.arange(length)
        for p in range(self.num_paths):
            path_shift = self.doppler_shift * (1.0 + self.rng.normal(0, 0.3))
            base_phase = 2.0 * np.pi * path_shift * t / length
            spread_increments = self.rng.normal(0, self.doppler_spread * 2.0 * np.pi / length, size=length)
            spread_phase = np.cumsum(spread_increments)
            doppler_phase[p, :] = base_phase + spread_phase
        return doppler_phase

    def apply_rayleigh_fading(self, tx_signal: np.ndarray) -> np.ndarray:
        length = len(tx_signal)
        gains = self._generate_rayleigh_taps_block(length)
        power_profile = self._generate_power_profile()
        delays = self._generate_delays()

        if self.turbulence_enabled:
            phase_jitter = self._generate_phase_jitter(length)
            amp_fluct = self._generate_turbulence_amplitude_fluct(length)
            doppler_phase = self._generate_doppler_spread_phase(length)
            delay_fluct = self._generate_delay_fluctuations(length)
        else:
            phase_jitter = None
            amp_fluct = None
            doppler_phase = None
            delay_fluct = None

        rx_signal = np.zeros(length, dtype=np.float64)

        for p in range(self.num_paths):
            d = delays[p]
            if delay_fluct is not None:
                frac_delay = delay_fluct[p, :]
                base_delayed = np.roll(tx_signal, d)
                base_delayed[:d] = 0.0
                next_delayed = np.roll(tx_signal, d + 1)
                next_delayed[: d + 1] = 0.0
                alpha = np.clip(frac_delay, -0.5, 0.5)
                delayed = base_delayed + alpha * (next_delayed - base_delayed)
            else:
                delayed = np.roll(tx_signal, d)
                delayed[:d] = 0.0

            path_gain = power_profile[p] * gains[p, :]

            if amp_fluct is not None:
                path_gain = path_gain * amp_fluct[p, :]

            if phase_jitter is not None and doppler_phase is not None:
                total_phase = phase_jitter[p, :] + doppler_phase[p, :]
                path_signal = path_gain * delayed * np.cos(total_phase)
            elif doppler_phase is not None:
                path_signal = path_gain * delayed * np.cos(doppler_phase[p, :])
            else:
                path_signal = path_gain * delayed

            rx_signal += path_signal

        return rx_signal

    def apply_awgn(self, signal: np.ndarray, snr_db: float) -> np.ndarray:
        signal_power = np.mean(signal**2)
        if signal_power < 1e-12:
            signal_power = 1e-12
        snr_linear = 10.0 ** (snr_db / 10.0)
        noise_power = signal_power / snr_linear
        noise = self.rng.normal(0, np.sqrt(noise_power), size=len(signal))
        return signal + noise

    def transmit(self, tx_signal: np.ndarray, snr_db: float = 10.0) -> np.ndarray:
        faded = self.apply_rayleigh_fading(tx_signal)
        noisy = self.apply_awgn(faded, snr_db)
        return noisy

    def compute_turbulence_statistics(self, signal_length: int = 2048) -> dict:
        """Compute physical turbulence statistics for reporting."""
        if not self.turbulence_enabled:
            return {
                "turbulence_enabled": False,
                "phase_jitter_std_rad": 0.0,
                "phase_jitter_std_deg": 0.0,
                "amplitude_scintillation_index": 0.0,
                "doppler_spread_normalized": 0.0,
                "delay_jitter_std_samples": 0.0,
                "coherence_time_samples": self.coherence_length,
                "spectral_broadening_hz_at_20khz": 0.0,
            }

        phase_jitter = self._generate_phase_jitter(signal_length)
        amp_fluct = self._generate_turbulence_amplitude_fluct(signal_length)

        phase_increments = np.diff(phase_jitter, axis=1)
        phase_std_per_sample = float(np.mean(np.std(phase_increments, axis=1)))

        scintillation = float(np.mean(np.std(amp_fluct, axis=1) / np.mean(amp_fluct, axis=1)))

        delay_std = float(self.delay_jitter_std)

        coherence_time = max(1, int(1.0 / (phase_std_per_sample + 1e-12) / 6.0))
        coherence_time = min(coherence_time, signal_length)

        spectral_broadening = phase_std_per_sample * 20000.0 / (2.0 * np.pi)

        return {
            "turbulence_enabled": True,
            "turbulence_strength": self.turbulence_strength,
            "phase_jitter_std_rad": round(phase_std_per_sample, 6),
            "phase_jitter_std_deg": round(phase_std_per_sample * 180.0 / np.pi, 4),
            "amplitude_scintillation_index": round(scintillation, 6),
            "doppler_spread_normalized": self.doppler_spread,
            "doppler_spread_hz_at_20khz": round(self.doppler_spread * 20000.0, 4),
            "delay_jitter_std_samples": round(delay_std, 4),
            "delay_jitter_std_us_at_20khz": round(delay_std * 50.0, 4),
            "coherence_time_samples": int(coherence_time),
            "coherence_time_us_at_20khz": round(coherence_time * 50.0, 2),
            "spectral_broadening_hz_at_20khz": round(spectral_broadening, 4),
        }

    def get_impulse_response(self, signal_length: int = 1024) -> dict:
        delays = self._generate_delays()
        power_profile = self._generate_power_profile()
        gains = self._generate_rayleigh_taps_block(signal_length)
        avg_gains = np.mean(gains, axis=1)

        path_info = []
        for p in range(self.num_paths):
            amplitude = float(power_profile[p] * avg_gains[p])
            path_info.append({
                "path_index": p + 1,
                "delay_samples": int(delays[p]),
                "power_weight": round(float(power_profile[p]), 6),
                "rayleigh_gain_avg": round(float(avg_gains[p]), 6),
                "combined_amplitude": round(amplitude, 6),
                "power_db": round(10.0 * np.log10(max(amplitude**2, 1e-12)), 4),
            })

        turbulence_stats = self.compute_turbulence_statistics(signal_length=signal_length)

        return {
            "num_paths": self.num_paths,
            "max_delay_spread": self.max_delay_spread,
            "coherence_length": self.coherence_length,
            "signal_length": signal_length,
            "doppler_shift": self.doppler_shift,
            "paths": path_info,
            "turbulence": turbulence_stats,
        }


def impulse_response_ascii_table(ir_data: dict) -> str:
    paths = ir_data.get("paths", [])
    if not paths:
        return "(empty impulse response)"

    turbulence = ir_data.get("turbulence", {})
    turb_enabled = turbulence.get("turbulence_enabled", False)

    if turb_enabled:
        headers = ["Path#", "Delay(ms@20kHz)", "PowerWt", "RayleighG", "Amp", "Pwr(dB)"]
        widths = [6, 16, 10, 11, 9, 10]
    else:
        headers = ["Path#", "Delay(Samples)", "Delay(μs@20kHz)", "PowerWeight", "RayleighGain", "Amplitude", "Power(dB)"]
        widths = [6, 15, 18, 13, 14, 11, 11]

    hline = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def fmt_row(cells):
        return "|" + "|".join(" " + str(c).ljust(w) for c, w in zip(cells, widths)) + "|"

    lines = [hline, fmt_row(headers), hline]

    for p in paths:
        if turb_enabled:
            delay_us = p["delay_samples"] * 50
            row = [
                p["path_index"],
                f"{p['delay_samples']}samp / {delay_us}μs",
                f"{p['power_weight']:.4f}",
                f"{p['rayleigh_gain_avg']:.4f}",
                f"{p['combined_amplitude']:.4f}",
                f"{p['power_db']:.3f}",
            ]
        else:
            delay_us = p["delay_samples"] * 50
            row = [
                p["path_index"],
                p["delay_samples"],
                f"{delay_us}",
                f"{p['power_weight']:.6f}",
                f"{p['rayleigh_gain_avg']:.6f}",
                f"{p['combined_amplitude']:.6f}",
                f"{p['power_db']:.3f}",
            ]
        lines.append(fmt_row(row))

    lines.append(hline)

    summary_parts = [
        f"Paths={ir_data['num_paths']}",
        f"MaxDelay={ir_data['max_delay_spread']}samp",
        f"CoherenceLen={ir_data['coherence_length']}samp",
        f"DopplerShift={ir_data.get('doppler_shift', 0):.5f}",
    ]
    lines.append("  ".join(summary_parts))

    if turb_enabled:
        turb_hline = "+" + "-" * 66 + "+"
        lines.append("")
        lines.append(turb_hline)
        lines.append(f"| {'OCEAN TURBULENCE STATISTICS (Kolmogorov f^-5/3 model)':^64} |")
        lines.append(turb_hline)
        lines.append(f"|  Turbulence Strength (σ_I)       = {turbulence.get('turbulence_strength', 0):.3f}   {'':<37}|")
        lines.append(f"|  Phase Jitter per sample         = {turbulence.get('phase_jitter_std_rad', 0):.5f} rad  ({turbulence.get('phase_jitter_std_deg', 0):.3f}°)   |")
        lines.append(f"|  Amplitude Scintillation Index   = {turbulence.get('amplitude_scintillation_index', 0):.5f}   {'':<37}|")
        lines.append(f"|  Doppler Spread (20kHz ref)      = {turbulence.get('doppler_spread_hz_at_20khz', 0):.3f} Hz   {'':<34}|")
        lines.append(f"|  Delay Jitter (fractional samp)  = {turbulence.get('delay_jitter_std_samples', 0):.4f} samp ({turbulence.get('delay_jitter_std_us_at_20khz', 0):.3f}μs)  |")
        lines.append(f"|  Channel Coherence Time          = {turbulence.get('coherence_time_samples', 0):5d} samp ({turbulence.get('coherence_time_us_at_20khz', 0):.1f}μs)   |")
        lines.append(f"|  Spectral Broadening (20kHz ref) = {turbulence.get('spectral_broadening_hz_at_20khz', 0):.3f} Hz   {'':<34}|")
        lines.append(turb_hline)

    return "\n".join(lines)
