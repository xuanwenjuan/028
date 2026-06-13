import numpy as np


class UnderwaterAcousticChannel:
    def __init__(
        self,
        num_paths: int = 5,
        max_delay_spread: int = 15,
        doppler_shift: float = 0.002,
        coherence_length: int = 80,
        fading_seed: int | None = None,
    ):
        self.num_paths = num_paths
        self.max_delay_spread = max_delay_spread
        self.doppler_shift = doppler_shift
        self.coherence_length = coherence_length
        self.rng = np.random.default_rng(fading_seed)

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

    def _generate_delays(self) -> np.ndarray:
        delays = np.sort(self.rng.integers(0, self.max_delay_spread + 1, size=self.num_paths))
        delays[0] = 0
        return delays

    def _generate_power_profile(self) -> np.ndarray:
        profile = np.exp(-0.5 * np.arange(self.num_paths))
        return profile / np.sum(profile)

    def apply_rayleigh_fading(self, tx_signal: np.ndarray) -> np.ndarray:
        length = len(tx_signal)
        gains = self._generate_rayleigh_taps_block(length)
        power_profile = self._generate_power_profile()
        delays = self._generate_delays()
        rx_signal = np.zeros(length, dtype=np.float64)
        for p in range(self.num_paths):
            delayed = np.roll(tx_signal, delays[p])
            delayed[: delays[p]] = 0
            rx_signal += power_profile[p] * gains[p, :] * delayed
        return rx_signal

    def apply_doppler(self, tx_signal: np.ndarray) -> np.ndarray:
        length = len(tx_signal)
        t = np.arange(length)
        phase_shift = 2 * np.pi * self.doppler_shift * t / length
        return tx_signal * np.cos(phase_shift) - tx_signal * np.sin(phase_shift) * 0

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
        return {
            "num_paths": self.num_paths,
            "max_delay_spread": self.max_delay_spread,
            "coherence_length": self.coherence_length,
            "signal_length": signal_length,
            "paths": path_info,
        }


def impulse_response_ascii_table(ir_data: dict) -> str:
    paths = ir_data.get("paths", [])
    if not paths:
        return "(empty impulse response)"
    headers = ["Path#", "Delay(Samples)", "Delay(μs@20kHz)", "PowerWeight", "RayleighGain", "Amplitude", "Power(dB)"]
    widths = [6, 15, 18, 13, 14, 11, 11]
    hline = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    def fmt_row(cells):
        return "|" + "|".join(" " + str(c).ljust(w) for c, w in zip(cells, widths)) + "|"
    lines = [hline, fmt_row(headers), hline]
    for p in paths:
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
    lines.append(
        f"NumPaths={ir_data['num_paths']}  "
        f"MaxDelaySpread={ir_data['max_delay_spread']}samples  "
        f"CoherenceLength={ir_data['coherence_length']}samples  "
        f"SignalLength={ir_data['signal_length']}samples"
    )
    return "\n".join(lines)

