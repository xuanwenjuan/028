import numpy as np


def calculate_ber(original_bits: np.ndarray, recovered_bits: np.ndarray) -> float:
    min_len = min(len(original_bits), len(recovered_bits))
    if min_len == 0:
        return 1.0
    errors = np.sum(original_bits[:min_len] != recovered_bits[:min_len])
    return float(errors / min_len)


def calculate_snr_loss(
    tx_signal: np.ndarray,
    rx_signal: np.ndarray,
    equalized_signal: np.ndarray,
    snr_db: float,
) -> float:
    min_len = min(len(tx_signal), len(equalized_signal), len(rx_signal))
    if min_len == 0:
        return 0.0
    tx = tx_signal[:min_len]
    eq = equalized_signal[:min_len]
    rx = rx_signal[:min_len]

    eq_noise = eq - tx
    eq_noise_power = np.mean(eq_noise**2)
    signal_power = np.mean(tx**2)
    if signal_power < 1e-12:
        return 0.0
    if eq_noise_power < 1e-12:
        return 0.0

    eq_snr = 10.0 * np.log10(signal_power / eq_noise_power)
    snr_loss = snr_db - eq_snr
    return max(0.0, float(snr_loss))


def calculate_metrics(
    original_bits: np.ndarray,
    recovered_bits: np.ndarray,
    tx_signal: np.ndarray,
    rx_signal: np.ndarray,
    equalized_signal: np.ndarray,
    convergence_time: float,
    snr_db: float,
) -> dict:
    ber = calculate_ber(original_bits, recovered_bits)
    snr_loss = calculate_snr_loss(tx_signal, rx_signal, equalized_signal, snr_db)
    return {
        "ber": round(ber, 6),
        "convergence_time": round(convergence_time, 4),
        "snr_loss_db": round(snr_loss, 4),
    }
