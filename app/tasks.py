import numpy as np

from app.celery_config import celery_app
from app.database import save_simulation_record
from app.simulation.bpsk import BPSKModulator
from app.simulation.channel import UnderwaterAcousticChannel
from app.simulation.equalizer import RLSEqualizer
from app.simulation.metrics import calculate_ber, calculate_snr_loss


@celery_app.task(bind=True, name="app.tasks.run_simulation")
def run_simulation(
    self,
    text: str,
    snr_db: float = 10.0,
    num_paths: int = 5,
    max_delay_spread: int = 15,
    doppler_shift: float = 0.002,
    filter_length: int = 11,
    forgetting_factor: float = 0.99,
) -> dict:
    modulator = BPSKModulator(samples_per_symbol=8)
    tx_signal, tx_symbols, tx_bits = modulator.modulate_text(text)

    channel = UnderwaterAcousticChannel(
        num_paths=num_paths,
        max_delay_spread=max_delay_spread,
        doppler_shift=doppler_shift,
    )
    rx_signal = channel.transmit(tx_signal, snr_db=snr_db)

    n_symbols = len(tx_symbols)
    training_symbols = np.repeat(tx_symbols, modulator.samples_per_symbol)
    equalizer = RLSEqualizer(
        filter_length=filter_length,
        forgetting_factor=forgetting_factor,
    )
    eq_result = equalizer.equalize(rx_signal, training_symbols=training_symbols)

    eq_symbols = modulator.demodulate(eq_result["output"])
    eq_bits = modulator.symbols_to_bits(eq_symbols)

    ber = calculate_ber(tx_bits, eq_bits)
    snr_loss = calculate_snr_loss(tx_signal, rx_signal, eq_result["output"], snr_db)
    convergence_time = eq_result["convergence_time"]

    task_id = self.request.id
    save_simulation_record(
        task_id=task_id,
        text_length=len(text),
        snr_db=snr_db,
        ber=ber,
        convergence_time=convergence_time,
        snr_loss_db=snr_loss,
        num_paths=num_paths,
        doppler_shift=doppler_shift,
    )

    return {
        "task_id": task_id,
        "ber": round(ber, 6),
        "convergence_time": round(convergence_time, 4),
        "snr_loss_db": round(snr_loss, 4),
        "text_length": len(text),
        "num_symbols": n_symbols,
        "snr_db": snr_db,
        "num_paths": num_paths,
        "doppler_shift": doppler_shift,
    }


@celery_app.task(name="app.tasks.run_snr_sweep")
def run_snr_sweep(
    text: str,
    snr_range: list[float] | None = None,
    num_paths: int = 5,
    max_delay_spread: int = 15,
    doppler_shift: float = 0.002,
    filter_length: int = 11,
    forgetting_factor: float = 0.99,
) -> dict:
    if snr_range is None:
        snr_range = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]

    modulator = BPSKModulator(samples_per_symbol=8)
    tx_signal, tx_symbols, tx_bits = modulator.modulate_text(text)
    training_symbols = np.repeat(tx_symbols, modulator.samples_per_symbol)

    results = []
    for snr_db in snr_range:
        channel = UnderwaterAcousticChannel(
            num_paths=num_paths,
            max_delay_spread=max_delay_spread,
            doppler_shift=doppler_shift,
        )
        rx_signal = channel.transmit(tx_signal, snr_db=snr_db)

        equalizer = RLSEqualizer(
            filter_length=filter_length,
            forgetting_factor=forgetting_factor,
        )
        eq_result = equalizer.equalize(rx_signal, training_symbols=training_symbols)

        eq_symbols = modulator.demodulate(eq_result["output"])
        eq_bits = modulator.symbols_to_bits(eq_symbols)

        ber = calculate_ber(tx_bits, eq_bits)
        snr_loss = calculate_snr_loss(tx_signal, rx_signal, eq_result["output"], snr_db)

        results.append({
            "snr_db": snr_db,
            "ber": round(ber, 6),
            "convergence_time": round(eq_result["convergence_time"], 4),
            "snr_loss_db": round(snr_loss, 4),
        })

    return {
        "snr_sweep": results,
        "text_length": len(text),
        "num_paths": num_paths,
        "doppler_shift": doppler_shift,
    }
