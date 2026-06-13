import gc

import numpy as np

from app.celery_config import celery_app
from app.database import save_simulation_record
from app.simulation.bpsk import BPSKModulator
from app.simulation.channel import UnderwaterAcousticChannel
from app.simulation.equalizer import RLSEqualizer
from app.simulation.metrics import calculate_ber, calculate_snr_loss
from app.simulation.channel_coding import ConvolutionalCoder
from app.storage import upload_simulation_result


def _run_single_pipeline(
    text: str,
    snr_db: float,
    num_paths: int,
    max_delay_spread: int,
    doppler_shift: float,
    filter_length: int,
    forgetting_factor: float,
    use_channel_coding: bool = False,
    adaptive_lambda: bool = True,
    turbulence_enabled: bool = False,
    turbulence_strength: float = 0.5,
    phase_jitter_std: float = 0.08,
    delay_jitter_std: float = 0.3,
    doppler_spread: float = 0.0005,
    return_turbulence_stats: bool = False,
) -> dict:
    modulator = BPSKModulator(samples_per_symbol=8)

    if use_channel_coding:
        coder = ConvolutionalCoder(constraint_length=7)
        original_bits = modulator.text_to_bits(text)
        coded_bits = coder.encode(original_bits)
        tx_symbols = modulator.bits_to_symbols(coded_bits)
        tx_signal = modulator.modulate(tx_symbols)
        del coded_bits
    else:
        tx_signal, tx_symbols, original_bits = modulator.modulate_text(text)

    channel = UnderwaterAcousticChannel(
        num_paths=num_paths,
        max_delay_spread=max_delay_spread,
        doppler_shift=doppler_shift,
        turbulence_enabled=turbulence_enabled,
        turbulence_strength=turbulence_strength,
        phase_jitter_std=phase_jitter_std,
        delay_jitter_std=delay_jitter_std,
        doppler_spread=doppler_spread,
    )
    rx_signal = channel.transmit(tx_signal, snr_db=snr_db)

    training_symbols = np.repeat(tx_symbols, modulator.samples_per_symbol)
    equalizer = RLSEqualizer(
        filter_length=filter_length,
        forgetting_factor=forgetting_factor,
        adaptive_lambda=adaptive_lambda,
    )
    eq_result = equalizer.equalize(rx_signal, training_symbols=training_symbols)

    eq_symbols = modulator.demodulate(eq_result["output"])
    eq_bits_raw = modulator.symbols_to_bits(eq_symbols)

    if use_channel_coding:
        eq_soft = (eq_symbols + 1.0) / 2.0
        decoded_bits, _ = coder.decode(eq_soft)
        min_len = min(len(original_bits), len(decoded_bits))
        ber = float(np.sum(original_bits[:min_len] != decoded_bits[:min_len]) / min_len) if min_len > 0 else 1.0
        del decoded_bits, coder
    else:
        ber = calculate_ber(original_bits, eq_bits_raw)

    snr_loss = calculate_snr_loss(tx_signal, rx_signal, eq_result["output"], snr_db)
    convergence_time = eq_result["convergence_time"]

    turb_stats = None
    if return_turbulence_stats:
        turb_stats = channel.compute_turbulence_statistics(signal_length=len(tx_signal))

    del tx_signal, rx_signal, training_symbols
    del eq_result, eq_symbols, eq_bits_raw, original_bits
    del tx_symbols, channel, equalizer, modulator

    result = {
        "ber": round(ber, 6),
        "convergence_time": round(convergence_time, 4),
        "snr_loss_db": round(snr_loss, 4),
        "num_symbols": 0,
    }
    if turb_stats is not None:
        result["turbulence_stats"] = turb_stats

    return result


@celery_app.task(bind=True, name="app.tasks.run_simulation")
def run_simulation(
    self,
    text: str,
    snr_db: float = 10.0,
    num_paths: int = 5,
    max_delay_spread: int = 15,
    doppler_shift: float = 0.002,
    filter_length: int = 11,
    forgetting_factor: float = 0.998,
    use_channel_coding: bool = False,
    adaptive_lambda: bool = True,
    turbulence_enabled: bool = False,
    turbulence_strength: float = 0.5,
    phase_jitter_std: float = 0.08,
    delay_jitter_std: float = 0.3,
    doppler_spread: float = 0.0005,
) -> dict:
    uncoded_result = _run_single_pipeline(
        text, snr_db, num_paths, max_delay_spread, doppler_shift,
        filter_length, forgetting_factor, use_channel_coding=False,
        adaptive_lambda=adaptive_lambda,
        turbulence_enabled=turbulence_enabled,
        turbulence_strength=turbulence_strength,
        phase_jitter_std=phase_jitter_std,
        delay_jitter_std=delay_jitter_std,
        doppler_spread=doppler_spread,
        return_turbulence_stats=True,
    )

    result = {
        "task_id": self.request.id,
        "ber": uncoded_result["ber"],
        "convergence_time": uncoded_result["convergence_time"],
        "snr_loss_db": uncoded_result["snr_loss_db"],
        "text_length": len(text),
        "num_symbols": uncoded_result["num_symbols"],
        "snr_db": snr_db,
        "num_paths": num_paths,
        "doppler_shift": doppler_shift,
        "use_channel_coding": use_channel_coding,
        "turbulence_enabled": turbulence_enabled,
    }
    if "turbulence_stats" in uncoded_result:
        result["turbulence_stats"] = uncoded_result["turbulence_stats"]
    del uncoded_result

    if use_channel_coding:
        coded_result = _run_single_pipeline(
            text, snr_db, num_paths, max_delay_spread, doppler_shift,
            filter_length, forgetting_factor, use_channel_coding=True,
            adaptive_lambda=adaptive_lambda,
            turbulence_enabled=turbulence_enabled,
            turbulence_strength=turbulence_strength,
            phase_jitter_std=phase_jitter_std,
            delay_jitter_std=delay_jitter_std,
            doppler_spread=doppler_spread,
        )
        result["coded_ber"] = coded_result["ber"]
        result["coded_convergence_time"] = coded_result["convergence_time"]
        result["coded_snr_loss_db"] = coded_result["snr_loss_db"]
        result["coded_num_symbols"] = coded_result["num_symbols"]
        result["ber_improvement_db"] = round(
            10.0 * np.log10(result["ber"] / max(coded_result["ber"], 1e-10)), 4
        ) if result["ber"] > 0 and coded_result["ber"] > 0 else 0.0
        del coded_result

    save_simulation_record(
        task_id=self.request.id,
        text_length=len(text),
        snr_db=snr_db,
        ber=result["ber"],
        convergence_time=result["convergence_time"],
        snr_loss_db=result["snr_loss_db"],
        num_paths=num_paths,
        doppler_shift=doppler_shift,
    )

    minio_object = upload_simulation_result(
        task_id=self.request.id,
        result=result,
        metadata={
            "text_length": str(len(text)),
            "snr_db": str(snr_db),
            "num_paths": str(num_paths),
            "ber": str(result["ber"]),
            "use_channel_coding": str(use_channel_coding),
            "turbulence_enabled": str(turbulence_enabled),
        },
    )
    if minio_object:
        result["minio_object"] = minio_object

    gc.collect()
    return result


@celery_app.task(name="app.tasks.run_snr_sweep")
def run_snr_sweep(
    text: str,
    snr_range: list[float] | None = None,
    num_paths: int = 5,
    max_delay_spread: int = 15,
    doppler_shift: float = 0.002,
    filter_length: int = 11,
    forgetting_factor: float = 0.998,
    use_channel_coding: bool = False,
    adaptive_lambda: bool = True,
    turbulence_enabled: bool = False,
    turbulence_strength: float = 0.5,
    phase_jitter_std: float = 0.08,
    delay_jitter_std: float = 0.3,
    doppler_spread: float = 0.0005,
    compare_no_turbulence: bool = False,
) -> dict:
    if snr_range is None:
        snr_range = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]

    def _run_sweep(
        tur_enabled: bool,
    ) -> list[dict]:
        modulator = BPSKModulator(samples_per_symbol=8)
        original_bits = modulator.text_to_bits(text)
        tx_symbols_uncoded = modulator.bits_to_symbols(original_bits)
        tx_signal_uncoded = modulator.modulate(tx_symbols_uncoded)
        training_uncoded = np.repeat(tx_symbols_uncoded, modulator.samples_per_symbol)

        coder = None
        tx_signal_coded = None
        training_coded = None
        if use_channel_coding:
            coder = ConvolutionalCoder(constraint_length=7)
            coded_bits = coder.encode(original_bits)
            tx_symbols_coded = modulator.bits_to_symbols(coded_bits)
            tx_signal_coded = modulator.modulate(tx_symbols_coded)
            training_coded = np.repeat(tx_symbols_coded, modulator.samples_per_symbol)
            del coded_bits, tx_symbols_coded

        sweep_results = []
        for snr_db in snr_range:
            channel = UnderwaterAcousticChannel(
                num_paths=num_paths,
                max_delay_spread=max_delay_spread,
                doppler_shift=doppler_shift,
                turbulence_enabled=tur_enabled,
                turbulence_strength=turbulence_strength,
                phase_jitter_std=phase_jitter_std,
                delay_jitter_std=delay_jitter_std,
                doppler_spread=doppler_spread,
            )
            rx_uncoded = channel.transmit(tx_signal_uncoded, snr_db=snr_db)
            eq_uncoded = RLSEqualizer(filter_length, forgetting_factor, adaptive_lambda=adaptive_lambda).equalize(rx_uncoded, training_symbols=training_uncoded)
            eq_symbols_uncoded = modulator.demodulate(eq_uncoded["output"])
            eq_bits_uncoded = modulator.symbols_to_bits(eq_symbols_uncoded)
            ber_uncoded = calculate_ber(original_bits, eq_bits_uncoded)
            snr_loss_uncoded = calculate_snr_loss(tx_signal_uncoded, rx_uncoded, eq_uncoded["output"], snr_db)

            entry = {
                "snr_db": snr_db,
                "ber": round(ber_uncoded, 6),
                "convergence_time": round(eq_uncoded["convergence_time"], 4),
                "snr_loss_db": round(snr_loss_uncoded, 4),
            }

            del rx_uncoded, eq_uncoded, eq_symbols_uncoded, eq_bits_uncoded

            if use_channel_coding and coder and tx_signal_coded is not None:
                rx_coded = channel.transmit(tx_signal_coded, snr_db=snr_db)
                eq_coded = RLSEqualizer(filter_length, forgetting_factor, adaptive_lambda=adaptive_lambda).equalize(rx_coded, training_symbols=training_coded)
                eq_symbols_coded = modulator.demodulate(eq_coded["output"])
                eq_soft = (eq_symbols_coded + 1.0) / 2.0
                decoded_bits, _ = coder.decode(eq_soft)
                min_len = min(len(original_bits), len(decoded_bits))
                ber_coded = float(np.sum(original_bits[:min_len] != decoded_bits[:min_len]) / min_len) if min_len > 0 else 1.0
                snr_loss_coded = calculate_snr_loss(tx_signal_coded, rx_coded, eq_coded["output"], snr_db)
                entry["coded_ber"] = round(ber_coded, 6)
                entry["coded_convergence_time"] = round(eq_coded["convergence_time"], 4)
                entry["coded_snr_loss_db"] = round(snr_loss_coded, 4)
                if ber_uncoded > 0 and ber_coded > 0:
                    entry["ber_improvement_db"] = round(10.0 * np.log10(ber_uncoded / ber_coded), 4)
                else:
                    entry["ber_improvement_db"] = 0.0
                del rx_coded, eq_coded, eq_symbols_coded, eq_soft, decoded_bits

            del channel
            sweep_results.append(entry)

        del tx_signal_uncoded, tx_signal_coded, training_uncoded, training_coded
        del original_bits, tx_symbols_uncoded, coder, modulator

        return sweep_results

    main_sweep = _run_sweep(turbulence_enabled)

    baseline_sweep = None
    if compare_no_turbulence and turbulence_enabled:
        baseline_sweep = _run_sweep(False)

    turb_stats = None
    if turbulence_enabled:
        temp_channel = UnderwaterAcousticChannel(
            num_paths=num_paths,
            max_delay_spread=max_delay_spread,
            doppler_shift=doppler_shift,
            turbulence_enabled=turbulence_enabled,
            turbulence_strength=turbulence_strength,
            phase_jitter_std=phase_jitter_std,
            delay_jitter_std=delay_jitter_std,
            doppler_spread=doppler_spread,
        )
        turb_stats = temp_channel.compute_turbulence_statistics(signal_length=2048)
        del temp_channel

    gc.collect()

    result = {
        "snr_sweep": main_sweep,
        "text_length": len(text),
        "num_paths": num_paths,
        "doppler_shift": doppler_shift,
        "use_channel_coding": use_channel_coding,
        "turbulence_enabled": turbulence_enabled,
    }
    if baseline_sweep is not None:
        result["baseline_sweep_no_turbulence"] = baseline_sweep
    if turb_stats is not None:
        result["turbulence_stats"] = turb_stats

    return result
