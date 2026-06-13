from fastapi import APIRouter, HTTPException, Query

from app.models import (
    ChannelImpulseRequest,
    SimulationRequest,
    SimulationResponse,
    SimulationResult,
    SnrSweepRequest,
    SnrSweepResponse,
)
from app.tasks import run_simulation, run_snr_sweep

router = APIRouter(prefix="/api/v1", tags=["simulation"])


@router.post("/simulate", response_model=SimulationResponse)
def submit_simulation(req: SimulationRequest):
    task = run_simulation.delay(
        text=req.text,
        snr_db=req.snr_db,
        num_paths=req.num_paths,
        max_delay_spread=req.max_delay_spread,
        doppler_shift=req.doppler_shift,
        filter_length=req.filter_length,
        forgetting_factor=req.forgetting_factor,
        use_channel_coding=req.use_channel_coding,
        adaptive_lambda=req.adaptive_lambda,
        turbulence_enabled=req.turbulence.enabled,
        turbulence_strength=req.turbulence.strength,
        phase_jitter_std=req.turbulence.phase_jitter_std,
        delay_jitter_std=req.turbulence.delay_jitter_std,
        doppler_spread=req.turbulence.doppler_spread,
    )
    return SimulationResponse(task_id=task.id)


@router.get("/simulate/{task_id}")
def get_simulation_result(task_id: str):
    result = run_simulation.AsyncResult(task_id)
    if result.state == "PENDING":
        raise HTTPException(status_code=202, detail="任务仍在处理中")
    elif result.state == "FAILURE":
        raise HTTPException(status_code=500, detail=f"任务失败: {str(result.result)}")
    elif result.state == "SUCCESS":
        try:
            return SimulationResult(**result.result)
        except Exception:
            return result.result
    else:
        raise HTTPException(status_code=500, detail=f"未知状态: {result.state}")


@router.post("/sweep", response_model=SnrSweepResponse)
def submit_snr_sweep(req: SnrSweepRequest):
    task = run_snr_sweep.delay(
        text=req.text,
        snr_range=req.snr_range,
        num_paths=req.num_paths,
        max_delay_spread=req.max_delay_spread,
        doppler_shift=req.doppler_shift,
        filter_length=req.filter_length,
        forgetting_factor=req.forgetting_factor,
        use_channel_coding=req.use_channel_coding,
        adaptive_lambda=req.adaptive_lambda,
        turbulence_enabled=req.turbulence.enabled,
        turbulence_strength=req.turbulence.strength,
        phase_jitter_std=req.turbulence.phase_jitter_std,
        delay_jitter_std=req.turbulence.delay_jitter_std,
        doppler_spread=req.turbulence.doppler_spread,
        compare_no_turbulence=req.compare_no_turbulence,
    )
    return SnrSweepResponse(task_id=task.id)


@router.get("/sweep/{task_id}")
def get_sweep_result(task_id: str):
    result = run_snr_sweep.AsyncResult(task_id)
    if result.state == "PENDING":
        raise HTTPException(status_code=202, detail="任务仍在处理中")
    elif result.state == "FAILURE":
        raise HTTPException(status_code=500, detail=f"任务失败: {str(result.result)}")
    elif result.state == "SUCCESS":
        return result.result
    else:
        raise HTTPException(status_code=500, detail=f"未知状态: {result.state}")


@router.get("/history")
def get_history(limit: int = 50):
    from app.database import query_simulation_history

    records = query_simulation_history(limit=limit)
    return {"records": records}


@router.post("/channel/impulse")
def get_channel_impulse_response(req: ChannelImpulseRequest):
    from app.simulation.channel import UnderwaterAcousticChannel, impulse_response_ascii_table

    channel = UnderwaterAcousticChannel(
        num_paths=req.num_paths,
        max_delay_spread=req.max_delay_spread,
        fading_seed=req.fading_seed,
        doppler_shift=req.doppler_shift,
        coherence_length=req.coherence_length,
        turbulence_enabled=req.turbulence.enabled,
        turbulence_strength=req.turbulence.strength,
        phase_jitter_std=req.turbulence.phase_jitter_std,
        delay_jitter_std=req.turbulence.delay_jitter_std,
        doppler_spread=req.turbulence.doppler_spread,
    )
    ir_data = channel.get_impulse_response(signal_length=req.signal_length)
    ascii_table = impulse_response_ascii_table(ir_data)
    return {
        "impulse_response": ir_data,
        "ascii_table": ascii_table,
    }


@router.get("/storage/results")
def list_storage_results(limit: int = 50):
    from app.storage import list_simulation_results

    results = list_simulation_results(limit=limit)
    return {"bucket": "simulation-results", "objects": results}
