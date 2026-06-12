from fastapi import APIRouter, HTTPException

from app.models import (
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
    )
    return SimulationResponse(task_id=task.id)


@router.get("/simulate/{task_id}", response_model=SimulationResult)
def get_simulation_result(task_id: str):
    result = run_simulation.AsyncResult(task_id)
    if result.state == "PENDING":
        raise HTTPException(status_code=202, detail="任务仍在处理中")
    elif result.state == "FAILURE":
        raise HTTPException(status_code=500, detail=f"任务失败: {str(result.result)}")
    elif result.state == "SUCCESS":
        return SimulationResult(**result.result)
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
