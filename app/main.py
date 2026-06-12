from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.database import ensure_bucket


@asynccontextmanager
async def lifespan(application: FastAPI):
    ensure_bucket()
    yield


app = FastAPI(
    title="水下声学调制解调器仿真与信道均衡分析服务",
    description="模拟浅海水声信道对BPSK调制信号的影响，使用RLS自适应均衡器恢复信号",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "uacom-simulation"}
