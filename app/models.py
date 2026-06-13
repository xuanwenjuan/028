from pydantic import BaseModel, Field


class TurbulenceConfig(BaseModel):
    enabled: bool = Field(default=False, description="是否启用海洋湍流噪声")
    strength: float = Field(default=0.5, ge=0.0, le=2.0, description="湍流强度(σ_I, 幅度闪烁标准差)")
    phase_jitter_std: float = Field(default=0.08, ge=0.0, le=0.5, description="每采样点相位抖动标准差(rad)")
    delay_jitter_std: float = Field(default=0.3, ge=0.0, le=2.0, description="延迟抖动标准差(分数采样点)")
    doppler_spread: float = Field(default=0.0005, ge=0.0, le=0.01, description="多普勒扩展(归一化)")


class SimulationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="要传输的文本信息")
    snr_db: float = Field(default=10.0, ge=-5.0, le=30.0, description="信噪比(dB)")
    num_paths: int = Field(default=5, ge=1, le=20, description="多径数量")
    max_delay_spread: int = Field(default=15, ge=1, le=50, description="最大延迟扩展(采样点)")
    doppler_shift: float = Field(default=0.002, ge=0.0, le=0.1, description="多普勒频移归一化值")
    filter_length: int = Field(default=11, ge=3, le=51, description="RLS均衡器滤波器长度")
    forgetting_factor: float = Field(default=0.998, ge=0.9, le=1.0, description="RLS遗忘因子(初始值)")
    use_channel_coding: bool = Field(default=False, description="是否启用卷积编码(2,1,7)+维特比译码")
    adaptive_lambda: bool = Field(default=True, description="是否启用自适应遗忘因子(VFF-RLS)")
    turbulence: TurbulenceConfig = Field(default_factory=TurbulenceConfig, description="海洋湍流配置")


class SimulationResponse(BaseModel):
    task_id: str
    message: str = "仿真任务已提交"


class SimulationResult(BaseModel):
    task_id: str
    ber: float
    convergence_time: float
    snr_loss_db: float
    text_length: int
    num_symbols: int
    snr_db: float
    num_paths: int
    doppler_shift: float
    use_channel_coding: bool = False
    coded_ber: float | None = None
    coded_convergence_time: float | None = None
    coded_snr_loss_db: float | None = None
    coded_num_symbols: int | None = None
    ber_improvement_db: float | None = None
    minio_object: str | None = None
    turbulence_enabled: bool = False
    turbulence_stats: dict | None = None


class SnrSweepRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="要传输的文本信息")
    snr_range: list[float] | None = Field(
        default=None, description="SNR扫描范围列表(dB), 默认0到20dB步进2dB"
    )
    num_paths: int = Field(default=5, ge=1, le=20, description="多径数量")
    max_delay_spread: int = Field(default=15, ge=1, le=50, description="最大延迟扩展")
    doppler_shift: float = Field(default=0.002, ge=0.0, le=0.1, description="多普勒频移")
    filter_length: int = Field(default=11, ge=3, le=51, description="RLS滤波器长度")
    forgetting_factor: float = Field(default=0.998, ge=0.9, le=1.0, description="RLS遗忘因子")
    use_channel_coding: bool = Field(default=False, description="是否启用卷积编码对比")
    adaptive_lambda: bool = Field(default=True, description="是否启用自适应遗忘因子")
    turbulence: TurbulenceConfig = Field(default_factory=TurbulenceConfig, description="海洋湍流配置")
    compare_no_turbulence: bool = Field(default=False, description="是否同时运行无湍流基线进行对比")


class SnrSweepResponse(BaseModel):
    task_id: str
    message: str = "SNR扫描任务已提交"


class ChannelImpulseRequest(BaseModel):
    num_paths: int = Field(default=5, ge=1, le=20, description="多径数量")
    max_delay_spread: int = Field(default=15, ge=1, le=50, description="最大延迟扩展(采样点)")
    signal_length: int = Field(default=1024, ge=64, le=8192, description="信号采样长度")
    fading_seed: int | None = Field(default=None, description="随机种子(可复现)")
    doppler_shift: float = Field(default=0.002, ge=0.0, le=0.1, description="多普勒频移")
    coherence_length: int = Field(default=80, ge=10, le=500, description="相干长度(采样点)")
    turbulence: TurbulenceConfig = Field(default_factory=TurbulenceConfig, description="海洋湍流配置")
