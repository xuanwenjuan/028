import json
import time

import click
import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def wait_for_result(task_id: str, base_url: str, task_type: str = "simulate", timeout: int = 300):
    endpoint = f"{task_type}/{task_id}"
    start = time.time()
    with httpx.Client(timeout=30.0) as client:
        while time.time() - start < timeout:
            resp = client.get(f"{base_url}/api/v1/{endpoint}")
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code == 202:
                click.echo("等待仿真计算完成...")
                time.sleep(2)
            else:
                click.echo(f"错误: {resp.text}", err=True)
                return None
    click.echo("超时: 仿真任务未在规定时间内完成", err=True)
    return None


def build_turbulence_payload(
    turbulence: bool,
    turbulence_strength: float,
    phase_jitter: float,
    delay_jitter: float,
    doppler_spread: float,
) -> dict:
    return {
        "enabled": turbulence,
        "strength": turbulence_strength,
        "phase_jitter_std": phase_jitter,
        "delay_jitter_std": delay_jitter,
        "doppler_spread": doppler_spread,
    }


def plot_ber_curve(sweep_data: dict, output_path: str = "ber_curve.png"):
    points = sweep_data.get("snr_sweep", [])
    if not points:
        click.echo("无扫描数据可绘图", err=True)
        return

    use_coding = sweep_data.get("use_channel_coding", False)
    use_turbulence = sweep_data.get("turbulence_enabled", False)
    has_baseline = "baseline_sweep_no_turbulence" in sweep_data
    baseline = sweep_data.get("baseline_sweep_no_turbulence", [])

    snr_list = [p["snr_db"] for p in points]
    ber_list = [p["ber"] for p in points]

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(11, 7))

    if has_baseline and baseline:
        base_snr = [p["snr_db"] for p in baseline]
        base_ber = [p["ber"] for p in baseline]
        ax.semilogy(base_snr, base_ber, "bo-", linewidth=1.8, markersize=7,
                    label="无湍流 未编码 BER", alpha=0.8)
        ax.semilogy(snr_list, ber_list, "rD-", linewidth=2.2, markersize=8,
                    label="含湍流 未编码 BER")
    else:
        label = "未编码 BER"
        if use_turbulence:
            label = "含湍流 未编码 BER"
        ax.semilogy(snr_list, ber_list, "bo-", linewidth=2, markersize=8, label=label)

    if use_coding:
        coded_ber = [p.get("coded_ber") for p in points if p.get("coded_ber") is not None]
        if coded_ber:
            coded_snr = [p["snr_db"] for p in points if p.get("coded_ber") is not None]
            c_label = "卷积编码(2,1,7) BER"
            if use_turbulence:
                c_label = "含湍流 " + c_label
            style = "gs-" if not has_baseline else "m^-"
            ax.semilogy(coded_snr, coded_ber, style, linewidth=2, markersize=8, label=c_label)

        if has_baseline and baseline:
            base_coded = [p.get("coded_ber") for p in baseline if p.get("coded_ber") is not None]
            if base_coded:
                base_coded_snr = [p["snr_db"] for p in baseline if p.get("coded_ber") is not None]
                ax.semilogy(base_coded_snr, base_coded, "c^-", linewidth=1.8, markersize=7,
                            label="无湍流 卷积编码(2,1,7) BER", alpha=0.8)

    import math
    theoretical_snr = list(snr_list)
    theoretical_ber = [0.5 * math.erfc(math.sqrt(10 ** (s / 10))) for s in theoretical_snr]
    ax.semilogy(theoretical_snr, theoretical_ber, "k--", linewidth=1.2, alpha=0.7, label="理论BPSK BER (AWGN)")

    title_parts = ["水下声学信道BPSK误码率曲线"]
    subtitle_parts = [
        f"多径数={sweep_data.get('num_paths', 5)}",
        f"多普勒={sweep_data.get('doppler_shift', 0.002)}",
    ]
    if use_turbulence:
        subtitle_parts.append("含海洋湍流")
        turb_stats = sweep_data.get("turbulence_stats", {})
        if turb_stats:
            subtitle_parts.append(f"σ_I={turb_stats.get('turbulence_strength', 0):.2f}")
    if use_coding:
        subtitle_parts.append("编码对比")
    if has_baseline:
        subtitle_parts.append("湍流/无湍流对比")

    ax.set_xlabel("信噪比 SNR (dB)", fontsize=12)
    ax.set_ylabel("误码率 BER", fontsize=12)
    ax.set_title(
        f"{title_parts[0]}\n" + "   |   ".join(subtitle_parts),
        fontsize=13,
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.7)
    ax.legend(fontsize=10, loc="upper right")
    ax.set_ylim([1e-5, 1])

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    click.echo(f"误码率曲线已保存到: {output_path}")


def print_turbulence_stats(turb_stats: dict):
    if not turb_stats or not turb_stats.get("turbulence_enabled"):
        return
    click.echo("\n--- 海洋湍流物理指标 (Kolmogorov f^-5/3 模型) ---")
    click.echo(f"  湍流强度 σ_I:               {turb_stats.get('turbulence_strength', 0):.3f}")
    click.echo(f"  每采样相位抖动:             {turb_stats.get('phase_jitter_std_rad', 0):.5f} rad  "
               f"({turb_stats.get('phase_jitter_std_deg', 0):.3f}°)")
    click.echo(f"  幅度闪烁指数:               {turb_stats.get('amplitude_scintillation_index', 0):.5f}")
    click.echo(f"  多普勒扩展(20kHz参考):      {turb_stats.get('doppler_spread_hz_at_20khz', 0):.3f} Hz")
    click.echo(f"  延迟抖动(分数采样):         {turb_stats.get('delay_jitter_std_samples', 0):.4f} samp  "
               f"({turb_stats.get('delay_jitter_std_us_at_20khz', 0):.3f}μs)")
    click.echo(f"  信道相干时间:               {turb_stats.get('coherence_time_samples', 0):5d} samp  "
               f"({turbulence_stats.get('coherence_time_us_at_20khz', 0):.1f}μs)")
    click.echo(f"  频谱展宽(20kHz参考):        {turbulence_stats.get('spectral_broadening_hz_at_20khz', 0):.3f} Hz")


@click.group()
def cli():
    """水下声学调制解调器仿真与信道均衡分析 CLI 工具"""
    pass


turbulence_options = [
    click.option("--turbulence/--no-turbulence", default=False, help="启用海洋湍流噪声"),
    click.option("--turbulence-strength", default=0.5, help="湍流强度σ_I (幅度闪烁标准差)"),
    click.option("--phase-jitter", default=0.08, help="每采样相位抖动标准差(rad)"),
    click.option("--delay-jitter", default=0.3, help="延迟抖动标准差(分数采样点)"),
    click.option("--doppler-spread", default=0.0005, help="多普勒扩展(归一化)"),
]


def add_turbulence_options(func):
    for opt in reversed(turbulence_options):
        func = opt(func)
    return func


@cli.command()
@click.argument("text")
@click.option("--snr-db", default=10.0, help="信噪比(dB)")
@click.option("--num-paths", default=5, help="多径数量")
@click.option("--doppler", default=0.002, help="多普勒频移归一化值")
@click.option("--channel-coding/--no-channel-coding", default=False, help="启用卷积编码(2,1,7)+维特比对比")
@add_turbulence_options
@click.option("--url", default="http://localhost:8000", help="API服务地址")
def simulate(text, snr_db, num_paths, doppler, channel_coding,
             turbulence, turbulence_strength, phase_jitter, delay_jitter, doppler_spread, url):
    """提交一段文本进行单次BPSK仿真"""
    payload = {
        "text": text,
        "snr_db": snr_db,
        "num_paths": num_paths,
        "doppler_shift": doppler,
        "use_channel_coding": channel_coding,
        "turbulence": build_turbulence_payload(
            turbulence, turbulence_strength, phase_jitter, delay_jitter, doppler_spread
        ),
    }
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(f"{url}/api/v1/simulate", json=payload)
        if resp.status_code != 200:
            click.echo(f"提交失败: {resp.text}", err=True)
            return
        data = resp.json()
        task_id = data["task_id"]

    click.echo(f"仿真任务已提交, task_id: {task_id}")
    result = wait_for_result(task_id, url, "simulate")
    if result:
        click.echo("\n===== 仿真结果 =====")
        click.echo(f"  未编码误码率 (BER): {result['ber']}")
        click.echo(f"  收敛时间:           {result['convergence_time']}")
        click.echo(f"  信噪比损耗 (dB):    {result['snr_loss_db']}")
        click.echo(f"  文本长度:           {result['text_length']}")
        click.echo(f"  符号数(未编码):     {result['num_symbols']}")
        click.echo(f"  设置信噪比 (dB):    {result['snr_db']}")
        if result.get("use_channel_coding"):
            click.echo("\n--- 卷积编码(2,1,7) + 维特比译码 ---")
            click.echo(f"  编码后误码率:       {result.get('coded_ber')}")
            click.echo(f"  编码收敛时间:       {result.get('coded_convergence_time')}")
            click.echo(f"  编码SNR损耗:        {result.get('coded_snr_loss_db')} dB")
            click.echo(f"  编码符号数:         {result.get('coded_num_symbols')}")
            click.echo(f"  BER改善 (dB):       {result.get('ber_improvement_db')}")
        print_turbulence_stats(result.get("turbulence_stats"))
        if result.get("minio_object"):
            click.echo(f"\n  已上传MinIO对象:    {result['minio_object']}")


@cli.command()
@click.argument("text")
@click.option("--snr-start", default=0.0, help="SNR扫描起始值(dB)")
@click.option("--snr-end", default=20.0, help="SNR扫描终止值(dB)")
@click.option("--snr-step", default=2.0, help="SNR扫描步进(dB)")
@click.option("--num-paths", default=5, help="多径数量")
@click.option("--doppler", default=0.002, help="多普勒频移归一化值")
@click.option("--channel-coding/--no-channel-coding", default=False, help="启用卷积编码对比")
@click.option("--compare/--no-compare", default=False, help="同时运行无湍流基线进行对比(仅在启用湍流时有效)")
@add_turbulence_options
@click.option("--output", default="ber_curve.png", help="输出图片路径")
@click.option("--url", default="http://localhost:8000", help="API服务地址")
def sweep(text, snr_start, snr_end, snr_step, num_paths, doppler, channel_coding, compare,
          turbulence, turbulence_strength, phase_jitter, delay_jitter, doppler_spread, output, url):
    """提交SNR扫描任务并绘制误码率曲线"""
    snr_range = []
    v = snr_start
    while v <= snr_end + 1e-9:
        snr_range.append(round(v, 2))
        v += snr_step

    payload = {
        "text": text,
        "snr_range": snr_range,
        "num_paths": num_paths,
        "doppler_shift": doppler,
        "use_channel_coding": channel_coding,
        "turbulence": build_turbulence_payload(
            turbulence, turbulence_strength, phase_jitter, delay_jitter, doppler_spread
        ),
        "compare_no_turbulence": compare and turbulence,
    }
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(f"{url}/api/v1/sweep", json=payload)
        if resp.status_code != 200:
            click.echo(f"提交失败: {resp.text}", err=True)
            return
        data = resp.json()
        task_id = data["task_id"]

    click.echo(f"SNR扫描任务已提交, task_id: {task_id}")
    click.echo(f"扫描范围: {snr_range} dB")
    if compare and turbulence:
        click.echo("模式: 含湍流 + 无湍流基线对比")
    elif turbulence:
        click.echo("模式: 含海洋湍流")
    result = wait_for_result(task_id, url, "sweep", timeout=600)
    if result:
        click.echo("\n===== SNR扫描结果 =====")
        for point in result.get("snr_sweep", []):
            line = (
                f"  SNR={point['snr_db']:5.1f}dB  "
                f"BER(无编码)={point['ber']:.6f}  "
                f"收敛={point['convergence_time']:.4f}  "
                f"SNR损耗={point['snr_loss_db']:.4f}dB"
            )
            if channel_coding and "coded_ber" in point:
                line += (
                    f"  BER(编码)={point['coded_ber']:.6f}  "
                    f"改善={point.get('ber_improvement_db', 0):.2f}dB"
                )
            click.echo(line)

        baseline = result.get("baseline_sweep_no_turbulence", [])
        if baseline:
            click.echo("\n--- 无湍流基线 (对比) ---")
            for point in baseline:
                line = (
                    f"  SNR={point['snr_db']:5.1f}dB  "
                    f"BER={point['ber']:.6f}  "
                    f"SNR损耗={point['snr_loss_db']:.4f}dB"
                )
                if channel_coding and "coded_ber" in point:
                    line += f"  BER(编码)={point['coded_ber']:.6f}"
                click.echo(line)

        print_turbulence_stats(result.get("turbulence_stats"))
        plot_ber_curve(result, output)


@cli.command()
@click.option("--limit", default=20, help="返回记录数量")
@click.option("--url", default="http://localhost:8000", help="API服务地址")
def history(limit, url):
    """查询仿真历史记录"""
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(f"{url}/api/v1/history", params={"limit": limit})
        if resp.status_code != 200:
            click.echo(f"查询失败: {resp.text}", err=True)
            return
        data = resp.json()
        records = data.get("records", [])
        if not records:
            click.echo("暂无历史记录")
            return
        click.echo("\n===== 仿真历史记录 =====")
        for rec in records:
            click.echo(json.dumps(rec, ensure_ascii=False))


@cli.command()
@click.option("--url", default="http://localhost:8000", help="API服务地址")
def health(url):
    """检查API服务状态"""
    with httpx.Client(timeout=10.0) as client:
        try:
            resp = client.get(f"{url}/health")
            if resp.status_code == 200:
                click.echo(f"服务正常: {resp.json()}")
            else:
                click.echo(f"服务异常: {resp.status_code}", err=True)
        except httpx.ConnectError:
            click.echo("无法连接到API服务，请确认服务已启动", err=True)


@cli.command("channel-ir")
@click.option("--num-paths", default=5, help="多径数量")
@click.option("--max-delay-spread", default=15, help="最大延迟扩展(采样点)")
@click.option("--signal-length", default=1024, help="信号采样长度")
@click.option("--coherence-length", default=80, help="相干长度(采样点)")
@click.option("--doppler", default=0.002, help="多普勒频移")
@click.option("--seed", default=None, type=int, help="随机种子(可复现)")
@add_turbulence_options
@click.option("--refresh", default=0, type=float, help="自动刷新间隔(秒), 0=不刷新")
@click.option("--url", default="http://localhost:8000", help="API服务地址")
def channel_ir(num_paths, max_delay_spread, signal_length, coherence_length, doppler, seed,
               turbulence, turbulence_strength, phase_jitter, delay_jitter, doppler_spread,
               refresh, url):
    """查看信道冲激响应ASCII表格(含湍流统计,支持动态刷新)"""
    payload = {
        "num_paths": num_paths,
        "max_delay_spread": max_delay_spread,
        "signal_length": signal_length,
        "coherence_length": coherence_length,
        "doppler_shift": doppler,
        "fading_seed": seed,
        "turbulence": build_turbulence_payload(
            turbulence, turbulence_strength, phase_jitter, delay_jitter, doppler_spread
        ),
    }

    def _fetch_once():
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{url}/api/v1/channel/impulse", json=payload)
            if resp.status_code != 200:
                click.echo(f"请求失败: {resp.text}", err=True)
                return None
            return resp.json()

    if refresh > 0:
        click.echo(f"动态刷新模式 (间隔={refresh}s), 按 Ctrl+C 停止...")
        try:
            refresh_count = 0
            while True:
                data = _fetch_once()
                if data is None:
                    return
                refresh_count += 1
                header = f"===== 信道冲激响应 [刷新#{refresh_count}, {time.strftime('%H:%M:%S')}] ====="
                click.echo("\033[2J\033[H" + header)
                click.echo(data["ascii_table"])
                time.sleep(refresh)
        except KeyboardInterrupt:
            click.echo("\n已停止动态刷新")
    else:
        data = _fetch_once()
        if data:
            click.echo("\n===== 信道冲激响应 (Channel Impulse Response) =====")
            click.echo(data["ascii_table"])


@cli.command("storage-list")
@click.option("--limit", default=20, help="返回数量")
@click.option("--url", default="http://localhost:8000", help="API服务地址")
def storage_list(limit, url):
    """列出MinIO中的仿真结果对象"""
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(f"{url}/api/v1/storage/results", params={"limit": limit})
        if resp.status_code != 200:
            click.echo(f"请求失败: {resp.text}", err=True)
            return
        data = resp.json()
        click.echo(f"\n===== MinIO Bucket: {data.get('bucket')} =====")
        objects = data.get("objects", [])
        if not objects:
            click.echo("(空)")
            return
        for obj in objects:
            size_kb = obj.get("size", 0) / 1024
            click.echo(
                f"  {obj['object_name']:<45s}  {size_kb:7.2f} KB  "
                f"{obj.get('last_modified', 'N/A')}"
            )


if __name__ == "__main__":
    cli()
