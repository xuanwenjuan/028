import json
import time

import click
import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_URL = click.option("--url", default="http://localhost:8000", help="API服务地址")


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


def plot_ber_curve(sweep_data: dict, output_path: str = "ber_curve.png"):
    points = sweep_data.get("snr_sweep", [])
    if not points:
        click.echo("无扫描数据可绘图", err=True)
        return

    snr_list = [p["snr_db"] for p in points]
    ber_list = [p["ber"] for p in points]

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(snr_list, ber_list, "bo-", linewidth=2, markersize=8, label="RLS均衡后BER")

    theoretical_snr = [s for s in snr_list]
    theoretical_ber = [0.5 * __import__("math").erfc(__import__("math").sqrt(10 ** (s / 10))) for s in theoretical_snr]
    ax.semilogy(theoretical_snr, theoretical_ber, "r--", linewidth=1.5, label="理论BPSK BER (AWGN)")

    ax.set_xlabel("信噪比 SNR (dB)", fontsize=12)
    ax.set_ylabel("误码率 BER", fontsize=12)
    ax.set_title(
        f"水下声学信道BPSK误码率曲线\n"
        f"多径数={sweep_data.get('num_paths', 5)}, "
        f"多普勒={sweep_data.get('doppler_shift', 0.002)}",
        fontsize=14,
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.7)
    ax.legend(fontsize=11)
    ax.set_ylim([1e-5, 1])

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    click.echo(f"误码率曲线已保存到: {output_path}")


@click.group()
def cli():
    """水下声学调制解调器仿真与信道均衡分析 CLI 工具"""
    pass


@cli.command()
@click.argument("text")
@click.option("--snr-db", default=10.0, help="信噪比(dB)")
@click.option("--num-paths", default=5, help="多径数量")
@click.option("--doppler", default=0.002, help="多普勒频移归一化值")
@click.option("--url", default="http://localhost:8000", help="API服务地址")
def simulate(text, snr_db, num_paths, doppler, url):
    """提交一段文本进行单次BPSK仿真"""
    payload = {
        "text": text,
        "snr_db": snr_db,
        "num_paths": num_paths,
        "doppler_shift": doppler,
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
        click.echo(f"  误码率 (BER):       {result['ber']}")
        click.echo(f"  收敛时间:           {result['convergence_time']}")
        click.echo(f"  信噪比损耗 (dB):    {result['snr_loss_db']}")
        click.echo(f"  文本长度:           {result['text_length']}")
        click.echo(f"  符号数:             {result['num_symbols']}")
        click.echo(f"  设置信噪比 (dB):    {result['snr_db']}")


@cli.command()
@click.argument("text")
@click.option("--snr-start", default=0.0, help="SNR扫描起始值(dB)")
@click.option("--snr-end", default=20.0, help="SNR扫描终止值(dB)")
@click.option("--snr-step", default=2.0, help="SNR扫描步进(dB)")
@click.option("--num-paths", default=5, help="多径数量")
@click.option("--doppler", default=0.002, help="多普勒频移归一化值")
@click.option("--output", default="ber_curve.png", help="输出图片路径")
@click.option("--url", default="http://localhost:8000", help="API服务地址")
def sweep(text, snr_start, snr_end, snr_step, num_paths, doppler, output, url):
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
    result = wait_for_result(task_id, url, "sweep", timeout=600)
    if result:
        click.echo("\n===== SNR扫描结果 =====")
        for point in result.get("snr_sweep", []):
            click.echo(
                f"  SNR={point['snr_db']:5.1f}dB  "
                f"BER={point['ber']:.6f}  "
                f"收敛={point['convergence_time']:.4f}  "
                f"SNR损耗={point['snr_loss_db']:.4f}dB"
            )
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


if __name__ == "__main__":
    cli()
