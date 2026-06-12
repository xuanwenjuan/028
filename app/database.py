import os
from datetime import datetime, timezone

from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS


INFLUX_URL = os.getenv("INFLUX_URL", "http://localhost:8086")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN", "my-super-secret-token")
INFLUX_ORG = os.getenv("INFLUX_ORG", "uacom")
INFLUX_BUCKET = os.getenv("INFLUX_BUCKET", "simulation")


def get_client() -> InfluxDBClient:
    return InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)


def ensure_bucket():
    try:
        client = get_client()
        buckets_api = client.buckets_api()
        bucket = buckets_api.find_bucket_by_name(INFLUX_BUCKET)
        if bucket is None:
            buckets_api.create_bucket(bucket_name=INFLUX_BUCKET, org=INFLUX_ORG)
        client.close()
    except Exception:
        pass


def save_simulation_record(
    task_id: str,
    text_length: int,
    snr_db: float,
    ber: float,
    convergence_time: float,
    snr_loss_db: float,
    num_paths: int = 5,
    doppler_shift: float = 0.002,
):
    try:
        client = get_client()
        write_api = client.write_api(write_options=SYNCHRONOUS)
        point = (
            Point("simulation_result")
            .tag("task_id", task_id)
            .tag("num_paths", str(num_paths))
            .tag("doppler_shift", str(doppler_shift))
            .field("text_length", text_length)
            .field("snr_db", snr_db)
            .field("ber", ber)
            .field("convergence_time", convergence_time)
            .field("snr_loss_db", snr_loss_db)
            .time(datetime.now(timezone.utc), WritePrecision.MS)
        )
        write_api.write(bucket=INFLUX_BUCKET, org=INFLUX_ORG, record=point)
        client.close()
    except Exception as e:
        print(f"InfluxDB write error: {e}")


def query_simulation_history(limit: int = 50) -> list[dict]:
    try:
        client = get_client()
        query_api = client.query_api()
        flux_query = f'''
        from(bucket: "{INFLUX_BUCKET}")
          |> range(start: -30d)
          |> filter(fn: (r) => r._measurement == "simulation_result")
          |> sort(columns: ["_time"], desc: true)
          |> limit(n: {limit})
        '''
        tables = query_api.query(flux_query, org=INFLUX_ORG)
        results = []
        for table in tables:
            for record in table.records:
                results.append({
                    "time": record.get_time().isoformat() if record.get_time() else None,
                    "task_id": record.values.get("task_id", ""),
                    "num_paths": record.values.get("num_paths", ""),
                    "doppler_shift": record.values.get("doppler_shift", ""),
                    record.get_field(): record.get_value(),
                })
        client.close()
        return results
    except Exception as e:
        print(f"InfluxDB query error: {e}")
        return []
