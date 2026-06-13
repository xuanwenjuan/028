import io
import json
import os
import uuid
from datetime import datetime, timezone

from minio import Minio
from minio.error import S3Error


MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "simulation-results")
MINIO_SECURE = os.getenv("MINIO_SECURE", "false").lower() == "true"


def get_minio_client() -> Minio:
    return Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_SECURE,
    )


def ensure_bucket():
    try:
        client = get_minio_client()
        if not client.bucket_exists(MINIO_BUCKET):
            client.make_bucket(MINIO_BUCKET)
        return True
    except S3Error as e:
        print(f"MinIO bucket init error: {e}")
        return False


def upload_simulation_result(task_id: str, result: dict, metadata: dict | None = None) -> str | None:
    try:
        client = get_minio_client()
        ensure_bucket()

        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        object_name = f"{ts}-{task_id}.json"

        payload = {
            "task_id": task_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "result": result,
            "metadata": metadata or {},
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        data_bytes = io.BytesIO(data)

        meta = {"Content-Type": "application/json"}
        if metadata:
            for k, v in metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    meta[f"x-amz-meta-{k}"] = str(v)

        client.put_object(
            bucket_name=MINIO_BUCKET,
            object_name=object_name,
            data=data_bytes,
            length=len(data),
            content_type="application/json",
            metadata=meta if len(meta) > 1 else None,
        )
        return object_name
    except S3Error as e:
        print(f"MinIO upload error: {e}")
        return None
    except Exception as e:
        print(f"MinIO upload unexpected error: {e}")
        return None


def list_simulation_results(limit: int = 50) -> list[dict]:
    try:
        client = get_minio_client()
        if not client.bucket_exists(MINIO_BUCKET):
            return []
        objects = client.list_objects(MINIO_BUCKET, recursive=True)
        results = []
        for i, obj in enumerate(objects):
            if i >= limit:
                break
            results.append({
                "object_name": obj.object_name,
                "size": obj.size,
                "last_modified": obj.last_modified.isoformat() if obj.last_modified else None,
            })
        return sorted(results, key=lambda x: x["object_name"], reverse=True)
    except S3Error as e:
        print(f"MinIO list error: {e}")
        return []
