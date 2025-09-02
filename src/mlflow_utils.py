import os, io, json, platform, subprocess, hashlib, time, math
import torch, mlflow
import matplotlib.pyplot as plt
import numpy as np
from mlflow.models.signature import infer_signature
from datetime import datetime
from typing import List, Tuple


def _safe(cmd: List[str]) -> str:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


def set_basic_tags():
    tags = {
        "user": os.getenv("GITLAB_USER_NAME") or os.getenv("USER") or "unknown",
        "git.commit": os.getenv("CI_COMMIT_SHA") or _safe(["git", "rev-parse", "HEAD"]),
        "git.branch": os.getenv("CI_COMMIT_REF_NAME")
        or _safe(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "ci.pipeline_id": os.getenv("CI_PIPELINE_ID"),
        "docker.image": os.getenv("IMAGE_TAG"),
        "host": platform.node(),
        "platform": platform.platform(),
        "python.version": platform.python_version(),
        "torch.version": torch.__version__,
    }
    if torch.cuda.is_available():
        tags.update(
            {
                "device": "cuda",
                "cuda.version": torch.version.cuda,
                "cudnn.version": torch.backends.cudnn.version(),
                "gpu.name": torch.cuda.get_device_name(0),
            }
        )
    else:
        tags["device"] = "cpu"
    mlflow.set_tags({k: v for k, v in tags.items() if v})


def hash_dataset(paths: List[str]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        try:
            st = os.stat(p)
            h.update(p.encode())
            h.update(str(st.st_size).encode())
        except FileNotFoundError:
            continue
    return h.hexdigest()


def log_dataset_manifest(bucket: str, images: List[str], labels: List[str]):
    manifest = {
        "bucket": bucket,
        "num_images": len(images),
        "num_labels": len(labels),
        "first_5_images": images[:5],
        "first_5_labels": labels[:5],
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    mlflow.log_text(json.dumps(manifest, indent=2), artifact_file="data/manifest.json")
    mlflow.set_tags(
        {"data.bucket": bucket, "data.version.hash": hash_dataset(images + labels)}
    )


def log_model_signature_and_example(model, example_tensor):
    model.eval()
    with torch.no_grad():
        y = model(example_tensor).cpu().numpy()
    sig = infer_signature(example_tensor.cpu().numpy(), y)
    mlflow.set_tag("model.output_size", str(y.shape[-1]))
    return sig


def log_plot_as_png(fig, name: str):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    mlflow.log_image(buf, f"plots/{name}.png")
    plt.close(fig)
