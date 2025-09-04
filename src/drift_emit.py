import os, json, threading, requests, torch

COLLECTOR_URL = os.environ.get("DRIFT_COLLECTOR_URL")


def _image_stats(x: torch.Tensor):
    """Return simple per-image stats (baseline-friendly) from BCHW tensor."""
    if x is None:
        return []
    x = x.detach().float().cpu()
    if x.max() > 1.0:
        x = x / 255.0
    B, C, H, W = x.shape
    flat = x.view(B, C, -1)
    rows = []
    for i in range(B):
        row = {
            "img_mean": float(x[i].mean().item()),
            "img_std": float(x[i].std().item()),
        }
        for c in range(C):
            vec = flat[i, c]
            row[f"ch{c}_mean"] = float(vec.mean().item())
            row[f"ch{c}_std"] = float(vec.std().item())
        rows.append(row)
    return rows


def emit_stats_async(images, meta=None):
    """Fire-and-forget POST of stats JSONs to the collector (non-blocking)."""
    try:
        rows = _image_stats(images)
        if meta:
            for r in rows:
                r.update(meta)

        def _send():
            try:
                for rec in rows:
                    requests.post(
                        COLLECTOR_URL,
                        headers={
                            "ce-type": "app.inference.stats",
                            "Content-Type": "application/json",
                        },
                        json=rec,
                        timeout=0.4,
                    )
            except Exception:
                pass

        threading.Thread(target=_send, daemon=True).start()
    except Exception:
        pass
