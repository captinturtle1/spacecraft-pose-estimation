import torch
import pandas as pd


def _image_stats(batch_imgs):
    """
    batch_imgs: (B, C, H, W), values assumed in [0,1] or [0,255] (we'll normalize if >1)
    returns dict of per-sample stats
    """
    if batch_imgs is None:
        return []

    x = batch_imgs.detach().float().cpu()
    if x.max() > 1.0:
        x = x / 255.0

    B, C, H, W = x.shape
    x_flat = x.view(B, C, -1)

    ch_mean = x_flat.mean(dim=2)
    ch_std = x_flat.std(dim=2)

    sat_low = (x_flat < 0.02).float().mean(dim=2)
    sat_high = (x_flat > 0.98).float().mean(dim=2)

    bins = 32
    x_all = x.view(B, -1)

    eps = 1e-12
    ent = []
    edges = torch.linspace(0.0, 1.0, bins + 1)
    for i in range(B):
        hist = torch.histc(x_all[i], bins=bins, min=0.0, max=1.0)
        p = hist / (hist.sum() + eps)
        e = -(p * (p + eps).log()).sum().item()
        ent.append(e)

    rows = []
    for i in range(B):
        row = {
            "img_mean": float(x_all[i].mean().item()),
            "img_std": float(x_all[i].std().item()),
            "entropy": float(ent[i]),
        }
        for c in range(C):
            row[f"ch{c}_mean"] = float(ch_mean[i, c].item())
            row[f"ch{c}_std"] = float(ch_std[i, c].item())
            row[f"ch{c}_sat_low_pct"] = float(sat_low[i, c].item())
            row[f"ch{c}_sat_high_pct"] = float(sat_high[i, c].item())
        rows.append(row)
    return rows


def _target_stats(batch_targets):
    """
    batch_targets: (B, K) or (B, 2*M) for keypoints
    returns dict per-sample with simple summary stats; noop if targets None
    """
    if batch_targets is None:
        return []

    t = batch_targets.detach().float().cpu()
    B = t.shape[0]

    rows = []
    for i in range(B):
        v = t[i].view(-1)
        row = {
            "tgt_mean": float(v.mean().item()),
            "tgt_std": float(v.std().item()),
            "tgt_min": float(v.min().item()),
            "tgt_max": float(v.max().item()),
        }
        rows.append(row)
    return rows


def build_baseline_dataframe(loader, max_rows=2000):
    """
    Iterate a few batches from train loader and compute simple per-sample stats.
    Returns a pandas DataFrame with <= max_rows rows.
    """
    records = []
    seen = 0
    for images, targets in loader:
        if images is None:
            continue

        img_rows = _image_stats(images)
        tgt_rows = _target_stats(targets)

        n = min(len(img_rows), len(tgt_rows) if tgt_rows else len(img_rows))
        for i in range(n):
            rec = img_rows[i].copy()
            if tgt_rows:
                rec.update(tgt_rows[i])
            records.append(rec)

        seen += len(img_rows)
        if seen >= max_rows:
            break

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame.from_records(records)
    df.attrs["schema_version"] = "v1_img_chstats_targets"
    return df
