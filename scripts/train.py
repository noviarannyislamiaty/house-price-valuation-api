"""Train the AVM bundle (CV comparison + holdout + final fit) and save it with joblib."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from avm.data import generate_listings  # noqa: E402
from avm.model import train_bundle  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "listings.csv"))
    ap.add_argument("--model-out", default=str(ROOT / "models" / "avm_bundle.joblib"))
    ap.add_argument("--metrics-out", default=str(ROOT / "outputs" / "metrics.json"))
    ap.add_argument("--interval", type=float, default=0.80)
    a = ap.parse_args()
    p = Path(a.data)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        generate_listings().to_csv(p, index=False)
    df = pd.read_csv(p)
    b = train_bundle(df, interval_level=a.interval)
    b.save(a.model_out)
    Path(a.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.metrics_out).write_text(json.dumps({"metrics": b.metrics, "permutation_importance": b.importance}, indent=2))
    cb, cg = b.metrics["cv_baseline"]["mean"], b.metrics["cv_gbm"]["mean"]
    print(f"rows={len(df)}  model -> {a.model_out}")
    print(f"CV baseline: MAE={cb['MAE']:,.0f} MAPE={cb['MAPE']:.2f}% R2={cb['R2']:.4f}")
    print(f"CV GBM     : MAE={cg['MAE']:,.0f} MAPE={cg['MAPE']:.2f}% R2={cg['R2']:.4f}")
    print("holdout interval:", b.metrics["holdout_interval"])
