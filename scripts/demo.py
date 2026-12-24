"""End-to-end demo: (re)train if needed, call the API with TestClient, save outputs + charts."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from avm.api import create_app  # noqa: E402
from avm.data import generate_listings  # noqa: E402
from avm.model import AVMBundle, train_bundle  # noqa: E402

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

DEMO_PROPERTIES = {
    "A_riverside_townhouse": {
        "neighborhood": "Riverside", "property_type": "townhouse", "size_m2": 120, "bedrooms": 3,
        "bathrooms": 2, "year_built": 2004, "condition": "good", "garage": 1, "lot_size_m2": 220,
        "lat": 44.978, "lon": 10.031},
    "B_old_harbor_apartment": {
        "neighborhood": "Old Harbor", "property_type": "apartment", "size_m2": 68, "bedrooms": 2,
        "bathrooms": 1, "year_built": 1931, "condition": "very_good", "garage": 0, "lot_size_m2": 0,
        "lat": 45.004, "lon": 10.007},
    "C_bayview_detached": {
        "neighborhood": "Bayview", "property_type": "detached", "size_m2": 210, "bedrooms": 4,
        "bathrooms": 3, "year_built": 2023, "condition": "excellent", "garage": 1, "lot_size_m2": 600,
        "lat": 44.925, "lon": 10.075},
    "D_ironworks_fixer_upper": {
        "neighborhood": "Ironworks", "property_type": "detached", "size_m2": 140, "bedrooms": 3,
        "bathrooms": 1, "year_built": 1958, "condition": "poor", "garage": 0, "lot_size_m2": 400,
        "lat": 44.915, "lon": 9.885},
}


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def make_charts(bundle: AVMBundle, valuation: dict, name: str, out: Path):
    h = bundle.holdout
    y, p, b = h["y"] / 1e3, h["pred"] / 1e3, h["baseline"] / 1e3
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=130)
    fig.suptitle("Harborview Homes Realty (fictional) - AVM demo results (synthetic data)",
                 x=0.01, ha="left", fontsize=13, color=INK, fontweight="bold")

    ax = axes[0, 0]
    ax.scatter(y, b, s=10, color=ORANGE, alpha=0.45, label="Ridge baseline", edgecolors="none")
    ax.scatter(y, p, s=10, color=BLUE, alpha=0.45, label="Gradient boosting", edgecolors="none")
    lim = [0, np.percentile(y, 99.5) * 1.05]
    ax.plot(lim, lim, color=INK2, linewidth=1, linestyle="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    hb, hg = bundle.metrics["holdout_baseline"], bundle.metrics["holdout_gbm"]
    ax.legend(title=None, frameon=False, loc="upper left",
              labels=[f"Ridge baseline (MAPE {hb['MAPE']:.2f}%)", f"Gradient boosting (MAPE {hg['MAPE']:.2f}%)"])
    style(ax, "Holdout: predicted vs actual price", "Actual price (k USD)", "Predicted price (k USD)")

    ax = axes[0, 1]
    imp = pd.DataFrame(bundle.importance).sort_values("mae_increase")
    ax.barh(imp["feature"], imp["mae_increase"] / 1e3, xerr=imp["std"] / 1e3, color=BLUE, height=0.6,
            error_kw={"ecolor": INK2, "lw": 1})
    style(ax, "Global permutation importance", "MAE increase when shuffled (k USD)", "")

    ax = axes[1, 0]
    order = np.argsort(y)[:: max(1, len(y) // 60)]
    xs = np.arange(len(order))
    ax.vlines(xs, h["lower"][order] / 1e3, h["upper"][order] / 1e3, color=BLUE, alpha=0.5, linewidth=2,
              label=f"{int(bundle.interval_level * 100)}% interval")
    ax.scatter(xs, y[order], color=INK, s=12, zorder=3, label="Actual price")
    cov = bundle.metrics["holdout_interval"]["coverage"]
    ax.legend(frameon=False, loc="upper left", title=f"holdout coverage {cov * 100:.1f}%", title_fontsize=9)
    style(ax, "Prediction intervals (sample of holdout homes, sorted)", "Home (sorted by actual price)",
          "Price (k USD)")

    ax = axes[1, 1]
    d = valuation["drivers"]
    feats = [x["feature"] for x in d][::-1]
    eff = [x["effect"] / 1e3 for x in d][::-1]
    ax.barh(feats, eff, color=[BLUE if e >= 0 else ORANGE for e in eff], height=0.6)
    ax.axvline(0, color=INK2, linewidth=1)
    for i, e in enumerate(eff):
        ax.text(e + (1 if e >= 0 else -1), i, f"{e:+.0f}k", va="center",
                ha="left" if e >= 0 else "right", fontsize=8, color=INK)
    lo_, hi_ = min(eff + [0]), max(eff + [0])
    pad = (hi_ - lo_) * 0.18 + 5
    ax.set_xlim(lo_ - pad, hi_ + pad)
    style(ax, f"Local drivers for property {name.split('_')[0]}: est. {valuation['estimate'] / 1e3:,.0f}k "
              f"vs typical home {valuation['reference_estimate'] / 1e3:,.0f}k",
          "Effect vs typical home (k USD)", "")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out / "demo_dashboard.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="retrain even if a saved model exists")
    a = ap.parse_args()
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    data_path = ROOT / "data" / "listings.csv"
    model_path = ROOT / "models" / "avm_bundle.joblib"
    if not data_path.exists():
        generate_listings().to_csv(data_path, index=False)
    if a.retrain or not model_path.exists():
        bundle = train_bundle(pd.read_csv(data_path))
        bundle.save(model_path)
    bundle = AVMBundle.load(model_path)

    client = TestClient(create_app(bundle=bundle))
    results = {"health": client.get("/health").json(), "valuations": {}, "comps": {}}
    for name, prop in DEMO_PROPERTIES.items():
        r = client.post("/valuate", json={"property": prop, "explain": True})
        r.raise_for_status()
        results["valuations"][name] = r.json()
        c = client.post("/comps", json={"property": prop, "k": 5})
        c.raise_for_status()
        results["comps"][name] = c.json()
    bad = client.post("/valuate", json={"property": {**DEMO_PROPERTIES["A_riverside_townhouse"], "size_m2": -5}})
    results["validation_example"] = {"status_code": bad.status_code, "detail": bad.json()["detail"][0]["msg"]}

    m = bundle.metrics
    results["metrics"] = m
    results["permutation_importance"] = bundle.importance
    (out / "demo_results.json").write_text(json.dumps(results, indent=2))
    make_charts(bundle, results["valuations"]["D_ironworks_fixer_upper"], "D_ironworks_fixer_upper", out)

    lines = ["# Demo results (synthetic data)", "",
             "| Model | CV MAE (USD) | CV MAPE | CV R² | Holdout MAE | Holdout MAPE | Holdout R² |",
             "|---|---|---|---|---|---|---|"]
    for label, cv, ho in [("Ridge baseline (log price)", "cv_baseline", "holdout_baseline"),
                          ("Gradient boosting (log price/m²)", "cv_gbm", "holdout_gbm")]:
        c, hh = m[cv]["mean"], m[ho]
        s = m[cv]["std"]
        lines.append(f"| {label} | {c['MAE']:,.0f} ± {s['MAE']:,.0f} | {c['MAPE']:.2f}% ± {s['MAPE']:.2f} | "
                     f"{c['R2']:.4f} | {hh['MAE']:,.0f} | {hh['MAPE']:.2f}% | {hh['R2']:.4f} |")
    hi_ = m["holdout_interval"]
    raw = m["holdout_interval_raw"]
    lines += ["", f"Prediction interval (nominal {hi_['nominal']:.0%}): raw quantile coverage {raw['coverage']:.1%} "
              f"(mean width {raw['mean_width_pct']:.1f}%), after conformal calibration {hi_['coverage']:.1%} "
              f"(mean width {hi_['mean_width_pct']:.1f}% of price), holdout n={m['n_test']}.", "",
              "## Demo valuations", "",
              "| Property | Estimate | Interval | Comps value | Top driver |", "|---|---|---|---|---|"]
    for name, v in results["valuations"].items():
        top = v["drivers"][0]
        lines.append(f"| {name} | {v['estimate']:,.0f} | {v['lower']:,.0f} – {v['upper']:,.0f} | "
                     f"{results['comps'][name]['comps_value']:,.0f} | {top['feature']} ({top['effect']:+,.0f}) |")
    lines += ["", "## Permutation importance (MAE increase, USD)", ""]
    lines += [f"- {r['feature']}: {r['mae_increase']:,.0f} ± {r['std']:,.0f}" for r in bundle.importance]
    lines += ["", f"Validation example: size_m2=-5 -> HTTP {results['validation_example']['status_code']} "
              f"({results['validation_example']['detail']})"]
    (out / "demo_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
