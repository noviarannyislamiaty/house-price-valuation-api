import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_generate_data_cli(tmp_path):
    out = tmp_path / "l.csv"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_data.py"), "--n", "150",
                        "--seed", "3", "--out", str(out)], capture_output=True, text=True, check=True)
    assert "wrote 150 rows" in r.stdout
    df = pd.read_csv(out)
    assert len(df) == 150 and "price" in df


def test_committed_sample_data_matches_generator():
    from avm.data import generate_listings
    p = ROOT / "data" / "listings.csv"
    df = pd.read_csv(p)
    regen = generate_listings(len(df), seed=42)
    assert df["price"].tolist() == regen["price"].tolist()
