"""Run the full fracture-identification analysis and figure pipeline."""

import argparse
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from analysis import cross_validate, estimate_stability, evaluate, report_stability, split
from figures import draw_all, plot_fig1_flowchart
from labels import CHECKUPS, DEMO, DX, MED


def load_analytic_tables(data_dir: Path):
    """Load the three person-level binary/numeric input tables (UTF-8 CSV)."""
    chk = pd.read_csv(data_dir / "checkups.csv", dtype={"kojin_id": str})
    dx = pd.read_csv(data_dir / "diagnoses.csv", dtype={"kojin_id": str})
    med = pd.read_csv(data_dir / "medications.csv", dtype={"kojin_id": str})

    for name, df in [("checkups", chk), ("diagnoses", dx), ("medications", med)]:
        if df["kojin_id"].duplicated().any():
            raise ValueError(f"Duplicate kojin_id found in {name}.csv")

    if not (set(chk["kojin_id"]) == set(dx["kojin_id"]) == set(med["kojin_id"])):
        raise ValueError("Participant IDs do not match across input files.")

    merged = (
        chk[["kojin_id", "fracture"] + DEMO + CHECKUPS]
        .merge(dx[["kojin_id"] + DX], on="kojin_id", how="inner")
        .merge(med[["kojin_id"] + MED], on="kojin_id", how="inner")
    )
    if merged.isna().any().any():
        raise ValueError("Missing values detected in required analytic columns.")

    y = merged["fracture"].astype(int)
    x = merged[DEMO + CHECKUPS + DX + MED].astype("float32")
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory with private input CSVs")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--flowchart-only", action="store_true", help="Only generate Fig. 1")
    parser.add_argument("--verify-graph", action="store_true", help="Verify full DirectLiNGAM graph on resample 1")
    args = parser.parse_args()

    out = args.out
    if out.exists() and any(out.iterdir()):
        parser.error("Please specify an empty or new output directory.")
    out.mkdir(parents=True, exist_ok=True)

    if args.flowchart_only:
        plot_fig1_flowchart(out)
        print(f"Saved Fig. 1 flowchart to {out}")
        return

    if args.data is None:
        parser.error("--data is required unless --flowchart-only is set.")

    versions = {"python": platform.python_version()}
    for pkg in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "lingam", "matplotlib"]:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            continue
    (out / "versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")

    x, y = load_analytic_tables(args.data)
    train, test = split(y)
    table, curves, plots = evaluate(x, y, train, test, out)
    draw_all(table, curves, plots, out)
    cross_validate(x, y, train, out)

    beta, runs = estimate_stability(x, y, train, out, verify=args.verify_graph)
    shap = pd.read_csv(out / "shap_G.csv", index_col="feature", float_precision="round_trip")["mean_abs_SHAP"]
    report_stability(shap, beta, runs, out)
    print(f"Done. All results and figures saved to {out}")


if __name__ == "__main__":
    main()
