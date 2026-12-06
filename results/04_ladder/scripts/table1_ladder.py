"""Table 1: held-out skill of three models across the five split rungs.

Reads the ladder results and the ladder-figure data table; writes outputs/table1_ladder.csv
and outputs/table1_ladder.xlsx. Nothing here is hand-entered: every number is
looked up by (arm, rung, metric) and the script fails if a cell is missing.

  python3 -I results/04_ladder/scripts/table1_ladder.py     (after ladder7.py and results/figures/scripts/fig3_ladder_build_cache.py)

Each model cell holds three metrics separated by " | ": within-experiment
Spearman rho, hit percentile, capture (share of an experiment's hits in the
model's top 10% of rows). The last column is the median count-ECFP4 Tanimoto
from each test row to its nearest training molecule, over all test rows of the
69 scored experiments -- a different population from the hit-level similarity
numbers in the manuscript text, which are experiment-weighted over hits.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RROOT = os.path.dirname(os.path.dirname(HERE))                    # results/
OUTDIR = os.path.join(os.path.dirname(HERE), "outputs")
LADDER = os.path.join(OUTDIR, "ladder7_results.csv")
FIGCACHE = os.path.join(RROOT, "figures", "outputs", "fig3_ladder_data.csv")

RUNGS = [
    ("RAND7", "1 Random"),
    ("MOL7", "2 Exact molecule"),
    ("BUT70_7", "3 Butina 0.7"),
    ("EXP7", "4 Whole experiment"),
    ("LAB7", "5 Whole laboratory"),
]
ARMS = [
    ("pub_agile_mordred", "AGILE + Mordred"),
    ("pub_lion", "LiON"),
    ("mse", "XGBoost baseline"),
]
METRICS = ["rho", "hitpct", "cap10"]
MEDIAN_BLOCK = "B matrix: median nearest-training similarity of test rows"
CHANCE = "0 | 0.50 | 0.10"


def load_ladder():
    vals, nexp = {}, {}
    with open(LADDER) as fh:
        for r in csv.DictReader(fh):
            if r["stratum"] != "all" or r["status"] != "final":
                continue
            key = (r["arm"], r["rung"], r["metric"])
            if key in vals:
                sys.exit(f"duplicate row for {key}; the table would be ambiguous")
            vals[key] = float(r["value"])
            nexp[key] = r["n_exp"]
    return vals, nexp


def load_median():
    out = {}
    with open(FIGCACHE) as fh:
        for r in csv.DictReader(fh):
            if r["block"] == MEDIAN_BLOCK:
                out[r["rung_or_step"]] = float(r["value"])
    return out


def main():
    vals, nexp = load_ladder()
    med = load_median()

    head = ["Split rung"] + [label for _, label in ARMS] + [
        "Median nearest-neighbour Tanimoto"
    ]
    body, notes = [], []
    for rung, rlabel in RUNGS:
        row = [rlabel]
        for arm, alabel in ARMS:
            cells = []
            for m in METRICS:
                key = (arm, rung, m)
                if key not in vals:
                    sys.exit(f"missing {key} in {LADDER}")
                cells.append(f"{vals[key]:.3f}")
            row.append(" | ".join(cells))
            n = nexp[(arm, rung, "rho")]
            if n != "69":
                notes.append(f"{alabel} at {rlabel}: {n} experiments scored, not 69")
        if rung not in med:
            sys.exit(f"missing median nearest-training similarity for {rung} in {FIGCACHE}")
        row.append(f"{med[rung]:.2f}")
        body.append(row)
    body.append(["Chance"] + [CHANCE] * len(ARMS) + ["-"])

    os.makedirs(OUTDIR, exist_ok=True)
    csv_path = os.path.join(OUTDIR, "table1_ladder.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(body)

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font

    wb = Workbook()
    ws = wb.active
    ws.title = "Table_1"
    ws.append(head)
    for row in body:
        ws.append(row)
    for c in ws[1]:
        c.font = Font(bold=True)
    ws[f"A{ws.max_row}"].font = Font(italic=True)
    for col, width in zip("ABCDE", (22, 24, 24, 24, 20)):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows():
        for c in row:
            c.alignment = Alignment(horizontal="center" if c.column > 1 else "left")
    xlsx_path = os.path.join(OUTDIR, "table1_ladder.xlsx")
    wb.save(xlsx_path)

    print(f"wrote {csv_path}")
    print(f"wrote {xlsx_path}")
    print(f"{len(body) - 1} rungs x {len(ARMS)} arms x {len(METRICS)} metrics "
          f"= {(len(body) - 1) * len(ARMS) * len(METRICS)} cells, all present")
    for n in notes:
        print("note:", n)


if __name__ == "__main__":
    main()
