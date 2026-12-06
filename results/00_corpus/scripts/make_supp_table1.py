"""Supplementary Table 1: every data source (Experiment_ID) in the released corpus.

Inputs: data/data_vitro.csv, data/data_vivo.csv, data/Original_LNPDB.csv,
results/00_corpus/inputs/tag_rename.json (upstream experiment tags that were renamed),
results/00_corpus/inputs/ncbi_esummary.json (NCBI esummary record per PMID: first author, DOI).

Run:  python3 -I results/00_corpus/scripts/make_supp_table1.py
Outputs: results/00_corpus/outputs/Supplementary_Table_1.xlsx and
         results/00_corpus/outputs/Supplementary_Table_1__Data_sources.csv
"""
import csv
import datetime
import io
import json
import os
import re
import zipfile

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SUPP = os.path.join(ROOT, "results", "00_corpus", "outputs"); os.makedirs(SUPP, exist_ok=True)


def read(path):
    return pd.read_csv(os.path.join(ROOT, path), dtype=str, keep_default_na=False,
                       low_memory=False)


def load_json(path):
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f)


corpus = pd.concat([read("data/data_vitro.csv"), read("data/data_vivo.csv")],
                   ignore_index=True)
up = read("data/Original_LNPDB.csv")
ren = {r["old"]: r["new"] for r in load_json("results/00_corpus/inputs/tag_rename.json")["rename"]}
upstream = {ren.get(e, e): e for e in up.Experiment_ID}
upstream_pmids = set(up.Publication_PMID)
esum = load_json("results/00_corpus/inputs/ncbi_esummary.json")["result"]

_canon = {}


def canon(s):
    if s not in _canon:
        m = Chem.MolFromSmiles(s)
        assert m is not None, f"unparseable IL_SMILES: {s!r}"
        _canon[s] = Chem.MolToSmiles(m)
    return _canon[s]


head = ["Experiment ID", "First author", "PMID", "DOI", "Rows",
        "Unique ionizable lipids", "In original LNPDB"]
rows = []
for eid, g in corpus.groupby("Experiment_ID", sort=True):
    pmids, dois = set(g.Publication_PMID), set(g.Publication_DOI)
    assert len(pmids) == 1 and len(dois) == 1, (eid, pmids, dois)
    pmid, doi = pmids.pop(), dois.pop()
    rec = esum[pmid]
    ncbi_doi = [a["value"] for a in rec["articleids"] if a["idtype"] == "doi"]
    assert ncbi_doi and ncbi_doi[0].lower() == doi.lower(), (eid, doi, ncbi_doi)
    assert rec["sortfirstauthor"], eid
    assert (g.IL_SMILES != "").all(), (eid, "blank IL_SMILES")
    inup = eid in upstream
    if not inup and pmid in upstream_pmids:
        print(f"CHECK {eid}: not an upstream tag, but PMID {pmid} is in the upstream file")
    rows.append([eid, rec["sortfirstauthor"], pmid, doi, len(g),
                 len({canon(s) for s in g.IL_SMILES}), "Yes" if inup else "No"])

assert sum(r[4] for r in rows) == len(corpus)
n_up = sum(r[6] == "Yes" for r in rows)
n_lipids = len({canon(s) for s in corpus.IL_SMILES})

NOTE = (f"Supplementary Table 1. Data sources of the released corpus: {len(rows)} experiments,"
        f" {len(corpus):,} rows (in vitro and in vivo combined), {n_lipids:,} unique ionizable"
        " lipids. Lipids are counted as distinct RDKit canonical SMILES; a lipid shared between"
        " experiments is counted in each, so the lipid column does not sum to the corpus total."
        f" 'In original LNPDB' marks the {n_up} experiments present in the upstream LNPDB release,"
        " matched after experiment tag renames; it describes the experiment, and the row count is"
        " the released one, including any rows added or removed since that release.")

stem = "Supplementary_Table_1"
with open(os.path.join(SUPP, f"{stem}__Data_sources.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(head)
    w.writerows(rows)

wb = Workbook()
ws = wb.active
ws.title = "Data sources"
ws.cell(1, 1, NOTE).font = Font(italic=True)
ws.cell(1, 1).alignment = Alignment(wrap_text=True, vertical="top")
ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(head))
ws.row_dimensions[1].height = 75
for j, h in enumerate(head, 1):
    ws.cell(3, j, h).font = Font(bold=True)
for i, row in enumerate(rows, 4):
    for j, v in enumerate(row, 1):
        ws.cell(i, j, v)
for letter, width in zip("ABCDEFG", (16, 18, 11, 34, 8, 22, 18)):
    ws.column_dimensions[letter].width = width
ws.freeze_panes = "A4"
buf = io.BytesIO()
wb.save(buf)
# openpyxl stamps the save time into the file; pin it so a rerun is byte-identical.
fixed = datetime.datetime(2026, 1, 1).strftime("%Y-%m-%dT%H:%M:%SZ").encode()
with zipfile.ZipFile(buf) as src, zipfile.ZipFile(os.path.join(SUPP, f"{stem}.xlsx"), "w") as dst:
    for name in src.namelist():
        data = src.read(name)
        if name == "docProps/core.xml":
            data = re.sub(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", fixed, data)
        info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        dst.writestr(info, data)

print(f"{len(rows)} experiments, {len(corpus)} rows, {n_lipids} unique lipids, "
      f"{n_up} in original LNPDB ({sum(r[4] for r in rows if r[6] == 'Yes')} rows)")
for r in rows:
    if r[6] == "Yes" and upstream[r[0]] != r[0]:
        print("renamed", upstream[r[0]], "->", r[0])
