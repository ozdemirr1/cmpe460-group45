"""Collects results/<member>/*.json into the group table (models x datasets, Accuracy / macro-F1).

    python collect_results.py            # prints a Markdown table, writes results/group_table.tex
"""
import glob
import json
import os

import pandas as pd


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join("results", "*", "*.json"))):
        with open(path) as f:
            r = json.load(f)
        rows.append({"member": r["member"], "dataset": r["dataset"], "model": r["model"],
                     "accuracy": r["test"]["accuracy"], "macro_f1": r["test"]["macro_f1"]})
    if not rows:
        print("no results yet")
        return
    df = pd.DataFrame(rows)
    table = df.pivot_table(index="model", columns="dataset", values=["accuracy", "macro_f1"]).round(3)
    print(df.sort_values(["member", "dataset", "model"]).to_markdown(index=False))
    print()
    print(table.to_string())
    table.to_latex("results/group_table.tex", float_format="%.3f", na_rep="--")
    print("\nwrote results/group_table.tex")


if __name__ == "__main__":
    main()
