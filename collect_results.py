"""Collects results/<member>/*.json into the group table (Accuracy / macro-F1 on each test split).

    python collect_results.py     # prints a Markdown table and writes results/group_table.tex

The LaTeX table has one row per (member, dataset, model) run and is meant to be included in the
report with \\input{results/group_table.tex} (needs the booktabs package).
"""
import glob
import json
import os

MEMBERS = {"emirhan": "Emirhan", "emre": "Emre", "furkan": "Furkan"}


def load_rows():
    rows = []
    for path in sorted(glob.glob(os.path.join("results", "*", "*.json"))):
        with open(path) as f:
            r = json.load(f)
        rows.append({"member": r["member"], "dataset": r["dataset"], "model": r["model"],
                     "n_test": r.get("n_test"), "accuracy": r["test"]["accuracy"],
                     "macro_f1": r["test"]["macro_f1"]})
    order = list(MEMBERS)
    return sorted(rows, key=lambda r: (order.index(r["member"]) if r["member"] in order else 99,
                                       r["dataset"], r["model"]))


def tex(s):
    return str(s).replace("_", r"\_")


def to_markdown(rows):
    lines = ["| Member | Dataset | Model | Test pairs | Accuracy | Macro-F1 |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {MEMBERS.get(r['member'], r['member'])} | {r['dataset']} | {r['model']} | "
                     f"{r['n_test']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |")
    return "\n".join(lines)


def to_latex(rows):
    out = [r"\begin{table}[ht]", r"\centering",
           r"\caption{Test results of all reward models (pairwise preference accuracy and macro-F1).}",
           r"\label{tab:group-results}", r"\begin{tabular}{lllrcc}", r"\toprule",
           r"Member & Dataset & Model & Test pairs & Accuracy & Macro-F1 \\", r"\midrule"]
    previous = None
    for r in rows:
        if previous is not None and r["member"] != previous:
            out.append(r"\midrule")
        previous = r["member"]
        out.append(f"{MEMBERS.get(r['member'], r['member'])} & {tex(r['dataset'])} & {tex(r['model'])} & "
                   f"{r['n_test']} & {r['accuracy']:.3f} & {r['macro_f1']:.3f} \\\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def main():
    rows = load_rows()
    if not rows:
        print("no results yet")
        return
    print(to_markdown(rows))
    with open(os.path.join("results", "group_table.tex"), "w") as f:
        f.write(to_latex(rows))
    print(f"\n{len(rows)} runs -> wrote results/group_table.tex")


if __name__ == "__main__":
    main()
