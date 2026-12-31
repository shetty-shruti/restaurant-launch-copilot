# mypy: ignore-errors
# (one-off eval experiment script, not part of the app; not type-checked)
"""Short-answer check (eval/RESULTS.md, 2026-12-30): word counts of saved answers per arm."""

import json
import statistics as st
from math import comb

R = "eval/runs/"


def L(f):
    return {x["id"]: x for x in json.load(open(R + f, encoding="utf-8"))["results"]}


arms = {
    "today": {
        **L("20261230-115648_judge_batch-current-regression.json"),
        **L("20261230-103344_judge_ceiling-rejudge.json"),
    },
    "before": {
        **L("20261230-115648_judge_batch-multi-regression.json"),
        **L("20261230-103520_judge_ceiling-multi.json"),
    },
    "fixed": {
        **L("20261230-132157_judge_batch-fixed-combined.json"),
        **L("20261230-140910_judge_batch-fixed-h2-combined.json"),
    },
}
cut = json.load(open(R + "cut_comparison.json", encoding="utf-8"))[
    "several-8 + each search's match"
]
ids = sorted(i for i in arms["fixed"] if arms["fixed"][i]["gold"])


def w(x):
    return len(x["response"]["answer"].split())


print("covered", len(ids))
for a, d in arms.items():
    ws = [w(d[i]) for i in ids]
    print(
        a,
        "median words",
        st.median(ws),
        "<=40:",
        sum(v <= 40 for v in ws),
        "<=25:",
        sum(v <= 25 for v in ws),
        "mean input tok",
        round(st.mean(d[i]["response"]["input_tokens"] for i in ids)),
    )


# rank correlation words vs input tokens within each arm
def spear(xs, ys):
    def rk(v):
        return {i: r for r, i in enumerate(sorted(range(len(v)), key=lambda k: v[k]))}

    rx, ry = rk(xs), rk(ys)
    n = len(xs)
    return 1 - 6 * sum((rx[i] - ry[i]) ** 2 for i in range(n)) / (n * (n * n - 1))


for a, d in arms.items():
    print(
        a,
        "spearman words~input tokens",
        round(spear([w(d[i]) for i in ids], [d[i]["response"]["input_tokens"] for i in ids]), 2),
    )
print()
for i in ids:
    f = arms["fixed"][i]
    if w(f) <= 40 or any(w(arms[a][i]) <= 40 for a in arms):
        gold = set(f["gold"])
        pos = [
            n
            for n, c in enumerate(f["response"]["retrieved"], 1)
            if f"{c['source']} {c['section'] or '(whole doc)'}" in gold
        ]
        print(
            i,
            {a: w(arms[a][i]) for a in arms},
            "grades",
            {a: arms[a][i]["correctness"] for a in arms},
            "fixed: tok",
            f["response"]["input_tokens"],
            "nsrc",
            len(f["response"]["retrieved"]),
            "gold pos",
            pos,
            "passages",
            f"{len(cut[i]['passages_sent'])}/{len(cut[i]['needed'])}" if i in cut else "",
            "kept" if "kept_from" in f else "",
            "| missing:",
            f["verdict"]["missing_facts"][:3],
        )
print()

for a, d in arms.items():
    ans = [i for i in ids if not d[i]["declined"]]
    terse = [i for i in ans if w(d[i]) <= 40]
    tt = [d[i]["response"]["input_tokens"] for i in terse]
    ot = [d[i]["response"]["input_tokens"] for i in ans if i not in terse]
    pct = [
        round(100 * sum(o < t for o in [d[j]["response"]["input_tokens"] for j in ans]) / len(ans))
        for t in tt
    ]
    print(
        a,
        "answered",
        len(ans),
        "terse",
        len(terse),
        terse,
        "wrongly declined covered",
        [i for i in ids if d[i]["declined"]],
        "terse input mean",
        round(st.mean(tt)) if tt else None,
        "others",
        round(st.mean(ot)),
        "terse input percentiles",
        pct,
    )


# one-sided Fisher exact: fixed 7/69 vs before 3/69
def fisher(a, b, n):
    tot = a + b
    return sum(comb(n, k) * comb(n, tot - k) for k in range(a, tot + 1)) / comb(2 * n, tot)


print("p (7 vs 3 of 69):", round(fisher(7, 3, 69), 3))
