import csv, json, collections
from pathlib import Path


def rows(f):
    with open(Path("data") / (f + ".csv"), encoding="utf-8-sig") as h:
        r = csv.reader(h)
        next(r)
        yield from r


y = collections.defaultdict(set)
for i, h in rows("train_interactions"):
    y[i].add(h)
x = {i: tuple(sorted(json.loads(s))) for i, s in rows("user_features")}
a = set(x[i] for i in y)
for j in [1, 2, 3, 4]:
    tr = [i for i in y if min(4, len(x[i])) == j]
    te = [s for i, s in x.items() if i not in y and min(4, len(s)) == j]
    print(j, len(tr), len(te), sum(s in a for s in te))
s = dict(rows("symptoms"))
h = dict(rows("items"))
c = collections.Counter()
w = collections.Counter()
for i, v in y.items():
    if len(x[i]) == 1 and s[str(x[i][0])] == "咳嗽":
        for k in v:
            c[h[k]] += 1
            w[h[k]] += 2 / (5 + len(v))
print(c.most_common(8), w.most_common(8))
