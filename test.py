import json, pandas as pd
f = "runs/math500_4k/results/shots/math500/Qwen3.5-2B/predictions.jsonl"
df = pd.DataFrame(json.loads(l) for l in open(f))
bad = df[df.pred.isna()]
for _, r in bad.head(2).iterrows():
    print("   " + r.output[:400].replace("\n", "\n   "), "\n   [...]\n")
lines = lambda s: [l.strip() for l in s.splitlines() if l.strip()]
df["uniq"] = df.output.map(lambda s: len(set(lines(s))) / max(len(lines(s)), 1))
print(df.groupby(df.pred.isna()).uniq.mean().round(2))