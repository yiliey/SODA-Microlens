"""Quick stats + global time split for MicroLens-100K.
Usage: python microlens_stats.py <pairs.csv> <title_en.csv>
"""
import sys
import pandas as pd, numpy as np

df = pd.read_csv(sys.argv[1])
df["t"] = pd.to_datetime(df.timestamp, unit="ms")
print(f"interactions={len(df):,} users={df.user.nunique():,} items={df.item.nunique():,}")
print(f"duplicate user-item pairs={df.duplicated(['user','item']).sum():,}")
print(f"time range: {df.t.min()} -> {df.t.max()}")
uc, ic = df.user.value_counts(), df.item.value_counts()
print(f"per-user interactions: min={uc.min()} median={uc.median():.0f} mean={uc.mean():.2f} max={uc.max()}")
print(f"per-item interactions: min={ic.min()} median={ic.median():.0f} mean={ic.mean():.2f} max={ic.max()}")
print("interactions per month:"); print(df.t.dt.to_period("M").value_counts().sort_index().to_string())

df = df.sort_values("timestamp")
t1, t2 = df.timestamp.quantile(0.8), df.timestamp.quantile(0.9)
print(f"\nsplit: T1={pd.to_datetime(t1,unit='ms')}  T2={pd.to_datetime(t2,unit='ms')}")
train, valid, test = df[df.timestamp < t1], df[(df.timestamp >= t1) & (df.timestamp < t2)], df[df.timestamp >= t2]
print(f"train={len(train):,} valid={len(valid):,} test={len(test):,}")
seen = df[df.timestamp < t2].item.value_counts()          # history before the test period
cnt = test.item.map(seen).fillna(0)
for name, m in [("new (0 before test)", cnt == 0), ("cold (1-10)", (cnt >= 1) & (cnt <= 10)), ("hot (>10)", cnt > 10)]:
    print(f"test {name}: {m.sum():,} interactions ({m.mean()*100:.1f}%), {test[m].item.nunique():,} items")
hist_users = set(df[df.timestamp < t2].user)
print(f"test interactions whose user has prior history: {test.user.isin(hist_users).mean()*100:.1f}%")

titles = pd.read_csv(sys.argv[2], header=None, names=["item", "title"])
L = titles.title.fillna("").str.split().str.len()
print(f"\ntitles={len(titles):,} words: median={L.median():.0f} mean={L.mean():.1f}; empty={(L==0).sum()}")
print(titles.sample(15, random_state=0).to_string(index=False))
