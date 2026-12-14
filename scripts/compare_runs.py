"""Compare per-epoch VALIDATION metrics of two SODA logs at the same epoch (test is never looked at here)."""
import re
import sys


def parse(path):
    lines = open(path, errors="ignore").read().replace("\r", "\n").split("\n")
    out, ep, phase = [], None, "main"
    for i, l in enumerate(lines):
        m = re.search(r"Epoch (\d+) starts", l)
        if m:
            ep = int(m.group(1))
        if "start finetuning" in l:
            phase, ep = "ft", None
        if "Validation by group" in l:
            row = {}
            for l2 in lines[i + 2:i + 6]:
                p = l2.split()
                if len(p) >= 8:
                    row[p[0]] = dict(R10=float(p[2]), N10=float(p[4]), P2=float(p[6]))
            out.append((phase, ep, row))
    return out


ref, new = parse(sys.argv[1]), parse(sys.argv[2])
rk = {(ph, e): r for ph, e, r in ref}
hdr = ["phase", "ep", "all R@10 title->+img", "hot R@10", "new Prefix2@10"]
print(f"{hdr[0]:<6}{hdr[1]:>4} | {hdr[2]:>22} | {hdr[3]:>16} | {hdr[4]:>16}")
for ph, e, r in new:
    o = rk.get((ph, e))
    if not o or "all" not in r or "all" not in o:
        continue
    f = lambda g, k: f"{o[g][k]:.4f}->{r[g][k]:.4f}"
    print(f"{ph:<6}{e:>4} | {f('all', 'R10'):>22} | {f('hot', 'R10'):>16} | {f('new', 'P2'):>16}")
for ph in ["main", "ft"]:
    b = lambda L: max([(r["all"]["N10"], e) for p, e, r in L if p == ph and "all" in r] or [(0, None)])
    print(f"{ph}: best valid NDCG@10 (value, epoch)  title={b(ref)}  title+img so far={b(new)}")
