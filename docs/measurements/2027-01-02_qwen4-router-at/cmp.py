# cmp.py <err file>: per layer, CPU vs GPU router at the chosen position: same top-k set, gap (k-th minus (k+1)-th)
import sys, re
rows = {}
for line in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r"router (cpu|gpu) pos (\d+) layer (\d+) gap (\S+) top (.*)", line)
    if m:
        who, pos, il, gap, top = m.groups()
        ids = [int(t.split(":")[0]) for t in top.split()]
        lg = [float(t.split(":")[1]) for t in top.split()]
        rows.setdefault(int(il), {})[who] = (float(gap), ids, lg)
first = None
for il in sorted(rows):
    c, g = rows[il]["cpu"], rows[il]["gpu"]
    k = len(c[1]) - 1
    same = set(c[1][:k]) == set(g[1][:k])
    dmax = max(abs(a - b) for a, b in zip(c[2], g[2]))
    flag = "" if same else "  <-- top-%d differs: cpu %s gpu %s" % (k, sorted(set(c[1][:k]) - set(g[1][:k])), sorted(set(g[1][:k]) - set(c[1][:k])))
    if not same and first is None:
        first = il
    print("layer %2d  gap cpu %.6f gpu %.6f  max|dlogit| of the top %d %.6f%s" % (il, c[0], g[0], k + 1, dmax, flag))
print("first layer with a different top-%d: %s" % (k, first))
