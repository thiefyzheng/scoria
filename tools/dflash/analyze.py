import json, re, sys
res = json.load(open(sys.argv[1]))
VER = {2: 8.0, 3: 9.7, 4: 12.0, 5: 13.8, 6: 15.8, 7: 18.0, 8: 20.2}   # measured verify+commit ms per window M (XTX, pack G)
DRAFT_MS = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5           # estimated DFlash2 drafter cost per round
def sim(ks, n):   # rounds over anchors: accept min(k, n) drafts, then a bonus token
    a, toks, rounds = 0, 0, 0
    while a < len(ks):
        acc = min(ks[a], n); toks += acc + 1; rounds += 1; a += acc + 1
    return toks, rounds
for group, sel in [("from-scratch (24)", lambda r: r["name"].startswith("p")), ("code-edit (6)", lambda r: not r["name"].startswith("p"))]:
    R = [r for r in res if sel(r)]
    print(f"{group}: {sum(len(r['k']) for r in R)} anchors")
    for key in ("k", "kplain"):
        line = []
        for n in range(1, 8):
            t = rr = 0
            for r in R:
                a, b = sim(r[key], n); t += a; rr += b
            al = t / rr
            line.append(f"n={n}: AL {al:.2f} -> {1000 * al / (VER[n + 1] + DRAFT_MS):.0f} tok/s")
        print(("  selector " if key == "k" else "  argmax   ") + " | ".join(line))
