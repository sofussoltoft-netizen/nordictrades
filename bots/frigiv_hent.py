"""Runde 47: planlagte frigivelser af mønter (token unlocks) fra DefiLlamas offentlige kalender. Skriver dag, mønt og størrelse i procent af de mønter, der allerede er frigivet. Offentlige oplysninger, ingen kurser."""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

UA = {"User-Agent": "Mozilla/5.0"}; B = "https://defillama-datasets.llama.fi/"


def hent(u):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as r: return json.load(r)
        except Exception: time.sleep(1 + 2 * k)
    return None


def en(s):
    d = hent(B + "emissions/" + s)
    if not d: return s, None, []
    grp = {l: k for k, v in (d.get("categories") or {}).items() for l in (v or [])}; T = {}; H = {}
    for x in (d.get("documentedData") or {}).get("data") or []:
        for q in x["data"]: T.setdefault(q["timestamp"] // 86400, {})[x["label"]] = q["unlocked"] or 0.
    dage = sorted(T); ud = []; lab = sorted({l for v in T.values() for l in v})
    if len(dage) < 30: return s, d, []
    M = np.zeros((dage[-1] - dage[0] + 1, len(lab)))
    for t in dage:
        for l, v in T[t].items(): M[t - dage[0], lab.index(l)] = v
    M = np.maximum.accumulate(M, 0); S = M.sum(1); D = np.diff(S, prepend=S[0])
    for i in range(1, len(S)):
        t = dage[0] + i
        if t < 18993 or t > 20819 or S[i - 1] <= 0: continue                    # 2022-01-01 til 2026-12-31
        p = 100 * D[i] / S[i - 1]; nabo = np.median(D[max(0, i - 15):i + 16])
        if p >= .3 and D[i] > 4 * nabo:
            k = {}
            for j, l in enumerate(lab):
                v = M[i, j] - M[i - 1, j]
                if v > 0: g = grp.get(l, "andet"); k[g] = k.get(g, 0) + v
            stor = max(k, key=k.get) if k else "?"; ud.append((time.strftime("%Y-%m-%d", time.gmtime(t * 86400)), round(p, 2), stor))
    return s, d, ud


def main():
    L = hent(B + "emissionsProtocolsList"); P = hent("https://api.llama.fi/protocols"); sym = {str(p["id"]): p.get("symbol") for p in P}; gid = {p.get("gecko_id"): p.get("symbol") for p in P if p.get("gecko_id")}; navn = {p["name"].lower(): p.get("symbol") for p in P}
    with ThreadPoolExecutor(12) as ex: R = list(ex.map(en, L))
    n = 0
    for s, d, ud in R:
        if d is None or not ud: continue
        m = next((x for x in [sym.get(str(i)) for i in [d.get("pId"), *(d.get("defillamaIds") or [])]] + [gid.get(d.get("gecko_id")), navn.get((d.get("name") or "").lower())] if x and x != "-"), None)
        tok = ((d.get("metadata") or {}).get("token") or "")[:60]; n += len(ud); print("FG", (m or "?").upper(), s, d.get("gecko_id"), tok, "|", " ".join(f"{a}:{p}:{k}" for a, p, k in ud), flush=True)
    print("FG færdig", len(L), "projekter,", n, "frigivelser")


if __name__ == "__main__":
    main()
