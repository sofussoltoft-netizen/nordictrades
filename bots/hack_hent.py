"""Runde 52: hackede protokoller med egen mønt (DefiLlamas liste, dato) og første omtale i offentlige Telegram-kanaler (klokkeslæt). Skriver navne, tider og overskrifter."""
import json
import re
import time

from .korea_proev import side


def main():
    s, h = side("https://api.llama.fi/protocols"); P = json.loads(h) if s == 200 else []; print("HO protokoller", s, len(P))
    S = {}; G = {}
    for p in P:
        y = (p.get("symbol") or "-").upper()
        if y != "-": S[str(p.get("id"))] = y; S[p["name"].lower()] = y; G[(p.get("parentProtocol") or "").lower()] = y
    s, h = side("https://api.llama.fi/hacks"); H = json.loads(h) if s == 200 and h[:1] == "[" else []; print("HO hacks", s, len(H), h[:200] if not H else sorted(H[0].keys()))
    for x in sorted(H, key=lambda q: q.get("date") or 0):
        if (x.get("date") or 0) < 1640995200: continue
        n = x.get("name") or ""; y = S.get(str(x.get("defillamaId"))) or S.get(n.lower()) or S.get(re.sub(r" (v\d|finance|protocol|exchange|bridge|network|dao)$", "", n.lower())) or "?"
        print("HK", int(x["date"]), y, "%.2f" % ((x.get("amount") or 0) / (1e6 if (x.get("amount") or 0) > 1e5 else 1)), n[:40], "|", (x.get("technique") or "")[:40], "|", (x.get("classification") or "")[:30], "|", ",".join(x.get("chain") or [])[:40] if isinstance(x.get("chain"), list) else "")


if __name__ == "__main__":
    main()
