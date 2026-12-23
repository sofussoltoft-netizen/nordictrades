"""Regner ranglisterne ud og skriver site/data.json."""
import json
import math
from collections import defaultdict

from . import config as C
from .strategies import LIVE

MIN_DAYS, MIN_TRADES, T_LIMIT = 40, 30, 2.9   # 2,9: ca. 5 % risiko for mindst én falsk vinder blandt 30


def tstat(x):
    n = len(x)
    if n < 10:
        return None
    m = sum(x) / n
    s = math.sqrt(sum((y - m) ** 2 for y in x) / (n - 1))
    return m / s * math.sqrt(n) if s > 0 else None


def strategy_row(s, bots, control):
    mine = [bots[f"{s['id']}-{i + 1}"] for i in range(len(s["variants"]))]
    n = len(mine)
    avg = sum(b["afkast"] for b in mine) / n
    plus = sum(b["afkast"] > 0 for b in mine)
    days = min(len(b["kurve"]) for b in mine)
    trades = sum(b["handler"] for b in mine)
    daily = []
    for i in range(days):
        daily.append(sum(b["kurve"][i][1] / (b["kurve"][i - 1][1] if i else C.START_CAPITAL) - 1 for b in mine) / n)
    t = tstat(daily)
    beats = control is not None and avg > control
    if days < MIN_DAYS or trades < MIN_TRADES:
        verdict = "for tidligt"
    elif avg > 0 and plus * 3 >= 2 * n and beats:
        verdict = "vinder" if t is not None and t >= T_LIMIT else "foran, kan være held"
    else:
        verdict = "taber"
    return dict(id=s["id"], navn=s["name"], marked=s["market"], type=s["kind"], tekst=s["text"], afkast=avg,
                plus=plus, varianter=n, handler=trades, dage=days, t=t, slaar_kontrol=beats, dom=verdict,
                foer_gebyr=sum(b["foer_gebyr"] for b in mine) / n)


def build(root, eq, tr, live, status, now, extra=None):
    curve, tb = defaultdict(list), defaultdict(list)
    for r in eq:
        curve[r["bot"]].append([r["dag"], float(r["saldo"])])
    for r in tr:
        tb[r["bot"]].append(r)

    def bot(bid, navn, variant, sid, marked):
        lv = live.get(bid, {})
        t = tb[bid] + lv.get("handler", [])
        saldo = lv.get("saldo", curve[bid][-1][1] if curve[bid] else C.START_CAPITAL)
        net = [float(x["netto"]) for x in t]
        gross = sum(float(x["brutto"]) for x in t)
        return dict(id=bid, navn=navn, variant=variant, strategi=sid, marked=marked, saldo=saldo,
                    afkast=saldo / C.START_CAPITAL - 1, handler=len(t), vundet=sum(x > 0 for x in net),
                    omkostninger=gross - sum(net), foer_gebyr=gross / C.START_CAPITAL,
                    kurve=curve[bid], aabne=lv.get("aabne", []))

    bots = {}
    for s in LIVE:
        for i, lab in enumerate(s["labels"]):
            b = bot(f"{s['id']}-{i + 1}", s["name"], lab, s["id"], s["market"])
            bots[b["id"]] = b
    k = bot("kontrol", "Kontrol: hold SPY", "", "", "aktier")
    has_control = bool(curve["kontrol"] or "kontrol" in live)
    strategies = [strategy_row(s, bots, k["afkast"] if has_control else None) for s in LIVE]
    recent = sorted((dict(t, brutto=float(t["brutto"]), netto=float(t["netto"]), ind=int(t["ind"]), ud=int(t["ud"]),
                          koeb=float(t["koeb"]), salg=float(t["salg"]))
                     for x in [*tb.values(), *(v["handler"] for v in live.values())] for t in x),
                    key=lambda t: -t["ud"])[:100]
    reports = [dict(dato=p.stem, tekst=p.read_text()) for p in sorted((root / "analyser").glob("*.md"), reverse=True)]
    hist = root / "data" / "historisk_test.json"
    sweeps = [json.loads(p.read_text()) for p in sorted((root / "data").glob("varianttest_*.json"))]
    out = dict(opdateret=int(now), startkapital=C.START_CAPITAL, status=status, strategier=strategies,
               bots=list(bots.values()), kontrol=k if has_control else None, handler=recent, analyser=reports,
               historisk=json.loads(hist.read_text()) if hist.exists() else None,
               varianttest=sweeps, short=(extra or {}).get("short"), nasdaq=(extra or {}).get("nasdaq"), meldinger=(extra or {}).get("meldinger"), revolutx=(extra or {}).get("revolutx"), live=(extra or {}).get("live"), vild=(extra or {}).get("vild"), dybe=(extra or {}).get("dybe"),
               krav=dict(dage=MIN_DAYS, handler=MIN_TRADES, t=T_LIMIT))
    (root / "site").mkdir(exist_ok=True)
    (root / "site" / "data.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    return out
