"""Short-reglen regnet med TradeZero Europes rigtige vilkår: lån købes i hele 100 aktier til en pris pr. aktie,
0,99 USD pr. ordre under 200 aktier, mindst 2,50 USD i sikkerhed pr. aktie og ingen short under 500 USD på kontoen."""
import sys
from datetime import date

import numpy as np
from . import short_live as L
from . import smaa_hent as H
from .regnskab import maanedsafkast

MIN_KONTO = 500
PRISER = [0, .005, .01, .02, .035, .05, .1, .24, .5]
TABEL = {"WIMI": (.00537, .0105), "LIDR": (.00693, .01), "PPCB": (.03516, .24), "TKLF": (.00593, .01), "ATPC": (.00855, .015)}  # tradezero.com/locates, 14.-20. dec. 2026


def hent():
    A = H.saved("aktier", H.assets)
    adj = H.saved("dag_split", lambda: H.daily(sorted(A), "split"))
    raw = H.saved("dag_raa", lambda: H.daily([s for s in sorted(A) if s in adj], "raw"))
    ev = H.saved("spring", lambda: H.events(raw, adj))
    big = {d: [e for e in x if e[1] >= .5] for d, x in ev.items()}
    H.saved("minutter", lambda: H.intraday({d: x for d, x in big.items() if x}))


def kurtage(n):
    return .99 if n < 200 else max(.99, .005 * n)


def handel(t, eq, laan, mult):
    """(afkast i USD, lånepris som andel af beløbet). Lånet købes først, når signalet er der, så intet lån går til spilde."""
    px, x = t["salg"], t["koeb"] / t["salg"]
    n = int(eq / L.SLOTS / max(px, 2.5))
    if n < 1:
        return None
    v, s = n * px, L.slip(px, t["omsaetning"]) * mult
    lan = laan * 100 * -(-n // 100) if laan < 1 else (laan - 1) * v      # over 1: procent af beløbet
    return v * ((1 - s) - x * (1 + s)) - 2 * kurtage(n) - lan, lan / v


def maaneder(T, cap, laan, mult):
    """Månedsafkast, hvor kontoen starter forfra på cap hver måned."""
    me, eq, cur, andel, r = {}, cap, None, [], []
    for d in sorted(T):
        m = date.fromordinal(d).strftime("%Y-%m")
        if m != cur:
            cur, eq = m, cap
        base = eq
        for t in T[d]:
            h = handel(t, base, laan, mult)
            if h:
                eq += h[0]; andel.append(h[1]); r.append(h[0] / (base / L.SLOTS))
        me[m] = eq / cap - 1
    return me, andel, r


def forloeb(T, cap, laan, mult, ms):
    """Rigtigt forløb fra hver startmåned i 12 måneder. Under 500 USD er det slut."""
    ud, slut = 0, []
    for i in range(len(ms) - 11):
        eq, stop = cap, False
        for d in sorted(T):
            if not ms[i] <= date.fromordinal(d).strftime("%Y-%m") <= ms[i + 11]:
                continue
            if eq < MIN_KONTO:
                stop = True; break
            eq += sum(h[0] for h in (handel(t, eq, laan, mult) for t in T[d]) if h)
        ud += stop or eq < MIN_KONTO; slut.append(eq / cap)
    return ud / len(slut), np.median(slut), np.mean(np.array(slut) < 1)


def main():
    ev, mi = H.saved("spring", dict), H.saved("minutter", dict)
    T = {}
    for d in sorted(ev):
        e = {x[0]: (x[1], x[3]) for x in ev[d] if x[1] >= .5}
        t = L.day_trades(e, {s: a for s, a in mi.get(d, {}).items() if s in e})
        if t:
            T[d] = t
    aar = lambda a, b: {d: t for d, t in T.items() if a <= date.fromordinal(d).year <= b}
    for a, b in ((2016, 2020), (2021, 2024), (2025, 2026), (2021, 2026)):
        U = aar(a, b)
        ms = [f"{y}-{m:02d}" for y in range(a, b + 1) for m in range(1, 13)][2 if a == 2016 else 0:]
        px = [t["salg"] for x in U.values() for t in x]
        print("TZ", a, b, "handler", len(px), "kurs 10/25/50/75 %", np.percentile(px, [10, 25, 50, 75]).round(2), "under 2,50:", round(np.mean(np.array(px) < 2.5), 2))
        for cap in (500, 750, 5000):
            for laan in PRISER + [1.02, 1.05, 1.1]:
                o = []
                for mult in (1, 2):
                    me, an, r = maaneder(U, cap, laan, mult)
                    o.append("%+.1f%%/md (snit %+.1f%% t%.1f, værste md %.0f%%)" % (100 * maanedsafkast(me, ms), 100 * np.mean(r), np.mean(r) / np.std(r) * len(r) ** .5, 100 * min(me.values())))
                f = forloeb(U, cap, laan, 1, ms) if cap < 5000 or laan == 0 else (0, 0, 0)
                print("TZ", a, b, "start", cap, "lån", f"{laan} USD/aktie" if laan < 1 else f"{100 * (laan - 1):.0f}%", "= snit %.1f%% median %.1f%% af beløbet |" % (100 * np.mean(an), 100 * np.median(an)),
                      " | hård ".join(o), "| 12 md: under 500 USD %.0f%%, median slut x%.2f, tab %.0f%%" % (100 * f[0], f[1], 100 * f[2]))
    # Ugen, hvor TradeZero selv viser priserne
    for d in range(date(2026, 12, 14).toordinal(), date(2026, 12, 24).toordinal()):
        for t in T.get(d, []):
            print("UGE handel", date.fromordinal(d), t["sym"], "spring %.0f%% brutto %+.0f%%" % (100 * t["spring"], 100 * (1 - t["koeb"] / t["salg"])), "lån %s" % [f"{100 * p / t['salg']:.2f}%" for p in TABEL.get(t["sym"], ())])
        for e in ev.get(d, []):
            if e[0] in TABEL:
                print("UGE tabel", date.fromordinal(d), e[0], "spring %.0f%%" % (100 * e[1]), "lån %s af kursen" % [f"{100 * p / e[2]:.2f}%" for p in TABEL[e[0]]])
    adj = H.saved("dag_split", dict)
    for s in TABEL:
        a = adj.get(s)
        if a is not None:
            print("UGE kurser", s, [(str(date.fromordinal(int(b[0])))[5:], "åbning %+.0f%%" % (100 * (b[1] / p[4] - 1)), "top %+.0f%%" % (100 * (b[2] / p[4] - 1)), "lån snit %.2f%% højst %.2f%%" % (100 * TABEL[s][0] / b[1], 100 * TABEL[s][1] / b[1])) for p, b in zip(a[-8:-1], a[-7:])])


if __name__ == "__main__":
    hent() if len(sys.argv) > 1 else main()
