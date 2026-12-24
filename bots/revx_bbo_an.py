"""Runde 13, del 11: hvad sker der i ordrebogen? 1) handles der til bogens bedste priser, 2) hvor længe ligger forældede bud, 3) hvad gør de andre, når nogen byder bedre end dem."""
import glob
import os
import numpy as np

MAPPE = "revxdata"


def fremad(t, v, tid):
    """Seneste kendte værdi på tidspunkterne tid (v kan være 2-dim.)."""
    i = np.searchsorted(t, tid, side="right") - 1
    return v[np.maximum(i, 0)]


def fair(z):
    """Midterkurs fra Binance omregnet til parrets valuta, [billede, par]; nan hvis parret ikke er på Binance."""
    par, bi = list(z["par"]), {b: i for i, b in enumerate(z["bi"])}
    rv, tid = z["rv"], z["rt"][:, 1]
    bm = fremad(z["bt"], z["bv"].mean(2), tid)
    rm = rv.mean(2)
    F = np.full(rm.shape, np.nan)
    for q in ("USD", "EUR"):
        r = [rm[:, par.index(f"{c}/{q}")] / bm[:, bi[c + "USDT"]] for c in ("BTC", "ETH", "SOL", "XRP") if f"{c}/{q}" in par]
        b = np.nanmedian(np.array(r), 0)
        k = 60
        c = np.convolve(np.nan_to_num(b, nan=np.nanmedian(b)), np.ones(k) / k)[:len(b)]
        c[:k] = np.nanmedian(b[:k])
        for j, p in enumerate(par):
            a, v = p.split("/")
            if v == q and a + "USDT" in bi:
                F[:, j] = bm[:, bi[a + "USDT"]] * c
    return F


def main():
    fil = sorted(glob.glob(f"{MAPPE}/bbo*.npz"), key=os.path.getsize)[-1]
    z = np.load(fil, allow_pickle=False)
    par, rv, tid = list(z["par"]), z["rv"], z["rt"][:, 1]
    H = {p: z[f"h{i}"] for i, p in enumerate(z["hp"])}
    F = fair(z)
    print("AN", fil, len(tid), "billeder over", round((tid[-1] - tid[0]) / 60), "minutter,", sum(map(len, H.values())), "handler", flush=True)
    bid, ask = rv[:, :, 0], rv[:, :, 1]
    sp = np.nanmedian((ask - bid) / F, 0)
    # skævhed: parrets egen midte mod Binance, løbende median ca. 10 min
    R = []
    for j, p in enumerate(par):
        h = H.get(p)
        if h is None or len(h) < 15 or not np.isfinite(F[:, j]).any() or not .0003 < sp[j] < .03:
            continue
        i = np.searchsorted(tid, h[:, 0]) - 1
        ok = (i >= 0) & (i + 1 < len(tid)); h, i = h[ok], i[ok]
        ref = np.where(h[:, 3] > 0, ask[i, j], bid[i, j]); ref2 = np.where(h[:, 3] > 0, ask[i + 1, j], bid[i + 1, j])
        e = h[:, 3] * (h[:, 1] / ref - 1); e2 = h[:, 3] * (h[:, 1] / ref2 - 1)
        paa = (np.abs(e) < 5e-6) | (np.abs(e2) < 5e-6)
        bedre = (e < -5e-6) & (e2 < -5e-6)
        skaev = np.nanmedian((bid[:, j] + ask[:, j]) / 2 / F[:, j] - 1)
        G = F[:, j] * (1 + skaev)
        aaben = (bid[:, j] > G * 1.0015) | (ask[:, j] < G * .9985)
        sk = np.flatnonzero(np.diff(np.r_[0, aaben.astype(int), 0]))
        dur = (sk[1::2] - sk[::2]) if len(sk) else np.array([])
        R.append((sp[j], p, len(h), np.mean(paa), np.mean(bedre), aaben.mean(), len(dur), np.median(dur) if len(dur) else 0, skaev))
    R.sort()
    print("AN par | halvt døgn: spread, handler | handlet til bogens bedste pris (billedet før eller efter), bedre end bogen | tid hvor en forældet kurs ligger åben (>0,15 %), antal gange, median sekunder | skævhed mod Binance")
    for r in R:
        print("AN %-10s %.2f%% %5d | %3.0f%% %3.0f%% | %5.2f%% %4d %3.0f | %+.2f%%" % (r[1], 100 * r[0], r[2], 100 * r[3], 100 * r[4], 100 * r[5], r[6], r[7], 100 * r[8]))
    a = np.array([r[0] for r in R]); w = np.array([[r[2], r[3], r[4], r[5]] for r in R])
    for navn, q in (("smalle <0,1 %", a < .001), ("0,1-0,25 %", (a >= .001) & (a < .0025)), ("over 0,25 %", a >= .0025)):
        if q.any():
            print("AN SAMLET %-14s %d par, %d handler, til bedste pris %.0f%%, bedre %.0f%%, forældet åben %.2f%% af tiden" % (navn, q.sum(), w[q, 0].sum(), 100 * np.average(w[q, 1], weights=w[q, 0]), 100 * np.average(w[q, 2], weights=w[q, 0]), 100 * w[q, 3].mean()))
    # hvad gør de andre, når nogen byder bedre?
    print("AN == nogen forbedrer bedste bud/udbud mindst 0,05 %, uden at Binance har flyttet sig, i par med spread over 0,15 %: hvad er der sket efter x sekunder?")
    UD = {x: np.zeros(4) for x in (1, 2, 5, 10, 30, 60)}; n = 0
    for sp_, p, *_ in R:
        if sp_ < .0015:
            continue
        j = par.index(p)
        for side in (0, 1):
            v = rv[:, j, side]; f = F[:, j]; s = 1 if side == 0 else -1
            h = H[p]; h = h[h[:, 3] == (-1 if side == 0 else 1)]
            d = s * (v[1:] / v[:-1] - 1)
            for i in np.flatnonzero(d > .0005) + 1:
                if i < 4 or i + 61 >= len(v) or abs(f[i] / f[i - 3] - 1) > .0002 or s * (v[i] / v[i - 3] - 1) < .0004:
                    continue
                n += 1
                for x in UD:
                    w = v[i + 1:i + x + 1]; ens = np.abs(w / v[i] - 1) < 2e-6
                    if ens.all():
                        UD[x][0] += 1
                    else:
                        y = i + 1 + int(np.argmin(ens)); op = s * (v[y] / v[i] - 1) > 0
                        handlet = ((h[:, 0] > tid[i] - 1) & (h[:, 0] < tid[y] + .5)).any()
                        UD[x][1 if op else (2 if handlet else 3)] += 1
    print("AN antal gange:", n)
    for x, u in UD.items():
        print("AN efter %2d s: ligger stadig bedst %.0f%% | overbudt af andre %.0f%% | handlet %.0f%% | trukket tilbage %.0f%%" % (x, *(100 * u / max(n, 1))))


if __name__ == "__main__":
    main()
