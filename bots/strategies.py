"""5 grundtyper x 6 strategier, halvt krypto og halvt aktier, 3 varianter af hver. Dertil k-budsnit.

Reglerne og tallene er valgt på forhånd ud fra kendte idéer, ikke tilpasset historiske data.
Undtagelsen er k-budsnit, som er valgt efter varianttesten (bots/sweep.py), før forsøget gik i gang.
live=False: strategien er kun med i varianttesten, fordi den dumpede der.
En strategi får et Market og et variant-tal og giver:
  score (T,N): NaN = intet køb, ellers køb (højeste tal først)
  exit  (T,N): sælg nu
  stop/target: andel fra købskursen, hold: højst så mange minutter
Der købes kun (ingen short), fordi en konto på få tusinde kroner i praksis ikke kan shorte.
"""
import numpy as np
from . import config as C
from .market import crossed_up, ema, lag, mean, ret, rmax, rmin, rsi, std

np.seterr(all="ignore")
ALL = []


def strategy(id, market, kind, name, text, variants, labels, live=True):
    def deco(fn):
        ALL.append(dict(id=id, market=market, kind=kind, name=name, text=text,
                        variants=variants, labels=labels, fn=fn, live=live))
        return fn
    return deco


def pick(cond, rank):
    return np.where(cond & np.isfinite(rank), rank, np.nan)


def col(x):
    return x[:, None]


def never(mk):
    return np.zeros(mk.c.shape, bool)


T, M, B, N, R = "trend", "mean reversion", "breakout", "begivenhed", "relation"

# ---------------------------------------------------------------- KRYPTO

@strategy("k-ema", "krypto", T, "EMA-kryds", "Køber, når et hurtigt gennemsnit krydser op over et langsomt.",
          [(12, 48), (24, 96), (48, 192)], ["1t/4t", "2t/8t", "4t/16t"])
def k_ema(mk, p):
    f, s = ema(mk.c, p[0]), ema(mk.c, p[1])
    return dict(score=pick(crossed_up(f, s), f / s), exit=f < s, stop=0.03)


@strategy("k-momentum", "krypto", T, "Tidsmomentum", "Køber mønter, der er steget usædvanligt meget de seneste timer.",
          [36, 72, 144], ["3 timer", "6 timer", "12 timer"])
def k_mom(mk, n):
    r = ret(mk.c, n)
    z = r / (std(ret(mk.c, 1), 576) * np.sqrt(n))
    return dict(score=pick((z > 2) & (lag(z, 1) <= 2), z), exit=r < 0, stop=0.03)


@strategy("k-staerkest", "krypto", T, "Stærkeste mønt", "Kl. 6, 12 og 18 UTC købes de mønter, der er steget mest, hvis Bitcoin også stiger.",
          [72, 144, 288], ["6 timer", "12 timer", "24 timer"])
def k_top(mk, n):
    r = ret(mk.c, n)
    when = np.isin(mk.mso, [360, 720, 1080])
    ok = col(when & (r[:, mk.i("BTC")] > 0)) & (r > 0.01)
    return dict(score=pick(ok, r), exit=never(mk), stop=0.03, hold=350)


@strategy("k-rsi", "krypto", M, "RSI oversolgt", "Køber efter kraftigt salgspres og sælger, når presset er normalt igen.",
          [25, 20, 15], ["RSI 25", "RSI 20", "RSI 15"])
def k_rsi(mk, lim):
    r = rsi(mk.c, 14)
    return dict(score=pick(crossed_up(r, np.full_like(r, lim)), -r), exit=r > 55, stop=0.03, hold=480)


@strategy("k-bollinger", "krypto", M, "Bollinger-retur", "Køber langt under 8-timers gennemsnittet og sælger ved gennemsnittet.",
          [2.0, 2.5, 3.0], ["2,0 std", "2,5 std", "3,0 std"])
def k_boll(mk, k):
    m, s = mean(mk.c, 96), std(mk.c, 96)
    z = (mk.c - m) / s
    return dict(score=pick((z < -k) & (lag(z, 1) >= -k), -z), exit=z > 0, stop=0.03, hold=480)


@strategy("k-vwap", "krypto", M, "Under dagens snitpris", "Køber, når kursen er langt under dagens volumenvægtede snitpris, og sælger ved snitprisen.",
          [0.015, 0.025, 0.035], ["1,5 %", "2,5 %", "3,5 %"])
def k_vwap(mk, k):
    d = mk.c / mk.vwap() - 1
    ok = (d < -k) & (mk.c > mk.o) & col(mk.mso >= 120)
    return dict(score=pick(ok, -d), exit=d > 0, stop=0.03, hold=480)


@strategy("k-donchian", "krypto", B, "Ny top", "Køber ved højeste kurs i flere timer og sælger ved ny bund.",
          [48, 96, 288], ["4 timer", "8 timer", "24 timer"])
def k_don(mk, n):
    hi, lo = lag(rmax(mk.h, n), 1), lag(rmin(mk.l, n // 2), 1)
    return dict(score=pick(crossed_up(mk.c, hi), mk.c / hi), exit=mk.c < lo, stop=0.03)


@strategy("k-nat", "krypto", B, "Brud på nattens spænd", "Køber, når kursen bryder over nattens højeste. Sælger midt i spændet.",
          [360, 420, 480], ["til kl. 6", "til kl. 7", "til kl. 8"])
def k_night(mk, e):
    hi, lo = mk.day_range(0, e)
    ok = crossed_up(mk.c, hi) & col(mk.mso <= 960)
    return dict(score=pick(ok, mk.c / hi), exit=mk.c < (hi + lo) / 2, stop=0.03)


@strategy("k-ro", "krypto", B, "Ro før storm", "Køber, når kursen bryder op efter en periode med usædvanligt små udsving.",
          [0.6, 0.5, 0.4], ["60 % af normalt", "50 % af normalt", "40 % af normalt"])
def k_squeeze(mk, q):
    m, s = mean(mk.c, 48), std(mk.c, 48)
    w = s / m
    calm = lag(w, 1) < q * lag(mean(np.nan_to_num(w), 864), 1)
    return dict(score=pick(calm & (mk.c > m + 2 * s), mk.c / m), exit=mk.c < m, stop=0.02)


@strategy("k-volumen", "krypto", N, "Volumenchok", "Køber, når handlen eksploderer og kursen stiger: tegn på en nyhed.",
          [5, 8, 12], ["5x volumen", "8x volumen", "12x volumen"])
def k_vol(mk, k):
    rv = mk.v / lag(mean(mk.v, 288), 1)
    r = ret(mk.c, 1)
    ok = (rv > k) & (r > 2 * std(r, 288))
    return dict(score=pick(ok, rv), exit=never(mk), stop=0.015, target=0.03, hold=120)


@strategy("k-krak", "krypto", N, "Køb efter krak", "Køber første grønne bar efter et pludseligt fald inden for en time.",
          [0.025, 0.035, 0.05], ["2,5 % fald", "3,5 % fald", "5 % fald"])
def k_crash(mk, k):
    drop = mk.c / lag(rmax(mk.h, 12), 1) - 1
    ok = (rmin(drop, 3) < -k) & (mk.c > mk.o)
    return dict(score=pick(ok, -drop), exit=never(mk), stop=0.03, target=0.03, hold=240)


@strategy("k-usaaben", "krypto", N, "USA åbner", "Følger retningen lige efter, at de amerikanske aktiebørser åbner.",
          [15, 30, 60], ["efter 15 min", "efter 30 min", "efter 60 min"])
def k_us(mk, w):
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    ny = ZoneInfo("America/New_York")
    when = np.zeros(len(mk.ts), bool)
    for d in np.unique(mk.ts // 86400):
        x = datetime.fromtimestamp(int(d) * 86400 + 43200, timezone.utc).astimezone(ny)
        if x.weekday() < 5:
            when |= mk.ts + 300 == int(x.replace(hour=9, minute=30).timestamp()) + w * 60
    r = ret(mk.c, w // 5)
    ok = col(when & (r[:, mk.i("BTC")] > 0.001)) & (r > 0.002)
    return dict(score=pick(ok, r), exit=never(mk), stop=0.02, hold=240)


@strategy("k-btcfoerst", "krypto", R, "Bitcoin fører", "Når Bitcoin hopper op, købes de mønter, der endnu ikke er fulgt med.",
          [0.005, 0.0075, 0.01], ["0,5 %", "0,75 %", "1 %"])
def k_lead(mk, k):
    r = ret(mk.c, 6)
    b = r[:, [mk.i("BTC")]]
    return dict(score=pick((b > k) & (r < b / 2), b - r), exit=r > b.clip(k), stop=0.015, hold=120)


@strategy("k-par", "krypto", R, "Par mod Bitcoin", "Køber en mønt, der er blevet usædvanligt billig i forhold til Bitcoin.",
          [288, 576, 864], ["1 døgn", "2 døgn", "3 døgn"])
def k_pair(mk, n):
    x = np.log(mk.c / mk.c[:, [mk.i("BTC")]])
    s = std(x, n)
    z = np.where(s > 0, (x - mean(x, n)) / s, np.nan)
    ok = (z > -2.5) & (lag(z, 1) <= -2.5)
    return dict(score=pick(ok, -z), exit=z > 0, stop=0.03)


@strategy("k-kurv", "krypto", R, "Halter efter kurven", "Køber den mønt, der halter mest efter gennemsnittet, når markedet ikke falder.",
          [48, 96, 144], ["4 timer", "8 timer", "12 timer"])
def k_basket(mk, n):
    r = ret(mk.c, n)
    m = r.mean(1, keepdims=True)
    gap = r - m
    s = std(np.nan_to_num(gap), 864)
    return dict(score=pick((gap < -2 * s) & (m > 0), -gap), exit=gap > 0, stop=0.03, hold=360)


# ---------------------------------------------------------------- KRYPTO MED FASTE BUD
# "bid" er købsbuddet for næste bar. Salgsbuddet ligger target over købskursen.

def quote(cond, price):
    return np.where(cond & np.isfinite(price), price, np.nan)


@strategy("k-budsnit", "krypto", M, "Bud under snittet", "Har et fast bud liggende langt under timens gennemsnit og sælger halvvejs oppe igen. Bedst i varianttesten.",
          [0.04, 0.05, 0.06], ["4 %", "5 %", "6 %"])
def k_bid_mean(mk, k):
    m = mean(mk.c, 12)
    return dict(bid=quote(m > 0, m * (1 - k)), stop=2 * k, target=k / 2, hold=240)


@strategy("k-bududsving", "krypto", M, "Bud efter udsving", "Som ovenfor, men afstanden følger, hvor uroligt markedet er.",
          [3, 4, 5], ["3x udsving", "4x udsving", "5x udsving"], live=False)
def k_bid_vol(mk, k):
    s = std(ret(mk.c, 1), 288) * np.sqrt(12)
    d = np.clip(k * s / 2, 0.004, 0.08)
    return dict(bid=quote(s > 0, mean(mk.c, 12) * (1 - d)), stop=0.03, target=0.0075, hold=240)


@strategy("k-budtrend", "krypto", T, "Bud i medvind", "Når kursen er steget over 12 timer, ligger der et bud lidt under gennemsnittet.",
          [0.002, 0.005, 0.01], ["0,2 %", "0,5 %", "1 %"], live=False)
def k_bid_trend(mk, k):
    up = ret(mk.c, 144) > 0.02
    return dict(bid=quote(up, ema(mk.c, 48) * (1 - k)), stop=0.02, target=0.015, hold=480)


@strategy("k-budbund", "krypto", B, "Bud ved gammel bund", "Har et fast bud liggende ved de seneste timers laveste kurs.",
          [96, 288, 576], ["8 timer", "24 timer", "48 timer"], live=False)
def k_bid_low(mk, n):
    lo = lag(rmin(mk.l, n), 1)
    return dict(bid=quote(lo > 0, lo), stop=0.02, target=0.01, hold=240)


@strategy("k-budkrak", "krypto", N, "Bud til krak", "Har et fast bud liggende langt under kursen for at fange pludselige krak.",
          [0.03, 0.04, 0.06], ["3 %", "4 %", "6 %"], live=False)
def k_bid_crash(mk, k):
    m = mean(mk.c, 12)
    return dict(bid=quote(m > 0, m * (1 - k)), stop=0.04, target=0.02, hold=360)


@strategy("k-budpar", "krypto", R, "Bud når Bitcoin er rolig", "Køber et dyk i en mønt, men kun hvis Bitcoin ikke falder: så er det mønten og ikke markedet.",
          [0.01, 0.015, 0.02], ["1 %", "1,5 %", "2 %"], live=False)
def k_bid_rel(mk, k):
    b = ret(mk.c, 12)[:, [mk.i("BTC")]]
    m = mean(mk.c, 12)
    ok = np.repeat(np.abs(b) < 0.004, len(mk.syms), 1)
    ok[:, mk.i("BTC")] = False
    return dict(bid=quote(ok, m * (1 - k)), stop=2 * k, target=k / 2, hold=240)


# ---------------------------------------------------------------- AKTIER

def spy(mk, x):
    return x[:, [mk.i("SPY")]]


@strategy("a-vwap", "aktier", T, "Over dagens snitpris", "Køber stærke aktier, der krydser op over dagens snitpris, når markedet også er stærkt.",
          [30, 60, 90], ["efter 30 min", "efter 60 min", "efter 90 min"])
def a_vwap(mk, w):
    d = mk.c / mk.vwap() - 1
    ok = crossed_up(d, np.full_like(d, 0.001)) & (spy(mk, d) > 0) & (mk.day_ret() > 0) & col(mk.mso >= w)
    return dict(score=pick(ok, mk.day_ret()), exit=d < -0.002, stop=0.015)


@strategy("a-sidst", "aktier", T, "Dagens retning til sidst", "Hvis markedet steg fra i går til den første halve time, købes de stærkeste aktier sidst på dagen.",
          [60, 90, 120], ["sidste 60 min", "sidste 90 min", "sidste 120 min"])
def a_last(mk, w):
    r = mk.c / mk.prev_close() - 1
    ok = (spy(mk, mk.at(r, 30)) > 0.001) & col(mk.mtc == w) & (r > 0)
    return dict(score=pick(ok, r), exit=never(mk), stop=0.015)


@strategy("a-ledere", "aktier", T, "Dagens ledere", "Køber de aktier, der har slået markedet mest siden åbning, og holder til luk.",
          [60, 90, 150], ["kl. 10.30", "kl. 11.00", "kl. 12.00"])
def a_lead(mk, w):
    x = mk.day_ret() - spy(mk, mk.day_ret())
    return dict(score=pick(col(mk.mso == w) & (x > 0.01), x), exit=never(mk), stop=0.02)


@strategy("a-gapfald", "aktier", M, "Køb åbningsfald", "Køber aktier, der åbner lavere end i går, men begynder at stige igen.",
          [0.01, 0.015, 0.025], ["1 % fald", "1,5 % fald", "2,5 % fald"])
def a_gap(mk, k):
    g = mk.day_open() / mk.prev_close() - 1
    ok = (g < -k) & (g > -0.08) & (mk.day_ret() > 0) & col(mk.mso == 15)
    return dict(score=pick(ok, -g), exit=mk.c > mk.prev_close() * (1 + g / 2), stop=0.015, hold=240)


@strategy("a-tabere", "aktier", M, "Dagens tabere", "Køber de aktier, der er faldet mest i forhold til markedet, og satser på en rekyl.",
          [90, 120, 180], ["kl. 11.00", "kl. 11.30", "kl. 12.30"])
def a_los(mk, w):
    x = mk.day_ret() - spy(mk, mk.day_ret())
    return dict(score=pick(col(mk.mso == w) & (x < -0.02), -x), exit=x > -0.005, stop=0.02)


@strategy("a-baand", "aktier", M, "Under snitpris-båndet", "Køber langt under dagens snitpris og sælger, når kursen er tilbage ved den.",
          [0.01, 0.015, 0.02], ["1 %", "1,5 %", "2 %"])
def a_band(mk, k):
    d = mk.c / mk.vwap() - 1
    ok = (d < -k) & (mk.c > mk.o) & col(mk.mso >= 60) & (spy(mk, d) > -0.003)
    return dict(score=pick(ok, -d), exit=d > -0.001, stop=0.015)


@strategy("a-orb", "aktier", B, "Brud på åbningsspændet", "Køber, når kursen bryder over dagens første spænd med høj volumen.",
          [15, 30, 60], ["15 min", "30 min", "60 min"])
def a_orb(mk, w):
    hi, lo = mk.day_range(0, w)
    ok = crossed_up(mk.c, hi) & (mk.rel_volume() > 1.2) & col(mk.mso <= 210)
    return dict(score=pick(ok, mk.rel_volume()), exit=mk.c < (hi + lo) / 2, stop=0.015)


@strategy("a-igaar", "aktier", B, "Over gårsdagens top", "Køber, når kursen bryder over gårsdagens højeste med høj volumen.",
          [1.0, 1.5, 2.0], ["1x volumen", "1,5x volumen", "2x volumen"])
def a_prev(mk, k):
    hi = np.full_like(mk.c, np.nan)
    st = np.unique(mk.start)
    for a, b in zip(st[:-1], st[1:]):
        hi[b:] = mk.h[a:b].max(0)
    ok = (mk.c > hi) & (lag(mk.c, 1) <= hi) & (mk.rel_volume() > k)
    return dict(score=pick(ok, mk.rel_volume()), exit=mk.c < hi * 0.995, stop=0.015)


@strategy("a-frokost", "aktier", B, "Brud efter frokost", "Køber, når kursen bryder over frokostens rolige spænd.",
          [120, 135, 150], ["fra kl. 11.30", "fra kl. 11.45", "fra kl. 12.00"])
def a_lunch(mk, a):
    hi, lo = mk.day_range(a, 240)
    ok = crossed_up(mk.c, hi) & (hi / lo - 1 < 0.01) & (mk.day_ret() > 0)
    return dict(score=pick(ok, mk.day_ret()), exit=mk.c < lo, stop=0.01)


@strategy("a-nyhedsgab", "aktier", N, "Stort nyhedshop", "Køber aktier, der åbner markant højere med stor volumen, typisk efter regnskab.",
          [0.02, 0.03, 0.05], ["2 % op", "3 % op", "5 % op"])
def a_news(mk, k):
    g = mk.day_open() / mk.prev_close() - 1
    ok = (g > k) & (mk.day_ret() > 0) & (mk.rel_volume() > 1.5) & col(mk.mso == 15)
    return dict(score=pick(ok, g), exit=mk.c < mk.day_open() * 0.995, stop=0.02)


@strategy("a-volumen", "aktier", N, "Volumenchok", "Køber, når handlen pludselig eksploderer og kursen stiger: tegn på en nyhed.",
          [4, 6, 9], ["4x volumen", "6x volumen", "9x volumen"])
def a_vol(mk, k):
    rv = mk.rel_volume()
    ok = (rv > k) & (mk.c / mk.o - 1 > 0.003) & col(mk.mso >= 15)
    return dict(score=pick(ok, rv), exit=never(mk), stop=0.01, target=0.02, hold=90)


@strategy("a-kl10", "aktier", N, "Nøgletal kl. 10", "Mange amerikanske nøgletal kommer kl. 10. Køber de stærkeste aktier, hvis markedet reagerer positivt.",
          [10, 15, 30], ["efter 10 min", "efter 15 min", "efter 30 min"])
def a_ten(mk, w):
    r = ret(mk.c, w // 5)
    ok = col(mk.mso == 30 + w) & (spy(mk, r) > 0.001) & (r > spy(mk, r))
    return dict(score=pick(ok, r), exit=never(mk), stop=0.01, hold=90)


@strategy("a-par", "aktier", R, "Aktiepar", "Når to ens selskaber (fx Coca-Cola og Pepsi) glider fra hinanden, købes den, der halter.",
          [0.01, 0.015, 0.02], ["1 % afstand", "1,5 % afstand", "2 % afstand"])
def a_pair(mk, k):
    r = mk.c / mk.prev_close() - 1
    gap = np.full_like(r, np.nan)
    for a, b in C.PAIRS:
        i, j = mk.i(a), mk.i(b)
        gap[:, i], gap[:, j] = r[:, i] - r[:, j], r[:, j] - r[:, i]
    ok = (gap < -k) & col(mk.mso >= 30)
    return dict(score=pick(ok, -gap), exit=gap > -k / 4, stop=0.015)


@strategy("a-indeks", "aktier", R, "Indekset fører", "Når Nasdaq hopper op, købes store aktier, der endnu ikke er fulgt med.",
          [0.003, 0.004, 0.006], ["0,3 %", "0,4 %", "0,6 %"])
def a_index(mk, k):
    r = ret(mk.c, 6)
    q = r[:, [mk.i("QQQ")]]
    ok = (q > k) & (r < q / 2) & (mk.day_ret() > 0) & col(mk.mso >= 35)
    return dict(score=pick(ok, q - r), exit=r > q.clip(k), stop=0.01, hold=90)


@strategy("a-sektor", "aktier", R, "Halter efter sektoren", "Køber en aktie, der halter efter sin egen sektor, når sektoren stiger.",
          [0.01, 0.015, 0.02], ["1 %", "1,5 %", "2 %"])
def a_sector(mk, k):
    d = mk.day_ret()
    gap, m = np.full_like(d, np.nan), np.full_like(d, np.nan)
    for g in C.SECTORS.values():
        ix = [mk.i(s) for s in g]
        if len(ix) < 3:
            continue
        tot = d[:, ix].sum(1, keepdims=True)
        m[:, ix] = (tot - d[:, ix]) / (len(ix) - 1)
        gap[:, ix] = d[:, ix] - m[:, ix]
    ok = (gap < -k) & (m > 0.002) & col(mk.mso >= 60)
    return dict(score=pick(ok, -gap), exit=gap > -k / 4, stop=0.015)


LIVE = [s for s in ALL if s["live"]]
