from datetime import date, datetime, timedelta

import numpy as np
import pytest

from bots import config as C, data, meldinger, nasdaq, report, revolutx, revolutx_live, run, short
from bots.engine import run_day
from bots.strategies import ALL

rng = np.random.default_rng(7)


def walk(grid, p0, vol):
    c = p0 * np.exp(np.cumsum(rng.standard_t(3, len(grid)) * vol))
    o = np.r_[p0, c[:-1]] * np.exp(rng.normal(0, vol / 4, len(grid)))
    h, l = np.maximum(o, c) * (1 + vol / 2), np.minimum(o, c) * (1 - vol / 2)
    v = rng.lognormal(5, 1, len(grid))
    return {int(t): (o[i], h[i], l[i], c[i], v[i]) for i, t in enumerate(grid)}


@pytest.fixture(scope="module")
def crypto():
    t0 = 1790812800  # 2026-10-01 UTC
    grid = np.arange(t0, t0 + 24 * 86400, 300)
    return data.crypto_market({s: walk(grid, 100, 0.003) for s in C.CRYPTO}, t0, t0 + 24 * 86400)


@pytest.fixture(scope="module")
def stocks():
    # Dækker skiftet fra sommertid (1. nov.) og en halv børsdag (27. nov.).
    cal, d = [], date(2026, 10, 19)
    while d <= date(2026, 11, 30):
        if d.weekday() < 5 and d != date(2026, 11, 26):
            cal.append(dict(date=str(d), open="09:30", close="13:00" if d == date(2026, 11, 27) else "16:00"))
        d += timedelta(days=1)
    t0 = int(datetime(2026, 10, 19, 8, tzinfo=data.NY).timestamp())
    grid = np.arange(t0, t0 + 43 * 86400, 300)
    return data.stock_market({s: walk(grid, 100, 0.002) for s in C.STOCKS + C.INDEX}, cal, int(grid[-1]) + 300)


def market(request, name):
    return request.getfixturevalue({"krypto": "crypto", "aktier": "stocks"}[name])


def test_plan():
    assert len({s["id"] for s in ALL}) == len(ALL)
    assert all(len(s["variants"]) == len(s["labels"]) == 3 for s in ALL)
    for m in ("krypto", "aktier"):
        assert {s["kind"] for s in ALL if s["market"] == m} == {
            "trend", "mean reversion", "breakout", "begivenhed", "relation"}


@pytest.mark.parametrize("s", ALL, ids=lambda s: s["id"])
def test_no_lookahead(s, request):
    """Signalet på et tidspunkt må være det samme, når alle senere kurser er skåret væk."""
    mk = market(request, s["market"])
    for p in s["variants"]:
        full = s["fn"](mk, p)
        for T in (len(mk.ts) - 1, len(mk.ts) - 17, len(mk.ts) - 40, len(mk.ts) - 200):
            part = s["fn"](mk.cut(T), p)
            for k in ("bid",) if "bid" in full else ("score", "exit"):
                np.testing.assert_allclose(np.asarray(part[k][-60:], float), np.asarray(full[k][T - 60:T], float),
                                           rtol=1e-6, atol=1e-9, err_msg=f"{s['id']} {p} {k} {T}")


@pytest.mark.parametrize("name", ["krypto", "aktier"])
def test_day_rules(name, request):
    mk = market(request, name)
    n_trades = {}
    for bid, s, p in [(f"{s['id']}-{p}", s, p) for s in ALL if s["market"] == name for p in s["variants"]]:
        sig, eq = s["fn"](mk, p), C.START_CAPITAL
        for d, a, b in run.day_slices(mk):
            e0 = eq
            eq, tr, op = run_day(mk, sig, a, b, eq, True)
            assert not op
            assert eq == pytest.approx(e0 + sum(t["netto"] for t in tr), abs=0.01)
            assert len(tr) <= C.MAX_ENTRIES_PER_DAY
            for t in tr:
                assert mk.ts[a] < t["ind"] <= t["ud"] <= mk.ts[b - 1]     # aldrig over natten
                assert t["netto"] < t["brutto"] or ("bid" in sig and t["netto"] <= t["brutto"])
                assert t["sym"] not in C.INDEX
            n_trades[bid] = n_trades.get(bid, 0) + len(tr)
    silent = [b for b, n in n_trades.items() if not n]
    print(name, "uden handler på tilfældige data:", silent)
    assert not silent


def one_trade(price_path, stop=None, target=None):
    T = len(price_path)
    x = np.repeat(np.array(price_path, float)[:, None], len(C.CRYPTO), 1)
    t0 = 1790812800
    mk = data.crypto_market({s: {t0 + 300 * i: (p, p, p, p, 1.0) for i, p in enumerate(price_path)} for s in C.CRYPTO},
                            t0, t0 + 300 * T)
    score = np.full(x.shape, np.nan); score[0, 0] = 1
    ex = np.zeros(x.shape, bool); ex[3, 0] = True
    return run_day(mk, dict(score=score, exit=ex, stop=stop, target=target), 0, T, 750.0, True)


def test_costs_by_hand():
    eq, tr, _ = one_trade([100, 100, 100, 100, 110, 110])
    buy, sell = 100 * 1.0002, 110 * 0.9998
    sh = 250 / buy - (250 / buy * buy * C.CRYPTO_FEE) / buy
    want = sh * sell * (1 - C.CRYPTO_FEE) - sh * buy * (1 + C.CRYPTO_FEE)
    assert len(tr) == 1 and tr[0]["netto"] == pytest.approx(want, abs=1e-3)
    assert tr[0]["ind"] == 1790812800 + 300 and tr[0]["ud"] == 1790812800 + 4 * 300


def test_stop_uses_worse_price_on_gap():
    _, tr, _ = one_trade([100, 100, 90, 90, 90], stop=0.03)
    assert tr[0]["aarsag"] == "stop" and tr[0]["salg"] == 90


def test_ib_fee():
    assert C.fee("aktier", 2, 187.5) == 0.35
    assert C.fee("aktier", 0.1, 100) == pytest.approx(0.1)      # højst 1 % af handlen
    assert C.fee("aktier", 1000, 10) == pytest.approx(3.5)


@pytest.mark.parametrize("name", ["krypto", "aktier"])
def test_replay_is_repeatable(name, request):
    """Kørsler midt på dagen må ikke ændre dagens endelige resultat, og en dag afregnes kun én gang."""
    mk = market(request, name)
    d, a, b = run.day_slices(mk)[-1]
    start = d.isoformat()
    _, _, live = run.process(name, mk.cut((a + b) // 2), start, {})
    assert live and not run.process(name, mk.cut((a + b) // 2), start, {})[0]
    last = {}
    rows, trades, _ = run.process(name, mk, start, last)
    assert len(rows) == len(run.bots(name)) + (name == "aktier")
    assert run.process(name, mk, start, last)[0] == []
    # De handler, der var lukket midt på dagen, står uændret i dagens endelige liste.
    final = {(t["bot"], t["sym"], t["ind"], t["ud"], t["netto"]) for t in trades}
    for v in live.values():
        assert all((t["bot"], t["sym"], t["ind"], t["ud"], t["netto"]) in final for t in v["handler"])


def test_verdict():
    s = ALL[0]
    def b(r, days=45, n=20):
        k = [[str(i), 750 * (1 + r * (i + 1) / days)] for i in range(days)]
        return dict(afkast=r, kurve=k, handler=n, foer_gebyr=r)
    bots = lambda *r: {f"{s['id']}-{i+1}": b(x) for i, x in enumerate(r)}
    assert report.strategy_row(s, bots(.3, -.01, -.02), 0.0)["dom"] == "taber"          # kun 1 af 3 i plus
    assert report.strategy_row(s, bots(.1, .1, -.02), 0.2)["dom"] == "taber"            # slår ikke kontrollen
    assert report.strategy_row(s, bots(.1, .1, -.02), 0.0)["dom"] in ("vinder", "foran, kan være held")
    few = {k: dict(v, kurve=v["kurve"][:10]) for k, v in bots(.1, .1, .1).items()}
    assert report.strategy_row(s, few, 0.0)["dom"] == "for tidligt"


def limit_day(bars, bid=100.0, stop=0.03, target=0.01):
    """bars: (o,h,l,c). Budet ligger klar til bar nr. 2."""
    t0 = 1790812800
    mk = data.crypto_market({s: {t0 + 300 * i: (*b, 1.0) for i, b in enumerate(bars)} for s in C.CRYPTO},
                            t0, t0 + 300 * len(bars))
    q = np.full(mk.c.shape, np.nan); q[0, 0] = bid
    return run_day(mk, dict(bid=q, stop=stop, target=target), 0, len(bars), 750.0, True)


TOP = (101, 101, 101, 101)


def test_limit_fill_and_target():
    eq, tr, _ = limit_day([TOP, (101, 101, 99.9, 100.2), (100.2, 101.1, 100, 101), TOP])
    assert len(tr) == 1 and tr[0]["koeb"] == 100 and tr[0]["salg"] == pytest.approx(101) and tr[0]["aarsag"] == "mål"
    assert eq == pytest.approx(750 + 250 * 0.01, abs=1e-6)               # 0 % i gebyr begge veje


@pytest.mark.parametrize("bar", [(101, 101, 100, 100.5), (99.5, 101, 99, 100)], ids=["kun rørt", "åbner under"])
def test_limit_not_filled(bar):
    assert limit_day([TOP, bar, TOP])[1] == []


def test_limit_target_not_same_bar_but_stop_is():
    _, tr, _ = limit_day([TOP, (101, 103, 99.9, 100.5), (100.5, 100.6, 100.4, 100.5)])
    assert tr[0]["aarsag"] == "dagen slutter"                             # toppen kan ligge før købet
    _, tr, _ = limit_day([TOP, (101, 101, 96, 100.5), TOP])
    assert tr[0]["aarsag"] == "stop" and tr[0]["salg"] == pytest.approx(97)
    want = 250 / 100 * 97 * (1 - C.CRYPTO_SLIP["BTC"] - C.STOP_EXTRA_SLIP) * (1 - C.CRYPTO_FEE) - 250
    assert tr[0]["netto"] == pytest.approx(want, abs=1e-3)                # stop koster fuldt gebyr


# ---------- short-forsøget ----------

def pump(px=5.0, vol=1e5):
    """Åbner i 5, stiger til 6,5 og falder derefter jævnt til 4."""
    c = np.r_[np.full(66, px), np.linspace(px, 1.3 * px, 12), np.linspace(1.3 * px, .8 * px, 66)]
    o = np.r_[px, c[:-1]]
    return np.stack([o, np.maximum(o, c), np.minimum(o, c), c, np.full(144, vol)], 1)


def test_short_trade_and_no_lookahead():
    a = pump()
    t, = short.day_trades({"AAA": (.6, 1e7)}, {"AAA": a})
    assert t["aarsag"] == "dagen slut" and t["ud"] == 143 and t["koeb"] < t["salg"]
    b = a.copy()
    b[t["ind"]:, :4] = 99                      # det, der sker efter signalet, må ikke ændre signalet
    assert short.signal(b, 143) == t["ind"] == short.signal(a, 143)
    assert short.day_trades({"AAA": (.6, 1e7)}, {"AAA": pump(vol=100)}) == []      # for lidt handel før åbning


def test_short_stop_and_costs():
    a = pump()
    k = short.signal(a, 143)
    a[k + 5:, :4] = a[k, 0] * 2
    t, = short.day_trades({"AAA": (.6, 1e7)}, {"AAA": a})
    assert t["aarsag"] == "stop" and t["koeb"] == pytest.approx(a[k, 0] * 2 * 1.02)
    g, n = short.result(t, 375, 0)
    assert n < g < -375 * .9
    assert short.result(t, 375, .05)[1] == pytest.approx(n - 375 * .05)


def test_short_half_day():
    a = pump()
    t, = short.day_trades({"AAA": (.6, 1e7)}, {"AAA": a}, last=107)      # lukker kl. 13
    assert t["ud"] == 107 and t["koeb"] == pytest.approx(a[107, 3])


def test_short_accounts():
    t = dict(dag="2026-12-23", sym="AAA", ind="1", ud="2", salg="5.0", koeb="4.0", omsaetning="1e7", aarsag="dagen slut")
    acc = short.accounts(["2026-12-23", "2026-12-24"], [t])
    end = [acc[b][0][-1][1] for b in short.LOANS]
    assert end[0] > end[1] > end[2] and end[0] > C.START_CAPITAL
    assert len(acc["short-1"][0]) == 2


def test_short_events_known_at_open():
    days = [f"2026-11-{d:02d}" for d in range(2, 21)]
    b = [dict(t=d + "T05:00:00Z", o=5, h=5, l=5, c=5, v=1e5) for d in days]
    b[-1].update(o=8, c=1)
    ev = short.find_events({"AAA": b}, {"AAA": b}, days[-1])
    assert ev["AAA"][0] == pytest.approx(.6)
    assert short.find_events({"AAA": b}, {"AAA": b}, days[-2]) == {}


# ---------- Nasdaq-forsøget ----------

def qqq_days(n=100, last=None):
    """n rolige dage; den sidste kan være en bestemt dag."""
    out, p = [], 500.
    for k in range(n):
        c = p * np.exp(np.cumsum(rng.normal(0, .0006, 78)))
        o = np.r_[p, c[:-1]]
        out.append((str(date(2026, 1, 1) + timedelta(days=k)), np.stack([o, np.maximum(o, c), np.minimum(o, c), c, np.full(78, 1e5)], 1)))
        p = c[-1]
    if last is not None:
        c = p * np.linspace(1, 1 + last, 78)
        o = np.r_[p, c[:-1]]
        out[-1] = (out[-1][0], np.stack([o, np.maximum(o, c), np.minimum(o, c), c, np.full(78, 1e5)], 1))
    return out


@pytest.mark.parametrize("move,side", [(.03, "koeb"), (-.03, "short")])
def test_nasdaq_follows_trend(move, side):
    D = qqq_days(last=move)
    d = nasdaq.dagens(D, len(D) - 1)
    assert d["brutto"] > .01 and d[side] > .4 and d["koeb" if side == "short" else "short"] == 0
    assert 1.9 < d["handlet"] <= 2.001 and d["dybest"] <= 0


def test_nasdaq_quiet_day_is_flat():
    D = qqq_days(last=0.)
    d = nasdaq.dagens(D, len(D) - 1)
    assert d["brutto"] == d["handlet"] == 0


def test_nasdaq_no_lookahead():
    D = qqq_days(last=.03)
    a, pc = D[-1][1], D[-2][1][-1, 3]
    noise = {n: np.linspace(.001, .006, 78) for n in nasdaq.DAGE}
    full = nasdaq.stilling(a, pc, noise)
    b = a.copy()
    b[40:, :4] *= .5
    assert (nasdaq.stilling(b, pc, noise)[:40] == full[:40]).all() and full[39] > 0


def test_nasdaq_collect_bars_and_half_day():
    cal = [dict(date="2026-11-25", open="09:30", close="16:00"), dict(date="2026-11-27", open="09:30", close="13:00")]
    rows = []
    for x in cal:
        t0 = datetime.fromisoformat(x["date"] + "T09:00").replace(tzinfo=data.NY)
        for k in range(100):                        # også kurser før åbning og efter luk
            if k != 20:                             # en bar uden handel
                rows.append(dict(t=datetime.fromtimestamp(t0.timestamp() + 300 * k, tz=data.NY).isoformat(), o=k, h=k, l=k, c=k, v=1))
    D = nasdaq.saml(rows, cal)
    assert [d for d, _ in D] == ["2026-11-25", "2026-11-27"]
    assert D[0][1][0, 0] == 6 and D[0][1][-1, 3] == 83 and D[0][1][14, 3] == 19 and D[0][1][14, 4] == 0
    assert (D[1][1][41:, 3] == 47).all() and D[1][1][42:, 4].sum() == 0
    with pytest.raises(ValueError):
        nasdaq.saml(rows[:60], cal)


def test_nasdaq_accounts():
    d = dict(dag="2026-12-23", aab=500, luk=510, udsving=.01, brutto=.01, handlet=2, dybest=0, koeb=.8, short=0)
    acc = nasdaq.regnskaber([d, dict(d, dag="2026-12-24", brutto=-.01)])
    r = .01 - 2 * nasdaq.OMK
    assert acc["nasdaq-1"][0][1] == pytest.approx(C.START_CAPITAL * (1 + 4 * r)) and acc["nasdaq-3"][0][2] == 12
    assert nasdaq.gearing(dict(udsving=.002), .12) == nasdaq.LOFT
    assert nasdaq.site_data([d])["bots"][0]["plus"] == 1 and nasdaq.site_data([])["bots"][2]["saldo"] == C.START_CAPITAL


FRA = 108000                                        # botten starter kl. 3


def fastebud_dag(handler, midte=100., K=145., haard=0, trin=3000, slut=None):
    """Kører et par minutter med ét par, halvt spread 0,2 % og ingen uro. handler: [(trin, kurs, mængde, 1 for køb eller -1 for salg)]."""
    x = np.array(handler, float).reshape(-1, 4)
    m = np.full((1, revolutx.TRIN), 100., np.float32)
    m[0, FRA + 1500:] = midte
    return revolutx.faste((FRA + x[:, 0]) / 10 + .01, np.zeros(len(x), int), x[:, 1], x[:, 2], x[:, 3], m, np.array([.0002]), np.full((1, revolutx.S), .002),
                          np.zeros((1, revolutx.S)), np.array([0.]), K, haard, slut=slut or FRA + trin)


def test_fastebud_buys_low_and_sells_high():
    # Buddet ligger 0,25 % under midten, salget 0,14 % over (0,7 x halvt spread). Højst en fjerdedel af kontoen pr. par.
    saldo, n, omsat, udnyttet = fastebud_dag([(100, 99.7, 10, -1), (200, 100.2, 10, 1)])
    v = 145 / 4
    assert (n, udnyttet) == (2, 0) and saldo == pytest.approx(145 + v * (100.14 / 99.75 - 1)) and omsat == pytest.approx(v * (1 + 100.14 / 99.75))


def test_fastebud_needs_a_worse_price_to_fill():
    # Salg til en bedre kurs end buddet rammer os ikke, og en lille handel giver kun en lille del.
    assert fastebud_dag([(100, 99.76, 10, -1)])[:2] == (145., 0)
    assert fastebud_dag([(100, 99.7, .1, -1), (200, 100.2, 10, 1)])[2] == pytest.approx(.1 * (99.75 + 100.14))


def test_fastebud_sells_everything_at_the_end():
    # Købt, men aldrig solgt: ved dagens slut sælges til markedet med spread og gebyr.
    saldo, n, *_ = fastebud_dag([(100, 99.7, 10, -1)])
    assert n == 2 and saldo == pytest.approx(145 + 145 / 4 * (100 * (1 - .002 - revolutx.TAKER) / 99.75 - 1))


def test_fastebud_old_bids_are_exploited():
    # Kursen falder 2 % på et øjeblik, og buddet når ikke at flytte sig.
    _, n, _, udnyttet = fastebud_dag([], midte=98.)
    haard = fastebud_dag([], midte=98., haard=1)
    assert udnyttet == haard[3] == 1 and n == 2 and haard[0] == pytest.approx(145 + 145 / 4 * (98 * (1 - .002 - revolutx.TAKER) / 99.75 - 1))


def glemte_dag(koeb, handler=(), maade=revolutx.NORMAL, slut=3000, regel=(), koebsbud=()):
    """Ét par, som stiger fra 100 til 101 i trin 1.000. koeb: [(trin, kurs, mængde)], de salgsbud, andre købte. koebsbud: på samme måde dem, andre solgte til. handler: som i fastebud_dag."""
    k, b, x = np.array(koeb, float).reshape(-1, 3), np.array(koebsbud, float).reshape(-1, 3), np.array(handler, float).reshape(-1, 4)
    m = np.full((1, revolutx.TRIN), 100., np.float32)
    m[0, FRA + 1000:] = 101
    nul = lambda y: np.zeros(len(y), int)
    return revolutx.glemte((FRA + k[:, 0]) / 10 + .01, nul(k), k[:, 1], k[:, 2], (FRA + b[:, 0]) / 10 + .01, nul(b), b[:, 1], b[:, 2], (FRA + x[:, 0]) / 10 + .01, nul(x), x[:, 1], x[:, 2], x[:, 3], m, np.full((1, revolutx.S), .002),
                           np.array([0.]), 145., *maade[1:], *regel, slut=FRA + slut)


def test_glemte_buys_a_forgotten_ask_and_sells_above_the_market():
    # Købt til 100,1 med 0,09 % i gebyr, solgt 0,16 % over den nye kurs på 101 (0,8 x halvt spread). Højst en fjerdedel af kontoen.
    saldo, n, omsat, udnyttet = glemte_dag([(1020, 100.1, 10)], [(1100, 101.2, 10, 1)])
    v, salg = 145 / 4, 101 * 1.0016
    assert (n, udnyttet) == (2, 0) and saldo == pytest.approx(145 - v * 1.0009 + v / 100.1 * salg) and omsat == pytest.approx(v * (1 + salg / 100.1))
    assert glemte_dag([(1020, 100.1, .1)], [(1100, 101.2, 10, 1)])[2] == pytest.approx(.1 * (100.1 + salg))


def test_glemte_only_buys_what_was_already_forgotten():
    # Kun 0,5 sekund efter springet, eller under 0,3 % for billigt: ikke købt.
    assert glemte_dag([(1005, 100.1, 10)])[:2] == glemte_dag([(1020, 100.8, 10)])[:2] == glemte_dag([(900, 100., 10)])[:2] == (145., 0)
    # Den hårde regning kræver tre sekunder, og den køber 0,05 % dyrere.
    assert glemte_dag([(1040, 100.1, 10)], maade=revolutx.HAARDT)[1] == 0
    saldo, n, *_ = glemte_dag([(1060, 100.1, 10)], [(1200, 101.2, 10, 1)], revolutx.HAARDT)
    v = 145 / 4
    assert n == 2 and saldo == pytest.approx(145 - v * 1.0009 + v / 100.1 / 1.0005 * 101 * 1.0016 * .9991)


def test_glemte_quick_version_sells_in_the_middle():
    # Sælger 0,02 % over midten i stedet for 0,16 %, så et køb til 101,1 er nok. Et salgsbud 0,35 % under Binance er ikke billigt nok.
    koeb, handler, v = [(1020, 100.1, 10)], [(1100, 101.1, 10, 1)], 145 / 4
    assert glemte_dag(koeb, handler)[0] < glemte_dag(koeb, handler, regel=revolutx.HURTIG)[0] == pytest.approx(145 - v * 1.0009 + v / 100.1 * 101 * 1.0002)
    assert glemte_dag([(1020, 100.65, 10)])[1] == 2 and glemte_dag([(1020, 100.65, 10)], regel=revolutx.HURTIG)[1] == 0


def test_glemte_only_sells_to_a_real_buyer():
    # Kursen står 1 % over vores købspris, men ingen køber dyrere end vores bud: først solgt til markedet, når dagen er slut.
    for handler in ([], [(1100, 101.1, 10, 1)], [(1100, 101.5, 10, -1)]):
        assert glemte_dag([(1020, 100.1, 10)], handler) == glemte_dag([(1020, 100.1, 10)])


def test_glemte_sells_to_a_forgotten_bid():
    # Et købsbud på 101,2 ligger over Binance: udgaven, der sælger begge veje, tager det med det samme. Et bud på 100,8 er mere end 0,1 % for lavt.
    koeb, v = [(1020, 100.1, 10)], 145 / 4
    saldo, n, *_ = glemte_dag(koeb, regel=revolutx.BEGGE_VEJE, koebsbud=[(1100, 100.8, 10), (1200, 101.2, 10)])
    assert n == 2 and saldo == pytest.approx(145 - v * 1.0009 + v / 100.1 * 101.2 * (1 - revolutx.TAKER))
    assert glemte_dag(koeb, regel=revolutx.HURTIG, koebsbud=[(1200, 101.2, 10)]) == glemte_dag(koeb, regel=revolutx.HURTIG)
    # Budet var ikke glemt endnu, da ordren skulle sendes: kursen er lige faldet, eller mønten er lige købt.
    assert glemte_dag(koeb, regel=revolutx.BEGGE_VEJE, koebsbud=[(1021, 101.2, 10)]) == glemte_dag(koeb, regel=revolutx.BEGGE_VEJE)


def test_glemte_sells_everything_at_the_end():
    saldo, n, *_ = glemte_dag([(1020, 100.1, 10)])
    assert n == 2 and saldo == pytest.approx(145 + 145 / 4 * (101 / 100.1 * (1 - .002 - revolutx.TAKER) - 1 - revolutx.TAKER))


def test_revolutx_day_covers_every_account():
    # Et helt døgn gennem regn(): kursen hopper op hver anden time, og nogens salgsbud bliver købt til den gamle pris fem sekunder efter.
    pytest.importorskip("numba")                    # for langsomt uden
    F = np.repeat(100 * 1.01 ** (np.arange(24) % 2), 36000)
    t = np.arange(5, revolutx.S, 20.)
    side = np.where(np.arange(len(t)) % 2, 1, -1)
    x = np.c_[t, F[(t * 10).astype(int)] * (1 + .002 * side), np.full(len(t), 5.), side]
    glemt = np.array([[h * 3600 + 5., 100.2, 5., 1] for h in range(5, 23, 2)])
    x = np.concatenate([x[~np.isin(x[:, 0], glemt[:, 0])], glemt])
    H, B = {"AAA/USD": x[np.argsort(x[:, 0])]}, {"AAA": (F.astype(np.float32), .0002), "EUR": (np.full(revolutx.TRIN, 1.1, np.float32), .0001)}
    regn = lambda *vilde: {r["konto"]: r for r in revolutx.regn("2026-12-23", H, B, {"AAA/USD": .01, "BBB/USD": .01}, dict(revolutx.SALDO), *vilde)}
    R = regn()
    assert [*R] == [*revolutx.SALDO] and R["glemte-1"]["saldo"] > 145 and R["glemte-1"]["handler"] >= 18
    assert R["glemte-1"]["afkast"] > R["glemte-2"]["afkast"] and all(np.isfinite(r["saldo"]) for r in R.values())
    # Uden vilde mønter handler den vilde udgave som den hurtige. BBB må kun købes, mens den svinger mindst 15 %, her fra kl. 12.
    assert R["vild-1"]["saldo"] == R["hurtig-1"]["saldo"]
    af, halv, til = (regn(({"BBB/USD": H["AAA/USD"]}, {"BBB": B["AAA"]}, {"BBB": np.where(np.arange(1440) >= m, .2, .1)})) for m in (1440, 720, 0))
    assert af["vild-1"]["handler"] == R["vild-1"]["handler"] < halv["vild-1"]["handler"] < til["vild-1"]["handler"] and til["hurtig-1"] == R["hurtig-1"]
    assert R["begge-1"]["handler"] < halv["begge-1"]["handler"] < til["begge-1"]["handler"]
    # Har mønten et stort spread på Binance, er kursen ikke til at stole på, og så købes den ikke. Faste bud har deres egen regel.
    B["AAA"] = B["AAA"][0], revolutx.GROV * 1.1
    G = regn()
    assert all(G[f"{navn}-1"]["handler"] == 0 for navn in ("glemte", "hurtig", "vild", "begge")) and G["fastebud-1"] == R["fastebud-1"]


def test_revolutx_swing_uses_only_the_past(monkeypatch):
    # Kursen er 100, og kl. 12 dagen før er den kortvarigt 120. Kl. 13 samme dag er den 90.
    pd = pytest.importorskip("pandas")

    def arkiv(sti, kolonner):
        dag = sti[-14:-4]
        if "AAA" not in sti:
            return None
        h, l = np.full(1440, 100.), np.full(1440, 100.)
        if dag == "2026-12-22":
            h[720] = 120
        else:
            l[780] = 90
        return pd.DataFrame({0: (revolutx.ms(dag) + np.arange(1440) * 60000) * 1000, 2: h, 3: l})
    monkeypatch.setattr(revolutx, "arkiv", arkiv)
    u = revolutx.udsving("AAA", "2026-12-23")
    assert u[719] == pytest.approx(.2) and u[720] == u[779] == 0 and u[780] == pytest.approx(100 / 90 - 1) and revolutx.udsving("BBB", "2026-12-23") is None


def test_revolutx_signals_have_no_lookahead():
    t = np.sort(rng.uniform(0, revolutx.S, 4000))
    side = rng.choice([-1, 1], 4000)
    F = 100 * np.exp(np.cumsum(rng.normal(0, 1e-5, revolutx.S)))
    x = np.c_[t, F[t.astype(int)] * (1 + .002 * side), np.ones(4000), side]
    skaevt, spread = revolutx.skaevt_og_spread(x, F)
    assert spread[20000] == pytest.approx(.002, abs=2e-4) and abs(skaevt[20000]) < 2e-4
    G, y = F.copy(), x.copy()
    G[40000:] *= 1.5
    y[t > 40000, 1] *= 1.1
    for a, b in ((revolutx.skaevt_og_spread(y, G), (skaevt, spread)), ((revolutx.uro(G),), (revolutx.uro(F),))):
        assert all((u[:40000] == v[:40000]).all() for u, v in zip(a, b))
    B = {"AAA": (np.repeat(F, 10), .0002), "EUR": (np.full(revolutx.TRIN, 1.1), .0001)}
    C2 = {"AAA": (np.repeat(G, 10), .0002), "EUR": B["EUR"]}
    assert (revolutx.omregning({"AAA/USD": x}, B, "USD")[:40000] == revolutx.omregning({"AAA/USD": y}, C2, "USD")[:40000]).all()


def test_revolutx_merges_one_order():
    x = revolutx.samlet(np.array([[1, 10, 1, -1], [1, 9.9, 2, -1], [1.5, 9.8, 1, -1], [1.5, 10.1, 1, 1]]))
    assert x.tolist() == [[1, 10, 3, -1], [1.5, 9.8, 1, -1], [1.5, 10.1, 1, 1]]


def test_revolutx_midprice():
    # Hver anden handel er et salg til budkursen 99,9 og et køb til udbudskursen 100,1: midten er 100.
    n = 2000
    t = revolutx.ms("2026-12-23") + np.arange(n) * 500.
    salg = np.arange(n) % 2 == 0
    m, sp = revolutx.midterkurs((np.where(salg, 99.9, 100.1), t, salg), "2026-12-23")
    assert sp == pytest.approx(.002, rel=.01) and np.allclose(m, 100, atol=.001) and len(m) == revolutx.TRIN
    assert revolutx.midterkurs((np.ones(99), t[:99], salg[:99]), "2026-12-23") is None


def test_revolutx_accounts(tmp_path, monkeypatch):
    spurgt = []
    monkeypatch.setattr(revolutx, "findes", lambda moent, dag: dag < "2026-12-25")
    monkeypatch.setattr(revolutx, "revolut", lambda sti, **q: {"AAA/USD": dict(quote_step="0.01"), "BTC/USD": dict(quote_step="0.01"), "AAA/GBP": dict(quote_step="1")})
    monkeypatch.setattr(revolutx, "hent", lambda dag, par: (spurgt.append((dag, [*par])), {}))
    monkeypatch.setattr(revolutx, "hent_vilde", lambda dag, par, H, B: ({}, {}, {}))
    monkeypatch.setattr(revolutx, "regn", lambda dag, H, B, trin, saldi, vilde: [dict(dag=dag, konto=k, saldo=round(saldi[k] * 1.01, 4), afkast=.01, handler=5, omsat=9, udnyttet=0) for k in revolutx.SALDO])
    nu = datetime.fromisoformat("2026-12-27T09:00+00:00").timestamp()
    revolutx.main(nu, tmp_path)
    revolutx.main(nu, tmp_path)                     # den 25. mangler hos Binance, så der kommer ikke mere
    rows = revolutx.laes(tmp_path)
    assert spurgt == [("2026-12-23", ["AAA/USD"]), ("2026-12-24", ["AAA/USD"])] and len(rows) == 2 * len(revolutx.SALDO) == 44
    b = revolutx.site_data(rows)["bots"]
    assert b[0]["saldo"] == pytest.approx(145 * 1.01 ** 2, abs=1e-3) and b[9]["afkast"] == pytest.approx(.0201, abs=1e-5) and b[0]["plus"] == b[0]["dage"] == 2
    assert revolutx.site_data([])["bots"][3]["saldo"] == 725


class Boers:
    """Et opdigtet marked med eget ur. AAA stiger 1 % på Binance efter 200 sekunder, men salgsbuddet på Revolut X bliver liggende i `glemt` sekunder. Efter `fald` sekunder falder den igen på Binance, men ikke på Revolut X.
    `markedsordre`: (fra, til, bud, udbud) mens en stor markedsordre bliver handlet, og buddene ligger omvendt."""

    def __init__(self, monkeypatch, glemt=8, koeb=(), fald=9e9, markedsordre=(0, 0, 0, 0)):
        self.nu, self.glemt, self.koeb, self.fald, self.markedsordre = 1.8e9, glemt, koeb, fald, markedsordre
        self.start = self.nu
        for navn in ("bud", "bog", "handler_siden"):
            monkeypatch.setattr(revolutx_live, navn, getattr(self, navn))
        monkeypatch.setattr(revolutx_live, "time", self)
        monkeypatch.setattr(revolutx_live, "VARM", 150)
        monkeypatch.setattr(revolutx_live, "STOP", 5)

    def time(self):
        return self.nu

    @property
    def seneste(self):
        return self.nu, dict.fromkeys(revolutx_live.STORE, 100.) | {"AAA": 100.8 if self.nu > self.start + self.fald else 101. if self.nu > self.start + 200 else 100.}

    def aaa(self):
        fra, til, *omvendt = self.markedsordre
        if fra < self.nu - self.start <= til:
            return tuple(omvendt)
        return (100.8, 101.2) if self.nu > self.start + 200 + self.glemt else (99.8, 100.2)

    def bud(self):
        self.nu += 1
        return self.nu, {f"{c}/{v}": (99.99, 100.01) for c in revolutx_live.STORE for v in ("USD", "EUR")} | {"AAA/USD": self.aaa()}

    def bog(self, par):
        self.nu += 1
        koebsbud, salgsbud = self.aaa()
        return [(salgsbud, 10.), (110., 5.)], [(koebsbud, 10.), (90., 5.)]

    def handler_siden(self, ms, sider=10):
        self.nu += 1
        return [(self.start + t, p, kurs, *(maengde or [10.])) for t, p, kurs, *maengde in self.koeb if ms / 1000 < self.start + t <= self.nu]

    def koer(self, *konti, minutter=5, **k):
        return revolutx_live.koer(["AAA/USD"], np.array([.01]), konti, minutter, self, **k)


def test_live_buys_the_forgotten_ask(monkeypatch):
    k = revolutx_live.Konto("a", 145.)
    _, set_, naaet = Boers(monkeypatch, koeb=[(230, "AAA/USD", 101.1), (240, "BBB/USD", 999.), (250, "AAA/USD", 101.5)]).koer(k)
    # Købt til 100,2 med gebyr. Til salg 0,16 % over 101, rundet op til 101,17. Køb til 101,1 rammer ikke, køb til 101,5 gør.
    v = 145 / 4
    assert set_[False] >= naaet[False] == 1 and set_[True] == 0 and len(k.handler) == 1 and k.handler[0]["maade"] == "fast" and not k.ejer
    assert k.penge == pytest.approx(145 - v * 1.0009 + v / 100.2 * 101.17) and k.handler[0]["resultat"] == pytest.approx(101.17 / 100.2 / 1.0009 - 1, abs=1e-6)


def test_live_does_not_get_a_bid_that_moved(monkeypatch):
    # Buddet når at flytte sig, inden ordren er fremme. En langsom konto skal se det i et billede mere.
    a, b = revolutx_live.Konto("a", 145.), revolutx_live.Konto("b", 145., langsom=True)
    assert Boers(monkeypatch, glemt=2).koer(a, b)[2][False] == 0 and a.penge == b.penge == 145
    a, b = revolutx_live.Konto("a", 145.), revolutx_live.Konto("b", 145., langsom=True)
    Boers(monkeypatch, glemt=3).koer(a, b)
    assert len(a.handler) == 1 and b.penge == 145


def test_live_quick_version(monkeypatch):
    # Den ene sælger midt i markedet og får solgt, den anden vil have mere, og den tredje synes ikke, at 0,8 % er billigt nok.
    a, b, c = revolutx_live.Konto("a", 145.), revolutx_live.Konto("b", 145., mindst=.004, over=0.), revolutx_live.Konto("c", 145., mindst=.009)
    Boers(monkeypatch, koeb=[(t, "AAA/USD", 101.1) for t in range(215, 260)]).koer(a, b, c)
    assert [h["maade"] for h in a.handler] == ["tid"] and [h["maade"] for h in b.handler] == ["fast"] and not c.handler
    assert b.handler[0]["salgskurs"] == pytest.approx(101.03)


def test_live_sells_to_a_forgotten_bid(monkeypatch):
    # Kursen falder igen på Binance efter 230 sekunder, men købsbuddet på 100,8 bliver liggende. Kun den ene udgave sælger til det.
    a, b = revolutx_live.Konto("a", 145., mindst=.004), revolutx_live.Konto("b", 145., 0., 0., 0., False, *revolutx.BEGGE_VEJE)
    Boers(monkeypatch, fald=230).koer(a, b)
    v = 145 / 4
    assert [h["maade"] for h in a.handler] == ["tid"] and [h["maade"] for h in b.handler] == ["koebsbud"] and b.handler[0]["solgt"] < 1.8e9 + 240
    assert b.penge == pytest.approx(145 - v * 1.0009 + v / 100.2 * 100.8 * (1 - revolutx.TAKER))
    # Den langsomme konto venter et billede mere og får det stadig.
    c = revolutx_live.Konto("c", 145., 0., 0., 0., True, *revolutx.BEGGE_VEJE)
    Boers(monkeypatch, fald=230).koer(c)
    assert [h["maade"] for h in c.handler] == ["koebsbud"] and c.penge == pytest.approx(b.penge)


def test_live_ignores_big_market_orders(monkeypatch):
    # Et salg til markedspris vises som et salgsbud på 95, men botten kan ikke købe til 95. Den venter og køber det glemte bud på 100,2 bagefter.
    k = revolutx_live.Konto("a", 145.)
    Boers(monkeypatch, glemt=12, markedsordre=(201, 206, 99.8, 95.)).koer(k)
    assert [h["koebskurs"] for h in k.handler] == [pytest.approx(100.2)]
    k = revolutx_live.Konto("a", 145., langsom=True)
    Boers(monkeypatch, glemt=3, markedsordre=(203, 300, 99.8, 95.)).koer(k)
    assert not k.handler and k.penge == 145
    # Et køb til markedspris vises som et købsbud på 106. Det sælger botten ikke til 106.
    k = revolutx_live.Konto("b", 145., 0., 0., 0., False, *revolutx.BEGGE_VEJE)
    Boers(monkeypatch, markedsordre=(230, 240, 106., 101.2)).koer(k)
    assert [h["maade"] for h in k.handler] == ["tid"] and k.handler[0]["salgskurs"] == pytest.approx(100.8 * (1 - revolutx.TAKER))
    monkeypatch.undo()
    monkeypatch.setattr(revolutx, "revolut", lambda *a, **k: {"data": dict(asks=[dict(price="95", quantity="1"), dict(price="101", quantity="2")], bids=[dict(price="99", quantity="3")])})
    assert revolutx_live.bog("AAA/USD") == ([], [])
    monkeypatch.setattr(revolutx, "revolut", lambda *a, **k: {"data": dict(asks=[dict(price="101", quantity="2")], bids=[dict(price="98", quantity="1"), dict(price="99", quantity="3")])})
    assert revolutx_live.bog("AAA/USD") == ([(101., 2.)], [(99., 3.), (98., 1.)])


def test_live_sells_everything_at_the_end(monkeypatch):
    k = revolutx_live.Konto("a", 725., gebyr=.0009, dyrere=.0005)
    Boers(monkeypatch).koer(k)
    v = 725 / 4
    assert not k.ejer and k.handler[0]["maade"] == "tid" and k.penge == pytest.approx(725 - v * 1.0009 + v / 100.2 / 1.0005 * 100.8 * (1 - revolutx.TAKER))


@pytest.mark.parametrize("sving,handler,koebt", [(.2, 5, True), (.1, 5, False), (.2, 4, False)])
def test_live_wild_coins(monkeypatch, sving, handler, koebt):
    # Et par uden for de mest handlede købes kun, når mønten har svinget nok på Binance, og parret har haft fem køb og fem salg på tre timer.
    monkeypatch.setattr(revolutx, "ANTAL", 0)
    b, k, almindelig = Boers(monkeypatch), revolutx_live.Konto("a", 145., mindst=.004, over=0., vild=True), revolutx_live.Konto("b", 145.)
    monkeypatch.setattr(b, "handler_siden", lambda ms, sider=10: [(b.start - 60, "AAA/USD", 100., x) for x in (1., -1.) for _ in range(handler)] if sider > 10 else [])
    monkeypatch.setattr(revolutx_live, "handler_siden", b.handler_siden)
    v = revolutx_live.Vilde(["AAA/USD"], type("T", (), dict(seneste=(0., {"AAA": sving}))))
    _, set_, naaet = revolutx_live.koer(["AAA/USD"], np.array([.01]), [almindelig, k], 5, b, v)
    assert bool(k.handler) == koebt == naaet[True] and not almindelig.handler and set_[False] == 0


def test_live_closes_before_midnight(monkeypatch):
    # Der købes ikke den sidste time før midnat, og det, der er købt før, er solgt inden midnat.
    b, k = Boers(monkeypatch), revolutx_live.Konto("a", 145.)
    b.nu = b.start = b.start // 86400 * 86400 + 82800
    b.koer(k)
    assert not k.handler
    b, k = Boers(monkeypatch), revolutx_live.Konto("a", 145., levetid=7200)
    b.nu = b.start = b.start // 86400 * 86400 + 82800 - 300
    b.koer(k, minutter=65)
    assert len(k.handler) == 1 and k.handler[0]["maade"] == "tid" and k.handler[0]["solgt"] % 86400 > 86340


def test_live_waits_for_fresh_prices(monkeypatch):
    b, k = Boers(monkeypatch), revolutx_live.Konto("a", 145.)
    monkeypatch.setattr(Boers, "seneste", property(lambda self: (self.nu - 10, {})))
    assert b.koer(k)[1][False] == 0 and k.penge == 145


def test_live_drops_coins_with_coarse_prices(monkeypatch):
    # WLFI koster 0,0063 USDT, og mindste kurstrin på Binance er 0,0001. BBB har et stort spread i ét af de fem billeder.
    svar = iter([{"AAA": (100., 100.01), "WLFI": (.0063, .0064), "BBB": (10., 10.5 if i == 2 else 10.01), "CCC": (0., 1.)} for i in range(5)])
    monkeypatch.setattr(revolutx_live, "_binance", lambda sti, moenter: {m: dict(bidPrice=str(b), askPrice=str(a)) for m, (b, a) in next(svar).items()})
    monkeypatch.setattr(revolutx_live.time, "sleep", lambda s: None)
    assert revolutx_live.fine() == {"AAA", "BBB"}


def test_live_deep_bids(monkeypatch):
    # Kursen er 100, og buddet ligger 2 % under, på 98. Et salg til 98 når ikke forbi os. Et salg på 0,01 mønt til 97,5 giver os 0,01 mønt, og det næste fylder resten af buddet.
    alle = type("V", (), dict(maa=lambda self, t: np.array([True]), handel=lambda self, *a: None))()
    k, h = revolutx_live.Dyb("a", 145., 0., 0., 0., False, *revolutx.BEGGE_VEJE), revolutx_live.Dyb("b", 145., 0., .0009, 0., True, *revolutx.BEGGE_VEJE)
    salg = revolutx_live.DybeSalg(["AAA/USD"])
    _, set_, naaet = Boers(monkeypatch, koeb=[(180, "AAA/USD", 98., -10.), (181, "AAA/USD", 97.5, -.01), (182, "AAA/USD", 97.5, -10.), (199, "AAA/USD", 101.)]).koer(k, h, vilde=alle, dybe=salg)
    v = 145 / revolutx.DYBE_BUD
    assert set_ == {2: 2} and naaet == {2: 2} and salg.tal[0] == pytest.approx(2, abs=.01)
    for konto, gebyr in ((k, 0.), (h, .0009)):
        assert len(konto.handler) == 1 and konto.handler[0]["maade"] == "fast" and konto.handler[0]["koebskurs"] == pytest.approx(98.) and not konto.ejer
        assert konto.penge == pytest.approx(145 - v * (1 + gebyr) + v / 98 * 100.17 * (1 - gebyr), abs=.02)


def test_live_deep_bid_is_picked_off(monkeypatch):
    # Falder kursen forbi buddet, før vi når at flytte det, får vi mønten for dyrt.
    k = revolutx_live.Dyb("a", 145., 0., 0., 0., False, *revolutx.BEGGE_VEJE)
    k.byd(0, np.array([100.]), np.array([.01]), [0])
    k.byd(1, np.array([98.5]), np.array([.01]), [0])
    assert not k.ejer and k.bud[0][1][-1][1] == 96.53
    k.byd(2, np.array([96.]), np.array([.01]), [0])
    assert k.ejer[0]["brugt"] == pytest.approx(29) and k.penge == pytest.approx(116) and k.ramte == 1 and 0 not in k.bud              # der er højst en femtedel af kontoen i et par


def test_live_deep_bids_follow_the_deep_sales():
    # Buddene ligger dér, hvor der sidst er solgt dybt, og ellers i de mest handlede par. Det huskes fra kørsel til kørsel og tæller halvt efter seks timer.
    par = [f"M{i}/USD" for i in range(30)]
    s = revolutx_live.DybeSalg(par, dict(tid=6e7 - 21600, salg={"M20/USD": 4., "M25/USD": .06, "VÆK/USD": 9.}))
    maa = np.arange(30) != 1
    s.nyt(6e7, np.full(30, 100.), maa)
    assert s.valgt == [20, 0, 2, 3, 4] and s.tal[20] == pytest.approx(2)
    for t, kurs, maengde in ((6e7 + .2, 97., -1.), (6e7 + 1, 98.5, -1.), (6e7 + 1, 97., 1.), (6e7 + 1, 97., -1.)):                  # for tidligt, ikke dybt nok, et køb, et dybt salg
        s.handel(29, t, kurs, maengde)
    s.nyt(6e7 + 60, np.full(30, 100.), maa)
    assert s.set == 1 and s.valgt[:3] == [20, 29, 0]
    assert s.gem() == dict(tid=6e7 + 60, salg={"M20/USD": pytest.approx(2, abs=.01), "M29/USD": pytest.approx(1, abs=.01)})


def test_live_accounts(tmp_path, monkeypatch):
    monkeypatch.setattr(revolutx_live, "vaelg", lambda dag: (["AAA/USD"], np.array([.01])))
    monkeypatch.setattr(revolutx_live, "Binance", lambda moenter, *a: type("T", (), dict(start=lambda self: None))())
    kaldt = []

    def koer(par, trin, konti, minutter, kurser, vilde, dybe):
        kaldt.append((konti[0].start, konti[-1].navn, konti[-1].start, len(konti)))
        for k in konti:
            k.penge *= 1.02 if k.vild else 1.01
            k.handler.append(dict(konto=k.navn, j=0, koebt=100, koebskurs=1.23456789, beloeb=36., solgt=700, salgskurs=1.25, resultat=.01, maade="fast"))
        return 3600., {False: 7, True: 9}, {False: 6, True: 8}
    monkeypatch.setattr(revolutx_live, "koer", koer)
    for nu, i_alt in (("2026-12-22T23:59", 0), ("2026-12-23T00:01", 1), ("2026-12-23T05:30", 2), ("2027-01-07T00:01", 2)):          # før start, første gang, lige efter, efter slut
        revolutx_live.main(60, tmp_path, datetime.fromisoformat(nu + "+00:00"))
        assert len(kaldt) == i_alt
    assert kaldt == [(145., "begge-4", 725., 16), (146.45, "begge-4", 739.5, 16)]
    d = revolutx_live.site_data(*revolutx_live.laes(tmp_path))
    assert d["gange"] == 2 and d["timer"] == 2 and (d["set"], d["naaet"]) == (14, 12) and d["konti"][0]["afkast"] == pytest.approx(.0201, abs=1e-5) and d["konti"][7]["handler"] == 2 and len(d["handler"]) == 2
    assert revolutx_live.site_data([], [])["konti"][2]["saldo"] == 725.
    # De vilde konti har egne filer.
    v = revolutx_live.site_data(*revolutx_live.laes(tmp_path, vild=True), vild=True)
    assert (v["gange"], v["set"], v["naaet"]) == (2, 18, 16) and [k["id"] for k in v["konti"]] == [f"{navn}-{i}" for navn in ("vild", "begge") for i in range(1, 5)] and v["konti"][0]["afkast"] == pytest.approx(.0404, abs=1e-5)


# ---------- meldings-forsøget ----------

@pytest.mark.parametrize("titel, svar", [
    ("Binance Will Delist GLMR, GNS, HEI, MOVR on 2026-12-22", ("fjernes", ["GLMR", "GNS", "HEI", "MOVR"])),
    ("Binance Announced the First Batch of Vote to Delist Results and Will Delist BADGER, BAL on 2025-04-16", ("fjernes", ["BADGER", "BAL"])),
    ("Binance Will Delist UTK and Support Rebranding and Airdrop Plan on Binance Alpha", ("fjernes", ["UTK"])),
    ("Binance Will Extend the Monitoring Tag to Include STMX & TROY, Remove the Monitoring Tag for CVX & SUN, and Remove the Seed Tag for ARKM on 2025-01-02", ("overvåges", ["STMX", "TROY"])),
    ("Binance Will Extend the Monitoring Tag to Include ANT, D & ZEN, and Remove the Seed Tag for GMX on 2024-01-04", ("overvåges", ["ANT", "D", "ZEN"])),
    ("Binance Will Extend the Monitoring Tag to GPS on 2025-03-07", ("overvåges", ["GPS"])),
    ("Binance Will Remove the Monitoring Tag for ZEC and the Seed Tag for ENA on 2025-07-09", None),
    ("Binance Margin And Loan Will Delist BTTC & POWR on 2026-08-14", None),
    ("Binance Futures Will Delist USDⓈ-M AERGOUSDT Perpetual Contract (2026-07-24)", None),
    ("Binance Will Delist All American-Style Daily Options", None),
    ("Binance Will List Monad (MON) with Seed Tag Applied", None)])
def test_melding_titel(titel, svar):
    assert meldinger.laes_titel(titel) == svar


MELDT = 1796698800                                  # 8. december 2026 kl. 03.00 UTC


def test_melding_handel():
    m = meldinger
    bud = [(MELDT + 60 * k, 100. - k / 60, 101. - k / 60) for k in range(700)]                         # falder 1 pr. time, ca. 1 % mellem køb og salg
    h = m.handel(MELDT, bud, [(MELDT + 3600, .5), (MELDT + 7200, .002)])                                 # renten for den time, der er begyndt før handlen, tæller ikke
    assert h["ind"] == MELDT + 3600 and h["ud"] == MELDT + 9 * 3600 and h["salg"] == 99 and h["koeb"] == 92
    assert h["afkast"] == pytest.approx(1 - 92 / 99 - 2 * m.GEBYR + .002, abs=1e-6)
    # For langt mellem priserne de første ti minutter: så ventes der. Aldrig tæt nok: ingen handel.
    bred = [(t, b - 5 if MELDT + 3600 <= t < MELDT + 4200 else b, k) for t, b, k in bud]
    assert m.handel(MELDT, bred, [])["ind"] == MELDT + 4200
    assert m.handel(MELDT, [(t, b - 5, k) for t, b, k in bud], []) == dict(grund="for langt mellem købs- og salgspris")
    assert m.handel(MELDT, bud[:30], []) == dict(grund="kan ikke handles på Kraken")
    # Ikke tæt ved lukketid: køb til den bedste pris i den halve time.
    sen = [(t, b - 5 if t >= MELDT + 9 * 3600 else b, k) for t, b, k in bud]
    assert m.handel(MELDT, sen, [])["koeb"] == pytest.approx(min(k for t, _, k in bud if MELDT + 9 * 3600 <= t < MELDT + 9.5 * 3600))


def test_melding_stop():
    m, bud = meldinger, [(MELDT + 60 * k, 100., 101.) for k in range(700)]
    op = lambda fra, til, koeb=131.: [(t, koeb - 1, koeb) if fra <= (t - MELDT) // 60 < til else (t, b, k) for t, b, k in bud]
    assert m.handel(MELDT, op(100, 700), [], m.STOP)["ud"] == MELDT + 101 * 60                           # to minutter i træk
    assert m.handel(MELDT, op(100, 101), [], m.STOP)["ud"] == MELDT + 9 * 3600                           # et enkelt minut tæller ikke
    assert m.handel(MELDT, op(100, 700, 129.), [], m.STOP)["ud"] == MELDT + 9 * 3600                     # under 30 % imod
    assert m.handel(MELDT, op(10, 20), [], m.STOP)["ud"] == MELDT + 9 * 3600                             # før vi er inde
    tom = [(t, b / 2 if k > 101 else b, k) for t, b, k in op(100, 700)]
    assert m.handel(MELDT, tom, [], m.STOP)["ud"] > MELDT + 9 * 3600 - 1                                 # en tom bog er ikke et rigtigt kursspring
    assert m.handel(MELDT, op(100, 700), [])["ud"] == MELDT + 9 * 3600                                   # Binance-meldinger har intet stop


def upbit_besked(nr, tekst, tid="2026-12-08T03:00:00+00:00"):
    return f'''<div class="tgme_widget_message" data-post="upbit_news/{nr}"><div class="tgme_widget_message_text js-message_text" dir="auto">{tekst} <a href="https://upbit.com"><b>🔗 공지사항 확인하기</b></a></div>
<a class="tgme_widget_message_date"><time datetime="{tid}" class="time">03:00</time></a></div>'''


def test_upbit_side():
    ny = "신규 거래지원 안내 (KRW, BTC, USDT 마켓)"
    side = "".join([upbit_besked(1, f"[거래] 리네아(LINEA) {ny}"), upbit_besked(2, "[입출금] 폴카닷(DOT) 입출금 일시 중단 안내"), upbit_besked(3, "[거래] 사이버(CYBER) 거래 유의 종목 지정 안내"),
                    upbit_besked(4, f"[거래] 블록스트리트(BSB) {ny} (거래지원 개시 시점 변경 안내) 업데이트 내용 확인하기"), upbit_besked(5, "[거래] 솔라나(SOL), 네오(NEO) BTC, USDT 마켓 디지털 자산 추가", "2026-12-09T09:46:14+00:00")])
    assert meldinger.laes_upbit(side) == [dict(tid=MELDT, titel=f"[거래] 리네아(LINEA) {ny}", type="sættes på Upbit", moenter=["LINEA"]),
                                          dict(tid=1796809574, titel="[거래] 솔라나(SOL), 네오(NEO) BTC, USDT 마켓 디지털 자산 추가", type="sættes på Upbit", moenter=["SOL", "NEO"])]


def test_upbit_samme_moent_taeller_en_gang():
    x = lambda titel, tid, *moenter: dict(tid=tid, titel=titel, type="sættes på Upbit", moenter=list(moenter))
    M = []
    meldinger.tilfoej(M, [x("a", MELDT, "AAA"), x("b", MELDT + 3600, "AAA", "BBB"), x("c", MELDT + 7200, "BBB"), x("d", MELDT + 90000, "AAA")])
    meldinger.tilfoej(M, [x("a", MELDT, "AAA"), x("c", MELDT + 7200, "BBB")])
    assert [(y["titel"], y["moenter"]) for y in M] == [("a", ["AAA"]), ("b", ["BBB"]), ("d", ["AAA"])]
    fjernes = dict(tid=MELDT + 60, titel="e", type="fjernes", moenter=["AAA"])
    meldinger.tilfoej(M, [fjernes])
    assert M[-1] == fjernes


def test_melding_lukkes_samme_dag():
    midnat = MELDT - 3 * 3600
    assert meldinger.slut(midnat + 17 * 3600) == midnat + 23 * 3600 + 50 * 60 and meldinger.slut(MELDT) == MELDT + 9 * 3600
    assert meldinger.handel(midnat + 22 * 3600, [(midnat + 23 * 3600, 100., 100.5)], []) == dict(grund="for sent på dagen")


def test_melding_update_og_regnskab(tmp_path, monkeypatch):
    m, kald = meldinger, []
    ny = [dict(tid=MELDT + 86400 * 20, titel="Binance Will Delist AAA, BBB on 2027-01-10", type="fjernes", moenter=["AAA", "BBB"])]
    monkeypatch.setattr(m, "meldinger", lambda fra: ny)
    monkeypatch.setattr(m, "noteringer", lambda fra: [])
    monkeypatch.setattr(m, "afregn", lambda x: kald.append(x["tid"]) or [dict(moent="AAA", afkast=.1), dict(moent="BBB", grund="findes ikke på Kraken")])
    monkeypatch.setattr(m, "okx_futures", dict)
    t = ny[0]["tid"]
    assert "handler" not in m.update(tmp_path, t + 3600)[0][0] and not kald
    M, tavs = m.update(tmp_path, m.slut(t) + 3600)
    assert not tavs and kald == [t] and m.update(tmp_path, t + 86400) == (M, []) and kald == [t]          # kun én linje og kun afregnet én gang
    monkeypatch.setattr(m, "meldinger", lambda fra: {}["data"])
    assert m.update(tmp_path, t + 86400) == (M, ["Binance"])                                             # Binance svarer ikke: de gamle meldinger bliver stående
    M += [dict(ny[0], titel="mærke", type="overvåges", tid=t + 86400, handler=[dict(moent="CCC", afkast=-.05)])]
    b = {x["id"]: x for x in m.site_data(M)["bots"]}
    assert b["melding-1"]["afkast"] == pytest.approx(1.1 * .95 - 1) and b["melding-2"]["afkast"] == pytest.approx(1.2 * .9 - 1) and b["melding-3"]["afkast"] == pytest.approx(.1)
    assert b["melding-1"]["meldinger"] == 2 and b["melding-1"]["vaerste"] == pytest.approx(-.05) and m.site_data([])["bots"][0]["saldo"] == C.START_CAPITAL
    # Upbits meldinger tæller kun i deres egne regnskaber.
    n = {x["id"]: x for x in m.site_data(M + [dict(ny[0], titel="ny", type="sættes på Upbit", tid=t + 2 * 86400, handler=[dict(moent="DDD", afkast=.2)])])["bots"]}
    assert all(n[k] == b[k] for k in ("melding-1", "melding-2", "melding-3")) and b["upbit-1"]["meldinger"] == 0 and n["upbit-1"]["afkast"] == pytest.approx(.2)
    assert n["samlet-1"]["afkast"] == pytest.approx(1.1 * .95 * 1.2 - 1) and n["samlet-2"]["afkast"] == pytest.approx(1.2 * .9 * 1.4 - 1)


def test_okx_spread():
    bog = dict(bids=[["100", "5", "0", "1"], ["99", "100", "0", "1"]], asks=[["101", "1000", "0", "1"]])
    assert meldinger.spread(bog, 1) == pytest.approx(100 * (1 - 1000 / (5 + 500 / 99) / 101), abs=1e-3)     # halvdelen til 100, resten til 99
    assert meldinger.spread(bog, .001) is None                                                           # ikke 1.000 dollar i bogen


def test_okx_handel():
    m, kurs = meldinger, [(MELDT + 60 * k, 100. - k / 60, 100. - (k + 1) / 60) for k in range(600)]      # falder 1 pr. time
    handel = lambda *maalt, renter=(), stop=None, kurs=kurs: m.handel_okx(MELDT, [[MELDT + s, x] for s, x in maalt], kurs, renter, stop)
    h = handel((60, 9.), (4000, 1.), (9 * 3600 - 100, 2.), renter=[(MELDT + 3600, .5), (MELDT + 7200, .002)])
    assert h["ind"] == MELDT + 4020 and h["ud"] == MELDT + 9 * 3600                                      # efter målingen og ikke før
    assert h["salg"] == pytest.approx((100 - 67 / 60) * .995) and h["koeb"] == pytest.approx(91 * 1.01)  # halvdelen af spreadet hver vej
    assert h["afkast"] == pytest.approx(1 - h["koeb"] / h["salg"] - 2 * m.GEBYR + .002, abs=1e-6)
    bred = dict(grund="for langt mellem købs- og salgspris")
    assert handel((60, 1.), (4000, 2.), (9000, 1.)) == bred and handel((4000, None)) == bred
    assert handel((3700, 2.), (5300, 1.))["ind"] == MELDT + 5340                                         # der ventes på, at det bliver tæt
    assert handel((60, 1.), (20000, 9.))["ind"] == MELDT + 3600                                          # ingen måling i den halve time: den nærmeste bruges
    assert handel((4000, 1.), kurs=kurs[:300]) == dict(grund="ingen kurs")
    op = lambda *minutter: [(t, a, 131. if k in minutter else b) for k, (t, a, b) in enumerate(kurs)]
    assert handel((3600, 1.), stop=m.STOP, kurs=op(100, 101))["ud"] == MELDT + 101 * 60                  # to minutter i træk
    assert handel((3600, 1.), stop=m.STOP, kurs=op(100))["ud"] == handel((3600, 1.), kurs=op(100, 101))["ud"] == MELDT + 9 * 3600


def test_okx_bruges_kun_naar_kraken_mangler(tmp_path, monkeypatch):
    m, t = meldinger, MELDT + 86400 * 20
    monkeypatch.setattr(m, "meldinger", lambda fra: [dict(tid=t, titel="x", type="fjernes", moenter=["AAA", "BBB", "CCC"])])
    monkeypatch.setattr(m, "noteringer", lambda fra: [])
    monkeypatch.setattr(m, "okx_futures", lambda: {"AAA": ("AAA-X", t - 1, 1.), "BBB": ("BBB-X", t - 1, 1.), "CCC": ("CCC-X", t + 1, 1.)})
    monkeypatch.setattr(m, "hent", lambda u, **q: dict(data=[dict(bids=[["99.5", "1000"]], asks=[["100.5", "1000"]])]))
    monkeypatch.setattr(m, "okx_kurs", lambda navn, fra, til: [(s, 100. - (s - t) / 3600, 100. - (s - t) / 3600) for s in range(fra, til + 1, 60)])
    monkeypatch.setattr(m, "okx_renter", lambda *a: [])
    monkeypatch.setattr(m, "afregn", lambda x: [dict(moent="AAA", afkast=.1), dict(moent="BBB", grund="findes ikke på Kraken"), dict(moent="CCC", grund="findes ikke på Kraken")])
    for s in (60, 3700, 5500):
        m.update(tmp_path, t + s)
    M, tavs = m.update(tmp_path, m.slut(t) + 3600)
    assert not tavs and {k: len(v) for k, v in M[0]["okx"].items()} == {"AAA": 3, "BBB": 3}              # CCC kom først på OKX efter meldingen
    a, b, c = M[0]["handler"]
    assert "okx" not in a and "okx" not in c and .05 < b["okx"]["afkast"] < .08
    k = m.regnskaber(M)
    assert k["samlet-1"][0][2] == k["melding-1"][0][2] == .1 and k["bred-1"][0][2] == pytest.approx((.1 + b["okx"]["afkast"]) / 2, abs=1e-6)
    # Svarer OKX ikke, mister de andre regnskaber intet, og der prøves igen næste gang.
    (tmp_path / "meldinger.json").unlink()
    m.update(tmp_path, t + 3700)
    futures = m.okx_futures
    monkeypatch.setattr(m, "okx_futures", lambda: {}["data"])
    N, tavs = m.update(tmp_path, m.slut(t) + 3600)
    assert tavs == ["OKX"] and m.regnskaber(N)["samlet-1"] == k["samlet-1"] and m.regnskaber(N)["bred-1"][0][2] == .1
    monkeypatch.setattr(m, "okx_futures", futures)
    assert "afkast" in m.update(tmp_path, m.slut(t) + 7200)[0][0]["handler"][1]["okx"]


def test_every_trial_reaches_the_site(tmp_path, monkeypatch):
    # Et forsøg, der fejler, mangler på siden. Her må der ikke mangle noget, selv om ingen har handlet endnu.
    med = {}
    for navn, sti in (("DATA", tmp_path), ("START", tmp_path / "start.json"), ("EQ", tmp_path / "saldo.csv"), ("TR", tmp_path / "handler.csv")):
        monkeypatch.setattr(run, navn, sti)
    monkeypatch.setattr(run, "build", lambda *a: med.update(a[-1]))
    monkeypatch.setattr(data, "fetch_crypto", lambda *a: 1 / 0)
    monkeypatch.setattr(data, "alpaca_headers", lambda: None)
    for modul, svar in ((short, ()), (nasdaq, None)):
        monkeypatch.setattr(modul, "update", lambda *a, svar=svar: svar)
        monkeypatch.setattr(modul, "site_data", lambda *a: {})
    monkeypatch.setattr(meldinger, "meldinger", lambda fra: [])
    monkeypatch.setattr(meldinger, "noteringer", lambda fra: [])
    assert run.main(1.8e9) and set(med) == {"short", "nasdaq", "meldinger", "revolutx", "live", "vild", "dybe"}
