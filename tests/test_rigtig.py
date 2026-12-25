import base64
import io
import json
import urllib.error

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from bots import revolutx as rx
from bots import revolutx_live as rl
from bots import rigtig

PAR, TRIN = "AAA/USD", dict(base_step="0.01", quote_step="0.0001", min_base=.01, min_quote=1.)
NU = 1.8e9 - 1.8e9 % 86400 + 36000                          # kl. 10 UTC


@pytest.fixture
def ur(monkeypatch):
    u = [NU]
    monkeypatch.setattr(rigtig.time, "time", lambda: u[0])
    monkeypatch.setattr(rigtig.time, "sleep", lambda s: u.__setitem__(0, u[0] + s))
    return u


def ny(tmp_path, usd=145., penge=500., boers=None):
    return rigtig.Bot(boers or rigtig.Proeveboers(penge), usd, tmp_path / "rigtig.json", {PAR: TRIN, "BBB/USD": TRIN, "CCC/USD": TRIN, "DDD/USD": TRIN, "EEE/USD": TRIN})


def runde(bot, ur, M=1., h=.005, bid=.99, andres=(), sek=1):
    """Ét sekund på børsen."""
    ur[0] += sek
    bot.boers.marked({PAR: bid}, andres)
    bot.pas_paa(bot.boers.saldi(), bot.boers.aktive(), {PAR: M}, {PAR: h}, {PAR: bid}, ur[0])


def test_rounding():
    assert rigtig.rund(1.23456, "0.001") == "1.234" and rigtig.rund(1.23456, "0.001", True) == "1.235" and rigtig.rund(5e-7, "0.0000001") == "0.0000005" and rigtig.rund(12345., "10") == "12340"


def test_signature(monkeypatch):
    privat, set_ = Ed25519PrivateKey.generate(), []

    def aabn(r, timeout):
        set_.append(r)
        return io.BytesIO(b"[]")
    monkeypatch.setattr(rigtig.urllib.request, "urlopen", aabn)
    b = rigtig.Boers("abc", privat)
    b.laeg(PAR, "buy", "1.5", "10", straks=True)
    b.kald("GET", "/orders/active", limit=300)
    for r, sti in zip(set_, ("/api/1.0/orders", "/api/1.0/orders/activelimit=300")):
        h = {k.lower(): v for k, v in r.header_items()}
        privat.public_key().verify(base64.b64decode(h["x-revx-signature"]), (h["x-revx-timestamp"] + r.method + sti).encode() + (r.data or b""))
    krop = json.loads(set_[0].data)
    assert krop["symbol"] == "AAA-USD" and krop["order_configuration"] == {"limit": {"price": "1.5", "base_size": "10", "time_in_force": "ioc"}} and set_[1].full_url.endswith("/orders/active?limit=300")


def test_no_blind_retry(monkeypatch):
    # En ordre sendes kun én gang, også når svaret bliver væk. En forespørgsel må gerne gentages.
    kald = []

    def aabn(r, timeout):
        kald.append(r.method)
        raise TimeoutError
    monkeypatch.setattr(rigtig.urllib.request, "urlopen", aabn)
    monkeypatch.setattr(rigtig.time, "sleep", lambda s: None)
    b = rigtig.Boers("abc", Ed25519PrivateKey.generate())
    for f, n in ((lambda: b.laeg(PAR, "sell", "1", "1"), 1), (b.saldi, 3)):
        kald.clear()
        with pytest.raises(rigtig.Uvist):
            f()
        assert len(kald) == n

    def nej(r, timeout):
        raise urllib.error.HTTPError("", 400, "", {}, io.BytesIO(b'{"message":"for lille"}'))
    monkeypatch.setattr(rigtig.urllib.request, "urlopen", nej)
    with pytest.raises(rigtig.Afvist, match="for lille"):
        b.saldi()


def test_buy_and_sell_to_own_price(tmp_path, ur):
    bot = ny(tmp_path)
    bot.koeb(PAR, [(.99, 1000.)], bot.boers.saldi(), ur[0])
    v = .25 * 145 / 1.0009
    assert bot.S["pos"][PAR]["brugt"] == pytest.approx(v * 1.0009, abs=.02)                          # højst en fjerdedel
    runde(bot, ur)
    (a,) = bot.boers.aktive()
    assert a["kurs"] == 1.004 and a["rest"] == pytest.approx(v / .99, abs=.02)                       # 0,8 x halvt spread over midten
    runde(bot, ur, M=1.01)
    assert bot.boers.aktive()[0]["kurs"] == pytest.approx(1.0141) and len(bot.boers.aktive()) == 1
    runde(bot, ur, M=1.01, andres=[(PAR, 1.02, 1000.)], sek=5)
    runde(bot, ur)
    assert not bot.S["pos"] and bot.S["handler"] == bot.S["plus"] == 1 and bot.S["tjent"] == pytest.approx(v / .99 * (1.0141 * .9991 - .99 * 1.0009), abs=.02)
    log = [json.loads(x) for x in (tmp_path / "rigtig_log.jsonl").read_text().splitlines()]
    assert log[-1]["hvad"] == "solgt" and log[-1]["fast"] == 1
    assert json.loads((tmp_path / "rigtig.json").read_text())["tjent"] == bot.S["tjent"]


def test_sells_to_stale_bid_after_two_looks(tmp_path, ur):
    bot = ny(tmp_path)
    bot.koeb(PAR, [(.99, 1000.)], bot.boers.saldi(), ur[0])
    runde(bot, ur, bid=.9995)
    assert bot.boers.aktive()[0]["kurs"] == 1.004
    runde(bot, ur, bid=.9995)
    assert bot.boers.aktive()[0]["kurs"] == .9995
    runde(bot, ur, bid=.9995, sek=3)
    runde(bot, ur)
    assert not bot.S["pos"] and bot.S["plus"] == 1


def test_time_limits(tmp_path, ur):
    bot = ny(tmp_path)
    bot.koeb(PAR, [(.99, 1000.)], bot.boers.saldi(), ur[0])
    runde(bot, ur)
    runde(bot, ur, sek=7300)
    assert bot.boers.aktive()[0]["kurs"] == 1.                                                       # midten efter to timer
    for _ in range(4):
        runde(bot, ur, sek=7300 if not _ else 3)
    assert not bot.S["pos"] and not bot.boers.aktive() and bot.S["tjent"] < 0                        # markedet efter fire


def test_budget(tmp_path, ur):
    # Der ligger 500 dollar, men botten må kun bruge 145, og højst en fjerdedel i hver mønt.
    bot = ny(tmp_path)
    for p in bot.par:
        bot.koeb(p, [(1., 1000.)], bot.boers.saldi(), ur[0])
    assert 500 - bot.boers.penge["USD"] == pytest.approx(145, abs=.1) and len(bot.S["pos"]) == 4
    bot.koeb(PAR, [(1., 1000.)], bot.boers.saldi(), ur[0] + 60)
    assert 500 - bot.boers.penge["USD"] <= 145
    # Og aldrig i den sidste time.
    sen = ny(tmp_path / "..", boers=None)
    sen.S["pos"] = {}
    sen.koeb(PAR, [(1., 1000.)], sen.boers.saldi(), NU - 36000 + 82801)
    assert sen.boers.penge["USD"] == 500


def test_own_coins_are_never_sold(tmp_path, ur):
    bot = ny(tmp_path)
    bot.boers.penge["AAA"] = 7.
    bot.koeb(PAR, [(.99, 1000.)], bot.boers.saldi(), ur[0])
    bot.luk = True
    for _ in range(6):
        runde(bot, ur, sek=3)
    assert not bot.S["pos"] and bot.boers.penge["AAA"] == pytest.approx(7)


def test_missed_offer_and_lost_answer(tmp_path, ur, monkeypatch):
    # Nåede en anden buddet, glemmes det igen. Bliver svaret væk, men købet gik igennem, sælges mønten alligevel.
    bot = ny(tmp_path)
    laeg = bot.boers.laeg
    monkeypatch.setattr(bot.boers, "laeg", lambda *a, **k: None)
    bot.koeb(PAR, [(.99, 1000.)], bot.boers.saldi(), ur[0])
    for _ in range(9):
        runde(bot, ur, sek=3)
    assert not bot.S["pos"] and bot.S["handler"] == 0 and bot.S["tjent"] == 0

    def vaek(*a, **k):
        laeg(*a, **k)
        raise rigtig.Uvist("intet svar")
    monkeypatch.setattr(bot.boers, "laeg", vaek)
    bot.koeb(PAR, [(.99, 1000.)], bot.boers.saldi(), ur[0])
    for _ in range(4):
        runde(bot, ur, sek=3)
    assert len(bot.boers.aktive()) == 1 and bot.S["pos"][PAR]["koebt"] > 0                           # ét salgsbud, ikke flere


def test_stop_loss_and_restart(tmp_path, ur, monkeypatch):
    bot = ny(tmp_path)
    bot.S["tjent"] = -25.
    bot.koeb(PAR, [(1., 1000.)], bot.boers.saldi(), ur[0])
    for _ in range(4):
        runde(bot, ur, M=.85, bid=.85, sek=3)
    assert not bot.S["stoppet"]
    for _ in range(6):
        runde(bot, ur, M=.85, bid=.85, sek=3)
    assert "tabt" in bot.S["stoppet"] and not bot.S["pos"]
    n = len(bot.boers.egne)
    bot.koeb(PAR, [(.5, 1000.)], bot.boers.saldi(), ur[0] + 99)
    assert len(bot.boers.egne) == n
    igen = ny(tmp_path)                                                                             # husker det efter en genstart
    assert igen.S["stoppet"] == bot.S["stoppet"]
    kaldt = []
    monkeypatch.setattr(rigtig, "doegn", lambda *a: kaldt.append(1))
    rigtig.koer(igen)
    assert not kaldt


def test_leftovers_are_sold_after_a_crash(tmp_path, ur, monkeypatch):
    bot = ny(tmp_path)
    bot.koeb(PAR, [(.99, 1000.)], bot.boers.saldi(), ur[0])
    runde(bot, ur)
    igen = ny(tmp_path, boers=bot.boers)
    igen.par = {}
    monkeypatch.setattr(rx, "revolut", lambda sti, **k: {PAR: dict(base_step="0.01", quote_step="0.0001", min_order_size="0.01", min_order_size_quote="1")})
    monkeypatch.setattr(rl, "bud", lambda: (ur[0], {PAR: (.99, 1.01)}))
    monkeypatch.setattr(rigtig, "doegn", lambda *a: None)
    rigtig.koer(igen, 0)
    assert not igen.S["pos"] and not bot.boers.aktive() and bot.boers.penge["AAA"] == pytest.approx(0)


def test_whole_loop(tmp_path, ur, monkeypatch):
    # Et salgsbud på AAA bliver liggende 1 % under. Botten køber det, først når spreadet er målt, og sælger igen, inden den slukker.
    par = [PAR, "BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD"]
    slut = NU + 900

    def bud():
        ur[0] += 1
        k = {c: 100. for c in rl.STORE}
        B = {f"{c}/{v}": (99.9, 100.1) for c in k for v in ("USD", "EUR")} | {PAR: (.995, 1.005)}
        if NU + 700 < ur[0] < NU + 704:
            B[PAR] = (.985, .99)
        return ur[0], B
    monkeypatch.setattr(rl, "bud", bud)
    monkeypatch.setattr(rl, "vaelg", lambda dag: ([PAR], None))
    monkeypatch.setattr(rl, "handler_siden", lambda ms, **k: [])
    monkeypatch.setattr(rl, "bog", lambda p: ([(.99, 20.), (1.005, 99.)], [(.985, 9.)]))
    monkeypatch.setattr(rl, "Binance", lambda m, *a: type("B", (), dict(start=lambda s: None, seneste=property(lambda s: (ur[0], {"AAA": 1.} | {c: 100. for c in rl.STORE}))))())
    monkeypatch.setattr(rx, "revolut", lambda sti, **k: {p: dict(base_step="0.01", quote_step="0.0001", min_order_size="0.01", min_order_size_quote="1") for p in par})
    bot = ny(tmp_path)
    rigtig.doegn(bot, lambda: False, slut)
    koebt = [h for _, _, h in bot.boers.egne if h[1] == "buy"]
    assert len(koebt) == 1 and koebt[0][2] == .99 and koebt[0][3] == pytest.approx(20)
    assert not bot.S["pos"] and bot.S["handler"] == 1 and bot.boers.penge["AAA"] == pytest.approx(0)
    log = (tmp_path / "rigtig_log.jsonl").read_text()
    assert '"fejl"' not in log
