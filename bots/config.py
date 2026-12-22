"""Faste rammer for forsøget. Ændr dem ikke undervejs, ellers kan tallene ikke sammenlignes."""

START_CAPITAL = 750.0  # USD pr. bot, ca. 5.000 kr.
BAR_MIN = 5
WARMUP_DAYS = {"krypto": 20, "aktier": 32}  # kalenderdage med data før den dag, der handles

CRYPTO = "BTC ETH SOL XRP DOGE ADA LINK AVAX LTC DOT".split()

# Kun enkeltaktier kan købes. Private i EU kan normalt ikke købe amerikanske ETF'er
# (de mangler et PRIIPs-dokument), så SPY og QQQ bruges kun som signal og som kontrol.
SECTORS = {
    "tech": "AAPL MSFT GOOGL META AMZN ORCL CRM NFLX".split(),
    "chips": "NVDA AMD AVGO INTC".split(),
    "bank": "JPM BAC GS V MA".split(),
    "sundhed": "UNH LLY JNJ".split(),
    "energi": "XOM CVX".split(),
    "forbrug": "PG KO PEP WMT COST HD MCD TSLA".split(),
}
STOCKS = [s for g in SECTORS.values() for s in g]
INDEX = ["SPY", "QQQ"]
PAIRS = [("KO", "PEP"), ("V", "MA"), ("JPM", "BAC"), ("XOM", "CVX"), ("GOOGL", "META"),
         ("NVDA", "AMD"), ("WMT", "COST"), ("MSFT", "ORCL")]

# Bots har højst så mange positioner ad gangen, og deler pengene ligeligt.
SLOTS = {"krypto": 3, "aktier": 2}
MAX_ENTRIES_PER_DAY = 6
COOLDOWN_BARS = 12
LAST_ENTRY_MIN = 30   # ingen nye køb den sidste halve time
FLAT_MIN = 10         # alt sælges senest så mange minutter før dagen slutter

# --- Omkostninger, pr. side ---
# Krypto: Revolut X, taker 0,09 %. Halvt spread + glidning er et bevidst forsigtigt skøn.
CRYPTO_FEE = 0.0009
CRYPTO_SLIP = {"BTC": 0.0002, "ETH": 0.0002}
CRYPTO_SLIP_DEFAULT = 0.0005
# Faste bud (limit-ordrer): Revolut X, maker 0 %. Et bud regnes først som handlet, når kursen er gået
# mindst FILL_THROUGH forbi det, fordi man står bagest i køen.
CRYPTO_MAKER_FEE = 0.0
FILL_THROUGH = 0.0002
STOP_EXTRA_SLIP = 0.003   # et stop udløses ofte midt i et krak, hvor kursen løber (skøn)
# Aktier: Interactive Brokers "tiered": 0,0035 USD pr. aktie, mindst 0,35 USD, højst 1 % af handlen.
IB_PER_SHARE, IB_MIN, IB_MAX_PCT = 0.0035, 0.35, 0.01
STOCK_SLIP = 0.0003   # halvt spread + glidning + små børsgebyrer (skøn)


def slip(market, sym):
    if market == "krypto":
        return CRYPTO_SLIP.get(sym, CRYPTO_SLIP_DEFAULT)
    return STOCK_SLIP


def fee(market, shares, price):
    value = shares * price
    if market == "krypto":
        return value * CRYPTO_FEE
    return min(max(IB_MIN, IB_PER_SHARE * shares), IB_MAX_PCT * value)
