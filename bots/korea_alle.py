"""Runde 51: alle overskrifter fra de koreanske børser (også noteringer) med tid på sekundet, og hvilke nyhedskanaler på Telegram der kan læses langt tilbage. Skriver kun tid og overskrift."""
import html
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from .korea_hent import liste
from .korea_proev import side

KANALER = """PeckShieldAlert peckshield CertiKAlert certik BlockSecTeam blocksecalert cyversalerts cyvers_alerts SlowMist_Team WatcherGuru cointelegraph WuBlockchainEnglish wublock theblockofficial theblockbeats BlockBeats
TreeNewsFeed treenewsfeed coindesk CoinDeskGlobal thedefiant unfolded unfolded_defi defi_unfolded rektHQ rektnews lookonchain lookonchainchannel Coinbase_Announcements coinbase coinbaseassets CoinListingAlerts new_listings_alert cryptolistings
listingalerts upbit_news upbitnotice upbit_notice upbit_announcement bithumb_notice BithumbNotice coinness coinnesskr coinnesskorea bloomingbit bloomingbitkr blockmedia tokenpostkr PANewsLab odaily_news foresightnews ForesightNewsOfficial
defillama_hacks defimon_alerts defimonalerts HypernativeAlerts chainalert exploitalert web3isgreat news_crypto crypto_news binance_announcements BWEnews BWEnews_ bwe_news marketfeed crypto_headlines DecryptMedia decryptco beincrypto cryptoquant_alert Phyrex_News
zoomerfied zoomerfeed infinityhedge tier10k db_news tradfi_news kucoin_news Bitget_Announcements BitgetENOfficial bitgetofficial Kraken_announcements krakenfx CoinbaseListings OKXAnnouncements Bybit_Announcements""".split()


def proev(k):
    s, h = side(f"https://t.me/s/{k}"); B = re.findall(r'data-post="[^"/]+/(\d+)"(.*?)(?=data-post="|\Z)', h, re.S)
    if not B: return k, s, 0, "", "", ""
    t = re.findall(r'datetime="([^"]+)"', h); x = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", m))).strip()[:110] for m in re.findall(r'<div class="tgme_widget_message_text[^>]*>(.*?)</div>', h, re.S)]
    a = re.search(r'<span class="counter_value">([^<]+)</span> <span class="counter_type">subscribers', h)
    return k, s, int(B[-1][0]), t[-1][:16] if t else "", a[1] if a else "", x[-1] if x else ""


def main():
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(proev, dict.fromkeys(KANALER)):
            if r[2]: print("KP", *r, sep=" | ")
    with ThreadPoolExecutor(3) as ex: L = [x for q in ex.map(liste, range(1, 74)) for x in q]
    U = {i: (datetime.fromisoformat(d).timestamp(), t) for i, t, d in L}
    for i, (t, x) in sorted(U.items(), key=lambda q: q[1][0]): print("KE", int(t), i, x[:130])


if __name__ == "__main__":
    main()
