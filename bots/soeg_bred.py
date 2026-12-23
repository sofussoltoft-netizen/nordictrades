"""Runde 56: flere slags meldinger, der kan få en mønt til at stige eller falde i timevis. Søger i offentlige nyhedskanaler på Telegram efter Coinbase, der stopper handel, Grayscales lister, ETF-ansøgninger, virksomheder der køber en mønt, og Elon Musk. Skriver tid, kanal, emne og de første ord."""
import re
import time
from concurrent.futures import ThreadPoolExecutor

from .boers_noter import soeg

EMNER = {"coinbase stopper": (("Coinbase suspend", r"suspend|delist|disable"), ("Coinbase 暂停", r"暂停.{0,40}交易|下架|停止.{0,30}交易"), ("Coinbase 下架", r"下架|暂停")),
         "grayscale": (("Grayscale", r"trust|consider|launch|list|adds?|fund"), ("灰度", r"信托|考虑|推出|新增|名单|基金")), "etf": (("ETF S-1", r"S-1|files|filed|registers"), ("19b-4", r"19b-4"), ("ETF 申请", r"提交|申请|注册")),
         "virksomhed køber": (("treasury strategy", r"treasury"), ("财库", r"财库|储备|购买|增持")), "musk": (("Elon Musk", r"musk"), ("马斯克", r"马斯克")), "robinhood": (("Robinhood 上线", r"上线|上架|新增"), ("Robinhood lists", r"list|add")), "binance us": (("Binance.US", r"list|delist|上线|下架"),),
         "bytte": (("rebrand", r"rebrand|swap|migrat"), ("更名", r"更名|升级为|代币迁移|兑换"))}
KANALER = ("theblockbeats", "WuBlockchainEnglish", "foresightnews", "odaily_news", "news_crypto", "cointelegraph", "BWEnews", "TreeNewsFeed")


def main():
    t0 = time.time(); Q = [(e, k, q, r) for e, v in EMNER.items() for q, r in v for k in KANALER if (re.search(r"[\u4e00-\u9fff]", q) is None) != (k in ("theblockbeats", "foresightnews", "odaily_news")) or k == "BWEnews"]

    def en(z):
        e, k, q, r = z
        try: U = soeg(k, q)
        except Exception as x: return z, repr(x)[:100]
        return z, [(t, i, x) for i, (t, x) in sorted(U.items()) if t > 1640995200 and re.search(r, x, re.I)]
    with ThreadPoolExecutor(6) as ex:
        for (e, k, q, r), U in ex.map(en, Q):
            print("SB", e, "|", k, "|", q, "|", U if isinstance(U, str) else len(U), "sek", round(time.time() - t0), flush=True)
            if not isinstance(U, str):
                for t, i, x in U: print("SL", e.replace(" ", "_"), k, int(t), i, x[:170])


if __name__ == "__main__":
    main()
