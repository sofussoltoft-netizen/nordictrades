"""Runde 44: hvilke andre børser melder offentligt, at de fjerner en mønt, og kan listen hentes bagud? OKX, Bybit, KuCoin, Bitget, Gate, Coinbase, HTX, Upbit, Kraken. Overskrifter og tidspunkter er offentlige."""
import json
import time

from .fjern_boers import hent

P = lambda n, d, k=500: print("MA", n, json.dumps(d, ensure_ascii=False, default=str)[:k], flush=True)


def main():
    P("OKX typer", hent("https://www.okx.com/api/v5/support/announcement-types"), 1500)
    for s in (1, 2):
        for x in (hent(f"https://www.okx.com/api/v5/support/announcements?annType=announcements-delistings&page={s}").get("data") or [{}])[0].get("details", []): print("MO", int(x["pTime"]) // 1000, time.strftime("%F %H:%M", time.gmtime(int(x["pTime"]) / 1000)), x["title"], flush=True)
        time.sleep(.5)
    for v in ("api.bybit.com", "api.bybit.nl", "api.bybit.eu", "api.bytick.com"): P("Bybit " + v, hent(f"https://{v}/v5/announcements/index?locale=en-US&type=delistings&page=1&limit=20"), 700); time.sleep(.5)
    for s in (1, 5, 20): P(f"KuCoin side {s}", hent(f"https://api.kucoin.com/api/v3/announcements?annType=delistings&lang=en_US&pageSize=50&currentPage={s}"), 700); time.sleep(.5)
    P("KuCoin 2025", hent("https://api.kucoin.com/api/v3/announcements?annType=delistings&lang=en_US&pageSize=50&startTime=1735689600000&endTime=1743465600000"), 700)
    P("Bitget", hent("https://api.bitget.com/api/v2/public/annoucements?annType=symbol_delisting&language=en_US"), 700)
    P("Gate", hent("https://www.gate.com/api/web/v1/announcement/list?cate=delisted&page=1"), 300)
    P("Coinbase", [x["id"] for x in hent("https://api.exchange.coinbase.com/products") if isinstance(x, dict) and (x.get("status") != "online" or x.get("cancel_only") or x.get("limit_only"))], 1500)
    P("HTX", hent("https://www.htx.com/-/x/support/public/getList/v2?page=1&limit=20&oneLevelId=360000031902&twoLevelId=360000039982&language=en-us"), 500)
    P("Upbit", hent("https://api-manager.upbit.com/api/v1/announcements?os=web&page=1&per_page=20&category=trade"), 400)
    P("Upbit indstillinger", hent("https://api.upbit.com/v1/market/all?is_details=true"), 900)
    P("Kraken", hent("https://api.kraken.com/0/public/AssetPairs?pair=XBTUSD"), 300)
    P("Kraken blog", hent("https://blog.kraken.com/wp-json/wp/v2/posts?search=delist&per_page=20&_fields=date_gmt,title"), 1500)


if __name__ == "__main__":
    main()
