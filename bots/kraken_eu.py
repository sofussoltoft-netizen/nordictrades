"""Hvilke af Krakens futures er åbne for kunder i EØS? Krakens egen liste har felterne platformsPermitted og countriesBanned for hver future."""
from collections import Counter

from .fjern_boers import hent


def main():
    I = [i for i in hent("https://futures.kraken.com/derivatives/api/v3/instruments")["instruments"] if i["symbol"].startswith("PF_")]
    print("KEU futures", len(I), "| platforme:", dict(Counter(p for i in I for p in i.get("platformsPermitted") or ["(ingen)"])))
    print("KEU lande udelukket:", dict(Counter(p for i in I for p in i.get("countriesBanned") or ["(ingen)"]).most_common(60)))
    print("KEU kombinationer:", Counter(",".join(sorted(i.get("platformsPermitted") or [])) for i in I).most_common(12))
    for n in ("europa", "europa_crypto"):
        J = sorted(i["symbol"][3:-3] for i in I if n in (i.get("platformsPermitted") or [])); print("KEU", n, len(J), " ".join(J))
    U = sorted(i["symbol"][3:-3] for i in I if not {"europa", "europa_crypto"} & set(i.get("platformsPermitted") or [])); print("KEU ikke åbne for europa:", len(U), " ".join(U))
    print("KEU Danmark udelukket:", " ".join(sorted(i["symbol"][3:-3] for i in I if "DK" in (i.get("countriesBanned") or []) or "DNK" in (i.get("countriesBanned") or []))) or "ingen")
    x = next(i for i in I if i["symbol"] == "PF_XBTUSD"); print("KEU felter BTC", {k: v for k, v in x.items() if k not in ("marginLevels", "retailMarginLevels")})
    print("KEU marginskema", str({k: v for k, v in x.items() if "margin" in k.lower()})[:3000])


if __name__ == "__main__":
    main()
