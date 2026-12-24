"""Hovedprogram: følger op på meldings-botten og skriver hjemmesidens tal. De to botter på Revolut X kører for sig selv i revolutx_live.py.

    python -m bots.run
"""
import json
import sys
import time
from pathlib import Path

from . import meldinger, revolutx_live

ROD = Path(__file__).resolve().parent.parent


def main(now=None, rod=ROD):
    now, ud = now or time.time(), {}
    for navn, tal in (("melding", lambda: meldinger.site_data(*meldinger.update(rod / "data", now))), *((navn, lambda navn=navn: revolutx_live.site_data(navn, rod / "data")) for navn in revolutx_live.VIST)):
        try:
            ud[navn] = tal()
        except Exception as e:                      # den ene bot må ikke stoppe de andre
            print("FEJL", navn, repr(e), file=sys.stderr)
    analyser = sorted((rod / "analyser").glob("*.md"))
    analyse = dict(dato=analyser[-1].stem, tekst=analyser[-1].read_text()) if analyser else None
    (rod / "site" / "data.json").write_text(json.dumps(dict(opdateret=int(now), **ud, analyse=analyse), ensure_ascii=False, separators=(",", ":")))
    return len(ud) < 1 + len(revolutx_live.VIST)


if __name__ == "__main__":
    sys.exit(main())
