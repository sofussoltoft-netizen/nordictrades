# NordicTrades

Tre daytrading-botter handler på papir med faste regler. Ingen AI, ingen rigtige penge. Målet er 5 % om måneden efter gebyrer.

- **Meldinger fra børser** (`bots/meldinger.py`): spiller på fald på Kraken eller OKX, en time efter at Binance fjerner en mønt eller advarer om det, eller Upbit sætter den på. Status til sommeren 2027.
- **Glemte bud** (`bots/revolutx_live.py`, kontoen `begge-4`): køber salgsbud på Revolut X, som andre har glemt at flytte, og sælger igen samme dag. Status 6. januar og 1. februar 2027.
- **Dybe bud** (samme fil, kontoen `net-4`): har faste købsbud 2 % under kursen på Revolut X. Status 6. januar og 1. februar 2027.

Siden viser kun de tre konti. På Revolut X kører der også andre udgaver af de samme regler ved siden af (mindre konto, mildere regning og tre ældre måder at købe og sælge på), så de kan sammenlignes.

## Drift

- `bots/run.py` (`bots.yml`, hver halve time): følger op på meldingerne og skriver `site/data.json`. Teksterne på siden står i `site/index.html`.
- `bots/revolutx_live.py` (`revolutx_live.yml`): handler sekund for sekund på de rigtige bud. Hver kørsel varer godt fem timer og starter selv den næste. Imens starter den også `bots.yml` og `revolutx.yml`, fordi GitHub springer de fleste planlagte kørsler over. Alle tre kører uden slutdato.
- `bots/revolutx.py` (`revolutx.yml`, én gang om dagen): regner de samme regler på alle handler fra dagen før, så livetallene kan holdes op mod regnestykket. Kræver `numba` og `pandas`.
- `data/`: resultaterne. Der tilføjes kun, intet ændres bagefter. Kurser gemmes ikke.
- `analyser/ÅÅÅÅ-MM-DD.md`: ugens analyse. Den nyeste vises på siden.

Ret ikke i en regel, der kører. Tilføj en ny med nyt id, ellers blandes gamle og nye tal.

Test: `python -m pytest tests`.

## Fjernet 23. december 2026

De ca. 90 første botter, Nasdaq-forsøget og forsøget med fald i aktier blev fjernet, fordi de tabte penge eller ikke kunne nå målet. Koden ligger i historikken (`ef1810a`), og søgekoden på grenen `spor3-test`.
Kontiene `dybe-1` til `dybe-4` blev stoppet samme dag på grund af en regnefejl og afløst af `net-1` til `net-4`.

## AI-duellen

`site/ai-duel/` er en selvstændig side, hvor 10 AI'er prøver at tjene mest på nettet med 10.000 kr. hver i papirpenge. Den bruger ikke botterne ovenfor. `data.json` bliver skiftet efter hver runde og er det eneste, der ændrer sig.
