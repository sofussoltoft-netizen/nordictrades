# NordicTrades

Ca. 90 daytrading-bots (godt 30 strategier × 3 varianter) handler på papir med faste regler. Ingen AI, ingen rigtige penge.

- `bots/strategies.py`: reglerne. `bots/config.py`: gebyrer, spread og rammer.
- `bots/engine.py`: papirhandlen. `bots/run.py`: kørslen. `bots/report.py`: ranglister og krav til en vinder.
- `data/saldo.csv` og `data/handler.csv`: afsluttede dage. Der tilføjes kun, intet ændres bagefter.
- `analyser/ÅÅÅÅ-MM-DD.md`: ugentlige analyser, vises på siden.
- `site/`: hjemmesiden.

Disse særskilte forsøg tæller ikke med i ranglisten. Reglerne blev låst 22. og 23. december 2026, og søgekoden ligger på grenen `spor3-test`.

- `bots/nasdaq.py`: følger store bevægelser i Nasdaq-100 samme dag, med tre grader af gearing.
- `bots/short.py`: spiller på fald i aktier, som åbner mindst 50 % oppe.
- `bots/revolutx.py`: to strategier på Revolut X, faste bud lidt under og over markedet og køb af andres glemte salgsbud, som findes i fire udgaver. Kører for sig selv én gang om dagen (`revolutx.yml`), fordi den henter alle handler fra dagen før. Kræver `numba` og `pandas`.
- `bots/revolutx_live.py`: prøver glemte bud live på de rigtige bud døgnet rundt i to uger (`revolutx_live.yml`). De vilde konti ser på alle par og må også købe de mønter, der har svinget mest det seneste døgn. Hver kørsel varer godt fem timer og starter selv den næste. Imens starter den også `bots.yml` og `revolutx.yml`, fordi GitHub springer de fleste planlagte kørsler over.
- `bots/meldinger.py`: spiller på fald på Kraken og OKX, en time efter at Binance fjerner en mønt, eller Upbit sætter den på. Løber til sommeren 2027. Når Revolut X-forsøget er slut, er det `ur.yml`, der starter `bots.yml` hver halve time.

GitHub Actions kører `python -m bots.run` op til hvert 15. minut, men GitHub springer ofte kørsler over. Aktiedata kræver secrets `ALPACA_KEY_ID` og `ALPACA_SECRET_KEY`.
En dag regnes altid forfra ud fra de samme kurser, så en forsinket kørsel ændrer ikke resultatet.

Ret ikke i en strategi, der kører. Tilføj en ny med nyt id, ellers blandes gamle og nye regler.

Test: `python -m pytest tests`. Historisk test: `python -m bots.backtest MAPPE` med Binances månedsfiler (5m klines).
Varianttest med udvælgelse på en ældre periode og kontrol på en nyere: `python -m bots.sweep krypto GAMMEL_MAPPE NY_MAPPE` eller `python -m bots.sweep aktier`.
