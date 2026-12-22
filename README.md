# NordicTrades

Ca. 90 daytrading-bots (godt 30 strategier × 3 varianter) handler på papir med faste regler. Ingen AI, ingen rigtige penge.

- `bots/strategies.py`: reglerne. `bots/config.py`: gebyrer, spread og rammer.
- `bots/engine.py`: papirhandlen. `bots/run.py`: kørslen. `bots/report.py`: ranglister og krav til en vinder.
- `data/saldo.csv` og `data/handler.csv`: afsluttede dage. Der tilføjes kun, intet ændres bagefter.
- `analyser/ÅÅÅÅ-MM-DD.md`: ugentlige analyser, vises på siden.
- `site/`: hjemmesiden.

GitHub Actions kører `python -m bots.run` ca. hvert 15. minut. Aktiedata kræver secrets `ALPACA_KEY_ID` og `ALPACA_SECRET_KEY`.
En dag regnes altid forfra ud fra de samme kurser, så en forsinket kørsel ændrer ikke resultatet.

Ret ikke i en strategi, der kører. Tilføj en ny med nyt id, ellers blandes gamle og nye regler.

Test: `python -m pytest tests`. Historisk test: `python -m bots.backtest MAPPE` med Binances månedsfiler (5m klines).
Varianttest med udvælgelse på en ældre periode og kontrol på en nyere: `python -m bots.sweep krypto GAMMEL_MAPPE NY_MAPPE` eller `python -m bots.sweep aktier`.
