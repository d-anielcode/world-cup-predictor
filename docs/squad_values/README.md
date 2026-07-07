README:
Squad total market values (EUR millions) at tournament time.
- wc2018.csv: Goal.com (Transfermarkt, June 2018) for 25 teams; Planet Football
  (GBP, converted at 1.14) for the 5 cheapest. Tunisia and Australia unavailable
  from period sources — deliberately OMITTED (missing teams keep the Elo-only prior).
- wc2022.csv: Planet Football (Transfermarkt, Nov 2022), all 32.
- wc2026.csv: Planet Football (Transfermarkt, June 2026), all 48.
Values feed the optional squad-value prior blend (touchline/data/squad_values.py).
For live use, copy the current tournament's file to cache/squad_values.csv.
