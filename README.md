# EuroLeague Fantasy team builder

Picks the 10 players + 1 coach that maximise expected EuroLeague Fantasy Challenge points for the next
round, within the credit budget and the game rules.

## Weekly routine

```powershell
pip install -r requirements.txt     # once
python run.py update                # pull latest boxscores (after each round)
python run.py injuries              # today's BasketNews injury report (+ your manual overrides)
python run.py credits               # download this round's player prices (needs token, below)
python run.py myteam                # how your current 11 project + best lineup/captain
python run.py build --my-team data/my_team.csv   # best <=4 trades from your current team
```

**Your team** lives in `data/my_team.csv` (name, team code, pos, credits, plus a `BANK` row). Update it
after each round's trades. With `--my-team` the budget = today's price of your players + bank.

**Injuries**: BasketNews' daily table is pulled on every run. Status -> chance of playing: Out 0,
Doubtful 0.2, Questionable/Game-time 0.5, Uncertain at most 0.5, Expected/Ready at least 0.85/0.9.
Add your own info to `data/injuries_manual.csv` (it overrides BasketNews). Minutes of absent players
are passed to teammates (50% of the freed minutes, by position similarity and role) - backtested:
knowing absences cuts the average error from 5.5 to 4.8 points, and redistribution improves the top picks.

Useful options for `build`:

| option | meaning |
|---|---|
| `--budget 103.4` | your total buying power (bank + value of current roster) |
| `--current "Name1,Name2,..."` | your current 11 -> enforces the 4-trade limit (lifted after R6/13/18/23/28/34) |
| `--lock "Vezenkov"` / `--exclude "Name"` | force / forbid players (substring match) |
| `--credits prices.csv` | use a hand-made price list instead of the API |

Other commands: `python run.py project` (all projections, no prices needed), `python run.py backtest [--tune]`.

## Getting your token (player prices)

Player prices (`quotation`) come from the game's backend `fantaking-api.dunkest.com`, which needs your login.

1. Log in at https://euroleaguefantasy.euroleaguebasketball.net in Chrome/Edge.
2. Press F12 -> **Network** tab -> type `fantaking-api` in the filter -> reload the page.
3. Click any request -> **Headers** -> copy the value of `Authorization` (the part after `Bearer `).
4. Copy `.env.example` to `.env` and paste it: `FANTASY_TOKEN=eyJ...`

The token is a session credential: keep `.env` private (it is git-ignored). When it expires you get a 401 -
repeat the steps.

**No token?** Make a CSV with columns `name,team,pos,credits` (`pos` = G/F/C/HC, `team` = club name or code)
and run `python run.py build --credits prices.csv`.

## Scoring rules used

* Player = PIR (pts + reb + ast + stl + blk + fouls drawn - missed FG - missed FT - tov - blocks against - fouls)
  **+10% if his team wins**.
* Coach: win by 1-10 / 11-20 / 21+ = +10 / +20 / +25; lose by 1-10 / 11-20 / 21+ = -5 / -10 / -20 (OT = 1-10).
* Starting five, sixth man and coach count 100%, bench 50%, captain (from the starting five) x2.
* Roster 4G / 4F / 2C + coach, 100 credits, max 6 per club, starting five formations 2-2-1, 1-2-2, 2-1-2, 1-3-1, 3-1-1.

Source: https://fantaking.gitbook.io/euroleague-fantasy-challenge-rules

## How the prediction works (`eft/model.py`)

```
E[pts] = p_play x minutes x PIR/min x opponent factor x home factor x (1 + 0.10 x P(win))
```

| component | how |
|---|---|
| **form** - PIR per minute | recency-weighted (half-life ~4 games), shrunk toward last season's rate so 2-3 hot games don't dominate. Last season counts half as much for players who changed club or whose minutes changed by >35% (new role) |
| **role** - minutes | recency-weighted minutes (half-life ~3 games) blended with last season's MPG |
| **opponent weakness** | PIR the opponent concedes per game vs league average, and to the player's position (G/F/C) |
| **home/away** | league-wide home vs away PIR split |
| **P(win)** | team ratings from a ridge regression on this season's margins + home-court advantage |
| **availability** | probability drops after consecutive missed games; injured flag from the game -> 0 |
| **coach** | the same margin distribution integrated over the coach scoring buckets |

The optimizer (`eft/optimizer.py`) is an integer program that chooses the roster *and* the lineup
(formation, sixth man, captain) together, so it values the captain slot and the 50% bench correctly.

`python run.py backtest` replays past rounds using only data available before each one and compares the
model against simple averages. Use it after changing the model.

## Layout

```
run.py              CLI
eft/config.py       rules, ids, paths
eft/data.py         schedule + boxscores via euroleague-api, cached in data/cache
eft/fantasy_api.py  fantasy backend: config (public), player prices + your teams (token)
eft/matching.py     fantasy players/teams <-> EuroLeague player ids/team codes
eft/model.py        projections
eft/optimizer.py    team selection (PuLP / CBC)
eft/backtest.py     walk-forward evaluation and parameter tuning
```
