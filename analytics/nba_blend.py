#!/usr/bin/env python3
"""The betting line inside the NBA pick (since 2026-12-24, at the owner's request; the NFL and EPL pages don't use one).

A pick's margin is W x the line + (1 - W) x our own margin, when ESPN's scoreboard has a line for the game (live.py,
`nbaLine`), and our own margin alone when it has none. The page says the line is counted and never shows it.

    python3 nba_blend.py test     measures it on past seasons and writes nba_blend.json (by hand: downloads about 30 MB a season)

W is set by hand. On 2021-22 to 2025-26 every weight from 0.7 to 1 does the same within noise, and all of them beat our
own margin; 0.75 keeps some of our own number in it. It helps pick winners and projects scores a little closer. It
does not beat the spread: nothing tested here does.
"""
import json, os, sys

import nfl_data as nd

W = 0.75
OUT = os.path.join(nd.HERE, "nba_blend.json")
PBP = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_pbp/play_by_play_{y}.parquet"
MAX_LINE = 30.0   # a line beyond this is a broken answer


def load():
    try:
        b = json.load(open(OUT))
        return b if 0 <= float(b["w"]) <= 1 and 8 < float(b["sd"]) < 16 else None
    except Exception:
        return None


def line_of(rows, gid):
    """The line for a game, positive when the home team is favored; None when there is none."""
    try:
        v = float(rows[str(gid)][0])
        return v if abs(v) <= MAX_LINE else None
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def adjustment(own, line, w=W):
    """Points the line moves our own margin by."""
    return 0.0 if line is None else w * (line - own)


def test(seasons=range(2022, 2027)):
    import subprocess, tempfile
    import numpy as np, pandas as pd
    import nba_model as nm
    fr = []
    with tempfile.TemporaryDirectory() as tmp:
        for y in seasons:
            f = os.path.join(tmp, f"{y}.parquet")
            subprocess.run(["curl", "-sfL", "--retry", "3", "-o", f, PBP.format(y=y)], check=True)
            p = pd.read_parquet(f, columns=["game_id", "home_team_spread", "game_spread_available"]).groupby("game_id").first().reset_index()
            fr.append(p[p.game_spread_available == True])   # noqa: E712 (home_team_spread: positive, home favored)
    _, _, G, _ = nm.history()
    T = nm.honest(nm.walk_forward(G), nm.TEST_FROM + 1).merge(pd.concat(fr), on="game_id")
    y = (T.m > 0).astype(float)

    def score(z, mask):
        """Chances on a width fitted on the seasons before each one."""
        ll = n = 0.0
        for s in sorted(T.season.unique())[1:]:
            tr, te = T.season < s, T.season == s
            q = np.clip(nm.phi(z[te] / nm.fit_sd(z[tr], T.m[tr])), 1e-6, 1 - 1e-6)
            ll -= float((y[te] * np.log(q) + (1 - y[te]) * np.log(1 - q)).sum())
            n += int(te.sum())
        return {"win_pct": round(100 * float((np.sign(z) == np.sign(T.m))[mask].mean()), 1), "mae": round(float((z - T.m).abs()[mask].mean()), 2), "logloss": round(ll / n, 4)}
    z = W * T.home_team_spread + (1 - W) * T.pred
    every = T.season > 0
    out = {"w": W, "sd": nm.fit_sd(z, T.m), "first": int(T.season.min()), "last": int(T.season.max()), "games": len(T),
           "own": score(T.pred, every), "blend": score(z, every), "line": score(T.home_team_spread, every)}
    json.dump(out, open(OUT, "w"), indent=1)
    return out


if __name__ == "__main__":
    os.chdir(nd.HERE)
    print(json.dumps(test()) if sys.argv[1:] == ["test"] else __doc__)
