#!/usr/bin/env python3
"""The live inputs that are not in the stats files: who is hurt (ESPN's NFL and NBA injury lists), who starts at
quarterback (ESPN's NFL depth charts), the game-time forecast at outdoor NFL stadiums (the National Weather
Service), and the Premier League's scoreboard (ESPN: kickoff times, results and shots on target for this season's
matches, which the stats files carry weeks late). Writes live.json for build.py, nba_build.py and epl_build.py.

    python3 live.py

The NBA point spread is read from ESPN's scoreboard (nbaLine) and counts in the NBA pick (nba_blend.py); no page shows
it. Nothing else from a sportsbook is read: the NFL and Premier League pages use no line, price or odds.

A source that fails does not stop the refresh. The last good copy is used while it is fresh enough (AN_LIVE_PREV, else
the live.json already there): an injury list for 36 hours, a forecast for 24, the depth charts for 7 days. The pages
say when the injury list was read and warn when that is over six hours before the build; live.json itself keeps when
each forecast was read (wxAt).

Why the depth charts: nflverse's schedule file names each team's quarterback for the coming games, but that listing
goes stale (it kept Drew Lock as Seattle's starter for weeks after Sam Darnold had the job back, in 2026; Marcus
Mariota over Jayden Daniels for most of 2024). ESPN's depth chart is kept by hand and names the starter when he is
healthy; an injured starter stays first on it, and the injury list says whether he sits.
"""
import datetime as dt, json, math, os, re, sys, time
import urllib.error, urllib.request

import nfl_data as nd

LIVE = os.environ.get("AN_LIVE") or os.path.join(nd.HERE, "live.json")
PREV = os.environ.get("AN_LIVE_PREV") or LIVE
AGENT = "MatchupEdge (github.com/hasannavan241/matchupedge)"   # the weather service asks callers to say who they are
ESPN_INJURIES = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
ESPN_NBA_INJURIES = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ESPN_TEAMS = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams?limit=40"
ESPN_DEPTH = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/seasons/{season}/teams/{team}/depthcharts"
NWS = "https://api.weather.gov"
ESPN_EPL = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard?dates={d}"
ESPN_NBA = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d}"
KEEP_LINE_HOURS = 6     # a line read earlier stands in this long when ESPN can't be read
EPL_AHEAD_DAYS = 16     # match dates fetched ahead of today
EPL_REFRESH_DAYS = 2    # a past date whose matches are all final is fetched again only this many days after it
KEEP_INJ_HOURS, KEEP_WX_HOURS, KEEP_QB_HOURS = 36, 24, 7 * 24
STAMP_DAYS = 14   # a player who drops off ESPN's injury list is remembered this long (see stamp)
MIN_DEPTH_TEAMS = 24   # fewer teams' depth charts than this is a broken answer; the last good copy is kept instead
MIN_LISTED = 20   # fewer rows than this in season is a broken answer, not a healthy league
MIN_NBA_LISTED = 5   # the NBA's list is shorter (15-man rosters), but never this short from October to June
# outdoor stadiums by home team (latitude, longitude); domes and retractable roofs are left out
STAD = {"BAL": (39.278, -76.623), "BUF": (42.774, -78.787), "CAR": (35.226, -80.853), "CHI": (41.862, -87.617),
        "CIN": (39.095, -84.516), "CLE": (41.506, -81.700), "DEN": (39.744, -105.020), "GB": (44.501, -88.062),
        "JAX": (30.324, -81.637), "KC": (39.049, -94.484), "MIA": (25.958, -80.239), "NE": (42.091, -71.264),
        "NYG": (40.814, -74.074), "NYJ": (40.814, -74.074), "PHI": (39.901, -75.168), "PIT": (40.447, -80.016),
        "SEA": (47.595, -122.332), "SF": (37.403, -121.970), "TB": (27.976, -82.503), "TEN": (36.166, -86.771),
        "WAS": (38.908, -76.864)}


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def when(s):
    return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))


def get_json(url, accept="application/json", tries=3, timeout=40):
    """GET a JSON document, trying again after a short wait when the server stumbles."""
    last = None
    for n in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": accept})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = f"{e.code} from {url.split('?')[0]}"
            if e.code in (400, 401, 403, 404):   # asking again won't change the answer
                break
        except Exception as e:   # timeouts, resets, a body that isn't JSON
            last = f"{e.__class__.__name__} from {url.split('?')[0]}"
        if n < tries - 1:
            time.sleep(2 + 3 * n)
    raise RuntimeError(last or "no answer")


def injuries(url=ESPN_INJURIES):
    """ESPN's injury list (the NFL's, or the NBA's from the same kind of page) as rows of [ESPN athlete id, name, team,
    status, detail, when the entry was posted, expected return date]. The detail is the injury itself (knee sprain,
    left), or "Rest": ESPN's written notes about a player are not copied. The NFL list holds each team's 25 newest
    entries, and many are players ESPN now calls active: those rows are kept, because they say a player is off the
    report."""
    j = get_json(url)
    rows = []
    for t in j.get("injuries") or []:
        for i in t.get("injuries") or []:
            a = i.get("athlete") or {}
            links = a.get("links") or []
            m = re.search(r"/id/(\d+)", str(links[0].get("href") if links and isinstance(links[0], dict) else ""))
            d = i.get("details") or {}
            parts = []
            for x in (d.get("type"), d.get("detail"), d.get("side")):   # "Knee", "Sprain", "Left"; ESPN fills gaps with "Not Specified"
                if x and str(x) != "Not Specified" and str(x) not in parts:
                    parts.append(str(x))
            detail = " ".join(parts)
            rows.append([m.group(1) if m else "", str(a.get("displayName") or ""), str((a.get("team") or {}).get("abbreviation") or t.get("displayName") or ""),
                         str(i.get("status") or ""), detail[:60], str(i.get("date") or "")[:25], str(d.get("returnDate") or "")[:25]])
    return rows


def depth_qbs(season):
    """ESPN's depth-chart order at quarterback for every team: {ESPN team abbreviation: [ESPN athlete ids, the starter
    first]}. A team whose chart can't be read is left out; the caller decides whether enough came back."""
    j = get_json(ESPN_TEAMS, tries=2, timeout=30)
    teams = []
    for s in j.get("sports") or []:
        for lg in s.get("leagues") or []:
            for t in lg.get("teams") or []:
                t = t.get("team") or {}
                if t.get("id") and t.get("abbreviation"):
                    teams.append((str(t["id"]), str(t["abbreviation"])))
    out, failed = {}, []
    for tid, abbr in teams:
        try:
            d = get_json(ESPN_DEPTH.format(season=season, team=tid), tries=2, timeout=30)
            ids = []
            for grp in d.get("items") or []:
                qb = (grp.get("positions") or {}).get("qb")
                if not qb:
                    continue
                for a in sorted(qb.get("athletes") or [], key=lambda a: int(a.get("rank") or 99)):
                    m = re.search(r"/athletes/(\d+)", str((a.get("athlete") or {}).get("$ref") or ""))
                    if m and m.group(1) not in ids:
                        ids.append(m.group(1))
            if ids:
                out[abbr] = ids
            else:
                failed.append(abbr)
        except Exception as e:
            failed.append(f"{abbr} ({e.__class__.__name__})")
    return out, failed


def espn_epl(old, now, fixture_dates=()):
    """ESPN's Premier League scoreboard, one list of rows a match date: {date: [[event id, kickoff (ISO), home, away,
    state (pre/in/post), home goals, away goals, home shots on target, away, home shots, away, venue, home abbreviation,
    away abbreviation]]}, for this season's match dates up to EPL_AHEAD_DAYS from today. A date whose matches were all
    final in the last copy, and that is more than EPL_REFRESH_DAYS old, is kept from that copy rather than fetched
    again (so a run fetches a few dates, not a season's). The match dates come from ESPN's own calendar in the first
    answer, with openfootball's fixture dates added. Returns (rows by date, dates fetched, errors)."""
    today = now.date()
    season_start = dt.date(today.year if today.month >= 8 else today.year - 1, 7, 15)
    kept = {k: v for k, v in ((old or {}).get("epl") or {}).items() if str(k) >= str(season_start)}
    first = get_json(ESPN_EPL.format(d=today.strftime("%Y%m%d")), tries=2, timeout=30)
    dates = set()
    for lg in first.get("leagues") or []:
        for c in lg.get("calendar") or []:
            # an entry is the day as a string ("2026-12-03T08:00Z": midnight US Pacific on the day the scoreboard files
            # the matches under), so the day is its first ten characters. Reading it as a full time failed on every
            # entry, which left openfootball's dates alone: matches moved for television (Thursdays, Sundays, Mondays)
            # were never fetched.
            c = (c.get("startDate") or c.get("value") or "") if isinstance(c, dict) else c
            try:
                dates.add(dt.date.fromisoformat(str(c)[:10]))
            except Exception:
                pass
    for d in fixture_dates:
        try:
            dates.add(dt.date.fromisoformat(str(d)[:10]))
        except Exception:
            pass
    dates = sorted(d for d in dates if season_start <= d <= today + dt.timedelta(days=EPL_AHEAD_DAYS))

    def rows_of(j):
        out = []
        for e in j.get("events") or []:
            try:
                c = (e.get("competitions") or [{}])[0]
                side = lambda s: next((x for x in c.get("competitors") or [] if x.get("homeAway") == s), {})
                h, a = side("home"), side("away")
                st = ((e.get("status") or {}).get("type") or {})
                state = str(st.get("state") or ("post" if st.get("completed") else "pre"))
                stat = lambda t, k: next((float(x.get("displayValue")) for x in t.get("statistics") or [] if x.get("name") == k and str(x.get("displayValue", "")).replace(".", "").isdigit()), None)
                num = lambda v: int(v) if str(v).lstrip("-").isdigit() else None
                tn = lambda t: str((t.get("team") or {}).get("displayName") or (t.get("team") or {}).get("name") or "")
                ab = lambda t: str((t.get("team") or {}).get("abbreviation") or "")
                done = bool(st.get("completed"))
                out.append([str(e.get("id")), str(e.get("date") or "")[:20], tn(h), tn(a), state, num(h.get("score")) if done else None,
                            num(a.get("score")) if done else None, stat(h, "shotsOnTarget"), stat(a, "shotsOnTarget"), stat(h, "totalShots"), stat(a, "totalShots"),
                            str(((c.get("venue") or {}).get("fullName")) or "")[:60], ab(h), ab(a)])
            except Exception:
                continue
        return out
    out, fetched, errors = {}, [], []
    for d in dates:
        k = d.isoformat()
        was = kept.get(k)
        if was is not None and all(r[4] == "post" for r in was) and (today - d).days > EPL_REFRESH_DAYS:
            out[k] = was
            continue
        try:
            j = first if d == today else get_json(ESPN_EPL.format(d=d.strftime("%Y%m%d")), tries=2, timeout=30)
            out[k] = rows_of(j)
            fetched.append(k)
        except Exception as e:
            errors.append(f"epl {k}: {e}")
            if was is not None:
                out[k] = was
    return out, fetched, errors


def parse_nba_lines(j):
    """{game id: line} from one ESPN scoreboard answer, for games not started: positive when the home team is favored.
    ESPN's `spread` is the home team's number (-6.5: home favored by 6.5) and `details` names the favorite ("BOS
    -6.5"). A game where the two disagree is left out."""
    out = {}
    for e in j.get("events") or []:
        try:
            c = (e.get("competitions") or [{}])[0]
            if str(((e.get("status") or {}).get("type") or {}).get("state")) != "pre":
                continue
            home = next(x for x in c["competitors"] if x.get("homeAway") == "home")["team"]["abbreviation"].upper()
            away = next(x for x in c["competitors"] if x.get("homeAway") == "away")["team"]["abbreviation"].upper()
            o = next(x for x in c.get("odds") or [] if x and x.get("spread") is not None)
            line, det = -float(o["spread"]), str(o.get("details") or "").upper().split()
            if det and det[0] in ("EVEN", "PK", "PICK"):
                ok = line == 0
            else:
                ok = len(det) == 2 and abs(abs(float(det[1])) - abs(line)) < 0.01 and det[0] == (home if line > 0 else away)
            if ok and abs(line) <= 30:
                out[str(e["id"])] = line + 0.0
        except (StopIteration, KeyError, TypeError, ValueError, IndexError, AttributeError):
            continue
    return out


def nba_lines(old, now):
    """The point spread for the NBA games the page shows (the next two days with games): {game id: [line, when read]}.
    Returns (lines, errors)."""
    import pandas as pd
    import nba_build as nbb
    import nba_data as nb
    up, _ = nbb.plan(nb.schedule([nb.current_season(now.date())]), pd.Timestamp(now))
    ids = {str(g) for g in up.game_id}
    out = {k: v for k, v in ((old or {}).get("nbaLine") or {}).items() if k in ids and fresh(v[1], KEEP_LINE_HOURS, now)}
    errors = []
    for d in sorted(set(up.tip.dt.tz_convert("America/New_York").dt.strftime("%Y%m%d"))):   # ESPN files games by US Eastern day
        try:
            got = parse_nba_lines(get_json(ESPN_NBA.format(d=d), tries=2, timeout=30))
            out.update({k: [v, iso(now)] for k, v in got.items() if k in ids})
        except Exception as e:
            errors.append(f"nba lines {d}: {e}")
    return out, errors


def listed(rows):
    """The rows that are injury listings: everything but the players ESPN calls active."""
    return [r for r in rows if str(r[3]).strip().lower() not in ("active", "probable", "")]


def stamp(rows, prev_rows, prev_mem, now):
    """Adds to each injury row what the site saw before it: the row becomes [..., was, since]. `was` is the status the
    player had before his current one ("" when he was on no list, None when the site can't tell) and `since` is when
    the site first saw the current one (that refresh's time).

    ESPN's own time on an entry is when the entry was written, and on an NFL game day ESPN writes a new entry for every
    player on the inactive list, those ruled out on Friday too. Comparing with the last refresh is how gainers.py tells
    a player ruled out at the last minute from one ruled out days before. ESPN's NFL list holds only each team's 25
    newest entries, so a player can drop off it and come back: those who dropped off are remembered for STAMP_DAYS.
    Returns (rows, memory), memory = {ESPN athlete id: [status, was, since, last seen]} for the players off the list."""
    t = iso(now)
    started = bool(prev_mem) or any(len(r) >= 9 for r in prev_rows or [])
    known = {str(k): list(v)[:4] for k, v in (prev_mem or {}).items() if k and len(v) >= 4}
    for r in prev_rows or []:
        if r and str(r[0]):
            # rows from before this was added carry no history: only ESPN's time, and nothing on what came before
            known[str(r[0])] = [r[3], r[7], r[8], t] if len(r) >= 9 else [r[3], None, (r[5] if len(r) > 5 else None) or None, t]
    out, here = [], set()
    for r in rows:
        r = (list(r) + [None] * 7)[:7]
        k = str(r[0] or "")
        here.add(k)
        if k and k in known:
            st, was, since = known[k][:3]
            same = str(st or "").strip().lower() == str(r[3] or "").strip().lower()
            r += [was, since] if same else [st, t]
        elif k and started:
            r += ["", t]   # on no list before
        else:
            r += [None, r[5] or None]
        out.append(r)
    keep = now - dt.timedelta(days=STAMP_DAYS)
    mem = {}
    for k, v in known.items():
        if k in here:
            continue
        try:
            if when(v[3]) >= keep:
                mem[k] = v
        except (TypeError, ValueError):
            pass
    return out, mem


def forecast(lat, lon, ko):
    """[strongest wind mph, average temperature F, highest chance of rain %, a few words] from half an hour before kickoff
    to three hours after it; None while the hourly forecast doesn't reach that far (about six days out)."""
    pt = get_json(f"{NWS}/points/{lat},{lon}", accept="application/geo+json")
    fc = get_json(pt["properties"]["forecastHourly"], accept="application/geo+json")
    t0 = ko.timestamp()
    per = [p for p in fc["properties"]["periods"] if t0 - 1800 <= when(p["startTime"]).timestamp() < t0 + 3 * 3600]
    if not per:
        return None
    wind = max(max([int(x) for x in re.findall(r"\d+", str(p.get("windSpeed")))] or [0]) for p in per)
    temp = int(math.floor(sum(float(p["temperature"]) for p in per) / len(per) + 0.5))
    pop = max(((p.get("probabilityOfPrecipitation") or {}).get("value") or 0) for p in per)
    return [wind, temp, int(pop), str(per[0].get("shortForecast") or "")]


def outdoor_games(plan):
    """This week's games played outdoors at the home team's own stadium: the ones a local forecast applies to."""
    return [g for g in plan if g["roof"] in ("outdoors", "open") and not g["neutral"] and g["home"] in STAD]


def fresh(ts, hours, now):
    try:
        return ts is not None and (now - when(ts)).total_seconds() <= hours * 3600
    except Exception:
        return False


def main(plan=None, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    if plan is None:
        import build
        plan = build.plan_week(nd.games())[2]
    old = {}
    if os.path.exists(PREV):
        try:
            old = json.load(open(PREV))
        except Exception:
            old = {}
    old_inj_at = old.get("injAt") or old.get("ts")
    out = {"ts": iso(now), "nflInj": [], "injAt": None, "nbaInj": [], "nbaInjAt": None, "nflQb": {}, "nflQbAt": None, "wx": {}, "wxAt": {},
           "epl": {}, "eplAt": None, "errors": [], "nflInjMem": {}, "nbaInjMem": {}, "nbaLine": {}}

    try:
        rows = injuries()
        if len(listed(rows)) < MIN_LISTED and plan:
            raise RuntimeError(f"only {len(listed(rows))} players listed")
        out["nflInj"], out["nflInjMem"] = stamp(rows, old.get("nflInj"), old.get("nflInjMem"), now)
        out["injAt"] = iso(now)
    except Exception as e:
        out["errors"].append(f"injuries: {e}")
        if old.get("nflInj") and fresh(old_inj_at, KEEP_INJ_HOURS, now):
            out["nflInj"], out["injAt"], out["nflInjMem"] = old["nflInj"], old_inj_at, old.get("nflInjMem") or {}
            out["errors"].append(f"injuries kept from {old_inj_at}")

    try:
        rows = injuries(ESPN_NBA_INJURIES)
        in_season = now.month >= 10 or now.month <= 6
        if len(listed(rows)) < MIN_NBA_LISTED and in_season:
            raise RuntimeError(f"only {len(listed(rows))} players listed")
        out["nbaInj"], out["nbaInjMem"] = stamp(rows, old.get("nbaInj"), old.get("nbaInjMem"), now)
        out["nbaInjAt"] = iso(now)
    except Exception as e:
        out["errors"].append(f"nba injuries: {e}")
        if old.get("nbaInj") and fresh(old.get("nbaInjAt"), KEEP_INJ_HOURS, now):
            out["nbaInj"], out["nbaInjAt"], out["nbaInjMem"] = old["nbaInj"], old["nbaInjAt"], old.get("nbaInjMem") or {}
            out["errors"].append(f"nba injuries kept from {old['nbaInjAt']}")

    try:
        out["nbaLine"], errs = nba_lines(old, now)
        out["errors"].extend(errs)
    except Exception as e:   # the NBA picks then go on our own margin
        out["errors"].append(f"nba lines: {e}")

    season = int(plan[0]["id"][:4]) if plan else nd.current_season()
    try:
        qbs, failed = depth_qbs(season)
        if len(qbs) < MIN_DEPTH_TEAMS:
            raise RuntimeError(f"only {len(qbs)} teams' depth charts came back" + (": " + ", ".join(failed[:6]) if failed else ""))
        out["nflQb"], out["nflQbAt"] = qbs, iso(now)
        if failed:
            out["errors"].append("depth charts not read for " + ", ".join(failed))
    except Exception as e:
        out["errors"].append(f"depth charts: {e}")
        if old.get("nflQb") and fresh(old.get("nflQbAt"), KEEP_QB_HOURS, now):
            out["nflQb"], out["nflQbAt"] = old["nflQb"], old["nflQbAt"]
            out["errors"].append(f"depth charts kept from {old['nflQbAt']}")

    old_wx, old_at = old.get("wx") or {}, old.get("wxAt") or {}
    failed_in_a_row = 0
    for g in outdoor_games(plan):
        gid = g["id"]
        try:
            if failed_in_a_row >= 2:   # the service is down: don't wait on it for every stadium
                raise RuntimeError("skipped after two failures in a row")
            w = forecast(*STAD[g["home"]], when(g["ko"]))
            failed_in_a_row = 0
            if w:
                out["wx"][gid], out["wxAt"][gid] = w, iso(now)
        except Exception as e:
            failed_in_a_row += 1
            out["errors"].append(f"forecast {gid}: {e}")
            at = old_at.get(gid) or old.get("ts")
            if gid in old_wx and fresh(at, KEEP_WX_HOURS, now):
                out["wx"][gid], out["wxAt"][gid] = old_wx[gid], at

    # the Premier League: this season's match dates on ESPN's scoreboard (kickoffs, results, shots on target)
    try:
        fixture_dates = []
        try:
            import epl_data as ed
            F = ed.fixtures(ed.current_season(now.date()))
            fixture_dates = [str(d.date()) for d in F.date] if len(F) else []
        except Exception:
            pass
        rows, fetched, errs = espn_epl(old, now, fixture_dates)
        if not rows:
            raise RuntimeError("no match dates came back")
        out["epl"], out["eplAt"] = rows, iso(now)
        out["eplFetched"] = len(fetched)
        out["errors"].extend(errs[:6])
    except Exception as e:
        out["errors"].append(f"epl scoreboard: {e}")
        if old.get("epl"):   # the last copy, however old: a build without it has no kickoff times for this season
            out["epl"], out["eplAt"] = old["epl"], old.get("eplAt")
            out["errors"].append(f"epl scoreboard kept from {old.get('eplAt')}")

    os.makedirs(os.path.dirname(LIVE) or ".", exist_ok=True)
    c = lambda v: json.dumps(v, separators=(",", ":"))
    with open(LIVE, "w") as f:   # one player a line, so a copy kept in the repository changes only where the list did
        f.write("{" + ",\n".join(f"{c(k)}:{c(out[k])}" for k in ("ts", "injAt", "nbaInjAt", "nflQbAt", "eplAt", "errors", "wx", "wxAt", "nflQb", "nbaLine"))
                + "".join(f",\n{c(k)}:[\n" + ",\n".join(c(r) for r in out[k]) + "\n]" for k in ("nflInj", "nbaInj"))
                + "".join(f",\n{c(k)}:{{\n" + ",\n".join(f"{c(i)}:{c(v)}" for i, v in sorted(out[k].items())) + "\n}" for k in ("nflInjMem", "nbaInjMem"))
                + ",\n\"epl\":{" + ",\n".join(f"{c(k)}:{c(v)}" for k, v in sorted(out["epl"].items())) + "}}\n")
    kept = sum(1 for e in out["errors"] if "kept" in e)
    print(f"live: {len(listed(out['nflInj']))} NFL injury listings (read {out['injAt'] or 'never'}), {len(listed(out['nbaInj']))} NBA "
          f"(read {out['nbaInjAt'] or 'never'}), depth charts for {len(out['nflQb'])} teams (read {out['nflQbAt'] or 'never'}), "
          f"forecasts for {len(out['wx'])} of {len(outdoor_games(plan))} outdoor games, EPL scoreboard for {len(out['epl'])} dates "
          f"({out.get('eplFetched', 0)} fetched; read {out['eplAt'] or 'never'}), {len(out['errors']) - kept} failed")
    for e in out["errors"][:12]:
        print("  ", e)
    return out


if __name__ == "__main__":
    main()
