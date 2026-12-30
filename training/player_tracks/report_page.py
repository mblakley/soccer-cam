"""Build the findings report page from the scorecard and the game's stats tables.

usage: uv run python -m training.player_tracks.report_page CONFIG.json OUT_DIR

CONFIG names the scorecard, the stats folder, an optional notes file (findings and experiments log, written
after reading the results) and optional evidence images. Every number on the page comes from those files.
The page is written to OUT_DIR/index.html with images copied beside it.
"""

import csv
import html
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

CSS = """
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0d0e18);--ink:light-dark(#14110f,#e9e7f2);--sub:light-dark(#5b5f6b,#a3a6b8);
--acc:light-dark(#1d2bd8,#8f98ff);--line:light-dark(#e3e5ea,#24263a);--ok:light-dark(#0b7a43,#5fd39a);--bad:light-dark(#b3261e,#ff8a80);--band:light-dark(#f3f4fb,#14162a)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
h1,h2,h3{font-family:Spectral,Georgia,serif;font-weight:500;line-height:1.1;margin:0 0 .4em}
h1{font-size:clamp(30px,5vw,48px)}h2{font-size:28px;margin-top:1.6em}h3{font-size:20px}
main{max-width:1240px;margin:0 auto;padding:24px 16px 80px}
.lede{font-size:18px;max-width:70ch;color:var(--sub)}
.hero{background:light-dark(#1d2bd8,#232c8f);color:#fff;padding:28px 16px}.hero main{padding:0}.hero .lede{color:#e6e8ff}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:16px;margin:20px 0 0}
.fig b{display:block;font:500 34px/1.1 Spectral,Georgia,serif}.fig span{font-size:14px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{font-weight:600;color:var(--sub)}
.pass{color:var(--ok);font-weight:600}.fail{color:var(--bad);font-weight:600}.open{color:var(--sub)}
.bar{height:10px;background:var(--band);border-radius:5px;overflow:hidden}.bar i{display:block;height:100%;background:var(--acc)}
ul.find li{margin:.35em 0}.note{font-size:13px;color:var(--sub)}
.gal{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}.gal img{width:100%;border:1px solid var(--line)}
nav.scroll{display:flex;gap:14px;white-space:nowrap;padding:10px 0;border-bottom:1px solid var(--line);font-size:14px}
nav a{color:var(--acc);text-decoration:none}
details{margin:.4em 0}summary{cursor:pointer}
@media(max-width:600px){table{font-size:13px}.stack thead{display:none}.stack tr{display:grid;padding-block:10px}
.stack td{display:flow-root;border:0;padding:3px 0;padding-inline-start:8em}.stack td::before{content:attr(data-l);float:inline-start;width:7.5em;margin-inline-start:-8em;color:var(--sub)}}
"""

STACK_JS = """new MutationObserver(()=>{for(const c of document.querySelectorAll('.stack td:not([data-l])')){let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}).observe(document,{childList:true,subtree:true})"""


def e(v):
    return html.escape("" if v is None else str(v))


def rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(v):
    if isinstance(v, dict):
        return "; ".join(f"{k}: {fmt(x)}" for k, x in v.items())
    if isinstance(v, list):
        return ", ".join(fmt(x) for x in v)
    if isinstance(v, float):
        return f"{v:g}"
    return "" if v is None else str(v)


def table(head, body, cls="stack"):
    h = "".join(f"<th>{e(x)}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    card = json.loads(Path(cfg["scorecard"]).read_text(encoding="utf-8"))
    notes = (
        json.loads(Path(cfg["notes"]).read_text(encoding="utf-8"))
        if cfg.get("notes")
        else {}
    )
    stats = Path(cfg["stats_dir"])
    names = {}
    for ro in cfg.get("rosters", []):
        for r in rows(ro["path"]):
            names[(ro["team"], str(r.get("number", "")))] = r.get("name", "")
    stages = card["stages"]
    counts = card["counts"]
    made = datetime.fromisoformat(card["made"]).astimezone().strftime("%d %b %Y, %H:%M")
    s = {x["id"]: x for x in stages}

    teams = rows(stats / "teams.csv") if (stats / "teams.csv").exists() else []
    players = rows(stats / "players.csv") if (stats / "players.csv").exists() else []
    goals = rows(stats / "goals.csv") if (stats / "goals.csv").exists() else []

    parts = []
    figs = [
        (counts.get("pass", 0), "stages passing"),
        (counts.get("fail", 0), "stages failing, with reasons below"),
        (counts.get("not measured", 0), "stages not measured yet"),
    ]
    if s.get(6) and isinstance(s[6]["value"], dict):
        figs.append((f"{s[6]['value']['minutes_tracked']:g}", "player-minutes tracked"))
    parts.append(
        '<div class="hero"><main><h1>'
        + e(notes.get("headline", "Player metrics: what we have learned"))
        + "</h1>"
        f'<p class="lede">{e(notes.get("summary", ""))}</p>'
        '<div class="figs">'
        + "".join(
            f'<div class="fig"><b>{e(v)}</b><span>{e(t)}</span></div>' for v, t in figs
        )
        + "</div>"
        f'<p class="note" style="color:#dfe2ff">Updated {e(made)} · commit {e(card["commit"][:8])} · game {e(card.get("game"))}</p></main></div>'
    )
    parts.append(
        '<main><nav class="scroll"><a href="#findings">Findings</a><a href="#scorecard">Scorecard</a><a href="#game">Game numbers</a>'
        '<a href="#ball">Ball sources</a><a href="#panel">AI reviewers</a><a href="#log">Experiments</a><a href="#evidence">Evidence</a><a href="#decisions">Decisions</a></nav>'
    )
    parts.append(
        '<h2 id="findings">What we have found</h2><ul class="find">'
        + "".join(f"<li>{e(x)}</li>" for x in notes.get("findings", []))
        + "</ul>"
    )

    body = []
    for x in stages:
        cls = {"pass": "pass", "fail": "fail"}.get(x["status"], "open")
        body.append(
            [
                str(x["id"]),
                e(x["name"]),
                f'<span class="{cls}">{e(x["status"])}</span>',
                e(fmt(x["value"])),
                e(x["mark"]),
                e(x["reason"]),
            ]
        )
    parts.append(
        '<h2 id="scorecard">Scorecard: every stage</h2><p class="note">Pass marks were fixed before tuning. A stage passes only on real game film.</p>'
        + table(["#", "Stage", "Result", "Value", "Pass mark", "Why"], body)
    )

    parts.append(
        f'<h2 id="game">Spencerport, 31 May 2026: game numbers</h2><p class="note">{e(notes.get("game_note", ""))}</p>'
    )
    if teams:
        parts.append(
            table(list(teams[0].keys()), [[e(v) for v in r.values()] for r in teams])
        )
    if goals:
        parts.append(
            "<h3>Goals</h3>"
            + table(
                ["Time", "Team", "Scorer named by software", "Scorer (user's answer)"],
                [
                    [
                        e(g["goal_time"]),
                        e(g["team"]),
                        e(g["scorer"]),
                        e(notes.get("scorer_answers", {}).get(g["goal_frame"], "")),
                    ]
                    for g in goals
                ],
            )
        )
    if players:
        top = sorted(players, key=lambda r: -float(r.get("distance_m") or 0))[:40]
        cols = [
            "player",
            "minutes_tracked",
            "distance_m",
            "metres_per_min",
            "top_speed_kmh",
            "involvements",
            "touches",
            "pass_attempts",
            "passes_completed",
            "passes_judged",
        ]
        mx = max(float(r.get("distance_m") or 0) for r in top) or 1

        def who(r):
            n = names.get((r.get("team", ""), str(r.get("number", ""))), "")
            return e(r["player"]) + (f" · {e(n)}" if n else "")

        body = [
            [who(r)]
            + [e(r.get(c, "")) for c in cols[1:]]
            + [
                f'<div class="bar"><i style="width:{100 * float(r.get("distance_m") or 0) / mx:.0f}%"></i></div>'
            ]
            for r in top
        ]
        parts.append(
            "<h3>Players (by distance)</h3>"
            + table(
                [
                    "Player",
                    "Min",
                    "Distance m",
                    "m/min",
                    "Top km/h",
                    "Involvements",
                    "Touches",
                    "Pass tries",
                    "Completed",
                    "Judged",
                    "",
                ],
                body,
                cls="scroll-t",
            )
        )

    parts.append(
        '<h2 id="ball">Ball sources: AutoCam against ours</h2>'
        + "".join(f"<p>{e(p)}</p>" for p in notes.get("ball", []))
    )
    if notes.get("ball_table"):
        t = notes["ball_table"]
        parts.append(table(t["head"], [[e(c) for c in r] for r in t["rows"]]))

    parts.append(
        '<h2 id="panel">AI reviewers: which model is accurate enough</h2>'
        + "".join(f"<p>{e(p)}</p>" for p in notes.get("panel", []))
    )
    if notes.get("panel_table"):
        t = notes["panel_table"]
        parts.append(table(t["head"], [[e(c) for c in r] for r in t["rows"]]))

    parts.append('<h2 id="log">Experiments log</h2>')
    for x in notes.get("experiments", []):
        parts.append(
            f"<details open><summary><b>{e(x['title'])}</b> · {e(x.get('when', ''))}</summary>"
            f"<p><b>Question.</b> {e(x.get('question', ''))}</p><p><b>Result.</b> {e(x.get('result', ''))}</p>"
            f"<p><b>So.</b> {e(x.get('conclusion', ''))}</p></details>"
        )

    parts.append('<h2 id="evidence">Evidence</h2><div class="gal">')
    for img in cfg.get("images", []):
        p = Path(img["path"])
        if p.exists():
            shutil.copy2(p, out / p.name)
            parts.append(
                f'<figure><img src="{e(p.name)}" alt="{e(img.get("caption", ""))}"><figcaption class="note">{e(img.get("caption", ""))}</figcaption></figure>'
            )
    parts.append("</div>")

    parts.append(
        '<h2 id="decisions">Decisions for Mark</h2><ul class="find">'
        + "".join(f"<li>{e(x)}</li>" for x in notes.get("decisions", []))
        + "</ul>"
    )
    if notes.get("cost"):
        parts.append("<h3>Cost</h3>" + "".join(f"<p>{e(p)}</p>" for p in notes["cost"]))
    parts.append("</main>")

    page = (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Player metrics: findings</title>"
        '<meta name="claude:search" content="A private research report on automatic per-player soccer statistics from one game camera. '
        'It shows a scorecard of every measurement stage with pass marks, game numbers per player and team, ball-source comparisons and an experiments log.">'
        '<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Spectral:wght@500&display=swap" rel="stylesheet">'
        f"<style>{CSS}</style><script>{STACK_JS}</script></head><body>"
        + "".join(parts)
        + "</body></html>"
    )
    (out / "index.html").write_text(page, encoding="utf-8")
    print(out / "index.html")


if __name__ == "__main__":
    main()
