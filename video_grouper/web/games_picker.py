"""The part of "Process this game" for a recording with more than one game: where each
game starts and ends, set on a slider with a picture of that moment."""

import html
import json
import math
from datetime import datetime, timedelta

from video_grouper.task_processors.services.split_recording import (
    MAX_GAMES,
    MIN_SECONDS,
)

#: From when, until when, and where that starts in the joined video (seconds).
Span = tuple[datetime, datetime, float]

CSS = """
.games-strip { position: relative; height: 28px; border-radius: var(--radius-sm);
  background: var(--color-bg-tertiary); overflow: hidden; }
.games-strip span { position: absolute; top: 0; bottom: 0; display: grid;
  place-items: center; font-size: 12px; background: var(--color-accent);
  color: var(--color-text-inverse); border-right: 2px solid var(--color-bg-tertiary); }
.one-game { border: 1px solid var(--color-border); border-radius: var(--radius-sm);
  padding: 12px; margin: 12px 0; min-width: 0; }
.one-game img { display: block; width: 100%; min-height: 72px; color:
  var(--color-text-secondary); background: var(--color-bg-tertiary); }
.one-game input[type='range'] { width: 100%; height: 32px; margin: 0;
  accent-color: var(--color-accent); }
.game-moment { margin-top: 12px; }
.game-steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;
  max-width: 420px; }
.game-steps input { grid-column: 1 / -1; }
.game-steps .btn { padding-inline: 4px; justify-content: center; }
#games-wrong:empty { display: none; }
"""

JS = """
(() => {
  const box = document.getElementById('games'), form = box.closest('form');
  const length = +box.dataset.length, spans = JSON.parse(box.dataset.spans);
  const sent = document.getElementById('games-sent'), add = document.getElementById('add-game');
  const list = box.querySelector('.games-list'), strip = box.querySelector('.games-strip');
  const wrong = document.getElementById('games-wrong');
  const one = form.querySelectorAll('[data-one]'), opponent = form.querySelector('#opponent');
  const kickoff = form.querySelector('#kickoff'), button = form.querySelector('[type=submit]');
  let games = JSON.parse(sent.value || '[]');

  const two = n => String(Math.floor(n)).padStart(2, '0');
  // The time of day at a position in the video, and the other way around.
  function clock(at) {
    const span = spans.findLast(s => s[2] <= at) || spans[0];
    const t = Math.round(span[0] + at - span[2]) % 86400;
    return [t / 3600, t % 3600 / 60, t % 60].map(two).join(':');
  }
  function place(text) {
    const [h, m, s = 0] = text.split(':').map(Number);
    for (const day of [0, 86400]) {
      const t = h * 3600 + m * 60 + s + day;
      const span = spans.find(x => x[0] - 1 <= t && t <= x[1] + 1);
      if (span) return keep(span[2] + t - span[0]);
    }
    return null;
  }
  const keep = at => Math.round(Math.min(Math.max(at, 0), length));

  function told() {
    sent.value = games.length ? JSON.stringify(games) : '';
    strip.innerHTML = '';
    games.forEach((g, i) => {
      const bar = document.createElement('span');
      bar.textContent = i + 1;
      bar.style.left = g.start / length * 100 + '%';
      bar.style.width = Math.max(g.end - g.start, 0) / length * 100 + '%';
      strip.append(bar);
    });
    const short = games.findIndex(g => g.end - g.start < SHORTEST);
    const order = games.map((g, i) => [g, i + 1]).sort((a, b) => a[0].start - b[0].start);
    const clash = order.find(([g], i) => i && order[i - 1][0].end > g.start);
    wrong.textContent = short >= 0
      ? `Game ${short + 1} needs to end at least a minute after it starts.`
      : clash ? `Games ${[clash[1], order[order.indexOf(clash) - 1][1]].sort().join(' and ')} overlap.` : '';
  }

  function moment(part, game, number, edge) {
    const word = edge === 'start' ? 'Start' : 'End';
    const img = part.querySelector('img'), slide = part.querySelector('[type=range]');
    const time = part.querySelector('[type=time]');
    let later;
    function show() {
      slide.value = game[edge];
      slide.setAttribute('aria-valuetext', time.value = clock(game[edge]));
      clearTimeout(later);
      later = setTimeout(() => { img.src = box.dataset.still + '?at=' + game[edge]; }, 250);
      told();
    }
    part.querySelector('.field-label').textContent = word + ' of game ' + number;
    img.alt = 'The picture at the ' + word.toLowerCase() + ' of game ' + number;
    slide.max = length;
    for (const el of [slide, time]) el.setAttribute('aria-label', word + ' of game ' + number);
    slide.oninput = () => { game[edge] = +slide.value; show(); };
    time.onchange = () => {
      const at = time.value ? place(time.value) : null;
      if (at === null) {
        show();
        wrong.textContent = 'That time is not in this recording.';
        return;
      }
      game[edge] = at;
      show();
    };
    part.querySelectorAll('[data-by]').forEach(b => {
      b.onclick = () => { game[edge] = keep(game[edge] + +b.dataset.by); show(); };
    });
    show();
  }

  function draw() {
    const several = games.length > 0;
    box.hidden = !several;
    one.forEach(el => {
      el.hidden = several;
      el.querySelectorAll('input').forEach(i => { i.disabled = several; });
    });
    button.textContent = several ? 'Process these games' : 'Process this game';
    list.innerHTML = '';
    games.forEach((game, i) => {
      const part = document.getElementById('one-game').content.cloneNode(true);
      const name = part.querySelector('[type=text]');
      part.querySelector('legend').textContent = 'Game ' + (i + 1);
      name.value = game.opponent;
      name.setAttribute('aria-label', 'Opponent of game ' + (i + 1));
      name.oninput = () => { game.opponent = name.value; told(); };
      const [start, end] = part.querySelectorAll('.game-moment');
      const remove = part.querySelector('[data-remove]');
      remove.textContent = 'Remove game ' + (i + 1);
      remove.onclick = () => {
        games.splice(i, 1);
        if (games.length === 1) { opponent.value = games[0].opponent; games = []; }
        draw();
      };
      list.append(part);
      moment(start, game, i + 1, 'start');
      moment(end, game, i + 1, 'end');
    });
    told();
  }

  add.hidden = false;
  add.onclick = () => {
    if (!games.length) {
      const at = kickoff.value ? place(kickoff.value) : null;
      games = [{opponent: opponent.value, start: keep((at ?? 0) - 60), end: length}];
    }
    const last = games[games.length - 1], half = Math.round((last.start + last.end) / 2);
    if (games.length >= MOST || half - last.start < SHORTEST) {
      if (games.length === 1) games = [];
      draw();
      wrong.textContent = 'There is no room for another game.';
      return;
    }
    games.push({opponent: '', start: half, end: last.end});
    last.end = half;
    draw();
    list.lastElementChild.querySelector('[type=text]').focus();
  };
  draw();
})();
""".replace("SHORTEST", str(MIN_SECONDS)).replace("MOST", str(MAX_GAMES))

_STEPS = ((-60, "&minus;1 min"), (-5, "&minus;5 sec"), (5, "+5 sec"), (60, "+1 min"))


def length_of(spans: list[Span]) -> float:
    """How long the joined video is."""
    if not spans:
        return 0.0
    start, end, position = spans[-1]
    return position + (end - start).total_seconds()


def moment_at(spans: list[Span], position: float) -> datetime:
    """When the picture at *position* in the joined video was filmed."""
    start, _, video_start = next(
        (s for s in reversed(spans) if s[2] <= position), spans[0]
    )
    return start + timedelta(seconds=position - video_start)


def shown_again(text: str) -> str:
    """The games as they were sent, if the page can show them again."""
    games = []
    try:
        for entry in json.loads(text)[:MAX_GAMES]:
            start, end = float(entry["start"]), float(entry["end"])
            if not (math.isfinite(start) and math.isfinite(end)):
                return ""
            opponent = str(entry["opponent"])[:100]
            games.append({"opponent": opponent, "start": start, "end": end})
    except (KeyError, TypeError, ValueError):
        return ""
    return json.dumps(games)


def render(name: str, spans: list[Span], games: str) -> str:
    """*games*: what was sent before, when the page is shown again with an error."""
    if not spans:
        return ""
    midnight = datetime.combine(spans[0][0].date(), datetime.min.time())
    times = [
        [(start - midnight).total_seconds(), (end - midnight).total_seconds(), position]
        for start, end, position in spans
    ]
    steps = [
        f'<button class="btn btn-sm btn-secondary" type="button" data-by="{by}">'
        f"{label}</button>"
        for by, label in _STEPS
    ]
    moment = (
        '<div class="game-moment"><span class="field-label"></span><img alt="">'
        '<input type="range" min="0" step="1"><div class="game-steps">'
        f'<input type="time" step="1">{"".join(steps)}</div></div>'
    )
    return (
        f'<input type="hidden" id="games-sent" name="games" value="{html.escape(games)}">'
        f'<div id="games" hidden data-length="{int(length_of(spans))}" '
        f"data-spans='{json.dumps(times)}' data-still=\"/recordings/{name}/still\">"
        "<p>Each game gets its own video. Set where each one starts and ends. What is "
        "outside the games is left out.</p>"
        '<p class="hint">Soccer-Cam doesn&rsquo;t know where the break is. A game you '
        "add starts halfway through the one before it, so move the start and the end "
        "to the right place.</p>"
        '<div class="games-strip" aria-hidden="true"></div><div class="games-list"></div>'
        '</div><div class="row"><button class="btn btn-sm btn-secondary" type="button" '
        'id="add-game" hidden>Add another game</button></div>'
        '<p class="err" role="alert" id="games-wrong"></p>'
        '<template id="one-game"><fieldset class="one-game"><legend></legend>'
        '<label class="field-label">Opponent</label><input type="text" required '
        f'maxlength="100" autocomplete="off">{moment}{moment}'
        '<p><button class="btn btn-sm btn-ghost" type="button" data-remove></button></p>'
        "</fieldset></template>"
    )
