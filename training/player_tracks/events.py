"""Time-based possession and movement rules for measured ball samples."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby

import numpy as np

UNASSIGNED_BALL = {"visible_without_control", "no_close_control", "ball_moving_through"}


@dataclass(frozen=True)
class State:
    name: str
    team: str | None = None
    track: int | None = None
    contenders: tuple[int, ...] = ()
    reason: str = ""


def player_distance(player, point):
    return np.linalg.norm(player.foot - point) / max(player.height, 1)


def contiguous(before, after, max_gap):
    return (
        not before.get("stop_after") and 0 < after["time"] - before["time"] <= max_gap
    )


def visible_ball(frame):
    return frame["ball"] is not None and np.isfinite(frame["pitch"]).all()


def on_pitch(frame):
    return (
        visible_ball(frame)
        and ((frame["pitch"] >= -0.018) & (frame["pitch"] <= 1.018)).all()
    )


def measured_speed(before, after, max_gap):
    if (
        visible_ball(before)
        and visible_ball(after)
        and contiguous(before, after, max_gap)
    ):
        return (after["ball"] - before["ball"]) / (after["time"] - before["time"])
    return None


def contact_options(frame):
    options = []
    y = frame["ball"][1]
    for player in frame["players"]:
        above = (player.foot[1] - y) / player.height
        dx = abs(player.foot[0] - frame["ball"][0]) / player.height
        if -0.34 <= above <= 0.41 and dx <= 0.62:
            options.append(
                (player_distance(player, frame["ball"]), player.track, player, "feet")
            )
        elif 0.41 < above <= 1.18 and dx <= 0.30:
            options.append((0.52 + dx, player.track, player, "upper_body"))
    return sorted(options, key=lambda item: (item[0], item[1]))


def propose_touches(frames, max_gap=0.31):
    proposals = []
    for i in range(2, len(frames) - 2):
        past, now, future = frames[i - 2], frames[i], frames[i + 2]
        if not all(on_pitch(frame) for frame in frames[i - 2 : i + 3]):
            continue
        if not all(
            contiguous(a, b, max_gap)
            for a, b in zip(frames[i - 2 : i + 2], frames[i - 1 : i + 3], strict=False)
        ):
            continue
        before = (now["ball"] - past["ball"]) / (now["time"] - past["time"])
        after = (future["ball"] - now["ball"]) / (future["time"] - now["time"])
        options = contact_options(now)
        if not options:
            continue
        distance, track, player, region = options[0]
        strengths = (
            np.linalg.norm([before, after, before - after], axis=1) / player.height
        )
        speed_in, speed_out, change = strengths
        if change < 1.2 or max(speed_in, speed_out) > 20:
            continue
        alternative = (
            options[1][1]
            if len(options) > 1 and options[1][0] - distance < 0.18
            else None
        )
        motion = "redirect"
        if speed_out > 1.65 * speed_in:
            motion = "speed_up"
        elif speed_in > 1.65 * speed_out:
            motion = "slow_down"
        proposals.append(
            {
                "frame": now["g"],
                "seconds": round(now["time"], 3),
                "track": track,
                "alternative": alternative,
                "region": region,
                "motion": motion,
                "strength": round(float(change), 3),
                "score": round(float(change / (0.6 + distance)), 3),
            }
        )
    selected = []
    most_recent = defaultdict(list)
    for proposal in sorted(proposals, key=lambda item: -item["score"]):
        t, track = proposal["seconds"], proposal["track"]
        if all(abs(t - other) > 0.48 for other in most_recent[track]):
            selected.append(proposal)
            most_recent[track].append(t)
    return sorted(selected, key=lambda item: (item["seconds"], item["track"]))


def state_at(frames, index, teams, max_gap):
    frame = frames[index]
    if not visible_ball(frame):
        return State("unobserved", reason="missing_or_interpolated_ball")
    if not on_pitch(frame):
        return State("unobserved", reason="outside_pitch_projection")
    options = [item for item in contact_options(frame) if item[3] == "feet"]
    if not options:
        nearby_heights = [
            player.height
            for player in frame["players"]
            if player_distance(player, frame["ball"]) <= 5
        ]
        if not nearby_heights:
            return State("unobserved", reason="no_player_coverage_near_ball")
        previous = measured_speed(frames[index - 1], frame, max_gap) if index else None
        following = (
            measured_speed(frame, frames[index + 1], max_gap)
            if index + 1 < len(frames)
            else None
        )
        scale = np.median(nearby_heights)
        if (
            previous is None
            or following is None
            or max(np.linalg.norm(previous), np.linalg.norm(following)) > 22 * scale
        ):
            return State("unobserved", reason="unverified_ball_motion")
        return State("unresolved", reason="visible_without_control")
    closest, track, player, _ = options[0]
    contenders = tuple(
        sorted(item[1] for item in options if item[0] <= min(0.58, closest + 0.18))
    )
    if len(contenders) > 1:
        nearby_teams = {teams[other] for other in contenders}
        if len(nearby_teams - {None}) >= 2:
            return State(
                "contested", contenders=contenders, reason="opposing_tracks_at_ball"
            )
        return State(
            "unresolved", contenders=contenders, reason="multiple_tracks_at_ball"
        )
    if closest > 0.40:
        return State("unresolved", reason="no_close_control")
    speeds = []
    if index:
        speeds.append(measured_speed(frames[index - 1], frame, max_gap))
    if index + 1 < len(frames):
        speeds.append(measured_speed(frame, frames[index + 1], max_gap))
    speed_values = [
        np.linalg.norm(velocity) / player.height
        for velocity in speeds
        if velocity is not None
    ]
    if not speed_values:
        return State("unobserved", reason="missing_motion_context")
    if max(speed_values) > 20:
        return State("unobserved", reason="ball_path_jump_near_player")
    if min(speed_values) > 3.0:
        return State("unresolved", reason="ball_moving_through")
    return State("controlled", teams[track], track, reason="stable_ground_control")


def estimate_control(frames, teams, max_gap):
    states = [state_at(frames, i, teams, max_gap) for i in range(len(frames))]
    stable = states.copy()
    for i, state in enumerate(states):
        if state.name != "controlled":
            continue
        previous = (
            i > 0
            and state == states[i - 1]
            and contiguous(frames[i - 1], frames[i], max_gap)
        )
        following = (
            i + 1 < len(frames)
            and state == states[i + 1]
            and contiguous(frames[i], frames[i + 1], max_gap)
        )
        if not (previous or following):
            stable[i] = State(
                "unresolved", contenders=(state.track,), reason="single_control_sample"
            )
    for i, state in enumerate(stable):
        if state.name != "contested":
            continue
        lo, hi = max(0, i - 1), min(len(stable) - 1, i + 1)
        prior = stable[lo]
        following = stable[hi]
        # Pressure on a ball carrier can look like a duel for one sample.
        if (
            prior.name == "controlled"
            and prior == following
            and prior.track in state.contenders
            and contiguous(frames[lo], frames[i], max_gap)
            and contiguous(frames[i], frames[hi], max_gap)
        ):
            stable[i] = prior
    last_contest = None
    for i, state in enumerate(stable):
        if state.name == "contested":
            last_contest = frames[i]["time"]
        elif (
            last_contest is not None
            and state.reason in UNASSIGNED_BALL
            and frames[i]["time"] - last_contest <= 0.75
            and contiguous(frames[i - 1], frames[i], max_gap)
        ):
            stable[i] = State("loose", reason="observed_ball_after_contest")
        else:
            last_contest = None
    return stable


def intended_player(frame, sender, heading, travel, team, teams):
    potential = []
    for player in frame["players"]:
        if player.track == sender.track or teams[player.track] != team:
            continue
        offset = player.foot - frame["ball"]
        forward = float(np.dot(offset, heading))
        if not 1.5 * sender.height <= forward <= travel + 1.7 * sender.height:
            continue
        horizontal = float(np.linalg.norm(offset - forward * heading))
        if horizontal <= max(0.55 * sender.height, forward * 0.19):
            potential.append((horizontal / forward, player.track))
    potential.sort()
    if not potential or (
        len(potential) > 1 and potential[1][0] - potential[0][0] < 0.06
    ):
        return None
    return potential[0][1]


def resolve_release(frames, states, i, sender, team, teams, max_gap):
    start = frames[i]
    total = 0.0
    heading = None
    recipient = None
    reason = "no_stable_receiver"
    end_index = i + 1
    for j in range(i + 1, len(frames)):
        before, sample = frames[j - 1], frames[j]
        if sample["time"] - start["time"] > 2.8:
            break
        velocity = measured_speed(before, sample, max_gap)
        if velocity is None:
            reason = "missing_or_interpolated_ball"
            break
        state = states[j]
        if state.name == "contested" or state.contenders:
            reason = "intervening_contest_or_ambiguous_control"
            break
        if state.reason == "ball_path_jump_near_player":
            reason = "ball_path_jump"
            break
        if not on_pitch(sample):
            reason = "boundary_or_airborne_projection"
            break
        speed = float(np.linalg.norm(velocity))
        if speed / sender.height > 20:
            reason = "ball_path_jump"
            break
        step = sample["ball"] - before["ball"]
        distance = float(np.linalg.norm(step))
        total += distance
        if distance / sender.height > 0.22:
            direction = step / distance
            if heading is None:
                heading = direction
            elif np.dot(heading, direction) < 0.30:
                reason = "intervening_direction_change"
                break
        end_index = j
        if states[j].name == "controlled":
            recipient = states[j]
            break

    expected = (
        intended_player(start, sender, heading, total, team, teams)
        if team and heading is not None
        else None
    )
    if recipient and recipient.track == sender.track:
        return None
    if total < 1.35 * sender.height:
        return None
    if recipient and recipient.team == team and team and total >= 1.75 * sender.height:
        return ("pass", "completed", recipient.track, "same_team_control", end_index)
    if recipient and recipient.team and expected and recipient.team != team:
        return ("pass", "incomplete", recipient.track, "opponent_control", end_index)
    if expected:
        return (
            "pass",
            "unknown",
            expected,
            reason if not recipient else "receiver_team_unknown",
            end_index,
        )
    return (
        "release",
        "unknown",
        None,
        reason if not recipient else "pass_intent_unclear",
        end_index,
    )


def estimate_events(frames, states, teams, max_gap):
    events = []
    for i in range(len(frames) - 1):
        state = states[i]
        if state.name != "controlled" or states[i + 1] == state:
            continue
        before, after = frames[i], frames[i + 1]
        velocity = measured_speed(before, after, max_gap)
        if velocity is None or not on_pitch(after):
            continue
        sender = next(
            player for player in before["players"] if player.track == state.track
        )
        speed = np.linalg.norm(velocity) / sender.height
        if not 1.8 <= speed <= 20 or player_distance(sender, after["ball"]) < 0.56:
            continue
        result = resolve_release(frames, states, i, sender, state.team, teams, max_gap)
        if result:
            kind, outcome, recipient, reason, end = result
            events.append(
                {
                    "frame": before["g"],
                    "seconds": round(before["time"], 3),
                    "track": state.track,
                    "team": state.team,
                    "event": kind,
                    "outcome": outcome,
                    "recipient": recipient,
                    "reason": reason,
                    "start_sample": i,
                    "end_sample": end,
                }
            )
    return events


def assign_pass_flight(states, events):
    states = states.copy()
    for event in events:
        if event["event"] == "pass" and event["outcome"] == "completed":
            for i in range(event["start_sample"] + 1, event["end_sample"]):
                if states[i].reason in UNASSIGNED_BALL:
                    states[i] = State(
                        "team_distribution",
                        event["team"],
                        reason="connected_completed_pass",
                    )
    return states


def possession_time(frames, states, duration, max_gap, out_of_play):
    marks = []
    if frames[0]["time"] > 0:
        marks.append(
            (
                0.0,
                frames[0]["time"],
                State("unobserved", reason="before_first_sample"),
                None,
            )
        )
    for i, (frame, state) in enumerate(zip(frames, states, strict=True)):
        start = frame["time"]
        end = min(duration, frames[i + 1]["time"]) if i + 1 < len(frames) else duration
        if end <= start:
            continue
        if end - start > max_gap or i + 1 == len(frames):
            state = State("unobserved", reason="unsampled_time")
        marks.append((start, end, state, frame["g"]))
    windows = iter(out_of_play)
    stop = next(windows, None)
    samples = []
    for start, end, state, frame in marks:
        while stop is not None and stop[1] <= start:
            stop = next(windows, None)
        while stop is not None and stop[0] < end:
            if start < stop[0]:
                samples.append((start, stop[0], state, frame))
            samples.append(
                (
                    max(start, stop[0]),
                    min(end, stop[1]),
                    State("out_of_play", reason="supplied_stoppage"),
                    frame,
                )
            )
            start = max(start, min(end, stop[1]))
            if stop[1] <= end:
                stop = next(windows, None)
            else:
                break
        if start < end:
            samples.append((start, end, state, frame))
    return samples


def time_summary(samples, kits):
    tracked = Counter()
    teams = Counter(dict.fromkeys(kits or [], 0.0))
    other = Counter(
        dict.fromkeys(
            (
                "contested",
                "loose",
                "unknown_team_control",
                "unresolved",
                "unobserved",
                "out_of_play",
            ),
            0.0,
        )
    )
    for start, end, state, _ in samples:
        seconds = end - start
        if state.track is not None:
            tracked[state.track] += seconds
        if state.team and state.name in {"controlled", "team_distribution"}:
            teams[state.team] += seconds
        elif state.name == "controlled":
            other["unknown_team_control"] += seconds
        else:
            other[state.name] += seconds
    total = teams.total() + other.total()
    categorized = teams.total() + other["contested"] + other["loose"]
    report = [
        {
            "state": name,
            "seconds": round(seconds, 4),
            "percent_of_clip": round(100 * seconds / total, 3),
            "percent_of_categorized_play": round(100 * seconds / categorized, 3)
            if categorized and (name in teams or name in {"contested", "loose"})
            else None,
        }
        for name, seconds in [*teams.items(), *other.items()]
    ]
    return tracked, report


def time_rows(samples, intervals=False):
    def display(start, end, state, frame):
        return {
            "start_s": round(start, 6),
            "end_s": round(end, 6),
            "state": state.name,
            "team": state.team,
            "track": state.track,
            "contenders": " ".join(map(str, state.contenders)),
            "reason": state.reason,
            "first_frame": frame,
        }

    if not intervals:
        return [display(*row) for row in samples]
    rows = []
    for state, block in groupby(samples, key=lambda item: item[2]):
        sequence = list(block)
        rows.append(display(sequence[0][0], sequence[-1][1], state, sequence[0][3]))
    return rows


def summarize(frames, teams, proposals, releases, tracked, max_gap):
    coverage = Counter()
    for i, frame in enumerate(frames):
        if i + 1 == len(frames) or not contiguous(frame, frames[i + 1], max_gap):
            continue
        for player in frame["players"]:
            coverage[player.track] += frames[i + 1]["time"] - frame["time"]
    touches = Counter(item["track"] for item in proposals)
    attempts = defaultdict(Counter)
    receptions = Counter()
    unclassified = Counter()
    for event in releases:
        if event["event"] == "pass":
            attempts[event["track"]][event["outcome"]] += 1
            if event["outcome"] == "completed":
                receptions[event["recipient"]] += 1
        else:
            unclassified[event["track"]] += 1
    output = []
    for track, team in teams.items():
        complete = attempts[track]["completed"]
        incomplete = attempts[track]["incomplete"]
        unknown = attempts[track]["unknown"]
        known = complete + incomplete
        output.append(
            {
                "track": track,
                "team": team,
                "observed_seconds": round(coverage[track], 3),
                "possession_seconds": round(tracked[track], 3),
                "touch_candidates": touches[track],
                "pass_attempts": complete + incomplete + unknown,
                "passes_completed": complete,
                "passes_incomplete": incomplete,
                "passes_unknown": unknown,
                "pass_completion_pct": round(100 * complete / known, 1)
                if known
                else None,
                "passes_received": receptions[track],
                "unclassified_releases": unclassified[track],
            }
        )
    return output


def involvement(frames, teams, proposals, releases, dimensions, max_gap, reach=3.0):
    """Who is involved with the ball, per track, from measured ball samples only.

    A spell is a run of samples in which a player is the closest of their team to a
    measured ball and within ``reach`` metres. It needs no touch decision, so it holds up
    where touches are unclear. A touch proposal or pass reception outside any spell
    adds a spell of its own. Ranks are by spells per observed minute; raw totals are
    kept beside them so a briefly seen player cannot top the list unnoticed.
    """
    scale = np.asarray(dimensions, dtype=float)
    near, closest, spells = Counter(), Counter(), defaultdict(list)
    observed, measured = Counter(), 0.0
    open_spell = set()
    for i, frame in enumerate(frames):
        step = 0.0
        if i + 1 < len(frames) and contiguous(frame, frames[i + 1], max_gap):
            step = frames[i + 1]["time"] - frame["time"]
        for player in frame["players"]:
            observed[player.track] += step
        best = {}
        if frame["pitch"] is not None:
            measured += step
            ball = np.asarray(frame["pitch"]) * scale
            for player in frame["players"]:
                gap = float(np.linalg.norm(np.asarray(player.pitch) * scale - ball))
                if gap <= reach:
                    near[player.track] += step
                    team = teams.get(player.track)
                    if team and (team not in best or gap < best[team][0]):
                        best[team] = (gap, player.track)
        if frame["pitch"] is None:
            continue  # an unmeasured sample neither starts nor ends a spell
        now = {track for _, track in best.values()}
        for track in now:
            closest[track] += step
            if track not in open_spell:
                spells[track].append([frame["time"], frame["time"]])
            spells[track][-1][1] = frame["time"]
        open_spell = set(now)
    extra = Counter()
    moments = [(p["seconds"], p["track"]) for p in proposals]
    moments += [
        (e["seconds"], e["recipient"])
        for e in releases
        if e.get("recipient") not in (None, "") and e.get("outcome") == "completed"
    ]
    for when, track in moments:
        if not any(
            a - max_gap <= when <= b + max_gap for a, b in spells.get(track, [])
        ):
            extra[track] += 1
    touches = Counter(p["track"] for p in proposals)
    rows = []
    for track, team in teams.items():
        if not team or observed[track] <= 0:
            continue
        count = len(spells.get(track, [])) + extra[track]
        rows.append(
            {
                "track": track,
                "team": team,
                "observed_seconds": round(observed[track], 2),
                "involvements": count,
                "per_minute": round(60 * count / observed[track], 2),
                "touch_candidates": touches[track],
                "closest_to_ball_seconds": round(closest[track], 2),
                "within_reach_seconds": round(near[track], 2),
            }
        )
    rows.sort(key=lambda r: (r["team"], -r["involvements"], -r["per_minute"]))
    for rank, row in enumerate(rows):
        row["team_rank"] = 1 + sum(
            1
            for other in rows[:rank]
            if other["team"] == row["team"]
            and other["involvements"] > row["involvements"]
        )
    return rows, round(measured, 2)
