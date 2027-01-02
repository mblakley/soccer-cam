# Asking about the field and the games in a recording

Soccer-Cam cannot always work out three things from a recording: how big the field is, whether it
found the right field, and how many games were played. This is how it asks. The people it asks are
coaches and parents, so every question is in plain words and can be answered from memory, or put off.

Status on 2027-01-01: all four parts are built. Part 4 needs a Team Tech Tools that knows `confirmed_games`.

| Part | What it adds |
| --- | --- |
| 1 | The field size can be given or corrected, and nothing waits for it |
| 2 | The field outline can be looked at and corrected |
| 3 | One recording can hold several games |
| 4 | Several scheduled games are filled in by Team Tech Tools |

## The rule

Two things the owner said on 2027-01-01, the second after seeing a first version that waited:

> "We should NOT be assuming a field size, and we should be able to roughly detect the field size
> from the image."

> "The field size should not be required information for soccer-cam to function."

So processing never waits for the size, and a wrong one can always be corrected. Working the size out
from the picture is separate work, with a design and a change of its own. It becomes one more source
of `field_size_m`, after what a person said. It has to be able to say that it does not know.
The first results are in `training/docs/FIELD_SIZE_ESTIMATE.md`; it is not connected.

## 1. Field size

**What uses it.** `ball_select` plans the camera in metres: how much field to show around the ball,
and how fast a ball can move. It used to take 95 x 60 m when nobody had said otherwise.

**Where the size comes from**, first match wins:

1. what a person said for this recording;
2. what a person asked to have used for this team's games at this place;
3. `field_size_m` in a field outline file given in the settings;
4. `select_framer_field_format`, when someone set it. It no longer has a default;
5. full size (11v11, 95 x 60 m), as before. The plan then says `prior:11v11 (no size given)`.

The last one is right for many fields and wrong for small ones, so it is never hidden: the Status page
says "Assumed full-size field" beside that game, with the way to add the size. There is no phone
message about it, since nothing waits for the answer.

**What is asked.** First the kind of field, which most people know: full size (11v11), 9v9, 7v7, or a
small or indoor pitch (3v3 to 5v5). A small pitch is a kind of its own and is never rounded up to 7v7.
Then the length and the width, in yards, feet or meters, for those who know them; they count for more
than the kind. If only one side is known, the other is worked out from the usual shape of a field of
that kind. The unit has no preset choice: feet taken for yards would be wrong by three times.

**Correcting it.** The size can be given before, during and after processing. Before the camera is
planned it is simply used. For a finished game it processes the game again from `ball_select`; the
ball is not searched for again. An ordinary re-run keeps the video that is already on YouTube, so
this one asks for a new upload (`replace_upload`). The old video stays until the new one plays.
That the new video replaces the old one holds until it has: also when the run fails, is cancelled or
is started again, and when the size was given during another run of an uploaded game. The same size
given again changes nothing, except that a game that failed or was cancelled is tried again.

**From Team Tech Tools.** A camera manager or admin of the team can also give the size on the
recording's page there, from a phone. The check-in's `p_health` carries `"can_set_field_size": true`
when this computer processes games in a way that uses the size; without it the page doesn't ask. What
was said arrives as a reprocess request of kind `field_setup`, with `phases` like this:

```json
{"size": {"kind": "9v9", "length": 75, "width": 50, "unit": "yards", "remember": false}}
```

It goes through the same check and the same saving as the page here (`field_setup.set_size`). A size
that can't be is answered with the reason, which the person sees. An idle computer makes no extra
requests for this: the request comes with the others that are waiting.

**Remembering it.** Only when the person ticks the box, and only for a named place or for home
games. "Away" is not a place. A place can have fields of several sizes, so this is never done unasked.

**Files.** `field_setup.json` in the recording's folder holds the answer:

```json
{"field_size_m": {"length": 27.4, "width": 18.3, "source": "given"}}
```

`source` is `given`, `given:one side`, or `prior:<kind> (chosen)` for a rough kind. A source that
starts with `prior:` is not a measurement. `field_sizes.json` in the video folder holds the sizes to
use again, by team and place. A remembered size is copied into the recording's own file when it is
first used, so a later change does not alter games already processed.

The answer is put into the step's settings when the pipeline reaches it. Changed settings are
already what makes a step run again, so nothing else has to keep track of it.

**Not covered.** `ball_detect`, the confirmation of weak finds and the older selector also build a
field in metres, still 95 x 60 m. Their limits were tuned on that size, so giving them the real one
changes what they find and has to be measured first.

## 2. Field outline

**Why confidence is not enough.** On an indoor pitch the model was wrong with a high confidence. The flat-field fit error does not tell a good outline from a bad
one either (see `MAX_REPROJ_ERROR_PX` in `world_geometry.py`). So Soccer-Cam cannot know when to
ask for help. It always offers to show the outline until someone has confirmed or corrected it, and
never waits for that. When no field is found at all, processing stops there, and the Status page
asks the person to show where the field is.

**The page.** A still from the recording with the outline drawn on it. "Does the line follow the
edge of the field?" *Yes* settles it. Otherwise the person drags the four corners. An outline has ten
points, at the quarters of each touchline. Those between the corners are worked out with the same
view of the panorama the planner uses, so the lines bow as they do in the picture, and each can be
moved too. The page also shows other moments, when people hide a line, and works with arrow keys.

**Saving.** The corrected outline goes into the recording's `field_outline.json`, in the format of
`field_calibration_path`. `field_detect` then uses it for that recording instead of the model, and
before a file from the settings. It is refused when the line crosses itself, when the near and far
sides are swapped, or when the planner could not work with it. The camera can be moved between
games, so an outline is never used for another recording. Saving processes a finished game again
from `field_detect`, and the ball search runs again, since it looks inside the outline.
Saving it without having moved a dot only confirms it.

**While the game is being processed**, a size or an outline can still be saved. After the step it is
on, the pipeline notices that an earlier step would now run with other settings and goes back to it.
When the game was uploaded before, the new video replaces that one.

**From Team Tech Tools.** The team's camera managers and admins can do the same there, from a phone.
Once `field_detect` ends, whether it found a field or not, Soccer-Cam reports the outline with one
request, and sends one picture of the field to the address in the answer (`field_review.py`). The
address is good for that one file. Soccer-Cam holds no key of the storage, and Team Tech Tools keeps
the picture for a day at most.

The picture is put together from 15 moments through the whole video: each pixel has its middle value,
so whoever moves drops out and the lines stay. People who sit in one place can still be in it. It is at most 2560 pixels wide. An outline is always
in pixels of the video, and its `width` and `height` come with it, so an answer about another video
is refused.

The answer comes as a `field_setup` request too, next to `size`:

```json
{"outline": {"points": [[x, y], ...], "width": 7680, "height": 2160}}
{"picture": true}
```

The same outline confirms it, another one is saved and the game is processed again, both as on the
page here (`field_outline.set_outline`). `picture` asks for a new picture, when the old one is gone.
The check-in says `"can_set_field_outline": true` when the pipeline has a `field_detect` step. An
answer given on the page here is reported as well, so nobody is asked twice.

**Waiting for an answer** is off unless the team turns it on in Team Tech Tools. The answer to the
report then says how long to wait (two hours). Until then, or until someone answers on either side,
the pipeline stops before the next step and looks again every half minute, like one that waits for
the other runtime. When the picture could not be sent, nobody could answer, so nothing waits, and Soccer-Cam reports
again without one. A new picture that someone asks for doesn't end the wait.
`field_setup.json` holds the end of the wait as `wait_until`, and `to_show` until the field was shown,
so a restart doesn't skip it.

**Corners outside the picture.** The point goes where the line leaves the picture, as with outlines
the model finds. What the planner makes of a field that is cut off like that was not measured.

## 3. Several games in one recording

**One game, one folder.** Everything after joining the files treats a folder as one game: cutting,
processing, the title, the upload, clips and archiving. So the first game stays in the recording's
folder, and each further game gets its own folder, named after the time it starts. The joined video
is shared through a hard link, which takes no space; where the drive has none, it is copied. Each
folder can then be archived or deleted without touching the other.

The further games' `state.json` names the recording's folder in `part_of` and lists the camera files
from that game's time, which date its video. The files themselves stay with the recording: the camera
poller never adds to a game that was split off, and a repair or a new start takes the files or the
joined video from the recording. A new folder has no `state.json` until all games are saved, and the
recording's own details come last. If Soccer-Cam stops halfway, the recording still waits for its
details and no game is lost. Only a stop in the moment between the last two saves leaves games that
are made already, and that entering them again makes a second time.

Only a recording that waits for its details can hold several games. One that was cut as one game
stays one game.

**The form.** "Say who played" gets *Add another game*. Each game has its opponent, and a start and
an end set on a timeline with a still of that moment. Times typed by hand work too. Games may not
overlap. What is between them is not in any game's video and is not processed.

**The end.** `[PROCESSING] trim_end_enabled` is off by default, and details given on the page ignored
the end altogether, so today a first game would run to the end of the recording. An end a person set
is saved as `end_entered` in `match_info.ini` and always cuts the video, whatever the setting says.
"Already started" and "ended early" from Team Tech Tools are refused for such a game: they are about
the first and last picture of the joined video, which can belong to another game.

**The suggested break** is the middle, and the page says so. A pause of the camera cannot suggest it:
after more than 5 seconds without a file, Soccer-Cam starts a new recording anyway. Finding the break
from the picture or the sound needs testing on real mornings with two games first.

## 4. Several scheduled games

Team Tech Tools knows the schedule, so it can fill in every game that falls inside a recording. The
manager confirms there, and Soccer-Cam makes one video for each. One recording is one game on both
sides; a split makes more recordings. Part 3 does not depend on any of this: without an account, or
offline, its page does the same.

Agreed on 2027-01-01:

**Reading.** `GET /api/camera-recordings/{id}` has `confirmed_games`, always present:

```
null | {"version": int, "games": [
  {"game_id", "start", "end", "team_name", "opponent_name", "location"}]}
```

- Two games or more are a split. `start` and `end` are the kickoff and the final whistle, in UTC,
  sorted, not overlapping and inside the recording. Soccer-Cam adds a minute on each side, but never
  reaches into the next game.
- One game is the game the manager chose. `start` and `end` are null and the whole recording is kept.
- `version` changes with every change and is only compared for equality.
- `schedule_version` in the check-in moves when this changes. Soccer-Cam then looks again at once,
  also at recordings for which no game was found before.
- Without the key, this Team Tech Tools does not know splits, and nothing below is sent.
- Each read is a request to Team Tech Tools, so there is one when a recording is joined, and after
  that only when `schedule_version` has moved since the last read of that recording. After a restart
  there is one for each recording that still waits. Never on a timer, and never as part of the
  repeated look for a scheduled game. A failed read backs off like the other calls.

**Reporting.** Each part's files are registered with `POST /api/internal/device-link/recordings`. The
first part keeps the recording's id and `file_group`; its files are sent again. Each other part has
its own `file_group`. Every row carries

```
"split_from": {"recording_id", "version": int|null, "game_id": str|null, "start", "end"}
```

- `start` and `end` are the range really cut, the extra minute included. For the other parts,
  `recording_start` and `recording_end` are cut to it too. A file across the break is in both parts.
- A split made on Soccer-Cam's own page has `version` null, and `game_id` null when no game is known.
- All rows of one call belong to one part, and sending them again changes nothing.
- 409: the version is no longer current, a confirmed game is gone, or a split made here meets one
  confirmed there. Nothing was changed; Soccer-Cam reads `confirmed_games` again, and does not send
  the old part again.
- `file_group` has the same form for every part, `YYYY.MM.DD-HH.MM.SS` for the time the part starts.
  Clip requests find the recording by it.
- Each row in the answer repeats `split_from` with `recording_id` and `game_id` when it was applied.
  Its `game_id` is the one that counts: the manager may have changed the part's game since, or the
  game was canceled (null).
- All parts are registered before anything is cut, in any order. The first one fixes the split.

**Several games on the schedule.** When more than one game was on during a recording, the nearest
game, a whistle or the phone would make one game of it and lose the others. So none of them decides:
the recording waits until a person chooses the games in Team Tech Tools or enters them on the Status
page. The phone gets one message about it. This uses the schedule Soccer-Cam has already, without a
request. When the schedule changes and one game is left, the recording goes on as usual.
Many schedules give no end, so a game counts as over when the team's next one starts, or after two
hours. A game counts only when it was on for at least 20 minutes of the recording. So with the camera
stopped between two games, each recording still has its one game.

**While it is under way.** Once games are confirmed, no schedule, phone answer or whistle decides for
that recording, and the Status page sends the person to Team Tech Tools. This is kept in the
recording's `state.json` (`games_held`), so it also holds after a restart. If a part cannot be
registered, nothing is cut, and Soccer-Cam reads and tries again with a growing wait. Confirmed games
that do not fit the recording are not tried again until they change. The Status page and the phone
say what is wrong, and the games can be entered on the Status page instead. The page also says so
when confirmed games could not be made yet. With Team Tech Tools turned off nothing would make them
any more, so they can then be entered there too.

A start that is known already stays when one game is confirmed, so cutting a game again cuts it at the
same place. Games set on Soccer-Cam's own page are made even when Team Tech Tools does not answer;
then those videos are reported without a part of their own. If other games were confirmed in Team Tech
Tools, the page says so and those are made.

**Who can split.** The check-in's `p_health` carries `"can_split_recordings": true`. Team Tech Tools
offers a split only when the computer that registered the recording sends it. It also stands for
following a single chosen game, so the version that first sends it does both.
