# Experiment Log

Each experiment has: hypothesis, method, result, conclusion. Failures are as valuable as successes.

## 2026-12-27 — Planned: how the fixed product build is read against the live rows, on three games. Written before any run of it was counted

The two rules are the lead's: the gate on the product's own path (experiment/hare-branches, entry of today on the players) and the one on the confirming choice (12:40 PM). What was left open is settled here.

- **Where:** every path is chosen on the MacBook. The product's own chooser at cc09695d (`product_choose.py`, d6c511b6) works on the run's own finds, players and small-model finds, with the confirming choice off and on. The path chosen on the run's machine is only compared, look by look. Our own chooser goes over the same input as a check.
- **The gate, off against live `b-hare2s-prev`, per game:** marks in the picture and marks right each within 10; no more agreed times over 8 s; at most one more agreed time of 5 s or more. *Agreed times are read on the clock as Mark clarified it* (the stops of f215263a); the count without stops stands beside it, and if the two give different verdicts the first line says so.
- **The confirming choice, on against live `b-hare2s-prev-wary-field`, per game:** marks in the picture within 2 of 270 (Fairport 05.30), 493 (Lakefront) and 90 (Fairport 05.28), up or down; if it fails only by being better, the first line says so. *The same verdict at the counted long losses* means: over all counted times (agreed, Mark's and the reader's, judged at the same places) no more over 8 s than the live rows have, which is none on 05.30, one on Lakefront (L3) and one on 05.28 (D13).
- A disputed time over 8 s of a product path at a place nobody has read is named. It is not counted and does not decide.
- *No part of either rule:* marks right and within 3 widths, on against off, and the players a look.

## 2026-12-27 — Result: the product's Hare step loses the ball far longer on Lakefront than the research run, because it searches the players only once over the whole picture

The product at 9f91c396, way `b-hare2s-prev`, whole Lakefront, run on the 4070; read on the MacBook at b83572bd beside live `b-hare2s-prev`. Its rule asked for marks in the picture and marks right within 10 of the live run. 504 marks. Agreed times: 5 s or more, over 8 s, the longest, as before Mark's clarification; its one stop on Lakefront (L1) takes one time from the live run and none from the others.

| path | in the picture | right | within 3 widths | both references agree | disputed | looks over 60 px from the live path |
|---|---|---|---|---|---|---|
| live `b-hare2s-prev` | 492 (97.6%) | 457 | 369 | 3, 1, 9.6 s | 6, 4, 19.3 s | - |
| **the product's own path and camera** | **489 (97.0%)** | **460** | 374 | **8, 5, 20.9 s** | 8, 5, 20.9 s | 1,065 of 10,125 |
| the product's finds, chosen here with the saved players | 491 (97.4%) | 457 | 371 | 3, 0, 8.0 s | 6, 4, 19.3 s | 328 of 10,125 |
| the product's finds and its own players, chosen here | 489 (97.0%) | 460 | 374 | 8, 5, 20.9 s | 8, 5, 20.9 s | as the product's own |

1. **It passes its rule at the marks and is still much worse in long losses.** The marks alone do not see it. The product's agreed times: 11464 (7.2 s), 15272 (10.0), 18160 (6.8), 25920 (11.6), 58744 (6.4), 66224 (10.8), 77248 (13.6), 90144 (20.9).
2. **The players are the cause.** With the product's own players and all its looks our chooser gives the product's path at every one of 11,660 looks, so the chooser and its settings are the same. With the saved players the long losses are those of the live run again. The finds account for the 328 looks that remain, and for no time over 8 s.
3. *How the players differ:* the product's Hare step searches the whole picture once (`person_tiles` false, in the product's code). The saved players come from a search that adds four tiles across the far side. A look has 12.6 players against 46.1; in the far part (feet above y 700) 4.2 against 23.8.
4. *What the tiled search costs:* 0.85 s a search was timed on release 0.6.1, which searches in tiles (five passes). At every 4th look that is 0.80 h a game. One pass of the five, 0.16 h, is in the timed hours already: the laptop's timing ran this step with its single search. So about 0.64 h come on top. The split into fifths is reckoned, not timed.

## 2026-12-27 — Planned: the confirming choice judged once more, on the completed count. Written before it was judged

The verdict on `b-hare2s-prev-wary-field` (f215263a) was given before the disputed times were settled. Its rule speaks of "a counted time over 8 s", and some of these are counted now. By the lead's word (12:36 PM) it is judged once on the completed count, and that is final.

- *The same rule:* it comes in only if it takes away a counted time over 8 s on some game, adds none on any, and has at most 2 fewer marks in the picture on each.
- *On the live finds,* against live `b-hare2s-prev`. Counted are the agreed times as before, Mark's answers on Fairport 05.30 and the reader's samples at D1 to D4, D10, D11 and D13, the same positions for both, by the stretches of ca556b3e.
- A disputed time over 8 s that only the confirming choice has, and that nobody has read, is named; it cannot count.
- *Beside it, no part of the rule:* the marks at which it is right, and where the picture's left and right edges were at D5, D13 and L3 when the ball left, in the middle and when it was visible again, for both.

## 2026-12-27 — Result: on the completed count the confirming choice passes its rule on live `b-hare2s-prev`: it takes away the 14.2 s on Fairport 05.30

**The verdict of 11:59 AM (f215263a: it stays out) was given before the disputed times were settled.** This one, on the completed count, stands in its place. Rule 90782fcd, committed before. MacBook, b83572bd, live finds, the same positions for both. `-wary-field` is a late way. How many losses of 5 s or more, over 8 s, the longest: agreed, Mark's and the reader's together.

| game | `b-hare2s-prev` | with the confirming choice | in the picture | right |
|---|---|---|---|---|
| Fairport 05.30 | 3, 1, 14.2 s | **2, 0, 7.5 s** | 269 -> 270 of 280 | 225 -> 219 |
| Lakefront | 2, 1, 9.6 s | **3, 1, 9.6 s** | 492 -> 493 of 504 | 457 -> 451 |
| Fairport 05.28 | 2, 1, 10.0 s or more | **2, 1, 10.0 s or more** | 90 -> 90 of 90 | 83 -> 82 |

1. **It passes:** D5 goes from 14.2 to 6.1 s, no time over 8 s is added, and no game loses a mark in the picture.
2. *"Adds none" means none over 8 s, by the lead's ruling (12:40 PM, after this result):* "none" stands for the thing just named, a counted time over 8 s, and the far-crop rule written the same morning says so in words. As a cost, no part of the rule: Lakefront gains one time of 5.0 s (D1). Whether it goes into the freeze is decided apart.
3. *Close to the line:* on Fairport 05.30, frames 39520 to 39668, it is away for 7.5 s by Mark's answers, which are 1 s apart; the plain way for 6.5 s there.
4. *Not settled for it:* its disputed times over 8 s all lie at places that were read or answered; the unreadable ones stay open for both. Its times of 5 to 8 s were not read.
5. *The cost, no part of the rule:* right at 6, 6 and 1 fewer marks.

**Where the picture was** (left to right edge in source px; the ball's x):

| place | way | ball leaves | middle | visible again |
|---|---|---|---|---|
| D5 | `b-hare2s-prev` | 3419 to 5279, ball 5866 | 3317 to 5183 | 4043 to 5939 at the last place outside, ball 5925 |
| | with the choice | 3213 to 6026, ball 5866 | 3520 to 6321 | 4042 to 6800, ball 5925 |
| D13 | `b-hare2s-prev` | -208 to 2867, ball 3 | 434 to 3416 | 2706 to 4965, ball 20 |
| | with the choice | 671 to 3391, ball 3 | 1138 to 3805 | 1183 to 3856, ball 20 |
| L3 | `b-hare2s-prev` | -232 to 2812 | 2276 to 4030 | 2263 to 4043 when it is picked up, ball 545 |
| | with the choice | -232 to 2812 | 2227 to 4085 | 2159 to 4149, ball 545 |

"Hold where the ball left" is what is missing at L3 for both and at D13 for the plain way: the picture was at the right end, then went away before the ball came back. At D13 the confirming choice was not there when the ball left. At D5 the plain way was not there either.

## 2026-12-27 — Result: the disputed times settled as far as they can be read: live `b-hare2s-prev` has a loss over 8 s on each of the three games

Rules ca556b3e and 96158690, each committed before it was judged. MacBook, live path, b83572bd. The measure is the one Mark changed after counts had been read. Of 13 disputed times over 8 s one was judged by Mark's own answers, 12 by a reader who knew neither the way nor our camera.

**Losses of live `b-hare2s-prev`: agreed, Mark's and the reader's together (how many of 5 s or more, over 8 s, the longest)**

| game | agreed | by Mark's answers | by the reader | **together** | IF a visible ball out of play also stops the clock (open question; for no verdict) | still disputed |
|---|---|---|---|---|---|---|
| Fairport 05.30 | 0 | 3, 1, 14.2 s | 0 | **3, 1, 14.2 s** | 3, 1, 8.1 s | D6 (23.1 s), one of 5 to 8 s |
| Lakefront | 2, 1, 9.6 s | - | 0 | **2, 1, 9.6 s** | 1, 0, 8.0 s | two of 5 to 8 s |
| Fairport 05.28 | 1, 0, 6.0 s | - | 1, 1, 10.0 s or more | **2, 1, 10.0 s or more** | the same | D7, D8, D9, D12 (10.4, 20.5, 17.7, 11.2 s), four of 5 to 8 s |

| place | game | the reader's positions in the time | verdict |
|---|---|---|---|
| D1, D2, D3, D4 | Lakefront | 30 of 35, 14 of 20, 30 of 38, 21 of 21 | no loss: the ball is inside the picture at every sample |
| D5 | Fairport 05.30 | Mark's 11 answers with a place | **loss, 14.2 s**; 8.1 s with the clock stopped at his answers "out of play" |
| D6 | Fairport 05.30 | 27 of 55, one short of half | unreadable, stays disputed; inside at all 27. With the stop the reader only guesses at: 27 of 42, no loss |
| D7, D8, D12 | Fairport 05.28 | none | unreadable |
| D9 | Fairport 05.28 | 4 of 35 | unreadable |
| D10 | Fairport 05.28 | 20 of 27 | no loss: outside for 2.5 s |
| D11 | Fairport 05.28 | 15 of 19 | no loss |
| D13 | Fairport 05.28 | 15 of 15 | **loss, 10.0 s or more**: outside from the first frame the ball is visible again to the end of the reading, by 656 to 2929 px |

1. **"None over 8 s" fails on all three games.** With a yes to the open question it holds on Lakefront only; Fairport 05.30 is then on the line (8.1 s, answers one second apart), Fairport 05.28 fails.
2. **Most disputed times that could be read were no losses** (6 of the reader's 7): there the strong path, our stand-in for the ball, was wrong, not the camera.
3. *What play was doing.* L3 (Lakefront, 9.6 s): a goal kick is waited for. L4 (Lakefront, 8.0 s): open play. G5 (Fairport 05.28, 6.0 s): a long ball, then a stoppage. D13: a player has fetched the ball and stands for the throw-in. D5 (Fairport 05.30): Mark's answers say "out of play" for part of it. The two others by Mark's answers (Fairport 05.30, frames 39152 to 39252, 5.1 s, and 39600 to 39728, 6.5 s): nobody has described the play.
4. "At most 4" is not broken by what is confirmed. With what stays open it could be on Fairport 05.30 and 05.28.
5. *`-fill` (a late way), judged at the same places, which were not chosen for it:* the same verdicts at the reader's places, D13 included, and by Mark's answers 7.1 s and 13.6 s on Fairport 05.30. It is no way out.

*How good the reading is, in the reader's words:* source pixels, 5 to 15 off, read off resized crops. Not every sample was looked at: long runs of "not visible", "cannot tell" and a ball at rest stand on some of their frames. Four samples of D3 are filled from their neighbours. D7 and D8 are "cannot tell" throughout. No verdict changes without the weak reads, and none hangs on 15 px.

## 2026-12-27 — Result: `+window` on the live paths brings 6 to 12% more marks within 3 widths, nearly all of them far; for the players' figures only

Rule e06c9104. MacBook, b83572bd, live paths, the Hare's finds saved at the marks. Not a way; no path was chosen again and no camera planned, so nothing in the picture changes. `-fill` is a late way.

| game | way | within 3 widths | near | far | right | came within / left |
|---|---|---|---|---|---|---|
| Fairport 05.30 | `b-hare2s-prev` | 193 of 280 (68.9%) | 62 of 70 (89%) | 131 of 210 (62%) | 225 | |
| | with `+window` | 209 of 280 (74.6%) | 59 of 70 (84%) | 150 of 210 (71%) | 224 | 21 / 5 |
| | `b-hare1s-prev-fill` | 196 of 280 (70.0%) | 62 of 70 (89%) | 134 of 210 (64%) | 238 | |
| | with `+window` | 216 of 280 (77.1%) | 59 of 70 (84%) | 157 of 210 (75%) | 238 | 25 / 5 |
| Lakefront | `b-hare2s-prev` | 369 of 504 (73.2%) | 89 of 98 (91%) | 280 of 406 (69%) | 457 | |
| | with `+window` | 418 of 504 (82.9%) | 90 of 98 (92%) | 328 of 406 (81%) | 452 | 53 / 4 |
| | `b-hare1s-prev-fill` | 370 of 504 (73.4%) | 89 of 98 (91%) | 281 of 406 (69%) | 471 | |
| | with `+window` | 429 of 504 (85.1%) | 90 of 98 (92%) | 339 of 406 (83%) | 467 | 63 / 4 |
| Fairport 05.28 | `b-hare2s-prev` | 74 of 90 (82.2%) | 59 of 67 (88%) | 15 of 23 (65%) | 83 | |
| | with `+window` | 80 of 90 (88.9%) | 62 of 67 (93%) | 18 of 23 (78%) | 83 | 6 / 0 |
| | `b-hare1s-prev-fill` | 76 of 90 (84.4%) | 61 of 67 (91%) | 15 of 23 (65%) | 85 | |
| | with `+window` | 82 of 90 (91.1%) | 64 of 67 (96%) | 18 of 23 (78%) | 85 | 6 / 0 |

1. The gain is the same on Fairport 05.28, where `+window` had never been read.
2. Near marks on Fairport 05.30 lose 3 for both ways; elsewhere near marks gain.
3. Only marks between two looks can move: 134, 273 and 19 of them. The share between looks is that of the marks, not of the game's frames, of which 7 in 8 lie between looks.
4. It costs about 0.33 h a game by the standing constants, not timed.

## 2026-12-27 — Planned: the disputed times over 8 s of live `b-hare2s-prev`, settled by a reader. Written before one was read

Rule by the lead, 12:01 PM; the points marked * are details I settled. The measure is Mark's (0882bacd, 2b9909fc). In a disputed time the two references do not agree on where the ball is, so it was never counted as a loss.

- *Places:* every disputed time over 8 s of live `b-hare2s-prev` on Fairport 05.30, Lakefront and Fairport 05.28 with the clock stopped, 13 by the table; those that overlap are one place.
- *A person first:* where Mark has answered moments of a place on Fairport 05.30, it is judged by those answers and not sent to the reader.
- *The reader* knows neither the way nor our camera. At every 10th frame from 5 s before to 3 s after: the game ball's position in source pixels, "not visible" or "cannot tell". Also whether the game ball left the field out of sight, and when it can be seen again.
- *Judged* against the saved view of the live path at that frame. A confirmed loss is a stretch of 5 s or more, and likewise over 8 s, from the first to the last sample at which the reader's ball is outside the view, with no sample inside the view between them. "Cannot tell" neither extends nor breaks a stretch.
- *"Not visible" is treated as "cannot tell"*, unless the game ball is off the field and out of sight: then the clock is stopped, which ends a stretch, and it starts again from zero.*
- *Unreadable* is a place where fewer than half the samples carry a position. The samples meant are those of the disputed time itself, without the ones at which the clock is stopped.* It stays disputed and is named.
- *Every stretch counts by itself; one that overlaps an agreed time already counted is not counted twice.* One that runs to the edge of what was read is given as "at least".*
- *Result per game:* confirmed losses of 5 s or more and over 8 s, added to the agreed ones; unreadable places by name. The disputed times of 5 to 8 s are not read, so the number of times of 5 s or more stays a lower bound; "none over 8 s" is what this can settle.*
- *Added when the reader's samples had come and before they were judged (the lead):* the clock stops at D13 (frames 5578 to 5688 of the segment) and nowhere else. At D6 the reader only guesses that the ball went out; a second figure with a stop from 2435 to 2575 is printed there and used for no verdict. A sample marked as a weak read counts as a position; where a verdict would change without these, that is said. Four samples of D3 filled from their neighbours, the ball at rest, count.
- *The column for the open question* (a visible ball off the field and out of play stops the clock too) then also stops at D3 until 3118, at D11 until 2252, and at D5 while Mark's answers say "out of play".

## 2026-12-27 — Planned: `+window` on the live paths of the primary and the second, for the players' figures. Written before it was counted

DECISIONS (2026-12-27, "Not a way") asks for one extra pair of rows: within 3 ball widths near and far, with and without `+window`, for `b-hare2s-prev` and `b-hare1s-prev-fill`, on all three games.

- *What moves:* on the finished live paths, at marks between two looks only, the position goes to the Hare's surest find of 0.3 or more within 128 px (`between_looks.py`, sizes as they were on 2026-12-26). The finds are those saved at the marks. No path is chosen again, no camera planned.
- *Shown:* within 3 widths, all, near and far; right; marks that came within 3 widths and marks that left. Fairport 05.30 and Lakefront were read with `+window` on other ways before; Fairport 05.28 was not.
- *It decides nothing* about path, camera or the freeze, and passes or fails nothing. The cost is given by the standing constants, not timed.

## 2026-12-27 — Planned: the loss measure as Mark made it clear; the confirming choice opened once more by it; one more condition for the far crops; hours from the laptop's timing. Written before any of it was counted or read

**1. The far crops (02b3d41a): one condition added after that rule was committed, and before a count of it was read** (by the lead, 9:21 AM; two of the three games were counted by then, their tables unopened). The row also fails if it takes a game from 4 or fewer times of 5 s or more out of the picture, on which both references agree, to more than 4. It is not needed for the 8 hours any more, only as a step towards fewer. Its saving is given as the share of crops dropped times 0.70 s a look, the Hare's search on the laptop, reckoned from the timing.

**2. The loss measure, changed by Mark after counts had been read.** The words, 9:24 and 9:31 AM: "the "none over 8 seconds" should not include times where a ball has been kicked out of the view the camera (behind the camera, behind some cars on the edge of the field, etc.  The important thing in those cases is to hold where we think the restart will happen. Once the ball comes back near the field and is visible (player is holding it for a throw in, etc), we should pick that up and start counting agaib" and "we need to be sure that the GAME BALL was kicked off the field, somewhere that is not visible. Not a spare. And we have to be ready for play to start NEAR where the game ball left the field - this is not an exact location, there is a lot of leeway for throw-ins. This same exception applies to the 5 second rule."

- *The rule:* a time out of the picture does not run while the game ball, the one in play just before and not a spare, is off the field and out of sight in the recording. The clock stops at the last frame at which it is visible and starts again from zero at the first frame at which it is visible again near the field. "Cannot tell" is no exception. It holds for both lines: at most 4 times of 5 s or more a game, none over 8 s.
- *Who says so:* a reader who does not know the ways looks at the 14 places where both references agree in the live runs. Where a person has answered, that answer stands over the reader's.
- *A time that nobody has read is counted as before*, and named. The reader's places come from the live runs, so a time only another path has may be unread.
- *Printed:* the old count beside the new one, for live `b-hare2s-prev`, live `b-hare1s-prev-fill`, and `b-hare2s-prev` replayed with and without the confirming choice, on all three games. The same stops are applied to the disputed times.
- *Beside it, no gate:* at each restart, whether the ball is in the picture at the first look at or after the frame at which it is visible again, and at any look within 2 s of it. The ball is where the reader puts it, else at the strong path's place; with neither, "not known".
- Marks in the picture do not change: a mark is a ball that is seen.

*Added after the reader's first pass over the 14 places had come and before a count with it (the lead, 10:54 AM):*

- The clock stops only where the reader says, "sure" or "fairly", that the game ball left the field and went out of sight. That is L1 (Lakefront), F1 (Fairport 05.30) and G4 (Fairport 05.28). That the reader cannot tell whether the ball that comes back is the same one does not undo it.
- G4's ball is not seen again in what was read. The clock runs again from the end of the reading.
- A ball off the field that can be seen (L3, G2) is no exception. Whether a visible dead ball before a goal kick should be one is asked of Mark; until then it counts.
- Second passes over L3, G1, G3, G5, G7, G8 and two further places of the replays are under way. The result is given once, after them.
- *At a restart the ball is where the reader puts it, held there for the 2 s, never at the strong path's place;* without a place from the reader, "not known". This replaces what is said above.
- *After the second pass, before the count of it (the lead):* it adds no stop. The stops are L1, F1 and G4.
- *One more column, used for no verdict:* what the count would be if Mark says that a game ball which can be seen, but is off the field and out of play, stops the clock too. It then stops also at L3, G3, G2 and G7 (a goal), in frames of the segment 100 to 420, 4590 to 4735, 2055 to 2216 and 2038 to 2452. The answer selects a column; nothing is counted again after it.
- Named without changing a count, "reference not on the game ball": G7 (the top of a corner flag), and L1 and G2 (a spare ball for part of the time).

**3. The confirming choice on `b-hare2s-prev` (`-wary-field`), opened once more** (rule by the lead, 9:24 AM). It comes into the freeze only if, under this measure, it takes away a counted time over 8 s on some game, adds none on any, and has at most 2 fewer marks in the picture on each. Judged replay against replay. The same choosing on the live finds, which it does not change, is shown beside; if the two disagree, that is said. No other way that was dropped is opened again. Known before: by the old measure it has 2 against 3 such times on Lakefront, 1 against 1 on Fairport 05.30, 0 against 0 on Fairport 05.28.

**4. Hours from the timing, "timed on 2 minutes of video"**, beside the reckoned ones: 13,500 looks x (0.922 s first reading x this game's crops a look / the timed clip's + 0.169 s x tiles a look + 0.06 s second decode + 0.054 s for each choosing of a path) / 3600. `b-hare2s-prev` chooses one path, `-fill` two.

## 2026-12-27 — Result: the loss measure as Mark made it clear: `b-hare2s-prev` has one agreed time over 8 s left on three games. The confirming choice stays out

**The measure was changed by Mark after counts were read.** Rules 0882bacd, 2b9909fc and eeaf161e, each committed before its count. MacBook, count at b83572bd. Times of 5 s or more out of the picture on which both references agree: how many, over 8 s, the longest. The clock stops at three places, by a reader who did not know the ways: L1 (Lakefront), F1 (Fairport 05.30) and G4 (Fairport 05.28). `-fill` and the `-wary` rows are late ways. Nobody has left a time of the live candidates unread.

| game | way | before | **now** | IF Mark answers yes to the open question (a visible game ball off the field and out of play also stops the clock); for no verdict | disputed, now |
|---|---|---|---|---|---|
| Fairport 05.30 | `b-hare2s-prev`, live | 1, 1, 8.9 s | **0** | 0 | 7, 2, 23.1 s |
| | `b-hare1s-prev-fill`, live | 0 | **0** | 0 | 9, 6, 23.1 s (was 10) |
| | `b-hare2s-prev`, replay | 1, 1, 8.5 s | **0** | 0 | 9, 2, 23.1 s |
| | with the confirming choice, replay | 1, 1, 9.7 s | **0** | 0 | 6, 3, 15.4 s |
| | with the confirming choice, live | 1, 1, 9.3 s | **0** | 0 | 5, 2, 15.8 s |
| Lakefront | `b-hare2s-prev`, live | 3, 1, 9.6 s | **2, 1, 9.6 s** | 1, 0, 8.0 s | 6, 4, 19.3 s |
| | `b-hare1s-prev-fill`, live | 3, 2, 10.4 s | **3, 2, 10.4 s** | 2, 2, 10.4 s | 5, 3, 19.7 s |
| | `b-hare2s-prev`, replay | 4, 3, 10.0 s | **3, 2, 9.6 s** | 2, 1, 8.4 s | 9, 4, 19.7 s |
| | with the confirming choice, replay | 3, 2, 9.6 s | **3, 2, 9.6 s** | 2, 1, 8.4 s | 9, 4, 19.3 s |
| | with the confirming choice, live | 2, 1, 9.6 s | **2, 1, 9.6 s** | 1, 0, 8.0 s | 8, 4, 19.3 s |
| Fairport 05.28 | `b-hare2s-prev`, live | 1, 0, 6.0 s | **1, 0, 6.0 s** | 1, 0, 6.0 s | 11, 7, 20.5 s |
| | `b-hare1s-prev-fill`, live | 5, 0, 6.4 s | **4, 0, 6.4 s** | 3, 0, 6.4 s | 16, 8, 17.3 s |
| | `b-hare2s-prev`, replay | 3, 0, 8.0 s | **3, 0, 8.0 s** | 3, 0, 8.0 s | 10, 5, 17.7 s |
| | with the confirming choice, replay | 2, 0, 7.2 s | **2, 0, 7.2 s** | 2, 0, 7.2 s | 7, 5, 17.3 s |
| | with the confirming choice, live | 1, 0, 8.0 s | **1, 0, 8.0 s** | 1, 0, 8.0 s | 7, 5, 17.3 s |

G4's ball is not seen again in what was read; the clock runs again from the end of the reading.

1. **Agreed times only:** both candidates are within 4 a game on all three games. "None over 8 s" fails on Lakefront alone: once for `b-hare2s-prev` (L3, 9.6 s, a goal kick is waited for), twice for `-fill` (L2, 10.4 s; L4, 8.8 s). With a yes to the open question `b-hare2s-prev` meets both lines on all three games, `-fill` does not.
2. **The disputed times are not settled,** and hold more and longer ones: `b-hare2s-prev` live has 2, 4 and 7 over 8 s. The goal is therefore not shown to be met.
3. **The confirming choice does not come into the freeze.** Its rule asks that it takes away a counted time over 8 s on some game; it takes away none, in replay or live. The one it took away before, L1, is a ball that was out of sight. It adds none and loses no mark in the picture (replay 270, 492 and 90 against 269, 491 and 90; live 270, 493 and 90 against 269, 492 and 90), but live it is right at 6, 6 and 1 fewer marks (Fairport 05.30, Lakefront, Fairport 05.28).
4. **At the restart** (no gate), whether the ball is in the picture when it is visible again, and within 2 s: L1, `b-hare2s-prev` no / yes, `-fill` yes / yes; F1, no / no for both; G4, not known. At F1 the camera is not ready for the throw-in.

What play was doing, by the reader's words:

| place | seen in | play |
|---|---|---|
| L1 | `b-hare2s-prev` | throw-in; clock stopped; reference not on the game ball for part of it |
| L2 | `-fill` | free kick waited for |
| L3 | both | goal kick waited for |
| L4 | both | open play |
| F1 | `b-hare2s-prev` | throw-in; clock stopped |
| G1 | `-fill` | cannot tell; open play as a guess |
| G4 | `-fill` | ball out over the touchline; clock stopped |
| G5 | `b-hare2s-prev` | a long ball, then play stops; the ball cannot be told after that |
| G6 | `-fill` | kick-off waited for |
| G7 | `-fill` | after a goal; reference not on the game ball (the top of a corner flag) |
| G8 | `-fill` | open play, as a guess |

At G2, a place of `b-hare1s-prev` alone, the reference is on a spare ball for part of the time.

## 2026-12-27 — Result: the Hare can leave out the crops wholly beyond the outline: both candidates pass on all three games, for about 0.4 h a game

Rule of 02b3d41a; its last condition (no game from 4 or fewer agreed times of 5 s or more to over 4) was added after that rule was committed and before a count was read. MacBook, 59eb88f, beside the same ways with every crop. All rows are replays and late ones. Times out of the picture as before Mark's clarification: how many of 5 s or more on which both references agree, over 8 s, the longest.

| game | way | crops a look | in the picture | within 3 widths | both references agree | hours, reckoned | hours, timed |
|---|---|---|---|---|---|---|---|
| Fairport 05.30 | `b-hare2s-prev` | 300 | 269 of 280 (96.1%) | 194 | 1, 1, 8.5 s | 7.96 | 5.2 |
| | without the far crops | 253 | 269 of 280 (96.1%) | 193 | 1, 1, 9.3 s | 7.33 | 4.8 |
| | `b-hare1s-prev-fill` | 300 | 268 of 280 (95.7%) | 194 | 0, 0, 0 s | 7.80 | 4.9 |
| | without the far crops | 253 | 268 of 280 (95.7%) | 194 | 0, 0, 0 s | 7.17 | 4.5 |
| Lakefront | `b-hare2s-prev` | 315 | 491 of 504 (97.4%) | 365 | 4, 3, 10.0 s | 8.21 | 5.4 |
| | without the far crops | 271 | 491 of 504 (97.4%) | 365 | 4, 3, 10.0 s | 7.63 | 5.1 |
| | `b-hare1s-prev-fill` | 315 | 495 of 504 (98.2%) | 369 | 2, 2, 8.8 s | 8.04 | 5.1 |
| | without the far crops | 271 | 495 of 504 (98.2%) | 369 | 2, 2, 8.8 s | 7.46 | 4.7 |
| Fairport 05.28 | `b-hare2s-prev` | 344 | 90 of 90 (100%) | 73 | 3, 0, 8.0 s | 8.63 | 5.8 |
| | without the far crops | 297 | 90 of 90 (100%) | 73 | 3, 0, 8.0 s | 8.00 | 5.4 |
| | `b-hare1s-prev-fill` | 344 | 89 of 90 (98.9%) | 72 | 6, 0, 8.0 s | 8.44 | 5.5 |
| | without the far crops | 297 | 89 of 90 (98.9%) | 72 | 5, 0, 8.0 s | 7.82 | 5.1 |

1. **Passes everywhere**, though the strict reading was counted, which drops more finds than such a search would lose. The mild reading was not needed. `-fill` on Fairport 05.28 is over 4 with or without the far crops.
2. *Corrected later the same day: the timing held a single search for players over the whole picture; with the tiled search, which all counted paths used, every timed figure is about 0.64 h higher* (`b-hare2s-prev` 5.8, 6.1 and 6.4 h on Fairport 05.30, Lakefront and Fairport 05.28; `-fill` 5.5, 5.8 and 6.1). **Timed hours are from 2 minutes of video of Fairport 05.30** (300 crops a look), by the formula written down before (0882bacd). The rows without the far crops take off the share of crops dropped times 0.70 s a look, reckoned from that timing: 0.41, 0.37 and 0.36 h.
3. Reckoned and timed hours differ mostly outside the crops. For `b-hare2s-prev` on Fairport 05.30 the reckoning has 4.0 h for the crops and 4.0 h for all else; by the timing the first reading is 3.5 h and all else 1.7 h.
4. Not tried: a real search without these crops. It would need one before it is shipped.

## 2026-12-27 — Result: both candidates live on Fairport 05.28, which shaped neither: the choice stands. The confirming choice on `b-hare2s-prev` passes there too

MacBook, counts at f11f9e4, live finds from the 4070. 90 marks. `-fill` and every `-wary` row are late ways, made after Fairport 05.30 and Lakefront were read. Times out of the picture are counted as before Mark's clarification of the measure: how many of 5 s or more, over 8 s, the longest.

| way | in the picture | right | within 3 widths | both references agree | disputed | near the strong path |
|---|---|---|---|---|---|---|
| `b-hare2s-prev`, live | 90 of 90 (100%) | 83 of 90 (92.2%) | 74 of 90 (82.2%) | 1, 0, 6.0 s | 11, 7, 20.5 s | 63.3% |
| the same, replay | 90 of 90 (100%) | 81 of 90 (90.0%) | 73 of 90 (81.1%) | 3, 0, 8.0 s | 10, 5, 17.7 s | 61.7% |
| `b-hare1s-prev-fill`, live | 89 of 90 (98.9%) | 85 of 90 (94.4%) | 76 of 90 (84.4%) | 5, 0, 6.4 s | 16, 8, 17.3 s | 61.5% |
| the same, replay | 89 of 90 (98.9%) | 81 of 90 (90.0%) | 72 of 90 (80.0%) | 6, 0, 8.0 s | 16, 8, 17.3 s | 60.7% |
| `b-hare2s-prev-wary-field`, replay | 90 of 90 (100%) | - | 71 of 90 (78.9%) | 2, 0, 7.2 s | 7, 5, 17.3 s | - |

1. **Neither condition of the freeze choice is met** (DECISIONS, 2026-12-27): `-fill` is 1 mark below `b-hare2s-prev`, not more than 2, and has no more agreed times over 8 s; `b-hare2s-prev` has 90 of 90, not under 86. Primary and declared second stand.
2. **The replay is fair here too:** live and replay have the same marks in the picture for both; live is right at 2 more marks for `b-hare2s-prev` and 4 more for `-fill`.
3. By the old measure `-fill` has 5 agreed times of 5 s or more, above the line of 4; `b-hare2s-prev` has 1. The disputed times are not settled by anybody.
4. **The confirming choice on `b-hare2s-prev` passes the rule 0b6fea7f on all three games**, and on no other way without a centred tile. Its price here: 2 marks fewer within 3 widths, and the right player at the near marks 14 of 21 against 16.
5. The worker's own paths of the live runs of Lakefront, chosen apart from these, agree with mine to rounding.

## 2026-12-27 — Result: both candidates live on Lakefront and Fairport 05.30: the replay was fair. The confirming choice passes on `b-hare2s-prev` only, on two of three games

MacBook, fd8486ba, live finds from 20d57b4c (Lakefront, 05.30 `b-hare2s-prev`) and from the day before (05.30 `b-hare1s-prev`). The live search takes the Hare's saved finds in the scorer's order and runs Detector B on its own tiles. `b-hare1s-prev-fill` is a late way, made after both games had been read; it is made here from the live finds. No rule was set for this reading. Times are those of 5 s or more out of the picture: how many, over 8 s, the longest.

| way | game, marks | in the picture | right | within 3 widths | both agree | disputed | near the strong path |
|---|---|---|---|---|---|---|---|
| `b-hare1s-prev-fill` (late), replay | Lakefront, 504 | 495 (98.2%) | 468 | 369 | 2, 2, 8.8 s | 6, 3, 19.7 s | 73.9% |
| **live** | | 496 (98.4%) | 471 | 370 | 3, 2, 10.4 s | 5, 3, 19.7 s | 74.1% |
| replay | Fairport 05.30, 280 | 268 (95.7%) | 235 | 194 | 0, 0, 0 s | 10, 6, 23.1 s | 66.0% |
| **live** | | 266 (95.0%) | 238 | 196 | 0, 0, 0 s | 10, 6, 23.1 s | 66.7% |
| `b-hare2s-prev`, replay | Lakefront, 504 | 491 (97.4%) | 451 | 365 | 4, 3, 10.0 s | 9, 4, 19.7 s | 75.2% |
| **live** | | 492 (97.6%) | 457 | 369 | 3, 1, 9.6 s | 6, 4, 19.3 s | 75.4% |
| replay | Fairport 05.30, 280 | 269 (96.1%) | 227 | 194 | 1, 1, 8.5 s | 9, 2, 23.1 s | 66.8% |
| **live** | | 269 (96.1%) | 225 | 193 | 1, 1, 8.9 s | 7, 2, 23.1 s | 67.5% |
| `b-hare1s-prev`, replay | Lakefront, 504 | 488 (96.8%) | 438 | 355 | 4, 1, 8.4 s | 6, 4, 19.7 s | 70.6% |
| **live** | | 493 (97.8%) | 443 | 358 | 4, 0, 8.0 s | 6, 4, 19.7 s | 71.0% |
| replay | Fairport 05.30, 280 | 263 (93.9%) | 215 | 188 | 1, 1, 8.9 s | 8, 4, 22.7 s | 60.8% |
| **live** | | 263 (93.9%) | 217 | 188 | 1, 1, 8.9 s | 8, 4, 22.7 s | 62.0% |

By a person's places on Fairport 05.30 (12 of 20 moments, 100 places), live: confirmed times of 5 s or more, of them over 8 s: `b-hare1s-prev-fill` 2 and 1 (14 places in a row), `b-hare2s-prev` 3 and 0 (9 in a row, 8 s or more), `b-hare1s-prev` 2 and 1. Ten moments of each way are not answered yet.

1. *Fair.* Live minus replay in the picture: +1, -2, +1, 0, +5 and 0 marks; no interval lies wholly under zero. At 98% of the looks of Lakefront the live search and the replay have the same tiles. They part first at look 8832, at the same tiles, over a find of 0.32 at the edge of one. No marked ball that the replay finds is missed live, and 12 and 11 more are found, for the replay gives a find in the overlap of two tiles to one of them only.
2. *Both candidates have the ball in the picture at 95% of the marks on both games, live.* `b-hare1s-prev-fill` has it with nothing to spare on Fairport 05.30 (266 of 280, 266 needed).
3. *Neither meets the goal in times.* At most 4 are allowed and none over 8 s. The number holds where the references agree; the 8 s do not: `-fill` 2 on Lakefront and 1 by a person's places on 05.30, `b-hare2s-prev` 1 on each.
4. *Where they differ:* `-fill` follows the ball itself more often (right 471 and 238 against 457 and 225, and as often as Detector B alone, 460 and 237), `b-hare2s-prev` has fewer disputed times over 8 s on 05.30 (2 against 6). Hours, reckoned: 7.795 and 8.045 for `-fill`, 7.959 and 8.214 for `b-hare2s-prev`.

**The confirming choice (`-wary-field`), replays, by the rule of 0b6fea7f; all rows are late ways.** Fairport 05.28 is still to be counted.

| way | 05.30: in the picture | both agree | disputed | confirmed by a person, over 8 s | Lakefront: in the picture | both agree | disputed | by the rule |
|---|---|---|---|---|---|---|---|---|
| `b-hare2s-prev` | 269 of 280 | 1, 1, 8.5 s | 9, 2, 23.1 s | 2, 0 | 491 of 504 | 4, 3, 10.0 s | 9, 4, 19.7 s | |
| with it | 270 | 1, 1, 9.7 s | 6, 3, 15.4 s | 1, 0 | 492 | 3, 2, 9.6 s | 9, 4, 19.3 s | passes on these two |
| `b-hare3s-prev` | 272 | 1, 1, 8.5 s | 8, 1, 20.7 s | 1, 0 | 497 | 3, 2, 12.4 s | 7, 4, 19.3 s | |
| with it | 270 | 1, 1, 8.5 s | 6, 3, 8.9 s | 2, 0 | 494 | 4, 3, 16.4 s | 8, 4, 20.5 s | fails: one time more on Lakefront |
| `b-hare1s-prev-fill` | 268 | 0, 0, 0 s | 10, 6, 23.1 s | 2, 1 | 495 | 2, 2, 8.8 s | 6, 3, 19.7 s | |
| with it | 263 | 0, 0, 0 s | 12, 6, 23.1 s | 2, 1 | 495 | 2, 2, 8.8 s | 8, 5, 19.7 s | fails: 5 marks fewer on 05.30, no time fewer |
| `b-hare1s-prev` | 263 | 1, 1, 8.9 s | 8, 4, 22.7 s | 2, 1 | 488 | 4, 1, 8.4 s | 6, 4, 19.7 s | |
| with it | 266 | 2, 2, 22.3 s | 3, 2, 14.6 s | 1, 1 | 488 | 5, 2, 16.4 s | 7, 5, 20.5 s | fails: one time more on each |

One way of four passes, by one time. That it halves the confirmed long losses, as was written on the replays with a centred tile, is not found again.

## 2026-12-27 — Planned: the Hare without the crops that lie wholly beyond the outline, on `b-hare1s-prev-fill` and `b-hare2s-prev`. Written before a path was counted

The Hare searches every crop whose centre is near enough to the outline widened by 200 px. Some of these crops do not come within 100 px of the outline with any part: 47 of 300 on Fairport 05.30, 44 of 315 on Lakefront, 47 of 344 on Fairport 05.28, counted twice independently. Without them a look takes 14 to 16% fewer crops.

- *The rows:* the two ways that are candidates, from the Hare's finds without those crops, on Lakefront and Fairport 05.30, then on Fairport 05.28. The scorer's order and the Hare's own path are made again from the cut finds. Beside each row the same way with all crops, at fd8486ba.
- *Which finds go:* the saved finds do not say which crop gave them, and of two finds in overlapping crops one was kept. Only 489, 42 and 119 finds of a game lie in no crop that stays. That would be the mildest reading: a crop that stays may see such a ball only at its very edge. So every find goes that lies nearest to the centre of a dropped crop. This drops more than a real search without these crops would lose. If a game fails so, the mild reading is counted there too, and both are shown.
- *Passes* if on each game the way has at most 2 fewer marks in the picture and no more times over 8 s out of the picture on which both references agree.
- *Hours* are reckoned with the crops that are left. The rows are late ones: made after all three games had been read.
- *Against the lesson of the centred tile* (863d07d1): a crop that stays is the same crop as before, so what it finds does not change; only the finds of the dropped ones are in question.

## 2026-12-27 — Result: the mend in the chooser is kept by its rule, and helps one passage of Lakefront, on which it was made

By the rule of 863d07d1. MacBook, chooser 465042e8 (`--fixed-by-strength`), live finds of `b-hare1s-prev-keepc` from 54b34397. Times are those of 5 s or more out of the picture: how many, over 8 s, the longest. "Changed": places of the path that are other than without the mend.

| live run | in the picture | right | within 3 widths | both agree | disputed | near the strong path | looks changed |
|---|---|---|---|---|---|---|---|
| Lakefront, 504 marks, as it is | 476 (94.4%) | 423 | 344 | 5, 4, 17.6 s | 6, 4, 19.7 s | 70.5% | |
| with the mend | 476 (94.4%) | 430 | 351 | 5, 4, 17.6 s | 6, 4, 19.7 s | 70.7% | 121, in 20 places |
| Fairport 05.30, 280 marks, as it is | 264 (94.3%) | 231 | 196 | 3, 2, 9.7 s | 6, 3, 14.6 s | 63.4% | |
| with the mend | 265 (94.6%) | 231 | 197 | 3, 2, 9.7 s | 6, 3, 14.6 s | 63.4% | 22, in 2 places |
| Fairport 05.28, 90 marks, as it is | 89 (98.9%) | 84 | 76 | 7, 3, 28.1 s | 9, 5, 17.3 s | 58.8% | |
| with the mend | 89 (98.9%) | 84 | 76 | 7, 3, 28.1 s | 9, 5, 17.3 s | 59.0% | 278, in 37 places |

1. *Kept by the rule:* Lakefront +7 in right (at least 4 asked), no game worse in marks or times.
2. *Little evidence.* The interval by passages is 0 to +25.4: the marks come from too few passages to say more. The other two games show that it does no harm, not that it helps. It mends nothing in the picture's times, which are the goal.
3. *Not shown for ways without a centred tile.* The step deletes a ball at rest because a kept place is looked at again and again; ways that keep none may not need the mend. It has not been counted on them.
4. *The live run beside its replay is now read on all three games* (d5776548). On Fairport 05.30: replay 268 in the picture, 224 right, 187 within 3 widths, near the strong path 68.1%; live 264, 231, 196, 63.4%; without finds under 0.1 264, 230, 197, 62.8%. So live is within its interval of the replay at the marks there (picture -4, -12.1 to +5.5), and under the 266 the naming rule asks. The cut at 0.1 restores the replay on no game.

## 2026-12-27 — Result: the ways whose replay is fair, on three games, and the naming rule on them alone: no way meets it

The table was changed after the count, because the replay of the centred tile was found unfair (863d07d1). This is no fresh choice by a rule set beforehand: the rule is the third form (0ab174ca), read again on fewer rows whose numbers were known. Nothing was counted anew except the live rows. MacBook; `mined`'s finds; Fairport 05.30 and Lakefront at 0b2c4e8 (`-fill` at 322a621), Fairport 05.28 at f11f9e4; live finds from 54b34397, paths at 6d70f8b. Times are those of 5 s or more out of the picture: how many, over 8 s, the longest. The hours of the live rows are reckoned like all others, not timed.

**Fairport 05.30, 280 marks**

| way | in the picture | right | within 3 widths | near | far | both agree | disputed | hours |
|---|---|---|---|---|---|---|---|---|
| `b` | 270 (96.4%) | 237 | 198 | 62 of 70 | 136 of 210 | 4, 2, 11.8 s | 3, 1, 23.1 s | 32.808 |
| `b-hare1s-prev` | 263 (93.9%) | 215 | 188 | 63 of 70 | 125 of 210 | 1, 1, 8.9 s | 8, 4, 22.7 s | 7.457 |
| `b-hare2s-prev` | 269 (96.1%) | 227 | 194 | 62 of 70 | 132 of 210 | 1, 1, 8.5 s | 9, 2, 23.1 s | 7.959 |
| `b-hare3s-prev` | 272 (97.1%) | 227 | 197 | 62 of 70 | 135 of 210 | 1, 1, 8.5 s | 8, 1, 20.7 s | 8.417 |
| `b-hare6s-prev` | 270 (96.4%) | 232 | 195 | 61 of 70 | 134 of 210 | 3, 1, 9.3 s | 6, 1, 22.7 s | 9.636 |
| `b-hare2s-prev-2nd` | 262 (93.6%) | 186 | 154 | 54 of 70 | 100 of 210 | 3, 3, 15.4 s | 6, 2, 16.2 s | 5.493 |
| `b-hare3s-prev-2nd` | 260 (92.9%) | 192 | 156 | 54 of 70 | 102 of 210 | 1, 1, 9.7 s | 7, 1, 16.6 s | 5.734 |
| `b-hare2s-prev-2nd-twice` | 261 (93.2%) | 182 | 171 | 57 of 70 | 114 of 210 | 3, 3, 11.4 s | 4, 1, 10.1 s | 6.720 |
| `b-hare3s-prev-2nd-twice` | 260 (92.9%) | 190 | 178 | 57 of 70 | 121 of 210 | 1, 1, 8.9 s | 6, 1, 10.1 s | 6.991 |
| `b-hare1-prev` | 260 (92.9%) | 194 | 172 | 58 of 70 | 114 of 210 | 3, 3, 22.3 s | 6, 2, 22.7 s | 7.408 |
| `b-hare2-prev` | 267 (95.4%) | 213 | 187 | 62 of 70 | 125 of 210 | 3, 3, 15.4 s | 5, 3, 23.1 s | 7.915 |
| `b-hare3-prev` | 262 (93.6%) | 217 | 192 | 62 of 70 | 130 of 210 | 2, 2, 9.3 s | 7, 2, 23.1 s | 8.398 |
| `b-hare6-prev` | 269 (96.1%) | 224 | 193 | 61 of 70 | 132 of 210 | 4, 3, 9.7 s | 6, 1, 23.1 s | 9.722 |
| `b-hare1s-prev-fill` | 268 (95.7%) | 235 | 194 | 63 of 70 | 131 of 210 | 0, 0, 0.0 s | 10, 6, 23.1 s | 7.795 |
| `b-hare2s-prev-noplayers` | 269 (96.1%) | 227 | 196 | 63 of 70 | 133 of 210 | 3, 1, 9.7 s | 11, 5, 23.1 s | 7.162 |
| `b-hare1s-prev-keepc`, **live** | 264 (94.3%) | 231 | 196 | 63 of 70 | 133 of 210 | 3, 2, 9.7 s | 6, 3, 14.6 s | 7.897 |

**Lakefront, 504 marks**

| way | in the picture | right | within 3 widths | near | far | both agree | disputed | hours |
|---|---|---|---|---|---|---|---|---|
| `b` | 497 (98.6%) | 460 | 379 | 84 of 98 | 295 of 406 | 1, 1, 9.2 s | 4, 2, 11.2 s | 42.089 |
| `b-hare1s-prev` | 488 (96.8%) | 438 | 355 | 85 of 98 | 270 of 406 | 4, 1, 8.4 s | 6, 4, 19.7 s | 7.707 |
| `b-hare2s-prev` | 491 (97.4%) | 451 | 365 | 84 of 98 | 281 of 406 | 4, 3, 10.0 s | 9, 4, 19.7 s | 8.214 |
| `b-hare3s-prev` | 497 (98.6%) | 453 | 367 | 82 of 98 | 285 of 406 | 3, 2, 12.4 s | 7, 4, 19.3 s | 8.666 |
| `b-hare6s-prev` | 496 (98.4%) | 449 | 365 | 81 of 98 | 284 of 406 | 3, 2, 12.4 s | 6, 4, 19.3 s | 9.799 |
| `b-hare2s-prev-2nd` | 480 (95.2%) | 385 | 301 | 76 of 98 | 225 of 406 | 2, 1, 12.0 s | 7, 3, 37.3 s | 5.680 |
| `b-hare3s-prev-2nd` | 472 (93.7%) | 398 | 313 | 81 of 98 | 232 of 406 | 4, 1, 12.0 s | 5, 2, 19.7 s | 5.921 |
| `b-hare2s-prev-2nd-twice` | 478 (94.8%) | 392 | 372 | 78 of 98 | 294 of 406 | 4, 1, 11.6 s | 6, 2, 19.7 s | 7.021 |
| `b-hare3s-prev-2nd-twice` | 470 (93.3%) | 405 | 385 | 83 of 98 | 302 of 406 | 4, 1, 16.0 s | 3, 1, 19.7 s | 7.284 |
| `b-hare1-prev` | 479 (95.0%) | 399 | 318 | 74 of 98 | 244 of 406 | 11, 4, 29.7 s | 9, 5, 19.7 s | 7.713 |
| `b-hare2-prev` | 475 (94.2%) | 423 | 342 | 76 of 98 | 266 of 406 | 8, 4, 17.6 s | 9, 5, 19.7 s | 8.233 |
| `b-hare3-prev` | 484 (96.0%) | 445 | 358 | 79 of 98 | 279 of 406 | 3, 0, 8.0 s | 8, 5, 19.3 s | 8.710 |
| `b-hare6-prev` | 489 (97.0%) | 443 | 360 | 76 of 98 | 284 of 406 | 0, 0, 0.0 s | 6, 4, 19.7 s | 9.972 |
| `b-hare1s-prev-fill` | 495 (98.2%) | 468 | 369 | 86 of 98 | 283 of 406 | 2, 2, 8.8 s | 6, 3, 19.7 s | 8.045 |
| `b-hare2s-prev-noplayers` | 490 (97.2%) | 457 | 372 | 90 of 98 | 282 of 406 | 8, 5, 20.9 s | 10, 4, 20.9 s | 7.418 |
| `b-hare1s-prev-keepc`, **live** | 476 (94.4%) | 423 | 344 | 78 of 98 | 266 of 406 | 5, 4, 17.6 s | 6, 4, 19.7 s | 8.103 |

**Fairport 05.28, 90 marks**

| way | in the picture | right | within 3 widths | near | far | both agree | disputed | hours |
|---|---|---|---|---|---|---|---|---|
| `b` | 89 (98.9%) | 87 | 78 | 62 of 67 | 16 of 23 | 3, 1, 8.8 s | 6, 3, 12.0 s | 42.089 |
| `b-hare1s-prev` | 89 (98.9%) | 77 | 70 | 56 of 67 | 14 of 23 | 6, 3, 16.1 s | 10, 5, 17.3 s | 8.107 |
| `b-hare2s-prev` | 90 (100.0%) | 81 | 73 | 59 of 67 | 14 of 23 | 3, 0, 8.0 s | 10, 5, 17.7 s | 8.626 |
| `b-hare3s-prev` | 90 (100.0%) | 84 | 75 | 61 of 67 | 14 of 23 | 1, 0, 6.0 s | 12, 6, 17.7 s | 9.084 |
| `b-hare2s-prev-2nd` | 89 (98.9%) | 74 | 61 | 50 of 67 | 11 of 23 | 7, 2, 16.1 s | 11, 6, 14.0 s | 5.842 |
| `b-hare1-prev` | 88 (97.8%) | 77 | 71 | 57 of 67 | 14 of 23 | 8, 2, 10.0 s | 12, 5, 13.2 s | 8.131 |
| `b-hare2-prev` | 89 (98.9%) | 81 | 73 | 59 of 67 | 14 of 23 | 8, 4, 15.7 s | 10, 4, 17.3 s | 8.663 |
| `b-hare3-prev` | 90 (100.0%) | 84 | 76 | 61 of 67 | 15 of 23 | 5, 1, 11.6 s | 11, 5, 12.0 s | 9.158 |
| `b-hare1s-prev-keepc`, **live** | 89 (98.9%) | 84 | 76 | 61 of 67 | 15 of 23 | 7, 3, 28.1 s | 9, 5, 17.3 s | 8.496 |

**The name, three things side by side.**

| | named | meets the rule | second, of the late ways |
|---|---|---|---|
| as it stood, all rows | `b-hare3s-prev-keepc-2nd-twice`, by step 4 (none met it) | no | none |
| voided | every row with `-keepc`: its replay fills the centred tile with finds of the grid's tiles, and live Detector B does not see the same there | | |
| rows with a fair replay | **no qualifier**; first in the order of step 4 is `b-hare1s-prev` (263 of 280, 266 needed) | no | `b-hare2s-prev-noplayers` |

`b-hare2s-prev` misses it by hours on Lakefront (8.214, under 8.00 needed), the challenger `b-hare2s-prev-2nd` by 4 marks on Fairport 05.30. `b-hare2s-prev-noplayers` meets it (269 and 490; 7.162 and 7.418 h) and misses the goal in times on Lakefront: 8 on which both references agree, 5 of them over 8 s. So a choice from here is one of judgement on live runs, not of this rule.

1. `b-hare1s-prev-fill` has no centred tile and belongs in the table: 268 and 495 in the picture, 235 and 468 right (`b` 237 and 460), agreed times 0 and 2, at 7.795 and 8.045 h. It misses the rule by 0.045 h on Lakefront. It is a late way, not counted on Fairport 05.28, and by a person's places on 05.30 it has 2 confirmed times, 1 of them over 8 s.
2. *How fair is fair.* These ways look only at tiles of the grid the saved search looked at. One difference is left: the saved search kept the best 12 finds of the whole field, a live look keeps 12 of its own tiles, so weak finds are missing from the replay. A live run of `b-hare2s-prev` will show what that is worth.
3. *The tile whose centre is nearest the last find* is what `-prev` takes already (`Grid.holding`, "nearest", in the replay and in the live program). There is no such row to add.
4. *The finds missing in the centred tile* (0.2 or more, only in the replay, in the centred tile and in no other): 925 on Lakefront, 1,177 on 05.28, 750 on 05.30, at looks with both tiles. They are weak ones, median 0.27 against 0.40 for those both have; 91, 118 and 58 have 0.5 or more. They come from all over the grid (32 to 35 tiles) and from the middle of its tiles, 120 to 141 px from the edge at the median. In the centred tile they lie nearer its edge: 101, 127 and 124 px at the median, against 176, 234 and 229 for those both have; under 56 px 30%, 24% and 27%, against 7%, 5% and 5%. On a marked ball: 7, 0 and 0, of 49, 17 and 24 that both have there. So they are mostly not the ball at a mark; the 16 marks that putting them back brings back (863d07d1) must come through the looks around them.

## 2026-12-27 — Planned: the remedy on the ways without a centred tile, `b-hare2s-prev` and `b-hare3s-prev`. Written before it was built

The replay of a centred tile was found to read too good (863d07d1), so the results of `-wary-field-kept` on `b-hare1s-prev-keepc` are withdrawn until measured again. This is that measurement, on ways whose tiles are all of the grid the saved search looked at.

- *The rows:* `b-hare2s-prev-wary-field` and `b-hare3s-prev-wary-field`. "Kept" cannot exist here: these ways keep no place, Detector B's best find of a look only gives the tile for the next one. What is left is the choosing: a weak find (under 0.3) after a restart or a break over 1 s, and every find outside the outline under 0.5, must be confirmed as in 9f3c8378, with the same numbers. The finds are those of the way itself, so nothing changes in a live search.
- *Games:* Fairport 05.30, Lakefront, Fairport 05.28. The remedy's numbers were shaped on the first two. Beside each row the way itself, and on 05.30 the moments by a person's places (18557694).
- *Better than the way itself* if, on Fairport 05.30 and Lakefront, it has fewer times of 5 s or more out of the picture on which both references agree on at least one game and more on neither, none over 8 s added, and at most 2 fewer marks in the picture on each; and on 05.28 no more such times, none over 8 s added, and at most 1 mark fewer. By a person's places: no more confirmed times.
- *For the naming rule* they are late rows: a declared second at most.

*Added the same day, before any of these rows was counted:* the filled way, `b-hare1s-prev-fill`, is a candidate now and joins them.

- *Fairport 05.28:* `b-hare1s-prev-fill` is counted there for the first time, like the other ways on that game; it names nothing.
- *`b-hare1s-prev-wary-field-fill`:* the choosing above on `b-hare1s-prev`, and then its gaps, those left by finds not taken up among them, filled from the Hare's own path as in `-fill`. The filling path is chosen as ever, without the remedy, so a thing the remedy refused can come back if the Hare's path goes through it. It is judged against `b-hare1s-prev-fill` by the rule above. `b-hare1s-prev-wary-field` is counted because the filled way is made from it; it is shown beside `b-hare1s-prev`.
- *Late:* `-fill` was made after Fairport 05.30 and Lakefront had been read, and so were all rows here. Every table says so.

## 2026-12-27 — Planned: a mend in the chooser: a strong find is deleted as a fixed thing only among strong ones. Written before it was built

Before it chooses, the chooser deletes what stays at one spot: finds within 8.6 px that come back for 60 s or more, in a tenth of the looks or more, with no gap over 45 s, from a score of 0.05 on. A live search looks at a kept place at every look, so weak finds there make a "fixed thing" in which a ball lying still is deleted with them.

- *The mend:* finds of 0.5 or more (`CLEAR`) are looked at by the same step without the weaker ones, and deleted only if they alone make a fixed thing. Weaker finds are deleted as before.
- *Read on* the live finds of Lakefront, Fairport 05.28 and 05.30, `b-hare1s-prev-keepc`, against the live run as it is.
- *Kept if* Lakefront has at least 4 marks more in the picture or in right, and on no game there are more than 1 fewer marks in the picture or in right, more times of 5 s or more out of the picture on which both references agree, or more of them over 8 s. Known before: on Lakefront the step deletes the ball at 6 of the 35 marks lost, all of one passage, so the mend was made on Lakefront.

## 2026-12-27 — Result: what makes live Lakefront worse than its replay: the finds in the centred tile, not their scores. The replays of all `-keepc` ways read too good

By the rule of ec7fbbb9. MacBook, 6d70f8b, live finds from 54b34397, saved players. The control gave the replay's path at every mark.

| finds given to the chooser, Lakefront, 504 marks | in the picture | right | within 3 widths | both references agree | disputed | within 60 px of the strong path |
|---|---|---|---|---|---|---|
| replay, and control | 498 | 458 | 368 | 4, 2, 17.6 s | 6, 4, 19.3 s | 73.8% |
| live as it is | 476 | 423 | 344 | 5, 4, 17.6 s | 6, 4, 19.7 s | 70.5% |
| live without finds under 0.1 | 482 | 426 | 343 | 4, 3, 17.6 s | 6, 4, 19.7 s | 70.3% |
| live finds, the replay's values | 484 | 434 | 352 | 5, 4, 17.6 s | 6, 4, 19.7 s | 71.6% |
| the replay's finds, live values | 487 | 453 | 366 | 4, 2, 17.6 s | 6, 4, 19.7 s | 72.5% |
| live finds, and those only the replay has | 478 | 435 | 356 | 5, 3, 17.6 s | 6, 4, 19.3 s | 72.2% |

**Verdict.** Which finds are there carries the gap: undoing that alone brings back 11 of the 22 marks in the picture (11 needed, just at the line) and 30 of the 35 right (18 needed). Undoing the values alone brings back 8 and 11: it does not. Near the ball (60 px) only the replay's path is at 35 marks in 12 passages; with the replay's finds and live values all 35 are back.

1. *What the live search lacks.* 1,497 finds of 0.2 or more only the replay has: 933 lie in the live run's centred tile and nowhere else, 160 in its tile of the grid, 404 in no tile of it. The replay fills the centred tile with finds of the fixed grid's tiles; Detector B, given a tile cut there, does not see the same. Fairport 05.28: 1,180 of 2,187, Fairport 05.30: 774 of 1,238. This limit was written down when `-keepc` was made and is now measured. Putting the missing finds back brings back 16 of the 35 marks.
2. *What it has too much.* The rest of the marks do not come back that way: finds only the live run has stand against them. At 6, one passage, the chooser deletes the ball as a fixed thing (2,466 finds deleted live, 1,136 in the replay); at 8 the finds under 0.1 are to blame.
3. *Ruled out over all looks, three games:* the same object twice (no pair within 10 px; 9 pairs of 0.3 or more within 20 px on Lakefront, 18 in the replay); more finds of 0.1 to 0.3 (12,574 against 12,907 on Lakefront); look spacing and frame numbers (the same); places off (median 0, also in tiles at the picture's edge). Other scores for the same find are there (1,848 of 10,044 by more than 0.1, as often up as down) and are the smaller part.
4. *What it means for the tables.* Every way with `-keepc` has this in its replay: the favourite, the remedy, the name. The challenger `b-hare2s-prev-2nd` and the other ways without a centred tile look only at tiles of the grid, which the saved search looked at too.
5. *Size,* live minus replay: Lakefront -22 of 504 in the picture (-44.0 to -2.3) and -35 right (-56.5 to -13.5); Fairport 05.28 0 and -1 of 90; Fairport 05.30 +7 right of 280 (0 to +16.4), in the picture still to be read. So it goes both ways, and a replay does not tell which.

**Fairport 05.28 without the finds under 0.1** (rule 47e5c99c): in the picture 89, right 84, within 3 widths 76 of 90, both agree 8, 2, 28.1 s, disputed 9, 6, 17.3 s, 58.9% within 60 px of the strong path. The replay has 64.8% and 7, 1: the cut does not restore it, here as on Lakefront.

## 2026-12-27 — Planned: what makes the path of live Lakefront worse than its replay's. Written before a swapped path was chosen

Live Lakefront (`b-hare1s-prev-keepc`) has the ball in the picture at 476 of 504 marks, its replay at 498; leaving out the finds under 0.1 gives 482. The ball is among the finds at 376 marks in both. Counted over all looks before this was written: the frame numbers are the same; places are the same (median 0, also in tiles at the picture's edge); there are not more finds of 0.1 to 0.3 (12,574 live, 12,907 in the replay); no find is there twice (none within 10 px, 9 pairs of 0.3 or more within 20 px against 18). What does differ: of 10,044 finds of 0.2 or more that both have, 1,848 have a score more than 0.1 apart, as often higher as lower, and each has finds of its own (30,203 live, 24,403 of them under 0.1; 8,307 in the replay).

Four paths on Lakefront, chosen in the same way, from finds put together of the two. A find is the same one within 6 px.

- *control:* the replay's finds through this same route. It must give the replay's path, or the rest is not read.
- *live finds, replay's values:* what live has; where the replay has the same find, its place, score and width.
- *replay's finds, live values:* the other way round.
- *both:* the live finds with their values, and those only the replay has.

*Read as:* the live run is 22 marks short in the picture and 35 in right. A difference carries the gap if undoing it alone brings back at least half of both (11 and 18). If the values and the finds each bring back less, or if the replay's finds with live values lose as much as the live run, it is the chooser that tips over at small changes, and the mend belongs there. No way comes of this and no name.

## 2026-12-27 — Planned: the live run of Fairport 05.28 without its finds under 0.1. Written before the path was chosen

A check of the live program against the replay, not a new way: it gives no row to the naming rule. The live file's finds under 0.1 are left out, everything else stays, and the path is chosen as both were (`clip_path.py`, the saved players at every 4th look). Live, live with the cut and the replay stand side by side at the 90 marks and over the looks in play.

- *The cut restores the replay* if the path is within 60 px of the strong path at no less than 1 point under the replay's share (64.8%, so 63.8% or more), there are no more than 7 times of 5 s or more out of the picture on which both references agree and no more than 1 of them over 8 s, and no more than 1 mark fewer than the replay is in the picture. Then a floor of 0.1 is proposed for the live search.
- *If not*, the replays read too good on this game, by the differences between the live run as it is and the replay.
- Beside it, for Fairport 05.30: how many finds the chooser got from the live run and from the replay, in all and under 0.1.

*Added before any path of this check was chosen:* Lakefront and Fairport 05.30 as well, Lakefront first, then 05.28, then 05.30. By the same rule on each game, against that game's own replay: the share within 60 px of the strong path no less than 1 point under the replay's, no more agreed times and no more of them over 8 s than in the replay, at most 1 mark fewer in the picture. On these two the path of the live run as it is is chosen too. What was known of them: live Lakefront is right at 423 of 504 marks and within 3 widths at 344, its replay at 458 and 368; live 05.30 is right at 231 of 280, its replay at 224. Finds of 0.05 to 0.1, live and replay: 05.28 51,429 and 823, 05.30 33,604 and 8,058, Lakefront 28,131 and 5,804. No floor is proposed from this check alone: a floor changes the choices of a live run and so its tiles, which only a live run shows.

## 2026-12-27 — Result: a live run of `b-hare1s-prev-keepc` on Fairport 05.28 beside its replay from saved finds: the same at the marks, further from the strong path between them

The search ran live on the recording (54b34397, a laptop with an RTX 4070, 12,423 looks, 2.0 tiles a look), its path was chosen on the MacBook at 6d70f8b as the replay's was (f11f9e4). The players are the saved ones in both, so this tests the search for the ball and not the one for players. No rule was written for it. The 90 marks were counted first; the rest of the table was added after they showed no difference while the two paths lay apart at many looks.

| | replay | live | live minus replay |
|---|---|---|---|
| in the picture | 89 of 90 | 89 of 90 | 0 |
| right | 85 | 84 | -1 (-3.4 to 0) |
| within 3 widths | 75 | 76 | +1 (0 to +3.5) |
| times of 5 s or more out of the picture, both references agree | 7, 1, 10.8 s | 7, 3, 28.1 s | |
| disputed | 10, 8, 20.5 s | 9, 5, 17.3 s | |
| out of the picture in all | 316 s | 318 s | +2 s |
| within 60 px of the strong path, of 11,761 looks in play | 7,619 (64.8%) | 6,913 (58.8%) | -706 |
| stretches of 5 s or more away from the strong path | 62, 587 s | 71, 639 s | +9, +52 s |

1. The replay stands for the live run in marks and in how many times the camera leaves the ball. It does not in how long they last: 3 agreed times over 8 s against 1. One of them, at 30120, is 20.5 s and disputed in the replay.
2. Where both have a place (9,792 looks) they are within 60 px of each other at 7,616 (77.8%).
3. The two did not get the same finds. The live run keeps up to 12 finds a look from its tiles, down to 0.05; the saved search kept 12 a frame of the whole field. Finds of 0.05 or more: 81,214 live, 23,974 in the replay; of 0.1 or more 29,785 and 23,151; of 0.2 or more 12,267 and 12,266.
4. So nearly all of the extra finds are weaker than 0.1. That they are what draws the path away is likely and not tested.

## 2026-12-27 — Planned: both layouts of wide strips are counted, 384/64 and 512/128. Written while 384/64 was running, before a number of it was read

The Hare's search in wide strips exists in two layouts, with 384 px high strips over 64 px and with 512 px over 128 px. Both are counted on Fairport 05.30 and Lakefront, so the second does not depend on how the first comes out: if both pass, the choice is between the faster and the safer one, and the laptop's own timing decides.

- *Rule:* the one of 5c157b24, unchanged, for each layout: `b-hare1s-prev-keepc` on the strips' finds has, on each game, at most 2 fewer marks in the picture than on the crops' finds, and no more times of 5 s or more out of the picture on which both references agree, none over 8 s added. The paired differences in right and within 3 widths stand beside it.
- `-wary-field-kept` is counted on the same finds in the same count, and read by the same rule against itself on the crops' finds, only where the layout passes.
- *Hours:* the count's own formula does not hold for strips. They are reckoned from the crops' hours with the layout's measured ratio on a GTX 1060's computer, on the processor (about 1.4 times as fast for 384/64, 1.1 times for 512/128), and named as such. Neither ratio is known for the laptop's graphics chip.
- Rows on strips are late ones: a declared second at most, never the name.

## 2026-12-27 — Result: the remedy in fewer hours: neither without a search for players nor with the Hare at every second look is it as good

**Withdrawn 2026-12-27.** These rows, the times confirmed by a person's places among them, were read on replays of a centred tile, which read too good (863d07d1). The remedy is measured again on ways without one.

By the rule of c729e8dc. MacBook, one count of all rows at c366f8a. `-wary-field-kept` came out as at f11f9e4 in every column but the hours, whose measured part (the repeated choosing) moves them by 0.004 h: 7.998 there and 8.002 here on Fairport 05.30, so that way lies on the line of 8 hours and not on one side of it. Late rows, made after both games were read. "Times" are times of 5 s or more out of the picture: how many, over 8 s, the longest.

| way, after `b-hare1s-prev-keepc-wary-field-kept` | Fairport 05.30: in the picture | both references agree | disputed | Lakefront: in the picture | both references agree | disputed | hours |
|---|---|---|---|---|---|---|---|
| itself (replay too good, not for judging) | 267 of 280 | 1, 1, 9.3 s | 6, 2, 20.3 s | 496 of 504 | 2, 2, 17.6 s | 7, 4, 19.7 s | 8.002 / 8.170 |
| `-noplayers` (replay too good, not for judging) | 266 | 4, 1, 9.3 s | 12, 6, 15.8 s | 482 | 7, 4, 20.5 s | 14, 7, 20.9 s | 7.211 / 7.384 |
| `-noplayers-line` (replay too good, not for judging) | 268 | 4, 1, 9.7 s | 12, 5, 20.7 s | 481 | 6, 4, 20.1 s | 11, 6, 20.9 s | 7.204 / 7.369 |
| `-2nd-lost` (replay too good, not for judging) | 262 | 3, 3, 15.4 s | 7, 3, 14.6 s | 475 | 3, 2, 8.8 s | 7, 3, 20.9 s | 6.325 / 6.037 |

**Verdict.** `-noplayers-line` loses 15 marks in the picture on Lakefront and has 4 and 6 agreed times against 1 and 2: not as good. It is under 8 h with 95% of the marks in the picture on both games (266 and 479 needed), so by the third form of the naming rule it is a possible second; it misses the goal in times. `-2nd-lost` loses 5 and 21 marks, has 3 agreed times on each game against 1 and 2, and is under 95% on both: not as good.

By a person's places on Fairport 05.30, first part (10 of 20 moments open): confirmed 5 s, over 8 s, the longest, places in view of 100: itself 2, 0, 8 s or more, 77; `-noplayers` 4, 1, 12 s, 65; `-noplayers-line` 3, 1, 10 s, 68; `-2nd-lost` 2, 0, 8 s, 75. Times outside the list, which nobody has looked at: 0, 3, 5 and 1.

1. Paired with the way itself, Fairport 05.30 and Lakefront. In the picture: `-noplayers-line` +1 (-13.6 to +12.3), -15 (-33.7 to +2.4); `-2nd-lost` -5 (-15.4 to +2.2), -21 (-41.9 to -2.5). Right (223 and 451): `-noplayers-line` +4 (-1.2 to +8.7), -8 (-21.9 to +4.0); `-2nd-lost` -10 (-17.9 to 0), -37 (-60.1 to -14.2).
2. Within 3 widths: itself 190 and 365 (near 62 of 70 and 88 of 98, far 128 of 210 and 277 of 406); `-noplayers-line` 194 and 361 (64, 130; 86, 275); `-2nd-lost` 179 and 339 (62, 117; 87, 252). Right player, near and far: 34 of 38 and 46 of 73, Lakefront 64 of 66 and 93 of 127; 35, 45, 60, 94; 33, 42, 62, 87.
3. Marks lost from the picture: `-noplayers-line` 6 and 17, 2 and 3 of them outside the outline; `-2nd-lost` 6 and 21, 1 and 3 outside. Longest run of marks out: itself 2 (1.4 s) and 3 (0.4 s); `-noplayers-line` 6 (6.1 s) and 6 (8.0 s); `-2nd-lost` 4 (4.1 s) and 11 (7.6 s).
4. The Hare of `-2nd-lost` searched at 64% and 56% of the looks: 1,202 and 594 looks more than every second.
5. So the search for players is worth its 0.8 h to the camera, with the remedy as without it: the path does not get worse on Fairport 05.30, the camera leaves the ball two to four times as often.

## 2026-12-27 — Result: Fairport 05.28, which shaped neither: `-wary-field-kept` is better by its rule there too; no way meets the goal in times out of the picture

**Withdrawn 2026-12-27.** These rows, the times confirmed by a person's places among them, were read on replays of a centred tile, which read too good (863d07d1). The remedy is measured again on ways without one.

MacBook, one count at f11f9e4, table at f11f9e4. The game confirms and names nothing. It has 90 marks in play in 25 passages, 6 of them outside the outline: the ball in the picture says little here (86 of 90 needed, every way has 88 or more). The Hare's order is by weights fitted on the other two games. "Times" are times of 5 s or more out of the picture: how many, over 8 s, the longest.

| way | in the picture | both references agree | disputed | right | within 3 widths | near | far | right player near, far | hours |
|---|---|---|---|---|---|---|---|---|---|
| `b-hare3s-prev-keepc-2nd-twice` (the name) (replay too good, not for judging) | 89 of 90 | 7, 5, 11.6 s | 13, 5, 17.7 s | 83 | 76 | 60 of 67 | 16 of 23 | 19 of 21, 4 of 8 | 7.744 |
| `b-hare2s-prev-2nd` (the challenger) | 89 | 7, 2, 16.1 s | 11, 6, 14.0 s | 74 | 61 | 50 | 11 | 15, 2 | 5.842 |
| `b-hare1s-prev-keepc` (replay too good, not for judging) | 89 | 7, 1, 10.8 s | 10, 8, 20.5 s | 85 | 75 | 61 | 14 | 18, 4 | 8.496 |
| `b-hare1s-prev-keepc-wary-field-kept` (replay too good, not for judging) | 89 | 6, 0, 7.6 s | 10, 5, 16.5 s | 82 | 73 | 59 | 14 | 16, 4 | 8.581 |
| `b` | 89 | 3, 1, 8.8 s | 6, 3, 12.0 s | 87 | 78 | 62 | 16 | 19, 4 | 42.089 |

**Verdict by the rule of the remedy rows** (9f3c8378), here on a game that shaped nothing of it: fewer agreed times (6 against 7), none over 8 s (1 before), no mark lost from the picture: better, by little. Of the five it is the only one without an agreed time over 8 s; of the base ways counted along with them `b-hare2s-prev` (3, 0, 8.0 s; 8.6 h) and `b-hare3s-prev` (1, 0, 6.0 s; 9.1 h) have none either and fewer agreed times, at more hours. The goal, at most 4 times and none over 8 s, is missed: 6 agreed ones, and 5 disputed ones over 8 s.

1. The remedy costs positions: right -3 (-8.4 to 0; none gained, 3 lost), within 3 widths -2 (-6.8 to 0). The same direction as on Lakefront (-7).
2. The name is under 8 h and has 5 agreed times over 8 s, the most of the five. The challenger is behind the name in right by 9 (-16.2 to -3.4) and within 3 widths by 15 (-23.0 to -7.5): at every mark it is in the picture, its position is not.
3. With the Hare at every look all ways are over 8 h here: this game has 344 crops a look, against 300 and 315.
4. The remedy: chosen again 13 times, 914 finds taken off, finds outside the outline on the path 2,262 before and 1,903 after, looks without a find 2,580 and 3,033. The kept place was confirmed 108 times, dropped 264 times, held back in its tile 1,226 times.
5. No person has looked at the times of this game. By a person's places on Fairport 05.30 "agreed" times were real where they could be judged and "disputed" ones mostly not.

## 2026-12-27 — Planned: the remedy in fewer hours: without a search for players (`-wary-field-kept-noplayers-line`), and with the Hare at every second look (`-wary-field-kept-2nd-lost`), on `b-hare1s-prev-keepc`. Written before a count of either, and before Fairport 05.28 was read

`-wary-field-kept` is better for the picture by its rule on Fairport 05.30 and Lakefront, and sits at 8.00 and 8.17 h. It is the part to keep; the hours are the part still over. Both rows are late ones, made after both games were read: a declared second at most, not the name.

**`-wary-field-kept-noplayers-line`.** The finds, the tiles and the repeated choosing of `-wary-field-kept`. No search for players, so nothing is charged for a place far from them, and the finds taken off can be others. In a gap the camera follows the straight line of `-line`; at a half's end without a find behind it stays at the last place, as in `-noplayers-line`.

**`-wary-field-kept-2nd-lost`.** The Hare searches at every second look, and also at a look between if at the look before Detector B had no find of 0.2 or more in the tiles it looked at, the tile of a candidate among them. A find in doubt is a find here too: the words are those of `-2nd-lost`.

- *Order:* at every second look the scorer's, made from those looks alone; at the looks between the Hare's own, as in `-2nd-lost`.
- *Confirmation:* only finds of the Hare at looks it really made count, for the path and for the kept place. So of the three looks behind a find in doubt one or two have a Hare to agree with, and fewer finds will be confirmed. The path gets the Hare's finds of exactly these looks from a file the search writes.
- *Hours:* from the looks the Hare really made. The players stay at every 4th look.

**Judged** each against `-wary-field-kept` of the same count: "as good" only if on each game it has no more than 2 fewer marks in the picture, and no more times of 5 s or more out of it on which both references agree, with none over 8 s added among them. Beside it the moments by a person's places, and every column the other rows had: the disputed times, the paired differences, the marks lost inside and outside the outline, near and far, the right player, the longest run of marks out, the hours unrounded; for the second the share of the Hare's looks.

**Order:** Fairport 05.28, the strips, then these two in one count of both games. If the strips pass their rule for the picture (5c157b24), `-wary-field-kept` is counted on their finds as well, by the same rule against itself on the crops' finds, and its hours are given with the strips' measured time in place of the crops'.

## 2026-12-26 — Result: a find in doubt must be confirmed: `-wary-field-kept` is better by the rule on both games, `-wary` and `-wary-kept` are not, by one mark

**Withdrawn 2026-12-27.** These rows, the times confirmed by a person's places among them, were read on replays of a centred tile, which read too good (863d07d1). The remedy is measured again on ways without one.

By the rules of 19cff054, 731f5b43 and 9f3c8378. MacBook, one count of all rows at f11f9e4 (code a6c0082a). **All three were designed after the times out of the picture on these two games had been read, and the 0.5 and the outline of the third were read from their marks: these games cannot confirm them. Fairport 05.28 and the unseen game are the test.** Late rows. "Times" are times of 5 s or more out of the picture: how many, over 8 s, the longest.

| way | Fairport 05.30: in the picture | both references agree | disputed | Lakefront: in the picture | both references agree | disputed | hours |
|---|---|---|---|---|---|---|---|
| `b-hare1s-prev-keepc` (replay too good, not for judging) | 268 of 280 | 3, 1, 9.3 s | 8, 2, 23.1 s | 498 of 504 | 4, 2, 17.6 s | 6, 4, 19.3 s | 7.897 / 8.103 |
| `-wary` (replay too good, not for judging) | 270 | 1, 1, 9.3 s | 7, 2, 22.7 s | 495 | 4, 2, 17.6 s | 6, 4, 19.3 s | 7.940 / 8.138 |
| `-wary-kept` (replay too good, not for judging) | 270 | 2, 1, 9.3 s | 7, 2, 19.9 s | 495 | 4, 2, 17.6 s | 6, 4, 19.3 s | 7.977 / 8.157 |
| `-wary-field-kept` (replay too good, not for judging) | 267 | 1, 1, 9.3 s | 6, 2, 20.3 s | 496 | 2, 2, 17.6 s | 7, 4, 19.7 s | 7.998 / 8.167 |

**Verdict.** `-wary-field-kept` has fewer agreed times on both games (1 against 3, 2 against 4) and loses 1 and 2 marks in the picture: better. `-wary` and `-wary-kept` have as many agreed times as before on Lakefront, with as many over 8 s, and lose 3 marks there: not better. The goal, at most 4 times and none over 8 s, is met by none; one agreed time over 8 s stays on Fairport 05.30 and two on Lakefront. All are over 8 hours on Lakefront, as the way itself.

By a person's places on Fairport 05.30, first part (10 of 20 moments still open):

| way | confirmed 5 s | over 8 s | longest | in the picture, of 100 places |
|---|---|---|---|---|
| `b-hare1s-prev-keepc` (replay too good, not for judging) | 4 | 1 | 10 s or more | 53 |
| `-wary` (replay too good, not for judging) | 2 | 0 | 8 s or more | 76 |
| `-wary-kept` (replay too good, not for judging) | 2 | 1 | 9 s or more | 77 |
| `-wary-field-kept` (replay too good, not for judging) | 2 | 0 | 8 s or more | 77 |

1. Paired with the way itself, Fairport 05.30 and Lakefront. In the picture: `-wary` +2 (0 to +5.0), -3 (-13.9 to +2.8); `-wary-kept` +2 (-2.5 to +5.9), -3 (-13.9 to +2.8); `-wary-field-kept` -1 (-8.3 to +3.8), -2 (-8.7 to +3.0). Right (224 and 458): +1, +1; +3, +1; -1 (-9.1 to +5.6), -7 (-24.7 to +4.0).
2. What was feared: marks in play outside the outline (59 and 99) that were in the picture and are not after: `-wary` and `-wary-kept` 0 and 4, `-wary-field-kept` 0 and 3. The 4 are one passage of about 1 s, the 3 another. In all, `-wary-field-kept` loses 3 marks inside the outline on Fairport 05.30.
3. The agreed times that stay out have as few or as many looks without a place as before: none of them has only become a time without a path. `-wary-kept` has a new one on Fairport 05.30 (63392, 7.3 s) where there was a disputed one. Some disputed ones have: `-wary-field-kept` has no position at 30 of 62 looks of the longest on Fairport 05.30 (16 before), and a new disputed time on Lakefront (76512, 7.6 s, no position in all of it).
4. Within 3 widths (near of 70 and 98, far of 210 and 406): `-wary` 189 and 369 (62, 127; 87, 282), `-wary-kept` 191 and 370 (62, 129; 87, 283), `-wary-field-kept` 190 and 365 (62, 128; 88, 277), the way itself 187 and 368 (62, 125; 86, 282). Right player: 34 of 38 near for all, far 47, 47, 46 and 47 of 73; Lakefront near 64, 64, 64 and 63 of 66, far 94, 94, 93 and 94 of 127. Longest run of marks out: 2 (1.4 s) for all; Lakefront 4 (1.2 s), 4 (1.2 s), 3 (0.4 s) and 2 (0.4 s).
5. Chosen again 12 to 23 times, 37 to 65 s. Finds taken off, Fairport 05.30 and Lakefront: `-wary` 560 and 256, `-wary-kept` 567 and 203, `-wary-field-kept` 1,069 and 532; looks without a find 2,129 to 2,315, 2,312 and 2,496 on Fairport 05.30. Weak finds a linked step of over 280 px away that pass: 107 to 173 a game. The kept place of `-wary-field-kept` was confirmed 78 and 120 times, held back in its tile 723 and 1,019 times; that of `-wary-kept` confirmed 19 and 5 times, moved by a weak find in the tile 997 and 887 times (357 and 286 without the Hare).

## 2026-12-26 — Result: another place for the camera in the gaps brings marks into the picture, not fewer long times out of it (`-line`, `-mid`, `-noplayers-line`): none is better by the rule

By the rules of b18b2b1d and fd113443. MacBook, counts at 84797a9 (Fairport 05.30, `-line` and `-mid`) and dc14252 (all others), table by bbdcc63d. The paths are those of `b-hare1s-prev-keepc`, or of `-noplayers`: only the camera differs. All are late rows, made after both games were read. "Times" are times of 5 s or more out of the picture: how many, over 8 s, the longest.

| way | Fairport 05.30: in the picture | both references agree | disputed | Lakefront: in the picture | both references agree | disputed | hours |
|---|---|---|---|---|---|---|---|
| `b-hare1s-prev-keepc` (as now) (replay too good, not for judging) | 268 of 280 | 3, 1, 9.3 s | 8, 2, 23.1 s | 498 of 504 | 4, 2, 17.6 s | 6, 4, 19.3 s | 7.897 / 8.103 |
| `-line` (replay too good, not for judging) | 273 of 280 | 4, 1, 9.3 s | 9, 2, 23.1 s | 500 of 504 | 4, 2, 16.4 s | 7, 4, 19.3 s | 7.897 / 8.103 |
| `-mid` (replay too good, not for judging) | 272 of 280 | 4, 1, 9.3 s | 9, 2, 23.1 s | 500 of 504 | 4, 2, 16.0 s | 6, 4, 19.3 s | 7.897 / 8.103 |
| `-noplayers` (replay too good, not for judging) | 266 of 280 | 7, 2, 9.3 s | 12, 5, 23.1 s | 488 of 504 | 6, 4, 21.3 s | 10, 6, 20.9 s | 7.100 / 7.306 |
| `-noplayers-line` (replay too good, not for judging) | 272 of 280 | 9, 2, 9.7 s | 11, 5, 23.1 s | 486 of 504 | 6, 4, 21.3 s | 11, 7, 20.9 s | 7.100 / 7.306 |

**Verdict:** `-line` and `-mid` have no fewer marks in the picture on either game, but not fewer agreed times on either (4 against 3, 4 against 4). `-noplayers-line` has 12 fewer marks in the picture than `b-hare1s-prev-keepc` on Lakefront and two to three times the agreed times on Fairport 05.30. None is better.

1. Marks in the picture, paired: `-line` +5 (+1.1 to +10.3; 5 gained, none lost) and +2 (-1.8 to +6.0); `-mid` +4 (+1.0 to +7.6) and +2 (0 to +4.6); `-noplayers-line` against `-noplayers` +6 (+0.9 to +13.8) and -2 (-9.6 to +3.4).
2. The long times stay because the path in them is on a wrong thing, not in a gap: `-line` gives the camera a place at 406 and 546 looks (210 and 230 of them held before) and changes none of the longest ones but 17.6 to 16.4 s.
3. By a person's places (Fairport 05.30, first part, 10 of 20 moments open) all five rows have the same 4 confirmed moments, 1 over 8 s, the longest 10 s or more. `-line` and `-mid` have 2 agreed or disputed times outside the list, `-noplayers` 6 and `-noplayers-line` 8: those nobody has looked at.
4. Longest run of marks out: 2 (1.4 s) and 1 for `-line` and `-mid`; 2 (1.4 s) and 6 (8.0 s) for `-noplayers-line`, against 5 (1.6 s) on Lakefront without the line.
5. Right, within 3 widths, near and far and the right player are those of the way itself: 187 of 280 within 3 widths (near 62 of 70, far 125 of 210), right player 34 of 38 and 47 of 73; Lakefront 368 of 504 (86 of 98, 282 of 406), 63 of 66 and 94 of 127. `-noplayers`: 190 of 280 (63 and 127), 35 of 38 and 44 of 73; 368 of 504 (87 and 281), 61 of 66 and 95 of 127.

## 2026-12-26 — Planned: a find outside the field's outline must be confirmed wherever it stands (`-wary-field-kept`), on `b-hare1s-prev-keepc`. Written before a count of it, and before `-wary` and `-wary-kept` were counted

**Known beforehand.** The two new things in this row, 0.5 and the outline as the border, were read from the marks of these two games after their times out of the picture had been seen. Detector B's finds at the frames of marks in play, and how many of them are the marked ball:

| score | outside, Fairport 05.30 | outside, Lakefront | inside, Fairport 05.30 | inside, Lakefront |
|---|---|---|---|---|
| under 0.3 | 19 of 409 | 26 of 1,098 | 39 of 302 | 50 of 385 |
| 0.3 to 0.5 | 4 of 78 | 13 of 257 | 21 of 63 | 42 of 122 |
| 0.5 or more | 15 of 43 | 51 of 138 | 163 of 192 | 328 of 347 |

About one mark in eight lies outside the outline, mostly balls in the air and at restarts, so this row can lose real balls there. It cannot be confirmed by these two games; Fairport 05.28 and the unseen game are its test. A late row: a declared second at most, not the name.

**The rule: as `-wary-kept`, and in addition**

- *In doubt* is also every find of Detector B on the path that lies outside the outline, the outline itself without a margin, and scores under 0.5, wherever it stands in the path and however it is linked. One of 0.5 or more passes as today.
- *Confirmed* is such a find by the same test, two of the next three looks joined to it by links and one of the Hare's best 12 within 60 px at one or more of them, and if the place has moved by more than one width of the ball from the find to the last of those looks. The width is the one expected at the find; where the outline gives none, the one at the nearest point of the outline.
- *The looks that confirm a find outside are confirmed with it.* Without that every run outside would be taken away from its end, two looks at a time, since its last finds have nothing behind them.
- *Not confirmed* means taken off the chooser's list and the path chosen again, as in `-wary`, in place of a price just above a miss.
- *The kept place.* A find outside under 0.5 does not move it, not even from within the kept tile. It can be the candidate, and is confirmed as in `-wary-kept` if it has also moved by more than a width of the ball since it was first seen. A candidate that is seen first within the kept tile costs no tile of its own: it is looked for among the finds of the tiles looked at. If a look has several finds, the best one that may move the place does.

**What it does not reach:** a person walking or a ball on another field moves too, and passes if the Hare sees it; a ball at rest outside the outline before a restart is taken off. A path that hops between two things at rest outside also counts as moved.

(Changed after an independent review of the code, before a count: the last sentence.)

**Judged and printed** as the other two rows: "better" only if on each game it has fewer times of 5 s or more on which both references agree, or as many with fewer over 8 s, and loses no more than 2 marks in the picture. Beside it the moments judged by a person's places. **What could go wrong, printed:** the marks in play outside the outline that were in the picture before and are not after.

**Order:** behind `-wary` and `-wary-kept`, ahead of Fairport 05.28.

## 2026-12-26 — Result, first part: the times out of the picture on Fairport 05.30 judged by places a person set (118 of 202 pictures, 12 of 20 moments)

By the rule of 18557694, committed before the answers were opened. MacBook, counts at 0b2c4e8 (`-fill` 322a621), scoring at bbdcc63d. 100 pictures have a place, 14 are "not visible", 4 have play stopped. One answer was set aside after the file was opened: the first picture of moment 1 has a ball 2,415 px wide, a slip of the hand; it is taken as not answered. Eight moments have no answer yet and two too few, so the counts can only grow. The pictures were chosen where one of four ways was thought to be lost: a loss outside the list is not seen.

| way | confirmed 5 s | over 8 s | longest, pictures in a row | refuted or shorter | not yet answered | stand-in, same moments: times, over 8 s, longest |
|---|---|---|---|---|---|---|
| `b-hare1s-prev-keepc` (replay too good, not for judging) | 4 | 1 | 11 (10 s or more) | 6 | 10 | 11, 3, 23.1 s |
| `b-hare3s-prev-keepc-2nd-twice` (replay too good, not for judging) | 2 | 0 | 7 (6 s or more) | 8 | 10 | 10, 3, 12.2 s |
| `b-hare2s-prev-2nd` | 2 | 0 | 8 (7 s or more) | 8 | 10 | 9, 5, 16.2 s |
| `b-hare1s-prev-fill` | 2 | 1 | 14 (13 s or more) | 8 | 10 | 10, 6, 23.1 s |
| `b` | 1 | 0 | 6 (5 s or more) | 9 | 10 | 5, 2, 23.1 s |
| the strong path itself | 4 | 1 | 10 (9 s or more) | 6 | 10 | - |

The stand-in's labels against the person, the times of the first five ways:

| way | both agree: confirmed, refuted, open | disputed: confirmed, refuted, open |
|---|---|---|
| `b-hare1s-prev-keepc` (replay too good, not for judging) | 2, 0, 1 | 1, 2, 5 |
| `b-hare3s-prev-keepc-2nd-twice` (replay too good, not for judging) | 1, 0, 3 | 0, 2, 4 |
| `b-hare2s-prev-2nd` | 1, 0, 2 | 1, 2, 3 |
| `b-hare1s-prev-fill` | 0, 0, 0 | 2, 3, 5 |
| `b` | 0, 0, 2 | 0, 2, 1 |
| together (ways share moments) | 4, 0, 8 | 4, 11, 18 |

1. `b-hare1s-prev-keepc` has 4 confirmed moments with 10 of 20 still open, one of them over 8 s. It is at the limit of 4 already, and over the limit of none above 8 s.
2. "Both agree" was right each time it could be judged; "disputed" was wrong in 11 of 15. Neither is the ball: one of the 4 confirmed moments of `b-hare1s-prev-keepc` (moment 1) is not among its times by the stand-in, because the strong path was off the ball there too. In 4 of the 10 judged moments the strong path's own camera had lost the ball for 5 s or more.
3. `b-hare1s-prev-fill` had no "both agree" time on this game and has 2 confirmed ones, one of them the longest of all. Its count by the stand-in was too kind.

Diagnosis, no mark of the goal. These pictures are harder than the marks in play and are not pooled with them. Distance of the path from the place, in widths of the ball:

| way | in the picture | within 1 | 1 to 3 | 3 to 10 | over 10 | no position |
|---|---|---|---|---|---|---|
| `b-hare1s-prev-keepc` (replay too good, not for judging) | 53 of 100 | 11 | 4 | 1 | 38 | 46 |
| `b-hare3s-prev-keepc-2nd-twice` (replay too good, not for judging) | 72 of 100 | 14 | 1 | 2 | 31 | 52 |
| `b-hare2s-prev-2nd` | 75 of 100 | 13 | 1 | 1 | 17 | 68 |
| `b-hare1s-prev-fill` | 57 of 100 | 14 | 4 | 4 | 76 | 2 |
| `b` | 87 of 100 | 17 | 10 | 7 | 43 | 23 |
| the strong path | 69 of 100 | 18 | 9 | 11 | 54 | 8 |

## 2026-12-26 — Planned: the times out of the picture judged by places a person set. Written before the file with the answers was opened

A person was shown one picture a second through the moments of `stretches-1` and set the ball's place. 119 of the 202 pictures of Fairport 05.30 are answered: 90 with the ball seen, 11 with the ball hidden behind someone and its place given, 14 not visible, 4 with play stopped. The rest and Lakefront come later; the same table is made again then.

**What is counted, for `b-hare1s-prev-keepc`, `b-hare3s-prev-keepc-2nd-twice`, `b-hare2s-prev-2nd`, `b-hare1s-prev-fill`, Detector B alone, and every remedy row once it is counted.**

1. *In view or not.* At each picture with a place (seen or hidden) it is asked whether the place lies in what the way's camera shows at that very frame: the outline of the view that the marks are judged by (`name_way.view_edge`).
2. *A run* is pictures in a row, one second apart, with the ball outside the view. A picture with the ball in view, a stopped play, an unanswered picture or a step of more than 1.5 s ends it. A picture "not visible" neither ends it nor adds to it; how many lie in each moment is printed.
3. *Seconds of a run.* n pictures show the ball out for at least n - 1 s, and for less than n + 1. So **confirmed 5 s** is 6 or more in a row, **confirmed over 8 s** 10 or more. Exactly 5 in a row can be a time of a little over 5 s; such moments are named as "4 to 6 s" and not counted as confirmed.
4. *A moment*, for each way: confirmed; "4 to 6 s"; "refuted or shorter"; or "not yet answered" if fewer than 6 of its pictures have a place, unless a run of 6 is there. A moment is the stretch of pictures that belong together in the list; it is made of the times of up to four ways.
5. *For each way:* confirmed moments of 5 s and of over 8 s and the longest, beside the stand-in's count over the same moments, that is the way's own times of 5 s or more that touch one of them.
6. *The stand-in's labels.* Each of those times of a way is set against the person's answer for that way in that moment: how many times "both references agree" were confirmed, and how many "disputed" ones, with those refuted and those not yet answered.
7. *Diagnosis, no mark of the goal:* at the pictures with a place, how far the way's path is from it in widths of the ball: within 1, 1 to 3, 3 to 10, over 10, no position.

**Limits, said beforehand.** The pictures were chosen where one of four ways was thought to be lost. They are harder than the marks in play and are not pooled with them, and no share of them is a share of the game. A real loss outside the list is not seen, of these four ways or, more so, of a row made later: a new row can only be shown to lose the ball less in these moments, not that it does not lose it elsewhere. The answers do not enter the labels of the games and shape no way. Names are not given by this table.

## 2026-12-26 — Planned: a weak find must be confirmed before the path takes it up (`-wary`), and before the kept place moves to it (`-wary-kept`), on `b-hare1s-prev-keepc`. Written before a count of either

**Known beforehand.** Both ways were made after the times out of the picture on these two games had been read one by one. In those times the path is mostly on something else (145 of 210 s) and less often without a place (65 s); in six of them the wrong finds score 0.14 to 0.25, in two 0.5 and more, which neither way touches. The strong path is not the truth: two disputed times are contradicted by human marks. Fairport 05.28 and the unseen game are the test. Late rows: they can be a declared second, not the name. The new numbers are 0.3, "two of the next three", the break of 1 s, and three looks of waiting. They were set before a count, but 0.3 with the scores of those wrong finds known: it lies just above them. So Fairport 05.30 and Lakefront cannot confirm these ways, only show whether they do what they were made for.

**`-wary`: the chooser alone.** Detector B's finds and tiles are exactly those of `b-hare1s-prev-keepc`.

- *In doubt* is a find of the path under 0.3 that the path comes to by a restart, that is without a link of the chooser to the find before it, or more than 1 s after that find. The first find of the path is one too.
- *Confirmed* is such a find if at two or more of the next three looks the path is on a find that a row of links joins to it, and at one or more of those looks one of the Hare's best 12 finds lies within 60 px of the path's place. The Hare's order is the scorer's, the one that points the tiles.
- *How it is done:* the path is chosen, every find in doubt that is not confirmed is taken off the chooser's list, and the path is chosen again, until none is left. If some are left after 100 times the count fails. After a find that goes, the ones linked behind it are looked at in turn as if the path came to each afresh, and go too, up to the first one that is 0.3 or more or confirmed. A price just above a miss would do nearly the same; taken off, a find cannot serve as a bridge between two others either.
- The looks after half-time confirm nothing before it. So a find in doubt in the last two looks of a half goes.
- Only the choice of finds is done again, not the camera, which is planned once and does in the new holes what it does today. The time of the repeated choosing is measured against a whole choosing and is in the hours in that proportion.
- *What it does not reach:* the link limit is wide, 90 degrees a second, about 1,600 px from one look to the next. A weak find so near is "linked" and passes. How many such steps of more than half a tile there are is printed.

**`-wary-kept`: the same, and the kept place waits too.** The kept place is moved during the search, when there is no path yet, so the words are those of the search.

- The best find of a look in the tiles looked at moves the kept place at once if it is 0.3 or more, or if it lies within the kept tile, as today.
- A weaker one outside the kept tile, or any weaker one while no place is kept, becomes the *candidate*. For up to three looks Detector B looks at a tile centred on the candidate as well as at the kept one. The best find of the floor's 0.2 or more in the candidate's tile is the candidate's next place.
- The candidate is confirmed, and the kept place moves to its last place, as soon as it has been found at two of these looks, at one or more of them with one of the Hare's best 12 within 60 px. After three looks without that it is dropped, and a new one may begin at the next look. A find of 0.3 or more anywhere ends the wait and is the kept place. Weak finds within the kept tile go on moving the kept place meanwhile. There is one candidate at a time.
- So a weak wrong thing inside the kept tile can still carry the place along, less than half a tile a look. How often the place moves so, and how often without one of the Hare's best 12 near, is printed. "Found again" is here "in the candidate's tile", since there is no path yet whose links could say it.
- The extra tile is counted at every look it is used, and is in the hours. The path is then chosen as in `-wary`.

(Changed at 9:35 PM after an independent review of the rule and the code, before a count: the sentence on 0.3, half-time, the failing count in place of an end after 20 times, and what is printed.)

**Judged**, each against `b-hare1s-prev-keepc` of the same count, on the times of 5 s or more out of the picture on which both references agree (3 on Fairport 05.30, 4 on Lakefront). A way is "better" only if on each game it has fewer of them, or as many with fewer over 8 s, and loses no more than 2 marks in the picture. Printed: these times and the disputed ones apart, those over 8 s, the longest, the marks in the picture, the longest run of marks out, the marks right with the paired difference, near and far within 3 widths, the right player, the hours unrounded.

**What could go wrong is printed beside it.** For `-wary`: agreed times still out of the picture in which the wrong path has only become no path. For `-wary-kept`: marks that were in the picture before and are not after, such as a long ball the kept place did not follow.

**Order:** the camera rows and `-noplayers-line`; `-wary` and `-wary-kept`; Fairport 05.28 for the name, the challenger, `b-hare1s-prev-keepc` and whichever of these is better; `-2nd-lost` only if time is left. The strips go in between when their finds are there.

## 2026-12-26 — Planned: without a search for players, with the straight line over the camera's gaps (`b-hare1s-prev-keepc-noplayers-line`). Written after both games were read, before its count and before any count of `-line`

Without players the path holds, and the camera, which turns to the middle of the picture in a gap, does not (entry below). The line needs no players. So the two are put together: the same finds, tiles and hours as `b-hare1s-prev-keepc-noplayers` (about 7.1 and 7.3 h), the camera as `-line`.

- *Flag:* a late row. It can be second, never the name. `-line` and `-mid` are late rows too.
- *Judged* by the camera rule against `b-hare1s-prev-keepc` as it is: no fewer marks in the picture on both games, fewer times of 5 s or more out of it on which both references agree, none over 8 s added.
- *Printed:* every column that row has, the picture with its exact counts, the hours unrounded.
- *A gap with no find after it, at the end of a half:* the camera stays at the last place until the half ends, with the lowest sureness of a gap (0.3); before the first find of a half it stands at that first place. Players are what it would turn to otherwise, and there are none. `-line` and `-mid` with players keep to what was ruled: there the camera does as now. In the first count of those two (84797a94) a held place at the end of a half would have been dropped by mistake; neither game has one, their halves begin and end on a find but for one look, so the numbers are not touched.
- *Order:* after the count of `-line` and `-mid` on Fairport 05.30, before Fairport 05.28.

## 2026-12-26 — Result: without a search for players `b-hare1s-prev-keepc` has the ball in the picture at 95% of the marks on both games within 8 hours, but its camera leaves the ball about twice as often

By the rule of 0cd483e9. MacBook, counts at a44fa23, table by f044dade. Both ways were added after both games were read: these two are the only ways of the table under 8 h that reach the target, and by the third form `b-hare1s-prev-keepc-noplayers`, the faster, is second; it is not the name. Fairport 05.30 is on the line exactly (266 of 266 needed).

| way | game | in the picture | out of it 5 s or more, both agree: times, over 8 s, longest | the same, disputed | seconds out in all | most marks in a row out | within 3 widths, near | far | hours |
|---|---|---|---|---|---|---|---|---|---|
| `b-hare1s-prev-keepc` (replay too good, not for judging) | Fairport 05.30 | 268/280 (95.7%) | 3, 1, 9.3 s | 8, 2, 23.1 s | 207 | 2 (1.4 s) | 62/70 (89%) | 125/210 (60%) | 7.90 |
| `b-hare1s-prev-keepc-noplayers` (replay too good, not for judging) | | 266/280 (95.0%) | 7, 2, 9.3 s | 12, 5, 23.1 s | 277 | 3 (0.4 s) | 63/70 (90%) | 127/210 (60%) | 7.1 |
| `b-hare1s-prev-keepc` (replay too good, not for judging) | Lakefront | 498/504 (98.8%) | 4, 2, 17.6 s | 6, 4, 19.3 s | 198 | 2 (0.4 s) | 86/98 (88%) | 282/406 (69%) | 8.10 |
| `b-hare1s-prev-keepc-noplayers` (replay too good, not for judging) | | 488/504 (96.8%) | 6, 4, 21.3 s | 10, 6, 20.9 s | 280 | 5 (1.6 s) | 87/98 (89%) | 281/406 (69%) | 7.3 |
| `b-hare2s-prev` | Fairport 05.30 | 269/280 (96.1%) | 1, 1, 8.5 s | 9, 2, 23.1 s | 170 | 2 (1.4 s) | 62/70 (89%) | 132/210 (63%) | 7.96 |
| `b-hare2s-prev-noplayers` | | 269/280 (96.1%) | 3, 1, 9.7 s | 11, 5, 23.1 s | 223 | 3 (0.4 s) | 63/70 (90%) | 133/210 (63%) | 7.2 |
| `b-hare2s-prev` | Lakefront | 491/504 (97.4%) | 4, 3, 10.0 s | 9, 4, 19.7 s | 191 | 7 (28.0 s) | 84/98 (86%) | 281/406 (69%) | 8.21 |
| `b-hare2s-prev-noplayers` | | 490/504 (97.2%) | 8, 5, 20.9 s | 10, 4, 20.9 s | 260 | 6 (1.4 s) | 90/98 (92%) | 282/406 (69%) | 7.4 |

Paired differences, without players less with players (95% interval, over passages):

| way | game | in the picture | right | within 3 widths |
|---|---|---|---|---|
| `b-hare1s-prev-keepc` (replay too good, not for judging) | Fairport 05.30 | -2 (-8 to +4) | +1 (-6 to +7) | +3 (-4 to +9) |
| | Lakefront | -10 (-27 to +2) | -2 (-17 to +9) | 0 (-14 to +11) |
| `b-hare2s-prev` | Fairport 05.30 | 0 (-6 to +6) | 0 (-8 to +7) | +2 (-5 to +8) |
| | Lakefront | -1 (-9 to +5) | +6 (+1 to +14) | +7 (+1 to +16) |

1. The path does not need the players: right and within 3 widths are level or better on both games.
2. The camera does. The times out of the picture on which both references agree go from 3 and 4 to 7 and 6, over the limit of 4 on both games, and the seconds out from 207 and 198 to 277 and 280.
3. Without players the camera turns to the middle of the picture when there is no ball. The marks see little of that, since they lie at single moments; the seconds do.

## 2026-12-26 — Result: how often the ball leaves the picture for 5 seconds, near and far, and the right player (both games)

By the rule of 276f2f85, committed before the second reference was read against any time. MacBook, counts at 0b2c4e8 (`-fill` at 322a621, its cameras made again at a44fa23), table by f044dade. The ball's place is the strong path's, a stand-in; "both agree" means that at half or more of the looks a second reference has a find within 60 px of it. The lines of 85% near and 70% far for "within 3 widths" were set after the tables were seen. The rest of the table is as before; nothing here names a way.

1. No way meets "at most 4 times, none over 8 s" on both games with the times both references agree on; Detector B alone does not either (4 times with 2 over 8 s, and 1 with 1).
2. `b-hare1s-prev-keepc`: 3 times with 1 over 8 s (9.3 s), and 4 times with 2 over 8 s (10.8 and 17.6 s). It is within 4 on both games; the length fails.
3. `b-hare1s-prev-fill`: none on Fairport 05.30, 2 on Lakefront (8.4 and 8.8 s): the fewest of all ways. Part of that is the line between the two kinds: one time on Fairport 05.30 has 44% agreement for this way and 56% for the unfilled one. Its seconds out in all are 217 and 178, against 207 and 198. It can be second, not the name.
4. The disputed times are more (8 and 6 for `b-hare1s-prev-keepc`), and the longest of all, 23.1 and 19.3 s, are among them. If they count, no way comes near 4. Only eyes on the film can settle them.
5. Far from the camera the lines are missed by most: 60% and 69% of the far marks within 3 widths for `b-hare1s-prev-keepc`, 65% and 73% for Detector B alone. Near it is 89% and 88%.

**Fairport 05.30**

| way | in the picture | out of it 5 s or more, both agree: times, over 8 s, longest | the same, disputed | seconds out in all | within 3 widths, near | far | right player, near | far | hours |
|---|---|---|---|---|---|---|---|---|---|
| `b-hare2s-prev-2nd` | 262/280 (93.6%) | 3, 3, 15.4 s | 6, 2, 16.2 s | 197 | 54/70 (77%) | 100/210 (48%) | 33/38 (87%) | 31/73 (42%) | 5.5 |
| `b-hare3s-prev-2nd` | 260/280 (92.9%) | 1, 1, 9.7 s | 7, 1, 16.6 s | 184 | 54/70 (77%) | 102/210 (49%) | 33/38 (87%) | 35/73 (48%) | 5.7 |
| `b-hare3s-prev-keepc-2nd` (replay too good, not for judging) | 264/280 (94.3%) | 4, 2, 12.6 s | 7, 1, 10.1 s | 196 | 61/70 (87%) | 110/210 (52%) | 33/38 (87%) | 39/73 (53%) | 6.1 |
| `b-hare-mix0` | 254/280 (90.7%) | 6, 3, 10.6 s | 12, 7, 37.3 s | 319 | 52/70 (74%) | 117/210 (56%) | 29/38 (76%) | 44/73 (60%) | 6.7 |
| `b-hare2s-prev-2nd-twice` | 261/280 (93.2%) | 3, 3, 11.4 s | 4, 1, 10.1 s | 172 | 57/70 (81%) | 114/210 (54%) | 33/38 (87%) | 33/73 (45%) | 6.7 |
| `b-hare3s-prev-2nd-twice` | 260/280 (92.9%) | 1, 1, 8.9 s | 6, 1, 10.1 s | 171 | 57/70 (81%) | 121/210 (58%) | 33/38 (87%) | 37/73 (51%) | 7.0 |
| `b-hare-w1a` | 226/280 (80.7%) | 24, 10, 33.3 s | 6, 2, 11.4 s | 471 | 39/70 (56%) | 55/210 (26%) | 23/38 (61%) | 26/73 (36%) | 7.3 |
| `b-hare1-prev` | 260/280 (92.9%) | 3, 3, 22.3 s | 6, 2, 22.7 s | 215 | 58/70 (83%) | 114/210 (54%) | 30/38 (79%) | 42/73 (58%) | 7.4 |
| `b-hare3s-prev-keepc-2nd-twice` (replay too good, not for judging) | 264/280 (94.3%) | 4, 2, 12.2 s | 6, 1, 10.1 s | 192 | 61/70 (87%) | 131/210 (62%) | 33/38 (87%) | 42/73 (58%) | 7.4 |
| `b-hare1s-prev` | 263/280 (93.9%) | 1, 1, 8.9 s | 8, 4, 22.7 s | 174 | 63/70 (90%) | 125/210 (60%) | 34/38 (89%) | 45/73 (62%) | 7.5 |
| `b-hare1s-prev-keep` | 263/280 (93.9%) | 3, 1, 8.9 s | 7, 2, 20.3 s | 200 | 63/70 (90%) | 123/210 (59%) | 34/38 (89%) | 45/73 (62%) | 7.62 |
| `b-hare1s-prev-fill` | 268/280 (95.7%) | 0, 0, 0.0 s | 10, 6, 23.1 s | 217 | 63/70 (90%) | 131/210 (62%) | 34/38 (89%) | 48/73 (66%) | 7.79 |
| `b-hare1-prev-keepc` (replay too good, not for judging) | 259/280 (92.5%) | 7, 3, 15.4 s | 7, 2, 22.7 s | 248 | 60/70 (86%) | 124/210 (59%) | 32/38 (84%) | 45/73 (62%) | 7.85 |
| `b-hare1s-prev-keepc` (replay too good, not for judging) | 268/280 (95.7%) | 3, 1, 9.3 s | 8, 2, 23.1 s | 207 | 62/70 (89%) | 125/210 (60%) | 34/38 (89%) | 47/73 (64%) | 7.90 |
| `b-hare2-prev` | 267/280 (95.4%) | 3, 3, 15.4 s | 5, 3, 23.1 s | 178 | 62/70 (89%) | 125/210 (60%) | 33/38 (87%) | 45/73 (62%) | 7.92 |
| `b-hare2s-prev` | 269/280 (96.1%) | 1, 1, 8.5 s | 9, 2, 23.1 s | 170 | 62/70 (89%) | 132/210 (63%) | 34/38 (89%) | 45/73 (62%) | 7.96 |
| `b-hare3-prev` | 262/280 (93.6%) | 2, 2, 9.3 s | 7, 2, 23.1 s | 176 | 62/70 (89%) | 130/210 (62%) | 34/38 (89%) | 45/73 (62%) | 8.40 |
| `b-hare3s-prev` | 272/280 (97.1%) | 1, 1, 8.5 s | 8, 1, 20.7 s | 160 | 62/70 (89%) | 135/210 (64%) | 34/38 (89%) | 46/73 (63%) | 8.42 |
| `b-hare3s-prev-keepc` (replay too good, not for judging) | 272/280 (97.1%) | 2, 1, 8.5 s | 10, 2, 14.2 s | 162 | 62/70 (89%) | 135/210 (64%) | 34/38 (89%) | 50/73 (68%) | 8.9 |
| `b-hare6s-prev` | 270/280 (96.4%) | 3, 1, 9.3 s | 6, 1, 22.7 s | 151 | 61/70 (87%) | 134/210 (64%) | 33/38 (87%) | 49/73 (67%) | 9.6 |
| `b-hare6-prev` | 269/280 (96.1%) | 4, 3, 9.7 s | 6, 1, 23.1 s | 168 | 61/70 (87%) | 132/210 (63%) | 33/38 (87%) | 45/73 (62%) | 9.7 |
| `b-hare-w1d` | 217/280 (77.5%) | 12, 8, 43.4 s | 3, 2, 10.6 s | 404 | 38/70 (54%) | 73/210 (35%) | 23/38 (61%) | 34/73 (47%) | 11.2 |
| `b` | 270/280 (96.4%) | 4, 2, 11.8 s | 3, 1, 23.1 s | 116 | 62/70 (89%) | 136/210 (65%) | 34/38 (89%) | 53/73 (73%) | 32.8 |
| `release` | 273/280 (97.5%) | 0, 0, 0.0 s | 0, 0, 0.0 s | 2 | 65/70 (93%) | 162/210 (77%) | 35/38 (92%) | 54/73 (74%) | - |

**Lakefront**

| way | in the picture | out of it 5 s or more, both agree: times, over 8 s, longest | the same, disputed | seconds out in all | within 3 widths, near | far | right player, near | far | hours |
|---|---|---|---|---|---|---|---|---|---|
| `b-hare2s-prev-2nd` | 480/504 (95.2%) | 2, 1, 12.0 s | 7, 3, 37.3 s | 200 | 76/98 (78%) | 225/406 (55%) | 52/66 (79%) | 81/127 (64%) | 5.7 |
| `b-hare3s-prev-2nd` | 472/504 (93.7%) | 4, 1, 12.0 s | 5, 2, 19.7 s | 177 | 81/98 (83%) | 232/406 (57%) | 57/66 (86%) | 83/127 (65%) | 5.9 |
| `b-hare3s-prev-keepc-2nd` (replay too good, not for judging) | 475/504 (94.2%) | 4, 1, 12.0 s | 6, 2, 19.3 s | 190 | 88/98 (90%) | 250/406 (62%) | 63/66 (95%) | 86/127 (68%) | 6.2 |
| `b-hare-mix0` | 474/504 (94.0%) | 12, 6, 14.4 s | 10, 7, 19.7 s | 308 | 60/98 (61%) | 251/406 (62%) | 45/66 (68%) | 75/127 (59%) | 6.9 |
| `b-hare2s-prev-2nd-twice` | 478/504 (94.8%) | 4, 1, 11.6 s | 6, 2, 19.7 s | 162 | 78/98 (80%) | 294/406 (72%) | 52/66 (79%) | 91/127 (72%) | 7.0 |
| `b-hare3s-prev-2nd-twice` | 470/504 (93.3%) | 4, 1, 16.0 s | 3, 1, 19.7 s | 150 | 83/98 (85%) | 302/406 (74%) | 57/66 (86%) | 94/127 (74%) | 7.3 |
| `b-hare3s-prev-keepc-2nd-twice` (replay too good, not for judging) | 476/504 (94.4%) | 5, 1, 16.0 s | 3, 1, 19.7 s | 160 | 90/98 (92%) | 314/406 (77%) | 63/66 (95%) | 97/127 (76%) | 7.60 |
| `b-hare1-prev` | 479/504 (95.0%) | 11, 4, 29.7 s | 9, 5, 19.7 s | 281 | 74/98 (76%) | 244/406 (60%) | 52/66 (79%) | 84/127 (66%) | 7.71 |
| `b-hare1s-prev` | 488/504 (96.8%) | 4, 1, 8.4 s | 6, 4, 19.7 s | 197 | 85/98 (87%) | 270/406 (67%) | 61/66 (92%) | 93/127 (73%) | 7.71 |
| `b-hare1s-prev-keep` | 487/504 (96.6%) | 4, 2, 17.6 s | 6, 4, 19.7 s | 203 | 85/98 (87%) | 269/406 (66%) | 61/66 (92%) | 93/127 (73%) | 7.79 |
| `b-hare1s-prev-fill` | 495/504 (98.2%) | 2, 2, 8.8 s | 6, 3, 19.7 s | 178 | 86/98 (88%) | 283/406 (70%) | 62/66 (94%) | 94/127 (74%) | 8.04 |
| `b-hare1-prev-keepc` (replay too good, not for judging) | 478/504 (94.8%) | 8, 3, 19.7 s | 8, 4, 19.3 s | 257 | 80/98 (82%) | 261/406 (64%) | 58/66 (88%) | 88/127 (69%) | 8.10 |
| `b-hare1s-prev-keepc` (replay too good, not for judging) | 498/504 (98.8%) | 4, 2, 17.6 s | 6, 4, 19.3 s | 198 | 86/98 (88%) | 282/406 (69%) | 63/66 (95%) | 94/127 (74%) | 8.10 |
| `b-hare2s-prev` | 491/504 (97.4%) | 4, 3, 10.0 s | 9, 4, 19.7 s | 191 | 84/98 (86%) | 281/406 (69%) | 60/66 (91%) | 95/127 (75%) | 8.21 |
| `b-hare2-prev` | 475/504 (94.2%) | 8, 4, 17.6 s | 9, 5, 19.7 s | 228 | 76/98 (78%) | 266/406 (66%) | 53/66 (80%) | 89/127 (70%) | 8.23 |
| `b-hare3-prev` | 484/504 (96.0%) | 3, 0, 8.0 s | 8, 5, 19.3 s | 184 | 79/98 (81%) | 279/406 (69%) | 55/66 (83%) | 93/127 (73%) | 8.7 |
| `b-hare3s-prev` | 497/504 (98.6%) | 3, 2, 12.4 s | 7, 4, 19.3 s | 152 | 82/98 (84%) | 285/406 (70%) | 60/66 (91%) | 93/127 (73%) | 8.7 |
| `b-hare3s-prev-keepc` (replay too good, not for judging) | 495/504 (98.2%) | 3, 2, 12.4 s | 7, 4, 19.7 s | 150 | 82/98 (84%) | 290/406 (71%) | 60/66 (91%) | 94/127 (74%) | 9.1 |
| `b-hare6s-prev` | 496/504 (98.4%) | 3, 2, 12.4 s | 6, 4, 19.3 s | 154 | 81/98 (83%) | 284/406 (70%) | 60/66 (91%) | 95/127 (75%) | 9.8 |
| `b-hare6-prev` | 489/504 (97.0%) | 0, 0, 0.0 s | 6, 4, 19.7 s | 128 | 76/98 (78%) | 284/406 (70%) | 55/66 (83%) | 93/127 (73%) | 10.0 |
| `b` | 497/504 (98.6%) | 1, 1, 9.2 s | 4, 2, 11.2 s | 88 | 84/98 (86%) | 295/406 (73%) | 62/66 (94%) | 103/127 (81%) | 42.1 |
| `release` | 494/504 (98.0%) | 0, 0, 0.0 s | 0, 0, 0.0 s | 1 | 82/98 (84%) | 374/406 (92%) | 60/66 (91%) | 116/127 (91%) | - |

## 2026-12-26 — Planned: what the camera is given where the path has no position (`-line`, `-mid`), strips for the broadcast design, and a queue in a new order. Written after both games were read, before a count of any of it

Mark's goal in parts: 8 hours are fixed; the ball in the picture at 95% of the marks, at most 4 times out of it for 5 s, none over 8 s; the player metrics may be looser. The way to build on is `b-hare1s-prev-keepc`, with the Hare at every look. Everything here is added after both games were read: it can be second, never the name.

**The camera in a gap.** The film is made after the game, so the next find is known. The path stays as it is for every column that judges positions; only the camera is planned again.

- *(a) As now.* Where the path has no place the camera leans weakly on the middle of the players and opens to 60 degrees.
- *(b) `-line`.* A straight line in the recording's picture from the last place of the track to the next, however long the gap.
- *(c) `-mid`.* At each look the point halfway between that line and the middle of the players, which is read between two looks for players on the straight line.
- *What a gap is (added 8:30 PM, before the count, from the paths of `b-hare1s-prev-keepc` alone).* The framer does more in a gap than the line (a) says: after a doubtful jump it first holds the camera at the last good place, for some seconds, and only then turns to the players. In the holes over 2 s without a find it has a place at 211 of 407 looks (Fairport 05.30) and 230 of 546 (Lakefront), most of them such a hold. A gap is every look where the finished path is on no find and the framer has no place or a held one; a hole the framer goes over in a straight line itself is not one, since (b) would change nothing there. So (a) is "held, then the players", and (b) and (c) stand in place of both.
- For both the framer is told what it is told of a hole it bridges itself: a sureness that falls to 0.3 with the time to the nearer end, so the view opens by up to 12 degrees. A gap across half-time, or without a place on both sides, stays as in (a). The framer is not changed, and the hours are those of the way itself.
- *Rule.* A form is "better for the picture than (a)" only if on both games it has no fewer marks in the picture, and fewer stretches of 5 s or more out of the picture on which both references agree, with none over 8 s added among them. Printed: the marks in the picture, the stretches of both kinds, the longest.
- For `b-hare1s-prev-keepc`. Not for `b-hare1s-prev-fill`: that way has no position at 2 of 280 and 1 of 504 marks, so there is next to nothing to give the camera.

**Strips for the broadcast design.** The Hare's search in wide strips is run over both games tonight. Strips are accepted for that design if `b-hare1s-prev-keepc` counted on the strips' finds has, on each game, at most 2 fewer marks in the picture than on the crops' finds, and no more stretches of 5 s or more out of the picture on which both references agree, none over 8 s added. The paired differences in marks right and within 3 widths are printed beside it. Grounds: strips failed their rule of equivalence by 0.6 of a mark in one cell; the goal stated since is the picture, and strips are worth about 1.2 hours.

**The order of the counts:** the stretches out of the picture with the second reference; `-noplayers`; the camera in a gap; `b-hare1s-prev-keepc-2nd-lost`; Fairport 05.28 for the name, the challenger and `b-hare1s-prev-keepc`; the strips. Dropped, not counted: the Hare at every fourth look, the rows `b-hare1s-prev-keepc-2nd` and `b-hare2s-prev-keepc-2nd` with their fillings (the first is made all the same, as the row beside `-2nd-lost`), `b-hare2s-prev-keepc-2nd-lost`, and the name without a search for players.

## 2026-12-26 — Planned: what every table prints from this evening on: the times the ball is out of the camera's picture, checked against a second reference, near and far, and "right player". Reporting only; it names nothing. Written after both games were read, before the second reference was counted

Mark's goal for the film: at most 4 moments a game in which the ball is lost for 5 s, and none over 8 s. The loss that counts is the ball out of the camera's picture, not the path's distance from the reference.

1. *Times out of view.* Over all looks of the halves at which the strong path has a place: the stretches in which that place lies outside the way's camera view for 5 s or more, how many of them are over 8 s, and the longest. Seconds are looks times the 8 frames between two looks, for the longest too (it was from first to last look until now). Half-time ends a stretch. The strong path stands in for the ball and is not the ball, so the same is printed for the camera of `b` and for the strong path's own.
2. *A second reference checks each stretch.* It is a reference model's finds on the same recordings, about 17 a look. Its surest find lies with the strong path at only 42 to 56% of the looks, so it is no path. For each stretch: the share of its looks at which any of its finds lies within 60 px of the strong path's place. At one half or more the stretch is "both references agree", below it "disputed". The one half was set before any such count. A look at which the second reference was not run is not agreement. Printed for each way and game: the stretches, how many of each kind, how many over 8 s in each, and the longest of each.
3. *The list for the eyes.* For the name, the challenger, `b-hare1s-prev-keepc` and `b-hare1s-prev-fill`, every stretch with its frames, its seconds, its kind, and where the strong path's place and the camera were. Short clips are cut from the way's own camera. The stand-in finds the candidates; eyes decide, first on the disputed ones, then on the longest both agree on.
4. *Near and far.* Within 3 widths is printed for near and far marks. The lines to read it against are 85% near and 70% far, drawn after these tables had been seen.
5. *"Right player".* At the marks in play whose ball is at a player (inside a box widened by one ball width, at the nearest frame with boxes within 4 frames; of several boxes the one whose bottom centre is nearest), the way's position is at that same player by the same test. No position is not right. It has no line yet. As a check of the program, it gives the counts known before: `b` 87 of 111 and 165 of 193, the strong path 89 and 176.
6. The stretches away from the reference by 60 px stay in the table, at its right end. They are no longer the loss that is judged.

## 2026-12-26 — Result, both games: a pointer's empty looks filled from the Hare alone (`-fill`). `b-hare1s-prev-fill` reaches the picture target on both games, 268 of 280 and 495 of 504, and is out by 0.04 h. More marks are right, and more time goes to a wrong object

MacBook, paths at 322a621b, naming and camera columns at 2cad4d6e. The row was added after Fairport 05.30 had been read; filled ways cannot be named. The pointers without filling came out as in their own tables. For the camera a filled place counts as good as a find. All ways were shaped on these two games. The first number is Fairport 05.30 (280 marks, 266 needed), the second Lakefront 06.07 (504, 479 needed).

| way | in the picture | right | within 3 widths | wrong object | most marks in a row out of the picture (s) | strong place out of view, s | stretches of 5 s or more away | longest off the strong path, s | hours |
|---|---|---|---|---|---|---|---|---|---|
| `b-hare1s-prev` | 263, 488 | 215, 438 | 188, 355 | 9.5%, 1.6% | 5 (2.0), 6 (1.4) | 174, 197 | 45, 42 | 7.7, 37.7 | 7.5, 7.71 |
| `b-hare1s-prev-fill` | 268, 495 | 235, 468 | 194, 369 | 14.8%, 3.1% | 2 (1.4), 6 (1.4) | 217, 178 | 37, 33 | 13.0, 37.7 | 7.79, 8.04 |
| `b-hare2s-prev` | 269, 491 | 227, 451 | 194, 365 | 4.6%, 1.4% | 2 (1.4), 7 (28.0) | 170, 191 | 37, 31 | 5.7, 37.7 | 7.96, 8.21 |
| `b-hare2s-prev-fill` | 266, 494 | 242, 468 | 199, 372 | 11.8%, 3.0% | 4 (4.1), 7 (28.0) | 197, 168 | 28, 24 | 13.0, 37.7 | 8.30, 8.6 |
| `b-hare3s-prev` | 272, 497 | 227, 453 | 197, 367 | 2.2%, 1.1% | 2 (1.4), 2 (0.4) | 160, 152 | 32, 23 | 6.9, 37.7 | 8.42, 8.7 |
| `b-hare3s-prev-fill` | 271, 494 | 241, 464 | 200, 372 | 9.1%, 3.8% | 2 (1.4), 7 (28.0) | 173, 158 | 28, 21 | 13.0, 37.7 | 8.8, 9.0 |

Paired differences, filled against not filled, with 95% intervals:

| way | in the picture | right | within 3 widths |
|---|---|---|---|
| `b-hare1s-prev` | +5 (-5 to +14), +7 (-1 to +17) | +20 (+8 to +31), +30 (+17 to +44) | +6 (+2 to +11), +14 (+5 to +25) |
| `b-hare2s-prev` | -3 (-13 to +4), +3 (-2 to +8) | +15 (+6 to +23), +17 (+10 to +26) | +5 (+1 to +11), +7 (+2 to +15) |
| `b-hare3s-prev` | -1 (-7 to +4), -3 (-20 to +6) | +14 (+4 to +23), +11 (+4 to +20) | +3 (0 to +8), +5 (0 to +13) |

Distance from the path to the mark, in ball widths: within 1 / 1 to 3 / 3 to 10 / over 10 / no position; median.

| way | Fairport 05.30 | Lakefront 06.07 |
|---|---|---|
| `b-hare1s-prev` | 158 / 30 / 18 / 25 / 49; 0.27 (2.4 px) | 283 / 72 / 53 / 46 / 50; 0.42 (3.6 px) |
| `b-hare1s-prev-fill` | 163 / 31 / 25 / 59 / 2; 0.40 (3.6 px) | 292 / 77 / 57 / 77 / 1; 0.55 (4.3 px) |
| `b-hare2s-prev-fill` | 169 / 30 / 25 / 54 / 2; 0.37 (2.9 px) | 293 / 79 / 54 / 76 / 2; 0.51 (4.2 px) |
| `b-hare3s-prev-fill` | 169 / 31 / 24 / 54 / 2; 0.37 (3.0 px) | 293 / 79 / 54 / 76 / 2; 0.49 (4.2 px) |

1. No filled way is under 8.00 hours on both games, so there is no "second, with filling". The name stays `b-hare3s-prev-keepc-2nd-twice`.
2. In the picture, the measure that decides, every interval includes zero. Filling is not shown to help the film. For one tile the change is upwards on both games, for three tiles it is downwards on both.
3. Right, within 3 widths and stretches cannot get worse by the way the row is made, so their gains prove nothing by themselves.
4. The price is what the rule expected: the time on a wrong object rises by 5 to 7 points on Fairport 05.30 and by 1.5 to 3 on Lakefront, and the longest hold off the strong path on Fairport 05.30 goes from 6 to 8 s to 13 s.
5. Two ways now have the picture on both games just over the limit: `b-hare1s-prev-fill` by 0.04 h and `b-hare1s-prev-keepc` by 0.10 h. The timed hours decide on which side they are.

## 2026-12-26 — Planned: the fastest way that reaches the picture target, without a search for players (`b-hare1s-prev-keepc-noplayers`). Written after both games were read, before either count

`b-hare1s-prev-keepc` has the ball in the picture at 268 of 280 and 498 of 504 marks and is out by 0.10 h (entry below). The search for players is reckoned at 0.80 h, so without it the way would take about 7.1 and 7.3 h. The same is counted for `b-hare2s-prev`, whose other paths are made anyway.

- **The way:** the same finds and the same tiles. Nothing is charged for a place far from the players, and the camera has no players to turn to when there is no ball. The second is the risk.
- **Flag:** added after both games were read. It can be second under the third form of the naming rule, never the name. It reaches the target only with 266 of 280 and 479 of 504 in the picture.
- **Printed:** all columns, the picture with its counts, the longest run of marks out of the picture, the seconds the strong path's place is outside the view, and the paired differences, with their intervals, against the same way with players: in the picture, right, and within 3 widths.
- No row is dropped for it. Both ways are counted first in the queue, before the rows added after 7 PM.

## 2026-12-26 — Result, both games on the retrained Hare's finds (`mined`): no way under 8 hours keeps the ball in the picture at 95% of the marks on both. The provisional name is `b-hare3s-prev-keepc-2nd-twice`; the fastest way that reaches the target, `b-hare1s-prev-keepc`, takes 8.10 hours

MacBook; paths and marks at commit 0b2c4e82, the rule and the two camera columns at a44fa23f. The rule (0ab174ca) was committed at 6:57 PM, the last path of Lakefront 06.07 was counted at 7:00 PM and its table was read after that. Lakefront has 504 marks in play (near 98, far 406). The camera's settings are the same for every way. "Strong place out of view" is a stand-in: the strong path is not the ball. "With strips" stays empty. The ways were shaped on these two games.

**The verdict by the rule.**

- *Step 4.* Under 8.00 hours on both games no way has 266 of 280 and 479 of 504. The named way has 264 and 476, at 7.60 h. It does not meet the target.
- *By the rule of 4:40 PM* the name would have been `b-hare3s-prev-keepc-2nd`, the same without the second choosing, at 6.2 h. In the picture it is one mark behind the named way on Lakefront and level on Fairport 05.30. The third form puts the slower one first for that one mark.
- *The challenger* is `b-hare2s-prev-2nd`, 5.7 h: 262 and 480 in the picture, -2 (-11 to +7) and +4 (0 to +12) against the name. It has fewer marks right than the name on both, -24 (-40 to -12) and -38 (-56 to -15).
- *Not told apart from the name in the picture*, by hours: `b-hare2s-prev-2nd`, `b-hare3s-prev-2nd`, `b-hare3s-prev-keepc-2nd`, `b-hare-mix0`, `b-hare2s-prev-2nd-twice`, `b-hare3s-prev-2nd-twice`, `b-hare1s-prev`, `b-hare1-prev`, `b-hare1s-prev-keep`. That is every other way under 8 hours: these marks part none of them.

**What the table says beyond the rule.**

1. `b-hare1s-prev-keepc` has the count on both games, 268 of 280 and 498 of 504, and is the fastest that does. It is out by 0.10 h on Lakefront, where the Hare needs 315 crops a look in place of 300. Against `b` it is -2 (-9 to +6) and +1 (-2 to +5) in the picture, -13 (-25 to +2) and -2 (-22 to +15) right.
2. The Hare at every second look saves 2.4 to 2.9 hours. In the picture the challenger is 8 and 17 marks behind `b` and the name 6 and 21; all four intervals include zero.
3. The second choosing adds marks within 3 widths, not marks in the picture: against the same way without it +21 (+9 to +31) and +66 (+25 to +94) within 3 widths, 0 and +1 in the picture.
4. The retrained Hare against the older one on Lakefront, right: `b-hare1-prev` +45 (+14 to +71), `b-hare2-prev` +24 (+1 to +49); for the ways in the scorer's order the intervals include zero. Only `b-hare2-prev` is above zero on both games; whether it has a new stretch over 5 s was not checked, so "the retrained Hare helps this way" is not claimed.

**Lakefront 06.07**, sorted by the picture.

| way | right (near, far) | in the picture | most marks in a row out of it (s) | strong place out of view, s (longest) | within 3 widths | gaps over 5 s | wrong object | strong path | stretches of 5 s or more away: number, seconds without a position + far off, longest | tiles a look | hours |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `b-hare1s-prev-keepc` (replay too good, not for judging) | 458 (91%) (91, 367) | 498 (98.8%) | 2 (0.4) | 198 (18.9) | 368 (73.0%) | 10 | 0.5% | 73.8% | 36, 193 + 217, 51.3 | 1.99 | 8.10 |
| `b` | 460 (91%) (86, 374) | 497 (98.6%) | 2 (0.4) | 88 (25.3) | 379 (75.2%) | 7 | 1.7% | 86.8% | 6, 26 + 62, 51.3 | 60.00 | 42.1 |
| `b-hare3s-prev` | 453 (90%) (85, 368) | 497 (98.6%) | 2 (0.4) | 152 (18.9) | 367 (72.8%) | 5 | 1.1% | 77.8% | 23, 68 + 162, 51.3 | 2.90 | 8.7 |
| `b-hare6s-prev` | 449 (89%) (84, 365) | 496 (98.4%) | 2 (0.4) | 154 (18.9) | 365 (72.4%) | 9 | 2.2% | 81.1% | 18, 48 + 151, 51.3 | 4.73 | 9.8 |
| `b-hare3s-prev-keepc` (replay too good, not for judging) | 457 (91%) (85, 372) | 495 (98.2%) | 2 (0.4) | 150 (19.3) | 372 (73.8%) | 4 | 1.1% | 79.2% | 22, 57 + 164, 51.3 | 3.63 | 9.1 |
| `b-hare2s-prev` | 451 (89%) (87, 364) | 491 (97.4%) | 7 (28.0) | 191 (19.3) | 365 (72.4%) | 5 | 1.4% | 75.2% | 31, 120 + 191, 51.3 | 2.17 | 8.21 |
| `b-hare6-prev` | 443 (88%) (79, 364) | 489 (97.0%) | 5 (1.2) | 128 (19.3) | 360 (71.4%) | 1 | 1.1% | 79.6% | 17, 37 + 144, 51.3 | 5.01 | 10.0 |
| `b-hare1s-prev` | 438 (87%) (89, 349) | 488 (96.8%) | 6 (1.4) | 197 (19.3) | 355 (70.4%) | 12 | 1.6% | 70.6% | 42, 256 + 217, 51.3 | 1.35 | 7.71 |
| `b-hare1s-prev-keep` | 443 (88%) (89, 354) | 487 (96.6%) | 6 (1.4) | 203 (19.3) | 354 (70.2%) | 11 | 1.7% | 72.5% | 36, 196 + 215, 51.3 | 1.48 | 7.79 |
| `b-hare3-prev` | 445 (88%) (83, 362) | 484 (96.0%) | 7 (28.0) | 184 (18.9) | 358 (71.0%) | 8 | 1.3% | 74.0% | 29, 119 + 195, 51.3 | 2.97 | 8.7 |
| `b-hare2s-prev-2nd` | 385 (76%) (80, 305) | 480 (95.2%) | 12 (8.0) | 200 (36.9) | 301 (59.7%) | 9 | 4.3% | 65.3% | 42, 203 + 213, 51.3 | 1.47 | 5.7 |
| `b-hare1-prev` | 399 (79%) (79, 320) | 479 (95.0%) | 6 (20.9) | 281 (29.3) | 318 (63.1%) | 38 | 2.3% | 64.4% | 57, 554 + 188, 51.3 | 1.36 | 7.71 |
| `b-hare1-prev-keepc` (replay too good, not for judging) | 423 (84%) (84, 339) | 478 (94.8%) | 6 (20.9) | 257 (19.3) | 341 (67.7%) | 26 | 2.5% | 69.6% | 51, 396 + 242, 51.3 | 1.98 | 8.10 |
| `b-hare2s-prev-2nd-twice` | 392 (78%) (80, 312) | 478 (94.8%) | 12 (8.0) | 162 (19.3) | 372 (73.8%) | 11 | 4.3% | 67.8% | 44, 269 + 165, 48.9 | 2.23 | 7.0 |
| `b-hare3s-prev-keepc-2nd-twice` (replay too good, not for judging) | 423 (84%) (92, 331) | 476 (94.4%) | 12 (8.0) | 160 (19.3) | 404 (80.2%) | 4 | 3.9% | 74.7% | 30, 125 + 132, 20.1 | 3.16 | 7.60 |
| `b-hare2-prev` | 423 (84%) (81, 342) | 475 (94.2%) | 11 (7.6) | 228 (19.3) | 342 (67.9%) | 15 | 2.6% | 70.5% | 43, 225 + 219, 51.3 | 2.20 | 8.23 |
| `b-hare3s-prev-keepc-2nd` (replay too good, not for judging) | 420 (83%) (92, 328) | 475 (94.2%) | 12 (8.0) | 190 (18.9) | 338 (67.1%) | 3 | 4.0% | 71.9% | 32, 105 + 190, 51.3 | 2.32 | 6.2 |
| `b-hare-mix0` | 413 (82%) (63, 350) | 474 (94.0%) | 7 (28.0) | 308 (19.3) | 311 (61.7%) | 3 | 9.1% | 62.9% | 63, 36 + 572, 51.3 | 0.00 | 6.9 |
| `b-hare3s-prev-2nd` | 398 (79%) (85, 313) | 472 (93.7%) | 12 (8.0) | 177 (19.3) | 313 (62.1%) | 3 | 4.1% | 67.2% | 33, 129 + 171, 51.3 | 1.86 | 5.9 |
| `b-hare3s-prev-2nd-twice` | 405 (80%) (85, 320) | 470 (93.3%) | 12 (8.0) | 150 (19.3) | 385 (76.4%) | 6 | 4.1% | 70.4% | 38, 177 + 136, 20.1 | 2.65 | 7.3 |

**Distance from the path to the mark**, in ball widths (6.0 to 20.1 px here), 504 marks.

| way | within 1 | 1 to 3 | 3 to 10 | over 10 | no position | median, widths | median, px |
|---|---|---|---|---|---|---|---|
| `b-hare1s-prev-keepc` (replay too good, not for judging) | 295 (59%) | 73 (14%) | 53 (11%) | 50 (10%) | 33 (7%) | 0.42 | 3.4 |
| `b` | 302 (60%) | 77 (15%) | 50 (10%) | 63 (12%) | 12 (2%) | 0.42 | 3.4 |
| `b-hare3s-prev` | 289 (57%) | 78 (15%) | 53 (11%) | 51 (10%) | 33 (7%) | 0.43 | 3.7 |
| `b-hare6s-prev` | 286 (57%) | 79 (16%) | 52 (10%) | 63 (12%) | 24 (5%) | 0.48 | 4.0 |
| `b-hare3s-prev-keepc` (replay too good, not for judging) | 293 (58%) | 79 (16%) | 51 (10%) | 53 (11%) | 28 (6%) | 0.43 | 3.6 |
| `b-hare2s-prev` | 288 (57%) | 77 (15%) | 52 (10%) | 52 (10%) | 35 (7%) | 0.43 | 3.7 |
| `b-hare6-prev` | 281 (56%) | 79 (16%) | 49 (10%) | 58 (12%) | 37 (7%) | 0.48 | 3.8 |
| `b-hare1s-prev` | 283 (56%) | 72 (14%) | 53 (11%) | 46 (9%) | 50 (10%) | 0.42 | 3.6 |
| `b-hare1s-prev-keep` | 284 (56%) | 70 (14%) | 53 (11%) | 56 (11%) | 41 (8%) | 0.43 | 3.7 |
| `b-hare3-prev` | 279 (55%) | 79 (16%) | 54 (11%) | 53 (11%) | 39 (8%) | 0.49 | 3.9 |
| `b-hare2s-prev-2nd` | 243 (48%) | 58 (12%) | 41 (8%) | 89 (18%) | 73 (14%) | 0.55 | 4.6 |
| `b-hare1-prev` | 250 (50%) | 68 (13%) | 53 (11%) | 47 (9%) | 86 (17%) | 0.53 | 4.1 |
| `b-hare1-prev-keepc` (replay too good, not for judging) | 269 (53%) | 72 (14%) | 50 (10%) | 57 (11%) | 56 (11%) | 0.49 | 4.1 |
| `b-hare2s-prev-2nd-twice` | 360 (71%) | 12 (2%) | 9 (2%) | 49 (10%) | 74 (15%) | 0.20 | 1.5 |
| `b-hare3s-prev-keepc-2nd-twice` (replay too good, not for judging) | 394 (78%) | 10 (2%) | 7 (1%) | 45 (9%) | 48 (10%) | 0.19 | 1.5 |
| `b-hare2-prev` | 270 (54%) | 72 (14%) | 54 (11%) | 49 (10%) | 59 (12%) | 0.48 | 3.8 |
| `b-hare3s-prev-keepc-2nd` (replay too good, not for judging) | 280 (56%) | 58 (12%) | 44 (9%) | 76 (15%) | 46 (9%) | 0.44 | 3.7 |
| `b-hare-mix0` | 236 (47%) | 75 (15%) | 55 (11%) | 132 (26%) | 6 (1%) | 1.14 | 7.4 |
| `b-hare3s-prev-2nd` | 252 (50%) | 61 (12%) | 42 (8%) | 88 (17%) | 61 (12%) | 0.55 | 4.6 |
| `b-hare3s-prev-2nd-twice` | 373 (74%) | 12 (2%) | 9 (2%) | 48 (10%) | 62 (12%) | 0.20 | 1.5 |
| `release` | 446 (88%) | 10 (2%) | 8 (2%) | 34 (7%) | 6 (1%) | 0.19 | 1.4 |

**Fairport 05.30, the columns that are new** (280 marks; nothing else in its table changed).

| way | in the picture | most marks in a row out of it (s) | strong place out of view, s (longest) | hours |
|---|---|---|---|---|
| `b-hare3s-prev` | 272 (97.1%) | 2 (1.4) | 160 (25.2) | 8.42 |
| `b-hare3s-prev-keepc` (replay too good, not for judging) | 272 (97.1%) | 2 (1.4) | 162 (15.0) | 8.9 |
| `b` | 270 (96.4%) | 2 (4.5) | 116 (27.6) | 32.8 |
| `b-hare6s-prev` | 270 (96.4%) | 2 (1.4) | 151 (27.2) | 9.6 |
| `b-hare6-prev` | 269 (96.1%) | 2 (1.4) | 168 (27.6) | 9.7 |
| `b-hare2s-prev` | 269 (96.1%) | 2 (1.4) | 170 (27.6) | 7.96 |
| `b-hare1s-prev-keepc` (replay too good, not for judging) | 268 (95.7%) | 2 (1.4) | 207 (27.6) | 7.90 |
| `b-hare2-prev` | 267 (95.4%) | 5 (2.0) | 178 (27.6) | 7.92 |
| `b-hare3s-prev-keepc-2nd` (replay too good, not for judging) | 264 (94.3%) | 5 (0.8) | 196 (13.4) | 6.1 |
| `b-hare3s-prev-keepc-2nd-twice` (replay too good, not for judging) | 264 (94.3%) | 4 (0.6) | 192 (13.0) | 7.4 |
| `b-hare1s-prev` | 263 (93.9%) | 5 (2.0) | 174 (27.2) | 7.5 |
| `b-hare1s-prev-keep` | 263 (93.9%) | 5 (2.0) | 200 (24.8) | 7.62 |
| `b-hare3-prev` | 262 (93.6%) | 6 (6.1) | 176 (27.6) | 8.40 |
| `b-hare2s-prev-2nd` | 262 (93.6%) | 5 (2.0) | 197 (17.0) | 5.5 |
| `b-hare2s-prev-2nd-twice` | 261 (93.2%) | 5 (2.0) | 172 (11.0) | 6.7 |
| `b-hare1-prev` | 260 (92.9%) | 5 (2.0) | 215 (27.2) | 7.4 |
| `b-hare3s-prev-2nd` | 260 (92.9%) | 5 (2.0) | 184 (17.5) | 5.7 |
| `b-hare3s-prev-2nd-twice` | 260 (92.9%) | 5 (2.0) | 171 (11.0) | 7.0 |
| `b-hare1-prev-keepc` (replay too good, not for judging) | 259 (92.5%) | 8 (8.1) | 248 (27.2) | 7.85 |
| `b-hare-mix0` | 254 (90.7%) | 6 (6.1) | 319 (41.8) | 6.7 |
| `b-hare-w1a` | 226 (80.7%) | 18 (7.5) | 471 (39.8) | 7.3 |
| `b-hare-w1d` | 217 (77.5%) | 27 (34.5) | 404 (44.2) | 11.2 |

## 2026-12-26 — Planned: the naming rule, third form: the ball in the picture at 95% of the marks, then the fewest hours. Set by Mark after Fairport 05.30's tables on `mined`'s finds were read and before Lakefront 06.07's

Mark set the priority at about 7 PM: less accurate but faster is better, as long as the ball stays in the picture of the finished film at 95% of the marks or more. This replaces "within 3 ball widths, losses, hours" and its amendment of 4:40 PM. Lakefront's count was running when this was written; no number of it had been read. Points 2 and 6, the two camera columns and the row `-2nd-lost` come from an independent check of the rule, made in the same hour.

**The rule.**

1. *Out:* 8.00 hours or more on either game, unrounded, as before.
2. *Qualifies:* the ball is in the picture at 266 or more of the 280 marks in play on Fairport 05.30 and at 479 or more of the 504 on Lakefront 06.07. The counts decide, not a rounded percentage. It is the column "in picture" as counted all along: the framing planned from the way's own path, over all marks in play, those without a position included. A way under the count is never said to meet the target.
3. *Of those:* the fewest hours, the higher of a way's two games. Every way within 0.05 h of the fewest is level with it, and among these the higher share within 3 widths in the worse game decides; then the fewer hours.
4. *If none qualifies:* the highest share in the picture in the worse game; then the fewer hours.
5. Fairport 05.28 confirms and names nothing. `-fill` rows and the rows added below cannot be named; if one of them would have won by the same rule, the result says so and calls it second. If the timed hours differ, this form of the rule is the one applied once more.
6. *The name is provisional.* Beside it stands every way under 8.00 hours whose paired difference in marks in the picture against the named way has an interval that includes zero on both games: "not told apart from the name". The fastest of those is the challenger. It is frozen as a declared second and run on the confirming game and on the unseen one. The list is made from the ways that can be named.

The result also gives the name by the rule of 4:40 PM. All earlier columns are printed as before; apart from the tie they no longer decide.

**Two more columns for every way**, because marks measure coverage, and scattered misses hurt a film less than one long one. The camera's settings are the same for every way, and the table's head says so.

- The longest run of marks in play, one after the other, that are out of the picture: how many, and the seconds from the first to the last. Half-time ends a run.
- Over all looks of the halves at which the strong path has a place: the seconds in which that place lies outside the way's camera view, in total and the longest stretch. This is a stand-in and is named as one, since the strong path is not the ball. Seconds are looks times the 8 frames between two looks; the longest is from its first to its last look. A look without a strong place is passed over, and half-time ends a stretch.

**What was known when this was set.** Under 8 hours on Fairport 05.30, three ways reach 266: `b-hare2s-prev` 269 (7.96 h), `b-hare1s-prev-keepc` 268 (7.90 h), `b-hare2-prev` 267 (7.92 h). The nearest below are `b-hare3s-prev-keepc-2nd` and the same with `-twice`, 264 (6.1 and 7.4 h). `b` has 270 and the strong path 273. On Lakefront the Hare needs 315 crops a look, not 300: on the older model's finds `b-hare2s-prev` was reckoned there at 8.2 h and `b-hare2-prev` at 8.3 h. If the retrained Hare's finds come out alike, all three are out by point 1 and the name falls to point 4.

**Rows added after Mark's word**, counted after Lakefront's pool and the `-fill` rows, on both games. All flagged so; each can be second, none can be named.

- `b-hare1s-prev-keepc-2nd` and `b-hare2s-prev-keepc-2nd`: the kept and centred last place, the Hare at every second look.
- `b-hare2s-prev-keepc-4th`: the same with the Hare at the first look of each half and every fourth after it; the scorer's order is made from those looks alone.
- These three also with `-fill`. The filling comes from the Hare alone at the looks this way itself gives it (`b-hare-mix0-2nd`, `b-hare-mix0-4th`, counted as rows too), not from `mix0`, which searches at every look and would undo the saving. Hours: one more choosing, 0.34.
- `b-hare1s-prev-keepc-2nd-lost` and `b-hare2s-prev-keepc-2nd-lost`: the Hare at every second look, and also at every look between if the look before had no find of Detector B of 0.2 or more in its tiles. Hours are reckoned from the looks the Hare really made. At every second look the order is the scorer's, made from those looks alone; at the looks in between it is the Hare's own, since the scorer cannot know them beforehand.

## 2026-12-26 — Result, the rest of the pool on the first game (`mined`, Fairport 05.30): the last place kept with one tile adds nothing certain, the Hare at every second look costs 17 to 45 right marks; none qualifies

Said first: the naming rule was amended after the first table of this game was read and before this one; these ten ways and the rule for them were settled before any count on these finds. The scorer's weights were fitted on `level`'s finds of the other game. The interval within 3 ball widths was added on 2026-12-26 after an independent review. The rows of the entry "first game of two" came out the same again. One game names nothing.

MacBook, commit 0b2c4e82 (stretches and unrounded hours: 322a621b). 280 marks in play (near 70, far 210). `b` has players at every look, the others at every 4th. "With strips" stays empty.

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | stretches of 5 s or more away from the reference | seconds in them: without a position + over 60 px off | longest | wrong object | with the strong path | tiles a look | hours as counted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `b` | 237 (85%) | 63 (90%) | 174 (83%) | 198 (71%) | 270 (96%) | 4 | 14 | 134: 46 + 88 | 28.4 s | 4.9% | 79.6% | 45 | 32.8 |
| `b-hare1-prev-keepc` (replay too good, not for judging) | 218 (78%) | 62 (89%) | 156 (74%) | 184 (66%) | 259 (92%) | 18 | 47 | 506: 297 + 209 | 29.6 s | 14.2% | 65.0% | 1.9 | 7.85 |
| `b-hare1s-prev-keep` | 218 (78%) | 64 (91%) | 154 (73%) | 186 (66%) | 263 (94%) | 8 | 43 | 435: 253 + 182 | 53.6 s | 11.9% | 65.7% | 1.5 | 7.62 |
| `b-hare1s-prev-keepc` (replay too good, not for judging) | 224 (80%) | 63 (90%) | 161 (77%) | 187 (67%) | 268 (96%) | 9 | 39 | 378: 207 + 170 | 27.2 s | 7.5% | 68.1% | 2.0 | 7.90 |
| `b-hare3s-prev-keepc` (replay too good, not for judging) | 232 (83%) | 64 (91%) | 168 (80%) | 197 (70%) | 272 (97%) | 3 | 28 | 244: 114 + 130 | 20.7 s | 3.8% | 72.7% | 3.6 | 8.9 |
| `b-hare2s-prev-2nd` | 186 (66%) | 59 (84%) | 127 (60%) | 154 (55%) | 262 (94%) | 32 | 51 | 571: 453 + 117 | 53.6 s | 11.6% | 54.1% | 1.3 | 5.5 |
| `b-hare3s-prev-2nd` | 192 (69%) | 59 (84%) | 133 (63%) | 156 (56%) | 260 (93%) | 16 | 44 | 459: 329 + 130 | 53.6 s | 10.1% | 56.6% | 1.7 | 5.7 |
| `b-hare3s-prev-keepc-2nd` (replay too good, not for judging) | 209 (75%) | 62 (89%) | 147 (70%) | 171 (61%) | 264 (94%) | 8 | 42 | 371: 192 + 178 | 26.8 s | 6.7% | 65.5% | 2.3 | 6.1 |
| `b-hare2s-prev-2nd-twice` | 182 (65%) | 59 (84%) | 123 (59%) | 171 (61%) | 261 (93%) | 33 | 51 | 560: 462 + 98 | 53.6 s | 11.7% | 56.4% | 1.9 | 6.7 |
| `b-hare3s-prev-2nd-twice` | 190 (68%) | 59 (84%) | 131 (62%) | 178 (64%) | 260 (93%) | 16 | 45 | 463: 343 + 119 | 53.6 s | 12.0% | 59.0% | 2.4 | 7.0 |
| `b-hare3s-prev-keepc-2nd-twice` (replay too good, not for judging) | 210 (75%) | 62 (89%) | 148 (70%) | 192 (69%) | 264 (94%) | 7 | 44 | 400: 213 + 187 | 26.0 s | 9.8% | 68.1% | 3.1 | 7.4 |

**By the naming rule.** No way has 85% within 3 widths or at most 4 stretches. `b-hare3s-prev-keepc` is out at 8.9 hours. Of the ways under 8.00 hours `b-hare2s-prev` (first entry: 37 stretches, 194 within 3 widths, 7.96 h) has the fewest stretches on this game, then `b-hare1s-prev-keepc` (39).

**Against `b`** (all fail the marks part; no way has a new stretch over 5 s):

| way | points right (lower end) | near, far | within 3 widths, marks |
|---|---|---|---|
| `b-hare1-prev-keepc` (replay too good, not for judging) | -6.8 (-11.5) | -1.4, -8.6 | -14 (-27 to -1) |
| `b-hare1s-prev-keep` | -6.8 (-12.2) | +1.4, -9.5 | -12 (-26 to +2) |
| `b-hare1s-prev-keepc` (replay too good, not for judging) | -4.6 (-9.1) | 0, -6.2 | -11 (-23 to +3) |
| `b-hare3s-prev-keepc` (replay too good, not for judging) | -1.8 (-5.7) | +1.4, -2.9 | -1 (-11 to +12) |
| `b-hare2s-prev-2nd` | -18.2 (-24.4) | -5.7, -22.4 | -44 (-62 to -27) |
| `b-hare3s-prev-2nd` | -16.1 (-21.7) | -5.7, -19.5 | -42 (-59 to -26) |
| `b-hare3s-prev-keepc-2nd` (replay too good, not for judging) | -10.0 (-15.2) | -1.4, -12.9 | -27 (-41 to -13) |
| `b-hare2s-prev-2nd-twice` | -19.6 (-25.9) | -5.7, -24.3 | -27 (-48 to -10) |
| `b-hare3s-prev-2nd-twice` | -16.8 (-22.5) | -5.7, -20.5 | -20 (-40 to -4) |
| `b-hare3s-prev-keepc-2nd-twice` (replay too good, not for judging) | -9.6 (-15.1) | -1.4, -12.4 | -6 (-22 to +8) |

**The last place kept,** against the same way without it: `b-hare1-prev-keepc` +24 right (+10 to +37) and +12 within 3 widths (+3 to +23), in raw order; in the scorer's order nothing certain: `b-hare1s-prev-keep` +3 (-3 to +9) and -2 (-6 to +2), `b-hare1s-prev-keepc` +9 (-1 to +19) and -1 (-9 to +8), `b-hare3s-prev-keepc` +5 (-3 to +12) and 0 (-6 to +6). `b-hare1s-prev-keepc` against `b-hare2s-prev`, at the same hours: -3 right (-12 to +6), -7 within 3 widths (-15 to +2).

**The Hare at every second look,** against the same way at every look: `b-hare2s-prev-2nd` -41 right (-58 to -27) and -40 within 3 widths (-57 to -26); `b-hare3s-prev-2nd` -35 (-54 to -21) and -41 (-58 to -27); `b-hare3s-prev-keepc-2nd` -23 (-35 to -11) and -26 (-37 to -16). **The second choosing** with a tile between the looks gives back 17 to 22 marks within 3 widths and none right: still -45 right and -23 within 3 widths for `b-hare2s-prev`, -37 and -19 for `b-hare3s-prev`, -22 (-36 to -9) and -5 (-20 to +8) for `b-hare3s-prev-keepc`.

## 2026-12-26 — Planned: the naming rule amended, and a pointer's empty looks filled from the Hare's own path (`-fill`). Written after Fairport 05.30's table on `mined`'s finds was read and before a count of Lakefront 06.07 on them had begun

Everything here was decided with the table below in view. The first two points came from reading it, the others from an independent check of those two. What is not named here stays as in the naming rule.

**The naming rule, amended.**

1. *Hours are compared unrounded.* "8.0 or more" is 8.00 or more on the number as reckoned. `b-hare2s-prev`, reckoned at 7.96 on Fairport 05.30, is therefore in the pool; an hour earlier it had been ruled out by its rounded 8.0. Tables may print one decimal, and two for any way between 7.5 and 8.5.
2. *Timed hours.* A run of 30 minutes on the laptop times the parts. Before it, the formula that turns the timed seconds of each part into hours for 90 minutes from each way's own counts is written down. It is applied once, to every way alike. If its constants differ from those the hours are reckoned from, the naming rule is applied once more on the timed hours, and that second name is the candidate to be frozen. Both hours and both names are shown. No count is redone for it.
3. *Losses* keep their definition and their limit. The column is headed "stretches of 5 s or more away from the reference". Beside it stand, for every way: the seconds in such stretches, parted into seconds without a position and seconds with a position over 60 px off, and the longest. The seconds are the looks of the stretches that count, times the 8 frames between two looks; the longest is, as before, the time from its first to its last look. The number alone would reward one long failure over several short ones.
4. *`w1a` and `w1d` are closed* as ways of their own after 44% and 54% right on Fairport 05.30, with stretches of 318 s and 137 s. They are not counted on Lakefront 06.07 and cannot be named.
5. *`-fill` rows cannot be named.* The name is the winner among the ways without filling. If a `-fill` row would have won by the same rule, the result says so and calls it "second, with filling"; both are then frozen, and both are run on the confirming game and on the unseen game, the first as the candidate.

**The new row, `-fill`,** for `b-hare1s-prev`, `b-hare2s-prev` and `b-hare3s-prev` on both games. At a look where the pointer has no position it takes the position `mix0`'s path has there, the Hare alone on the same finds, if that has one. "Has a position" is read for both as in all tables here: the finds the path goes through, and the straight line over holes of up to 1 s. Where the pointer has a position nothing changes. There is no new search and no new choosing; the camera is planned from the filled path. Hours: the pointer's and one more choosing, 0.34. The paths are those already chosen, and the program refuses if the pointer's own places come out otherwise.

Grounds: on Fairport 05.30 the pointers' stretches away from the reference are mostly without a position, and `mix0` has no gap over 5 s and is right at 78% of the marks. The risk is `mix0`'s time on a wrong object, 17.6%.

**Printed:** all columns; the paired difference against the pointer without filling, with its interval, for right, within 3 widths and in the picture; the change in the stretches away from the reference; and beside them the time on a wrong object and the longest hold off the strong path.

**What the measures cannot show.** Filling only puts a place where there was none. A mark without a position cannot get worse, and a look without a position already counts as away from the reference. So right and within 3 widths cannot fall, and a stretch away can only end, shrink or be parted in two. A gain there is no proof that filling helps. What can get worse is the time on a wrong object, the longest hold off the strong path, and the marks in the picture, because the camera now follows the filled places. These decide whether filling is worth recommending. The confirming game and the unseen game are its test.

## 2026-12-26 — Result, first game of two: on the retrained Hare's finds (`mined`) six of the seven pointers counted on both, and the Hare alone, have 12 to 22 more marks right on Fairport 05.30 than on `level`'s; none qualifies for the name, and every way fails the closed rule against `b`

Said first: the scorer's weights were fitted on `level`'s finds of the other game and are used unchanged; the chooser's prices and the limits of the ways were set on `level`'s scores. The arms of the Hare's training were compared on marks of these games, and Detector B was trained on both. The naming rule and the pool were settled before any count on these finds. The interval within 3 ball widths was added beside the verdict on 2026-12-26 after an independent review. One game names nothing: Lakefront 06.07 and the rest of the pool (a kept place with one tile, the Hare at every second look) are still to come.

MacBook, commit 0b2c4e82 (losses: cb897143). 280 marks in play (near 70, far 210). `b` has players at every look, the others at every 4th. "With strips" stays empty: the strips failed their rule for this model.

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | losses (longest) | wrong object | with the strong path | tiles a look | hours as counted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `b` | 237 (85%) | 63 (90%) | 174 (83%) | 198 (71%) | 270 (96%) | 4 | 14 (28.4 s) | 4.9% | 79.6% | 45 | 32.8 |
| `b-hare1-prev` | 194 (69%) | 59 (84%) | 135 (64%) | 172 (61%) | 260 (93%) | 41 | 58 (54.8 s) | 1.2% | 55.7% | 1.2 | 7.4 |
| `b-hare2-prev` | 213 (76%) | 63 (90%) | 150 (71%) | 187 (67%) | 267 (95%) | 22 | 51 (36.1 s) | 1.3% | 62.4% | 2.0 | 7.9 |
| `b-hare3-prev` | 217 (78%) | 63 (90%) | 154 (73%) | 192 (69%) | 262 (94%) | 9 | 46 (29.6 s) | 2.8% | 65.4% | 2.8 | 8.4 |
| `b-hare6-prev` | 224 (80%) | 62 (89%) | 162 (77%) | 193 (69%) | 269 (96%) | 3 | 30 (28.4 s) | 14.9% | 70.8% | 4.9 | 9.7 |
| `b-hare1s-prev` | 215 (77%) | 64 (91%) | 151 (72%) | 188 (67%) | 263 (94%) | 21 | 45 (53.6 s) | 9.5% | 60.8% | 1.3 | 7.5 |
| `b-hare2s-prev` | 227 (81%) | 63 (90%) | 164 (78%) | 194 (69%) | 269 (96%) | 4 | 37 (28.4 s) | 4.6% | 66.8% | 2.1 | 8.0 |
| `b-hare3s-prev` | 227 (81%) | 63 (90%) | 164 (78%) | 197 (70%) | 272 (97%) | 1 | 32 (25.6 s) | 2.2% | 69.5% | 2.8 | 8.4 |
| `b-hare6s-prev` | 232 (83%) | 62 (89%) | 170 (81%) | 195 (70%) | 270 (96%) | 3 | 27 (28.4 s) | 3.6% | 72.7% | 4.8 | 9.6 |
| `mix0` | 217 (78%) | 55 (79%) | 162 (77%) | 169 (60%) | 254 (91%) | 0 | 59 (46.3 s) | 17.6% | 55.5% | 0 | 6.7 |
| `w1a` | 124 (44%) | 41 (59%) | 83 (40%) | 94 (34%) | 226 (81%) | 11 | 69 (318.2 s) | 12.1% | 41.7% | 7.3 | 7.3 |
| `w1d` | 150 (54%) | 40 (57%) | 110 (52%) | 111 (40%) | 217 (78%) | 14 | 52 (137.2 s) | 8.1% | 51.2% | 10.7 | 11.2 |

**By the naming rule.** No way has 85% within 3 widths (the most is 70%) and none has at most 4 losses (the fewest is 27; `b` itself has 71% and 14). Step 1 shuts out `b-hare2s-prev` at 8.0 hours (7.96 before rounding), `b-hare3-prev`, `b-hare3s-prev`, both ways with six tiles and `w1d`.

**Against `b`:**

| way | points right (lower end) | near, far | within 3 widths, marks | new stretches over 5 s |
|---|---|---|---|---|
| `b-hare1-prev` | -15.4 (-21.8) | -5.7, -18.6 | -26 (-42 to -11) | 0 |
| `b-hare2-prev` | -8.6 (-14.4) | 0, -11.4 | -11 (-26 to +5) | 0 |
| `b-hare3-prev` | -7.1 (-13.1) | 0, -9.5 | -6 (-20 to +9) | 0 |
| `b-hare6-prev` | -4.6 (-9.1) | -1.4, -5.7 | -5 (-15 to +7) | 0 |
| `b-hare1s-prev` | -7.9 (-14.0) | +1.4, -11.0 | -10 (-24 to +6) | 0 |
| `b-hare2s-prev` | -3.6 (-8.1) | 0, -4.8 | -4 (-16 to +10) | 0 |
| `b-hare3s-prev` | -3.6 (-8.9) | 0, -4.8 | -1 (-12 to +13) | 0 |
| `b-hare6s-prev` | -1.8 (-4.8) | -1.4, -1.9 | -3 (-13 to +8) | 0 |
| `mix0` | -7.1 (-14.2) | -11.4, -5.7 | -29 (-53 to -8) | 0 |
| `w1a` | -40.4 (-56.5) | -31.4, -43.3 | -104 (-132 to -69) | 2 |
| `w1d` | -31.1 (-49.3) | -32.9, -30.5 | -87 (-118 to -51) | 2 |

All fail the marks part. `b-hare6s-prev` fails by the lower end alone.

**Against the same way on `level`'s finds** (`b` is unchanged, mark for mark):

| way | right | within 3 widths | losses |
|---|---|---|---|
| `b-hare1-prev` | 191 to 194, +3 (-10 to +15) | 165 to 172, +7 (-3 to +18) | 65 to 58 |
| `b-hare2-prev` | 199 to 213, +14 (+1 to +25) | 176 to 187, +11 (0 to +21) | 55 to 51 |
| `b-hare3-prev` | 204 to 217, +13 (+2 to +27) | 181 to 192, +11 (+1 to +22) | 52 to 46 |
| `b-hare6-prev` | 212 to 224, +12 (+5 to +21) | 185 to 193, +8 (+1 to +16) | 31 to 30 |
| `b-hare1s-prev` | 202 to 215, +13 (+1 to +26) | 176 to 188, +12 (+1 to +25) | 58 to 45 |
| `b-hare2s-prev` | 209 to 227, +18 (+8 to +28) | 185 to 194, +9 (+1 to +18) | 47 to 37 |
| `b-hare3s-prev` | 210 to 227, +17 (+8 to +28) | 188 to 197, +9 (+2 to +18) | 38 to 32 |
| `mix0` (`level` at 5c2b421) | 195 to 217, +22 (+8 to +36) | 159 to 169, +10 (+1 to +20) | not counted on `level` |

"The retrained Hare helps this way" needs Lakefront too. `b-hare1-prev` can no longer have it. For `w1a` and `w1d` only totals of an older commit exist on `level`'s finds, 72 and 177 right: `w1a` rose to 124, `w1d` fell to 150. That is not a paired count, and the fall is not explained.

**The scorer's order against raw order,** marks right and within 3 widths: K = 1 +21 (+11 to +32) and +16 (+7 to +27); K = 2 +14 (+4 to +23) and +7 (0 to +15); K = 3 +10 (+2 to +17) and +5 (-1 to +11); K = 6 +8 (-4 to +18) and +2 (-2 to +8).

**More tiles in the scorer's order,** against `b-hare1s-prev`: two tiles +12 right (+2 to +21), within 3 widths +6 (0 to +13); three tiles +12 (+3 to +22) and +9 (+2 to +17), for 0.5 and 0.9 hours.

## 2026-12-26 — Result, both games: with the Hare at every second look the pointer loses 37 and 73 right marks (`b-hare1s-prev-2nd`); `b-hare6-prev-twice` has 79% of the marks within 3 widths on the mended code, not 82%

Said first: this is the last count on `level`'s finds. When the row with the Hare at every second look was ruled, a throwaway table on Fairport 05.30 already had the ball handed over at 174 of 280 marks against 206. The scorer's pieces were chosen on the marks of these two games and Detector B was trained on both. The interval within 3 ball widths was added beside the verdict on 2026-12-26 after an independent review. The losses are counted as the naming rule below defines them; that rule was written after the first round of these tables.

MacBook, commit cefc50f6 (losses: cb897143). `b` has players at every look, the others at every 4th. "With strips" is open.

Fairport 05.30, 280 marks in play (near 70, far 210):

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | losses (longest) | wrong object | with the strong path | tiles a look | hours as counted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `b` | 237 (85%) | 63 (90%) | 174 (83%) | 198 (71%) | 270 (96%) | 4 | 14 (28.4 s) | 4.9% | 79.6% | 45 | 32.8 |
| `b-hare1s-prev` | 202 (72%) | 60 (86%) | 142 (68%) | 176 (63%) | 261 (93%) | 30 | 58 (54.8 s) | 8.3% | 56.6% | 1.3 | 7.5 |
| `b-hare1s-prev-2nd` | 165 (59%) | 54 (77%) | 111 (53%) | 141 (50%) | 252 (90%) | 63 | 70 (55.2 s) | 8.9% | 45.1% | 0.9 | 5.2 |
| `b-hare1s-prev-2nd-twice` | 170 (61%) | 55 (79%) | 115 (55%) | 157 (56%) | 251 (90%) | 62 | 69 (55.2 s) | 8.1% | 46.4% | 1.3 | 6.4 |
| `b-hare6-prev` | 212 (76%) | 60 (86%) | 152 (72%) | 185 (66%) | 265 (95%) | 3 | 31 (15.0 s) | 12.8% | 67.6% | 5.1 | 9.8 |
| `b-hare6-prev-twice` | 218 (78%) | 60 (86%) | 158 (75%) | 204 (73%) | 269 (96%) | 4 | 34 (30.8 s) | 13.6% | 69.6% | 5.8 | 11.1 |

Lakefront 06.07, 504 marks in play (near 98, far 406):

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | losses (longest) | wrong object | with the strong path | tiles a look | hours as counted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `b` | 460 (91%) | 86 (88%) | 374 (92%) | 379 (75%) | 497 (99%) | 7 | 6 (51.3 s) | 1.7% | 86.8% | 60 | 42.1 |
| `b-hare1s-prev` | 434 (86%) | 83 (85%) | 351 (86%) | 350 (69%) | 475 (94%) | 26 | 53 (51.3 s) | 3.3% | 68.4% | 1.4 | 7.7 |
| `b-hare1s-prev-2nd` | 361 (72%) | 71 (72%) | 290 (71%) | 294 (58%) | 460 (91%) | 49 | 68 (51.3 s) | 3.1% | 57.6% | 1.0 | 5.4 |
| `b-hare1s-prev-2nd-twice` | 363 (72%) | 71 (72%) | 292 (72%) | 346 (69%) | 463 (92%) | 51 | 68 (49.3 s) | 2.9% | 59.6% | 1.7 | 6.7 |
| `b-hare6-prev` | 432 (86%) | 81 (83%) | 351 (86%) | 347 (69%) | 484 (96%) | 6 | 36 (51.3 s) | 2.2% | 74.3% | 5.3 | 10.1 |
| `b-hare6-prev-twice` | 436 (87%) | 81 (83%) | 355 (87%) | 418 (83%) | 483 (96%) | 4 | 37 (26.9 s) | 2.1% | 76.1% | 6.1 | 11.5 |

**Against `b`,** points right with the lower end: `b-hare1s-prev-2nd-twice` -23.9 (-31.3) and -19.2 (-26.1); `b-hare6-prev-twice` -6.8 (-12.1) and -4.8 (-11.3), near -4.3 and -5.1, far -7.6 and -4.7. Both fail the closed rule on both games; no way has a new stretch over 5 s off the ball by its count.

**Every second look against every look,** `b-hare1s-prev`: right -37 (-54 to -23) and -73 (-94 to -46), within 3 widths -35 (-49 to -22) and -56 (-80 to -32). It saves 2.3 hours. Balls handed over fall from 190 to 151 of 280 and from 360 to 315 of 504. The second choosing brings back 16 (+8 to +23) and 52 (+16 to +79) marks within 3 widths but almost none right: +5 (-1 to +13) and +2 (-7 to +8).

**The second choosing of `b-hare6-prev`,** within 3 widths: +19 (+7 to +29) and +71 (+23 to +99); right +6 (0 to +12) and +4 (-1 to +10). By the mark's distance from a look, within 3 widths:

| marks | Fairport 05.30 | Lakefront 06.07 |
|---|---|---|
| at a look | 146: 114 to 117 (+3, -0) | 231: 177 to 179 (+4, -2) |
| 4 frames away | 104: 54 to 66 (+13, -1) | 244: 151 to 218 (+70, -3) |
| other | 30: 17 to 21 (+7, -3) | 29: 19 to 21 (+2, -0) |

**Changed against the reports before.** `b-hare6-prev-twice` went from 227 to 218 right (1 won, 10 lost) and from 454 to 436 (0 won, 18 lost); within 3 widths from 211 to 204 and from 435 to 418. Both games together 622 of 784 (79%) and not 646 (82%); `b` has 577 (74%). What the second choosing itself brings has hardly changed: +18 and +75 before.

**The losses.** Even `b` has 14 and 6 by this definition, over the whole halves with stopped play in them. Ways with a few tiles have 31 to 70.

## 2026-12-26 — Planned: the candidate is named by the goal itself, within 3 ball widths, losses and hours. Replaces "The name" of the entry below. No count on `mined`'s finds had been read, and none had begun

An independent review of the plan found that the rule below names by "right" (within 5 degrees) against `b`, while the goal is 3 ball widths, few losses and few hours.

**Who can be named:** every way counted on `mined`'s finds on both games before the name is given: the pointer's forms, `mix0`, `w1a`, `w1d`, and second choosings at their own hours. What is counted afterwards for the named way changes nothing in the name.

**A loss,** for this rule: 13 looks or more, 5 s, one after the other at which the way has no position or is over 60 px from the strong path. Only looks of the halves at which the strong path has a place count. A look without a strong place is passed over: it neither counts nor ends the stretch. A look at which the way is with the strong path ends it, and so does half-time. The way's path has the straight line over holes of up to 1 s that all tables here have. (This is not the "stretch" of `strong_path.py`, which a look without a strong place ends.) Printed for every way and game: how many, and the longest in looks and seconds.

1. Out: a way whose hours as counted, to a tenth, are 8.0 or more on either game.
2. A way qualifies if on each of Fairport 05.30 and Lakefront 06.07 it is within 3 widths at 85% or more of the marks in play and has at most 4 losses.
3. Of those that qualify: the fewest hours, the higher of its two games; at equal hours the better share within 3 widths in its worse game.
4. If none qualifies: the fewest losses in its worse game; then the higher share within 3 widths in its worse game; then the fewer hours. The result says which gates failed.
5. Fairport 05.28 confirms the named way and names nothing.

**The pool, changed before a count on `mined`'s finds was read.** In: the pointer in the scorer's order with the Hare at every second look, `b-hare2s-prev-2nd`, `b-hare3s-prev-2nd` and `b-hare3s-prev-keepc-2nd`, each also with its second choosing (`-twice`). Out: the keeping forms of K = 2 and 3 at every look. The swap was made on the hours counted on `level`'s finds: there every way with K = 2 or 3 at every look is at 8.0 hours or more on both games, and step 1 would shut it out, while the new six reckon under 8. Step 1 itself is applied to the hours as counted on `mined`'s finds. The keeping forms of K = 1 stay: `b-hare1s-prev-keep`, `b-hare1s-prev-keepc`, `b-hare1-prev-keepc`. If a first path is named, its second choosing is counted afterwards as a reference; if a second choosing is named, it is its own. If the named way has the Hare at every second look already, the row `-2nd` falls away.

Printed as before, with no part in the name: "right", the closed rule against `b`, the time on a wrong object, the longest hold off the strong path.

**Known beforehand.** Within 3 widths is counted on the path as it is, with a straight line between two looks. A second choosing is counted for the named way afterwards, so step 2 is unlikely to be met and step 4 will probably decide. Losses lean on the strong path, a stand-in that is itself wrong in places: on Lakefront 06.07 all ways share one stretch of 37.7 s off it. On `level`'s finds step 1 shuts out every pointer with two or more tiles that has the Hare at every look, with or without a kept place.

## 2026-12-26 — Planned: one candidate, named on the retrained Hare's finds only (`mined`), and the full list of its rows. Written before one of those finds is on the machine that counts

This replaces the choice of K in the three entries below. On `level`'s finds no candidate is counted: `mined` lists the ball better than `level` in three trainings that differ only in their random start, a control with random examples does not, and whatever were named on `level`'s finds would be named again. For the record: by the letter of the older rule it would have been K = 1 in the scorer's order, the only one of the three under 8 hours on both games. Its second choosing was not counted, nor the one for K = 3. This rule was written with idea 9's table on `level`'s finds known.

**The name.** The candidate is the way with a few tiles, in raw or in the scorer's order, with or without the last place kept, that has the fewest tiles a look (both games' means averaged) of those inside the marks part of the closed rule on both Fairport 05.30 and Lakefront 06.07. If none is inside, it is the one with the most marks right, both games added, of those under 8 reckoned hours on both games, hours as counted for that path. If none is under 8 hours either, the one with the most marks right. At equal numbers fewer tiles go first, then raw order.

**Counted on both games,** on one commit, everything on `mined`'s finds with weights, prices and limits unchanged:

1. `b`; the pointer in raw order and in the scorer's order with K = 1, 2, 3 and 6; both keeping forms for K = 1, 2, 3 in the scorer's order and `-keepc` in raw order.
2. `mix0`, `w1a`, `w1d`.
3. When the candidate has its name: the candidate without a search for players (`-noplayers`), the candidate with the Hare at every second look (`-2nd`), and its second choosing (`-twice`).

`-keep` in raw order is left out for time: a row takes about 6 minutes a game, and the whole list would be well over 90 minutes. It stays over 90 minutes without them.

**Judged.** All rows by the closed rule with the hours; the scorer's order against raw order for each K, and each keeping form against its twin, by the rules they have. `-noplayers` and `-2nd` are the two rows that save hours: they now stand on the candidate's own path, whatever K and form it has, and are "as good as the candidate" by the words of the entry on the two rows. `-twice` is a reference and names nothing. The second choosing is not counted without players or at every second look. For ways that were counted on `level`'s finds too, "the retrained Hare helps this way" as ruled below.

**Third game,** Fairport 05.28: `b` and the candidate, and if `mix0`, `w1a` or `w1d` is inside the marks part on both games with fewer hours, that way too. Nothing is chosen there.

## 2026-12-26 — Result, both games: the scorer's order beats raw order for one tile (`b-hare1s-prev`), is not shown to for two and three; `b-hare3s-prev` is inside the marks part of the closed rule on Lakefront 06.07 and fails on Fairport 05.30. The mended rule takes marks from every way with a few tiles

Said first: the scorer's three pieces were chosen on the marks of these two games (the weights always come from the other game), Detector B was trained on both, and at the 405 marks the ball was known beforehand to be the best find at 200 in raw order and 272 in the scorer's, among the best 3 at 279 and 319, among the best 6 at 310 and 336. The centred square of `-keepc` is cut from the finds of a fixed grid and is no live look, and that form was found afterwards on these games. The line "within 3 ball widths" beside the verdict was added on 2026-12-26 after an independent review.

MacBook, commit cefc50f6, finds of `level`. `b` has players at every look, all others at every 4th. "With strips" is open.

Fairport 05.30, 280 marks in play (near 70, far 210):

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | wrong object | with the strong path | tiles a look | hours as counted |
|---|---|---|---|---|---|---|---|---|---|---|
| `b` | 237 (85%) | 63 (90%) | 174 (83%) | 198 (71%) | 270 (96%) | 4 | 4.9% | 79.6% | 45 | 32.8 |
| `b-hare1-prev` | 191 (68%) | 55 (79%) | 136 (65%) | 165 (59%) | 268 (96%) | 39 | 1.9% | 52.8% | 1.2 | 7.4 |
| `b-hare1s-prev` | 202 (72%) | 60 (86%) | 142 (68%) | 176 (63%) | 261 (93%) | 30 | 8.3% | 56.6% | 1.3 | 7.5 |
| `b-hare2-prev` | 199 (71%) | 58 (83%) | 141 (67%) | 176 (63%) | 256 (91%) | 22 | 10.6% | 59.0% | 2.1 | 8.0 |
| `b-hare2s-prev` | 209 (75%) | 62 (89%) | 147 (70%) | 185 (66%) | 263 (94%) | 11 | 8.4% | 62.4% | 2.1 | 8.0 |
| `b-hare3-prev` | 204 (73%) | 60 (86%) | 144 (69%) | 181 (65%) | 265 (95%) | 13 | 9.5% | 62.2% | 2.9 | 8.5 |
| `b-hare3s-prev` | 210 (75%) | 62 (89%) | 148 (70%) | 188 (67%) | 265 (95%) | 8 | 6.9% | 65.4% | 2.9 | 8.5 |
| `b-hare3-prev-keep` | 211 (75%) | 60 (86%) | 151 (72%) | 184 (66%) | 263 (94%) | 8 | 12.7% | 65.5% | 3.1 | 8.6 |
| `b-hare3-prev-keepc` (replay too good, not for judging) | 223 (80%) | 61 (87%) | 162 (77%) | 191 (68%) | 263 (94%) | 5 | 8.3% | 67.4% | 3.6 | 8.9 |
| `b-hare6-prev` | 212 (76%) | 60 (86%) | 152 (72%) | 185 (66%) | 265 (95%) | 3 | 12.8% | 67.6% | 5.1 | 9.8 |

Lakefront 06.07, 504 marks in play (near 98, far 406):

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | wrong object | with the strong path | tiles a look | hours as counted |
|---|---|---|---|---|---|---|---|---|---|---|
| `b` | 460 (91%) | 86 (88%) | 374 (92%) | 379 (75%) | 497 (99%) | 7 | 1.7% | 86.8% | 60 | 42.1 |
| `b-hare1-prev` | 354 (70%) | 63 (64%) | 291 (72%) | 282 (56%) | 462 (92%) | 56 | 1.9% | 57.3% | 1.4 | 7.7 |
| `b-hare1s-prev` | 434 (86%) | 83 (85%) | 351 (86%) | 350 (69%) | 475 (94%) | 26 | 3.3% | 68.4% | 1.4 | 7.7 |
| `b-hare2-prev` | 399 (79%) | 75 (77%) | 324 (80%) | 321 (64%) | 459 (91%) | 29 | 5.2% | 64.8% | 2.2 | 8.3 |
| `b-hare2s-prev` | 445 (88%) | 86 (88%) | 359 (88%) | 357 (71%) | 486 (96%) | 7 | 2.3% | 73.0% | 2.2 | 8.2 |
| `b-hare3-prev` | 429 (85%) | 77 (79%) | 352 (87%) | 342 (68%) | 475 (94%) | 14 | 3.0% | 69.2% | 3.1 | 8.8 |
| `b-hare3s-prev` | 460 (91%) | 90 (92%) | 370 (91%) | 368 (73%) | 496 (98%) | 4 | 0.3% | 76.1% | 3.0 | 8.7 |
| `b-hare3-prev-keep` | 436 (87%) | 80 (82%) | 356 (88%) | 345 (68%) | 472 (94%) | 8 | 3.7% | 70.8% | 3.2 | 8.8 |
| `b-hare3-prev-keepc` (replay too good, not for judging) | 442 (88%) | 84 (86%) | 358 (88%) | 357 (71%) | 476 (94%) | 6 | 3.3% | 72.5% | 3.7 | 9.2 |
| `b-hare6-prev` | 432 (86%) | 81 (83%) | 351 (86%) | 347 (69%) | 484 (96%) | 6 | 2.2% | 74.3% | 5.3 | 10.1 |

**Against `b`** (points right with the lower end; marks within 3 widths with the interval). No way has a new stretch over 5 s off the ball.

| way | Fairport 05.30 | within 3 widths | Lakefront 06.07 | within 3 widths |
|---|---|---|---|---|
| `b-hare1s-prev` | -12.5 (-18.4) | -22 (-38 to -7) | -5.2 (-10.7) | -29 (-55 to -3) |
| `b-hare2s-prev` | -10.0 (-15.9) | -13 (-28 to +2) | -3.0 (-7.6) | -22 (-42 to 0) |
| `b-hare3s-prev` | -9.6 (-15.6) | -10 (-24 to +5) | 0.0 (-3.8), near +4.1, far -1.0 | -11 (-31 to +8) |
| `b-hare3-prev-keepc` (replay too good, not for judging) | -5.0 (-10.2) | -7 (-21 to +10) | -3.6 (-9.7) | -22 (-54 to 0) |
| `b-hare6-prev` | -8.9 (-13.9) | -13 (-26 to +1) | -5.6 (-12.0) | -32 (-64 to -10) |

Every way fails the closed rule. `b-hare3s-prev` is the first way with a few tiles inside its marks part on a game; there it fails by the hours alone (8.7).

**Against the raw twin,** marks right:

| way | Fairport 05.30 | Lakefront 06.07 | by the rule |
|---|---|---|---|
| `b-hare1s-prev` | +11 (+2 to +20) | +80 (+53 to +117) | better |
| `b-hare2s-prev` | +10 (-6 to +23) | +46 (+25 to +74) | not shown to be better |
| `b-hare3s-prev` | +6 (-2 to +15) | +31 (+12 to +59) | not shown to be better |
| `b-hare3-prev-keep` | +7 (+1 to +12) | +7 (-2 to +17) | not shown to be better |
| `b-hare3-prev-keepc` (replay too good, not for judging) | +19 (+8 to +30) | +13 (-1 to +31) | not shown to be better |

Against `b-hare6-prev`, no verdict: `b-hare2s-prev` -3 (-14 to +7) and +13 (-10 to +45); `b-hare3s-prev` -2 (-13 to +8) and +28 (+10 to +56), with 3 tiles a look in place of 5.

**Balls handed over,** near and far, of 280 and 504. Raw: K = 1 184 (57, 127) and 297 (66, 231); K = 2 198 (60, 138) and 328 (75, 253); K = 3 201 (63, 138) and 347 (81, 266); K = 6 214 (65, 149) and 369 (89, 280). Scorer's: K = 1 190 (61, 129) and 360 (85, 275); K = 2 198 (63, 135) and 371 (90, 281); K = 3 204 (64, 140) and 378 (95, 283). `-keep` 206 and 354, `-keepc` 212 and 368. On Fairport 05.30 the scorer finds the ball hardly more often in the far half, and that is where every way loses.

**The kept place can hold a wrong thing.** Longest hold away from the strong path: on Fairport 05.30 5.7 s for both forms and their twin; on Lakefront 06.07 the same 37.7 s for all, and the next one 20.1 s (`-keep`) and 18.5 s (`-keepc`) against 14.0 s. Time in such holds 223 and 221 s against 169 s.

**Changed against the reports before.** `b` is the same at every mark. `b-hare6-prev` went from 221 to 212 right on Fairport 05.30 (1 won, 10 lost) and from 450 to 432 on Lakefront 06.07 (0 won, 18 lost); within 3 widths from 193 to 185 and from 360 to 347. `b-hare3-prev` went from 210 to 204 and from 444 to 429; within 3 widths from 184 to 181 and from 354 to 342. Two things changed at once, the mended rule for a tile not looked at and players at every 4th look in place of every look; this count does not part them. The earlier rows of these two ways flattered them, and so in all likelihood did those of `b-hare6-prev-twice`, which is being counted again.

**K for the candidate.** The two texts of the rule, both written before a row was read, do not say the same. The first takes K "from the table of the three ways", of those under 8 hours: in that table only K = 1 is (7.5 and 7.7 h). The text for `mined` repeats it as under 8 hours "with their second choosing": then none is, and the most marks right decide, K = 3 (670 of 784, against 654 and 636). That was noticed after the rows were read. Both second choosings are counted and both are reported.

## 2026-12-26 — Planned: two rows that save hours on the retrained Hare's finds, the candidate without a search for players (`-twice-noplayers`) and the Hare at every second look. Written before one of its finds is on the machine that counts

Added to the rule below for the counts on `mined`'s finds. The search of a strip of the field did not pass its own rule for the new model, so the Hare's crops of the whole field stay in the hours, about 4.1 h a game, and the candidate reckons over 8. Two rows each leave out a known part. Both belong to the second round, on both games.

- **`-twice-noplayers`:** the candidate, both its choosings, with no player found at any look. The finds and tiles are the candidate's. It saves the players' search, 0.8 h at every 4th look. Without players the chooser charges no find beside the field for lying far from them, and the camera, which turns to the players where the path has no place, turns to the middle of the picture instead. So "in the picture" can fall where "right" does not; it is printed.
- **`-2nd-twice`:** as ruled before, with the mending: the Hare at every second look with one find, Detector B alone between. Here it is also judged against the candidate.

Known beforehand, from `level`'s finds and for the Hare alone, not for a pointer: without the charge 7 of 74 marks that were not right changed and 2 of 260 right ones were at risk. That was an estimate and not a count of paths. For a pointer nothing is known.

**Judged** by the closed rule against `b` with the hours, as every row, and each against the candidate: "as good as the candidate" only if the paired difference in marks right and the one in marks within 3 ball widths each have an interval that includes zero or lies above it, on both games, and there is no new stretch over 5 s off the ball; otherwise "worse". An interval that includes zero does not show that nothing is lost, so its lower end is given with the word. The two savings are not put together in one row here. "With strips" stays empty for `mined`.

**Order.** Fairport 05.30 may be counted before Lakefront's finds are there. The candidate's K needs both games, so the second round waits for the first round of both.

## 2026-12-26 — Planned: the same ways on the finds of a retrained Hare (`mined`). Written before its finds are on the machine that counts

The Hare trained with its own wrong finds as "not the ball" examples lists the ball as its best find far more often at the marks of these games, and has about a fifth of the wrong finds of 0.3 or more. Every way so far was counted on the finds of the model before it (`level`). The ways are counted again on the finds of `mined`, unchanged, on Fairport 05.30 and Lakefront 06.07. Neither game is in its training; but the arms of that training were compared on marks of these games, and Detector B was trained on both.

**First round.** `b`; `b-hare6-prev`; K = 1, 2, 3 in raw order (`b-hareK-prev`) and in the scorer's order (`b-hareKs-prev`); `b-hare3-prev-keep` and `-keepc`; `b-hare-mix0` (the Hare alone); `b-hare-w1a` and `b-hare-w1d` (one window that follows, without and with Detector B asked). Known beforehand from `level`'s finds on Fairport 05.30, of 280 marks: 195 right for `mix0`, 72 for `w1a`, 177 for `w1d`; on Lakefront 376 of 504 for `mix0`.

**The first path of the candidate** is chosen by the rule already written for `level`'s finds, now among the six ways with K = 1, 2, 3 in both orders: of those inside the closed rule's marks part on both games the one with the fewest tiles a look; if none is, the one with the most marks right on both games together of those under 8 reckoned hours with their second choosing; if none is under 8 hours, the most marks right. At equal numbers raw order goes first, because it needs no scorer.

**Second round.** The candidate (the first path's `-twice`), its `-keep` and `-keepc`, and the Hare at every second look with one find (`-2nd`, with `-twice`) in the order of the candidate. If a keeping form is better than its twin by the rule for these forms, its `-twice` is counted too and is the candidate.

**Judged** by the closed rule against `b` with the hours, as before; beside it the paired interval within 3 ball widths. "The retrained Hare helps this way" only if the paired difference in marks right to the same way on `level`'s finds has its interval above zero on both games and there is no new stretch over 5 s off the ball. For raw against the scorer's order the paired difference is given for each K.

**Said in the first line of the result.** The scorer's weights were fitted on `level`'s finds of the other game and are used unchanged on `mined`'s; they are not fitted again. The chooser's prices and the limits of the ways (0.2, 0.3, 0.4) were set on `level`'s scores and stay too: if `mined` scores lower or higher as a whole, that is part of the result.

**Third game, Fairport 05.28:** `b` and what leads after both rounds: the way inside the marks part on both games with the fewest hours; if none is inside, the one with the most marks right on both games together of those under 8 hours. With it goes `level`'s candidate if that is another way. Nothing is chosen on that game.

The 150 px limit and the ideas of low priority wait behind this.

## 2026-12-26 — Intervals already reported, read again with the marks of each draw: no verdict changes

Commit cefc50f6 mends what the entry below names. The saved rows of the finished counts were judged again. The net counts stay; only the intervals move, by up to 5 points at the lower end. Lower end of the difference in marks right against `b`, marks in play, in points:

| way | Fairport 05.30, was | now | Lakefront 06.07, was | now |
|---|---|---|---|---|
| `b-hare6-prev` | -13.6 | -10.6 | -6.0 | -6.2 |
| `b-hare6-prev-twice` | -10.0 | -8.1 | -5.2 | -5.5 |
| `b-hare-h` | -19.6 | -15.1 | -19.0 | -16.4 |
| `b-hare-h-twice` | -19.6 | -15.2 | -17.5 | -15.7 |
| `b-hare-mix0` | -24.6 | -22.3 | -24.0 | -28.1 |
| `b-hare-mix0r` | -27.5 | -24.1 | -19.0 | -20.1 |
| `b-hare-mix0rs` | -27.9 | -25.6 | -19.4 | -23.2 |

Within 3 ball widths, second choosing against the first path: `b-hare6-prev` +18 (+6 to +28) and +75 (+27 to +103); `b-hare-h` +12 (0 to +22) and +69 (+30 to +95).

The ways with a few tiles were counted with finds of tiles not looked at and with the last place carried over half-time. `b-hare6-prev` and its second choosing are counted again; `b-hare-h` is not, it failed by far and the mending can only take finds away from it.

**Detector B's list ends at 12 finds a frame.** Every frame has 12, the last with a score of 0.08 in the middle. Of the tiles the Hare points at in raw order, 29 and 32% (K = 1), 49 and 50% (K = 3), 58 and 58% (K = 6) have no find in the list. At the marks where the ball lies in such a pointed tile this happens at 0 of 153 and 1 of 223, 3 of 196 and 5 of 344, 5 of 217 and 9 of 387: at most 2% of the marks can have been lost to the cut.

## 2026-12-26 — Mended before the count: what a pointer way may see, its intervals and its hours; and two forms that keep the last place (`-keep`, `-keepc`). Written before any row of a way in the scorer's order is read

An independent review read the code of these counts. Four faults touch the rows of every way with a few tiles; they are mended before the ways in the scorer's order, the candidate and the row with the Hare at every second look are counted. A count of the first of these on the unmended code was running when this was written; it is not used.

**Mended.**

1. *A find of a tile that was not looked at.* The tiles overlap by 64 px, and a find in the overlap was given to a way if any tile it lies in was looked at. Now only if the tile whose centre is nearest to it was. The saved finds do not say which tile made them, so this is the strict reading; the truth lies between the two. Measured from the finds alone, balls handed over in raw order fall from 188 to 184 of 280 (K = 1), 200 to 198, 201 to 201 and 216 to 214 (K = 2, 3, 6) on Fairport 05.30, and from 318 to 297 of 504, 343 to 328, 361 to 347 and 375 to 369 on Lakefront 06.07.
2. *The Hare at every second look:* the scorer now reads only the looks at which the Hare searched. The plan below had left that as a flattering remainder.
3. *A half begins anew:* Detector B's last place and the players seen last no longer cross the half-time gap. The players belong to every way that has them at every 4th look.
4. *Intervals.* The passages are drawn again and again; the net count of a draw was divided by the marks of the game and not by the marks of that draw. Now by its own. All intervals from here on are of this kind.

**Hours.** The tile between two looks is charged only where the path has a place. The second choosing needs the frames between the looks, so the film is read once more: 0.21 h, of which 0.05 was charged. The hours reported come from `tiles-all.csv`. The hours in the printed game table charge `-twice` double and are not used.

**A folder is one setting.** `count_ways` writes down the inputs and options a folder was begun with and refuses to go on with others.

**Said beside the rule, no change of it.** The closed rule judges "right", within 5 degrees, which is looser than the goal of 3 ball widths. After the review, on 2026-12-26, the same paired interval for "within 3 widths" was added beside it.

**Limits that stay.** The tile between two looks and the centred square of `-keepc` are cut from the finds of a fixed grid; a live tile centred there would see a ball at its edge worse and a ball at a grid edge better. Detector B's saved list ends at 12 finds a frame, so a ball in a tile looked at can be missing if 12 surer finds lie elsewhere; how often such a tile has no find in the list is counted. "Gaps over 5 s" counts all stretches without a position; the closed rule's stretches count if a mark in play lies in them, whole; two sightings 101 frames apart count as 5.05 s. A look that a finder lacks shifts the count of every second look. Near and far part at 1,000 px in a picture 2,160 high.

**Two forms that keep the last place.** They were found afterwards on these two games, by a replay with a copy of the chooser: K = 3 in raw order went from 212 to 226 right of 280 and from 443 to 447 of 504 with the centred form. That replay had the unmended rule of point 1. Today a pointer way forgets Detector B's last place as soon as one look finds nothing.

- `-keep`: the last place is Detector B's best kept find of 0.2 or more at the latest look that had one, in the same half. The grid tile that holds it is looked at until a new find of 0.2 or more replaces it.
- `-keepc`: the same with a square of 560 px centred on the last place in place of the grid tile. It counts as a tile of its own at every look. Its finds are all saved finds inside it.

Counted on both games: `b-hare3-prev-keep` and `-keepc` against `b-hare3-prev`, and for the candidate's K `b-hareKs-prev-keep` and `-keepc` against `b-hareKs-prev`. Judged by the closed rule against `b` with the hours. A form is "better than its twin" only if the interval of the marks right lies above zero on both games and it has no stretch over 5 s off the ball where the twin has none; else "not shown to be better". Printed beside it: time on a wrong object and the longest hold away from the strong path, because a kept place can hold a wrong thing. If a form is better than its twin for the candidate's K, the candidate takes it as its first path; if both are, the one with more marks right on both games together. 0.2 is not changed.

**Order in one folder a game:** the ways in the scorer's order and their twins, `b-hare3-prev-keep` and `-keepc`, the Hare at every second look with its second choosing, and `b-hare6-prev-twice` once more under the mended rule; then, with K chosen, the candidate's forms.

## 2026-12-26 — Result, second game: with a second choosing `b-hare6-prev` has 86% of the marks within 3 widths on Lakefront 06.07 and fails the closed rule by the interval only

Detector B was trained on this game too. MacBook, commit 25248a80, 504 marks in play (near 98, far 406). Players at every look for `b` and `b-hare6-prev`, at every 4th for `b-hare-h`. "With strips" waits for the measured ratio.

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | wrong object | with the strong path | tiles a look | hours as counted | with players every 4th look | with strips |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `b` | 460 (91%) | 86 (88%) | 374 (92%) | 379 (75%) | 497 (99%) | 7 | 1.7% | 86.8% | 60 | 42.1 | 39.7 | - |
| `b-hare6-prev` | 450 (89%) | 91 (93%) | 359 (88%) | 360 (71%) | 491 (97%) | 3 | 1.4% | 76.0% | 5.3 | 12.5 | 10.1 | |
| `b-hare6-prev-twice` | 454 (90%) | 91 (93%) | 363 (89%) | 435 (86%) | 491 (97%) | 3 | 1.3% | 77.9% | 6.3 | 13.9 | 11.5 | |
| `b-hare-h` | 408 (81%) | 80 (82%) | 328 (81%) | 319 (63%) | 457 (91%) | 30 | 5.6% | 65.9% | 1.8 | 5.7 | 5.7 | |
| `b-hare-h-twice` | 411 (82%) | 80 (82%) | 331 (82%) | 388 (77%) | 459 (91%) | 31 | 6.0% | 67.3% | 2.8 | 7.0 | 7.0 | |

**Within 3 ball widths by the mark's distance from a look, before and after**

| way | at a look (231) | 4 frames away (244) | other (29) | all, net (interval) |
|---|---|---|---|---|
| `b-hare6-prev` | 191 (83%) to 194 (84%) | 150 (61%) to 220 (90%) | 19 to 21 | +75 (+17 to +153) |
| `b-hare-h` | 157 (68%) to 162 (70%) | 137 (56%) to 199 (82%) | 25 to 27 | +69 (+19 to +135) |

- **Closed rule against `b`:** `b-hare6-prev-twice` -1.2 points, lower end -5.2 (may be -4), near +5.1, far -2.7, no new stretch over 5 s: it fails by the lower end alone, and by the hours. `b-hare-h-twice` -9.7 (-17.5), near -6.1, far -10.6: fails on the marks, at 7.0 hours.
- **Right positions against the first path:** `b-hare6-prev` 5 won, 1 lost, +4 (-1 to +10); `b-hare-h` 4 and 1, +3 (-2 to +9).
- **Longest hold on a wrong object** against the strong path 12.0 s for both, before 37.7 s; by the marks none and 2.0 s, as before.
- **Both games.** 646 of 784 marks within 3 widths (82%) for `b-hare6-prev-twice`, 577 (74%) for `b`. The gain is at the marks 4 frames away; at a look it is 83 to 84%, so there the limit is now how close Detector B's find lies to the ball, or whether the path is on it at all. The interval is wide because these marks come in runs.
- **Neither way is inside the closed rule's marks part on both games,** so the second choosing alone does not name a design. Its first path has to lose fewer balls.

## 2026-12-26 — Result, first game: a second choosing with a tile between two looks (`-twice`) brings 18 more marks within 3 widths to `b-hare6-prev` on Fairport 05.30; both ways still fail the closed rule

Detector B was trained on this game. The tile between two looks was found to help on these marks before (`+tile`, below). MacBook, commit 25248a80, 280 marks in play (near 70, far 210). Hours with players at every look as counted for `b` and `b-hare6-prev`, at every 4th look for `b-hare-h`. The column "with strips" is empty until the ratio is measured on real frames.

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | wrong object | with the strong path | tiles a look | hours as counted | with players every 4th look | with strips |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `b` | 237 (85%) | 63 (90%) | 174 (83%) | 198 (71%) | 270 (96%) | 4 | 4.9% | 79.6% | 45 | 32.8 | 30.4 | - |
| `b-hare6-prev` | 221 (79%) | 62 (89%) | 159 (76%) | 193 (69%) | 260 (93%) | 3 | 13.8% | 68.8% | 5.1 | 12.2 | 9.8 | |
| `b-hare6-prev-twice` | 227 (81%) | 62 (89%) | 165 (79%) | 211 (75%) | 268 (96%) | 5 | 13.5% | 70.6% | 6.1 | 13.6 | 11.2 | |
| `b-hare-h` | 215 (77%) | 61 (87%) | 154 (73%) | 187 (67%) | 262 (94%) | 11 | 10.7% | 62.8% | 1.9 | 6.3 | 6.3 | |
| `b-hare-h-twice` | 215 (77%) | 61 (87%) | 154 (73%) | 199 (71%) | 264 (94%) | 14 | 10.7% | 64.5% | 2.9 | 7.6 | 7.6 | |

**Within 3 ball widths by the mark's distance from a look, before and after**

| way | at a look (146) | 4 frames away (104) | other (30) | all, net (interval) |
|---|---|---|---|---|
| `b-hare6-prev` | 119 (82%) to 121 (83%) | 56 (54%) to 68 (65%) | 18 to 22 | +18 (+5 to +35) |
| `b-hare-h` | 114 (78%) to 115 (79%) | 55 (53%) to 63 (61%) | 18 to 21 | +12 (0 to +25) |

- **Closed rule against `b`:** both fail on the marks. `b-hare6-prev-twice` -3.6 points (lower end -10.0), near -1.4, far -4.3; `b-hare-h-twice` -7.9 (-19.6), near -2.9, far -9.5. No new stretch over 5 s. `b-hare-h-twice` is under 8 hours, `b-hare6-prev-twice` is not.
- **Right positions against the first path:** `b-hare6-prev` 6 marks from wrong to right and none back, +6 (+1 to +12). `b-hare-h` 2 and 2, 0 (-4 to +4).
- **Holds on a wrong object** against the strong path: longest 7.7 s for both, before 7.7 and 11.0 s; by the marks 3.7 and 3.2 s, before 3.7 and 2.4 s. Time on a wrong object hardly moves.
- **What it says.** The tile sharpens a path that is already on the ball, and it does so where it was meant to, between the looks. It does not find a lost ball: marks without a position stay 31 and 47 (31 and 46 before). `b-hare6-prev-twice` has more marks within 3 widths than `b`, 211 to 198, +13 (-3 to +30), with 10 fewer right.
- **Correction of the hours in the plan for the candidate (below).** A second choosing takes 1.01 h for the choosing, not 0.68: it works on twice the looks. So the candidate needs 8.0 hours on Fairport 05.30 and 8.2 on Lakefront 06.07 before its first path's own tiles, not 7.7 and 7.9. What follows from it is unchanged.

## 2026-12-26 — Planned: a cheaper form beside the candidate, the Hare at every second look (`b-hare1s-prev-2nd-twice`); hours in two columns. Fixed before a way in the scorer's order is counted

Known beforehand: in a throwaway table of this morning on Fairport 05.30 the Hare at every second look handed over 174 balls against 206 at every look (193 with two tiles at the last place), and `b-hare-h` lacked finds with fewer looks of the Hare. This row is a hedge in case the Hare's crops of the whole field do not become cheaper; if they do, the candidate stays the design.

**The form.** Nothing else differs from `b-hare1s-prev` and `-twice`.

- The Hare searches at the first look of each half and at every second look after it, so every 16th frame. A half begins where two looks are farther apart than usual.
- At the Hare's looks Detector B sees at most 2 tiles: the one at its own best kept find of the look before (0.2 or more, as in `b-hareK-prev`), and the one at the best find of the Hare in the scorer's order. If both are the same tile it is seen once and not replaced by another.
- At the looks between, Detector B sees the one tile at its own best kept find of the look before. If there was none it sees nothing at that look.
- The scorer's order, its weights and the limit of 200 px are the candidate's. The scorer still reads the Hare's finds of all looks of the game when it counts how often something is found at a place; a real search at every second look would give it half of them. That flatters this row a little and is not corrected.
- The path from these finds is chosen a second time with a tile between two looks, as for the candidate. Players at every 4th look.

**Counted** once, on Fairport 05.30 and Lakefront 06.07, in the candidate's folders and on its commit: the closed rule against `b` with all columns, its first path without the second choosing beside it, and the marks gained and lost against the candidate with the interval. K stays 1 whatever K the candidate gets.

**Hours in two columns, for every pointer way from now on.** "As counted" is the reckoned number of all tables so far. "With strips" is the same with the hours of the Hare's crops of the whole field multiplied by the ratio that is measured today on real frames for searching the field in strips in place of single crops. The column stays empty until that number is there. A ratio from a made-up picture is not used. The closed rule is judged on the hours as counted.

## 2026-12-26 — Planned: the candidate, the pointer in the scorer's order with a second choosing (`b-hareKs-prev-twice`), its third game Fairport 05.28, and its limit of 150 px. Fixed before a way in the scorer's order is counted

Written while `-twice` is being counted on Fairport 05.30 with its table unread, and before a tile or a path of `b-hareKs-prev` is counted.

**The candidate.** The first path is one of `b-hare1s-prev`, `b-hare2s-prev`, `b-hare3s-prev` (entry below). The second choosing is the one of `-twice`, unchanged: one tile of Detector B at the frame between two looks. K is taken from the table of the three ways:

1. Of the ways inside the marks part of the closed rule on both games (points, near and far, no new stretch over 5 s), the one with the fewest tiles a look, both games' means averaged.
2. If none is inside, the one with the most marks right, both games added, of those whose reckoned hours are under 8 on both games.
3. If none is under 8 hours on both games, the one with the most marks right. (This third step was added here; the order given had two.)

**Counted,** in the same folders and on the same commit as the three ways: the candidate on Fairport 05.30 and Lakefront 06.07, players at every 4th look. The closed rule against `b` with all columns; against its first path the marks gained and lost with the interval; and within 3 ball widths, before and after, in three groups of marks: at a look, 4 frames away, other.

**The third game.** Fairport 05.28, whose marks no pointer way has been judged on: `b`, `b-hare6-prev`, the candidate's first path and the candidate, same columns. The scorer's weights are those fitted on the other two games together (`weights_fit_both.json`). K is not chosen again there. Detector B was trained on all three games, so none of the three says how the candidate does on a game new to Detector B. The scorer has not seen Fairport 05.28.

**The limit beside the field.** For the candidate alone the Hare's finds farther than 150 px beyond the outline are dropped before the best K are taken (`b-hareKs-prev-150-twice`), on Fairport 05.30 and Lakefront 06.07, against the candidate. The scorer's probabilities are the same; its count of finds elsewhere is not made again on the narrower finds. 100 px is not counted: 8 of 280 and 22 of 504 marks lie beyond it, more than the closed rule allows to be lost.

**Known beforehand: the hours.** With the Hare's crops of the whole field at every look and a second choosing, the reckoned hours are 7.7 on Fairport 05.30 and 7.9 on Lakefront 06.07 before the first path's own tiles, and each tile a look adds 0.62. The first path needs about one tile or more. So the candidate cannot pass the hours part of the closed rule in this form, whatever its marks. Its marks say whether it is worth making the Hare's part cheaper.

**Order.** The candidate and the third game go before the limit. Finds of the best 24, `-8c12` and the score map are counted only when the computer would stand idle; `mix0v` is not counted, and neither are the limits of 150 and 100 px for `mix0`, `b-hare6-prev` and `b-hare-h`.

## 2026-12-26 — Planned: the pointer's tiles chosen in the scorer's order (`b-hare1s-prev`, `b-hare2s-prev`, `b-hare3s-prev`). Fixed before a tile or a path is counted

Known beforehand: the scorer's three pieces were chosen on the marks of these two games (its weights always come from the other game), and Detector B was trained on both. At 405 marks of the two games the ball is the Hare's best find at 200 in raw order and at 272 in the scorer's; among the best 3 at 279 and 319; among the best 6 at 310 and 336. The results of `b-hare3-prev` and `b-hare6-prev` further below are known too.

**Why.** A pointer needs only the order of the Hare's finds, not their scale, and the scale is what `mix0r` failed on. The scorer's best 3 hold the ball a little more often than the raw best 6. If the paths follow, fewer tiles of Detector B do the same work.

**Counted,** Fairport 05.30 and Lakefront 06.07, MacBook, one commit. `b-hareKs-prev` for K = 1, 2, 3 is `b-hareK-prev` with one change: before the best K are taken, the Hare's finds of the look are put in the order of the scorer's probability (form "whole game", weights fitted on the other game, no threshold; equal ones stay in the Hare's order). The tile at Detector B's own last best find stays, and the chooser reads Detector B's finds alone.

**The twins are counted again.** `b-hare3-prev` and `b-hare6-prev` were counted with players at every look, and Lakefront on another computer. Here all ways have players at every 4th look: the three new ones and, in raw order, K = 1, 2, 3 and 6. `b` stays as it is, players at every look. So every pair is from one count, and the rows of K = 3 and 6 may differ from the tables below.

**Judged.**

1. The closed rule against `b` with the reckoned hours, for each way. The scorer's 7 to 10 s a game are added to nothing.
2. Against its raw twin of the same K a way is "better" only if the interval of the marks right lies above zero on both games and it has no stretch over 5 s off the ball where the twin has none; else "not shown to be better".
3. For K = 2 and 3 in the scorer's order the paired difference against `b-hare6-prev` with its interval, without a verdict.

**Printed:** right, near, far, within 3 ball widths, in the picture, gaps over 5 s, time on a wrong object, with the strong path, tiles a look, hours. Before the paths, for each way: balls handed over, near and far. That is, at how many marks in play Detector B has a find within 60 px of the ball in one of the chosen tiles, at the look nearest to the mark.

Nothing is changed after a count. If a way in the scorer's order with K = 2 or 3 is inside the marks part of the closed rule on both games, it is counted once more as the first path of the second choosing (`-twice`). Counted after `-twice` and before `-8c12`.

## 2026-12-26 — Result, second game: the Hare asked by a signal (`b-hare-h`) fails on Lakefront 06.07 too, at 5.7 hours. It ends here

0.4 and two places were read from a throwaway count on Fairport 05.30; Detector B was trained on all three games, so on a new game its tile will give a sure find less often and the Hare will look more often than here. MacBook, commit 5c2b4212, 504 marks in play (near 98, far 406). Players at every 4th look for `b-hare-h` and `mix0`. `b-hare6-prev` is from the count at commit b7f0d819 on the 4070 laptop; its share with the strong path was not made.

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | wrong object | with the strong path | tiles a look | hours |
|---|---|---|---|---|---|---|---|---|---|---|
| `b` | 460 (91%) | 86 (88%) | 374 (92%) | 379 (75%) | 497 (99%) | 7 | 1.7% | 86.8% | 60 | 42.1 |
| `b-hare-h` | 408 (81%) | 80 (82%) | 328 (81%) | 319 (63%) | 457 (91%) | 30 | 5.6% | 65.9% | 1.8 | 5.7 |
| `b-hare6-prev` | 450 (89%) | 91 (93%) | 359 (88%) | 360 (71%) | 491 (97%) | 3 | 1.4% | - | 5.3 | 12.5; 10.1 with players at every 4th look |
| `mix0` | 376 (75%) | 52 (53%) | 324 (80%) | 292 (58%) | 447 (89%) | 0 | 15.6% | 58.4% | 0 | 6.9 |

- **Read first.** Time on a wrong object in play 5.6%. Longest hold on a wrong object against the strong path: 37.7 s for the path and for the last place, and `b` has the same one; by the marks 2.0 s. Of the last place's 148 holds of 2 s or more against the strong path the tile had a find of 0.4 or more throughout at 9 (65.4 s together, the longest 37.7 s); by the marks at 0 of 1. The Hare searched at 46% of the looks.
- **Closed rule against `b`:** fails on the marks. -10.3 points (lower end -19.0), near -6.1, far -11.3. No new stretch over 5 s without the ball by the marks; 5.7 h is under 8. Hours: film 1.23, reading 0.30, crops 1.93, tiles 1.09, players 0.80, choosing 0.34.
- **Against `mix0`:** 82 marks gained, 50 lost, net +32 (-20 to +77): not clear.
- **Where it loses to `b`:** no position at 57 marks and a wrong one at 39; `b` 12 and 32. The path has 30 gaps over 5 s in play, `b` has 7. As on 05.30 it lacks finds more than it is misled.

**The path's stretches of 5 s or more, more than 60 px from the strong path.** By the marks there is none. The strong path is a stand-in and not the truth.

| at second | frame | length, s | looks in it at which the Hare was asked |
|---|---|---|---|
| 1041 | 20760 | 12.0 | 20 |
| 1054 | 21024 | 5.2 | 6 |
| 1081 | 21560 | 5.6 | 0 |
| 1975 | 39392 | 5.6 | 0 |
| 1992 | 39736 | 8.8 | 1 |
| 2302 | 45904 | 9.2 | 3 |
| 2919 | 58216 | 37.7 | 0 |
| 2958 | 58992 | 7.2 | 1 |
| 3476 | 69320 | 5.2 | 8 |
| 3786 | 75504 | 8.0 | 4 |
| 3873 | 77256 | 6.4 | 1 |
| 4525 | 90248 | 9.2 | 10 |

In three of the twelve the Hare was never asked, in four more at 1 to 3 looks. Two of the twelve, at 2919 and 2958 s, are stretches of `b` too.

**The rule's end.** It said the way ends if it fails on two of the three games. It failed on Fairport 05.30 and here, so it is not counted on Fairport 05.28. `b-hare-h` stays only as the way the second choosing (`-twice`) starts from.

## 2026-12-26 — Planned: what a find costs the path chooser, three other prices for `mix0` (`-8p12`, `-8p24`, `-8c12`). Fixed before a path is counted

**Cut the same day, before a path of any of the three was counted: only `-8c12` is counted.** `mix0r` stands as the count of `-8p12`, for the reason given below. `-8p24` falls away because the finds ranked 13 to 24 by the scorer's probability cost more than a miss. The rule for `-8c12` is unchanged. Added to its table: how many of each game's finds cost less than a miss (2.1) under the curve. The two curves were read before this note, after the rule: a find costs less than a miss from a score of about 0.75 on with the curve of Fairport 05.30, about 0.82 with that of Lakefront 06.07. It is counted after the second choosing (`-twice`).

The idea came from an analysis of the 74 marks of Fairport 05.30 and Lakefront 06.07 at which `mix0` was offered the ball and did not take it; it is counted on the same two games. The scorer's form was found on them too. Its weights and the curve below are always fitted on the other game.

**Why.** The chooser charges -log(score) for a find and 2.1 for a look without one, as if the Hare's score were a probability. It is not: of the finds of 0.5 to 0.6 offered at those marks 25 of 668 are the ball, and each costs 0.61. So a middling find at every look is cheaper than a good ball with gaps. At 51 of the 58 marks where the ball can be followed the looks without it are the largest extra cost. On fixed rival paths, which cannot adapt, the scorer's probability as the price turned 64 of the 74 and put 10 of 260 right marks at risk; a curve on the raw score 47 and 10.

**What was counted already.** `mix0r` (results above) had this price: -log of the scorer's probability, the best 12 by it, a miss at 2.1. It differs from `-8p12` in one thing, the chooser's drop of finds under 0.05. Its finished paths have 38 of the 74 marks right (no position at 23) and 28 of the 260 not (no position at 25). A find under 0.12 costs more than a miss, so the finds that come back in `-8p12` are taken only where they save a new start. This was read before this rule was written.

**The three forms.** The Hare's finds, looks, players and all other costs as in `mix0`; the code of the chooser is unchanged.

- **`-8p12`:** the score of a find is the scorer's probability, form "whole game". The best 12 by it are given. The drop under 0.05 is off.
- **`-8p24`:** the same with the best 24.
- **`-8c12`:** the best 12 by the Hare's score, as today. The score handed on is the share of finds of that score that are the ball, read off one curve: a logistic fit with the logarithm of the odds of the Hare's score as its only input. It rises everywhere, so the order stays, and it goes on below 0.4 without a special case. Fitted on the other game: all marks in play at most 2 frames from a look; at each the best 12 finds of 0.05 or more; the find nearest to the ball and within 3 ball widths of it (30 px at least) is the ball, others that near are left out, all else is not the ball. Each find counts once. Finds the Hare gave less than 0.05 are dropped as today; the drop under 0.05 of the new score is off.

The chooser clips a score at 0.001 (6.9). Two of its steps read the score too and therefore see the new one: a find of 0.3 or more near a place forbids a long jump away from it, and the step that removes fixed things sees the finds that are no longer dropped.

**Judged.** By the closed rule against `b`, with the hours (the scorer's 7 to 10 s a game are added to nothing). Beside it against `mix0` on the same marks: a form is "better than `mix0`" if the interval of the marks right lies above zero on both games and it has no stretch over 5 s off the ball where `mix0` has none; else "not shown to be better".

**Printed for each form:** right, near, far, within 3 ball widths, in the picture, gaps over 5 s, time on a wrong object, with the strong path, marks without a position; of the 74 marks how many are right, of the 260 how many are not. No setting is changed after a count.

**What follows.** The same price was to go into `b-hare6-prev` if `-8p12` or `-8p24` is better. It does not apply there: that chooser reads Detector B's finds, and the Hare only points. So that count falls away.

**The limit of 50 px beside the field is not counted,** neither for `mix0` nor for the pointers, against the plan below: it removes the ball itself at 18 of 280 and 38 of 504 marks. 150 and 100 px stay.

## 2026-12-26 — Result, first game: the Hare asked by a signal (`b-hare-h`) fails on the marks on Fairport 05.30, at 6.3 hours

0.4 and two places were read from a throwaway count on Fairport 05.30; Detector B was trained on all three games, so on a new game its tile will give a sure find less often and the Hare will look more often than here. MacBook, commit 5c2b4212, 280 marks in play (near 70, far 210). Players at every 4th look for `b-hare-h` and `mix0`. `b-hare6-prev` is from the count at commit 50dbf61b.

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | wrong object | with the strong path | tiles a look | hours |
|---|---|---|---|---|---|---|---|---|---|---|
| `b` | 237 (85%) | 63 (90%) | 174 (83%) | 198 (71%) | 270 (96%) | 4 | 4.9% | 79.6% | 45 | 32.8 |
| `b-hare-h` | 215 (77%) | 61 (87%) | 154 (73%) | 187 (67%) | 262 (94%) | 11 | 10.7% | 62.8% | 1.9 | 6.3 |
| `b-hare6-prev` | 221 (79%) | 62 (89%) | 159 (76%) | 193 (69%) | 260 (93%) | 3 | 13.8% | 68.8% | 5.1 | 12.2; 9.8 with players at every 4th look |
| `mix0` | 195 (70%) | 50 (71%) | 145 (69%) | 159 (57%) | 244 (87%) | 1 | 24.0% | 51.1% | 0 | 6.7 |

- **Read first.** Time on a wrong object in play 10.7%. Longest hold on a wrong object against the strong path: 11.0 s for the path, 22.7 s for the last place; by the marks 2.4 s and 3.7 s. Of the last place's 144 holds of 2 s or more against the strong path the tile had a find of 0.4 or more throughout at 2 (10.6 s together, the longest 6.9 s); by the marks at 1 of 2. The Hare searched at 61% of the looks.
- **Closed rule against `b`:** fails on the marks. -7.9 points (lower end -19.6), near -2.9, far -9.5; no new stretch over 5 s without the ball; 6.3 h is under 8. Hours: film 1.23, reading 0.30, crops 2.45, tiles 1.19, players 0.80, choosing 0.34.
- **Against `mix0`:** 48 marks gained, 28 lost, net +20 (0 to +40), at 0.4 h less.
- **Where it loses to `b`:** it has no position at 46 marks and a wrong one at 19; `b` 16 and 27. The ball is among the finds given at 207 marks (`b` 231). So it is short of finds more than it is misled.

**The path's stretches of 5 s or more, more than 60 px from the strong path.** By the marks there is none. The strong path is a stand-in and not the truth.

| at second | frame | length, s | looks in it at which the Hare was asked |
|---|---|---|---|
| 1082 | 21328 | 5.3 | 8 |
| 1251 | 24664 | 6.1 | 13 |
| 1628 | 32088 | 6.5 | 1 |
| 1638 | 32280 | 11.0 | 1 |
| 1764 | 34760 | 7.7 | 18 |
| 1866 | 36784 | 5.3 | 1 |
| 1985 | 39120 | 7.7 | 18 |
| 3292 | 64872 | 6.9 | 3 |
| 3647 | 71880 | 7.3 | 16 |

The Hare was asked at least once in each. In four of the nine it was asked at 1 to 3 looks only: there Detector B's tile was sure of something else than the strong path for nearly the whole time. `b` itself has two such stretches, at 1641 s (7.7 s) and 3714 s (8.9 s); the first falls into the one at 1638 s.

## 2026-12-26 — Planned: the pointer with the Hare's finds beyond 150, 100 and 50 px dropped (`b-hare6-prev-M`, `b-hare-h-M`). Fixed before a path is counted

50 px was chosen after the table of finds and marks by distance beyond the outline on these two games was seen; 150 and 100 px were planned before any count.

**Why here.** Where the chooser reads the Hare's own finds, a narrower limit throws away the ball itself at the marks beyond it (beyond 50 px 18 of 280 on Fairport 05.30, 38 of 504 on Lakefront 06.07). A pointer only says where Detector B looks, and Detector B's own tile at the last place can follow a ball beyond the limit.

**Counted,** both games, M = 150, 100 and 50: `b-hare6-prev-M` and `b-hare-h-M`, each as its way without M (`b-hare6-prev`, `b-hare-h`), with the Hare's finds farther than M beyond the outline dropped before its best places are taken, so that places inside move up. Detector B's finds are not narrowed. `mix0-50` goes beside `mix0-150` and `mix0-100` as a row for completeness.

**Read:** the closed rule against `b` with all its columns, and each way against the same way without M; hours with the crops such a search takes; and for every limit the marks in play whose ball lies beyond it and how many of them the way still has right. Counted last, after `b-hare-h`, the second choosing and `mix0-24`.

## 2026-12-26 — Result, second game: the finds scored again gain on Lakefront 06.07, but not clearly, and stay far behind `b`. The re-scoring ends here

The scorer's form was found on the marks of this game and Fairport 05.30; the weights used here come from Fairport 05.30 alone. MacBook, commit 5c2b4212, 504 marks in play (near 98, far 406). Players at every 4th look for the three `mix0` ways.

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | wrong object | with the strong path | hours |
|---|---|---|---|---|---|---|---|---|---|
| `b` | 460 (91%) | 86 (88%) | 374 (92%) | 379 (75%) | 497 (99%) | 7 | 1.7% | 86.8% | 42.1 |
| `mix0` | 376 (75%) | 52 (53%) | 324 (80%) | 292 (58%) | 447 (89%) | 0 | 15.6% | 58.4% | 6.9 |
| `mix0r` | 399 (79%) | 70 (71%) | 329 (81%) | 314 (62%) | 472 (94%) | 8 | 2.6% | 59.9% | 6.9 |
| `mix0rs` | 397 (79%) | 53 (54%) | 344 (85%) | 303 (60%) | 465 (92%) | 0 | 13.6% | 61.5% | 6.9 |

- **Closed rule against `b`:** both fail. `mix0r` -12.1 points (lower end -19.0), near -16.3, far -11.1; `mix0rs` -12.5 (-19.4), near -33.7, far -7.4. `mix0`: -16.7 (-24.0).
- **Against `mix0`:** `mix0r` 56 marks gained, 33 lost, net +23 (-5 to +51); `mix0rs` 44 gained, 23 lost, net +21 (-9 to +54). "Clearly better" was fixed as an interval above zero on each of both games. It holds on neither game, for neither way.
- **At the marks the scorer does what it was made for:** the best find is within 60 px of the ball at 287 marks, not 185; one of the 12 given at 376, not 340.
- **What the path is lost to changes.** Where the path has a place and is not right, `mix0` lies beside the field at 38 marks, `mix0rs` at 2; on a player `mix0` at 61 and `mix0rs` at 86. The scorer takes the path away from what lies beside the field and leaves it on players, as on 05.30.
- **The scale:** `mix0r` has no position at 75 marks and a wrong one at 30; `mix0` 6 and 122; `mix0rs` 0 and 107. The longest run in which `mix0` was with the strong path and `mix0r` has no position is 2.0 s.
- **Not shown to be better than `mix0`:** +23 and +21 marks here with intervals that reach below zero, -7 and -3 on Fairport 05.30. As a mending of `mix0`'s path the re-scoring ends. What stays is the finding that the outline and the furniture change which finds rank high; it goes on as an input for trainings, not as a filter.
- **By the rules:** `b-hare-h` is not counted on these finds. `mix0-24` is counted in place of `mix0rs24`, because `mix0rs` was right at 3 marks fewer than `mix0` on 05.30.

**Table a of the margins: where the Hare's wrong finds lie, both games.** Bands beyond the outline drawn by hand. Finds of 0.3 or more for each look of the game; wrong ones for each look at a mark; how often the best find is wrong and lies there; the marks in play whose ball lies there.

| band | 05.30: finds a look | wrong a look | best find wrong | marks (280) | 06.07: finds a look | wrong a look | best find wrong | marks (504) |
|---|---|---|---|---|---|---|---|---|
| inside | 4.81 | 4.40 | 55 | 221 | 2.86 | 2.72 | 63 | 405 |
| 0 to 25 px | 1.26 | 1.02 | 13 | 22 | 1.10 | 0.77 | 15 | 42 |
| 25 to 50 px | 1.36 | 1.46 | 20 | 19 | 0.90 | 0.81 | 31 | 19 |
| 50 to 100 px | 1.86 | 1.82 | 22 | 10 | 2.97 | 2.78 | 101 | 16 |
| 100 to 200 px | 2.67 | 2.56 | 28 | 6 | 4.15 | 4.23 | 109 | 20 |
| over 200 px | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 2 |

Beyond 50 px lie 210 of the 319 wrong best finds on 06.07 and 50 of 138 on 05.30, and 38 of 504 and 18 of 280 marks in play. The Hare's crops end at 200 px.

## 2026-12-26 — Planned: the path is chosen a second time, with one tile of Detector B at the frame between two looks (`-twice`). Fixed before it is counted

The idea came from the split of marks on Fairport 05.30 and Lakefront 06.07; 280 px is half of one tile and was not fitted. Detector B was trained on both games. An independent reviewer warned that a tile centred on an already wrong path cannot bring it back, and that a confident wrong find in the last tile keeps the Hare from being asked; the columns on wrong objects are there to show it.

**Why.** Snapping the finished path to one tile's surest find at the frame between two looks brought it within 3 ball widths at more marks on both games (result above), but one frame at a time and only at marks. Here the finds between the looks go to the chooser.

**`X-twice`,** for X = `b-hare6-prev` and `b-hare-h`, both games:

1. The path of X is chosen as X is, from its looks at every 8th frame.
2. At the frame 4 after each look, if the next look is 8 after it, Detector B sees one tile of 560 px centred on that path's place there: its saved finds at that frame not more than 280 px away sideways nor up and down. The place is the one the finished path has at that frame today: on the straight line between sightings at most 1 s apart. Where the path has no place, no tile is seen and the look is empty.
3. The path is chosen once more, from X's own finds at the looks and these between them, at every 4th frame, with the settings the strong path is chosen with. It reads Detector B's finds alone. There is no third choosing.

The saved finds come from the fixed tiles of the whole field and were cut to the best of the whole picture, so weaker finds in a tile may be missing. Players are those X had: at a look between, the ones seen last.

**Charged:** X's own hours; one tile and one frame read in full at every look between, whether there was a place or not; the second choosing, twice as long as the first because it has twice the looks.

**Read:** the closed rule against `b` with all its columns; the three groups of marks (at a look, 4 frames away, other) with within 3 ball widths, right and median distance; time on a wrong object; the longest hold on a wrong object; against X: at how many marks a right position became wrong and a wrong one right.

**What follows.** If `b-hare-h-twice` is inside the marks part of the closed rule on both games and under 8 hours by its own counts, it is the design for a game not used so far.

**What it cannot show.** The marks lie mostly on multiples of 4. In a video 6 of 8 frames are neither a look nor 4 frames from one, and only 59 marks of the two games lie there.

**Added to the reading of `b-hare-h`, before its count was read:** every stretch of 5 s or more in which its path is on a wrong object by the marks, or more than 60 px from the strong path, with its time and whether the Hare was asked during it.

## 2026-12-26 — Result: one tile or one window at the frame between two looks brings the path to the ball there (`+tile`, `+window`)

The idea came from the split of marks on Fairport 05.30 and Lakefront 06.07; 128 px, 0.3, 280 px and 0.2 are the sizes of one crop and one tile and the two standing limits, none was fitted. Detector B was trained on both games. MacBook, commit 84e06f7c, on the finished paths of `b`, `b-hare6-prev` and `mix0`; no path was chosen again. The Hare's finds are those saved at the marks (up to 100 px beyond the outline), Detector B's those of its fixed tiles at every 4th frame.

**All marks in play.**

| game | way | within 3 widths | right (near, far) | median distance, widths | points right against `b` (interval) | within 3 widths, net marks against itself (interval) |
|---|---|---|---|---|---|---|
| 05.30 (280) | `b` | 198 (71%) | 237 (63, 174) | 0.37 | | |
| | `b` `+window` | 217 (78%) | 236 (63, 173) | 0.19 | -0.4 (-1.1 to 0.0) | +19 (2 to 44) |
| | `b` `+tile` | 214 (76%) | 237 (63, 174) | 0.19 | 0.0 (0.0 to 0.0) | +16 (3 to 37) |
| | `b-hare6-prev` | 193 (69%) | 221 (62, 159) | 0.29 | -5.7 (-13.6 to 0.4) | |
| | `b-hare6-prev` `+window` | 206 (74%) | 220 (62, 158) | 0.18 | -6.1 (-13.9 to 0.0) | +13 (1 to 28) |
| | `b-hare6-prev` `+tile` | 203 (72%) | 221 (62, 159) | 0.18 | -5.7 (-13.6 to 0.4) | +10 (2 to 23) |
| | `mix0` | 159 (57%) | 195 (50, 145) | 1.52 | -15.0 (-24.6 to -6.1) | |
| | `mix0` `+window` | 174 (62%) | 195 (50, 145) | 0.30 | -15.0 (-24.6 to -6.1) | +15 (3 to 31) |
| | `mix0` `+tile` | 178 (64%) | 200 (50, 150) | 0.30 | -13.2 (-21.8 to -5.0) | +19 (6 to 39) |
| 06.07 (504) | `b` | 379 (75%) | 460 (86, 374) | 0.42 | | |
| | `b` `+window` | 424 (84%) | 459 (86, 373) | 0.22 | -0.2 (-1.0 to 0.4) | +45 (6 to 98) |
| | `b` `+tile` | 441 (88%) | 463 (87, 376) | 0.19 | 0.6 (-0.2 to 1.4) | +62 (13 to 129) |
| | `b-hare6-prev` | 360 (71%) | 450 (91, 359) | 0.42 | -2.0 (-6.0 to 1.6) | |
| | `b-hare6-prev` `+window` | 412 (82%) | 447 (91, 356) | 0.22 | -2.6 (-6.5 to 1.0) | +52 (11 to 108) |
| | `b-hare6-prev` `+tile` | 427 (85%) | 450 (91, 359) | 0.18 | -2.0 (-6.0 to 1.8) | +67 (12 to 142) |
| | `mix0` | 292 (58%) | 376 (52, 324) | 1.46 | -16.7 (-24.0 to -9.9) | |
| | `mix0` `+window` | 344 (68%) | 376 (52, 324) | 0.28 | -16.7 (-24.0 to -9.7) | +52 (9 to 113) |
| | `mix0` `+tile` | 362 (72%) | 382 (52, 330) | 0.23 | -15.5 (-22.4 to -9.1) | +70 (10 to 152) |

**By group: within 3 widths, right, median distance.** At a look nothing changes (146 marks on 05.30: `b` 118, 123, 0.17; `b-hare6-prev` 119, 123, 0.16; `mix0` 100, 107, 0.25. 231 marks on 06.07: 197, 208, 0.16; 191, 205, 0.14; 135, 145, 0.29).

| game | way | 4 frames away: as it is | `+window` | `+tile` | other frames: as it is | `+window` |
|---|---|---|---|---|---|---|
| 05.30 (104; 30) | `b` | 59 (57%), 85, 1.34 | 75 (72%), 85, 0.21 | 75 (72%), 85, 0.19 | 21, 29, 1.74 | 24, 28, 0.31 |
| | `b-hare6-prev` | 56 (54%), 71, 1.24 | 65 (62%), 71, 0.22 | 66 (63%), 71, 0.18 | 18, 27, 1.86 | 22, 26, 0.31 |
| | `mix0` | 43 (41%), 64, 7.22 | 53 (51%), 64, 0.83 | 62 (60%), 69, 0.27 | 16, 24, 2.69 | 21, 24, 0.34 |
| 06.07 (244; 29) | `b` | 157 (64%), 223, 1.68 | 201 (82%), 222, 0.26 | 219 (90%), 226, 0.20 | 25, 29, 0.29 | 26, 29, 0.23 |
| | `b-hare6-prev` | 150 (61%), 222, 1.75 | 199 (82%), 219, 0.26 | 217 (89%), 222, 0.19 | 19, 23, 0.42 | 22, 23, 0.25 |
| | `mix0` | 143 (59%), 216, 2.02 | 194 (80%), 216, 0.27 | 213 (87%), 222, 0.21 | 14, 15, 10.63 | 15, 15, 0.45 |

`+tile` has no saved look at the other frames (30 and 29 marks); they stay as they are.

**How often a find was taken, and what the snap broke.** Order: `b`, `b-hare6-prev`, `mix0`.

| game | form | a find taken | wrong became right | right became wrong | now within 3 widths | no longer within 3 widths |
|---|---|---|---|---|---|---|
| 05.30 | `+window` (134 marks between looks) | 117, 107, 110 | 0, 0, 1 | 1, 1, 1 | 26, 19, 17 | 7, 6, 2 |
| | `+tile` (104 with a saved look) | 84, 77, 68 | 0, 0, 5 | 0, 0, 0 | 17, 11, 20 | 1, 1, 1 |
| 06.07 | `+window` (273) | 243, 240, 231 | 2, 1, 2 | 3, 4, 2 | 53, 57, 55 | 8, 5, 3 |
| | `+tile` (244) | 231, 225, 223 | 5, 2, 8 | 2, 2, 2 | 66, 71, 74 | 4, 4, 4 |

- **Every way gains in both forms on both games,** and each interval of the marks within 3 widths lies above zero. `+tile` breaks less than `+window`.
- **85% within 3 widths:** on 06.07 `b` `+tile` is above it (441 of 504, 87.5%) and `b-hare6-prev` `+tile` just under (427, 84.7%). On 05.30 the best is 78% (`b` `+window`); the strong path itself is at 81% there.
- **The closed rule does not move:** right within 5 degrees is a matter of the path, not of the place between looks. `b-hare6-prev` still fails by the interval's lower end on both games, and by its far marks on 05.30. In the picture, gaps and time on a wrong object are unchanged by design and were not counted.
- **What the marks cannot tell:** they lie mostly on multiples of 4. In a video 6 of 8 frames are neither a look nor 4 frames from one, and only 30 and 29 marks lie there. `+window` was tried at them, `+tile` was not. The shares over all marks are therefore not shares of the video.
- **Hours for 90 minutes, reckoned from the standing constants, not timed:** `+tile` 0.67 more (one tile 0.62, the frame read in full 0.05); `+window` 0.33 more for the ways with the Hare, 0.42 for `b` (one crop at each of the 7 frames between looks, all frames read in full).

## 2026-12-26 — Planned: a position at the frames between two looks, from one window of the Hare or one tile of Detector B (`+window`, `+tile`). Fixed before it is counted

The idea came from the split of marks on Fairport 05.30 and Lakefront 06.07; 128 px, 0.3, 280 px and 0.2 are the sizes of one crop and one tile and the two standing limits, none was fitted. Detector B was trained on both games.

**Why.** At the frames it looked at, `b` is within 3 ball widths of the ball at 81 and 85% of the marks in play; 4 frames away at 57 and 64%, where the strong path, which looks there, holds 76 and 95%.

**What is counted** (`between_looks.py`), on the paths of `b`, `b-hare6-prev` and `mix0` as they are, both games. At a mark whose frame is no multiple of 8 the way's position at that frame, as the path fills it in today, may be replaced:

- **`+window`:** by the Hare's surest find of 0.3 or more at that frame, not more than 128 px away sideways nor up and down: one crop of 256 px centred on the path. The finds are those saved at the marks; they reach only 100 px beyond the outline.
- **`+tile`:** by Detector B's surest saved find of 0.2 or more at that frame, not more than 280 px away sideways nor up and down: one tile of 560 px centred on the path. It has saved looks at every 4th frame only; a mark at any other frame stays as it is and is counted apart. The saved finds come from the fixed tiles of the whole field, not from a tile centred on the path.

Without such a find the position stays, and a missing position stays missing. No path is chosen again and no camera planned again: in the picture, gaps and time on a wrong object stay as they are.

**Read:** in the groups at a look, 4 frames away and at other frames, before and after: within 3 ball widths, right (within 5 degrees), median distance in ball widths; how often a find was taken; at how many marks a right position became wrong, and one within 3 widths no longer was. Then all marks in play by the closed rule against `b` as it is, and each way against itself. Hours are reckoned from the standing constants: for `+window` one crop at every frame and every frame read in full, for `+tile` one tile at the frame between two looks.

If it helps, the proper form comes after it: the finds between the looks given to the chooser.

## 2026-12-26 — Result, first game: the Hare's finds scored again (`mix0r`, `mix0rs`) do not help the path on Fairport 05.30

The scorer's form was found on the marks of this game and Lakefront 06.07; the weights used here come from Lakefront 06.07 alone. MacBook, commit 5c2b4212, 280 marks in play (near 70, far 210). `b` and `mix0` came out as in the count at commit 50dbf61b. Players at every 4th look for the three `mix0` ways. The scoring took 9 s.

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | wrong object | with the strong path | hours |
|---|---|---|---|---|---|---|---|---|---|
| `b` | 237 (85%) | 63 (90%) | 174 (83%) | 198 (71%) | 270 (96%) | 4 | 4.9% | 79.6% | 32.8 |
| `mix0` | 195 (70%) | 50 (71%) | 145 (69%) | 159 (57%) | 244 (87%) | 1 | 24.0% | 51.1% | 6.7 |
| `mix0r` | 188 (67%) | 55 (79%) | 133 (63%) | 158 (56%) | 266 (95%) | 13 | 4.6% | 47.9% | 6.7 |
| `mix0rs` | 192 (69%) | 51 (73%) | 141 (67%) | 155 (55%) | 239 (85%) | 0 | 30.7% | 52.0% | 6.7 |

- **Closed rule against `b`:** both fail. `mix0r` -17.5 points (lower end -27.5), near -11.4, far -19.5; `mix0rs` -16.1 (-27.9), near -17.1, far -15.7. `mix0`: -15.0 (-24.6).
- **Against `mix0`:** `mix0r` 26 marks gained, 33 lost, net -7 (-25 to +10); `mix0rs` 15 gained, 18 lost, net -3 (-22 to +13). No difference can be told from chance, and neither is clearly better, so `b-hare-h` is not counted on these finds.
- **The scale, as expected:** `mix0r` has no position at 75 of the 280 marks and a wrong one at 17; `mix0` none missing and 85 wrong; `mix0rs` 1 missing and 87 wrong.
- **A resting ball is not eaten:** the longest run in which `mix0` was with the strong path and `mix0r` has no position is 3.7 s, by the marks 1.2 s. For `mix0rs` 0.4 s.
- **Why better finds bring nothing:** one of the 12 finds given is within 60 px of the ball at 208 marks (203 for `mix0`), the best one at 157 (142). Where `mix0rs` is not right it lies on a player at 60 marks (feet 34, body 13, head 13), on the outline at 14, in the open field at 11, beside the field at 2; `mix0`: player 49, outline 15, open field 19, beside 2. The path is lost to players, and the scorer knows only the place and the furniture.
- **What follows by the rule for 24 finds:** `mix0rs` is right at fewer marks than `mix0` here, so `mix0` with 24 finds in the Hare's own order (`mix0-24`) is counted in place of `mix0rs24`.

**Where within 3 ball widths is lost: between the looks.** From the rows of the counts above and of the pointer ways; no new path. Marks in play within 3 ball widths of the path, median distance in ball widths in brackets. The first group is on a frame that is a multiple of 8, the second 4 frames from one, the third elsewhere.

| way | 05.30: at a look (146) | 4 frames away (104) | other (30) | 06.07: at a look (231) | 4 frames away (244) | other (29) |
|---|---|---|---|---|---|---|
| `b` | 118, 81% (0.17) | 59, 57% (1.34) | 21, 70% (1.74) | 197, 85% (0.16) | 157, 64% (1.68) | 25, 86% (0.29) |
| `b-hare6-prev` | 119, 82% (0.16) | 56, 54% (1.24) | 18, 60% (1.86) | 191, 83% (0.14) | 150, 61% (1.75) | 19, 66% (0.42) |
| `mix0` | 100, 68% (0.25) | 43, 41% (7.22) | 16, 53% (2.69) | 135, 58% (0.29) | 143, 59% (2.02) | 14, 48% (10.63) |
| strong path, looks at every 4th frame | 125, 86% (0.17) | 79, 76% (0.19) | 23, 77% (0.82) | 198, 86% (0.16) | 231, 95% (0.20) | 27, 93% (0.25) |

Right within 5 degrees, `b`: 123, 85, 29 and 208, 223, 29 marks; `b-hare6-prev`: 123, 71, 27 and 205, 222, 23; `mix0`: 107, 64, 24 and 145, 216, 15; strong path: 132, 88, 30 and 208, 237, 29. The strong path against its own looks: 204 of 250 (82%) at them and 23 of 30 between on 05.30; 429 of 475 (90%) and 27 of 29 on 06.07. At its looks `b` is nearly as close as the strong path; between them it is not. With the strong path's share between the looks `b` would be at about 220 of 280 (79%) and 455 of 504 (90%).

## 2026-12-26 — Planned: 24 finds a look for the chooser in place of 12, in the scorer's order (`mix0rs24`). Fixed before `mix0rs` or it is counted

**Why.** At the 414 marks in play of Fairport 05.30 and Lakefront 06.07 with a look of the Hare within 2 frames, the path of `mix0` is not right at 138. At 64 of them the chooser was never given the ball: at 56 it stood below the twelfth place of its look, at 5 `remove_fixed` took it, at 3 it was not listed. In the scorer's order it is among the twelve at 97 of the 138, in the Hare's own order at 79; a list of 24 in the Hare's own order would hold it at 21 more. That was read on these two games, so 24 is shaped on them.

**`mix0rs24`** is `mix0rs` with the cut at 24 everywhere it is made: the finds file, `clip_path.thin` (`--top`) and the shared framer (`select_framer_finds`, 12 unless set). Both games, the closed rule against `b`, beside it `mix0` and `mix0rs`.

- It is counted only if `mix0rs` is right at no fewer marks in play than `mix0` on both games. If it is worse on either, `mix0` with 24 finds in the Hare's own order (`mix0-24`) is counted in its place.
- Its price is the chooser's time: linking grows with the square of the finds a look. The chooser's seconds for 12 and for 24 stand beside the table, from the same count, two paths at a time.

## 2026-12-26 — Result: the Hare points, Detector B's finds alone (`b-hare3`, `b-hare3-prev`, `b-hare6-prev`). All three fail on both games; the hours fail too

The ways are as committed and were not shaped on either game. Detector B was trained on both games. Marks in play; right is within 5 degrees; `mix0` and `b` for comparison. "Hours" are for 90 minutes on the laptop, first with players at every look (as these ways were counted), then reckoned with players at every 4th look (these paths were not chosen that way).

**Fairport 05.30** (MacBook, commit 50dbf61b, 280 marks: near 70, far 210)

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | wrong object | with the strong path | tiles a look | hours | hours, players every 4th |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `b` | 237 (85%) | 63 (90%) | 174 (83%) | 198 (71%) | 270 (96%) | 4 | 4.9% | 79.6% | 45.0 | 32.8 | 30.4 |
| `b-hare3` | 195 (70%) | 58 (83%) | 137 (65%) | 168 (60%) | 266 (95%) | 16 | 1.7% | 58.4% | 2.6 | 10.7 | 8.3 |
| `b-hare3-prev` | 210 (75%) | 61 (87%) | 149 (71%) | 184 (66%) | 265 (95%) | 12 | 10.9% | 63.9% | 2.9 | 10.9 | 8.5 |
| `b-hare6-prev` | 221 (79%) | 62 (89%) | 159 (76%) | 193 (69%) | 260 (93%) | 3 | 13.8% | 68.8% | 5.1 | 12.2 | 9.8 |
| `mix0` | 195 (70%) | 50 (71%) | 145 (69%) | 159 (57%) | 244 (87%) | 1 | 24.0% | 51.1% | 0 | 9.1 | 6.7 |

**Lakefront 06.07** (4070 laptop, commit b7f0d819, 504 marks: near 98, far 406; `mix0` from the earlier count of the same finds, commit 4e664475, where `b` is judged alike at all 504 marks). The share with the strong path was not made in this count.

| way | right | near | far | within 3 widths | in the picture | gaps over 5 s | wrong object | tiles a look | hours | hours, players every 4th |
|---|---|---|---|---|---|---|---|---|---|---|
| `b` | 460 (91%) | 86 (88%) | 374 (92%) | 379 (75%) | 497 (99%) | 7 | 1.7% | 60.0 | 42.1 | 39.7 |
| `b-hare3` | 384 (76%) | 69 (70%) | 315 (78%) | 301 (60%) | 481 (95%) | 24 | 2.0% | 2.7 | 11.0 | 8.6 |
| `b-hare3-prev` | 444 (88%) | 92 (94%) | 352 (87%) | 354 (70%) | 485 (96%) | 14 | 1.9% | 3.1 | 11.2 | 8.8 |
| `b-hare6-prev` | 450 (89%) | 91 (93%) | 359 (88%) | 360 (71%) | 491 (97%) | 3 | 1.4% | 5.3 | 12.5 | 10.1 |
| `mix0` | 376 (75%) | 52 (53%) | 324 (80%) | 292 (58%) | 447 (89%) | 0 | 15.6% | 0 | 9.3 | 6.9 |

**The closed rule** (points against `b`, lower end of the interval by passage; may be at most 2 fewer, not below 4 fewer, near and far each at most 4 down). No way has a new stretch over 5 s without the ball.

| way | 05.30 | near, far | 06.07 | near, far |
|---|---|---|---|---|
| `b-hare3` | -15.0 (-24.3) | -7.1, -17.6 | -15.1 (-23.2) | -17.3, -14.5 |
| `b-hare3-prev` | -9.6 (-17.5) | -2.9, -11.9 | -3.2 (-8.1) | +6.1, -5.4 |
| `b-hare6-prev` | -5.7 (-13.6) | -1.4, -7.1 | -2.0 (-6.0) | +5.1, -3.7 |

`b-hare6-prev` on Lakefront 06.07 fails on the marks only by the lower end of its interval; on Fairport 05.30 it fails every part but the last.

**What it says.** The tile at the last place brings most of what more places of the Hare do not: with three places it adds 15 right marks on 05.30 and 60 on 06.07. On 05.30 it also holds on to wrong things: the time on a wrong object goes from 1.7% to 10.9%. With Detector B's finds alone the chooser is given the ball at 176, 201 and 216 of 280 marks on 05.30 (within 60 px); `b` gives it at 231, `mix0` at 203. Whole-field crops at every look cost 4.0 to 4.2 hours, so no form that asks the Hare at every look and looks at more than two tiles comes under 8 hours.

## 2026-12-26 — Planned: `mix0` on the Hare's finds scored again with where they lie and how often something is found there (`mix0r`, `mix0rs`). Fixed before any path is chosen

The scorer's form was found on the marks of Fairport 05.30 and Lakefront 06.07 by ranking at the marks; its weights for each game come from the other. Limits: two games, each fit on 190 or 307 finds of the ball; the three pieces were picked after a fuller scorer had been seen on the same marks; the weights fitted on both games have had no honest test.

**Why.** The Hare sees 256 px and no more. Two things it cannot see tell much about a find: how far it lies inside or outside the outline, and "furniture", how often the Hare has a find of 0.3 or more at the same place (15 px) in looks more than 10 s away. At 405 marks in play of the two games the ball is the Hare's best find at 200, scored again at 272, for Detector B at 306. A scorer with motion between two looks, the players' boxes and crowding as well came to 258, so the one used here (`rescore.py`) has only the Hare's score, the place and the furniture. Those 405 are marks with a look of the Hare within 2 frames and say how it ranks; the counts here judge all marks in play by the path, and the two are not to be set side by side.

**`mix0r`.** The Hare's finds of the whole field, each score replaced by the scorer's probability, then exactly as `mix0`: the best 12 of a look by the new score, the same chooser, the charge `beside`, players at every 4th look. Furniture in the form "whole game": looks before and after, more than 10 s away, because the path is chosen after the recording has been looked at. Weights: Fairport 05.30 with those fitted on Lakefront 06.07; Lakefront 06.07 with those fitted on Fairport 05.30; Fairport 05.28 with those fitted on both. No game is judged with weights that saw its marks; `rescore.py` refuses such a pair.

The scorer comes before the cut to 12, so it changes which 12 finds the chooser sees. The chooser's own `remove_fixed` sees only those 12 and removes what recurs at a spot through an unbroken run of 60 s or more. Given for `mix0`, `mix0r` and `mix0rs`: at how many marks in play one of the 12 lies within 60 px of the ball, at the nearest look, at most 4 frames away.

**Written down before counting, read from the scorer's own check and the chooser's code, no path chosen:** the chooser drops every find under 0.05, and one under about 0.12 costs more than a miss. No find of the Hare lies under 0.05. As probabilities the ball stays at 0.05 or more at 128 of the 156 marks that listed it on Fairport 05.30 and at 186 of 244 on Lakefront 06.07, and 809 of 8,589 and 644 of 10,161 looks have no find left. So `mix0r` is expected to lose positions by its scale alone.

**`mix0rs`: the scorer's order on the Hare's own scale.** Over all finds of a game, both halves together, the find with the nth highest probability gets the nth highest score the Hare gave in that game; of equal probabilities the one with the higher score of the Hare comes first. It uses no marks and has no number to choose. The chooser gets as many finds at each score as with `mix0`; only which finds are high changes. All else as `mix0r`. Both are counted, so that the cost of the scale alone can be seen.

**Judged,** each of the two, by the closed rule against `b`, and against `mix0` beside it. "Clearly better than `mix0`" means more marks right in play on both games, with the interval by passage above zero on each. Then `b-hare-h` is counted on the finds of the better one as well (`b-hare-hr` or `b-hare-hrs`), as a way of its own.

**Looked at before the table is trusted:**

- The probabilities are lower than the Hare's scores, and the chooser weighs a score against a fixed price for a miss. If either loses mostly by having no position where `mix0` had one, that is said and nothing is changed on it here.
- Furniture must not eat a ball that rests for long. Listed: the runs of looks at which `mix0` is on the ball (by the marks) or within 60 px of the strong PC's path, and `mix0r` or `mix0rs` has no position, with their lengths.

Beside the usual columns: what the path lies on at the marks where it is not right (near the ball, a player, the outline, beside the field, open field). Hours: those of `mix0`; the scoring is arithmetic on saved finds, and its seconds for a game are given.

## 2026-12-26 — Planned: what the 200 px beside the field cost and give (`mix0-150`, `mix0-100`). Fixed before a table or a path is counted

**Why.** 70% (260 of 370) of the Hare's wrong best finds lie beside the field or on its outline. Its finds are kept up to 200 px beyond the outline; that was widened from 100 px before any result, so that balls out of play are not lost. The two narrower limits were planned with it, for a way still to be chosen; `mix0` is that way now.

**First a table, no path** (`beyond_outline.py`), for Fairport 05.30 and Lakefront 06.07, by distance beyond the outline (inside, 0 to 25 px, 25 to 50, 50 to 100, 100 to 200): the Hare's finds of 0.3 or more a look among the best 12; at the looks beside a mark in play the wrong ones of them (over 60 px from the ball) and how often the best find is wrong and lies there; the marks in play whose ball lies there, and at how many the Hare lists it within 60 px.

**Then `mix0` with the finds beyond 150 px and beyond 100 px dropped,** before the list is cut to the best 12, so that finds inside move up. All else as `mix0`. Judged by the closed rule against `b`, and beside it against `mix0`; the marks in play beyond the outline are shown apart, because there a narrower limit can cost. Hours with the crops such a search takes.

No game shaped these two limits. A limit of 50 px would be read off the table; it is counted only if the table shows most wrong finds beyond 50 px and few marks, and its first line would then say that it was shaped on these games.

## 2026-12-26 — Planned: the Hare's scores read on Detector B's scale (`mix0m` to `mix3m`). Fixed before a curve or a path is counted

**Why.** The chooser pays minus the logarithm of a find's score, and takes 0.8 from the Hare for as sure as 0.8 from Detector B. It is not: the Hare's ball has a middle score of 0.87 and its best wrong find 0.76, Detector B's ball 0.67. Every way with both finders' finds in one chooser lost to the Hare alone.

**The map.** One rising map from the Hare's score to the score at which Detector B's finds are right as often:

1. For each finder, all its finds at the looks (every 8th frame) at most 4 frames from a mark in play, the best 12 of a look, as the chooser gets them. A find is right if it lies within 3 ball widths of the ball's place at that look, never under 30 px, the place taken from the marks as everywhere (a straight line between marks); a look without a known place stays out. Every other find is wrong, a spare ball too.
2. The finds in order of score are cut into 20 groups with equally many right finds. Each group gives one point: its mean score and its share of right finds. Neighbours that fall are joined until the shares rise (pool adjacent violators). The curve goes in straight lines from (0, 0) through the points and stays level after the last.
3. The map takes a Hare score to the Detector B score with the same share. Where the Hare's share is above Detector B's highest, it gives the score of Detector B's last point.

**Leave one out.** The map for a judged game is made from the marks of the OTHER two (Fairport 05.30, Lakefront 06.07, Fairport 05.28); for Sullivan 06.06 later from all three. Nothing else is fitted. Detector B was trained on all three games, so its curve is too good, and the map gives the Hare too low a score rather than too high.

**Shown before any path is chosen:** both curves and the map for each of the three, with the number of right finds behind every point, and how far the three maps lie apart. If they differ by more than 0.1 anywhere between Hare scores of 0.3 and 0.9, that is said in the result's first line: one map would then not do for a new game.

**Ways.** `mix0m`, `mix1m`, `mix2m`, `mix3m`: `mix0` to `mix3` as they are, with the Hare's finds read through the map first. The order of the Hare's finds does not change, so `mix0m` looks at the same finds as `mix0` and pays other prices. In `mix1m` to `mix3m` the tile of the last best kept find can change as well.

**Judged** by the closed rule against `b` on the marks in play, as every way, and beside it against the same way without the map. No game shaped it: the form was written down before a curve was seen, and each game's map comes from the others. If `mix0m` is right at no more marks than `mix0` on two of the three games and none of `mix1m` to `mix3m` passes, it ends.

**`mix0v`,** whose rule is below, is counted once, on Fairport 05.30, after these.

## 2026-12-26 — Planned: the Hare points only when Detector B's one tile has no sure find (`b-hare-h`). Fixed before it is counted

0.4 and two places were read from a throwaway count on Fairport 05.30; Detector B was trained on all three games, so on a new game its tile will give a sure find less often and the Hare will look more often than here.

**Why.** Every way that hands both finders' finds to one chooser lost to the Hare alone, because the two score on different scales. In `b-hareK` the Hare only says where Detector B looks and the chooser reads Detector B's finds alone. But there the Hare searches the whole field at every look, and under 8 laptop hours that leaves 2.1 tiles a look, with players at every 4th look (6.7 h without a tile, 0.62 h for each).
Here the Hare searches only when it is needed.

**`h`.** At every 8th frame:

1. At the first look of a half Detector B sees every tile. The Hare does not search there.
2. At every other look Detector B sees one tile, the one that holds the last place (of the fixed grid of 45, the one whose centre is nearest, as in `b-hareK`).
3. If that tile has no find of 0.4 or more, or there is no last place yet, the Hare searches the whole field with 200 px around it at the same look, and Detector B also sees the tiles of the Hare's two best finds. A tile already seen is not seen or charged twice, and no third find takes its place.
4. The best of Detector B's finds of 0.2 or more in all tiles seen at the look is the new last place. Without one the last place stays. Detector B is never asked for the whole field again before the next half.
5. The chooser reads Detector B's finds in the tiles seen, and nothing of the Hare's.

The throwaway count went down the Hare's list until it had two tiles more; here it is the tiles of the two best finds, one or none if they share a tile. So its numbers (206 of 280 marks with the ball seen, 2.2 tiles, 61% of the looks with the Hare, about 6.5 h) are near these and not the same. It counted finds at the marks, not a chosen path.

**Charged.** The Hare's 300 crops at the looks where it searches, every tile seen, players at every 4th look, the film, the reading and one choosing. Reading is charged as if the Hare's three pictures were needed at every look, which is a little too much.

**Judged** by the closed rule against `b` on the marks in play: at most 2 points fewer right, the lower end of the interval not below 4 points fewer, near and far each not more than 4 points down, no new stretch over 5 s without the ball; and under 8 laptop hours for 90 minutes. Shaped on Fairport 05.30; Lakefront 06.07 and Fairport 05.28 are its test. Nothing is changed between the games. If it fails on two of the three it ends.

**Read first,** in this order:

- time on a wrong object in play;
- the longest hold on a wrong object. A hold is a run of looks, one after the other, 2 s or more from first to last, with the last place more than 60 px from the strong PC's path (a stand-in, not the truth); beside it the same by the marks (10 degrees or more off), which cover about 2% of the play;
- at how many of these holds the tile had a find of 0.4 or more at every look after the hold's first, so that the Hare was never asked. This is what the signal cannot notice;
- the share of looks at which the Hare searched, for each game.

Then the table as for the other ways, with the longest stretch of the chosen path away from the strong path for every way.

**What it cannot show.** Detector B's saved list was cut to its best finds over the whole field, so with fewer tiles weaker finds would move up. The tiles are those of the fixed grid.

## 2026-12-26 — Result, one game: no way for an ordinary PC keeps up with Detector B on Fairport 05.30. Two of three games still to count

`level-no-unchecked-near`, whole-field finds with 200 px around the field, chosen with `beside`, code `287954f9`. 280 marks in play (near 70, far 210) in 129 passages, about 2% of the play. One game alone chooses nothing. "3 w": within 3 ball widths. Hours: sum of the parts for 90 minutes on an i7-1270P. Asks: whole-field passes of
Detector B for 1,000 looks. Strong path: share of 8,123 looks within 60 px of the strong PC's path, which is a stand-in, not the truth; it is itself within 3 ball widths at 87.4% of the marks in play of the three games.

| way | right | near | far | 3 w | in picture | gaps over 5 s | time on a wrong object | hours | asks | strong path |
|---|---|---|---|---|---|---|---|---|---|---|
| strong PC (`release-beside`) | 250 (89%) | 66 | 184 | 227 | 273 | 3 | 4.7% | - | every 4th frame | itself |
| `b` | 237 (85%) | 63 | 174 | 198 | 270 | 4 | 4.9% | 32.8 | 1,000 | 79.6% |
| `mix0d` | 201 (72%) | 52 | 149 | 165 | 252 | 1 | 15.4% | 12.4 | 154 | 56.8% |
| `mix0` | 195 (70%) | 50 | 145 | 159 | 244 | 1 | 24.0% | 6.7 | 0 | 50.7% |
| `w1d` | 177 (63%) | 49 | 128 | 135 | 217 | 13 | 20.1% | 8.2 | 119 | 40.6% |
| `w5d` | 165 (59%) | 50 | 115 | 137 | 210 | 7 | 33.4% | 8.1 | 105 | 49.7% |
| `follow-g` | 154 (55%) | 55 | 99 | 135 | 225 | 18 | 10.5% | 5.6 | 90 | 49.6% |
| `hare-f` | 149 (53%) | 57 | 92 | 129 | 238 | 15 | 10.7% | 6.7 | 118 | 43.0% |
| `w5a` | 123 (44%) | 38 | 85 | 101 | 199 | 4 | 32.3% | 3.4 | 3 | 41.2% |
| `w1e` | 120 (43%) | 27 | 93 | 92 | 196 | 8 | 16.1% | 6.9 | 97 | 39.0% |
| `w1a` | 72 (26%) | 21 | 51 | 46 | 152 | 7 | 34.8% | 3.9 | 37 | 21.5% |

All fail the closed rule against `b`; the nearest, `mix0d`, by 36 marks (95%: 13 to 62). **Reliable,** against the stand-in: `w1d` finds out 113 of 220 stretches on another place and corrects 9 for the rest of their length; `w1e` 113 and 4 of 220, `mix0d` 101 and 3 of 197, `w5d` 80 and 3 of 216. The marks have 0 to 3 such stretches, too few to judge.
So the doubts notice about half, and what is then done with Detector B's answer puts almost nothing right. Five candidates held at once almost never ask: their longest hold on a wrong thing is 45 minutes.

**`f` and `g`** (code `2f3e513f`). The limits 0.2 and 2 of 5 were read off Fairport 05.30's marks; Detector B was trained on all three games. Both fail against `b`: `f` by 88 marks (95%: 49 to 144), `g` by 83 (40 to 142). `g` is as good as `f`: with one checked candidate the Hare adds only the frames between the looks. Near the camera both keep
close to `b` (57 and 55 of 70 against 63), far away they do not (92 and 99 of 210 against 174): one candidate starts from the best find of a single look, and the chooser's strength, all finds over time, is lost. The check itself works: by the marks the longest time to a doubt on a wrong thing is 5.7 s (`f`) and 8.5 s (`g`), with `w1a` it was 394 s.
Droughts: `f` asks 1,016 times (885 from doubt), none unanswered for longer than 2.4 s, 12% of the asks at looks where Detector B has nothing of 0.2; `g` 772 times, the longest 14.2 s, 15%.

**Lakefront 06.07, the first test of `f` and `g`** (code `2f3e513f`, 504 marks in play, near 98, far 406; time on a wrong object: in play). Both fail here too, far away as on Fairport 05.30, but here `f` has 49 marks more than `g`, where on Fairport 05.30 the two are equal (no interval for it): what the Hare is worth to one checked candidate differs by game.

| way | right | near | far | 3 w | in picture | gaps over 5 s | time on a wrong object | hours | asks | strong path |
|---|---|---|---|---|---|---|---|---|---|---|
| strong PC (`release-beside`) | 474 (94%) | 82 | 392 | 456 | 494 | 3 | 1.4% | - | every 4th frame | itself |
| `b` | 460 (91%) | 86 | 374 | 379 | 497 | 7 | 1.7% | 42.1 | 1,000 | 86.8% |
| `mix0` | 376 (75%) | 52 | 324 | 292 | 447 | 0 | 15.6% | 6.9 | 0 | 58.3% |
| `hare-f` | 311 (62%) | 56 | 255 | 251 | 432 | 13 | 11.9% | 6.1 | 73 | 51.2% |
| `follow-g` | 262 (52%) | 61 | 201 | 226 | 397 | 19 | 18.5% | 4.9 | 45 | 55.9% |
| `w1a` | 42 (8%) | 20 | 22 | 34 | 300 | 23 | 20.2% | 3.2 | 9 | 9.7% |

Against `b` in play (95%): `mix0` -84 (-123 to -50), `f` -149 (-222 to -93), `g` -198 (-339 to -100), `w1a` -418 (-659 to -236). Droughts: `f` 741 asks, longest 12.4 s, 5 over 10 s with 5% of the asks; `g` 461, longest 5.6 s.

## 2026-12-26 — Planned: Detector B checks the finished path (`b-hare-mix0p`), and at the Hare's best finds (`mix1` to `mix3`). Fixed before any of these paths is counted

The signal was read on Fairport 05.30's marks; Detector B was trained on all three games.

**Why.** The chooser is strong because it has all finds over time; `f` and `g` took them away. Here it keeps them, and Detector B looks at a few tiles behind it or in front of it. Behind it, on Fairport 05.30: at the finished path of `mix0` Detector B has a find of 0.2 or more within 3 ball widths at 2 or more of the 5 looks nearest the mark at
180 of the 195 marks where the path is right and at 13 of the 65 where it is wrong (at 12 of the 20 where it is near the ball).

**`mix0p`.** The Hare over the whole field, and the path chosen from its finds (`mix0`). Then, no number new (0.2, 3 ball widths and never under 6 px a width, 2 of 5, tile 560 px, all as in `f`):

1. A round: at every look where the path has a place, bridged ones too, Detector B sees one tile centred on it, unless an earlier tile of that look holds the place with 3 ball widths around it. In a tile only Detector B's finds count from then on. If there was a new tile, the path is chosen again from what is left. Three rounds at most.
2. A look is refused if Detector B is on the path at fewer than 2 of 5 looks, the five around it, because the game is over; at the end of a half the five nearest. Where the path has no place it is not on it. A refused stretch is a run of refused looks of 1 s or more from the first to the last.
3. After the last round the whole field is asked for once for each stretch still refused, at its middle look, and there only Detector B's finds count. Then the path is chosen the last time. It is not checked again; the places it took without a tile are counted (`never_checked`).

Charged: every tile, every reading again (each look on its own at 0.234 s, or the whole video at 0.056 s a look if that is less), every choosing, every ask.

**`mix0v`** (added 2026-12-26 after `mix1` to `mix3` were counted on Fairport 05.30, and written here after `mix0p` was counted there and before `mix0v` is). The signal was read on Fairport 05.30's marks; Detector B was trained on all three games. As `mix0p` in everything, but in a tile Detector B says yes or no and does not replace the score:

- a find of the Hare that Detector B also sees (a find of 0.2 or more within 3 ball widths) keeps the Hare's score; one it does not see is dropped; a find of Detector B's own that is not within 3 ball widths of a kept one comes in with its own score;
- at the look of an ask for the whole field only Detector B's finds count, with their own scores, as in `mix0p`;
- the list of a look is cut to its best twelve after the dropping, not before.

Little is expected of it: on Fairport 05.30 the two scales explain about 12 of the 41 marks `mix0p` lost against `mix0`. It is counted once, on Fairport 05.30.

**`mix1`, `mix2`, `mix3`** are as defined on 2026-12-25: Detector B at the tile of its last best kept find and at those of the Hare's best finds, 1, 2 or 3 tiles a look; nothing is new.

**Judged** by the closed rule against `b`. Fairport 05.30 shaped `mix0p`; Lakefront 06.07 and Fairport 05.28 are its test. With the table: at how many marks the ball lies in one of the 1, 2 or 3 tiles, and how many marks would be right if every one `mix0` misses and a finder sees within 60 px were put right
(`two_stage_finds --ceiling`), so that it can be said how much of the way there was closed. "Found out" for `mix0p`: a look refused of the first path takes the place of the added look over the whole field.

**A place it must win** (written before its path there is counted): the kick on Lakefront 06.07 at 858.3 to 862.0 s. `mix0` is wrong at all six marks, `b` right at all six.

**`crops3`, `crops5`** (as defined 2026-12-25, added before any was counted with this hare): beyond the near line the Hare's finds, nearer Detector B's on small crops around the Hare's best 3 or 5 near finds. They are for the weak side of `mix0`, near the camera: 52 of 98 marks on Lakefront 06.07 and 50 of 70 on Fairport 05.30, `b` 86 and 63.

**What it cannot show.** As for `f`: tiles centred on the path, finds saved from tiles on a fixed grid.

## 2026-12-26 — Planned: the model's own wrong finds as "not the ball" examples, and as many random places as control. Fixed before the first frame is mined

**What the wrong finds are** (`wrong_best.py`, `level-no-unchecked-near`, the 874 marks in play of the three games it has not seen: near 235 in 93 passages, far 639 in 228, about 2% of the play; whole field and 200 px around it). The best find is wrong at 370:

| best find | the ball | beside the field | on the outline (25 px) | feet | body | head | other |
|---|---|---|---|---|---|---|---|
| near, 235 | 138 | 44 | 18 | 18 | 8 | 7 | 2 |
| far, 639 | 366 | 166 | 32 | 29 | 25 | 16 | 5 |

57% of the wrong ones lie beside the field, 14% on its outline, 28% on players, and their median score is 0.83. A frame has about 14 to 17 finds of 0.3 or more off the ball. Detector B sees a ball at 53 of the 370, so most are not spare balls. In one window of 256 px laid on the ball the model is right at 752 (86%); of the 122
wrong there, 42 are on players, 41 beside the field or on the outline, 26 close by.

**What it was taught.** 10,188 examples: 8,311 with a ball, 1,349 random empties, all drawn INSIDE the outline, and 528 wrong finds of earlier models from four games. The 200 px beside the field, searched in every look, were hardly ever shown empty.

**Two arms.** Each is the recipe and the examples of `level-no-unchecked-near` (30 epochs, seed 0, plain crops) and as many examples more without a ball:

- `mined`: finds of 0.3 or more on human-marked frames, farther than 3 ball widths from the mark and 60 px from one another. A frame gives at most 2 beside the field or on the outline and 3 others, the best ones.
- `random`: for every mined find one random point in the same zone (beside, on the outline, inside) of the same frame, under the same guard. No find is used. It trains when a card stands idle after `mined`.

If both come out alike, the lesson is to draw empties over the whole searched area. If `mined` is clearly ahead, it is to mine the model's own mistakes.

**Marks.** At most 380 a game, evenly thinned, in play, not doubtful, none held out: Chili 05.27, BU15 06.07, Lakefront 06.10, Western NY 05.30, Cuyahoga Valley 2026.03.21, Hilton 06.08, Irondequoit 06.04, Upper 90 2026.05.10, GUFC 2025.05.13; about 1,730 in all. Hilton and GUFC are held back: mined, never trained on.
The held-out list's own check (`refuse_role`, list sha256 `d0b4eeae01f5`) lets all nine through and refuses each of its twelve games, Chili 07.06 among them; the Chili game here is 05.27. The game judged on, Fairport 05.30, is not Western NY 05.30.

**Guard: no real ball is taught as "not a ball".** Only the 192 px square around a place is taught. A place is dropped if the mark lies in the square, or Detector B, searching the same frame over the whole field and 300 px around it, has a find of 0.2 or more in the square or within 3 ball widths of the place. A pair stays only if both its places pass.
Kept and dropped are counted by zone. Before any training 60 of the mined squares, drawn at random, go to one reader: is a ball visible, yes, no or cannot tell. More than 3 "yes" ends the arm. At most 8,311 pairs, as many as there are examples with a ball.

**What had to be new in the trainer.** An example is a stored window of 768 px, a crop of 256 px is drawn from it at random, and a wrong find in the middle was inside the crop in about one draw of four; the rest taught nothing. An example can now name its place (`around`), and every crop shows it, as with a ball. Both arms use it, the
examples `level-no-unchecked-near` was trained with do not have it and stay as they were.

**Judged** by `arms_at_marks` against `level-no-unchecked-near` with the rule as it stands, on the three games; beside it the one-window column, the table above again, and the share of the held-back squares with a find of 0.3 or more (`mine_finds rate`, for both models, mined and random apart). One seed.

**Order.** 40 marks for the time, then the mining, on the 1060 after the trial of the live search. Training and scoring on the 4070 after the count of Fairport 05.28.

## 2026-12-26 — Plan: the hare follows live at every frame, in one window where the ball should be

**Why.** The ways of `two_stage_finds.py --watch` are counted from whole-field finds at every 8th frame: a find counts as seen if a
searched crop covers it, also at the crop's very edge, where the model itself may see less. Nothing has shown yet that a live search
finds the same. And at every 8th frame the ball can have moved far, so the count searches all crops within 350 px of its expected
place (about 15 to 20). At every frame it has moved a few ball widths at most, and one crop laid on the expected place should do: the
hare's design from the start.

**Method** (`run_every_frame.ps1`, `clip_finds.py --watch 1 --whole-from`). The first half of Fairport 05.30 (a practice game),
`level-no-unchecked-near`, one candidate, Detector B's saved looks at every 8th frame where the watch asks for the whole field.
- `around`: the crops the count searches, at every frame.
- `window`: one crop of 256 px on the expected place if the ball was seen at the frame before, otherwise the crops around it.
First 400 frames of each for the time of a frame, on the graphics chip and on the processor alone; then the whole half. From each the
path is chosen at every 8th and every 4th frame, with `beside`, and at every 8th also with looks where the path is in doubt.
The same half of the counted ways stands beside them.

**`window` is also a way of the count** (settled before the run, like the ways of `run_two_stage.ps1`): on the three whole games, against
`b` by the same closed rule, with the path chosen at every 8th frame (`b-hare-window8`), at every 4th (`window4`), and at every 8th with
Detector B where the path is in doubt and with followers (`window8d`). Its hours come from what it did (`live_tiles.py`): every frame
decoded, its crops charged as single ones, Detector B's looks, the choosings, the followers. Both halves of a game run if the first took
under an hour. In `window8d` the followers' finds are those of the saved whole-field search at every 8th frame, not of a live search.

**While there is no expected place Detector B is asked again and again, the dearest look there is.** So for one candidate in the count
(`b-hare-w1a`) and for the live run `droughts.py` says how many asks come at the start of a half, after a give-up and repeated in the same
drought, how long the droughts are, and at how many repeated asks the hare's saved find over the whole field, followed on, is where Detector B
sees a ball within 2 s. Whether the hare looks over the whole field first is decided from these; it is then designed after Fairport 05.30's
numbers were seen, and tested on the other games.

**Changed on 2026-12-26 before any number was read,** after a second independent read of commit `481bbc17`. It found no leak (Detector B's
finds stay out of the hare and the chooser at frames without an ask; marks and the strong path only score), every frame's crops charged, the
fading by time equal to the old one at a step of 8, and the rounds of `run_two_stage.ps1` sound. Mended:
- a drought is a run of asks with no gap over 2 s, whatever was answered; the first writing cut a drought at every weak answer (kept as a second row);
- the hare "would have known" if its candidate is where Detector B sees the ball at the look that ends the drought. The first writing asked
  for a sure find of Detector B within 2 s, which inside a drought does not exist;
- a wrong stretch is found out only if the first added look comes a second or more before its end in the first path, else it is "too late":
  the looks at a doubt lie exactly where a path comes back by itself. Against the strong path a game is judged from 20 stretches on;
- only a candidate's one window is charged as a single crop, the crops around a place as a batch;
- the live run takes the chooser's settings from the counted way and refuses any other, and refuses finished parts made otherwise.

**Read as.** The count holds live if `around` at every 8th frame is right at no more than 2 points fewer of the marks in play than the
counted `b-hare-w1a`, and has no more stretches over 5 s. `window` is the better design if it is right at no fewer marks than `around`,
within 2 points, for fewer crops. The half has about 140 marks in play (one game, 1% of its play), so either reading is of this game only and chooses nothing alone.
A candidate's worth fades over the time, not look by look (`--worth-frames 8`): at every frame it has faded after the same time as in the
count. The live watch still gives a ball up as much as 0.8 s sooner, because the count can only notice at its next look. Without an
expected place (the start of a half, a ball given up) the hare searches nothing and Detector B is asked at every 8th frame until one of its finds
scores 0.4 or more. Each such look is charged. A stoppage as such asks for nothing.

**Batch checks of `level-no-unchecked-near`, 200 px beyond the outline, first halves** (crops one by one and 16 at once, rule of 2026-12-25):
Lakefront 06.07 on an RTX 4070: 117 looks, no best find changed, 50 of 48,768 finds without a partner, 3.9 times faster. Fairport 05.30 on
a GTX 1060: 99 looks, none changed, 0 of 69,732 without a partner, 2.1 times faster. Both pass.

## 2026-12-26 — Result: of five trainings that have not seen the three whole games, `level-no-unchecked-near` goes on

The tie-break was added after four of the five arms were scored; by the program's earlier default `sized10` would have been named. The
searches of the three games started before the fifth arm, `clean`, was scored.

Seed 0 of each, the whole field searched at every mark, 874 marks in play (near 235 in 93 passages, far 639 in 228, about 2% of play).
"First" is the ball as the best find of the whole field, "one window" as the best find of the single crop around it.

| arm | near first | near one window | far first | far one window | not found near / far |
|---|---|---|---|---|---|
| `plain` | 131 (55.7%) | 211 (89.8%) | 360 (56.3%) | 543 (85.0%) | 6 / 29 |
| `sized10` | 138 (58.7%) | 217 (92.3%) | 352 (55.1%) | 541 (84.7%) | 6 / 28 |
| `no-unchecked-near` | 121 (51.5%) | 208 (88.5%) | 339 (53.1%) | 542 (84.8%) | 5 / 29 |
| **`level-no-unchecked-near`** | **138 (58.7%)** | 213 (90.6%) | **366 (57.3%)** | 539 (84.4%) | 6 / 28 |
| `clean` | 134 (57.0%) | 212 (90.2%) | 344 (53.8%) | 545 (85.3%) | 7 / 41 |

First by game, near and far (Lakefront 06.07: 98 and 406 marks; Fairport 05.28: 67 and 23; Fairport 05.30: 70 and 210):

| arm | Lakefront 06.07 | Fairport 05.28 | Fairport 05.30 |
|---|---|---|---|
| `plain` | 56, 229 | 34, 12 | 41, 119 |
| `sized10` | 62, 222 | 37, 11 | 39, 119 |
| `no-unchecked-near` | 55, 206 | 31, 13 | 35, 120 |
| `level-no-unchecked-near` | 58, 226 | 41, 12 | 39, 128 |
| `clean` | 52, 213 | 40, 9 | 42, 122 |

- **The rule.** `no-unchecked-near` and `clean` are out: far away they are 3.3 and 2.5 points under `plain`, and 2 are allowed. An arm that is out
  far away takes no part near the camera. `level-no-unchecked-near` and `sized10` are tied near the camera, and the first has 14 more far marks.
- **It is not shown to be better.** One seed each; it is 6 far and 7 near marks ahead of `plain`. Its crops are plain, so it costs nothing more.
- **Card and processor agree.** `plain`, `sized10` and `no-unchecked-near` were scored on the processor, the other two on an RTX 4070. `plain` on Fairport 05.28
  scored again on the card: the best find is the same at all 96 marks (scores within 0.0005, places within 0.01 px). Of 67,340 finds of 0.05 or more, counted in
  both files, 102 have no partner within 1 px and 0.01.
- **`clean` cannot tell "cleaner" from "fewer different ones":** only 200 of its 5,599 machine-made positions score 0.9 or more (57 of 1,247 near).
- **The trainings hardly differ in one window** (208 to 217 near, 539 to 545 far). What separates them is what else on the field scores higher than
  the ball. In the window around the ball it is the best find at nine in ten marks, over the whole field at under six in ten. That speaks for looking
  close to where the ball was, and for asking for the whole field only when needed. The window here is laid by the mark itself, so it is the most a
  follower can have.

## 2026-12-26 — Planned: a larger base for "found out" and "corrected", fixed before any count was read

The marks tell where the ball is for 215 seconds of three games (next entry). So:

1. **By the marks, all three games together,** with the counts of each game beside them. The marks for calling a way reliable stay: 9 of 10 stretches of
   2 s or more found out, 8 of 10 corrected. With fewer than 20 such stretches in the three games the word is "too few to judge", never "passed".
2. **Against the strong PC's path** (`release-beside`: Detector B over the whole field at every 4th frame), at every look of the halves. It is a stand-in and
   not the truth: at the marks in play it is within 3 ball widths of the ball at 87.4%. `strong_path.py` holds the definitions:
   apart is more than 60 px away or without a position; looks without a strong place count nowhere and are told; seconds apart for every way
   (seconds of the halves, stoppages included) and, with a first path, the stretches of 2 s or more, how much of them is mended, found out, corrected, and the harm. A way "comes back to the strong path"
   on a game if 9 of 10 stretches are found out, 8 of 10 corrected, and the harm anywhere in the game is at most a tenth of what is mended in the stretches.

Neither chooses anything: the choice stays on the marks and the hours.

## 2026-12-26 — Mended before any count was read: what the replay of the ways for an ordinary PC counts and charges

A second session had `8c8f4d38` read independently. No way sees the truth: marks enter only for scoring, and Detector B's finds reach the
chooser and the followers only at looks that are charged. Several counts were wrong. They are mended in `f9892d29`; no real count had
used them, so this mends the program and does not change a rule after a result.

- **Corrected** meant right from any look over the whole field in the stretch, so the last one decided and it was nearly free. Now: right at
  every known look from the first such look to the end of the stretch.
- **Found out** now takes only looks that the way added to its first path, after the first look of the stretch.
- **New, and read first:** of all known looks in the first path's wrong stretches of 2 s or more, the share that is right in the final path,
  found out or not. A repair that starts from a look of the first path is seen here and not under "found out".
- **Stopped play** is left out of all of these, and the verdict's stretches need a mark in play.
- **Hours:** every choosing of the path is charged (0.09 s for 8 frames each; a way that asks after the game chooses at least twice). The replay
  chooses the whole game each time; a product could choose again only around the changed places, which is not built and not assumed. A look
  asked after the game also pays for reading its frame again, with up to 2 s of video read past (0.234 s).
- **A look Detector B has already seen is not asked again.** Such a look also started followers once more and lost what followers had added to
  it, so this one mending can change the paths of the ways `d` and `d3`, and not only their cost.
- **All looks over the whole field** are told beside those with a known ball and those where the path was already on the ball.
- **The batch check** refuses to pass on fewer than 500 finds of the reference. On the first half of Fairport 05.30 it compares about 27,000.
- The last step opened the paths of ways that were not chosen and would have stopped a count of some ways only.

**What the marks can and cannot say about losses.** A position between two marks is known only if they lie at most 1.25 s apart.

| game | marks in play | passages | passages longer than 5 s | runs without a gap over 1.25 s and longer than 5 s | seconds with a known ball |
|---|---|---|---|---|---|
| Lakefront 06.07 | 504 | 100 | 22 | 7 | 150 |
| Fairport 05.28 | 90 | 25 | 5 | 0 | 18 |
| Fairport 05.30 | 280 | 106 | 23 | 1 | 47 |

So "no new stretch over 5 s on a wrong object" can hardly fail by the marks, and on Fairport 05.28 not at all. That condition rests on the
stretches without a position and on the looks judged by eye, and every result has to say so. "Found out" and "corrected" rest on the
same few seconds.

**Still open:** a find counts if any searched crop holds it, also at the crop's edge, where a real crop finds a ball less well. A real run on every
frame of one half with the leading way comes before a choice is announced.

## 2026-12-26 — Result: near the near line it is the search area that misses the ball, behind the ends and the far line it is the detector

164 marks in play lie beyond the outline of the three whole games (`search_area.py`, Detector B every 4 frames; metres by the ball's size there). Detector B's tiles fill a box 160 px above, 60 px below and 40 px beside the outline's bounding box.

| side | marks (passages) | found | no find although a tile looks | no find, no tile looks |
|---|---|---|---|---|
| far line | 83 (52) | 67 | 15 | 1 |
| left end | 43 (26) | 37 | 6 | 0 |
| right end | 26 (17) | 24 | 2 | 0 |
| near line | 12 (10) | 7 | 1 | 4 |

By game, no find although a tile looks / no tile looks: Lakefront far 5/0, left 2/0, right 1/0, near 1/1; 05.28 far 1/0, near 0/1; 05.30 far 9/1, left 4/0, right 1/0, near 0/2. Behind the two ends a tile looks at every one of the 69 marks.

- Four of 18 looked-at misses were clear, large balls. Three of them (1.4 to 3.9 m beyond the near line) lie 36 to 222 px beyond the box, the fourth 12 px from its edge, so a 33 px ball is cut there.
- **The box can be larger for nothing.** The last row and column of tiles are pulled back over the ones before. Spread to the usual overlap of 64 px, the same 60, 60 and 45 tiles reach 397, 264 (143 to the picture's edge) and 156 px further down, and at the sides 454, 319 and 156 px. That
  would hold all four marks of the near line. Whether the detector then finds the ball is not known, and it is 4 of 874 marks. The overlap lost is where a large near ball could be cut.
- **The Hare has a narrower limit:** its finds more than 100 px beyond the outline are dropped. 31 of the 164 marks lie further out (far line 17, left end 7, near line 6, right end 1); Detector B has a find at 19 of them. With a limit of 150 px 9 marks lie beyond it, with 200 px 5; the crops of a whole-field look
  go from 281, 308, 260 to 301, 328, 284 (150 px) or 315, 344, 300 (200 px). `run_game_test.ps1 -HareMargin` sets it.

**Fixed before any arm of the round is chosen:** the chosen model searches all three games with a limit of 200 px, because a search can be narrowed afterwards and never widened, and the back of the net lies about 2 m behind the line. The choice between the ways for an ordinary PC is made on the finds at 200 px.
All ways are counted there first. Then two of them, the chosen one and the best of the other design, are counted again with the finds beyond 150 px and beyond 100 px dropped (`run_two_stage.ps1 -HareMargin`, `narrow_finds.py`): marks right beyond the outline by side, time on a wrong object, passages beside the field, crops a look. Lakefront's older finds of the kept Hare and the first count on
Fairport 05.30 were made at 100 px and are not like for like.

## 2026-12-26 — Planned: a second scoreboard on moments drawn at random

The marks we have were set at hard moments and cover about 2% of the play. They overstate how often a path is wrong and cannot be weighted back. `random_moments.json` holds 100 moments each of Lakefront 06.07, Fairport 05.28 and Fairport 05.30, uniform over the two halves, at least 10 s apart (`random_moments.py`, seed 20261226,
checksum of the list `4932c413c47d11b1`). Only `game.json` was read: no marks, finds or paths. It was drawn before any path of a final version exists. The halves hold stoppages too, so some moments will have no ball in play.
With 90% right the 95% interval is about 83 to 95% for one game and 86 to 93% for the three together. Pictures, the question and a test of whoever judges come later.

## 2026-12-26 — Result on one game: no hare look over the whole field before Detector B, and no wait

Fairport 05.30, one candidate (`b-hare-w1a`), finds of `level-no-unchecked-near`, 8,589 looks in the two halves, code `287954f9` (`droughts.py`). Hours are for 90 minutes on a laptop's processor.

| asks for Detector B's whole field | number | hours a game |
|---|---|---|
| start of a half | 2 | 0.01 |
| first after a give-up | 87 | 0.28 |
| repeated in the same drought | 225 | 0.73 |
| all | 314 (36.6 per 1,000 looks) | 1.02 |

- 89 droughts, 52 with more than one ask (median 1.6 s), the longest 21.9 s. Three are longer than 10 s and hold 24% of all asks, 0.25 h a game. 18 were never answered.
- As the rule was first written: 133 droughts, one longer than 10 s with 8% of the asks.
- Would the hare have known, followed to the look that ends the drought? At the first ask its best find is right at 29 of 71, any of its finds at 44 of 71 (18 not judged). At the repeated asks 34 and 50 of 146 (79 not judged). Right means where Detector B's answer is, not a mark.

**So** a hare look first would save about 7 minutes a game and start the watch on something else at 6 of 10 first asks, with nothing in its score to tell. A wait would save little. Both are closed. **The question is opened again only if** on Lakefront 06.07 or Fairport 05.28 the same way
asks for more than 2 hours a game, or droughts longer than 10 s hold more than half of all asks (set before either was counted).

For later, nothing built: 294 of the 314 asks come from a weak candidate and 225 are repeats. If the hours of the chosen way matter, the place to look is the repeat while Detector B has just answered at the candidate's own place, not the droughts.

What the asks cost in the other ways on this game: two candidates 13.9 per 1,000 looks (0.39 h), five 2.8 (0.08 h), twelve 0.1; one candidate followed forwards and backwards (`w1e`) 96.6 (2.69 h), with three looks where they part (`w1e3`) 134.7 (3.75 h).

## 2026-12-26 — Planned: Detector B checks what the Hare holds (`b-hare-f`), and the same without the Hare (`b-follow-g`). Fixed before either path is counted

The limits 0.2 and 2 of 5 were read off Fairport 05.30's marks; Detector B was trained on all three games.

**Why.** On Fairport 05.30, retrained Hare, 280 marks in play (about 2% of play), one candidate (`w1a`) ends right at 72 (26%); Detector B at every 8th frame (`b`) at 237 (85%), the Hare alone over the whole field at 195 (70%), `w1d` at 177 (63%). At 190 of the 280 marks
the Hare has the ball among its finds, but outside the crops searched. The watch held one thing for up to 464 s, and its holds of over 60 s make 36 minutes. In 10 of the 14 longest the thing moves like a player and scores 0.47 to 0.60 in the middle, so "weak" never asks. A score that
heads and feet reach as well cannot say that the wrong thing is held. Detector B's saved finds at the candidate's place can: under 2 of the last 5 looks with a find of 0.2 or more within 3 ball widths (never under 6 px a width) is true at 207 of the 237 marks (134 pieces of 5 s) with
the candidate off the ball, and at 2 of the 41 (28 pieces) with it on the ball. (At 60 px, as first counted: 198 of 226 and 3 of 52.)

**`f`.** One candidate, followed by the Hare. At every 8th frame Detector B looks at one tile around it. With fewer than 2 of the last 5 looks as above, Detector B is asked for the whole field and the watch starts anew: its best find of 0.2 or more is the new candidate; the look that started it is the first of
the five. Without a candidate it is asked too. Nothing else starts a candidate and the "weak" rule is gone. The chooser gets Detector B's finds in its tile and the Hare's in the searched crops outside it. **`g`** is the same without the Hare: Detector B's tile lies where its own last find is expected. If `g` equals `f`, the Hare adds
only the frames between, and that is what is reported. Charged: a tile at every 8th frame, every whole-field ask, every choosing.

**How a start at 0.2 was chosen.** By asks, not by marks. Asks for the whole field on 05.30, for 1,000 looks and in laptop hours a game, `f` | `g`: the watch as it was (start at 0.4, "weak" asks) 342, 9.5 h | 402, 11.2 h; without "weak" 258, 7.2 h | 185, 5.2 h; without it and with the start at 0.2 131, 3.6 h | 90, 2.5 h (taken; it
adds no number); the same, the old candidate kept when Detector B finds nothing 117, 3.3 h | 88, 2.5 h. Those replays asked after four looks and not five, and let the Hare start candidates, so the asks counted now differ a little. The first of them, with the watch as it was and 60 px, also printed how often the candidate was on the ball at the marks; the
other readings were never compared on marks and will not be.

**Judged** by the closed rule against `b` on the three games, nothing changed after 05.30. 05.30 is the game it was shaped on; Lakefront 06.07 and Fairport 05.28 are the first test, Sullivan 06.06 the only clean one. Read first: time on a wrong object in play, the longest hold on a wrong object, the asks in laptop hours, and the droughts
(`droughts.py --answer 0.2`): do the asks fall where Detector B has no find of 0.2 anywhere?

**What it cannot show.** The tile is centred on the candidate, the saved finds come from tiles on a fixed grid, so a ball at the edge of either may be seen better or worse in the real run. The Hare is replayed at every 8th frame; between them it would see more.

## 2026-12-26 — Planned: is the product's path the experiment's?

The counts of `beside` come from paths chosen by the code of this branch. The product branch `feat/ball-path-beside-field` has only that one charge, as the setting `select_framer_doubt_far_balls`. `product_path.py` gives the product's own code the finds the experiment's path of Fairport 05.30 was chosen
from, in a process that sees no other `video_grouper`, and compares every look. It passes only if all are the same. Nothing more is built on that branch before.

**Result: passed.** Product `1a16999d` with `select_framer_doubt_far_balls = beside_the_field` against the experiment's path made at `d7a8cf8f`: all 17,177 looks have the same position (largest difference 0 px), and all 82,760 camera frames are the same.

## 2026-12-26 — Planned: only the place of a find is graded, its score counts as today. The rule, before any fit

**This form was thought of after the small form's result on these three games was seen.** (The entry below.)

**The form** (`find_cost_fit.py --form place`). The score's weight is held at 1 and a miss at 2.1, both as today. Only the four place signs are fitted: `outside`, `metres_out`, `away_inside`, `away_outside`. Same signs, marks and strength; each game is left out of its own fit; the weights are committed before
a path is chosen. Detector B's finds at every 4th frame.

**Passes** by the same eight conditions as the small form, unchanged, against `beside`.

- If it passes, it does not replace `beside` on the word of these games. It goes to the held-out game Sullivan 06.06 as a second version for a strong PC, and takes the place of `beside` only if there it is inside the closed rule against it (at most 2 points fewer right in play, the interval's end not below 4 fewer,
  near and far each not more than 4 down, no new stretch over 5 s) and has more marks right in play. Otherwise `beside` stays and the result says so.
- If it fails, it is ended with one line here. There is no third form.

**Its weights,** fitted at the marks of the other two games, committed in `find_cost_weights/place` before any path was chosen with them:

| left out | `score` | `outside` | `metres_out` | `away_inside` | `away_outside` |
|---|---|---|---|---|---|
| Lakefront 06.07 | 1 | 0.51 | 0.14 | -0.18 | 0.90 |
| Fairport 05.28 | 1 | 0.59 | 0.05 | -0.61 | 0.66 |
| Fairport 05.30 | 1 | 0.51 | 0.12 | -0.91 | 0.74 |

Being beyond the outline now costs something by itself. The best choice within one look is right at fewer marks than with no charge at all (284 against 296 of 370, 615 against 632 of 784, 466 against 496 of 594), though the ball's chances are better on the whole. So the paths have to show it.

## 2026-12-26 — Result: the graded cost in its small form does not pass; `beside` stays for a strong PC

Detector B's finds at every 4th frame, 874 marks in play in 291 passages on three games, about 2% of the play; each game's weights come from the other two. Code `7a3113d3`; `beside` was chosen at `2724bcbb`, and without weights the chooser's code is the same in both.

| | needed | `beside` | small form |
|---|---|---|---|
| 1. 50 px or more inside, of 443 | 434 | 434 | **429** |
| 2. 0 to 50 px inside, of 267 | 252 | 252 | **248** |
| 3. outside, of 164 | 135 | 125 | **104** |
| 4. behind the two ends, of 69 | 60 | 50 | **53** |
| 5. beyond the far line, of 83 | 69 | 69 | **46** |
| 6. right in play, Lakefront 06.07 / Fairport 05.28 / 05.30, of 504 / 90 / 280 | not fewer | 474 / 87 / 250 | **472 / 82 / 227** |
| 8. stretches over 5 s without a position | not more | 3 / 12 / 3 | 3 / **20** / **11** |
| 8. time on a wrong object, in play | not more | 1.4% / 0.25% / 4.7% | 0.4% / **0.49%** / **6.7%** |
| 8. ball in the picture, in play | not fewer | 494 / 89 / 273 | 498 / **87** / **270** |

Together 781 marks right against 811: 52 lost, 22 won. Condition 7 (hard cases, kicks) is filed with the case list and changes nothing.

**Why.** The fitted weight of the score is 1.98 to 2.10, against 1 today. **A fit look by look cannot see that the tracker adds looks up.** With a miss at 2.1 every find under a score of about 0.37 is then dearer than no position, though a row of such finds is good evidence. Of the 52 marks lost, 35 have no position,
and at 22 of these the ball is among the finds with less than that. The far line loses most, because the ball is faint there. The plan named this limit.

**What the place signs did.** On the field near the camera 205 of 208 marks are right against 201, outside near the camera 18 of 27 against 12, behind the right end 18 of 26 against 15. No further work on this form.

## 2026-12-26 — Result: a charge for what stays alone does not pass; the graded cost is built in its small form

**The charge for what stays alone fails its own rule on all three games** (rule below; Detector B every 4 frames from saved finds, code `2724bcbb`, 874 marks in play in 291 passages, about 2% of the play):

| | `beside` | with the charge |
|---|---|---|
| right in play, Lakefront 06.07 / Fairport 05.28 / 05.30 | 474 / 87 / 250 | 475 / 87 / 249 |
| over 5 s without a position | 3 / 12 / 3 | 2 / 9 / 3 |
| kicks lost | - | 1 / 1 / 0 |
| hard cases lost, won | - | 3 lost, 10 won; all 7 listed places right |

- **The balls it loses are the ones that wait for a kick.** On Fairport 05.28 at 1,719.9 s the ball lies still for a restart (also a hard case), on Lakefront 06.07 at 864 s a thing lies 4 s and then goes at 15 m/s. The program counted the latter twice, from 864.0 and from 865.0 s, so its "3 kicks" are 2.
- The hard cases lost: Fairport 05.28 at 1,718.7 and 3,678.7 s, Fairport 05.30 at 2,914.4 s. The graded cost must not lose them, nor the two kicks.
- So staying alone says something about a thing, but not enough for a ban.

**Where runs began** (`run_starts.py`): beyond the outline the ball's run began inside at 26% of its 136 finds (106 runs), that of other things at 4% of 7,015 (4,644 runs) with the tight limit; 30% and 9% with the wide one. The limit set beforehand asked for a larger gap, so by the rule the small form is built. The ratio is six to one on a quarter of the finds;
it may be worth a sign later.

**Weights of the small form,** fitted at the marks of the other two games, committed in `find_cost_weights/small` before any path was chosen with them:

| left out | `score` | `outside` | `metres_out` | `away_inside` | `away_outside` |
|---|---|---|---|---|---|
| Lakefront 06.07 | 2.09 | -0.76 | 0.07 | -0.77 | 1.18 |
| Fairport 05.28 | 1.98 | -0.52 | 0.02 | -1.26 | 0.98 |
| Fairport 05.30 | 2.10 | -0.55 | 0.08 | -1.71 | 1.07 |

A find's score counts twice what it does today against a miss. Being beyond the outline costs nothing by itself, only far from the players; inside, distance from the players speaks slightly for the ball. The three sets agree in sign.

The linking limit does not touch the small form: with both limits the weights are the same.

**The scoreboard of the saved paths** (`scoreboard.py`, 874 marks in play, 291 passages, every 4 frames):

| path | ball in the picture | within 3 ball widths | near, of 235 | far, of 639 | over 5 s without a position |
|---|---|---|---|---|---|
| release | 790 (90.4%) | 666 (76.2%) | 128 | 538 | 20 |
| no charge | 841 (96.2%) | 751 (85.9%) | 208 | 543 | 20 |
| `metres` | 828 (94.7%) | 709 (81.1%) | 212 | 497 | 18 |
| `beside` | 856 (97.9%) | 764 (87.4%) | 209 | 555 | 18 |

## 2026-12-25 — Planned: one graded cost for every find, in place of the charge for being far from the players. Written before any fit

**What is wrong today,** counted with `mark_finds.py` on the three whole games, Detector B every 4 frames, the charge only beside the field (`beside`), 874 marks in play:

| where the ball is | marks (passages) | release | no charge | beside | at beside's misses the ball is among the finds |
|---|---|---|---|---|---|
| 50 px or more inside | 443 (156) | 388 | 417 | 434 | 8 of 9 |
| 0 to 50 px inside | 267 (105) | 206 | 246 | 252 | 13 of 15 |
| beyond the far line | 83 (52) | 70 | 63 | 69 | 5 of 14 |
| beyond the near line | 12 (10) | 6 | 7 | 6 | 2 of 6 |
| behind the left end | 43 (26) | 32 | 37 | 35 | 5 of 8 |
| behind the right end | 26 (17) | 12 | 23 | 15 | 9 of 11 |

At the ends the chooser loses balls the detector has; beyond the far line the detector does not have them. **The charge is in effect a ban:** 2.5 a look is more than a missed look costs (2.1), so a sure find that is charged is worth less than none.

**The step.** In the tracker each find gets one cost `e`, a weighted sum of signs, clipped to 0 to 9, in place of `-log(score)` plus the charge. The score itself stays as it is for everything else that reads it. A missed look, a new start and speed cost what they do today. It
takes finds of any finder; the weights belong to one finder.

**The signs,** none added later:
- `score`: -log(score).
- `outside` (0 or 1) and `metres_out`: metres beyond the outline by the ball's size there, up to 10.
- `away_inside`, `away_outside`: how far from the players, in units of today's limits (the smaller of the two ratios, fourth nearest player and middle of the players), up to 2; 0 with fewer than 12 players.
- `came` and `returns`: outside, and the find's run was on the field before, or is on it afterwards. The path is chosen after the game, so a run may look ahead.
- `still_inside`, `still_outside`: seconds the thing stays within 24 px around this look, up to 10, on a log scale.
- `lasts` and `moves`: seconds of the whole run, up to 10, and metres it gets away from its first place, up to 20, both on a log scale.

The **small form** has only the first five. It is built if the count of where runs began (`run_starts.py`, its limit is in the program) does not speak for the runs; otherwise the full form is built and the small one is reported beside it.

**Runs** are linked as in `run_starts.py`, with the one of its two limits that sets the ball further apart from other things there.

**The fit.** At a mark in play the tracker's own choice within one look: the ball's find, another find, or none at the cost of a miss, each with the chance `exp(-cost)` over the sum. So a miss stays at 2.1 and the weights find their scale against it. The ball is the find within 60 px of the mark; if there is none,
"none" is right. Each passage of marks counts once, however many marks it has, so that no single spot decides. The weights are drawn towards today's cost without a charge (`score` 1, all else 0), with strength 1 on signs of unit spread. Nothing in this is tuned.

**The test.** Each game is left out in turn: weights from the other two, committed, then its path is chosen and its table read. The three are added.

**Passes against `beside`, marks in play, on games left out:**
1. 50 px or more inside: at least 434 of 443. 2. 0 to 50 px inside: at least 252 of 267. 3. Outside: at least 135 of 164 (125 today).
4. Behind the two ends: at least 60 of 69, as with no charge. 5. Beyond the far line: at least 69 of 83.
6. On each game alone not fewer marks right in play. 7. No hard case lost that `beside` has right, the judged places with the ball seen among them.
8. On each game: not more stretches over 5 s without a position, not more time on a wrong object, the ball in the picture at not fewer marks.

**Reported, deciding nothing:** the gain outside with its interval by passage and without the one spot on Lakefront 06.07 where most of the right end's misses lie; the three sets of weights beside each other; kicks (the entry below); the two halves of Lakefront 06.07 with the hare's finds every 8 frames,
each half with weights from the other.

**Added before any fit, after a second session had read the plan.**
- Two choices saw all three games before any was left out: which linking limit is used, and full or small form. That is a small leak into every left-out game; the held-out game decides anyway.
- The most any chooser can reach outside is 146 of 164: at `beside`'s 39 misses there the ball is among the finds at 21 (far line 5, near line 2, left end 5, right end 9). 135 needs about half of them.
- Finds within 60 px of the ball's own are left out of the fit, because nobody said which of the two is the ball. The fit uses the sum as it is; only the tracker clips it.
- The fit takes each look by itself, the tracker adds looks up, so a thing that stays long counts many times over. `came` and `returns` are only as good as the linking. The tracker's rows have the fixed responses removed already.

**Limits.** Detector B was trained on all three games, so its scores are surer here than on a new one. The marks were often set at hard places. The three games have been looked at many times. The held-out game decides, once, for one form.

## 2026-12-25 — Planned: the hare around a few candidates, Detector B over the whole frame when needed. The rule, before any row was counted

**Question.** The first design of this work was a cheap finder on every frame around where the ball was, and a slow, accurate one over the whole frame when it is needed. The entry below has it the other way round: the hare over the whole field at every 8th frame, Detector B in small pieces. Neither is the
plan in advance. Both are counted by the same rule on the same finds, and the numbers choose.

**What is known.** On three clips (2026-12-24, "searching only around a few candidates") 5 candidates were on the right ball at 83.1% against 86.8% for the whole field, with 18% of the crops; 12 at 84.8% with 34%. The whole field was asked for at 0.6% of the looks, because a wrong find scores as high as
the ball. So the open part is "when needed", and the score cannot be the signal. Follow first (below) failed on it: on Fairport 05.28 a signal came in time at 7 of 29 wrong stretches.

**The ways** (`run_two_stage.ps1 -Mixed -Watch -PlayersEvery 4`, `watch.py`), each with 1, 2, 5 and 12 candidates, `beside` in the path chooser, a look every 8 frames, from saved finds. One candidate is the design in its pure form: one small window a frame. The others show what further windows buy and cost.
Where the watch asks for the whole frame, Detector B's finds of that look are given and the hare searches nothing. No step has a clock. *(1 and 2 candidates, steps `d` to `e3`, the repair, "reliable", the players and the new times were added on 2026-12-25, before any row was counted.)*

| step | Detector B is asked |
|---|---|
| `a` | at the start, when no candidate is left, when the best one has been weak for half a second |
| `b` | also when the best candidate has stayed within 24 px for 1 s and no player is within 15 m |
| `c` | also when no player is within 15 m of it, moving or not; and when another candidate becomes the best and the ball cannot have come that far |
| `d` | as `a`; and after the game: the path is chosen from the finds of `a`, Detector B looks once at each place where that path is in doubt, and the path is chosen again; at most three rounds |
| `d3` | as `d`, with three looks side by side for each doubt |
| `e` | only with one candidate: it is followed forwards, and once more backwards from the end. Where the two are more than 3 ball widths apart for half a second or more, Detector B looks once, in the middle. The chooser gets both followers' finds and Detector B's. The hare works twice, and the hours say so |
| `e3` | as `e`, with three looks side by side |

- **Repair, in `d`, `d3`, `e` and `e3`.** The work is done after the recording, so a choice can still be changed. Every find (score 0.4 or more) of a look over the whole frame that the chosen path does not go through starts a follower of its own at that look, one candidate, backwards and forwards,
  until it is where the path is, fades, or the half ends. What it sees joins the finds, and the path is chosen again. Its crops and the frames decoded once more are in the hours. The hare over the whole field has seen all this already, so `mix0d` and `mix0d3` have no repair.

- **In doubt** (`watch.doubts`) means: no find on the path for 1 s or more (the look in the middle); a new start, which is the first find of a half or one the ball cannot have come to from the last (the look before and the look after); a rest within 24 px for 5 s or more (the look in the middle). How many looks this costs is known before they are made. The same is counted
  after the hare alone over the whole field (`b-hare-mix0d`, `mix0d3`).
- *Left out:* places where the second-best path costs nearly as much as the best. The chooser keeps only the cost up to each look; the second-best through a place needs a pass backwards it does not have.
- **Why `d3`:** Detector B is sure over several looks and not in one. Far from the camera the ball is its best find at about 59% of the marks and among its finds at about 80%. If one look corrects as many stretches as three, one it is.
- **Players at every 4th look** in every way for an ordinary PC, in the finished path too. The way that is chosen is counted again with players at every look, and stands beside it with its hours. `b`, `b-hare-near` and `b-hare-both` keep players at every look.

- **How candidates are kept.** They are the 5 or 12 best of everything seen, wherever it lies, and need not lie near the followed one. A look over the whole frame can start one anywhere; between those, new ones start only in the crops around existing ones. A ball that no candidate covers is seen again only
  at the next look over the whole frame. How often a candidate lies more than 350 px from the best one is reported.
- **Differences from the earlier counts.** `b` also holds beside the field, which the charge for what stays alone does not. The jump in `c` is between the old best candidate and the new one; in follow first it was between one find and the next. A signal asks once for each occasion.

**Rule against `b` (Detector B on every tile),** the one of the entry below, on marks in play: at most 2 points fewer right and the lower end of the interval by passage not below 4 points fewer; neither near nor far more than 4 points down; no new stretch off the ball over 5 s.

**The choice between all ways, these and those below,** on Lakefront 06.07, Fairport 05.28 and Fairport 05.30 with the finds of a hare that trained on none of them: of the ways that pass, the one with the fewest hours by the sum of parts. If none passes, the one with the most marks within 3 ball widths
among those under 8 hours, and it is reported that the rule was not met. Lakefront with the kept hare comes first; it is a best case and chooses nothing. One game alone chooses nothing either.

**Reported for every way and game:**
1. The scoreboard, and Detector B's passes for 1,000 looks with what asked for them.
2. **In how many of the stretches on a wrong object a look over the whole frame comes within 2 s,** counted as in follow first; for the best candidate, which is what the watch can know, and for the path chosen afterwards.
3. How often the known ball lies in no crop that was searched. Only a look over the whole frame can mend that.
   In `b` to `e3` also: in how many of the wrong stretches of the same way's path in step `a` (`mix0` for `mix0d` and `mix0d3`) the new path is on the ball within 2 s after such a look (**corrected**), and the laptop seconds spent for each. And, before any choosing, at how many marks some find given to the chooser lies within 3 ball widths,
   the most any chooser can reach, with the longest run of marks where none does.
   From Detector B's saved finds alone, near and far apart: at how many marks the ball is its best find in one look, and in at least two of three side by side.
   **Reliable** is three numbers on those of these stretches that last 2 s or more: **found out** (a look over the whole frame falls into it), **corrected** (the new path is on the ball at every known look from such a look to the end of the stretch), **repaired backwards** (the share of the time before the first such look that ends up
   on the ball). Beside them the looks that fall where the path was on the ball, and the laptop seconds for each stretch corrected. The mark for calling a way reliable, set before counting and choosing nothing: at least 9 of 10 found out and 8 of 10 corrected, on each of the three games.
   For `e` also: in how many of these stretches the backward follower is on the ball for half of the time or more.
4. At how many of the 96 places where a finished path rested such a look comes during the rest: where the marks have the ball there it is wasted, where they have it elsewhere it is needed.
5. Hours for 90 minutes with all parts, on an i7-1270P with its built-in graphics chip (`two_stage_finds.all_hours`): film with shake correction 41 ms a frame; decoding 18 ms for a frame that is used, with conversion, and 5.4 ms for one read past; Detector B over the whole frame 9.9 s; players 0.85 s a search; path 0.09 s for 8 frames.
   A crop of the hare counts 3.6 ms, from 281 crops in 1.00 s in batches of 8. **A single crop was never timed there;** on an RTX 4070 one by one takes 2.1 times as long, so a third figure has 7.5 ms. Given for a look every 8 frames and for the hare on every frame, there with the replay's crops at most and one crop a candidate at least, also as
   milliseconds a frame. Each part was measured alone, never beside a model on the same chip.

**Order.** Lakefront with the kept hare; then the three games with the new one; then one real run on every frame with 1, 5 and 12 candidates, which measures the milliseconds a frame on the RTX 4070 and the crops searched.

**Fixed on 2026-12-26, before any way was counted with the new hares' finds:**
- **Batches against single crops.** Of the first half that is searched in batches, every 45th look (about 100) is searched again crop by crop (`run_game_test.ps1 -BatchCheck 45`). The finds pass if at least 99% of those with score 0.05 or more have a partner within 1 px and 0.01 of score, and no look has another best find. If not, nothing is
  counted from them.
- **Hours.** Every hare is charged its own seconds a crop (`-CropS`), not one figure for all. Until the new hares are timed on the laptop, that is the laptop's 3.6 ms for a plain crop, times what the hare's crop takes on a GTX 1060 against a plain one there (cutting, shrinking, model and reading the answer; decoding the video apart). Such hours are marked "1060, not
  the laptop". The timing run on the laptop in the night of 2026-12-27 measures the chosen hare's own seconds a crop, in batches of 8 and one by one, and the hours are then counted again with them.
- **One cost under the whole choice.** The choice between the designs is made with `beside` on all three games, whatever the graded cost's verdict. If the graded cost passes, it is run on two ways only, the chosen one and the best of the other design, on the three games. The ordinary PC gets it only if the chosen way with it stays inside this same rule
  measured against itself with `beside`: at most 2 points fewer right in play, the interval's lower end not below 4 points fewer, near and far each not more than 4 points down, no new stretch over 5 s. Otherwise it keeps `beside`, and the result says so.

**Limits.** A replay of saved looks 8 frames apart: on every frame a candidate moves less between looks, so fewer crops may do, and the true number comes only from a real run with `clip_finds.py --watch`. The two finders' scores do not mean the same, and the watch takes them as they are.

## 2026-12-25 — Planned: the hare at every look on an ordinary PC, with a little of Detector B. The rule, before any row was counted

**Question.** A PC without a strong graphics chip cannot run Detector B over the field. The hare can look at every 8th frame there. How close does its path come to Detector B's, and what do a few of Detector B's tiles, or small crops, add? So far the
hare only named tiles for Detector B, and its own finds never reached the chooser.

**Counted from the saved finds of both on Lakefront 06.07,** a look every 8 frames, the charge only beside the field (`beside`), by `run_two_stage.ps1 -Mixed` (`two_stage_finds.py`):

| way | what the chooser gets | hours a game, graphics chip built in / none |
|---|---|---|
| `b-hare-mix0` | the hare's finds alone | 8.9 / 10.1 |
| `b-hare-mix1`, `2`, `3` | the same, but in 1, 2 or 3 tiles only Detector B's finds | 9.5 / 10.7, 10.1 / 11.3, 10.7 / 11.9 |
| `b-hare-crops3`, `crops5` | far the hare's; near Detector B's within 128 px of the hare's best 3 or 5 near finds | at most 9.5 / 10.7 and 10.1 / 11.3, **an estimate:** four crops in one tile, never timed |
| `b-hare-near` | far the hare's, near all of Detector B's: the most any crops can give | not for an ordinary PC |
| `b-hare-both` | near Detector B's, far both finders' | not for an ordinary PC |
| `b` | all of Detector B's: the comparison | not for an ordinary PC |

The hours are the sum of parts timed one by one on an i7-1270P: per look film 0.80 s, reading the video a second time 0.28, players at every 4th look 0.21, path 0.09, the hare 1.00 or 1.31, a tile 0.16. For 8 hours a look may take 2.13 s. So even the hare alone lacks 0.25 s with the
built-in chip and 0.56 s without; each tile adds 0.16. What a single reading of the video would save is not measured; if the second one fell away whole, the hare alone would need 7.9 hours with the built-in chip.

**Rule, for `mix0` to `mix3`, `crops3` and `crops5`, on marks in play against `b`:** at most 2 points fewer right and the lower end of the interval by passage not below 4 points fewer; neither near nor far alone more than 4 points down; no new stretch off the ball over 5 s. The hours decide nothing here.
- The cheapest way that passes goes on. Lakefront is the hare's best case, it trained there: a pass only allows the count on a game the hare never saw.
- If `b-hare-near` fails the near point, small crops are dropped, and so is the hare's far side on its own.
- If all six fail, a better hare for the side that fails is the next question, not more tiles. Near and far are given for every way, so that the result says which.
- "The tile of the last kept find" is `-prev` of the earlier count: the best find that this way itself kept at the look before. It never comes from a chosen path or from tiles this way did not look at.
- Reported, deciding nothing: every way split by 50 px or more inside, 0 to 50 px inside, and outside by side.

**Also counted, for a PC with a strong card:** `b-hare-near` and `b-hare-both` against `b`, with `beside` and with no charge. One of them wins clearly if it has more marks right in play and the interval by passage lies above zero.

**Limits.** Both finders trained on this game, and near the camera the hare is better here than on games it never saw, so near results are a ceiling. Six ways are judged on one game, so one can pass by luck. The two finders' scores do not mean the same, and the chooser takes them as they are; the graded cost (above) belongs to one finder and is not used here. A crop is counted with what the whole tile gave.

## 2026-12-25 — Planned: a hare that has seen none of the three whole games, and which of three trainings goes on. The rule, before any training

**Why.** The path choosers are counted on three whole games: Lakefront 06.07, Fairport 05.28 and Fairport 05.30. The kept hare trained on them, so every figure with its finds there is a best case. This round leaves them out and takes the place of the two seeds planned in the entry below and of the arm
without the unchecked positions in its earlier form.

**What runs** (`run_round.ps1 -Set unseen3`): the finished data, recipe and 30 epochs of the round of 2026-12-24, without Lakefront 06.07 and Fairport 05.28. Fairport 05.30 was never in that data; the round checks it. Seed 0 of each:
- `plain`; `sized10`, crops shrunk until the ball is about 10 px wide; `no-unchecked-near`, plain without the near positions that came from a reference model and that nobody checked.
- **A fourth arm, added on 2026-12-25 before any of them had finished: `level-no-unchecked-near`.** Without the unchecked positions the balls near the camera fall from 2,179 of the 8,311 taught to 932 of 7,064 (26% to 13%), and every example is drawn equally often. `no-unchecked-near` therefore tests fewer
  near balls as well as cleaner ones. In the fourth arm the 932 that stay, all from people, are drawn 1,247 times more an epoch, spread evenly, so near and far keep the shares they have in `plain`. It stands under the same rule as the others and runs after them.
- **A fifth arm, added on 2026-12-25 before any had started: `clean`.** Of the positions a reference model placed only those stay that it scored 0.9 or more, and none that was filled in on a line between two marks, near or far. That is a hard cut: 200 of 5,599 stay (57 of 1,247 near), and with the 1,902 from people 2,102 of 8,311 balls.
  The others are not shown at all, so they count neither as ball nor as background. Shown as pictures with a masked place they would be 6,209 pictures without a taught ball, and empty pictures would go from 18% of the training to 79%. The 2,102 are drawn more often, near for near and far for far, so near, far and empty keep the shares they have in `plain`.
  Reason: machine-made labels are reported to help only from about 0.9 on. *What it cannot separate:* cleaner positions from fewer different ones. The rule covers all five arms, and the whole-game searches wait for all five.
- **The held-out list and this data (2026-12-26).** The data was built before `heat__2026.07.11_vs_West_Seneca_away` and `heat__2026.07.11_vs_Kenmore_Soccer_Club_away` were held out, and the trainer refused it because the two lists differed. Neither game is in the data. The trainer now takes data built under a shorter list if none of the games added since is in it
  (`check_holdout`, `c8f13aac`). No held-out game was let in.
- Each is then scored at every human mark of the three games, near (y 1000 or more) and far apart: the ball is the best find, is among the finds, or is not found (30 px, finds of 0.05 or more, as in a whole-game search).

**The rule** (`arms_at_marks.py`), on marks in play, the three games together: the arm with the largest share of near marks where the ball is the best find goes on, provided its far share is at most 2 points below `plain`'s. If none is ahead or none meets that: `plain`.

**The tie-break, added on 2026-12-26 after four of the five arms were scored and before the fifth was read.** The rule did not say what a tie means; the program took the earlier arm, which would have named `sized10`. Now: arms whose near count lies within 2 marks of the largest, and whose far share is at most 2 points below `plain`'s, are tied; of these the one with the most far
marks where the ball is the best find is chosen; if still tied, the one with the fewest seconds a look at 200 px. With 235 near marks one mark decides nothing, and the rule's second concern is the far ball.
- On the four arms (near of 235 / far of 639 in play): `plain` 131 / 360, `sized10` 138 / 352, `no-unchecked-near` 121 / 339, `level-no-unchecked-near` 138 / 366. So `level-no-unchecked-near` is searched with, until the fifth arm is scored by the same rule.
- The first three were scored on the processor, the fourth and fifth on the card. If the fourth, scored on the processor, falls more than 2 near marks under `sized10` or more than 2 points under `plain` far away, it is out and the rule is applied to the rest.

**After it.** The three games are searched whole with that model every 8 frames, and the ways of "the hare at every look on an ordinary PC" are counted on those finds by the rule of that entry. A second seed of the chosen arm is scored at the marks as a check.

**Limits.** One seed an arm: a small lead can be chance. The three games have been looked at many times by the choosers, only not by this hare. The data also differs from the kept hare's, so a difference to it is not due to the left-out games alone.

## 2026-12-25 — Planned: is the gain of shrunk crops near the camera real? The pass, before seeds 1 and 2

**Why now.** The hare is the finder an ordinary PC can run at every look, and near the camera it is weak: on Lakefront 06.07 its best find is the ball at 63% of the near marks, Detector B's at most of them. In the round of 2026-12-24 (`55ca90ef`) only seed 0 was finished. On the two
practice games, which no arm trained on, crops shrunk until the ball is about 10 px wide (`sized10`) had the ball as best find at 73 of 101 near marks against 61 for `plain`, and at 39 of 80 far marks against 44. One seed proves nothing.

**What runs.** `sized10` and `plain`, seeds 1 and 2, the same code, data, spec and 30 epochs as seed 0. `sized6` is left out. No setting is changed.

**The pass, on the best find at the marks on the field, near (y 1000 or more) and far apart:**
1. Near: over the three seeds together `sized10` is ahead by at least 3% of the marks (10 of 303), and it is ahead on seeds 1 and 2 taken alone, because seed 0 raised the question.
2. Far decides the use. It loses at most 3% (7 of 240): `sized10` may take the place of `plain`. It loses more: it is used near the camera only, `plain` beyond.
3. If 1 fails, shrinking is dropped, and the near side needs other training pictures, not other crops.

No held-out game is read. A pass here says nothing about the path yet.

**A third arm, `none`, seeds 0 to 2, written before it runs:** `plain` without the 1,646 machine-made positions near the camera that nobody checked. All of them are in the data of the arms above (7,439 machine-made positions, 5,793 of them far, which stay). Whether a player
stands at such a position is not stored, so the kind at a player's feet cannot be taken out alone.
- Near at least 3% of the marks ahead of `plain` over the three seeds: these positions do harm, and they go. If far loses more than 3%, the model without them is used near the camera only.
- Level, less than 3% either way: 1,646 unchecked positions bring nothing near the camera, and more of the same kind would not either. Then no more are made.
- Near at least 3% behind: they help, unchecked as they are, and stay.

## 2026-12-25 — Planned: a charge for what stays alone. Rule closed before anything was counted, after a second session had read it

**What was found.** In the 10 places where the new version is worse than the release (entry "the cameras apart"), it holds something inside the outline in 9. On the pictures no ball is there in those 9: in 7 it is an idle goalkeeper
(gloves or boots), in 2 another standing player. The tenth is the corner with the second ball. Nearly always the third nearest player is 13 to 42 degrees away and the middle of the players 35 to 104. The charge in degrees strikes that, and `beside` gave it up
inside the outline because it also strikes the real ball near the camera. The charge in metres goes with the release in 9 of the 10 (in the tenth it has almost no position), but on Fairport 05.30 it loses 25 far marks (159 against 184), because it strikes every look at once, long balls and runs along the
wing included.

**The one attempt, `alone`:** `beside` as it is, and inside the outline the charge in metres (fourth nearest player over 15 m away, the middle of the players over 35 m along the field, 2.5 a look, twelve players or more: all as they were) only for a find that has stayed
in one place for `T` seconds and was alone in this sense all that time. A find stays in one place while each next look within 1 s has a find within 24 px of the first.

**How it differs from the charge in metres that failed:** a ball that moves is never struck, however far from everybody it is; only what lies or stands still, alone, for seconds.

- *Long ball:* it moves, so it is not struck. *Keeper with the ball in the hands:* struck only if they stand still for `T` seconds, and then the path leaves them only for a better find elsewhere. *Goal kick:* the same; play is stopped, and the kick ends the charge.
  These are the risks. The marks may not cover them, so the kicks are counted on their own (below).
- **`T` is the only new constant.** Lakefront 06.07 chooses it from 1, 2, 3, 4 and 6 s: the shortest at which at most 1 in 100 looks with the right ball in play are struck. If none does, it ends there.
- The path is chosen after the whole game is searched, so the seconds before and after a look both count.

**Order:** Lakefront chooses `T`; then the paths of all three games are chosen once. **It passes only if on each game, against `beside`:** not fewer marks right in play, near and far each; not more gaps over 5 s without a position and not more stretches over 5 s with a lost
ball; not more time on a wrong object; not more passages beside the field; the ball in the picture in play at not fewer marks; no hard case lost that `beside` has right; and together at least 3 of the 7 places with the goalkeeper right.

**Kicks,** from the saved finds, without marks: of the stays the charge strikes, those that end with the thing moving off within 1 s, a ball that waited for a goal kick, a corner or a free kick. At the first two looks after it moves, `alone` must have the path on it
wherever `beside` has. Set before any of it was read: it is a kick only if the thing covers the way to the second look at more than 8 m/s, faster than a person starts from standing; without that a goalkeeper walking off would count. A short tap is missed,
and the stays that end slower, or just are not found any more, are counted beside it. Their number is given for each game. For information: the share of struck looks at all marks, stoppages included, for the chosen `T`.

**`T` is 1 second, chosen on Lakefront 06.07 (code `d1ec5ac4`).** Among 753 looks at which the ball's place in play is known from marks and Detector B found it (138 near, 615 far; 872 with stoppages), 1 second and every longer time strike it at none. The charge in
metres at every look on the field strikes it at 42, 38 of them far.

**What the held-out game Sullivan 06.06 compares, written now:** the one form that goes there against the release, by the points of the charge rule as they stand, with `T` and everything else frozen before the game is opened. Nothing is compared with `beside` there.

**Limit:** 24 px are about two widths of the ball on the far side and about 0.6 near the camera, so this works mainly on the far side.

**What a pass is worth:** little for new games. The ten places were looked at before the form was thought of, on all three games. The held-out game decides, once, for one form.

## 2026-12-25 — Planned: follow first, search the whole field at a signal. Rule closed before any row was counted

**Why.** Everything for a game must fit in 8 hours on an ordinary PC: 2.13 s a look at every 8 frames (13,500 looks in 90 minutes). Release 0.6.1 needs 10.7 s for its search alone.

**The idea.** While the ball is held, Detector B looks at two of the 60 tiles: where the ball was and where it goes. When something speaks against the held thing, the hare looks at the whole field and Detector B at the places it names. Signals decide, not a clock.

**The sum on an i7-1270P, one part after another,** without shake correction (3 hours more today):

| part | s a look | from |
|---|---|---|
| film, with its own decoding | 0.80 | 0.100 s a frame, runs of two minutes |
| decoding for the search | 0.28 | measured with 6 tiles; the path is finished before the film starts, so there are two decodings |
| two tiles | 0.32 | a sixth of 6 tiles each, not measured |
| players at every 4th look | 0.21 | 0.85 s measured |
| path and camera | 0.09 | estimated from the profile |
| **every look** | **1.70** | 6.4 hours |
| **more at a signal** | **2.81** | hare on the graphics chip 1.00, 6 tiles 0.96, players 0.85 |

With signals at 10% of the looks 7.4 hours, at 15% 8.0, at 20% 8.5, at 30% 9.5. A PC a quarter slower than this one has no room even without a single signal: the film and the decoding must get cheaper in any case.

**The count,** `follow_first.py`, from the saved finds of Detector B and the players; no search. Eleven signals and their limits are in the program. Lakefront 06.07 chooses the signals, one at a time, always the one that notices most for its price; Fairport 05.28 and 05.30 are
counted once with that choice.

1. **It ends if a game takes more than 8 hours** by the sum above and its share of looks with a signal.
2. **It ends if a signal comes within 2 s in fewer than nine in ten of the stretches in which the followed thing is not the ball,** by the marks, on any of the three games. A signal at the look that took the wrong thing does not count. Stretches that are over by themselves before that are reported apart.
3. If both cannot be had, nothing is tuned further: the curve of price against noticing is the result, and what would have to get cheaper.
4. Only if it lives: the hare searches the two Fairport games, and the marks right are compared with Detector B on every tile, by the rule of the two-stage count.

- Kinder than the real thing in one place: at a signal the best find of all tiles stands in for the hare and six tiles. A pass is therefore only leave to go on; a failure is final.
- Marks cover little of a game, so the stretches on a wrong object will be few; their number is given with every share.
- High balls above the far line are a signal of their own (`above`), so that their price can be seen.

**Result, 2026-12-25 (code `c09a7ca9`): it ends, by rule 1 and by rule 2.** Lakefront 06.07 chose `lonely`, `jump` and `above`.

| game | looks | with a signal | hours | wrong stretches noticed within 2 s | right / wrong at judged looks |
|---|---|---|---|---|---|
| Lakefront 06.07 | 10,161 | 39% | 10.5 | 46 of 49 | 77% / 19% of 568 |
| Fairport 05.28 | 12,423 | 3% | 6.7 | **7 of 29** | 23% / 77% of 77 |
| Fairport 05.30 | 8,589 | 29% | 9.5 | **34 of 46** | 59% / 38% of 251 |

The curve on Lakefront, signals added one at a time:

| signals | looks with a signal | hours | noticed |
|---|---|---|---|
| none (nothing found in the two tiles) | 6% | 7.0 | 18 of 47 |
| `lonely` | 7% | 7.1 | 20 of 47 |
| `jump`, `lonely` | 12% | 7.7 | 29 of 48 |
| `above`, `jump`, `lonely` | 39% | 10.5 | 46 of 49 |

- **Within 8 hours, six in ten wrong stretches are noticed at best on this curve.** Of single signals, only `weak50` (50% of the looks, 11.6 h, 62 of 66) reaches nine in ten.
- **Fairport 05.28 is not a price problem.** The follower stays on a thing beside the field (92% of all looks; at 68% it stands still), and none of the three signals speaks against that. Two tiles around the held thing show nothing better.
- **What would have to get cheaper for Lakefront's choice on Lakefront:** a signal look 1.1 s instead of 2.81, or everything else 1.03 s a look instead of 1.70. For the two Fairport games price does not help.
- The follower here is a simple one, not the release's choice of path; the shares right are not comparable with the case tables.

## 2026-12-25 — Planned: the finds on Sullivan 06.06, made blind before the version is confirmed

The held-out game Lakefront SC Sullivan 06.06 is measured once, when the comparison below has confirmed the version. Its search takes hours and does not depend on the way of choosing, so it is made now.

- **The same search as on Fairport 05.30, by the same code (`2651427955a9`):** `run_game_test.ps1 -SearchOnly b -Release`, both halves, Detector B (`0207b0c170c6`) every 4 frames, 60 tiles a look; players
  (`c97bed9ce96c`) every 4 frames in the whole picture and in tiles over the far side; `-SpareSeconds` and everything else at their defaults.
- **Blind:** the job copies `game.json` and the recordings and nothing else. No marks are copied, no path is chosen, nothing is counted, no picture is opened. The finds are not looked at.
- A later change of the detectors or of the time between looks makes these finds useless for that version; then they are thrown away, not used as a second look.

## 2026-12-25 — Planned: where the cameras of the new version and the release point to different places. Closed before any picture was made

The marks judge about 2% of a game. This takes every stretch in which the two versions differ enough to matter to a viewer, on Lakefront 06.07, Fairport 05.28 and Fairport 05.30, with `cameras_apart.py` from the
saved camera paths.

- **A stretch:** the middle of one camera's picture lies outside the other's for 2 s or longer, in play as the table has it; stretches less than 2 s apart are one. The count is reported beside a plain 25 degrees between the pans,
  and with the stretches of 1 to 2 s, before a picture is made.
- **Moments:** one for each 3 s of a stretch of the new version. A part that has human marks is known from them and is not asked.
- **The test of the judges:** one moment at a mark for every stretch that has marks. The new version alone has too few, so stretches of the two versions that failed (no charge, charge in metres) are added, for this test only, up to 60
  stretches in all, in turn from each side and each thing a mark can say. A mark closer than 5% of a picture's width to a frame's edge, inside or outside, is left out: it would test eyesight.
- **It counts marked moments, for each judge alone.** "Can't tell" is not right. Passed when each of the two is right on at least nine in ten. Near and far, and answers with the ball itself seen or not, are told apart. Fewer than 15 moments: the
  result says so.
- **What a judge sees:** ten pictures a moment, none below half size except one small overview that only shows where the views lie. The cameras are called A and B by a draw for each stretch; colour, thickness and which frame lies on top go by the
  letter. No mark, find, ring or outline. The question is `QUESTION` in the program; it also asks whether the ball itself was seen, because the new version goes by the players too, and a judge who only follows them agrees with it for the same
  reason, right or wrong.
- **Batches of five moments under random names.** The first batches hold every moment with a mark and half as many without; the rest is judged only after a pass. No batch has two moments of one stretch.
- **Two judges, of different models,** each a fresh one for a batch, told nothing of versions. The result is in seconds: the match ball in the new version's picture, in the release's, both, neither, open; stopped play apart, the ball seen apart.
- **How the rest is judged, changed before the answers of batches 2 to 7 were opened** (batch 1 had been read: both judges right at its 3 marks), because the rest would cost about 56,000 tokens a moment with two judges:
  1. Both pass: one judge does the rest, the one with more marked moments right, Sonnet if they are equal. The second judge looks only where the first says "both", "neither" or "can't tell", or did not see the ball itself.
  2. One passes: that one does it alone, without a second look. None passes: it stops.
  3. First one moment for each stretch, the unmarked one nearest its middle; the other moments only for stretches of 6 s or longer.
- **What is counted, fixed before the moments of batch 33 and later were judged:** a place is one stretch of the new version. The marked places go by the mark, the others by the judge's answer nearest their middle; together every place counts once, and a mark goes before the judge. Seconds: a part with marks goes by them, the rest of a stretch is shared evenly by its judged moments. A ball the judge saw and an answer from the players only are told apart, and so are play and stoppage.
- More than 60 stretches or about 150 moments (the program refuses from 160): no pictures before the plan is changed.
- **Counted before any picture** (code `418636f6`), stretches and seconds of the new version against the release: Lakefront 06.07 13 and 140 s (by 25 degrees between the pans 10 and 113 s), Fairport 05.28 22 and 193 s (18, 169 s), Fairport 05.30 14
  and 112 s (13, 98 s). Of 1 to 2 s: 0, 2 and 1. Marks answer 55 s of the 445 s.
- **The list** (code `a0148f85`): 60 stretches, 156 moments, 23 of them at marks (12 of the new version, 11 of the two that failed): the ball in the new version's picture 8 near and 2 far, in the release's 1 far; the other 11 one of each kind. A stretch in which only
  one path has a position is on it whenever the pictures are apart: the camera always points somewhere.

**Result, 2026-12-25 (counted by code `278372d1`): of 49 places, only the new version has the ball in 36, only the release in 10, both in 2, neither in 1.**

By the rule closed before any picture both judges had to pass, and one did not. The rule for a single judge was written after the first batch was read, the way of counting after 11 of the 46 judged places' moments were known. What "confirmed" had to mean was not fixed in numbers.

Written on Dec 25 after the result was known: the judged places count as enough to open the final check because, where a human mark or the seen ball decides, the new version is ahead at least three to one on each of the three games. No such number had been fixed before. The rule for one judge alone and the way of counting were also written during the evening. This is not a proof; Sullivan is.

- **The judges' test,** 23 moments at marks: Opus 22 right (passed), Sonnet 20 (21 were needed). With the ball itself seen both were always right (19 and 17 moments); from the players only, 3 of 4 and 3 of 6. So Opus answered the rest alone, one moment a place, 46 places.

| | places | new only | release only | both | neither |
|---|---|---|---|---|---|
| every place once, a mark before the judge | 49 | 36 | 10 | 2 | 1 |
| Lakefront 06.07 | 13 | 11 | 1 | 1 | 0 |
| Fairport 05.28 | 22 | 15 | 6 | 1 | 0 |
| Fairport 05.30 | 14 | 10 | 3 | 0 | 1 |
| those with a question at a mark | 12 | 10 | 1 | 1 | 0 |
| those with a judged moment | 46 | 32 | 10 | 1 | 3 |
| by a mark or with the ball seen | 37 | 31 | 4 | 2 | 0 |
| from the players only | 12 | 5 | 6 | 0 | 1 |

- **Seconds, of 445:** new only 299, release only 102, both 22, neither 21. With play running 160, 36, 10 and 6; stopped 136, 55, 12 and 15; not to be told 4, 11, 0 and 0.
- **The new version is better in most places and not in all.** In 7 of the 10 where it is worse, its picture holds little more than a goalkeeper far from play. Where only the players told the judge anything, the two are level.
- Most places rest on one moment each, and all three games were used for development. The other 73 moments of long places are not judged.

## 2026-12-25 — Result: the panel does not pass on the near side; the far side is open

177 moments of the panel test (plan below) were judged, by two assistants each and a third where they differed (51 moments).

| moments | right | "neither" | can't tell | a wrong spot named |
|---|---|---|---|---|
| near, the mark and another find (58) | 54 | 3 | 0 | 1 |
| near, two finds that are not the ball (28) | 20 | (right) | 2 | **6** |
| far, the mark and another find (63) | 56 | 6 | 1 | 0 |
| far, two finds that are not the ball (28) | 25 | (right) | 1 | 2 |

- **Near: not passed.** The limit was 5 wrong spots in 50 moments without the ball; it is 6 after 28. All six have a real second ball in the ring: the pictures were too narrow to show which one is played with.
- **Far: no verdict.** Too few moments were judged. The far side is not finished; wider pictures replace this format.
- The first two differ on 51 of 177 and are wrong in the same way on 14.

## 2026-12-25 — The test cases take in Fairport 05.30: 291 cases, all as before

Chosen anew from the saved inputs (paths at `c3a6e720`, table at `a0148f85`), the four versions give the results of `d7a8cf8f` in all 291 cases of three games. Passages of Fairport 05.30 with every mark right: release 75, no
charge 83, metres 77, beside 84 of 104. In play the new version gains 41 marks and loses 2; the gain is near the camera (29 to 66 of 70), on the far side it is 192 of 247 with both, and 28 of the 30 marks it still has wrong in play are
wrong in the same way with the release. The corner below is a case of a new kind, `marks-stopped`: marks counted although play is stopped, because the other kinds leave them out.

## 2026-12-25 — Found: on Fairport 05.30 a stoppage in which the new version is worse

`run_showcase.ps1` (code `e0003941`) filmed six stretches chosen by rule. In the stretch the new version loses (853 to 862 s) its camera follows a second ball that a child kicks along the goal line by the corner flag, while the match
ball is out on the far side; the release shows the match ball. The second ball lies 1 to 15 px inside the field outline, so `beside` does not charge it, and play was stopped, so the table's marks in play do not count it.

- `beside` passes by the rule fixed before the run; the film shows one stoppage where it is worse. The stretch becomes a test case.
- The form is only as good as the outline at the lines. Nothing is built for it now.

## 2026-12-25 — Result: on Fairport 05.30 the charge only beside the field passes every point; the other two forms do not

`run_chooser.ps1`, code `d7a8cf8f`, rule and order closed before the game was read (order: `62768a98`). Saved finds of release 0.6.1, 17,177 looks. **What it stands on:** 317 human marks in 105
passages, 280 of them in play; the time between close marks covers 71 s, about 2% of the play. Check of the inputs: 150 of 150 looks as before, twelve or more players at 99% of the looks. **Detector B
trained on this game**, the hare did not; it is a game nobody had read for this question, not one the detector has never seen.

| in play | release, charge in degrees | no charge | in metres | **only beside the field** |
|---|---|---|---|---|
| right (280) | 211, 75.4% | 246, 87.9% | 216, 77.1% | **250, 89.3%** |
| near, right | 29 | 66 | 57 | 66 |
| far, right | 182 | 180 | 159 | 184 |
| ball in the picture | 247, 88.2% | 272, 97.1% | 246, 87.9% | 273, 97.5% |
| time on a wrong object | 12.5% | 12.5% | 14.8% | 4.7% |
| passages beside the field, the ball elsewhere | 0 | 5 | 2 | 0 |
| stretches over 5 s without a position | 3 | 4 | 5 | 3 |
| verdict | - | fails (beside the field) | fails (six points) | **passes** |

- `release-beside` has 39 more marks right in play, 95% interval by passage +17 to +66. The named stretch beside the field (frames 16280 to 17304) is held by all.
- **It goes on by the closed order:** the only form that passes here, and the only one that also held every point on Lakefront 06.07 and Fairport 05.28.
- **To say with it:** this was the second change of rule that evening, and the form was thought of after the other two games were seen. One stretch without a position is 10.8 s long, longer
  than any of the release's (6.1 s). At 89.3% it is still under the aim of 90% for a game.
- Next: the panel looks at the stretches where the paths differ, then the held-out game Sullivan 06.06, once. Nothing changes in the product before that.

## 2026-12-25 — Found: in Lakefront 06.10 the reference detector's saved finds have the wrong time, the marks are right

The count for the panel test (`panel_test.py count`, code `e8b97c4f`) now says how far the nearest saved find of the reference
detector lies from the marks of each set, also if the marks were up to 8 frames earlier or later. In 11 of the 12 open games the
larger sets fit best at their own frame, most at 3 to 5 px. In Lakefront 06.10 two of the five sets fit four to six frames later: 15.1 px at their own
frame and 4.8 four frames later (59 marks), 26.3 and 8.7 six frames later (92 marks).

**Which side is wrong.** The hare's saved finds of the same game (v9 seed 1, 101 marks, decoded by our own code) lie 1.1 to 2.6 px
from the marks in every set, median, wherever it has a find within 150 px (80 of 101). So the marks have the right time and the
reference detector's saved finds do not. Training on these marks is not touched.

**What it changes.** At a small radius the reference detector looks worse on this game than it is: a comparison of the hare with it
on Lakefront 06.10 is not to be used until its finds have the right time. The path figures, judged at 5 degrees, use the marks and
our own finds. The held-out games have not been checked for this; it has to be done before the hare is compared with the reference
detector there, and needs only the marks and the saved finds.


## 2026-12-25 — Result: on a laptop the parts of the two-stage search side by side take nearly as long as one after another

`laptop_load.py` at `62768a98` on an i7-1270P with Iris Xe, two minutes a run, one run each, pictures of a real game. A look every 8 frames, 20 frames a second.

| part | alone, s a look | with hare and 6 tiles | with hare, 6 tiles, film | with hare, 12 tiles, film |
|---|---|---|---|---|
| hare, 281 crops, processor | 1.31 | 3.11 | 10.0 | 20.9 |
| hare, graphics chip | 1.00 | | | |
| Detector B, 6 tiles, chip (with decoding) | 1.24 | 1.54 | 2.20 | |
| Detector B, 12 tiles, chip (with decoding) | 3.55 | | | 6.51 |
| film, s a frame | 0.100 | | 0.229 | 0.770 |

Worked out for 90 minutes, not run: hare 4.9 h (chip 3.7), 6 tiles 4.6, 12 tiles 13.3, film 3.0. Hare, 6 tiles and film are 12.5 h one after another and about 11.4 h side by side.
The player search (0.85 s a look, measured earlier, about 3.2 h), the choosing of the path and the shake correction come on top. So this search misses the limit of 8 hours clearly, and
the idea that the slowest part alone sets the pace does not hold. During the last four runs small jobs ran on the same laptop (Git commits, style checks), so those figures may be somewhat
too slow. The run was not repeated.

## 2026-12-25 — Planned: can a panel of three assistants tell the match ball from what a finder takes for it? Closed before any picture was read

Human marks cover under 1% of a game's frames. Before a panel decides more moments it must show on human marks that it can. `panel_test.py` draws the moments and cuts one picture each: rows A
and B, five cuts 0.2 s apart around one spot, a thin ring in the middle one. The question is `QUESTION` in the program, word for word. A judge gets ten pictures and the question, never the key.

- **Pair:** the mark and a find of the reference detector elsewhere in the same frame. 100 near, 100 far. **Neither:** two finds away from the mark and from each other. 50 near, 50 far. Near means y at or above 1000.
- At most two moments from one passage of marks. Twelve open games, no held-out game. Seed 20261225; which spot is A is drawn.
- Two judges answer everything, a third only where they differ. The panel's answer is what two of them say, otherwise "can't tell".
- **Passes, each side for itself:** pair: "can't tell" at most 10%, of the rest the mark named at 95% or more near, 90% or more far. Neither: a spot named at most 10%, "can't tell" at most 10%. A side that fails is not judged by the panel.
- A tenth, drawn by chance, runs first, counts, and measures the cost. Nobody shortens the list.
- **Two changes made before the draw, both because there are too few moments otherwise or the ring does not fit.** A find counts from a score of 0.2, not 0.4: with 0.4 the games offer 50 near pairs and 4 near moments
  of the other kind, with 0.2 they offer 179 and 62. Near spots lie at least 100 px apart, not 60, because a near ball needs a ring of 40 px (far: 60 px apart, ring 24 px).
- Also fixed before the draw: the hardest first. In a frame the wrong find with the highest score is shown, and each game gives its moments with the highest such scores first (of two finds the weaker one
  counts). A frame serves one kind only. Answers above and below a score of 0.4 are reported apart. Ten moments of other passages are drawn first (`--dry`) to see whether the pictures can be read; the sizes stay fixed after that.
- **Four more changes after the ten trial pictures, before the draw.** The question, the kinds, the numbers and what counts as passed stay.
  - *A mark is left out when a find lies just outside its ring and none inside.* In one trial picture the mark lay 48 px beside the ball, twice the ring's radius: a careful judge says "neither" and would be counted wrong.
  - *A cut is 16 balls wide, between 208 and 624 px.* Where the camera is low, one player filled a cut of 208 px. The ball's size is the one expected at each spot's own place, for a mark and a find alike, and both rows have one ring, from the two places alone: the picture must not tell which spot is the mark.
  - *A game is left out whole when its marks fit the finds far better some frames earlier or later.* That is Lakefront 06.10, see the entry above.
  - *Held-out sets of marks inside open games are left out.* The first version refused held-out games only and would have drawn from one such set (Upper 90 05.10). None of the ten trial pictures did.
  - The trial moments, and everything within 10 s of them, are not drawn.
- **Drawn,** code `eb7001c3`, before any judge saw a picture: 300 moments from 245 passages of 11 games. Of 2,676 marks 119 were left out because a find lies just beside them (13 of 837 near,
  106 of 1,839 far). SHA-256: list `e4ad7b773d2c...`, key `75398ddb043b...`, `draw.json` with every picture's digest `c5b53332269f...`. The first tenth is batches 1 to 3; the list is in random order.
- Not certain: assistants have looked at some frames of these games before. The judges are fresh and know nothing of that.

## 2026-12-25 — A growing list of test cases for the path chooser

`run_cases.ps1` takes a version of the path chooser and the saved finds and players of whole games, and writes one table: every case, right or wrong, better or worse than the release
(`case_table.py`). The list, the inputs and the tables stay outside the repository. A case is a stretch of a game: a passage of marks, a stretch over 5 s without a position, or a passage beside
the field while the ball is elsewhere. It starts with 171 cases of Lakefront 06.07 and Fairport 05.28, both open games, so passing all of them says nothing about a game nobody has looked at.
First check: from the finished paths of `d7a8cf8f` the table gives the results of the list for all four versions (release, off, metres, beside) in every case.

**Second check, passed: chosen anew from the saved inputs** (code `e8b97c4f`, job 3134zq). `release` and `release-beside` give the listed result in all 171 cases.

**Why it is quick now.** Of 22 minutes measured for one version on Lakefront 06.07, most went into working out the camera: 11 minutes in the linear programs for lens, pan and tilt, 8 in the
limits for the black edge. The ball's path is chosen before any of that, so the test cases leave the camera out (`--ball-only`); a test shows the path is the same. Two versions of the whole
game, side by side, then take two minutes. The camera part stays as slow as it was in the product.

On the pictures of Fairport 05.28: at 5 of 10 places looked at, the path without the charge follows a second ball that substitutes play with beside their bags. That is one look at pictures, not marks.

## 2026-12-25 — For information: the charge only beside the field holds every point on Lakefront 06.07 and Fairport 05.28

`run_chooser.ps1`, code `d7a8cf8f`, the release's saved finds, marks in play. **This proves nothing:** the form was thought of after both games were seen. Fairport 05.30 decides.

| | release | no charge | in metres | **only beside the field** |
|---|---|---|---|---|
| Lakefront 06.07, right (504) | 436, 86.5% | 460, 91.3% | 462, 91.7% | **474, 94.0%** |
| near (98) / far (406) | 59 / 377 | 81 / 379 | 94 / 368 | 82 / 392 |
| time on a wrong object | 7.1% | 4.0% | 4.0% | 1.4% |
| gaps over 5 s | 4 | 7 | 4 | 3 |
| Fairport 05.28, right (90) | 67, 74.4% | 87, 96.7% | 87, 96.7% | **87, 96.7%** |
| near (67) / far (23) | 46 / 21 | 65 / 22 | 65 / 22 | 65 / 22 |
| beside the field where the release is not | - | 7 passages, 136 s | 4, 66 s | none |
| gaps over 5 s | 13 | 9 | 9 | 12 |

- Against the release it gains 38 marks on Lakefront (95% interval by passage +15 to +67) and 20 on Fairport 05.28 (+6 to +38), and loses none on either.
- In metres it is still better near the camera on Lakefront, 94 against 82. The other two forms came out as in their first count.
- 12 gaps over 5 s on Fairport 05.28 are far above the aim of 4 a game. They come from the step that holds the camera after a jump, not from the charge.
- It needs the players only at looks with a find outside the outline. What that saves is not counted.

## 2026-12-25 — Result: on Fairport 05.28 both other charges are right far more often and still fail, because the path stays beside the field

`run_chooser.ps1`, code `c7ce359f`, saved finds of release 0.6.1, 90 marks in play in 25 passages. A second look only: Fairport 05.30 decides. **By the closed rule neither form passes.**

| | right in play | near (67) | far (23) | time on a wrong object | gaps over 5 s | beside the field where the release is not |
|---|---|---|---|---|---|---|
| release, charge in degrees | 67, 74.4% | 46 | 21 | 9.9% | 13 | - |
| no charge | 87, 96.7% | 65 | 22 | 0.2% | 9 | **7 passages, 136 s** |
| charge in metres | 87, 96.7% | 65 | 22 | 0.2% | 9 | **4 passages, 66 s** |

- Each gains 20 marks and loses none (+20, 95% interval by passage +6 to +38). That is the only point that fails, and it is no small one.
- **What happens there:** from 3473 to 3685 s, about 7 to 11 minutes into the second half, no charge is beside the field for 199 s, metres for 141 s, the release for 30 s. The path without a charge stays with something that moves in the lower right
  corner of the picture (x 6600 to 7180, y 1540 to 1950), while the release moves about on the far side. It looks like a second ball that somebody plays with. Read from the saved positions, nobody has looked at the pictures, and there are no marks in
  these minutes, so the table's 96.7% cannot show it.
- **So the charge costs the ball near the camera and protects against a ball beside the field.** Fairport 05.30 has a passage of that kind (frames 16280 to 17304), named in the rule before the run.
- **What follows:** the charge only for finds outside the outline, `release-beside`, added to the rule for Fairport 05.30 as a third form before that game was read.

## 2026-12-25 — Result: Detector B at every 8th frame without the charge for lying far from the players is right at 90% on Lakefront 06.07

`run_chooser.ps1`, code `c7ce359f`, from saved finds, 504 marks in play in 100 passages. **Asked:** is it right at 85% (429) or more? Below that, no way that gives Detector B fewer tiles is worth timing. **It is: 453, 89.9%.**

| | right | near (98) | far (406) | ball in the picture | time on a wrong object | time without a position | gaps over 5 s |
|---|---|---|---|---|---|---|---|
| every 8, no charge | **453, 89.9%** | 86 | 367 | 471 | 2.8% | 3.9% | 5 |
| every 8, charge as in the release | 418, 82.9% | 56 | 362 | 448 | 5.6% | 6.7% | 4 |
| release 0.6.1, every 4, with the charge | 436, 86.5% | 59 | 377 | 469 | 7.1% | 1.8% | 4 |
| the hare alone, every 8, with the charge | 379, 75.2% | 40 | 339 | 412 | 15.9% | 0.3% | 0 |

- Without the charge 46 marks are gained and 11 lost against the same finds with it. Against the release 45 are gained and 28 lost: +17, 95% interval by passage -13 to +49, so a lead over the release is not shown. The gain is near the
  camera (+27), far away it loses 10.
- **It says little about new games:** Detector B trained on this one. Fairport 05.30 decides on the charge by the rule closed before.
- **It is no way for an ordinary PC:** every tile at 13,500 looks takes far more than 8 hours there. It is the most that a way with fewer tiles can be measured against.

## 2026-12-25 — Planned: the hare's finds that stand still take no place; rule fixed before anything of Fairport 05.30 is read

**Why.** The entry below failed because the narrow ways have no position more often. On Lakefront 06.07 the far ball is mostly in the hare's list, only not on top: where Detector B has a find at the ball, its tile is among the
hare's best 3 at 82% of the far marks, best 6 at 91%, best 12 at 98%. Things that stand still take the top places. Counted on the 140 far marks that lie on a look and where Detector B has the ball: 104 in the best 3 and 122 in the
best 12 today; 121 in the best 3 or standing still, if standing things take no place and Detector B's earlier answer there is carried on. That is an upper limit, it assumes that every carried answer was right.

**Ways,** in this order; the first that passes counts: `b-hare3-still` with the tile of the last find, then `b-hare6-still`.
- **Game:** Fairport 05.30, which did not give the idea, with the newer hare (v9, `with` seed 1, ONNX sha256 `dd76dd18af15...`), which did not train on it. The same hare on Lakefront 06.07 beside it as information, so that version and game do not change together.
- **Chooser:** as the verdict on the charge leaves it, the same for the way and for Detector B on every tile. If the charge stays, this does not run until the search for players has another answer.
- **Standing:** a find of the hare within 24 px of the same place at 80% or more of the looks of the last 4 s.
- **Tiles for standing spots:** one when a spot becomes standing, unless its tile is looked at anyway. Detector B's answer there is carried on. A spot that was away for under 4 s keeps its answer.
- **Look again on a signal:** the hare's score there differs by 0.15 or more from the score at the last look; a moving find among the best comes into that tile; or the last ball find lies in it.
- **Added while building, before any row was counted:** where the last answer was a find and Detector B now finds nothing, nothing is carried and the tile is looked at again at the next look; only two looks in a row without a find make
  the answer "nothing". Without this a ball at rest would stay lost after one miss. These tiles are counted apart.
- Read as: the last 4 s are the 10 looks before this one, so nothing stands in the first 4 s; a carried find moves with the hare's fresh place and keeps Detector B's score. A spot that no tile holds has the answer "nothing".
- **Also added before any row was counted:** there are two last finds, the best kept one that moves and the best at a standing spot. Otherwise a spare ball with a high score would take the moving ball's last place at every look.
- Every tile looked at counts in `tiles.csv`.

**Passes, against Detector B on every tile at every 8 frames, on marks in play** (changed openly after Lakefront 06.07; all marks are printed beside it):
1. At most 2 points fewer right, and the lower end of the 95% interval by passage not below -4 points.
2. Near and far each at most 4 points down.
3. No new stretch off the ball longer than 5 s.
4. No goal or shot marked in that game lost that Detector B on every tile has right. Fairport 05.30 has none marked, so this point is empty there.
5. Time: tiles a look are reported. The verdict on the hours follows a timing on an ordinary PC and is no part of this one.

**Printed beside it, deciding nothing:** every mark within 24 px of a standing spot, right or not, because a carried answer could hide a ball that is put down on such a spot; marks where the ball is at rest; the same way
with a clock (each standing spot looked at again every 10 s); stretches over 5 s without a position.

A pass goes to Sullivan 06.06, opened once with everything else that is ready.

**The time.** `laptop_load.py` measures on an i7-1270P, 2 minutes each: the hare on the processor and on the graphics chip, 6 and 12 tiles with the search's own decoding, the film, and them together. If the hare on the processor and
the tiles on the graphics chip do not get in each other's way, the slower one sets the pace, not their sum.

## 2026-12-25 — Result: today's way of measuring camera shake reports real movements at 93 to 102% of their size

`shake_check.py`, code `26514279`, 1,797 pairs of frames of each of five recordings, the tree line. **By the rule fixed before the run it is not sound: two of five clips miss it.** What had raised the doubt, 6 px reported as 0.3 on a made-up
picture, does not happen on real recordings.

| Recording | a known shift of 1 to 10 px is reported as | slope against tracked points (0.9 to 1.1) | rule |
|---|---|---|---|
| Fairport 05.30 | 97 to 102% | 0.97 | holds |
| Lakefront 06.07 | 94 to 101% | 0.94 | holds |
| Irondequoit 06.04 | 95 to 101% | 0.93 | holds |
| Western 05.30, the windiest | 97 to 102% | 0.8997 | fails |
| Pittsford 06.01, calm | 93 to 100% | 0.77, only 73 pairs that move | fails, also at 2 px: 67 to 79% of the reports within a tenth |

- Errors are about 0.1 px, most at 0.5 and 2 px. The middle difference from the tracked points is 0.04 to 0.09 px.
- **We go on all the same,** because errors of this size are no reason to change the film; the verdict stays as it came out. The cheaper ways are judged against today's method with the limits fixed before.

**The cheaper ways, same job** (`shake_cost.py`, 600 frames of each recording, a search on the graphics chip beside it, so only the ratios count):

| | time against today's | furthest from today's correction, any frame | shake a viewer would see, against today's |
|---|---|---|---|
| `1r`, each transform kept for the next pair | 89 to 91% | 0.0003 px | the same |
| `k`, tracked points | 125 to 131% | 0.25 to 0.90 px | 0.3 to 2.0% less on all five |
| `1fs4`, the middle quarter, faded | 17 to 20% | 0.31 to 1.47 px | 1.1% less to 2.9% more, more on four |

- **`1r` fails its rule:** the same answer, but 90% of the time where at most 70% was asked. The transform is not what costs most.
- **Nothing passes.** Tracked points hold the picture a little better and cost more. The middle quarter is the only fast one, and whether anyone sees its 0 to 3% more shake is a question for a film side by side, on the windiest recording.

## 2026-12-25 — Result: Detector B only where the hare has its best finds does not pass; the fast ways lose far balls

Lakefront 06.07, 577 marks, from saved finds, against Detector B on every tile at every 8 frames with the released chooser (480 right). Plan and rule are in the next entry
and were not changed. Hours are the search of 90 minutes on an i7-1270P under the rule's assumptions (the hare 0.6 s a look, players at every 4th look). The film adds 2.9.

| Detector B only at the tiles with | right | points, lower end (at least -2, -4) | near / far (at least -4) | wrong / without a position | search | |
|---|---|---|---|---|---|---|
| the hare's best 3 | 439 | -7.1, -14.6 | +6.9 / -10.1 | 1.7% / 21.0% | 4.8 h | fails |
| best 3 and the tile of the last find | 462 | -3.1, -9.7 | +8.8 / -5.7 | 1.9% / 16.2% | 5.0 h | fails |
| best 6 | 469 | -1.9, -6.2 | +3.9 / -3.2 | 4.0% / 12.5% | 6.2 h | fails |
| best 6 and the last | 473 | -1.2, -5.0 | +2.9 / -2.1 | 3.7% / 12.4% | 6.4 h | fails |
| best 12 | 473 | -1.2, -4.7 | +2.0 / -1.9 | 5.4% / 8.3% | 8.4 h | fails |
| best 12 and the last | 476 | -0.7, -3.1 | +2.9 / -1.5 | 5.8% / 7.3% | 8.4 h | good enough, too slow |
| its own last 3, 6 or 12, without the hare | 380 to 385 | -16.5 to -17.3 | far -20 to -22 | 8 to 10% / 21% | 6.7 h | fails |
| every tile, players at every 4th look | 461 | -3.3, -5.9 | -12.7 / -1.3 | 6.5% / 7.8% | 38 h | fails |
| every tile | 480 | | | 5.7% / 6.2% | 40 h | |

- **The narrow ways do not follow wrong objects more often, they have no position more often:** the far ball is not among the hare's best 3 or 6.
- **The hare trained on this game,** so an unseen game would be worse. The newer hare is not tried on this, and nothing of it goes to a held-out game.
- **Fewer looks for players cost near marks** while the charge far from the players is on. If that charge falls, this is counted once more without it, by the same rule.

## 2026-12-25 — Planned: the hare looks at the whole field, Detector B only where the hare has its best finds

**Why.** Release 0.6.1 needs 10.7 s a look on an i7-1270P with Iris Xe (DirectML, 60 tiles 9.87 s, players 0.85 s, 208 frames of one 8K recording). That is about 79 hours for 90 minutes at every 4 frames and 41 at every 8; the limit is 8 hours for
the whole film. Fewer pictures a look are needed, not a faster graphics card.

**Idea.** The hare has the ball among its finds more often than first. Detector B chooses better. So Detector B looks only at the tiles that hold the hare's best 3, 6 or 12 finds, with and without the tile of its own best find at the look before.
Its model takes one tile at a time, so this is counted from saved finds with the other tiles struck; nothing is searched again.

**Rule, fixed before any count,** against Detector B on every tile, every 8 frames, same path chooser, Lakefront 06.07:
1. at most 2 points fewer marks right, lower end of the 95% interval (resampled by passage) not below -4 points;
2. near and far each at most 4 points down;
3. no new stretch off the ball longer than 5 s;
4. the whole search (the hare's look, players and tiles) takes at most 5 hours a game on that computer, 1.33 s a look. First written as "at most 8 tiles a look", which left no time for the hare; changed before any count. A pass here counts only once the
   hare's look has been timed there; until then 0.6 s and players at every 4th look are assumed and named.

Beside it, points 1 to 3 for Detector B on every tile with players at every 4th look against players at every look: without that saving no way fits. Program `two_stage_finds.py` (sha256 `71ec3ba2ad88...`, as handed over; in the repository its
imports and layout are adapted), job `run_two_stage.ps1`. Ideas that cannot get under 8 hours there with the film are only comparisons from here on, and every table gives these hours.

**What a look costs on that computer, as far as known** (looks at every 8 frames, 13,180 in 90 minutes; worked out, not run):

| Way | s a look | hours, search alone |
|---|---:|---:|
| 60 tiles, players at every look | 10.8 | 39 |
| hare 1.2 s, 8 tiles, players at every look | 3.4 | 12.3 |
| hare 0.6 s, 3 tiles, players at every look | 1.9 | 7.1 |
| hare 0.6 s, 3 tiles, players at every 4th look | 1.3 | 4.8 |
| hare 0.6 s alone, players at every 4th look | 0.8 | 3.0 |

- The hare with crops took 1.0 to 1.4 s a look there on six practice games (processor, 4 or 10 threads, 2026-12-23 and 24). Other games took 1.7 to 20 s; what else was running was not recorded. The 0.6 s is for wide strips on one made-up picture;
  on real games the quicker strip code has not been timed.
- **The film comes on top, and has not been timed alone.** The film of Niagara without its search took about 4.5 hours for 90 minutes while players were being found beside it; most of that is measuring camera shake, 140 ms a frame against 52 to 59 on
  an idle computer. So 5 hours of search fit in 8 only if the film gets quicker than that.
  *Timed alone later the same day,* release 0.6.1 on the i7-1270P, scaled from 1,760 frames: 2.9 hours without shake correction, which the plain preset does not have, and 5.9 with it, because measuring the shake is a pass of its own of
  3.05 hours. So 5 hours of search just fit without shake correction. With it, the measuring must become much cheaper or share the search's decoding.
- Detector B's saved lists end at 12 finds and are full at every look. The twelfth scores 0.081 at the median and never above 0.2 (first half), so what could move up after striking is weak.
- The kept hare trained on this game and on the four clips. After a pass the newer hare (v9) is tried on Fairport 05.30, which it did not train on, and on Lakefront 06.07, so that the model and the unseen game do not change together. Sullivan 06.06 stays
  closed for the way that wins.
- **Tried on 2026-12-18 and 19 on another branch, and not written down until now:** two small models that learned from Detector B's tiles (`experiment/tile-gate-small-detector`). The small detector found 11% of Detector B's finds after 20 epochs, so it failed;
  other losses were only tried for a few steps that afternoon. The gate that says which tiles can be skipped would skip 44% of them while keeping 99.5% of the tiles with a find, or 35% at 99.9%: about 34 of 60
  tiles are left, far too many. It was run on four evaluation games, but no result was counted. No work on either since.

## 2026-12-25 — Plan: the charge far from the players on the release's path, rule fixed before the run

**Why.** With the right players the released path got worse on Lakefront 06.07 (next entry), most of all near the camera.
The charge for finds far from the players needs twelve of them. On December 24 it could apply at about one look in ten, now at 96%.

**Compared:** Detector B every 4 frames and the released chooser, with the charge (`release`) and without (`release-off`). Nothing else
differs. `release-metres` (the same limits on the ground) stands beside them for information and decides nothing.

**Dropping it wins on a game if all of these hold** (`charge_rule.py`; "in play" as in the next-job plan below):
1. more marks right in play, and not fewer over all marks;
2. in play, near the camera not fewer right, far away at most 1 in 100 marks fewer;
3. in play, the ball in the picture at not fewer marks;
4. in play, the share of time on a wrong object not higher;
5. in play, not more stretches over 5 s with a lost ball, wrong or without a position;
6. not more passages of 10 s or more beside the field while the marks put the ball elsewhere;
7. passages of 10 s or more in which one path is beside the field while the other is on it: without the charge at most 3 more and at most
   60 s more than with it. The marks cannot see this danger: they hardly cover stopped play, and the hare without the charge once
   followed something beside the field for 44 s where nobody had marked. The plain total does not decide, because the game ball itself is often out there.

   *Where 3 and 60 come from:* a first draft said 1 and 30 s. Changed before `release-off` was ever run: on the Lakefront rows `release` and `b`, which both have the charge and only
   look at different times, already differ by about 2 passages and 39 s, while `hare-off` stands 24 passages and 522 s above `hare` and `hare-metres` 10 and 148 s, though in the latter's extra
   passages 10 of 13 marks are right. So this point leans towards keeping the charge. That is wanted for a change to the product, and is said with the result.

**A game counts only with the charge in force:** twelve or more players at 80% of the looks or more, on Fairport 05.30 also in the corner with the
spare ball (frames 16280 to 17304).

**What each game decides**
- *Lakefront 06.07* gave the idea. A pass there only means that it goes on.
- *Fairport 05.28, whole* (96 marks, 67 near): a second look. The charge was compared there on December 24 with a look every 8 frames, so it is not fresh.
- *Fairport 05.30, whole,* is the proof. It is searched anew, with the same rule and nothing changed in between. Here a tie in point 1 passes, because without the
  charge the chooser is simpler; for that, the lower end of the 95% interval must be at least -2 in 100 marks.
- *Sullivan 06.06* is held out and stays closed. If the charge falls on Lakefront and Fairport 05.30, it must hold there too, by the rule of the proof game and
  with the same condition for the players, before the product changes. It is opened once, for everything that is ready by then, and nothing is tuned on it afterwards.

**What a pass covers:** Detector B with a look every 4 frames, on games it trained on; only Sullivan is unseen. It says nothing for the hare: with the hare's finds
dropping the charge costs 30 far marks on Lakefront and breaks point 2. This rule takes the place of point 1 of the next-job plan below.

**If it fails on point 7 alone,** the next thing to try is named now and not built: the old charge only for finds outside the outline. It would need the same games again.

**Who needs the players.** The chooser uses them for this charge and nothing else. The film's camera also turns to the middle of the players while the ball is
lost. Without the charge the search for players could be much rarer, but not dropped.

**Added on 2026-12-25, after Lakefront 06.07 was seen and before anything of Fairport 05.30 was counted.** What Lakefront showed is in the next entry.
- **Two forms are candidates now,** no charge (`release-off`) and the charge in metres (`release-metres`). Lakefront gave the idea for both, so it nominates and proves nothing, for either. Its verdicts are printed as they are.
- **The seven points and their limits stay as closed above,** for both forms: near the camera not fewer, far away at most 1 in 100 fewer, and so on. The closed rule for `release-off` keeps its own verdict.
- **One point is new, for both:** at most 1 more stretch over 5 s without a position than `release`, in both halves, marks or not. The marks cannot say which of these lie in play. The aim of at most 4 a game is reported beside it.
- **Enough far marks.** If Fairport 05.30 had fewer than 100 far marks in play, the far point would be judged on Lakefront and 05.30 together, or a form could pass for lack of marks. Counted from the labels alone, before
  any path was chosen: 317 marks in 105 passages, 280 of them in play, 70 near and **210 far**. So it is judged on 05.30 alone, and at most 2 may be lost. Only 3 marks lie in the corner with the spare ball.
- **Fairport 05.30 decides which form goes on.** If both pass: the one with fewer such stretches if they differ by 2 or more (a stretch is mostly one big jump, so a difference of one says little). Otherwise no charge goes on,
  unless the charge in metres has at least 2 in 100 more marks right in play (6 of 280), because the charge needs the players at every look, about 3.2 hours a game on an ordinary PC, and without it they can be looked
  for much more rarely. If neither passes, the release stays as it is. With this the rule is closed; nothing of Fairport 05.30 had been counted.
- **Only one form goes to Sullivan 06.06,** once.

**A third form, added on 2026-12-25 after Fairport 05.28 was seen and before anything of Fairport 05.30 was read.** It was thought of because of what failed on 05.28 (entry above), so that game and Lakefront 06.07 only inform.
- **`release-beside`** is today's charge, in degrees, with today's limits and its need for twelve players, but only for finds outside the field outline. The outline is the game's `field_polygon`, as the chooser and point 7 have it.
  Outside is beyond the line, with no margin, as in point 7; a find on the line is on the field. No number is new and none is tuned.
- **The same eight points and limits** as for the other two, on Fairport 05.30, against `release`.
- **It is considered only if neither `release-off` nor `release-metres` passes.** Then it goes on alone, if it passes. If all three fail, the release stays as it is.
- If it is not tested, read by the review session and run on the two other games within an hour after the search of 05.30 is done, it stays out and gets a rule and a game of its own later.
- **Which form goes first, changed at 18:48 on 2026-12-25,** while Fairport 05.30 was still being searched: no path had been chosen on it and no count existed. This is the second change of this evening, and it favours `release-beside`, which was
  thought of after the two games below. It replaces "considered only if neither passes". Among the forms that pass on Fairport 05.30, a form that also held every point on Lakefront 06.07 and Fairport 05.28 goes first. If none did, or more than
  one, the order closed before decides. On those two games only `release-beside` held every point. The points and limits stay, the release stays if none passes, and one form goes to Sullivan 06.06. Nothing changes any more after this.

## 2026-12-25 — Result on Lakefront 06.07 and three clips: without the charge the release gets better, but has more gaps

Same finds, same players, Detector B every 4 frames, in play (504 marks, 98 near, 406 far). Detector B trained on all of them.

| | with the charge | without | in metres |
|---|---|---|---|
| right, all 577 marks | 498 | 527 | 526 |
| right in play | 436 | 460 | 462 |
| more than with the charge, 95% interval | | +24 (-7 to 56) | +26 (-6 to 60) |
| near / far | 59 / 377 | 81 / 379 | 94 / 368 |
| in the picture | 469 | 480 | 493 |
| time on a wrong object | 7.1% | 4.0% | 4.0% |
| passages of 10 s or more beside the field, the ball elsewhere | 6 | 2 | 1 |
| all such passages, seconds | 24, 343 | 25, 393 | 24, 363 |
| stretches over 5 s without a position | 4 | 7 | 4 |

- **No charge:** holds points 1 to 6. Point 7 is still to be counted. The later point fails, 7 against 4.
- **In metres:** fails point 2, 9 far marks fewer where 4 are allowed.
- **Western 05.30, the clip:** 85 of 110 right in play with the charge, 93 without, 91 in metres; near 2, 10 and 8 of 10. Lakefront 06.10 and Cuyahoga do not change.
- **The long gaps are made by the release itself, after choosing.** When the path jumps more than about 45 degrees and no flight can be seen in between, `continuity_recovery.guard_transfers` holds the camera for
  up to about 12 s and takes the ball's position away for that time. All 15 gaps over 5 s of the three paths lie in such holds (11, 14 and 9 holds in all). For the film that is sensible. For the position it loses
  what the chooser had: at 856 s the path without the charge jumps once and then six marks go without a position that both other paths have right. Later, as a change with its own check: the camera keeps
  its hold, the ball keeps its chosen position.

## 2026-12-25 — Result: Lakefront 06.07 again with the right players; the release gets worse, the hare better

**Players on the field, median a look:** 19 in both halves, twelve or more at 96% and 97% of the looks. On December 24 it was 4 and 5, and 11% and 9%.
All paths were chosen again from the same finds. The kept hare and Detector B trained on this game, so this is their best case. A customer gets
today's column: release 0.6.1 searches the far side in tiles too, and has 21 on the field a look at the start of this game.

| 577 marks, 101 passages | Hare, every 8 | Hare, metres | Hare, no charge | Detector B, every 8 | Release, every 4 | Reference |
|---|---|---|---|---|---|---|
| right, December 24 | 403 | - | - | 505 | 529 | 459 |
| **right, now** | 435 | 450 | 433 | 480 | **498** | 448 |
| near, of 102 (Dec 24) | 40 (50) | 67 | 68 | 54 (69) | 59 (78) | 62 (75) |
| far, of 475 (Dec 24) | 395 (353) | 383 | 365 | 426 (436) | 439 (451) | 386 (384) |
| in the picture | 476 | 487 | 458 | 503 | 538 | 503 |
| right in play, of 504 | 379 | 389 | 382 | 416 | 436 | 417 |
| against the release in play, 95% interval | -57 (-91 to -28) | -47 (-95 to -10) | -54 (-99 to -11) | -20 (-35 to -7) | | -19 (-54 to 12) |
| time on a wrong object | 16.1% | 15.3% | 19.2% | 6.3% | 7.3% | 10.2% |
| lost over 2 s / over 5 s | 2 / 0 | 4 / 0 | 5 / 0 | 1 / 0 | 1 / 0 | 3 / 1 |
| beside the field 10 s or more: passages, seconds | 17, 243 | 25, 391 | 36, 771 | 22, 303 | 24, 343 | 23, 294 |
| hours for 90 minutes on an i7-1270P: search (with the film), estimated | 8 (11) | 8 (11) | 8 (11) | 40 (43) | 81 (84) | - |

- **The hare stays clearly behind the release,** by 57 marks in play. The gap is smaller than on December 24, because the hare won and the release lost.
- **Near the camera the charge hits the game ball.** Without it the hare has 68 of 102 near marks in place of 40. Far away it helps the hare: 395 against 365.
- **Beside the field the charge does its work:** without it the hare spends 771 s there in place of 243.
- **What the seconds off the ball are,** in the marked stretches: for the release 17.8 s, of which 8.7 s with the ball as its best or another find that was not chosen, 7.0 s out of play,
  1.7 s hidden and 0.6 s not seen. The hare: 32.4 s, of which 14.9 s out of play, 12.9 s found and not chosen, 3.9 s hidden, 0.7 s not seen. So choosing, not finding, costs most in play.

## 2026-12-25 — The release path beside the release itself: the whole-game test left out most of the players

**What was wrong.** Release 0.6.1 looks for players twice: once in the whole shrunk picture, and again in tiles over the far side (EXP-HYB-04).
`run_game_test.ps1` did only the first. A median of 5 players a look was found on the field; three practice clips with both searches have 23 to 26. The path chooser's charge for a
find far from the players needs 12, so it was off on 88% of the looks. **Every number of the whole-game entry
below that depends on a chosen path is provisional** (all paths, causes, charges and films, for the hare and for the release). What stands: the
finds themselves, the search times, and where the marks come from.

**The settings side by side.** The released code was read at its tag, with what the homegrown choice in the setup configures.

| | release 0.6.1 | our `release` path | the same? |
|---|---|---|---|
| ball model | `0207b0c1...` | `0207b0c1...`, checked | yes |
| player model | `c97bed9c...`, shipped with the installer | `c97bed9c...`, checked | yes |
| players | whole picture, and tiles of 2560 px over the far side, from 0.30 | whole picture only | **no: corrected, `far_person_rows` now follows** |
| looks | every 4th frame from the first, `detect_frame_interval` 4 | every 4th frame | yes |
| where the ball is looked for | field outline with room around it, full size | the same class | yes |
| finds kept | 0.05 or more, one within 12 px, best 20; the chooser takes the best 12 | the same, 12 saved | yes |
| tile size, `detect_confidence`, `detect_top_k`, margins | in the settings, but the box detector does not read them | the same | yes |
| finds on the recording's timestamp | kept | left out | **no**; judged by the check |
| balls lying still beside the field | no rule | none for this path | yes |
| path chooser | clip framer, chosen by itself for this detector | the same, with its own values | yes |
| view | 45 m, 36 degrees or more | `wide45`, the same | yes |
| recording | whole, joined, with warm-up and half time | the two halves | **no**; not tested by the check |
| seam between the two lenses | straightened first if the install has a saved profile | as recorded | **no** on such an install; not tested by the check |
| outline of the field | found by the product | set by a person | **no**, on purpose: the same for every path |
| shake correction | off in the plain choice, on in the optimized profile | off | yes for the plain choice |

**The check** (`run_release_check.ps1`). Four minutes of Lakefront SC 06.07 go through the released version's own steps, `ball_detect` and
`ball_select`, from a checkout of the tag, and through the tools here with the corrected players. **Rule, fixed before the run:** the same looks,
the path within 2 px at 99% of them, and pan, tilt and lens within 0.25 degrees in 99% of the pictures. If it fails, no
whole game is run until the reason is known. A second path with the old players shows how much they mattered on these minutes. No marks are read.

**Result: it passes** (commit `327cafe5`, 1,194 looks).

| our tools beside release 0.6.1 | with both player searches | with the whole picture only, as before |
|---|---|---|
| ball finds | 14,215 and 14,215, one of each without a partner | |
| player boxes | 50,987 and 50,987, all the same | |
| players on the field, median a look | 27 and 27 | |
| path within 2 px | **100% of the looks** | 72% |
| camera within 0.25 degrees | **100% of the pictures**, 0.01 at most | 39%, 61 degrees at most |

So the `release` line of the whole-game test now is what release 0.6.1 does with the same recording and outline. The wrong player search was no small matter: on these four minutes it changed
the path at 28% of the looks and the view in 61% of the pictures. Leaving out finds on the recording's timestamp made no difference here. Not covered: warm-up and half time, the product's own field outline, and a saved seam profile.

**The practice clips** (finished 2026-12-25, commit `327cafe5`). The released steps also searched the four clips; their finds and players beside the saved ones:

| clip | saved finds / the release's | without a partner within the same pixel, saved / release | players on the field, median a look, saved / release |
|---|---|---|---|
| Lakefront 06.10 | 2,703 / 2,727 | 0 / 24 | 23 / 23 |
| Cuyahoga | 1,913 / 1,936 | 0 / 23 | 25 / 25 |
| Western | 12,567 / 12,567 | 117 / 117 | 26 / 26 |
| Fairport 05.28 | 11,880 / 11,880 | 146 / 146 | **8 / 23** |

Three clips were sound. The saved players of the Fairport 05.28 clip are of the whole picture alone, with 12 or more at 21% of the looks where the release has them at all, so its earlier path results do not count. About 1% of the finds have
no partner; why was not looked into. From here on the clips use the finds and players that the released version saved itself (`run_chooser.ps1 -Released`).

**Which earlier decisions used the wrong players.** Read from the saved player files; nothing was run again for this list.

| Decided on | players on the field, median a look | does the decision stand? |
|---|---|---|
| Lakefront 06.10, Cuyahoga, Western clips: spare balls, heads, short candidate list, closer framing, the shared path chooser | 23, 25, 26 | yes, both searches were there |
| Fairport 05.28, whole game: the charge far from the players in metres | 22 and 20 in the two halves | yes, both searches were there |
| Fairport 05.28 clip | 8 | nothing was decided on it alone; its numbers are provisional |
| Fairport 05.30, two passages: the only spare ball in the test of the charge in metres | 11 and 2 | **no, this part is repeated once** |
| Lakefront 06.07, whole game: hare beside the release, causes, charge on or off, films | 5 | **no, repeated once the check passes** |

## Planned 2026-12-25, not started — train the hare on the ball at the feet near the camera

**Why.** At 26 moments where a person confirmed the ball near the camera, the hare's best find is on it in 13 and Detector B's in 24 (entry below). It starts only after the
path chooser is decided and the held-out game is measured, and when the trainings now on hold are settled.

**How many moments.** Counted in the saved finds of one whole game (Lakefront 06.07, a look every 3 s in play, 1,355 looks): in 89 Detector B's best find is near the
camera, on the field and scores 0.6 or more; in 28 of those the hare looks elsewhere or is unsure (below 0.6). The other nine games are not searched yet. If they are like this one, ten games
give about 900 moments, about 280 of them in doubt. That is a guess from one game: the reference detector's finds near the camera differ sixfold between six of them (311 to 1,862).
The hare's training games of 2026 have 2,751 usable ball marks from people, 814 of them near the camera, in 368 passages.

**What training holds already (added the same day, before any run).** Near the camera it has 797 marked and 325 filled-in balls from people, and **1,646 machine-made positions that nobody checked**: finds from
0.6 up of the reference detector and, in some games, of Detector B. Some are wrong:
- Eleven of them lie within 20 frames and about 130 px of a spot of the 58 that a person judged. Six lie on the ball. Five lie nearest to a spot that is not the ball, all in Hilton 06.08: two of these are surely that spot
  (19 px, 4 frames and 39 px, 8 frames away), two probably (61 and 66 px, 4 frames), one doubtful (103 px, 12 frames).
- In Fairport 05.28, where all of them come from the reference detector, Detector B's best find is at 92 of 117 near the camera, another find of it at 8, and it sees nothing at 17 (15%). In Lakefront 06.07, where most
  come from Detector B itself, it sees nothing at 25 of 305. Detector B is not the truth either, so this counts doubts, not mistakes.

Far from the camera the training set holds 5,793 such unchecked positions, beside 1,778 marked and 880 filled-in balls from people. They are only counted here; nothing about them changes.

So the near ones are cleaned first, and that is an arm of its own. **Before that, 20 removed and 20 kept positions, drawn by chance,** are looked at by the assistant that runs this and by a second one that starts fresh, neither
knowing which is which. Where the two differ, it counts as not the ball. How many of each group are the ball is written down. If more than half of the removed ones are the ball, or no smaller share than of the
kept ones, the cleaning is wrong and is not used.

**Which games.** Chili Vortex 05.27, Fairport 05.28, Western 05.30, Irondequoit 06.04, BU15 06.07, Lakefront 06.07, Hilton 06.08, Lakefront 06.10, Cuyahoga 03.21, Upper 90 05.10. All
are training games already. No held-out game, and neither practice game (Fairport 05.30, Pittsford 06.01).

**Labels: Detector B only where it is sure, and sure needs more than its score.** On marks of Lakefront 06.07 it is right in 76 of 77 cases from 0.6 up. At the 58 hard moments it is right in 20 of the 22 cases that
can be judged, and both mistakes score above 0.7. It trained on all ten games, so both numbers are its best. A moment is taken only if all of this holds:
1. its best find of the whole picture is near the camera, on the field, at a player's feet, and scores 0.6 or more;
2. it finds the same ball 4 frames before and after, where a rolling or resting ball can be;
3. no mark from a person is within 3 s, and none of the 58 judged moments is within 10 s.

Then 40 of the taken moments, drawn by chance, are looked at twice: by the assistant that runs this and by a second one that starts fresh; neither sees a score or whose find it is. Where the two differ, it counts as wrong.
**Fewer than 38 right: no training.** The labels carry their own source, never "human".

**Is it worth training at all?** Fixed on 2026-12-25, after two of the ten games had been counted: a near position is *contradicted* if Detector B's best find in the same frame lies elsewhere and scores 0.6 or more.
Only positions that came from another detector than B count, because B cannot contradict itself. Under 5% contradicted: these positions are not the cause, no training. Over 15%: it runs. Between: it runs, but little is
expected. The two games: Fairport 05.28 15 of 117 (12.8%); Lakefront 06.07 9 of 305 (3.0%), most of them B's own. From 0.8 up it would be 2 of 422, so the limit decides. A contradiction is not a proven mistake (at the 58
moments both of B's errors scored above 0.7), so the 20 and 20 are looked at as well.

**The arms, three seeds each,** everything else the same. First `asis`, `cleaned` and `none`, about 5 hours with the count; `with` only afterwards:
- `asis`: the training data as it is, without the 576 windows on checked wrong finds. That is v8's recipe less the two practice games, the `without` arm of the round of 2026-12-24. Its three seeds exist and are used
  again if the training code has not changed since. (Until 2026-12-25 the plan built on the arm `with`; that arm was 191 against v8's 231 on the unseen games, 47 of the difference on Pittsford 05.07 alone.);
- `none`: without all 1,646 machine-made positions near the camera;
- `cleaned`: without the machine-made positions near the camera at which Detector B has no find of 0.3 or more within 30 px;
- `with`: `cleaned` and the new moments, those in doubt and as many where the hare was right.

**Time on the 4070 for all of it, about 9 hours:** Detector B over eight games, a look every 3 s, about 25 minutes each (two games are saved): 3.3 h. Detector B at the machine-made positions near the camera: about
20 minutes. Nine models at 20 minutes of training and 10 of scoring, as in the last full round: 4.5 h. The hare at the new moments and at the 58: about half an hour. Before that, the code that makes such labels has to be written and tested.

**What counts as success, all three, for `cleaned` and for `with`, each against `asis`; if both pass, `with` is kept only if it also beats `cleaned` by rule 1:**
1. At the 26 judged balls, the arm has its best find on the ball at least 4 times more often than `asis` on average, and in no seed less often. At the other moments it picks a spot judged not the ball no more often.
2. On the two practice games the 101 marks near the camera get no worse together, and the far ones lose at most 1 in 100.
3. The path on a whole practice game is right at more marks than with the hare of today. Only then the held-out game, once.

The 58 were picked where today's hare was in doubt, so any newly trained model will probably beat its 13. That is why the arms are compared with each other, never with 13. The 58 come from games in the training set: they test
these moments, not new games. 26 balls are few, so a gain of 1 to 3 says nothing.

## Planned 2026-12-25, not started — Detector B scores the hare's own finds near the camera

**Idea.** Near the camera the hare finds the ball but ranks something else above it, and Detector B ranks it first more often. So B looks only at small crops around the hare's near finds and gives them a new score. Far finds stay as they are.
**It needs a game neither has seen, and there is none.** Read from both training records: every game with human marks near the camera was in the hare's or in Detector B's training or is held out. Pittsford 05.07, held out for the hare, is one of
B's 16 training games. Unseen by both are only games of the older camera at about half the resolution, without marks. The held-out games are not used for this choice.
**What a fresh game needs:** about 150 near marks in at least 50 passages, for an 80% chance to see a gain of 10 points (15 of 100 won, 5 lost) with a 95% interval above 0; about 80 marks for a gain of 15.
**Proposed rule for 150 marks:** at least 10 more with the ball first, the interval above 0, neither half loses more than 2, far marks unchanged, less than 20 minutes added per game on the 4070 (10 to 15 expected: 18 ms a crop, 10,000 looks, 3 to 5 near finds).

**The next new game (2027-01-03) is indoors:** a smaller field, fewer players, other light. It is a first look and cannot stand for outdoor games. Written down before it is recorded:
- **It passes:** the way works where the ball is large and near. It is built as an option that is off, and waits for the next outdoor game. No setting changes.
- **It fails:** first it is asked why. If the ball is not among the hare's near finds, or Detector B does not rank it first in the whole picture either, both finders are strange to indoor pictures (the hare trained on one indoor game, Detector B on none that is known),
  and this says nothing about outdoor games. If the ball is among the hare's finds and B ranks it first in the whole picture but not on the crops, the way itself is at fault and is dropped.
- The charge for lying far from the players needs twelve on the field, so with a smaller team it is off. Its results do not carry over either.
- The recording changes its picture profile every 6:15 (four profiles). The near marks are drawn evenly from the four by the recording's list of blocks, leaving out the seconds around each change. All marks decide;
  beside them stand the blocks with the normal profile alone and the recording's seam values. The marks also serve the comparison of the profiles (15 a block), so nobody marks twice.

## Planned 2026-12-25 — the next job on saved finds, rules fixed before the run

It follows the repeat of Lakefront 06.07 and uses the processor only, on the practice material whose players come from both searches. Every table gets a second column, *play only*. Left out are marks at most 1.25 s from a moment that a person called out
of play, and marks in a run of marks outside the outline longer than 4 s (at most 10 s apart, none inside between them). A shorter run may be a high ball or play along the line: it stays, is counted, and one line shows the marks without it. Every difference in right marks is given with its 95% interval, drawn again by passage (marks at most 10 s apart are one passage), because neighbouring marks repeat each other.
1. *(Replaced before it ran by the plan at the top, "the charge far from the players on the release's path".)* **The released path without the charge for lying far from the players** (`release-off` against `release`), first. It passes with more right marks on the whole game and in total, and no more time on a wrong object on any game or
   passage, the two of Fairport 05.30 with a spare ball included. Detector B trained on these games, and a spare ball, which the charge is there for, hardly occurs in them. Both are said with the result.
2. **Detector B's finds near the camera and the hare's far away** (`both8-near-far`), split where the marks are split, 1000 of 2160 px from the top. Scores are taken as they are, though 0.5 does not mean the same for both. This is the most that scoring the hare's near finds with Detector B could give. If it does not come near `release`, that plan is dropped.
3. **How long instead of a charge at each look:** a passage of the path outside the outline that lasts longer than **16 s**, with twelve or more players on the field at half or more of its looks, is struck out, and the path is chosen again
   without those finds, again and again until none is left, at most five times. The path can go back to the same ball a second later, so the number of rounds is reported, and a path that has not settled after five fails. No charge for lying far from the players. Two sightings outside belong to one passage if they are at most 10 s apart with none inside between them.
   - *Where 16 s comes from:* the longest stretch of marks with the game ball outside, joined the same way, is 16.0 s on the Western clip, 15.5 on Cuyahoga, 15.0 on Fairport 05.28 and 8.0 on Lakefront 06.10. Lakefront 06.07 has one of 43.9 s; it
     is left out of the choice because that game tests the rule.
   - *It passes with all of these on Lakefront 06.07:* no passage of 10 s or more beside the field while the marks put the ball elsewhere; over the whole play, marks or not, no more such passages and no more seconds in them than the released path
     has; and no fewer right marks in play than without any charge, the interval beside it. All marks stand beside that and do not decide, because the 43.9 s are stopped play and striking them is right. The two passages of 44 and 38 s that
     gave the first warning held no marks at all.
   - *The clips can only show that it does no harm,* since 16 s was read from them. Lakefront is its only test.
   - *Beside the result* stands every struck passage and whether the marks had the game ball there. 16 s is the longest real stretch of four clips, so a slightly longer one in another game would be struck.
   - *The first version, of the same day and never run, contradicted itself:* the limit was the longest stretch of all marks, which is 44 s and strikes almost nothing, and it allowed no passage of 10 s beside the field at all, which even a
     perfect path would break, because play along the far line lies 2 to 60 px outside the drawn outline for up to 16 s.
4. **Detector B every 8 frames** beside every 4: half the search. On a computer without a strong graphics card the search is most of the time, so this line matters more than a faster model on the test machine. The lines so
   far (`b`, `hare`, `b-plain`) use the costs set for every 4 frames. The chooser charges a missed look 2.1 and a find minus the logarithm of its score, look by look, but a new start a fixed 6.0 and 0.25 a degree. With half the looks a
   new start weighs twice as much. So `b-timed`, `b-plain-timed` and `hare-timed` halve these two sums (3.0 and 0.125), which is the same as doubling everything charged by the look. It follows from the step alone and is not tuned.
   `b-plain-timed` differs from `release` only in the step. A way every 8 frames can take the place of every 4 if the whole 95% interval of the difference in right marks lies above minus 2 in 100 marks and no game has more time on a wrong object.
5. **The search of each way is given in looks and in pictures the model sees** (60 tiles a look for Detector B, 281 crops for the hare), beside minutes on the test machine, because only the first two hold for other computers.

**Before any path is chosen** `instrument_check.py` refuses saved inputs with fewer than 14 players on the field a look, missing marks, a wrong speed or recording, or a path chooser that no longer gives the stored path of a fixed minute.
That holds for the clips too: the saved players of `fresh1` are of the whole picture alone (median 8, the release has 23).

## Planned 2026-12-25 — a panel of assistants in a person's place, only if it is needed

- **It is tested first** on frames with a person's mark: the marked spot and one decoy (a sure find of a detector at least 60 px away in the same frame), in random order, without saying where either comes from. Near and far apart, at least 100 frames each, from at least four games.
- **It passes for a side** if it picks the marked spot in at least 95% of its answers near the camera and 90% far away, and says "can't tell" at most 10% of the time. A side that fails is not judged by the panel.
- The 58 answers about the ball at the feet are a second check, reported apart, with "neither" allowed.
- No detector that is being judged, or that made the marks being checked, is part of the panel.
- The panel is three different models, a small, a middle and a large one, so that they do not share every mistake. The majority counts; without one it is "can't tell". Reported are how often each is wrong and how often they are wrong
  together, near and far apart; that also shows whether the small one is good enough alone. The pictures go to no other service.
- **It has to be tested by 2027-01-02,** because the marks of the game on 2027-01-03 depend on it; earlier if two ways come out too close to tell apart. First it is counted whether four games give 100 near pairs, before a picture is cut.
- **Counted on 2026-12-25: they do.** With the reference detector's saved finds alone as decoys (0.3 or more, at least 60 px from the mark, in the same or a neighbouring frame), twelve practice and training games give 191 near and 829 far
  pairs. The five richest near the camera are Chili Vortex 05.27 (40), Lakefront 06.10 (39), Western (18), Lakefront 06.07 (17) and BU15 (15), 129 together. Many lie close together in time, so the draw takes them from as many passages as it can. No held-out game is used.
- For stretches of a whole game the question is "which spot is the ball, or neither". A stretch with only "can't tell" counts for neither version.

## 2026-12-25 — 58 answers about the ball at a player's feet near the camera

**The set** (`near_feet.py`): 58 moments of six practice games where the reference detector has a find at a player's feet near the camera and the hare
is unsure or looks elsewhere. A person said of every marked spot whether it is the game ball. The answers are in `judged_near_feet.json`, for judging
only, never for training. The hare trained on other moments of all six games.

- **26 of the 58 show the ball, in 31 no marked spot is it, 1 cannot be told.**
- Where the ball is one of the spots, the hare's best find is on it in 13 of 26 and the reference detector's in 22. **This comparison is not fair:** every
  picture began with a find of the reference detector where the hare was in doubt. With both spots in one picture it is 4 to 5.
- **The reference detector's own finds are wrong in 35 of the 57 that can be judged.** With one spot in the picture: below a score of 0.6 wrong in 12 of 14, from 0.8 right in 12 of 16.
  So finds at the feet near the camera must not become training positions without a person looking.

**Planned before it ran** (`run_judged_spots.ps1`): Detector B's best find at the same frames, and whether the charge for lying far from the
players hits these spots, with the product's player search. Rule: near the camera the charge *holds* if it hits at most 1 of the 26 balls and a larger share of the
spots that are not the ball. If it hits 2 or more balls, that speaks for dropping it; the whole game decides. If it hits next to nothing, this set says nothing about it.
The release's path at these moments needs the seconds around each and is not measured here.

**Measured** (commit `327cafe5`; Detector B trained on these six games too, so both finders are at their best here):

| Best find, at the 26 moments with the ball on a marked spot | on the ball |
|---|---|
| Detector B, whole picture | 24 |
| Detector B, near the camera and on the field only (as the other two were asked) | 25 |
| Reference detector | 22 |
| Hare | 13 |

- The moments were picked where the hare was in doubt, so its 13 is lower than it would be on moments picked at random. Detector B played no part in the
  picking. What the table does show: the ball can be found in these pictures, so most of the hare's misses here are the hare's own.
- At the 32 other moments Detector B's best find is on a marked spot only twice, and both were judged not the ball. Whether its find elsewhere is the ball was not asked.
- **The charge for lying far from the players hits 5 of the 26 balls (19%) and 9 of the 49 spots that are not the ball (18%).** By the rule above that speaks for
  dropping it: near the camera it does not tell the ball from other things. All 58 pictures have at least twelve players on the field (median 28), so this is not
  the fault of a poor player search. The charge only makes a find dearer; how often it changes the path is for the whole game to show, which decides.

## 2026-12-25 — Counted again from the finds alone: near the camera the hare ranks the ball first less often

Lakefront SC 06.07, 577 marks, a look every 8 frames. Only the finds are counted, so the missing players of the whole-game test do not matter. The hare trained on this game.

| the ball is | hare, near (102) | Detector B, near | reference detector, near | hare, far (475) | Detector B, far | reference detector, far |
|---|---:|---:|---:|---:|---:|---:|
| the best find | 67% | 89% | 83% | 57% | 63% | 56% |
| among the finds, not the best | 25% | 1% | 11% | 24% | 23% | 24% |
| not found | 2% | 3% | 6% | 16% | 14% | 21% |
| left out before choosing | 7% | 7% | - | 2% | 0% | - |

- **Near the camera the hare finds the ball but ranks something else above it** in a quarter of the marks. Far away it is close to Detector B.
- The 7 near marks left out are one passage of 14 s where the game ball rests on the line, so the rule for balls lying still drops it. One
  passage is no reason to change the rule.
- On the clips nearly all the time on a wrong object is one stretch of Western, about 20 s, mostly with the ball near the camera.

## 2026-12-25 — Result on the clips: a charge for finds beside the field does harm; dropping the old one helps a little

The clip part of the plan below, code `15575de1`. Lakefront 06.10, Cuyahoga and Western together, whose saved players come from both searches (median 23, 25 and 26 on the field a look): 292 marks, 192 s of
judged time. The hare trained on all three. The whole-game part is still to come, so nothing is chosen yet.

| way | right marks | on the right ball | on a wrong object | losses over 2 s |
|---|---:|---:|---:|---:|
| `hare`, as now | 255 | 86.8% | 9.0% | 4 |
| `hare-off` (no charge for being far from the players) | 260 | 89.2% | 6.8% | 4 |
| `hare-plain` (no rule for balls lying still) | 235 | 78.8% | 16.9% | 7 |
| `hare-out1` / `hare-out2` (finds beside the field charged) | 221 / 220 | 77.4% / 77.1% | 16.5% | 7 |
| `hare-off-out1` / `hare-off-out2` | 223 / 222 | 79.0% / 78.7% | 14.9% | 7 |
| `b` (Detector B every 8) | 243 | 82.1% | 9.9% | 4 |
| `both8-plain` | 241 | 79.8% | 15.9% | 7 |
| `both8-out1` / `both8-off-out1` | 226 / 229 | 78.9% / 80.9% | 15.0% / 13.1% | 6 |

Release 0.6.1's looks every 4 frames exist only for Western: `release` 109 of 135 marks, 79.5% right and 11.1% wrong, beside the hare's 106, 80.1% and 15.0%.

- **Why the charge harms:** the game ball itself lies more than 25 px outside the outline at 62 of the 292 marks, because it is out of play or high over the
  far line. Charged there, the path goes to something on the field. In Lakefront that costs 8 s in one stretch where every mark was right before.
  The strength hardly matters: 0.37 and 0.135 give nearly the same path. Lying beside the field does not tell the game ball from a second ball.
- **Both finders together do not beat the hare** on these clips.
- **On clips with the product's player search the hare is level with Detector B or better.** So the 22 points it lay behind on the whole game are either the missing
  players or what the clips do not show.

## 2026-12-25 — Plan: the same finds with different choosers, and different finds with the same chooser

**Not decided yet.** The game's saved players were not the product's (entry above). The first job was ended after the clips; the
game part runs again with the right players, by the same rule.

**Why.** On the whole game below, the hare is right at 71% of the marks and release 0.6.1 at 93%. Is that the finds or the
choosing? `run_chooser.ps1`, from saved finds only; no model runs and nothing is trained.

| way | finds | looks every | rule for balls lying still | view |
|---|---|---:|---|---|
| `hare` | hare | 8 | yes | closer |
| `hare-plain` | hare | 8 | no, as in the release | closer |
| `b`, `b-plain` | Detector B | 8 | yes, no | closer |
| `release` | Detector B | 4 | no | wide |
| `release-closer` | Detector B | 4 | no | closer |
| `both-plain` | both together | 4 (the hare 8 on the whole game) | no | closer |
| `both8-plain` | both together | 8 | no | closer |
| `hare-out1`, `hare-out2` | hare, finds beside the field charged 1 or 2 | 8 | yes | closer |
| `both8-out1` | both, the same charge of 1 | 8 | yes | closer |

- **Both together** (`clip_path.together`): two finds within 12 px are one, at the place of the surer finder, with the score 1 - (1 - a)(1 - b).
- **The charge:** the score of a find more than 25 px outside the outline is multiplied by 0.37 (or 0.135). To the chooser that is a cost of 1
  (or 2) a look, against 2.1 for a look without a find. It is not a ban, because high balls over the far line are drawn outside too.

**Material.** Lakefront SC 06.07 whole, and the four practice clips. The hare trained on all five games. Two clips have Detector B's
finds only every 8th frame, so there the ways that look every 4 frames are left out and `b-plain` stands in for the release.

**Added after the first job stopped before any result** (it did not read how often one clip was searched), and after the table of the three charges in the entry
below was read: `hare-off` (no charge for being far from the players), `hare-off-out1` and `hare-off-out2` (none, but 1 or 2 for lying beside
the field), and `both8-off-out1`. Expected: `hare-off-out1` keeps most of the 39 regained marks without the long passages outside.
It is judged as the charge is, with one more condition for every way without the old charge: no more passages of 10 s or more
beside the field (`outside_long`) than `hare` has. If several pass, the one with the most right marks on the whole game is taken.

A second job, planned while the first ran and before any of its results was read: `release-off` and `release-off-out1` (the release's path without the old
charge, and with 1 for lying beside the field; judged against `release` in the same way), and `hare-every4` on the four clips, where the hare's finds are
saved every 4 frames. It tells whether looking twice as often is part of the release's lead.

**What is expected.** The release has the same path chooser. It differs only in the rule for balls lying still and in how often it looks. So
`hare-plain` should not come near it: 65 to 72% on the whole game. `both-plain` should come within a few points of it. The charge
should win back part of the 21 s lost to a ball beside the field, and `hare-out1` should reach 75 to 80%.

**What decides, fixed before the run.** A way *reaches the release* if its share of right marks on the whole game is at most 2 points
below, its share of judged time on a wrong object at most 2 points above, and both hold again over the judged time of the three
timed clips together.
- `hare-plain` reaches it: the finder was never the problem, and the hare goes on with that chooser.
- Only a way with both finders reaches it: the hare adds nothing to position unless that way also beats the release by 2 points of right marks. It
  needs Detector B's search as well, so its time is the release's or more.
- None reaches it: the hare's finds are what is missing. What it still has is speed: 87 minutes of searching against 6.5 hours.
- **The charge** is judged by itself, with the rule of `lost_ball.py` against `hare`. If both strengths pass, the smaller is taken unless
  the larger regains at least 3 marks more both near and far.

**The unseen game.** Every game with marks that is not held out is in the hare's training, so there is no free one. Lakefront SC Sullivan 06.06 is
outside both finders' training and was named for this on 2026-12-24. It is held out: whatever is chosen here is
measured there once, with `hare`, `release` and the chosen way only, and nothing is chosen from it.

## 2026-12-25 — Result: on a whole practice game the hare follows clearly worse than release 0.6.1

**Provisional: the player search was not the product's, so neither the hare's path nor the release's is as it should be (entry above).**

The plan is below ("a whole game beside the released version"). Lakefront SC 06.07, 577 marks, 186 s of judged time out of about 68 minutes of play.
**The hare trained on this game, so this is its best case.**

| | hare | release 0.6.1 | Detector B every 8 | reference detector |
|---|---:|---:|---:|---:|
| marks with the position right | 71% | 93% | 88% | 78% |
| judged time on a wrong object | 23.9% | 4.6% | 3.1% | 10.8% |
| judged time without a position | 0.9% | 0.2% | 5.5% | 4.9% |
| marks with the ball in the picture | 438 | 551 | 526 | 514 |
| judged losses over 2 s / over 5 s | 6 / 0 | 1 / 0 | 1 / 0 | 4 / 1 |
| jumps of 15 / 10 degrees | 10 / 37 | 16 / 26 | 18 / 37 | 17 / 39 |
| time to search | 87 min | 6 h 27 min, with players | | |

- **What costs the hare most** (`loss_causes.py`, 53.5 s judged as lost): out of play 21.0 s; seen but not chosen 18.4 s; hidden 4.1 s;
  not seen 3.2 s; losses too short to list 6.8 s. "Not seen" is 6%, far under the 40% fixed for more labels, so
  the plan for more labelled games does not run.
- **Looked at:** people behind the far goal line kick a second ball about. The hare scores it 0.9 and the game ball, on the far side, 0.35. The
  ball moves, so the rule for balls lying still does not see it.
- **"Far from the players" hits the game ball, not the wrong thing.** At 31 of the hare's 149 wrong marks the game ball itself was charged; of the
  seconds on a wrong object none was. In one loss the ball lies in the open at 0.97 to 0.98 and the path stays on something at 0.55. The charge
  needs 12 players on the field; a median of 5 is found, and 12 or more on 12% of the looks. Release 0.6.1 pays for it too: the game ball was charged
  at 13 of its 32 wrong marks (and at 14 right ones).
- **Are the marks fair?** 286 of the 577 come from two whole files marked throughout, so no finder chose those moments (the suggestions shown were the
  reference detector's). There the release is right at 97%, Detector B 93%, the hare 79%, the reference 77%. The other sets were picked at hard
  moments with suggestions from an earlier detector, or where finders disagreed; the release leads in every larger one except the near set (87%
  against the reference's 94%). So how the marks were chosen does not explain the gap. The marks do not sit closer to Detector B's finds than to the hare's.
- **Three passages were filmed.** In the quiet one both follow well. In the other two the hare looks at the wrong part of the field several times.
- **Charging far finds in another way** (median 5 players on the field, so the charge was off on 88% of the looks; first left out, because the launch command lacked the option; then run from the saved finds):

| hare's finds | degrees, as now | metres | no charge |
|---|---:|---:|---:|
| right marks, of 577 | 403 | 416 | 433 |
| regained / lost | - | 21 / 8 | 39 / 9 |
| judged time on a wrong object | 23.9% | 22.5% | 19.2% |

  Metres fail the rule (far marks: 3 regained, 8 lost). No charge passes it. **It is not taken by itself:** in two passages of 44 and 38 s without marks its path
  follows something about 95 px outside the outline, where the release stays on the field. That is the danger the charge was made for.

## 2026-12-24 — The swipe answers are read by one command; 13 doubtful marks leave the scores

`run_swipe_answers.ps1` read all 52 answers given so far, on 11 practice games. 36 agree with the game's own mark, 15 say it cannot be told
or it is neither spot, 1 disputes the mark. That is 16 frames to leave out, 4 spare balls and 32 places that are not a ball; the
first two are exactly what had been worked out by hand for the running trainings.

**Scores change a little from here on:** 13 of the 16 frames still have a ball mark (3 each on Cuyahoga and Fairport 05.30, 2 on Chili
05.27, 1 each on GUFC, Western, Irondequoit 06.04, Lakefront 06.07 and Hilton). They are in `doubtful_marks.json`, and `field_score`,
`clip_path`, `film_score` and `follow_score` leave them out. Figures above and below this entry still count them. Held-out games have none.

## 2026-12-24 — Plan: more training games with labels from a reference model, if "not seen" is what costs most

**Why.** 15 of the hare's 25 training games hold only 2 to 15 labels from a reference model (Detector B's confident, moving
finds, `reference_labels.py`). Nearly all of the 7,439 come from ten games.

**When, fixed before the first cause list exists.** The list of `loss_causes.py` for the hare's path on the whole game (the entry
below) decides. The labels come next only if "not seen" holds at least 40% of the lost seconds that the marks can judge, and more
than "seen, not chosen" and "seen, left out" together. Otherwise choosing is worked on first, because labels do not mend it.

**Games.** Those 15 (none on the hold-out list; the held frames of two of them stay out) and five new ones: NY Rush
2024.06.19, Pittsford 2024.06.27, Fairport 2024.07.17, Chili 2024.09.30, RNY 2025.05.07. About 300 labels a game. Passages are taken where
the hare's best find and the finds saved with the game disagree, because places where both agree teach little.
100 random labels are looked at before training; more than 5 wrong ones stop it.

**Trainings.** Three, seeds 0 to 2, equal to the plain arm of the size round but for the added labels.

**Rule,** on the 181 marks of Fairport 05.30 and Pittsford 06.01 against those three: at least 12 more marks on average whose best find is the
ball, at least two of three seeds better, and neither near nor far worse on average. Otherwise the labels are dropped.

**Weak point.** All 20 games have pictures 4096 px wide, the games that count are 7680 wide, and no other wide game is free. An earlier
detector gained nothing from more games (DECISIONS 2026-06-25).

**Time.** Detector B's model takes one tile at a time, so searching in groups does not help it: 60 tiles take 1.06 s a look on a
7680 px game on the RTX 4070 laptop, 94% of its time. A 4096 px game has fewer tiles.

## 2026-12-24 — Result: "far from the players" in metres passes its rule; its gain comes from Detector B's finds

**Players found on the field, median a look** (the charge needs 12): the three clips 23, 25 and 26; Fairport 05.28 22 and 20 in its halves; the two passages of Fairport 05.30 only 11 and 2, so there it was mostly off and they are repeated.

The plan and its rule are below ("is it right to charge a find for lying far from the players?"). Together: three clips
with the hare's finds, two passages of Fairport 05.30, and all of Fairport 05.28 with Detector B's finds.

| | now (degrees) | metres | no charge |
|---|---|---|---|
| near marks right (82) | 55 | 66 | 68 |
| far marks right (313) | 279 | 282 | 284 |
| marks lost that were right | - | 0 | 0 |
| passages better / worse | - | 5 / 0 | 7 / 0 |
| time on a wrong object | 8.9% | 8.3% | 6.3% |
| seconds more on the right ball | - | 3.6 | 8.1 |

- **Both pass, and `metres` is taken** by the rule: no charge regains 2 marks more on each side, and 3 were needed.
- **The gain is not the hare's.** With the hare's finds alone, metres regain 1 mark (far), and fail the rule by themselves; no charge
  regains 5 (2 near) and passes. All 11 near marks that metres regain are three passages of Fairport 05.28 with Detector B's finds
  (25:05, 75:12 and 80:31 after the kick-off), where the ball was the best find and was not chosen.
- One of the five passages is no case: at 14:56 and 15:01 of the same game the path gets right although the ball is not among the
  finds. Without it metres still pass, with 4 passages better and none worse.
- With Detector B's finds on the clips of the hare's games neither way passes, for too few passages. On Western 05.30 no charge
  brings the time on the right ball from 88.0 to 99.4 of 112 s, metres to 91.0.
- No spare ball far from the players was followed more under either way. One was in the material (Fairport 05.30, the corner), so the
  danger the charge was made for is hardly tested.
- **Next:** the whole-game test chooses the hare's path both ways. Until that is read the product and the default stay as they are.

## 2026-12-24 — Plan: a whole game beside the released version

**Question.** Over a whole game, how often is the hare's position right, how long is the ball lost, and how often does the
picture jump, compared with release 0.6.1?

**Game.** Lakefront SC 06.07 (home), a practice game, in place of Fairport 05.28. A loss can only be timed where human marks lie at
most 1.25 s apart. Fairport has 18 s of that and never more than 2 s in a row, so it cannot show a loss over 5 s.
Lakefront has 179 s, with nine stretches of 5 s or more. *The hare trained on this game, so the result is a best case and says
nothing about unseen games.* 179 s are about 4% of the play and most marks come from two of the recording's 16 files, so "at most 4 losses
over 5 s a game" cannot be shown here.

**Paths.** `run_game_test.ps1 -Batch 8 -Framing middle22 -Release`: the hare every 8 frames, and any way of charging far finds that
passed its test; Detector B every 8 frames; the reference detector's finds; and `release`. Release 0.6.1 finds the ball with the same
Detector B file and the same path chooser, but looks every 4 frames, has the wider view and no rule for balls lying still, so it gets
its own path. One difference stays: finds on the recording's timestamp are ignored here and were not in 0.6.1.

**Table** (`game_table.py`), fixed before the run: the share of marks and of the judged time with the right position; losses over
5 s in the judged time, and stretches over 5 s without any position in the whole play; marks with the ball in the picture; and
jumps: the picture swings at least 15 degrees one way and as far back within 4 s (also counted at 10 degrees). Real play can do
that too, so of the judged ones it says how many had the position on a wrong object.

**Films.** Three passages of a minute, each inside one file of the recording and inside a half, drawn from the hare's path and from the
released version's, without stabilization and seam correction for both: around the hare's longest loss in the judged time; the
one with the most changes of direction of 5 degrees or more; and the one with the least panning. The last two are counted over
both cameras together. No rule decides here: the table is a report, and people judge the films.

## 2026-12-24 — Result: scoring a find on several frames does not pass on four unseen games

The plan and rule are under "does scoring a find on several frames hold up on unseen games?" below. Job 3134k, code
`b42c3ccb`, v8 seed 1, 476 marks. There were two tries, the two scores; **neither passes, and neither is built.**

| Ball is the first find | One frame, as now | Average of the scores | Averaged input |
|---|---:|---:|---:|
| Pittsford 05.07 (207 marks) | 113 | 124 | 73 |
| West Seneca 05.31 (79) | 49 | 49 | 29 |
| Fairport 06.06 (69) | 37 | 39 | 26 |
| Sullivan 06.06 (121) | 68 | 70 | 58 |
| **Together (476)** | **267** | **282** | **186** |
| near (316) / far (160) | 198 / 69 | 212 / 70 | 136 / 50 |

- **Average of the scores:** 41 marks won and 26 lost, so 15 more; 24 were needed. The 95% interval is -1 to +31, so it may also do
  nothing. The other two parts of the rule hold: three games gain, none loses, and neither near nor far gets worse. 11 of the 15
  come from one game.
- **Averaged input:** 19 won, 100 lost. Clearly worse.
- **Following a find works:** 74 of 75 near pairs and 82 of 90 far pairs hold (36 and 41 if the place is not moved). So the
  frames were looked at in the right place, and what they add is little.
- **Cost:** 100 extra crops a search, on top of 358.
- With the 12 finds on the field that are followed, the ball can be first in at most 326 of the 476 marks, 59 more than now.
- These games have now been used for one more decision about the hare.

## 2026-12-24 — Plan: is it right to charge a find for lying far from the players?

**Why.** The path chooser adds a cost of 2.5 to a find whose 4th-nearest player is more than 12 degrees away and which lies more
than 30 degrees from the middle of the players (both times the field's width in degrees over 135; at least 12 players
on the field). It came in on 2026-12-12 against a spare ball rolling beside a lone person. It is waived only where a near
detector and Detector B agree, so never for one finder alone. In the longest loss of the entry below the ball was the
hare's best find several times, far from the players, and was not chosen.

**A bias, worked out from the outlines of four clips:** along the field, 12 degrees (times the width factor, about 1.2) reach 9 m on
the near touchline, 14.5 m in mid-field and 21 m on the far one. So a near ball is charged sooner than a far one.

**Three ways,** the same finds, players and all other settings (`clip_path.CROWD`):
1. `degrees`: as now.
2. `off`: no charge.
3. `metres`: 4th-nearest player more than 15 m away and more than 35 m along the field from the players' middle, on the ground. These
   are today's limits in mid-field, rounded; nothing was fitted. A field is taken as 95 by 60 m and flat, and the outlines
   of the four clips miss that shape by up to 10 m, so the metres are rough. Where a find has no believable place on the ground
   (in the air, more than 20 m off the field), the degrees decide.

**Material.** The hare's saved finds of Lakefront 06.10, Cuyahoga and Western 05.30; Fairport 05.30, frames 13000 to 13656 and
16280 to 17304, searched anew, with a spare ball at the corner in the second; and all of Fairport 05.28 with Detector B's saved finds (96
marks, 67 near). The clip of Fairport 05.28 is measured but left out of the sum, because the whole game holds it. All are
games the finders trained on. Unseen games have saved finds only at single marks, and no setting is chosen on held-out games.

**Rule** (`lost_ball.verdict`), over all of it together. A way passes if all of these hold against `degrees`:
- more marks regained than lost, and neither near nor far loses more than it regains;
- at least 3 passages better, and at least 3 more better than worse (marks at most 10 s apart are one passage and count once);
- the share of time on a wrong object grows by at most 1 point, and in no clip by more than 2;
- the time on wrong finds that are charged today grows by at most half of the time regained on the right ball;
- no more losses over 5 s.

If both pass, `metres` is taken, because only it still guards against a spare ball; `off` only if it regains at least 3 marks more
than `metres`, near and far. Near the camera nothing is decided with fewer than 3 passages changed. A way that passes is then
checked with the hare's finds in the whole-game test before it becomes a setting. The product is not changed by this.

**Also counted from now on** (`lost_ball.py`): for every marked frame and every loss over 2 s whether the ball was the best find, among
the finds, left out before choosing, or not found.

`recovery_players.py`, part of the dropped follow loop, uses the same limits as a veto; it is not touched.

## 2026-12-24 — Result: more searching does not rescue the hare's own tracking loop; the loop is dropped

**Answer.** The rule planned below ("let the hare search whenever the tracker asks") is failed clearly. One
practice segment, Fairport 05.30, 95 ball marks, code `16d7c056`, one run each:

| Of 95 marks | As in the films | Whole field searched whenever asked |
|---|---:|---:|
| On the ball | 0 | 6 |
| On a wrong object | 1 | 43 |
| No position | 94 | 46 |
| Right less wrong | -1 | -37 (needed: +14 or more) |

- The searches were made: 344 over the whole field, none refused. In 44 of the 89 marks that were not right, a search
  had found the ball and the loop did not stay on it.
- At the 23 moments without a visible ball it had a position in 14, against 1.
- With the shared path chooser the same finder is on the right ball 86.8% of the time on three other practice
  clips (entry "Leaving out balls that lie still beside the field"). So choosing over the whole clip works and
  deciding frame by frame does not.

**Decision.** The loop in `follow.py` gets no more work, and step 2 of its plan is not run. Settings from here:
the shared path chooser, the whole field every 8 frames, balls lying still beside the field left out, no short list of
candidates, nothing special for heads.

**Time.** 5.2 hours per 90 minutes on the 4070 machine's processor for the film with these searches, camera shake
included. The machine was short of memory, so this is not a firm number.

## 2026-12-24 — Result: 8 crops at once make a look 3 times as fast on a graphics chip, with the same finds

Job 3134h, code `03a822bc`, the rule of the next entry, 268 crops a look, Lakefront 06.10.

| Crops at once | Graphics chip, s a look (40 looks) | Processor, 8 threads, s a look (12 looks) |
|---|---:|---:|
| one by one, as before | 1.36 | 1.00 |
| 1, with the quicker input | 0.95 | 0.77 |
| 8 | **0.45** | 0.73 |
| 16 | 0.44 | 0.75 |
| 32 | 0.42 | not run |

- **The finds are the same.** No look changed its first find, on either, and every find of 0.2 or more has its partner
  within 1 px and 0.005. The smallest number within 10% of the fastest on the graphics chip is **8**; it is used from here.
- On the graphics chip the model waited for single crops. Of the 0.45 s left, 0.16 s is making the input on the processor.
- On the processor nearly all of the gain is the quicker input. Running one by one there was quicker than on the chip.
- Graphics memory in use: 525 MB one by one, 577 MB with 8, 769 MB with 32.
- **Worked out for a whole game** (Fairport 05.28: 308 crops, 13,453 looks): 2 hours on the chip in place of 6, and about 3
  hours on this processor. The second leaves too little of the 3.5 hours aimed at for the whole film. Next for the processor:
  wide strips, which cover the field with about a third less area; they wait until the proof run and the trainings are read.
- **Paths side by side:** three paths of the clip in 27 s in place of 63 s, all compared files equal to the last byte.

## 2026-12-24 — Result: the ball is not found better near a full picture of the recording

Question 1 of "does the keyframe cycle matter" below. Job 3134d, code `077aef2f`, 1,277 marks of eleven practice games; all have
a keyframe every 20 frames. **No effect of the size asked for (5 points or more). One under about 8 points could be missed.**

| 0 to 3 frames after a keyframe, less 10 to 19 after | Difference | 95% interval |
|---|---:|---:|
| Hare, first find is the ball | -2.2 points | -9.7 to +5.0 |
| Hare, ball among the finds | 0.0 points | -4.0 to +3.4 |
| Reference detector, first find is the ball | +1.5 points | -5.3 to +7.9 |

So nothing is planned around keyframes from this.

## 2026-12-24 — Result: looks on keyframes are the best of five, but too few; the long losses are not jumps between players

Questions 2 to 4 of "does the keyframe cycle matter" below. Job 3134i, code `b42c3ccb`, Lakefront 06.10, Cuyahoga and Western
05.30, v8 seed 1, spare balls left out. **192 s could be judged** of about 397 s of video, and 113 s of those are Western.

**2. One look every 20 frames, starting at different places after a keyframe**

| Looks | Right ball | Near it | Wrong object | Lost for over 2 / 5 / 10 s | Longest |
|---|---:|---:|---:|---|---:|
| every 8 frames, as now | 86.8% | 4.2% | 9.0% | 4 / 1 / 0 | 9.5 s |
| every 20, on the keyframe | 80.9% | 7.7% | 11.4% | 4 / 1 / 0 | 9.9 s |
| every 20, 4 after | 76.6% | 9.5% | 13.9% | 5 / 2 / 0 | 9.8 s |
| every 20, 8 after | 74.0% | 7.9% | 18.0% | 7 / 3 / 0 | 9.5 s |
| every 20, 12 after | 77.7% | 9.2% | 13.1% | 6 / 1 / 0 | 9.8 s |
| every 20, 16 after | 78.7% | 8.9% | 12.4% | 4 / 2 / 1 | 10.1 s |

- On the keyframe is ahead of the other four, so the first rule is met and asks for another test. It is weak: one of five is
  best by chance in one case of five, it is not ahead on Western, and question 1 found no effect on 1,277 marks.
- The second rule fails: 5.9 points less on the right ball (2 allowed) and 2.4 more on a wrong object (1 allowed). **A look every
  20 frames does not replace one every 8.**
- Gaps up to 2 s are filled here. With 1 s, as in the rule's figure, the looks of Western lie a hair more than 1 s apart, so
  that clip drops out nearly whole. The order at the top is the same and the second rule fails there too.
- A stretch counts as lost from leaving the right ball until it is back, "near it" included.

**3. Where the ball is, against the players**

| Ball | Marks | Hare's path right | Detector B's path right | Hare, share of time right / wrong |
|---|---:|---:|---:|---:|
| clear of all players | 121 | 87% | 89% | 86% / 9% |
| within 30 px of one | 97 | 94% | 74% | 95% / 3% |
| inside a player's box | 74 | 80% | 86% | 80% / 15% |

Under 90% in the clear, so the work is not only on who has the ball. (Detector B: 122, 98 and 72 marks.)

**4. Passing unseen from one player to another.** None of the 4 stretches on a wrong object starts that way with the hare, 3 of 9
with Detector B, and there the rule would also have blocked 27 of 339 steps that end on the right ball. No stretch was near
the camera. The rule cannot be met; **it is not built.**

**Read afterwards, not planned: the longest loss.** All 13 marks near the camera are from one passage of 19 s in Western, and the
path is wrong in all 13. A long pass goes to the near left corner. In 4 of the 13 the ball is the hare's best find at the
look beside the mark, in 2 more its second, with scores of 0.6 to 0.98; in the other 7 it is out of play or not found. The path follows
something slow on the far side instead. So this loss is made by the choosing. A suspect: the path chooser adds a cost to
finds far from most players and waives it only where two finders agree. The hare works alone, so it is never waived.
That is not shown yet.

## 2026-12-24 — The product's default view gives the camera path of the view Mark chose

Job 3134e, Lakefront 06.10: the default and `middle22` give the same camera path, ball path and settings, compared byte for
byte. It ran on this branch. The film planner here differs from main in two things: finds on the recording's timestamp are
ignored, and there are optional settings that are off by default (a limit on how long the camera holds, a solver for rolling
windows with its cache, a given centre of play, a given tilt range). Whether ignoring the timestamp helps is not measured.

## 2026-12-24 — A whole game: the path is quick enough, looking for the ball is not; planned: many crops at once

**Measured on the 4070 machine, Fairport 05.28 (113,620 frames, about 95 minutes).**

| Step | Time |
|---|---:|
| Path and camera, whole game, 13,453 looks | 882 s |
| Path and camera, whole game, only 596 looks | 827 to 913 s |
| Path and camera, clips of 1,820 and 4,220 frames | about 18 and 32 s |
| Hare, one look over the whole field, on the graphics chip (298 looks) | 1.62 s |
| Detector B, one look, same chip (298 looks) | 1.1 s |

- The path's time follows the length of the game, not the number of finds: about 9 s a minute of game.
- **At 1.62 s a look, every 8 frames, the hare needs about 6 hours for this game, on a graphics chip.** That is worked
  out from 298 looks, not measured over the game. The aim for the finished film is 3.5 hours, and 8 at most, on a
  laptop's processor alone. So the search as it is does not fit the product.
- The trial of the whole-game test planned the camera over the whole game for its four minutes of finds. It now
  plans only its own part.

**Question.** A look runs the model on 308 crops, one at a time. How much faster is it with 8, 16 or 32 at once, and are
the finds the same?

**Method.** `run_look_speed.ps1`, one practice clip (Lakefront 06.10), v8 seed 1. Graphics chip: 40 looks one by one, then with
1, 8, 16 and 32 at once. Processor alone, if it fits in: 12 looks one by one and with 16, 8 and 1. At most about 15 minutes in all.
`--batch 1` also shows what the quicker way of making the input gives by itself. The same job chooses three paths of the
clip one after the other and side by side; their files must be equal to the last byte.

**Rule, fixed before the run.** A number of crops may be used if, against one by one on the same chip, no look changes
its first find, and every find scoring 0.2 or more has a partner within 1 px and 0.005 of its score. The number of
looks whose first find changed is stated in any case. Of the numbers that pass, the smallest within 10% of the fastest is taken.
The whole-game test starts by itself only if a look is at least twice as fast.

## 2026-12-24 — Planned: does scoring a find on several frames hold up on unseen games?

This replaces a smaller plan of the same day (two practice games, five finds, three models), of which nothing was run.

**Question.** On the field the ball is among the hare's finds in 328 of 349 marks and first in 267. One picture may
not tell a ball from a shoe. Does scoring each find on the frames around it do better, on games the model never saw?

**Method.** `tubes.py` (`run_tubes.ps1`), v8 seed 1, no training. The four games and 476 marks of the entry "Hare over the
whole field on unseen games", with its margin, tolerance (30 px), sampling and saved finds. In each marked frame the 12
best finds on the field are followed four frames each way with the hare itself, one crop a frame. Two scores:

1. **Score average (this one decides):** the mean of the hare's score at the followed place on the 8 other frames. A
   frame without a peak counts 0.
2. **Averaged input (second):** the hare's usual input (three crops and their differences) is cut around the followed
   place in each of the 8 frames, the 8 inputs are averaged, and that is scored once.

The marked frame is not scored in either, because the finds were picked by their score on it. Its pixels are still
part of the input two frames before and after it.

**First: does the following work at all?** On six practice games, pairs of neighbouring human marks at most 4 frames
apart, up to 15 near and 15 far a game, seeded. From the first mark the ball is followed to the frame of the second.
It holds if it ends within 30 px of the second mark. *At least 80% must hold near, and at least 80% far;* otherwise the main
run does not start, and the following is repaired and checked again the same way. Reported beside it: the frames without a
peak, and how many pairs would hold if the place were not moved at all. The model trained on these games, so
this shows the following at its best.

**Rule, fixed before the run.** Each score is judged alone against the one-frame score, on the marks whose first find is
the ball. It passes if all hold:

- (a) at least 24 marks more in total, won less lost, and the lower end of the paired bootstrap 95% interval over
  marks is above zero;
- (b) at least three of the four games gain, and none loses more than 2 marks;
- (c) neither the near marks together nor the far marks together get worse.

The extra crops a search needs are reported. If only the second score passes, that is a pass on the second of two tries
and is written that way. In every case the result says there were two tries.

**What it can show.** 127 of the 476 marks lie outside the field and can be right for no score, so the room is 61
marks. The marks have been scored before for several decisions about the hare, so this is not a first look. If
something is adopted because of it, these games count for less as an independent test of the finished tracker.

## 2026-12-24 — Planned: does the keyframe cycle matter, and are the losses at players?

The recording has a full picture every 20 frames and codes only changes in between. Nothing so far relates
the finds to that cycle. And the finder may fail mostly when a player has the ball, which no better finder
would cure. All three questions use saved finds; `run_mark_groups.ps1` answers them in one job.

**1. Is the ball found better near a keyframe?** 1,277 marks of eleven practice games, finds of v8 seed 1 and of
the reference detector. Early is 0 to 3 frames after a keyframe, late is 10 to 19. The two are compared inside
each game, near and far marks apart, because games differ in difficulty and in where their marks sit.
*Rule:* the cycle matters if the hare's best find is the ball more often early by at least 5 points and the 95%
interval, over blocks of 10 s, leaves out zero. Otherwise nothing is planned around keyframes. An effect under
about 8 points may be missed with this many marks. The hare trained on these games.

**2. Does it matter which frame of the cycle is searched?** One look every 20 frames through the shared path
chooser, spare balls left out, on Lakefront 06.10, Cuyahoga and Western, starting 0, 8 and 16 frames after a
keyframe; 4 and 12 are run too, to show how much chance does.
*Rule:* searching on keyframes is better if it is on the right ball more than each of the other four. It is good
enough to replace a look every 8 frames (86.8% right, 9.0% on a wrong object) if it is on the right ball at
most 2 points less and on a wrong object at most 1 point more. Three clips, so a pass asks for another test.

**3. Where are the losses?** The marks of the same clips, split by the ball being inside a player's box, within 30 px
of one, or clear of all; the finds and the path of both finders for each group. No rule: this is a count. If
the path is right in 90% or more of the clear marks, the next work is on who has the ball, not on the finder.
An early model on one game found 76%, 55% and 44% (clear, close, inside).

**4. Could the ball be kept from passing unseen from one player to another?** A shoe of the player who has the ball
does no harm: the camera is in the right place, and `path_score` counts it as right. A shoe of someone else
does. So: a step of the path from a place at one player to a place at another is blocked unless the two are within
30 px of each other, or a find of 0.2 or more lies clear of all players in between. Counted on the same paths,
nothing is changed.
*Rule:* it is worth building into the chooser if, near the camera (y of 1000 or more), it blocks the start of at
least half of the stretches on a wrong object and at most 2% of the steps that end on the right ball. The finds
are 4 frames apart, so a short pass between two looks can be missed, and that shows in the second number.

## 2026-12-24 — Why the films rarely had a ball position: most searches were refused by a timer

**Question.** In a search of the whole field, the ball is the hare's first find in 113 of 155 marks. Why did
the two films with the ball model have a position in only 8% (Western 05.30) and 36% (Chili 07.06) of
their frames? Read from the saved film logs and the code; nothing was run.

| | Western 05.30 | Chili 07.06 |
|---|---|---|
| Frames | 4,220 | 115,500 |
| Frames with a ball position | 332 (8%) | 41,388 (36%) |
| Tracker asked for a search | 372 | 7,428 |
| Refused by the time allowance of Detector B | 308 (83%) | 5,787 (78%) |
| Searched on two tiles near the last place | 55 | 1,430 |
| Searched over the whole field | 9 | 211 |
| Whole-field searches with a find of 0.3 or more | 7 | 189 |
| of which the position within 2 s was near its best find | 2 | 70 |
| Unbroken stretches with a position; median length | 43; 4 frames | 2,093; 4 frames |

1. **Not looking (largest).** The hare never searched the field in a film. It looked at one 256 px crop a
   frame, about 1 in 300 of the field, where the ball was expected. Only Detector B could find a lost
   ball, and the allowance let it look at the whole field about every 25 s.
2. **Not holding.** Half of all stretches last at most 4 frames, 0.2 s. Some are short interruptions of one
   longer one.
3. **Not using a find.** Most good finds did not become the position. Whether those finds were the ball is
   not known, so dropping them may have been right.

Thresholds: a find counts from 0.3 (0.15 inside the gate of a confident track, 0.6 to jump out of it), and a
search is asked for after 20 frames without the ball.

**The 155 marks flatter the finder.** They are frames where a person could see the ball on the field. In the
five-minute Fairport clip below, 22 of 118 judged frames have no visible ball. All near marks are in, and 40
others a game. So 73% is a share of visible balls, not of game time.

## 2026-12-24 — Result: counting finds on a player's head for less does not help; left out

Job 3134aa, code `365cd908`, weight 0.3, every 8 frames, spare balls left out, gaps up to 1 s filled. Three
clips together, 192 s judged. **The rule was not met:** the hare had to be on a wrong object at most 6.0% of
the time and on the right ball at least 85.8%.

| Finds | Heads count for less | On the right ball | On a wrong object |
|---|---|---:|---:|
| Hare | no | 86.8% | 9.0% |
| Hare | yes | 85.5% | 9.6% |
| Detector B | no | 82.1% | 9.9% |
| Detector B | yes | 81.4% | 8.1% |

- Western became a little better (109 marks within 5 degrees instead of 106), Lakefront worse (82 instead of
  89 of 92, with a loss of 3.1 s). So a head is where a wrong path often ends up, but the place alone does not
  tell a wrong find from a ball near a head.
- The weight is not tuned further, as fixed before the run. The candidate search is replayed without it.

## 2026-12-24 — Result: the older path over a whole practice game (Detector B, Fairport 05.28)

`run_game_path.ps1`, code `4d44e4b2`, on finds saved on 2026-12-13, every 8 frames, spare balls not left out.
96 marks of a visible ball lie in the two halves. A practice game, so this is a base to compare with only.

| Gaps filled up to | Play with a position | Marks within 5 degrees | 10 degrees or more off | No position |
|---|---:|---:|---:|---:|
| 0.5 s | 80% | 75/96 | 7 | 14 |
| 1 s | 90% | 77/96 | 9 | 9 |
| 2 s | 99% | 78/96 | 16 | 0 |

- Filling gaps longer than 1 s adds wrong positions and only one right one. 10% of the play lies in waits
  longer than 1 s; the longest is 12 s.
- Time on the ball could be judged for only 21 s, too little to report recovery times.
- Joining only finds the ball could have reached changes nothing at 1 s.
- Every 16 and every 4 frames were left out: the job was stopped after this one, because its scorer was slow
  and held up the queue. The scorer is fixed (`c3ea3a3e`, same numbers), and the script now scores a finished
  path without choosing it again.

## 2026-12-24 — Result: 28 degrees with no black passes; the closer two miss by one mark

Job 3134ad, code `7f279d2c`, same clips, marks and ball paths as before. No look of the three has any black
(now: every look, up to 4.7%). Two clips together, 227 marks:

| Framing | Marked ball in the picture | Players far, Lakefront / Western | Recorded pixels across, median |
|---|---:|---:|---:|
| now | 210 | 75 / 88 px | 1,578 / 1,562 |
| `close28` | 206 | 97 / 110 px | 1,416 / 1,237 |
| `close22` | 205 | 117 / 141 px | 1,403 / 1,123 |
| `tight22` | 205 | 124 / 141 px | 1,034 / 973 |

- **By the rule** (at most 2% fewer marks than now, so at most 4) only `close28` stays in.
- The newly lost marks are few and close together: frames 770 to 790 on Lakefront, and 315, 3155 and 3235 on
  Western.
- `tight22` is the only one that also makes the players near the camera larger (143 and 152 px, 111 and 102
  now), so far and near players differ least in size.

**One more version, fixed before the run.** The Lakefront stills show the play in the upper third with empty
grass below. `close28`, `close22` and `tight22` aim below the ball, and without black that only pushes play up. The marks newly lost on
Lakefront, and one on Western, are high kicks that leave through the top; the other new losses on Western are
a wrong ball position. `middle22` is `tight22` with a far ball at mid-height (as far as the recording
allows) and a near one in the lower half. Same two clips, same rule: at least 206 marks, and no look with more than
0.1% black.

**Result of `middle22`: 205 marks, one too few,** and no black (job 3134af, code `5550ef40`). Its lost marks
are those of `tight22`: the high kicks fly at the very top of the recording, and the rest are a wrong ball
position. Players are as large as with `tight22`. So `close28` has to pass on Cuyahoga.

**Then Cuyahoga, once.** Its 65 marks have not been looked at for framing. If `middle22` passes, it is measured
there beside today's framing and is kept if it loses at most one mark and has no look with more than 0.1% black.
If it does not pass, `close28` is the one that has to pass there. The others are measured for information.
Whether a closer picture is worth a few lost marks is decided by watching. For that, `compare_film.py` puts
today's framing above `middle22` for about a minute. It picks the passages from the human marks: the
first mark only today's framing shows, the farthest play, the nearest play and the fastest change of side. If
the closer one is preferred, that is a choice made by watching; it did not pass the rule. Both are
measured again after the next training round.

**Result on Cuyahoga: `close28` passes.** Job 3134ag, code `56c22204`, 65 marks, run once:

| Framing | Marked ball in the picture | Look with the most black | Players far / near, median | Pan, 95th percentile | Pan reversals a minute |
|---|---:|---:|---:|---:|---:|
| now | 65 | 4.0% | 77 / 128 px | 7.2 deg/s | 5.9 |
| `close28` | 65 | 0 | 97 / 136 px | 7.7 deg/s | 7.2 |
| `tight22` | 65 | 0 | 127 / 189 px | 8.8 deg/s | 8.5 |
| `middle22` | 65 | 0 | 127 / 189 px | 8.8 deg/s | 8.5 |

- By the rules fixed before, `close28` is the closer framing that may be used. `middle22` lost nothing here, but
  it missed on the other two clips, so only a choice by watching can bring it in.
- **An easy clip:** earlier cameras also kept 65 of 65 on it, so it says little about lost marks. All three clips
  are practice games.
- The closer the picture, the faster the camera turns and the more often it turns back.

## 2026-12-24 — Result: searching only around a few candidates loses the ball on Western; not adopted

Job 3134ac, code `9d2377bf`, replayed on the saved finds, spare balls left out, gaps up to 1 s filled. Three
clips together, 192 s judged. **The rule was not met** by either number at 8 frames: the right ball at most
2 points less often, a wrong object at most 1 point more.

| Look every | Search | Right ball | Wrong object | Crops searched | Looks over the whole field |
|---|---|---:|---:|---:|---:|
| 8 frames | whole field | 86.8% | 9.0% | 100% | 100% |
| | 12 candidates | 84.8% | 10.7% | 34% | 0.6% |
| | 5 candidates | 83.1% | 11.8% | 18% | 0.6% |
| 16 frames | whole field | 83.3% | 8.7% | 100% | 100% |
| | 12 candidates | 82.5% | 9.0% | 34% | 1.4% |
| | 5 candidates | 70.2% | 22.3% | 20% | 1.4% |

- Lakefront and Cuyahoga are the same with 5 candidates as with the whole field. All of the loss at 8 frames
  is on Western (80% on the right ball, then 74% and 76%).
- The search almost never went back to the whole field, because wrong finds there score as high as the ball:
  the best candidate stays strong while it is wrong. So the scores cannot say when to look again.
- Not tuned further on these clips. Two ways to save time are left: a look every 16 frames costs half as much
  and is on a wrong object no more often, but on the right ball 3.5 points less; and a pass over the whole
  field at a smaller size, if round 3131/3136 shows that the ball still shows there.

## 2026-12-24 — First closer framings: the ball stays in the picture, but there is still some black

Job 3134ab, code `9d2377bf`, same clips, marks and ball paths (`zoom28`, `zoom22`, as planned below). Heights are
the median in pixels of a 1920 x 1080 picture; far and near are the farthest and nearest third of the looks.

| Clip | Framing | Marked ball in the picture | Looks with black | Most black | Players far | Players near |
|---|---|---:|---:|---:|---:|---:|
| Lakefront | now | 92/92 | 100% | 4.1% | 75 | 111 |
| | 28 degrees | 90/92 | 0% | 0% | 97 | 111 |
| | 22 degrees | 90/92 | 0% | 0% | 117 | 111 |
| Western | now | 118/135 | 100% | 4.7% | 88 | 102 |
| | 28 degrees | 119/135 | 3% | 2.1% | 110 | 109 |
| | 22 degrees | 117/135 | 3% | 2.1% | 141 | 109 |

**The rule was not met:** the ball is in the picture often enough (209 and 207 marks, 210 now), but some looks
on Western have more than 0.1% black. Nearly all are one stretch of 6 s near the end of the field, where the picture is at its
widest, 66 degrees, and does not fit in the recording. Two more have 0.12%, because stabilization moves the
picture after it is planned.

**Next, same rule:** `close28` and `close22` are the same but never wider than 54 degrees, which shows no black
wherever the camera points on these two fields, and keep half a degree away from the edge. A third one,
`tight22`, also shows 32 m of field around the ball in place of 45 m: in the first Lakefront films the lower
zoom limit was often not what held the picture back, and without black the camera only tilted down, onto more
grass. It was added after seeing those films, before any score of it. The camera turns a
little more with the closer framings (Western: 7 and 8 degrees a second at the 95th percentile, 6 now).

## 2026-12-24 — Planned: a closer picture with no black

**Why.** In the first films play far away is a thin band with small players, more than half the picture is
often grass, and there is a black edge along the top. The camera shows at least 36 degrees and may show 4%
outside the recording.

**Test.** `run_clip_framing.ps1` on the Lakefront and Western practice clips: the same ball path with the
present framing and with two others (`FRAMINGS` in `clip_path.py`), which may go down to 28 or 22 degrees,
allow no black, and aim a little below the ball so it sits above the middle. The planner takes them as
optional settings (`select_framer_path`, `tilt_aim`); without them it is unchanged. `clip_view.py` scores
the pictures at the human marks, and each new film is stacked under the present one.

**Rule, fixed before the run.** A framing stays in only if, over the two clips together, the marked ball is
in the picture in at most 2% fewer marks than now, and no look has more than 0.1% black. Which of those
looks best is decided by watching the films. Also reported: players' height far and near, recorded pixels
across the picture (about 1,540 at 36 degrees, 1,195 at 28 and 940 at 22, for a 1,920-pixel picture), and
how fast the camera turns.

**Limits.** Both clips were used in development, and a wrong ball path stays wrong however it is framed. The
camera widens toward the players only where the path has no position, which these paths always have.

## 2026-12-24 — Planned: search only around a few candidates

**Question.** Can most of the whole-field search be left out without losing the ball? It takes 1.1 to 1.3 s a
look on the 4070 machine's processor, 4 to 5 hours for a 90-minute game.

**Before the test.** A rough count on the saved finds: with the ball's place known, it could not be found
near there for more than half a second in only about 4% of the looks. Following one candidate is not enough,
because the search stays on a wrong object without noticing.

**Test.** `watch.py`, replayed on the saved finds by `clip_path.py --watch`: up to 5 candidates, or 12, each
searched within 350 px of where it should be now. The whole field is searched at the start, when no
candidate is left, and when the best has been weak for half a second; nothing runs on a timer. The path is
chosen afterwards as before, with the settings kept after the test below.

**Rule, fixed before the run.** At 8 frames, over the three clips together and against the same settings with
the whole field searched: on the right ball at most 2 points less, on a wrong object at most 1 point more,
and at most 25% of the crops with 5 candidates (40% with 12). The smaller number that passes is kept. Then it
is timed with the search itself (`clip_finds.py --watch`); the replay says nothing about seconds.

**Limits.** The distances and scores in `watch.py` were set after the rough count on these same clips.

## 2026-12-24 — Planned: count finds on a player's head for less

**Question.** Does the path stay off players' heads if a find there counts for less?

**Why this and not a gap.** The first idea was to leave a gap when the finds are weak. The saved paths say
that would not work: in Western the hare's finds score 0.5 to 0.8 on the wrong object and 0.5 to 0.9 on the
ball. The place on the player does separate them. Over the four clips, with spare balls left out, 16 of the
32 marks where the path is 10 degrees or more off lie on a player's head (top 30% of the box), against 18 of
the 278 where it is right. In Western the ball is even the hare's best find in several of the wrong looks.

**Test.** `clip_path.py --head-weight 0.3`: the score of a find in the top 30% of a player's box is
multiplied by 0.3, unless it is also lower down on another player. Nothing is dropped. Everything else as in
the entry below, spare balls left out, both finders, at 8 and 16 frames.

**Rule, fixed before the run.** At 8 frames, over the judged time of the three clips together, the hare's path
is on a wrong object at most 6.0% (now 9.0%), and on the right ball at least 85.8% (now 86.8%). If it does,
the weight stays on for the next steps. The two numbers are not changed afterwards.

**Limits.** Chosen after looking at these clips, like the filter below. The unseen game decides.

## 2026-12-24 — Leaving out balls that lie still beside the field: the hare passes on the practice clips

**Answer.** With the filter planned below, the hare's path meets the rule: it is on the right ball more than
Detector B's and on a wrong object no more. Lakefront 06.10, Cuyahoga and Western together, 192 s:

| Looks | Finder | On the right ball | On a wrong object |
|---|---|---:|---:|
| Every 8 frames | hare, before | 79% | 17% |
| | hare | 86.8% | 9.0% |
| | Detector B, before | 82.0% | 9.4% |
| | Detector B | 82.1% | 9.9% |
| Every 16 frames | hare | 83.3% | 8.7% |
| | Detector B | 70.2% | 10.4% |

Per clip at 8 frames, with the filter:

| Clip | Finder | Marks within 5 degrees | On the right ball | On a wrong object | Worst loss |
|---|---|---:|---:|---:|---:|
| Lakefront 06.10 | hare | 89/92 | 97% | 0% | 0.6 s |
| | Detector B | 90/92 | 97% | 2% | 1.5 s |
| Cuyahoga 03.21 | hare | 60/65 | 96% | 1% | 0.6 s |
| | Detector B | 46/65 | 73% | 12% | 4.3 s |
| Western 05.30 | hare | 106/135 | 80% | 15% | 9.5 s |
| | Detector B | 107/135 | 78% | 13% | 9.6 s |
| Fairport 05.28 | hare | 24/28 | too far apart | | |
| | Detector B | 21/28 | too far apart | | |

- **Correction on the way.** Detector B's first filtered paths for Lakefront and Cuyahoga were made from a
  file that holds another detector's finds. They were set aside and made again from Detector B's own finds
  (code `5586aab9`; the hare's paths are of `66e43383`).
- **Limits.** One run. The hare has trained on all these games, and the filter was written after seeing
  Western. The gain is mostly that one clip. The margin on wrong objects is small: 17.3 s against 19.1 s.
- **Still wrong:** in Western the path follows players' heads for up to 9.5 s while the ball is close to the
  camera.
- **Next.** The unseen game (Lakefront SC Sullivan 06.06) stays unread until the settings are fixed: first
  whether the path can be kept off heads, then searching only around a few candidates.

## 2026-12-24 — Planned: leave out balls that lie still beside the field

**Question.** Does the path stay on the game ball if a ball that lies still at or outside the line is left
out? In Western (entry below) the hare's path went to a second ball lying near the far line for about
20 seconds, while play was elsewhere. Both finders see that ball; the hare scores it higher.

**Test.** `clip_path.py --spare-seconds 10`: a find is left out if finds of 0.2 or more stay within 8 px of
it for 10 s or longer, never more than 2 s apart, and it lies outside the outline or less than 25 px
inside it. A ball at rest further in stays: that is the game ball (DECISIONS 2026-12-24). The same saved
finds, players, clips and framer as the entry below, for both finders, at 8 and 16 frames.

**Rule, fixed before the run.** The one below, with the filter on for both finders: at 8 frames, over the
judged time of the three clips together, the hare's path is on the right ball at most 5 points less than
Detector B's, and on a wrong object no more than Detector B's. The settings are not changed afterwards.

**Limits.** The filter was written after looking at Western, and its numbers were chosen knowing that ball,
so a pass here only allows the test on the unseen game. It looks at finds before and after each moment, as a
film made after the game can. A game ball waiting 10 s or longer at the line is left out too.

## 2026-12-24 — The hare in the shared path chooser: better on two clips, but on a wrong ball too often

**Answer.** It does not pass the rule fixed below. The path is far better than in the hare's films, so how it
followed was a large part of the trouble. But it is on a wrong object more than Detector B's path is.

At 8 frames between looks, same framer and players, code `4fea74f8`:

| Clip | Finder | Marks within 5 degrees | On the right ball | On a wrong object | Worst loss |
|---|---|---:|---:|---:|---:|
| Lakefront 06.10 | hare | 86/92 | 93% | 5% | 2.1 s |
| | Detector B | 90/92 | 97% | 2% | 1.5 s |
| Cuyahoga 03.21 | hare | 60/65 | 96% | 1% | 0.6 s |
| | Detector B | 46/65 | 73% | 12% | 4.3 s |
| Western 05.30 | hare | 89/135 | 68% | 26% | 10.0 s |
| | Detector B | 108/135 | 78% | 12% | 9.6 s |
| Together, 192 s | hare | | 79% | 17% | |
| | Detector B | | 82% | 9% | |

- **The rule:** right 79% against at least 77%, met; wrong 17% against at most 9%, not met.
- **How often to look:** every 4 frames 80% right and 16% wrong, every 16 frames 76% and 17%. The hare loses
  less than Detector B when it looks less often (82% to 63% for Detector B from 8 to 16).
- **Where it goes wrong:** in Western the path sits on a second ball near the far line for about 20 s, and
  later follows players' heads while the real ball is close to the camera and mostly not among the finds.
- **Fairport 05.28:** within 5 degrees in 23 of 28 marks and 10 degrees or more off in 5; Detector B 21 and 3.
- **Speed:** 1.1 to 1.3 s per look on the 4070 machine's processor, 268 to 318 crops each. A look every 8
  frames of a 90-minute game would take 4 to 5 hours for the search alone.
- **Limits:** three short clips, one run, and the hare has trained on all three games.

## 2026-12-24 — Planned: the hare's finds in the shared path chooser

**Question.** Is the hare's film weak because of the hare, or because of how it follows? Detector B with the
shared clip framer had a good ball path (next entry). That framer sees every find of the whole field at each
look and picks the path afterwards. The hare's film follows one small crop and decides as it goes.

**Test.** `clip_finds.py` searches the whole field of four development clips with the kept hare (v8 seed 1),
every 4 frames, and keeps every find. `clip_path.py` puts them through the same framer, with the same
players, at 4, 8 and 16 frames between looks. Detector B's saved finds go through the same code. Clips:
Lakefront 06.10, Cuyahoga 2026.03.21, Western 05.30 and Fairport 05.28. On the processor of the 4070
machine, so the seconds per look are measured too.

**Rule, fixed before the run.** At 8 frames between looks, over the judged time of the first three clips
together, the hare passes if its path is on the right ball at most 5 percentage points less than Detector
B's, and on a wrong object no more than Detector B's. Fairport's marks are too far apart to judge time; its
marks within 5 degrees are reported. If it passes, the shared framer is the only path chooser and the hare
is its finder: no second tracker is kept. Both detectors may have trained on some of these games, so a pass
must be repeated on a game neither has seen.

**The game for that, chosen before any result: Lakefront SC Sullivan 06.06.** It is on the hare's held-out
list, and DECISIONS 2026-12-10 (h) names it as outside Detector B's training. Finder scores on it were read
before, so it is unseen in training but not untouched; it is measured only. It has 183 marks of a visible
ball in play, spread over the game, too far apart to time losses. So the rule there counts marks, at 8 frames
between looks: the hare passes if its path is within 5 degrees of the ball in at least as many marks as
Detector B's less 9 (5%), and 10 degrees or more off in no more marks than Detector B's.

`run_game_test.ps1` does that in one job: both finders over the two halves, their paths, the scores. The
search does not open the marks. It runs once, after the search and framing settings are fixed.

**Two more rules for the same run, fixed before it (2026-12-24).** They are the first two points of the goal.

- **Against the reference detector:** its saved finds go through the same path chooser, and its best single
  find at each marked frame is counted too. The hare passes if its path is within 5 degrees in at least as many
  marks as the better of those two. Closer than 30 px is reported beside it.
- **In the picture:** the ball is in the picture of the hare's film in at least 90% of the marks.

Limits known beforehand: finder scores on this game were read before (the hare's best find lost to the
reference's), and its marks were picked for labelling, not evenly over time. So a pass here allows the
final test on an untouched game; it does not replace it.

## 2026-12-24 — Yes, we had a better ball path: Detector B with the shared framer

**Answer.** The version of 2026-12-15 (Detector B over the whole field, then the shared clip framer) followed
the ball itself on the short clips. The hare's films did not. Their picture was good (532 of 551 marks)
because the camera followed the players.

Scored with `path_score.py`: gaps up to 1 s filled, rough is within 5 degrees, wrong is 10 degrees or more
away. The time columns judge only stretches where marks are at most 1.25 s apart.

| Clip | Path | Marks rough | On the right ball | On a wrong object | Median ended loss |
|---|---|---:|---:|---:|---:|
| Lakefront 06.10 | Detector B, every 8 frames | 90/92 | 97% | 2% | 1.5 s (one loss) |
| | hare film, two runs | 47/92, 39/92 | 51%, 44% | 6%, 2% | 4.4 s, 3.3 s |
| Cuyahoga 03.21 | Detector B, every 8 frames | 46/65 | 73% | 12% | 0.6 s |
| | hare film | 0/65 | 0% | 0% | never back |
| Western 05.30 | Detector B, every 8 frames | 108/135 | 78% | 12% | 1.0 s |
| | hare film, two runs | 13/135, 11/135 | 10%, 9% | 4%, 16% | 5.1 s, 1.7 s (few ended) |
| Fairport 05.28 | Detector B, every 8 frames | 21/28 | marks too far apart | | |

- **How often to look,** three dense clips together: every 8 frames 82% right and 9% wrong, every 16 frames
  63% and 18%. Every 4 frames was no better than 8 on Western (80% and 11%, against 78% and 12%).
- **The hare's full Chili film** (spent test game, measured only): at 62 of 162 marks the path had a position,
  and 42 of those were 10 degrees or more off.
- **Filling longer gaps does not help the hare's films.** Limits of 0.5, 1 and 2 s cover almost the same
  share of the play, because the gaps are long. Throwing out unreachable finds changes little too.
- **Full games in the picture,** scored in December: Fairport 05.30 179/183, Fairport 05.28 92/96. Following
  players only got 65/96 on the second.
- **Check.** `clip_path.py` ran the framer again on the saved finds. It gave the saved paths back, except for
  at most 14 looks per run that moved more than 5 px; the clips' measured speed is used now.
- **Why, not proven yet:** see the planned test above.

## 2026-12-24 — Planned: how good is the filled-in path in the films we have, and with more searching?

The goal changed today (DECISIONS): a smooth path that is roughly right. `path_score.py` measures it. It
fills gaps between sightings up to a limit on a straight line, once with every position the tracker published
and once after throwing out those the ball could not have reached (40 m/s, no other setting). Rough is within
5 degrees of the mark, gross at least 10.

1. **Now, from saved files:** the Western 05.30 clip and the full Chili 07.06 film. Chili is a spent test
   game: it is measured, and no setting is chosen on it.
2. **Job 3132 below, unchanged,** scored on these measures too, old search against new. Its "15 of 95" rule was
   written for the old goal, so it is reported and does not decide alone. Holding is dropped as a next step.

## 2026-12-24 — Planned: let the hare search whenever the tracker asks, and count where each mark is lost

Replaces the plan first written today, which began with choosing and holding.

**Step 1.** Follow the ball through Fairport 05.30 segment `160639` (95 ball marks, 60 on the field), twice
from one commit: as in the films, and with `FieldSearch`, which answers every request with the hare over the
whole field. `run_follow.ps1` does it on the 4070 machine's processor: small tests, both ways on the first
15 s, then the segment, each film with a time limit. It uses the unchanged film runner, so two short films
come with it. `follow_score.py` counts every mark once: right (within 30 px, the tolerance of the field
searches), wrong (at least 10 degrees away), near (in between) or no position, and gives each mark that is
not right one cause; the causes are listed in the tool. It also counts false positions at the frames where a
person saw no ball, since more searches find more shoes too, and the search time per frame.

**Rule, fixed before the run.** The field search stays if marks followed right, less marks followed wrong,
rise by at least 15 of 95. False positions at frames without a visible ball are reported beside it, and time
is reported but not tuned. Whatever the outcome, the largest cause in the second replay is worked on next.

**Step 2, aimed at that cause.** *Holding:* start at each on-field mark and follow ten frames each way; it
passes at 90% still on the ball where a person marked it that close. *Choosing:* follow the five best finds
of a search for ten frames each way, drop those at a spot that came back in at least three other
searches 600 or more frames away, and take the best-scoring one that moves relative to the nearest
player box or lies still on the field; it passes with the ball chosen in at least 125 of the 155 marks
and at most 3 lost that are right today.

**After that:** the same count on whole development clips against the reference detector. No held-out game
before then.

**Source of the choosing idea.** Tracking the look-alikes as well as the target raised a general tracker from
63.1 to 67.1 on a public benchmark (KeepTrack, arXiv 2103.16556). The gain here is a guess until measured.
Closest attempts so far: joining sparse searches (chains 2.5 s apart, which fail) and ignoring finds that
never move (position only).

## 2026-12-24 — Strips find the ball as often as crops; the first version was not faster

Commit `eb90bec3`, the rule of the entry below. Marks with the ball on the field:

| | Fairport 05.30 | Pittsford 06.01 | Both |
|---|---|---|---|
| Crops, first find is the ball | 68/91 | 44/64 | 112/155 |
| Strips, first find is the ball | 72/91 | 41/64 | 113/155 |
| Crops, among the first three | 86/91 | 54/64 | 140/155 |
| Strips, among the first three | 85/91 | 55/64 | 140/155 |
| Crops, seconds a search | 1.31 | 1.41 | |
| Strips, seconds a search | 1.49 | 1.75 | |

**Result: it passes on finding and fails on time.** The model itself takes less time on strips, but turning
the pictures into its input took longer than on small crops: new memory for tens of MB each time.
`build_strip_input` gives the same numbers (within 1e-6) with one table look-up a channel, into memory that
is kept: 14 ms a strip in place of 95. On one made-up picture, in turns, a search took 0.60 s against 1.21 s
for crops with 4 threads. The same rule was to be run again from `6323dbdf`; it was stopped at its start
when work on the laptop ended (DECISIONS). So the speed on real games is not confirmed.

**Also.** The ball is among the first three finds in 90% of the marks and first in 73%, so most of what is
missing is choosing between finds, not seeing the ball.

## 2026-12-24 — Planned: search the whole field in wide strips, and do it when the ball is lost

The hare is all convolutions, so it can read a picture of any size. The present field search cuts 210 to
360 overlapping crops and runs the model on each; 4 to 7 strips cover the same field and margin with about
a third less area. A search with crops took 1.1 to 3.3 s on most games, Detector B over the whole picture
17.9 s.

**Rule for strips, fixed before the run.** On the two practice games (Fairport 05.30, Pittsford 06.01),
same model (v8 seed 1), same marks: strips replace crops if the best find is the ball on at least as many
on-field marks, less 1% of them, and a search takes at most half the time.

**Then the film** (on hold, see the plan at the top). `film_cpu --field-search` asks the hare for the whole field when the follower lost or
doubts the ball, and Detector B only if that finds nothing. It replaces the timed allowance that Detector
B had, as decided on 2026-12-24. It is tried on a development clip first. A held game follows only if the
ball is in the picture on at least as many marks there as in the player-only film of the same clip.

**The clip, chosen before any run.** Fairport 05.30 (a practice game), segment
`RecM09_DST20260530_160639_161139_0_9D288300000000_2E78295D`: five minutes with 95 ball marks (60 on the
field), 73 at most 0.65 s after the one before, so recovery can be measured. Of 5 development games it has
the most such pairs in one segment. Two films from the same commit, one with `--field-search` and one with
`--players-only`, are scored with `film_score --segment` and reviewed with `film_review` for wrong-object
moves and recovery.

## 2026-12-24 — Planned: after the ball goes out, look first where it can come back

Follows the field search film above, as a separate change. **Question.** When the ball has gone out, does
taking the search's finds at the restart places (`restart_places.py`) before others give fewer moves to a
wrong object and a quicker return? **Rule, fixed before the run.** On the same development clip, against
the film with `--field-search` alone: no fewer on-field marks in the picture, no more wrong-object moves,
and a shorter median recovery. A clip with too few exits to tell is extended with a second development
clip before any change is kept.

## 2026-12-24 — Half size and the middle quarter also show more shake: no smaller measurement passes

Commit `eb90bec3`, same five clips of 600 frames and same rule (at most a third of the time, and no more
movement on any clip), with the half-pixel error gone and the laptop otherwise idle. Movement a viewer
would see, against today's method, and how much faster:

| | Fairport 05.30 | Pittsford 06.01 | Lakefront 06.07 | Irondequoit 06.04 | Western 05.30 | Faster |
|---|---|---|---|---|---|---|
| Middle quarter, faded | +0.3% | +1.5% | +0.8% | -1.1% | +2.9% | 6.7 to 8.7x |
| Half size | +0.1% | +3.5% | +1.0% | -4.7% | +5.4% | 4.3 to 4.8x |
| Half size, faded | +0.6% | +4.5% | +0.8% | -2.5% | +8.1% | 3.9 to 4.4x |

**Result: none passes.** All are fast enough and all show more shake on four of the five clips. The middle
quarter comes closest. Today's method took 52 to 56 ms a frame on three clips, and 107 and 124 ms on two.

**Next: the same answer for less work.** Matching two frames needs a transform of each, and today every
frame is transformed twice, once with each neighbour. `1r` keeps it. **Rule, fixed before the run:** on
the same five clips its correction stays within 0.01 px of today's at every frame, and it takes at most
70% of the time on each clip. **Not measured:** the run was stopped when work on the laptop ended
(DECISIONS). The code is in `6323dbdf` with a test that both give the same answer on made-up pictures.

**Open question for when this resumes.** On a made-up picture, today's method (1300 px patches, no fade at
the edges) measured a real 6 px shift as about 0.3 px. A review of another change found that; it is not
checked on real video. If it holds there, today's method is a poor yardstick on shaky clips, and the table
above compares against the wrong thing. Check it on one shaky real clip first.

## 2026-12-24 — A fixed anchor frame does not steady the picture better; half size was measured wrongly

`shake_cost` at `518f7524`, clean tree, five clips, rule from the entry below. Time per frame, movement left
after 20 frames, and movement between neighbouring frames of the corrected picture ("seen"):

| | Fairport 05.30 | Pittsford 06.01 | Lakefront 06.07 | Irondequoit 06.04 | Western 05.30 |
|---|---|---|---|---|---|
| Nothing taken out, seen | 4.47 | 1.29 | 2.71 | 1.03 | 6.42 |
| Present method | 14.9, **3.81** | 6.9, **1.33** | 8.3, **2.20** | 4.4, **0.94** | 14.0, **3.90** |
| Middle sixteenth, faded | 14.8, 3.81 | 6.5, 1.35 | 9.8, 2.30 | 4.3, 0.93 | 15.5, 4.10 |
| Anchor, whole patch, faded | 14.5, 3.81 | 5.4, 1.35 | 8.2, 2.55 | 4.3, 0.98 | 14.5, 4.85 |
| Anchor, middle quarter | 14.5, 3.90 | 5.4, 1.37 | 8.1, 2.29 | 4.4, 1.05 | 14.8, 6.26 |
| Anchor, middle sixteenth | 14.7, 3.96 | 5.4, 1.34 | 8.8, 3.25 | 4.4, 1.01 | 15.1, 6.70 |

**Result: none passes.** An anchor drifts less over 20 frames on some clips, but a viewer sees more shake,
most of all on the windy Western clip. The middle sixteenth without an anchor comes closest: about 19
times faster, and up to 5% more seen shake. On Pittsford every method, the present one too, leaves
slightly more than doing nothing.

**Timings.** Other programs ran during clips 1 to 4, and one read the disk throughout, so only the ratios are
used. The ways take turns on the same frame. The clean times are in the next entry but one.

**Two measurement errors found.** (1) `cv2.phaseCorrelate` reports a shift of half a pixel for a picture
matched with itself when it pads the width to an odd size, as it does for 650 px. The half-size rows of
the entry below and the middle quarter without an anchor (left out above) had exactly that width, so
**half size has not been tested fairly**; "every smaller size fails" holds only for quarter size.
(2) With a window, the same function can fade its input in place, so the next match uses a picture faded
twice. `shake_cost` now trims patches to safe sizes and fades them itself, and a test checks that a still
picture is measured as still. The product's `light` stabilization is half size and has the first error: on
7680-wide video the picture sits up to 3 source px sideways at the start and end. The standard setting
does not.

**Next, same rule.** Half size, half size faded, and the middle quarter, on the same five clips (entry above).

## 2026-12-24 — The player-only film again, scored by committed code: 102/118 with the ball on the field

The score of the July 12 Niagara film (135/162, 2026-12-23) came from a script that was never committed.
`film_score.py` replaces it and gives the same answer on all 162 marks. This is not a new test: the film,
the marks and the result are old, and the game stays spent.

| Marks | In picture | |
|---|---|---|
| All | 135/162 | 83.3% |
| Ball on the field | 102/118 | 86.4% |
| Ball off the field | 33/44 | 75.0% |
| **Counted**, with the off-field ones at their worst | 102/129 | 79.1% |

The first version of this table judged off-field marks by a 2-second return time and counted 102/128.
Mark replaced that rule the same day (DECISIONS): only a ball being put back into play counts, however
long it was out, and a person says which marks those are. Nobody has said so for these 44.

All 27 counted misses are the camera without a ball position, since no ball model ran, so there could be
no wrong-object move. **For the next final test:** ask with each off-field mark whether the ball is being
put back into play, before the film is scored. The film's own field outline differs from the person's by
up to about 150 px near the camera, so "on the field" is read from the person's.

## 2026-12-24 — Shrinking the patches does not hold the picture; an anchor comes next

`shake_cost` at `b081ef21`, clean tree, idle laptop, 600 frames from the middle clip of three games.
Time per frame, and the grey-level movement left in the tree line after 20 frames:

| | Fairport 05.30 | Pittsford 06.01 | Lakefront 06.07 |
|---|---|---|---|
| Nothing taken out | 17.9 | 5.9 | 10.3 |
| Present method | 52 ms, 14.9 | 59 ms, 6.9 | 57 ms, 8.3 |
| Edges faded | 56 ms, 14.8 | 63 ms, 6.7 | 61 ms, 8.4 |
| Half size, faded | 18 ms, 39.7 | 20 ms, 14.7 | 19 ms, 18.7 |
| Quarter size | 10 ms, 23.0 | 12 ms, 10.7 | 11 ms, 12.1 |
| Quarter size, faded | 10 ms, 20.0 | 12 ms, 9.8 | 11 ms, 11.2 |

**Result: none passes the rule below.** Every smaller size leaves more movement on every clip.
(Corrected the same day: the half-size row is wrong, see the entry above.) On
Pittsford the present method also leaves more than doing nothing: it matches each frame with the one
before, so small errors add up. The film takes out only quick changes, so not all of this shows.
The shake itself is small: the correction moves a point by about 1 source px at the median, and by up
to 9 px on Lakefront. An idle laptop needs 52 to 59 ms a frame where the film took 140, because the
film shares the cores with finding players and reading the video.

**Next, rule fixed before the run.** Match each frame with one earlier frame, the anchor, using faded
full-size patches or only their middle quarter or sixteenth. The camera is fixed, so an anchor cannot
drift. On made-up shake it leaves 0.7 where the present method leaves 6.1. The run uses the same three
clips and two new ones (Irondequoit 06.04, Western NY Flash 05.30). A new way replaces the present one if on every
clip it takes at most a third of the time and leaves no more movement, both over 20 frames and between
neighbouring frames of the corrected picture, which is what a viewer sees.

## 2026-12-24 — Where the film's time goes: 84% is measuring camera shake

The player-only film of Niagara (82,320 frames, 13,760 s, 4.91 h/90 min) kept its own step timers:

| Step | Seconds | |
|---|---|---|
| Measuring camera shake, every frame at full size | 11,538 | 140 ms a frame, on the thread that hands out pictures |
| Finding players | 9,912 | beside it on other cores; the film waited 1,499 s for it |
| Planning the camera | 487 | |
| Reading the video | 267 | time on that thread; more cores work ahead of it |
| Writing the film | 30 | waited for |

A separate check on the same laptop, idle, read an 8K clip at 20 to 22 frames a second on the processor
and 33 to 36 with the built-in graphics (`d3d11va`), copied back to memory. So neither reading nor the
models set the film's time. The shake measurement does.

**Planned.** `shake_cost.py` gives the same frames to the present method and to cheaper ones: patches at
half and quarter size, and patch edges faded before matching. On made-up shake that is known, fading
leaves 2.2 grey levels of movement where the present method leaves 6.1, and quarter size fails.
It will be run on real clips from training games. **Rule, fixed before the run:** a cheaper way replaces
the present one if it takes at most a third of the time and leaves no more movement on every clip. If
none does, the film's speed has to come from moving the measurement off that thread.

## 2026-12-24 — Planned: crops shrunk until the ball looks the same size everywhere

**Question.** The expected ball is about 4 px wide at the far line and 20 px near the camera. Does
shrinking the crops where it is large make the hare more accurate, and how much of the search does it
save?

**Method, fixed before training.** The 25 games and checked wrong finds of the last round, built again
with 768 px windows so the ball can sit anywhere in a 512 px crop. Three arms on that same data, seeds
0 to 2, 30 epochs: `plain` (256 px at full size), `sized10` and `sized6` (crops of 256, 384 or 512 px,
whichever brings the ball nearest 10 or 6 px, shrunk to 256). Each model is scored on the two practice
games, field only, on the marks that are on the field.

**Rule.** A sized arm replaces plain if its mean over the seeds is at least as high and it needs fewer
crops, or if it is higher by 3% of the marks. The far marks (y below 1000) may not drop by more than 3%
of their number. With three seeds, a smaller gain than that is not called one. No held-out game is read.

## 2026-12-24 — Searching only the field during play: 267 of 349 against 286

**Question.** A ball off the field matters less, and most things that fool the hare stand off the field.
What happens when finds outside the field outline are ignored?

**Method.** `ignore_still --field-only` at `8e4d0f2e`, clean tree, on the saved finds of v8 seed 1. Only
marks with the ball inside the outline are read. The still rule is off: a ball at rest on the field is
the game ball (DECISIONS). Best find is the ball:

| Marks on the field | Hare | Field only | Reference | Field only |
|---|---|---|---|---|
| Four unseen games, 349 | 190 | 267 (77%) | 279 | 286 (82%) |
| Eleven games it trained on, 956 | 635 | 730 | 669 | 682 |

- The ball is among the hare's finds in 328 of the 349, and in the best three in 303.
- An uncommitted check gave 266 with the still rule added, so the field needs no still rule.

**Limits.** The idea was tried on these four games before it was committed, so they no longer give a
clean test. The other 127 marks there are off the field and have to be followed another way.

## 2026-12-24 — Movement between frames does not narrow the search

**Question.** Can pixels that differ from the frames on both sides pick the few crops worth searching?

**Method.** `motion_gate` at `d1b93058` on the two practice games, 181 marks, frames two apart, three
thresholds. `small` covers ball-sized blobs with crops, `any` covers every blob. A full search is 260
crops on Fairport 05.30 and 310 on Pittsford 06.01.

| Threshold | small: ball covered, median crops | any: ball covered, median crops |
|---|---|---|
| 8 | 154, 161 | 164, 182 |
| 12 | 147, 153 | 169, 174 |
| 20 | 143, 129 | 168, 151 |

**Result: no.** Half or more of the crops stay and 12 to 38 of 181 balls are lost. Picking took 115 to
156 ms on the worker. The blobs were not looked at one by one, so what they are is not known.

**Next.** Search the field in one pass, not in overlapping crops, with each part scaled so that a ball
there has about the same size. The near side is then searched at a lower resolution, and the size a
ball should have is built into the input. Test that against v8's recipe on the same data.

## 2026-12-24 — Joining whole-field finds taken 2.5 s apart does not follow the ball

**Question.** If the hare searches the whole field at a steady rate and its moving finds are joined into
the cheapest route, does the ball stay near the route?

**Method.** `field_path scan` at `7ea3f301` on Fairport 05.30, a practice game this model never saw:
1,375 searches 50 frames apart, `with` seed 1 of the wrong-find round. A mark counts when it is within
1,000 px sideways of the position glided between finds. All 320 human ball marks in the halves. This
is a stand-in for "in the picture", not a film score. The reference detector gets the same treatment.

**Result: joining makes both worse.** Still finds are dropped when ten other searches repeat them:

| Of 320 marks | Hare | Reference |
|---|---|---|
| Best find of each search | 203 | 295 |
| Best find that is not still | 237 (74%) | 302 (94%) |
| Joined route | 187 | 258 |

- There are 37 hare finds a search. In 2.5 s the ball typically moves about 250 px, and a chain of
  slower wrong finds, such as a walking player's boots, is cheaper than the ball. Other limits on what
  counts as still (3, 30, 80) gave the same picture.
- The first version also passed over weak finds that fitted. Fixing that changed the hare's route from
  200 to 187 and the reference's from 219 to 258.
- One search of 260 crops took 1.05 s on the worker's CPU.

**Conclusion.** Do not join sparse searches. Following needs neighbouring frames, and the search should
start from a signal (DECISIONS 2026-12-24). Next: measure whether movement between neighbouring frames
can pick the few crops worth searching without losing the ball.

## 2026-12-24 — Ignoring finds that never move closes most of the gap on unseen games

**Question.** Set in the entry below before this was run: does dropping finds that keep returning to one
place help on the four unseen games, with the setting taken from the training games?

**Method.** `ignore_still` at `a485d3b2`, clean tree, on the saved finds: 8 px, at least three other
marked frames, each 600 or more frames away. The same rule is applied to both detectors. One run.

**Result.** Best find is the ball:

| Marks | v8 seed 1 | with the rule | Reference | with the rule |
|---|---|---|---|---|
| Near the camera, 316 | 168 | 213 | 262 | 264 |
| Others, 160 | 63 | 92 | 75 | 77 |
| All, 476 | 231 | 305 | 337 | 341 |

- 78 marks fixed and 4 broken for v8 seed 1. All four games gain. Still short of the reference.
- The best model of the wrong-find round goes from 191 to 291, so v8 seed 1 stays ahead of it.
- The training games repeat the earlier 769 to 797 of 1,277. The gain is larger on unseen games, where
  the model has not learned the objects standing around the field.

**Limits.** The rule was applied after these games had shown that a still object mattered, so this is
not a clean test. It sees only marked frames, and uses later frames as well as earlier ones, which a
film made after the game can do too. A ball resting on one spot in several distant restarts would be
dropped. It has not been tried inside the film pipeline.

**Next.** The remaining gap is near the camera, 213 against 264. Put the rule in the film's ball search,
and test it on a game that has not been scored.

## 2026-12-24 — Checked wrong finds help on practice games but not on unseen ones

**Question, fixed before any score.** Trained on the same data, does the hare put the game ball first
more often over the whole field when it is also shown its own wrong finds?

**Data.** 25 training games, 13,651 samples: 3,780 from human marks (2,575 marked, 1,205 interpolated),
7,439 labels from a reference model, 1,856 empty field windows and 576 windows on 193 wrong finds.
The wrong finds outranked the ball for v8 seed 1 on five of these games. An AI assistant picked them
by eye out of 542 as plainly not a ball (badges, numbers, heads, hands, flags, boots) and skipped
anything round near a foot. No person has checked them; they carry the label `screened`.

**Method.** `run_round.ps1` at `f4cffd59` on the RTX 4070 laptop; the data was built at `ffcba4d9` with
the same Python code. Seeds 0, 1 and 2, 30 epochs, 256 px crops, with and without the wrong finds.
Each model is scored by `field_score` on Fairport 05.30 (110 marks) and Pittsford 06.01 (71 marks),
which are in neither arm.

**How it is judged.** Marks where the best find is the ball, both games together, averaged over the
three seeds. The wrong finds help only if that average is higher with them and at least two of the
three seeds agree. The reference detector has 128 of 181. The better arm's best seed is then scored
once on the four unseen games of the entry below, where the bar is the reference's 337 of 476.

**Result on the two practice games: the rule passes, narrowly.** Best find is the ball, of 181 marks:

| Seed | With wrong finds | Without | Reference |
|---|---|---|---|
| 0 | 108 | 95 | |
| 1 | 114 | 102 | |
| 2 | 100 | 107 | |
| Mean | 107.3 | 101.3 | 128 |

Two of three seeds agree. The spread between seeds is as large as the gain, so this is weak support.

**Result on the four unseen games: worse, and not met.** `with` seed 1, scored once, the same 476 marks:

| Game | Marks | This model | v8 seed 1 | Reference |
|---|---|---|---|---|
| Pittsford 05.07 | 207 | 57 | 104 | 160 |
| West Seneca 05.31 | 79 | 33 | 23 | 49 |
| Fairport 06.06 | 69 | 38 | 36 | 50 |
| Lakefront Sullivan 06.06 | 121 | 63 | 68 | 78 |
| All | 476 | 191 | 231 | 337 |

It still finds the ball as often (419 against 416). On Pittsford, 133 of its 150 wrong best finds are
within 25 px of one spot, so one thing that does not move accounts for most of the loss. What it is
was not looked at. The two models also differ in training games: v8 had trained on Fairport 05.30 and
Pittsford 06.01, which this round holds out, so the drop is not evidence about the wrong finds alone.
Keep v8 seed 1.

**Next, fixed before it is run.** Ignore finds that keep returning to the same place. On the eleven
games below, dropping a find seen within 8 px in at least three other marked frames, each 600 or more
frames away, moved v8 seed 1 from 769 to 797 of 1,277 (42 fixed, 14 broken) and the reference from 817
to 818. That was the best of 12 settings, from an uncommitted script. Commit the rule with that
setting, then apply it to the unseen games' saved finds for both detectors. Those games have now shown
that a still object matters, so a gain there supports the rule but is not a clean test of it.

**Where v8 seed 1 goes wrong on eleven games** (it trained on all of them, so this is not a fair
comparison with the reference detector):

| Marks | Hare first | Reference first |
|---|---|---|
| Near the camera, 850 | 523 (62%) | 642 (76%) |
| Others, 427 | 246 (58%) | 175 (41%) |
| All, 1,277 | 769 (60%) | 817 (64%) |

It is ahead far from the camera and behind near it, where shirts, boots and heads are ball-sized.

**A failed start.** The first run trained one model and could not export it, because the worker's shared
Python environment has no `onnx`. The script now uses the checkout's locked environment and checks it
before the first long step. That model was discarded and trained again.

## 2026-12-23 — Hare over the whole field on unseen games: behind the reference detector

**Question, fixed before the run.** When the hare searches the whole field, is its best find the game
ball as often as the reference detector's? The 100 px margin, 30 px tolerance and sampling were fixed
before these games were scored; the margin was chosen on Fairport 05.28.

**Method.** `field_score` at `a047d980`, clean tree, v8 seed 1 (ONNX `ac3bf5d1`), laptop CPU. Four games
the model never trained on: Pittsford 05.07, West Seneca 05.31, Lakefront Sullivan 06.06 and Fairport
06.06. Every human mark in the two halves with y >= 1000 (near the camera), plus 40 seeded others a
game. Finds more than 100 px outside the field outline are dropped.

**Result: not met.**

| Marks | Hare first | Hare in top 3 | Hare found | Reference first | in top 3 | found |
|---|---|---|---|---|---|---|
| Near the camera, 316 | 168 (53%) | 241 | 287 | 262 (83%) | 276 | 295 |
| Others, 160 | 63 (39%) | 98 | 129 | 75 (47%) | 100 | 135 |
| All, 476 | 231 (49%) | 339 | 416 | 337 (71%) | 376 | 430 |

- The hare sees the ball about as often (416 against 430) and ranks something else first.
- Its score does not separate right from wrong: at 0.9 or more the best find is right in 163 of 273.
- The errors differ: only the hare was right first in 35 frames, only the reference in 141.
- On Fairport 05.28, a game the model trained on, it was first in 43 of 67 near marks against 59.
- Wrong finds on or near the field there are mostly shoes, shirt numbers, badges, a referee's collar
  and corner flags (104 places looked at; four small objects could not be named and stay out).

**A wrong turn.** An uncommitted script had reported 60 of 67 against 59 on Fairport 05.28. It searched
only y >= 832 for the hare while the reference covered the whole field. Disregard it.

**Limits.** The marks were picked for labelling, not sampled evenly, so these are not rates over a
game, and frames a few apart are not independent. One frame is judged alone; no tracking is used.
Re-ranking the reference's finds with the hare's score gave about 368 of 476, but that mix was tried
on these same frames, so it is a hint and not a result.

**Conclusion.** Rejecting look-alikes is the job, not seeing the ball. Next: score Detector B the same
way, choose a mix of B and the hare on training games only, and train the hare on checked wrong finds
together with real balls. These four games stay for scoring.

## 2026-12-23 — Player-only film of a full held-out game: 135/162, below the bar

**Question, fixed before the run.** Does the player-led camera, with no ball
model, keep the ball in the picture on a game never used for development?
At least 90% within 8 h/90 min would make it the baseline.

**Method.** `ec80eeb1`, clean tree, July 12 Niagara (4,199.9 s, 82,320
frames), laptop CPU, one source decode, person model every 40 frames, fixed
66° lens, commit 80, lookahead 100. Scored on 200 uniform human samples: 162
visible, 23 obscured, 15 not visible.

**Result: failed on coverage, passed on time.**

| | In picture | |
|---|---|---|
| All | 135/162 | 83.3% (95% Wilson interval 76.8–88.3%, treating samples as independent) |
| First half | 67/78 | 85.9% |
| Second half | 68/84 | 81.0% |

Processing took 13,760.5 s, or 4.91 h/90 min, with other work on the host
and low memory near the end. Every frame was encoded, 65,629 audio packets
were unchanged with zero drift, no solver fallback occurred, and all 162
pixel checks passed. There were 241 pan reversals of 3° or more, 3.4 a
minute. The 99th percentile half-second pan speed was 14.8°/s.

**Where it missed.** With the ball in the lower half of the source picture
(y >= 1000, nearer the camera) it missed 18 of 36; above that, 9 of 126.
Eleven misses were within 160 source pixels of the edge and 13 were more
than 400 away. The eight furthest were viewed. In most of them the ball is
large and plainly visible while a few players take a throw-in or a free kick,
or hold the ball, and the camera follows a larger group elsewhere. Two are
stoppages with the ball in someone's hands or at the goalkeeper's feet.

**Limits.** This says nothing about ball tracking or touches, since no ball
model ran. The marks are too sparse to time recovery. The game is spent: do
not tune on it or mine it.

**Conclusion.** Players alone are not enough. Find the same kind of loss,
restarts near the camera with few players around the ball, in other games,
and test there whether finding the ball fixes it.

**Western control for this mode.** The player-only film matched the film with
ball steering: 126/135, all 4,220 camera commands identical, 761.7 s (5.27
h/90 min), 116 BGR conversions, 3,390 audio packets, zero drift.

## 2026-12-23 — Review of doubtful Hare training frames

The labeller judged 52 training frames where v8 seed 1 and the saved mark
disagree, without being told which mark was which. The saved mark was chosen
36 times, neither 3 times, and 12 frames were unclear. The one pick for the
detector was withdrawn on a second look. In four of the 36 the detector had found a
spare ball. So most disagreements are detector mistakes, not label errors.

Rules for the next training set, from this review and an earlier 11-frame sheet:

- Pair each reviewed false find with the real ball in the same frame (32 pairs).
- A frame that is unclear is neither a positive nor a negative. Use a nearby
  clear one. Keep balls that are hard but visible.
- A spare ball is never taught as background: crop it out or ignore it.
- Disputed frames stay out until a person settles them.
- `ds_v8` was built before the corrections of 2026-12-23. Update samples
  Fairport 170 and 532 and BU15 456 before training on it again.

## 2026-12-23 — More consistent searches did not improve Western framing

On `bccd9cda` all 372 live decisions agreed with an independent count
from the native picture timestamps. Nine full and 55 local searches used
535.04 s, compared with 236.48 s on the earlier machine-dependent schedule.
The first full call took 123 s. Total processing was 1,314.44 s for 216.834 s
of footage, or 9.09 h/90 min on this short test. This misses the CPU target.
The same source, field polygon, motion transforms and player inputs produced
the same 126/135 hits, with identical misses and 16 reversals. A player-only
replay also matched every hit. Within 15 source pixels, the tracker improved
from 9 to 11 marks. Gross positions fell from 19 to four but absent positions
rose from 107 to 120. Do not interpret abstention as accurate tracking.

The cross-CPU v8 seed 1 check used 20 cached training examples from 11 games.
At batch size one with ONNX Runtime 1.24.4 on Intel and AMD, all 245,780
outputs matched bit for bit, including 16 accepted peaks. Eight examples
were close to the 0.30 threshold. The private archive
`western-clock-verified-bccd9cda.zip` preserves the checks.

Test an explicit player-only mode. It must match the previously recorded
player-only path without loading ball models. Reuse calibration pixels and
convert only the real person samples to BGR after startup. The original
Hare and B mode remains the control for evaluating future ball improvements.

## 2026-12-23 — Western NY Flash baseline and cross-PC replay

A full rolling render of the 216.834 s development clip at `a339cf29`
kept 126/135 human ball centers in the encoded picture (93.33%). All nine
misses were consecutive, spanning 8.201 s. One obscured mark separates
these misses from the next in-frame observation. Count every miss and
leave exact recovery time unknown. Of 135 visible marks, 107 had no final
track position and 19 had a position at least 10° away. The player-only
replay gave the same hit on every mark, with 16 pan reversals in each arm.
At two flagged wrong positions the path also matched the player-only pan.
This clip shows no coverage benefit from direct ball steering.

The laptop recorded 1,007.48 s plus 0.19 s input staging. The projected
6.97 h/90 min includes four full and 40 local B searches under the former
elapsed-time policy. This is a short baseline with other work on the host.
Video checks covered 4,220 decoded, converted and encoded pictures, all
135 visible centers, 3,390 unchanged audio packets and zero clock drift.
The largest full-resolution blank fraction among the sampled peaks was
about 0.50%. No solver fallback occurred. Preserve the raw film receipt
and the private archive `western-verified-a339cf29.zip`.

On Intel and AMD laptops, replay from identical saved observations matched
all 4,220 original pan, tilt and lens commands exactly. This check uses
the archived code and observations under `check-camera-a339cf29`. It omits
raw inference. Separately, the source-clock policy at `ad20632f` matched
frame by frame on two Intel machines and an AMD laptop for 7,713 recorded
requests. The ordered trace hashes and inputs are in `schedule-ad20632f`.
There were 215 full calls, 1,483 local calls and 6,015 deferrals. The fixed
request lists do not predict a new live tracker trajectory. Run the new
policy on the same raw Western clip before the next full held-out game.

## 2026-12-23 — Remove elapsed runtime from search decisions

At `a339cf29`, a 9 s request after an initial full search could be granted
after a 16 s call but deferred after a 20 s call. The source was identical.
Replace the wall-time debit with `source_time_calls/1`. In a 1,801-request
test, simulated 1 ms and 90 s calls with reversed tile enumeration gave the
same decisions and selected tiles. A continuous-loss test hit the expected
90-minute limits of 194 full and 1,351 local calls. All 49 focused tests
passed. This establishes the scheduling rule under injected delays. It does
not establish model or video identity on another computer.

## 2026-12-23 — Leave space toward the attacking end

Against `52677e2a`, the clean `a339cf29` replay framed 532/551 marks,
up from 520/551. Fourteen marks came into frame and two left it. Pan
reversals of at least two degrees rose from 38 to 49. No solver fell back.
Western NY Flash still had nine consecutive misses spanning 8.20 s. Its
cached replay used only player locations. Test the actual rolling film there.

On the longer Fairport halves, player-only coverage moved from 65/96 to
83/96. Letting archived first-ranked B detections at confidence ≥0.70 enter
the moving-ball check reached 84/96 with 279 reversals versus 275. The
dense searches are a diagnostic of available evidence. Keep loss-driven
recovery and check steering separately before paying for more detections.
The private replay archive `a339cf29-verified-a339cf29.zip` contains the
script, input digests, previous commands and paired outputs.

## 2026-12-23 — Longer replay exposes losses near the ends of the field

At clean revision `52677e2a` the cached pitch bounds retained 520/551 marks
with 38 reversals on the six clips. In the four matched cases, removing the
ball evidence alone retained the same 381/388 marks with 15 reversals. Three
marks gained at least 100 source pixels of margin with steering. The observed
intervals from misses to the next framed mark were 0.50, 2.05 and 4.10 seconds.
Gaps in the human marks prevent timing the other losses.

On both May 28 Fairport halves, player-only guidance covered 49/66 and 16/30.
These 96 points favor near play, 30 overlap a shorter clip, and the long
replay uses segment FPS without stabilization. Treat the 65/96 total as a
stress test. In the archived dense searches, either detector had a candidate
within 15 pixels for 28 of the 31 misses. Detector B ranked a correct candidate
first at confidence ≥0.70 on 24. A high score also favored a wrong object at
global frame 111176. The archived cadence is too expensive for the laptop.

On the six clips all 26 predominantly horizontal misses were toward the
outside of the view. Test a bounded shift toward that end, one third of the
group offset from midfield and at most 11 degrees. Check gains, losses,
reversals and blank edges, with all other parameters held fixed.

## 2026-12-23 — Let moving players guide the camera when identity is weak

The frame can still be useful during a ball-tracking gap. Discount stationary
bystanders, keep a 66-degree lens and allow a coherent moving detection to
pull the view a limited distance. Detector B and backwards recovery continue
to supply new observations. The guide never publishes a ball position.

Replay the fixed player samples at stride 40. Compare the first, more
responsive player-only prototype with the smoother guide. Use direct pitch
measurement for this comparison. The final two people-only cases lack
compatible Hare observations. All results are projected source marks.

| Clip | Responsive | Smoother | Pan reversals of at least 2° |
| --- | ---: | ---: | ---: |
| Lakefront | 91/92 | 91/92 | 6 → 3 |
| West Seneca | 84/87 | 84/87 | 10 → 4 |
| Cuyahoga | 65/65 | 65/65 | 5 → 2 |
| Pittsford | 143/144 | 141/144 | 12 → 6 |
| Western NY Flash, people only | 118/135 | 118/135 | 19 → 13 |
| Fairport, people only | 22/28 | 21/28 | 16 → 10 |

The smoother guide traded three net marks (523 → 520 of 551) for fewer
reversals (68 → 38). The comparison changes smoothing and steering together.
It cannot isolate what the ball detector added. Two games remain under 90%.
The next check uses longer stretches, followed by a full film with a frozen
policy if warranted.

The fixed-lens pitch table passed 620 feasible endpoint checks at 1080p
across the six fields, including repeated edge poses. Maximum sampled blank
was 0.39931% in those checks. At the far sides a feasible pitch may not exist.
The direct planner also showed up to 1.91% blank on the guided West replay.
Check the output film separately.

## 2026-12-23 — Single-decode Hare film on July 6 Chili

Run the complete native panorama with v8 seed 1 on laptop CPU, no event
boundaries or labels during processing. Use the standard stabilization path,
person stride 40, four Detector B threads, commit 80, lookahead 100,
`--hold-exterior` and `--limit-camera-holds`. See
[film runner](../experiments/hare/FILM_CPU.md). A separate July 8 candidate
stopped on a mismatch between stabilization and source frame counts. Exclude
it from performance claims and training pending clock repair.

The July 6 film took 24,277.27 seconds of local processing for 5,775.417
seconds of input, or about 6 hours 18 minutes per 90 minutes on the i7-1270P.
Staging and independent scoring are separate. The stream check found one
decode, 115,500 pictures read and written, 90,249 identical audio packets
and zero measured timestamp drift. Detector B ran 211 full searches and
1,430 local searches. Later backward repairs cannot all be attributed to B.

The encoded film kept the ball in view at **91 of 162** visible human marks
(33/73 and 58/89 by half). The archived reference covered 134/162. Of the
71 misses, 47 had no final position and 24 had a position at least ten
degrees away. These are isolated marks. They do not establish recovery time.
The run passes the CPU limit and fails the viewing target. Retire it as an
acceptance test. Protect the footage from training and test the next
candidate on a separate game.

| Private evidence | SHA-256 |
| --- | --- |
| Source | `8c49c3bdd3cc0babf052d11d6ad05678bb283a65fe67ac5508e02585cda9547a` |
| Render | `71b35e11349defa454fcc482d97e65c17f58f643d8ca87fe02e4ae46b16f7e75` |
| CPU receipt | `23564b849eb9798eaa224d555a9dfac8ac738cfff460d91f00a08ba240c27688` |
| Scored marks | `13b882dea4835440124793750ab5ef844528b8bf20fb67805eda043b608d7b43` |

The historical run preceded these commits. The private reproduction archive
contains all ten runner files verified against the receipt. Formatting of
the committed follower differs from the original bytes. The Python syntax
trees match. Three timestamp filters now pass the two coordinates explicitly.
The native luma opt-in now lives on the motion estimator to preserve
ordinary pipeline fingerprints. The original files remain in the private
archive `historical-evidence-20261223.zip`, SHA-256
`0de411d17177267c1600d70c73e81636cfe439966ab68bb080154b6e6af9941f`.
Wall-time search budgets can vary with load.

## 2026-12-22 — Expire stale camera hints independently of recovery

A retrospective proposal could reinstate a framing hint beyond its original
12-second horizon. Release the hint based on the original departure time.
Leave the rejected position out of the track. Backward searches are unchanged.

The West Seneca replay matched the 1,820 planned commands and released 32
expired update slots. Coverage rose from 74 to 79 of 87 visible marks while
Lakefront stayed at 92/92 and Cuyahoga at 65/65. This is development evidence.
Reducing the zoom rate increased reversals in some sequences, so that separate
change was rejected. Retain the hold limit as an explicit film option.

## 2026-12-22 — Share the native stream across the film pipeline

Replace separate picture passes with one ordered decoder. Reuse the same
frame for calibration, stabilization from luma, person detection, Hare and
rendering. Hold only uncommitted pictures and bounded lookahead. Preserve
audio packets and presentation timestamps. Automated tests exercise the
queue limit, variable frame cadence, early exits and end-of-stream audio.
A short replay cannot establish the laptop processing budget. Require a
complete native film and independent packet checks.

The first full test suite exposed a change to the ordinary stabilization
request fingerprint. Move native luma to an explicit estimator option used
only by the Hare film path. Four standard request tests then passed.

## 2026-12-22 to 23 — Hare crop selection and paired mistakes

Test whether screening uncertain examples reduces confident errors. Select
14,400 of 14,728 existing crops from 27 training games and preserve the
original evaluation split. Train seeds 0, 1 and 2 for 30 epochs on an RTX 4070.
The three runs plus exports and scoring took 68 minutes 4 seconds.
The SHA-256 of the training selection was
`446b5de9928e61ac9e00d0013e99dd33ef96396f130a25411207e5586c3b7447`.

| Seed | Within 15 px of 960, v8 → selected | Confident errors over 50 px | False finds on 483 empty views |
| --- | ---: | ---: | ---: |
| 0 | 852 → 848 | 60 → 51 | 26 → 29 |
| 1 | 834 → 846 | 64 → 56 | 31 → 28 |
| 2 | 847 → 855 | 64 → 43 | 32 → 27 |

The latter columns use confidence ≥0.30. The three seeds reuse the same
examples. On three development clips, equal-weighted projected coverage rose
from 95.75% to 97.55%, concentrated in one game. Pan travel rose by 24%.
One reviewed deflection took 3.36–4.06 seconds to recover, compared with
0.31–1.01 seconds for the previous seed. Both cameras kept play in view.
Two games had training exposure. Keep v8 seed 1 for the next film.
The private comparison file `curated-074/comparison-summary.json` has SHA-256
`55ee7e9a1ba7f6f6d6c0e2f714944c9c1dabdffb067ae7d2805fb7ba737c0ed5`.

In the separate training-only audit, all 24 initial distractor views matched
a same-frame human mark. Given a crop at that mark, v8 seed 1 hit 18 and
the challenger hit 22. Temporal inspection found a likely misplaced foot
label in one shared miss. Defer both views at that instant. Keep the other
shared miss, a jersey number beside a ball held in the hands. Three further
mixed views pair a ball with a shoe, leg or fallen player. Preserve original
row weights, labels and held games. The next selection has 14,388 rows and
26 focused views, 21 empty and five mixed. Its loader and holdout checks
passed. It has not been trained. The selection SHA-256 is
`1626a1c47b44b862a2f5bbe3b97ec256d412c709d600db48926f548174cc7656`.

## 2026-12-22 — Hare recovery alternatives

Use the source presentation clock and compare direct detections, gap repairs
and camera coverage separately. On the earlier three-clip comparison with
three seeds, accurate forward positions rose from 284 to 306 of 708 checks.
The ball was framed at 535 versus 550 checks. The interval on the coverage
difference spanned −1.31 to +5.14 percentage points. Full searches increased
from 636 to 813. This is weak evidence of a viewing improvement.

Keep the motion-guided recovery path available for deeper tests. Retrospective
searches can follow a fresh Detector B seed back through a gap. The separate
expired-heading trial failed to demonstrate a reliable gain and remains an
opt-in comparison. Neither trend establishes full-game quality.

## 2026-12-22 — Timestamp exclusion and recovery ordering

The camera clock can produce persistent high scores. Filter its known rectangle
at detection and when loading cached positions, including the 180-degree layout.
Check the proposed neighborhood first during a requested full search while
retaining full panorama coverage. Synthetic tests check rotation, filtering,
tile order and preservation of the ordinary detector configuration. These
checks establish search behavior only. Visible-ball coverage requires a film.

> **Cross-link, 2026-12-10.** Entries that use flat-homography metres, expected ball sizes or a
> fixed 95 × 60 m field read through geometry that is now superseded. See
> `BALL_GEOMETRY_PHYSICS.md` (facts G1-G12, D1-D8) and DECISIONS 2026-12-10 (g).

---

## EXP-ARC-01: a gravity arc instead of a straight line across a lost flight (2026-12-21)

**Question.** When the ball flies and the detector loses it, the framer fills the gap with a
straight line. Is a gravity arc closer to where the ball really was, without making ground gaps
worse, and what should the camera do with it?

**Method.** The arc is the straight fill plus `g t (T - t) / 2` metres (g = 9.81), from real frame
times; pixels per metre from the flat geometry's expected ball diameter at the chord point, up
from the ground plane's normal of the outline fitted on viewing rays (DECISIONS 2026-12-21 (b)).
Nothing was fitted to the data below. No gate game (Spencerport 05.31, Niagara 07.12, Chili 07.06),
no Cleveland labels and no loopbench set were read.
1. **Confirmed flights.** The 11 eye-confirmed flights of Fairport 05.30 (BALL_GEOMETRY_PHYSICS
   G9), with each row's ball centre from the eye-checked blob fit (rows marked not visible
   dropped). First and last rows kept, the middle hidden, straight against arc.
2. **Held-out label runs.** Every human-set ball row of 17 other non-gate games (Irondequoit
   06.15 left out for its late rows), through `game_sidecars`, in the halves. Runs of rows at most
   0.25 s apart; windows of 0.4-2.0 s; middle hidden. A window whose hidden ball sits above the
   outline's far edge is airborne (BALL_GEOMETRY_PHYSICS A5).
3. **The framer's own gaps.** Fairport 05.30's stored B rows (the windows of EXP-HYB-07's
   development read) through `track_ball` and `ball_series` with `TrackConfig()`. Every bridged
   gap that holds a truth row: 7 over confirmed flights, 17 over human-set rows only. Arc forced,
   and arc only where the gap's candidates support it (the gate's constants were set before this
   read and not changed).
4. **Camera.** `plan_clip` on the stored rows around the 8 confirmed flights the rows cover, with
   the camera on the straight fill and on the arc: ball in view at each confirmed row, tilt travel
   and reversals.

**Result.**
- **Confirmed flights: the arc is closer on 10 of 11** (median error 57.3 to 37.2 px; 7.8 to 3.8
  expected diameters). The one loss is the shortest gap (0.4 s, one hidden row, 2.8 to 5.6 px).

  | Flight | Hidden rows | T (s) | Straight px | Arc px | Straight diam | Arc diam |
  |---|---|---|---|---|---|---|
  | 19440 | 3 | 1.4 | 57.3 | 53.1 | 4.06 | 3.78 |
  | 26840 | 4 | 1.2 | 76.4 | 37.2 | 10.91 | 5.31 |
  | 27272 | 3 | 1.4 | 128.5 | 79.2 | 25.60 | 15.80 |
  | 30508 | 3 | 1.0 | 38.4 | 17.9 | 7.78 | 3.64 |
  | 31080 | 4 | 2.0 | 94.6 | 61.3 | 10.35 | 6.73 |
  | 32500 | 1 | 0.4 | 2.8 | 5.6 | 0.33 | 0.65 |
  | 44644 | 3 | 1.0 | 29.9 | 11.2 | 6.45 | 2.43 |
  | 63240 | 4 | 2.2 | 178.4 | 70.0 | 38.53 | 15.14 |
  | 66144 | 3 | 0.8 | 24.0 | 10.2 | 2.82 | 1.20 |
  | 70968 | 2 | 2.0 | 86.7 | 40.2 | 18.90 | 8.83 |
  | 77832 | 3 | 1.0 | 23.5 | 9.0 | 3.24 | 1.24 |

- **The arc's height is off, mostly too low.** The observed rise over the predicted one ranges
  0.3-2.6 per row: 1.1-2.6 on five far flights (26840, 27272, 30508, 63240, 70968), 0.3-1.1 on
  32500, 44644's last row, 66144 and 77832, and 0.4-0.7 on the two near ones (19440, 31080).
  The expected ball size averages in a ground metre along the line of sight, which distance
  foreshortens, so it is not a vertical scale (this matches G9's low apparent gravity).
  - A scale from a ground segment across the line of sight, on the ray fit: worse (7 of 11) and
    erratic on far balls.
  - Tried after the main read: the largest stretch of a ground metre (largest singular value of
    the ground-to-image Jacobian). Median 37.2 to 20.0 px on the confirmed flights, but closer
    than the straight line on 8 of 11 (worse on both near flights and on 32500), 8 of 12
    held-out runs (median 41.7 px), and on the framer's gaps the same 3 lifts at mean 78.8 px.
    Not adopted; it is the lead for the vertical scale.
- **Held-out airborne runs: closer on 9 of 12** (8 games; median 65.2 to 46.8 px). With straight
  image-up instead of the outline's up, also 9 of 12 but median 52.8.
- **Every other held-out run made worse when forced:** 79 of 94 (median 12.9 to 30.5 px). A
  chord-speed gate does not fix it: headers and steep balls cross the ground slowly (6 of the 11
  confirmed flights under 8 m/s), and at 12 m/s the non-airborne runs are still worse on average.
- **The framer's own gaps, gated by the candidates.** Flights: 3 of 7 lifted, all 3 closer, none
  worse (mean 126.3 to 92.7 px; forced would be 6 closer, 1 worse). Ground: 2 of 17 lifted, 1
  closer (93.5 to 58.9 px) and 1 worse (663 to 679 px, a gap whose track was already on the wrong
  object); forced would be 5 closer, 11 worse. Several of these gaps sit between wrong track rows
  (means of hundreds of pixels), which no fill repairs.
- **Camera.** On the 8 flight windows, 39 of 39 confirmed rows in view with the camera on either
  fill; tilt travel 14.28 against 14.25 degrees; 1 tilt reversal each. The dead zone absorbs the
  arc, so aiming at it buys nothing.

**Conclusion.** The arc replaces the straight line in the ball track where the gap's candidates
support it; the camera stays on the straight fill (DECISIONS 2026-12-21 (b)). Open: the vertical
scale (the arc is too low on most far flights and too high on near ones); the gate lifts under
half the flights, because B often leaves no candidate on a high ball. The aerial look-ahead bridge
in `ball_tracker` is not lifted: its fill goes through a smoother that reads every point as a
ground point.

**Provenance.** Scripts ran outside the repository against `fix/flight-arc` (`flight_arc.py` as at
commit fab51377); hashes are sha256 prefixes. Flights: positions `airborne_pos.json:4c49c6b1`, eye codes `airborne_bias.json:ff47eab9`,
`eval_flights.py:9bb27dd0` -> `flights_eval.json:db3a79ea`. Label runs: `eval_labels.py:0c9e9cc7`
-> `label_windows.json:a8ffb2f9`. Framer gaps: windows `84c85f1e`, B rows `888d100a`,
`ecbf8033`, `c0e5af79`, `eval_framer.py:8aa5724d` -> `framer_gaps.json:4108e5ea`. Camera:
`eval_camera.py:17488237` -> `camera_eval.json:a84d86ee`. Scale variant: `variant.py` over the
same scripts -> `v_flights.json`, `v_labels.json`, `v_framer.json`.

---

## EXP-DEV-14: ball-detect decode on the graphics chip (2026-12-17)

**Question.** Does decoding the source video on the graphics chip (Windows
D3D11 video decoding) make the ball-detect step faster, and can the detector
input stay bit-identical to the CPU decode?

**Setup.** Reolink 7680x2160 HEVC dev clips and a short H.264 test clip,
every 4th frame sampled. i7-1270P with Iris Xe, and an RTX 4070 laptop. Compared:
CPU decode with swscale conversion to BGR (main); chip decode with the
picture converted by OpenCV's NV12 converter; chip decode with the chroma
planes copied into a 4:2:0 picture carrying the stream's colour tags, then
the same swscale conversion as main.

**Results.**

- For intact streams the chip's decoded planes are identical to the CPU
  decode, for HEVC and H.264 (luma and chroma).
- OpenCV's NV12 converter is not bit-identical (largest difference 20, 1.5%
  of pixels off by more than 2) and changed detections (47 missing and 45
  extra over 20 frames), so it is not used.
- The 4:2:0 copy plus swscale is bit-identical to main (largest difference 0)
  and the candidates match on both machines.
- Time per sampled frame: Iris Xe 238 and 274 ms to 205 and 231 ms on two
  runs; RTX 4070 222 ms to 141 ms. CUDA decoding on the 4070 was about
  115 ms but is not shipped here.

**Decision.** Ship the chip decode with the bit-identical conversion, on by
default on Windows (`hardware_decode`). The video stays on the CPU when no chip
can open it, or when it is not 8-bit 4:2:0 at an even size (full-range sources
included). The conversion handles a picture the decoder returns on the CPU. A
chip that fails after that check fails the step. (Since 2026-12-17 it hands the
rest of the video to the CPU instead.)

## EXP-DEV-13: blank-edge checks on threads (2026-12-17)

**Question.** Can the per-frame blank-edge checks in the clip framer
(`experiment_framer.blank_bounds`) run faster without changing their result?

**Setup.** i7-1270P, loaded by another CPU job. 400 frames of a synthetic pan
on the Reolink dev clip's field polygon, main and the threaded version
alternated, two runs each.

**Results.** Each measured frame is independent and the map resizes release
the GIL, so the frames now run on up to 8 threads. Bounds identical to main on
all 400 frames (and to the earlier main run). Whole call 13.3-13.8 s on main,
12.0-12.7 s threaded; about 9.3 s of each is the one-off leveled panorama, so
the blank checks themselves went from about 4.0-4.5 s to 2.7-3.4 s.

**Decision.** Keep: exact output, about a quarter less time in the blank checks
on a loaded laptop (about 8% of the whole call).

## EXP-DEV-12: OpenVINO as an add-on for ball models on Iris Xe (2026-12-17)

**Question.** Does OpenVINO on Intel graphics beat DirectML for detection
without changing results, as an optional add-on?

**Setup.** i7-1270P with Iris Xe (driver 32.0.101.7092), OpenVINO 2026.5.1 and
ONNX Runtime 1.24.4 DirectML. Tolerance fixed on 2026-12-16 before any parity
measurement (EXP-DEV-11), reference today's fp32 batch-1 DirectML run. The
laptop was loaded by another CPU job.

**Results.**

| Model, per tile | DirectML | OpenVINO fp32 | OpenVINO fp16 |
|---|---:|---:|---:|
| Box-query ball model, batch 1 (ms) | 228-237 | 218 (async 2 requests 201-231) | 140-147 |
| Same, batch 4 export (ms per tile) | 237 | - | 99 |
| Person model, 1280 px (ms) | 117-140 | 115 | 64-78 |

- fp32 gives no gain over DirectML.
- The shipped ball model fixes batch 1 inside its graph (OpenVINO cannot
  reshape it), so batch 4 needs a re-exported model release. DirectML and CUDA
  gain nothing from batch 4.
- Raw-output parity: fp16 ball model passed on 35/35 and 32/32 real tiles; the
  person model at fp16 failed on 5/8 real frames (boxes near its 0.30
  threshold), so it would stay on DirectML.
- End to end on the Reolink dev clip (324 frames, every 4th detected, 45 tiles
  each), ball and near models on OpenVINO fp16, person model on DirectML: the
  ball_detect step took 13.7 min against 16.6 min on DirectML (1.21x for the
  whole step). The camera path moved at most 0.10 px and 0.010 deg (limits 2 px
  and 0.05 deg), and the best candidate never moved, so ball-in-frame is
  unchanged. But the candidate rule fails: 36 of 896 candidates scoring at
  least 0.07 have no match. Most are at the 12-candidate cap per frame; about
  five are at the same position with scores 0.02-0.06 apart. Matched candidates
  were within 1.98 px and 0.0196. Two OpenVINO runs gave identical candidates.
  Spot checks on single tiles (first and every 500th call) all passed; the
  differences only show after merging.

**Decision.** Not shipped: the gain is 1.21x per step and fp16 fails the
candidate rule fixed in advance; the rule is not relaxed. The add-on (pinned
download, per-file hashes, per-driver qualification, checked fallback session,
never during a game) stays on branch `perf/openvino-runtime-addon`.

## EXP-DEV-11: DirectML for the primary ball model on Iris Xe, and what tuning gained (2026-12-16)

**Question.** Does DirectML make detection practical on an Intel laptop GPU, and
do precision, batching or graph changes make it faster?

**Setup.** i7-1270P with Iris Xe (driver 32.0.101.7092), ONNX Runtime 1.24.4
DirectML build, the primary ball model on native 2560-wide tiles. The laptop was
fully loaded by another CPU job and a browser on the GPU, so each comparison was
interleaved and medians are compared only within a run. Precision changes were
checked against a tolerance fixed before measuring (every reference candidate
scoring at least 0.07 matched within 2.0 source px, score within 0.02, size within
2.0 px).

**Results (median ms per tile).**

| Variant | ms |
|---|---:|
| fp32, batch 1 (reference) | 391-470 |
| fp16, batch 1 | 391 |
| fp16, batch 4 | 385 |
| fp32, batch 4 | 432 |
| Metacommands off | 534 (fp32), 764 (fp16) |
| Fused GELU | 416 |
| Fused fp16 | 381 |
| fp16 with fp32 global matrix products | 375 |
| Window matrix products unrolled to Gemm | 423 |
| plus fp16 softmax | 455 |
| Graph capture with input binding | 434 (454 plain) |

The CPU spends about 3 ms of a 330 ms tile, so the GPU is the limit, and almost
all of it is the backbone. fp16 passed the tolerance on 35 tiles (max 1.15 px,
score 0.0095) but gained nothing beyond noise; batch-4 parity was not checked.
Gains measured on single operators did not carry to the whole model. Two
sessions running at once on two threads failed with a DirectML error
(80004005). For the supporting models, OpenVINO on the same GPU ran fp16 at
208 ms against DirectML's 417 in the same run.

**Decision.** Ship DirectML with the unmodified fp32 model and no tuning; keep
DirectML runs serial within a process. The remaining speed-up on Intel graphics
is OpenVINO, as an optional add-on.

## EXP-DEV-10: pipelined render on the decoder's planes, i7-1270P with Iris Xe (2026-12-17)

**Question.** How much faster is the Homegrown render when decoding, warping and
encoding overlap and the warp works on the decoder's planes, and does anything a
viewer sees change apart from encoder noise?

**Setup.** Clips: 324 frames of 7680x2160 Reolink HEVC with stabilization, 425
frames of 4096x1800 Dahua H.264, and the 60-frame Reolink stitch excerpt with one
verified correction window. Main against this branch, same process settings. The
laptop was fully loaded by another CPU job throughout, so absolute times are high
and are compared only within a run.

**Results (ms per output frame).**

| Clip | main | branch, CPU decode | branch, D3D11 decode |
|---|---:|---:|---:|
| Reolink, stabilized | 504 | 215 | 256 |
| Dahua | 302 | 187 | 690 |
| Reolink stitch excerpt | 474 | 369 | 374 |

Decode alone (150 frames): Reolink 94-101 ms on eight CPU threads against 62-64 on
D3D11; Dahua 12-15 against 40-45. The copy back from the chip costs more than it
saves once the CPU threads overlap with the warp.

**Parity.** All three clips: same frame count and presentation timestamps, audio
packets byte-identical (256, 134 and 49), and the per-frame viewport log
identical. Rendered losslessly (x264 qp 0), the plane path against the RGB path
scored 33.9 dB luma PSNR on Reolink and 42.8 on Dahua. The difference is the RGB
round trip itself: converting a source frame to RGB and back with the same
library shifts luma by -1.1 levels in mid-tones and -3.7 in highlights and scores
33.8 dB against the original, so the plane path is the one closer to the source.
Stitch correction on planes matched the RGB result within 3 levels in unit tests
(the excerpt's viewport does not reach the seam). At 8 Mbit/s with libx264, each
output against its own lossless render: branch 32.6 dB, main 32.7. The Media
Foundation encoder (High profile, quality setting 100, NV12 input) scored 31.4
at the same bitrate. A vertical old/new comparison video showed the same framing
and detail.

**Decision.** Plane warp and the pipeline are the default; hardware decode and
encode stay optional and off (DECISIONS 2026-12-17).

## EXP-STITCH-05: the offset at a sharp join, from static edges and from people, 2026-12-17

**Question:** can the offset at the 4096x1800 recordings' sharp join be read well enough to
correct it?

- **Static edges:** median still pictures, with wind shake removed, of the 49 such games.
  Continuing edges from both sides to a column gave about 2 px median error at columns with no
  join. The pitch rows have too few lines. Failed.
- **People:** follow a head or small torso patch while it is wholly on each side of the cut. Equal
  spells either side predict where it should reappear. Unlike EXP-STITCH-04's tracker, which read
  60-90% because its windows straddled the cut, this reads cuts added at columns with no join at
  their full size. On NY Rush 2025.05.17, 6 px read as 5.4, 12x8 as 12.1x7.4 and 20x-10 as
  20.2x-10.5. One person is about 4 px out, mostly from the speed changes within a stride.
- **Why it was not used:** zero references at different columns without a join disagree by
  0.6-0.8 px. On Buffalo Empire 2024.06.15, held out, the reading gave -5.1 px across the join.
  Rendering that correction doubled the halfway line, which runs along the join. A sweep from
  -5 to +5 px looked best at about 0. A check that used the same reading to score the result had
  reported an improvement, so a reading can't be validated by itself. Chili 2024.06.20 and
  Spencerport 2025.06.24 had too few people crossing in one segment to say anything.

**Outcome:** sharp joins stay uncorrected (DECISIONS 2026-12-17 (c)). The code is kept on the
branch `feat/stitch-sharp-join-correction`.

## EXP-STITCH-04: can a sharp join be shown to need no correction? 2026-12-16

**Protocol, written before any held-out game was measured.** The limits are frozen at commit 32dd48af.
NY Rush 2025.05.17 was used to choose them, so it does not count.

- **Games:** Chili 2026.07.06 and Spencerport 2026.05.31 (full recordings), then Chili 2024.06.20,
  Spencerport 2025.06.24 and Buffalo Empire 2024.06.15 (one segment each, once their person boxes
  exist).
- **Cuts:** added to real people at columns that have no join, in source pixels, as sharp as the
  camera's. Lengths 0, 1, 2, 2.5, 3, 4, 6, 8, 12, 16, 20, 24, 30 and 40 working px; horizontal,
  vertical and diagonal. Visible means longer than 1.88 working px, the two-output-pixel limit.
- **Uneven joins:** a visible cut for the nearest third of the people and none for the others.
- **Verdicts:** the product's own `assess_alignment`, on random draws of 80 passing people and 40 other
  people as controls. Nobody is in both groups.
- **Reported:** how often a visible cut is called aligned or too small to see, and how often a clean
  join passes.
- **Stop rule:** if any visible cut passes, the "too small to see" outcome leaves this change and every
  sharp join abstains.

**Outcome: stopped, and the measurement was taken out.** A second cold review found visible offsets
that pass before the held-out games were judged. Its cases are synthetic people, run through the real
code at 63404e17 (`video_grouper/inference/stitch_aligned.py`, in this branch's history):

- An offset of any size seen only by the nearest few people (9 of 60, at 20 px) came back "aligned".
  Parallax at a fixed join does exactly this. Medians hide a minority, the pooled checks tolerate 15-30%
  disagreeing, and people whose trackers fail are dropped instead of counted.
- A 4 px offset at the far rows, where people are small and slow, came back "aligned".
- A 2.5 px vertical offset under a wide blend, on plain clothes, came back "aligned".

Most of these passed as "aligned", so that answer went as well as "too small to see". The protocol
above would have missed the first two: its uneven joins only displace the nearest third.

**Held-out result, two of the five games.** Finished after the decision, on 200 people from each of Chili
2026.07.06 and Spencerport 2026.05.31, 40 random draws per cut and game. The draws reuse the same people,
so they are not independent.

| | passed |
|---|---|
| visible cuts, 144 game-and-cut combinations | 0 of 5760 draws |
| no cut | 1 of 80 draws |
| 1 px cuts, too small to see | 0 of 240 draws |

So the check let nothing visible through here, but hardly ever passed a clean join either. It would have
been close to useless even without the holes above. The other three games were not measured.

**Why the jump reads low.** On NY Rush people at columns without a join, with known sharp cuts added:

| added cut (working px) | 0.9 | 1.9 | 2.8 | 3.8 | 5.6 | 7.5, -5.6 | 11.2, -7.5 |
|---|---|---|---|---|---|---|---|
| vertical, as read | 0.63 | 1.36 | 1.96 | 2.59 | 3.71 | collapses | collapses |

Horizontal cuts read back at 0.74 to 0.89. The tracker holds on to the part of a patch that has not
passed yet, and at larger cuts it never crosses.

**Finding a sharp join does work.** The contrast between two neighbouring columns, over twelve frames
and most rows, names source column 2038.5 in 37 of 45 unseen 4096x1800 games and 4 of 4 used for tuning.
The other 8 were not found, and no other column was ever named. It names nothing in 98 halves of those
pictures, which hold one lens each, or in 28 games from the 7680x2160 camera, whose join is blended. On synthetic
frames, a thin pole near the centre over smooth grass can be mistaken for a join.

## EXP-STITCH-03: one pooled stitch map, and what the off-seam matches are, 2026-12-16

**Question:** with every crossing in a recording pooled into one fit, is there one map, and does a
single match away from the seam still deserve a veto?

**Method:** two full 7680x2160 recordings from the same camera model, with their archived person
observations. 48 crossings each, spread over the whole recording, every third held out. Each crossing
brings an off-seam control window of a moving player. Matched crops were inspected by eye.

| | Spencerport 2026.05.31 | Chili Vortex 2026.07.06 |
|---|---|---|
| map (dx, dy), rows | 8.67, -5.87 px, 181-534 | 10.07, -5.49 px, 187-900 |
| fit matches / windows | 105 / 25 | 301 / 28 |
| held-out RMSE (uncorrected) | 1.38 (10.92) px | 1.53 (11.32) px |
| held-out matches / windows | 66 / 11 | 100 / 12 |
| fitted displacement: held-out seam windows | 10/16 | 12/16 |
| fitted displacement: off-seam windows | 0/48 | 1/48 |
| off-seam matches under the old veto | 8 in 4 windows | 18 in 4 windows |

**The off-seam matches are not echoes.** They sit at (19.2, 1.7) px on Spencerport and (9.9, 0.1) px on
Chili, and the crops show ordinary kit and bodies: a badge and a sponsor mark on a chest, a left and a
right boot, a number and a sleeve edge, the two digits of "22" and of "11", hair and an ear. Chili's
share the seam's horizontal offset by coincidence (shirt digits are about 10 px apart) but not its
vertical one.

**Stability:** refitting on the first half of the crossings, the second half, alternate crossings and
thirds accepted a map every time on both recordings: dx 8.3-10.1 px on Spencerport and 9.6-11.4 px on
Chili, dy within 0.6 px. One Chili third chose a row slope (dx 8.1-12.3). The spread follows which rows
a subset covers, not the match phase.

**Budget:** 12 pooled crossings left Spencerport with no held-out matches, so the map the per-half
version had found would have been lost.

**Change from the earlier Spencerport map** (first half only: 9.81, -5.71 px, rows 188-424): 1.1 px less
horizontal shift from about three times the matches, and 110 more rows.

**Looked at:** before and after crops at 8 Spencerport and 12 Chili crossings, warm-up to post-game.
Doubled heads, numbers and legs close into one figure. The exception is a far player whose head is
above the supported rows (y 137-245 against a map that starts at 187), who stays doubled.

## Detector B CUDA graph replay, 2026-12-16

A short test on an RTX 4070 Laptop GPU compared ordinary inference, device-buffer
binding, and CUDA graph replay on twelve native tiles from three Reolink frames.
All three used the same Detector B model, float inputs, and ONNX Runtime 1.24.4.
Across three interleaved rounds, the median tile times were 39.9 ms, 32.7 ms, and
21.0 ms respectively, including input and output transfers. Every box and logit
was identical. The same model on a GTX 1060 produced identical boxes and logits
on twelve Dahua tiles. CUDA node placement was recorded, and median time moved
from 90.6 ms with ordinary inference to 88.0 ms with replay. These measurements
cover the primary model's tile call. Total production throughput also depends
on the rest of the pipeline.

## Candidate chooser, play-zone and optics experiments — integration review, 2026-12-15

`training.cli.candidate_chooser` preserves the Reolink leave-one-game-out candidate-ranking
experiment. On eight games and candidate-present frames, the learned chooser increased mean
top-1 selection from 80.65% to 90.34%. That measures ranking when a detector already observed
the ball. To reproduce the research, run
`uv run --with scikit-learn python -m training.cli.candidate_chooser --help`. Its sequence
scorer can supply explicit row overrides to the training clip framer.

The three-clip play-zone follow-up compared the learned score override with the same angular,
fourth-nearest-player, and restart-cost settings on detector scores. The learned arm scored
232/246 visible marks in frame (94.31%), and the detector-score arm scored 241/246 (97.97%).
The shared Homegrown framer retains the detector-score path. The learned chooser remains an
opt-in experiment. The earlier play-zone trial with a six-player threshold regressed from 26/28
to 24/28 on the older untiled Fairport sample. The shared tracker requires at least 12 in-field
players for the penalty.

EXP-OPTICS-01 reached 237/246 visible marks in frame (96.34%) with a 30 m target view width on
those clips. The current Homegrown reference profile uses its separately tested 45 m view width.
The short-clip and candidate-present results are separate from the full-game release evaluation.

---

## EXP-RAY-05: the runners' cue, per far-band candidate (declared 2026-12-11, before any run)

EXP-RAY-03's one meeting point of every mover's line is not a lead (57 of 59 judged points
false). Mark's idea is narrower: one or more players run toward the ball. Here each candidate is
scored only by the runners heading at it and near it. The least-squares point is not repeated.

**Diagnostic (CPU).** Fairport 05.30 only: EXP-RAY-02's 197 windows and stored seed-0 rows, with the
same ray model (run-7 pose) and EXP-RAY-03's far-band rows: targets whose ray-expected diameter on
the ground is under 14 px, or whose ray misses the ground.

- **Candidates:** each detector's rows at the target frame after fixed-response removal and routing
  (the tracker's input), for control and B. A candidate's place is its ray ground point when that
  lies in the field or its 4 m apron. An off-plane candidate gets no cue.
- **Runners:** person feet on the ray ground, in the field or apron, at the target frame and 5
  updates earlier (about 1 s), each matched to the nearest earlier feet within 5 m. A runner is a
  matched player moving at least 2 m/s.
- **Cue:** a runner points at a candidate when the candidate's place is within 20 m of the runner
  and within 30 degrees of the runner's direction of motion. A candidate's cue is the number of
  runners pointing at it.
- **Measures, per detector, on the far-band rows:**
  - coverage: rows with a candidate whose cue is at least 1;
  - false lead: a covered row whose highest-cue candidate (ties go to the higher score) is outside
    the scorer's match radius of the truth;
  - ranking: rows whose top candidate by cue, then score, is the ball (within the radius), against
    rows whose top-scoring candidate is the ball (the detector's own ranking).

**Rule (fixed before reading).** The cue goes to a replay only if, for both control and B:
1. coverage is at least 50 % of the far-band rows;
2. false leads are at most 50 % of the covered rows;
3. the cue's ranking puts the ball on top on at least 3 more far-band rows than the detector's.

The replay would be the unchanged tracker with each far-band ground candidate's emission lowered by
0.5 per runner pointing at it (at most 3), at every window frame, under EXP-RAY-02's pass rule.
Otherwise it stops here.

**Result (2026-12-11): it fails; stopped, no replay.** Control meets coverage only; B meets none of
the three conditions. On the 126 far-band
rows (EXP-RAY-03's), with a median of 5 runners per row:

| Seed-0 rows | Covered | False leads | Ball on top: cue / detector | Ball has a cue |
|---|---|---|---|---|
| control | 72 (57 %) | 60 of 72 | 40 / 61 | 16 |
| B | 58 (46 %) | 45 of 58 | 47 / 65 | 16 |

- The ball is a candidate on 101 (control) and 113 (B) of these rows, but a runner points at it on
  only 16. Ranking by the cue puts the ball on top less often than the detector's own score does.
- So on these rows, runners pointing at a candidate within 20 m do not pick the ball. It stays a
  standing suggestion; no other form of the cue is tried here.
- Provenance: rule declared at d72e55f7, run with the same code. The script `runners.py` and its
  output (runners.json sha256 fd10de07...) are kept with the run's outputs, not in the repo.
  Inputs: EXP-RAY-02's windows, rows and pose (calibration-run7.json 21964ff3...).

## EXP-RAY-04: which part of the ray slice costs the inside rows (declared 2026-12-11, before any run)

EXP-RAY-02's slice gains where it was aimed (set A +3 to +8 on every detector, B's human rows +9)
but loses 4-12 tracked rows inside the outline. This takes it apart. CPU only; Fairport 05.30, the
same 197 windows, seed-0 rows, pose, sets I and A, and scorer as EXP-RAY-02. Each variant changes
only the tracker's geometry (`b_arm_score score --ray-calibration ... --ray-variant`):

- (a) `ground`: the unchanged `track_ball` with the ray model's ground points for every candidate
  and person's feet, wherever they land. A ray that misses the ground is unusable, as a point with
  no ground place is in the unchanged tracker. No off-plane cuts, no touchline prior.
- (b) `dome`: (a) plus the off-plane cuts and their links (EXP-RAY-02's dome over the field and its
  4 m apron); no touchline prior.
- (c) `slice`: (b) plus the touchline restart prior: EXP-RAY-02 as run. It must reproduce
  EXP-RAY-02's rows.
- (d) `field-cut`: (c) with the review's fix. The 05.30 camera stands at y = -5.6 m, outside the
  apron's wall at y = -4 m, so every off-plane cut started within about 2 m of the camera and two
  balls 8 m up over opposite far corners linked at 2.9 m. Here the off-plane cuts are kept over the
  field rectangle only (no apron), which separates those two at 10.2 m, over the 9 m one-step cap.
  The touchline restart applies only between the goal lines. Cuts still begin at the near
  touchline, so two balls 8 m up and 40 m apart along the far touchline link at about 3.5 m. The
  stored candidate size is the detector's box (B's median 38 px), not the ball's diameter, so it
  is not used to place a ball along its ray.

**Pass rule (fixed before scoring), per variant: EXP-RAY-02's, for both control and B.** The
tracked human rows rise by at least 9 of 163 or set A's tracked rows by at least 8, and at most 2
tracked set-I rows are lost, both against the unchanged tracker. Resized is reported, not ruled.

**Attribution (fixed before scoring).** For control and B, each step's cost is the rise in lost
set-I rows (against the unchanged tracker) from the step before: (a) against the unchanged tracker,
(b) against (a), (c) against (b). The step with the largest rise, summed over control and B, is
named as the part that costs the inside rows; each lost row is also listed with the first variant
that loses it. A pass does not ship anything into the framer: the clip ladder's in-frame score
decides.

**Result (2026-12-11): no variant passes; the inside rows are lost to the ray ground metres
(step a).** `slice` reproduces EXP-RAY-02's rows exactly. Against the unchanged tracker (human
tracked of 163, set A of 78, set I lost / gained of 128):

| Seed-0 rows | (a) ground | (b) dome | (c) slice | (d) field-cut |
|---|---|---|---|---|
| control (117, 24) | -13, -10, 12 / 6 | +0, +4, 9 / 9 | -1, +4, 10 / 9 | +1, +4, 10 / 9 |
| B (116, 25) | -4, -7, 9 / 5 | +10, +4, 4 / 11 | +9, +3, 4 / 11 | +8, +4, 4 / 10 |
| resized (116, 19) | -35, -11, 35 / 4 | +3, +8, 12 / 7 | +3, +8, 12 / 7 | +4, +9, 10 / 7 |

- **Attribution (the declared one).** Lost set-I rows rise by 21 at step (a) (control 0 -> 12,
  B 0 -> 9), fall by a net 8 at step (b) (to 9 and 4) and rise by 1 at step (c) (control 9 -> 10).
  So by the declared rule the ray ground metres are the part that costs the inside rows. The
  dome step is not only a recovery: it wins back 13 rows (control 6, B 7) and newly loses 5
  (3 and 2).
- The set-I rows the slice loses, with the first variant that loses each:
  - control (10): (a) 19452, 26576, 40424, 53524, 56496, 57904; (b) 31120, 33144, 71044;
    (c) 15024. Two are flight rows (19452, 31120).
  - B (4): (a) 19444, 19452; (b) 31120, 44664. All four are flight rows: B's slice loses no human
    row inside the outline.
  - So 8 of these 14 rows are first lost at (a) and 6 at the dome or touchline step.
- (d), the tighter cut and the touchline test along the field's length, keeps the lost set-I
  count at 10 (control) and 4 (B), but changes rows: control loses 71548 in place of 71044, and B
  no longer gains 15116. Resized falls from 12 lost to 10. The tighter bound does not win the
  inside rows back.
- **A likely cause, measured but not tested.** At each truth pixel, a 10 px step along x and
  along y is measured in ground metres on both models (`rowdiff.py`). Over set I's 128 truth
  points, the ray model gives a median 2.1 (x) and 2.2 (y) times the flat model's metres per
  pixel. Over all the rows (a) loses, it gives 2.0 / 2.6 (control, 12 rows) and 2.8 / 4.2 (B, 9).
  On the slice-lost rows that (a) loses first it gives 3.0 / 2.9 (control, 6) and 5.6 / 4.5
  (B, 2). Three of the rows (a) loses (two on control, one on B) have their truth 26-33 m outside
  the field on the ray model, so the pose places some outline rows far off the field. The
  tracker's speed cost (8 m/s times the step, plus 1 m) and its 40 m/s cap were set on flat
  metres, so the same image motion counts 2-4 times the metres on the ray model. Either those
  constants need ray metres, or the pose's scale (uncertified; 05.30's 119 m length) is off.
  Neither is tested here.
- Provenance: rule declared at d72e55f7, run with the same code (`b_arm_score score
  --ray-variant`). Outputs are kept with the run's outputs, not in the repo: score-ground.json
  615133a1..., score-dome.json ae279333..., score-slice.json 3b27c547..., score-field-cut.json
  60fa59b9...; the per-row diffs and the metres-per-pixel measure, `rowdiff.py` and rowdiff.json
  440ecc58.... Inputs: EXP-RAY-02's windows (subset 34f5af85...), seed-0 rows and pose
  (calibration-run7.json 21964ff3...).
  The author re-checked rowdiff.json (sha256 440ecc58..., kept with the run's outputs) against
  every figure cited here: the lost rows and the step that first loses each, the dome step, the
  field-cut swaps, the scale medians and the four score-file hashes. All match.
- Over all of set I, 8 of the 128 truth points land 5.8-43.7 m outside the field on the ray
  model (3 of them among the rows (a) loses).

## EXP-RAY-03: where the players run, as a lead to the far ball (declared 2026-12-11, before any run)

Mark: "You may want to try relying more heavily on other signals on the far edge of the field,
like player movement (generally one or more players runs toward the ball)."

**What exists.**
- The framer's player cues use positions only: the lonely cost from the nearest feet, and the
  crowd centre for framing.
- One development read measured motion: the `converge` cue, the mean cosine between each
  moving player's 1 s motion and the direction to a point. It scored AUC 0.60 on far rows with
  far-band person tiles. The AUC of about 0.7 on far rows came from the position cues
  (nearest player 0.73, nearest five 0.71).
- No convergence point has been built or tested.

**Diagnostic (CPU).** Fairport 05.30 only, on the 197 windows and stored seed-0 rows of EXP-RAY-02.

- **Person boxes:** those rows' boxes, with far-band tiles (`tiles05`), every 4th frame.
- **Geometry:** the ray model (run-7 pose), with feet on the ray ground.
- **Movers:** at the target frame, each player whose feet lie in the field or its 4 m apron is
  matched to the nearest feet 5 updates earlier (about 1 s), within 5 m. A mover is a matched
  player moving at least 1 m/s.
- **Convergence point:** with at least 2 movers, the point that minimises the summed squared
  distance to the movers' motion lines. It counts only when it lies in the field or apron and
  at least half the movers are heading toward it. Otherwise the row has no point.
- **Rows:**
  - far-band rows: targets whose ray-expected diameter on the ground is under 14 px, or whose
    ray misses the ground;
  - lost rows: the 57 targets that none of the three detectors' unchanged tracks hold.
- **Measures, per set:**
  - coverage: rows with a point;
  - hit: a point within 10 m of the true ball's ray ground point;
  - false lead: a point more than 10 m away;
  - better: the point is nearer the truth on the ground than each of the top-scoring candidate
    and the unchanged track's ball (control and B rows);
  - lead-only: rows with no candidate within the scorer's radius whose point is a hit.
  - Rows whose truth has no ray ground point count in coverage but not in hit or false lead.

**Rule (fixed before reading).** The lead goes on to the replay arms only if all three hold:
1. far-band coverage ≥ 50 %;
2. far-band false leads ≤ 50 % of covered rows;
3. on the lost rows with a point, it is nearer the truth than the control track's ball on at
   least half.

The arms would be (a) a prior on far-band candidates and (b) a fallback target where no
candidate exists. They run under EXP-RAY-02's pass rule, and restarts and the keeper's area
count as part of the test. Otherwise it stops here.

**Result (2026-12-11): it does not clear; stopped.**
- Coverage is 67 of 126 far-band rows (53 %), but 57 of the 59 judged points are false leads.
  On all 197 rows the point's median error is 23 m, with a median of 14 movers.
- On the 28 judged lost rows, it is nearer the truth than the control track on 10, under half.
- Where no candidate lies within the scorer's radius, it is a hit on 1 row for control and
  none for B.
- So a least-squares meeting point of every mover's line is not a lead. The movers include
  players holding their shape and runners away from the ball, so "one or more players runs
  toward the ball" is not tested by this point. A cue that picks the runners first is open.
- Provenance: rule declared at d47084c4; run with the tracker code of 738cdd51. The diagnostic
  script `converge.py` is kept with the run's outputs, not in the repo. Inputs: EXP-RAY-02's
  windows, rows and pose.

## EXP-RAY-02: a ray-geometry tracker state slice, replayed on EXP-HYB-07's seed-0 rows (declared 2026-12-11, before any run)

**Hypothesis.** The tracker loses balls above the far edge and in the air because it reads every
candidate as a point on the ground through the flat homography. On the ray camera model, a ball
off the ground plane cannot be linked by ground speed, so it needs its own state.

**Method.** CPU only; no retraining. Fairport 05.30, the 197 windows of EXP-HYB-07's development
read (163 human-set ball rows and 34 eye-confirmed flight rows). Stored seed-0 rows of three
detectors: control, resized and B. `b_arm_score` scores each detector twice on the same windows,
once with the unchanged `track_ball` and once with the slice. Only the tracker's geometry changes.
Candidates, fixed-response removal, routing, person feet, the emission, miss and restart costs,
`TrackConfig()`, `ball_series` and the match radius all stay as they are.

- Camera: the ray model with Fairport 05.30's run-7 `pose_ideal` and the ideal panorama. Its
  metres are in units of the declared 60 m width; the scale is not certified.
- A candidate is **ground** when its ray meets the ground inside the field or within a 4 m
  apron. Otherwise it is **off-plane**.
- Ground to ground: the unchanged Gaussian speed cost and the 40 m/s cap, on ray ground points in
  place of the homography's.
- Any link with an off-plane candidate takes a ballistic angular bound. Each off-plane ray is cut
  to the dome over the field and apron, 0-30 m up. The link's distance is the least 3-D distance
  between the two candidates' cuts (a ground candidate's cut is its ground point). The same cost
  and cap apply to that distance.
- Touchline-restart prior: a restart into a candidate whose ground point lies within 4 m of a
  touchline, either side, costs half the restart cost (3.0 in place of 6.0).
- Rows are split by the image outline (Fairport 05.30's polygon):
  - set I: the 128 rows inside the outline (119 human, 9 flight);
  - set A: the 78 human rows outside the outline (44) plus all 34 flight rows. The analysis
    that proposed this test counted 76 (42 human); the 2 rows are not resolved, so set A is
    taken as computed here.

**Pass rule (fixed before scoring).** Two conditions, and both must hold for the control rows and
for the B rows:

1. The tracked human rows rise by at least 9 of 163, or set A's tracked rows rise by at least 8.
2. At most 2 rows of set I that the unchanged tracker tracks are lost.

Otherwise stop and report. A pass does not ship the slice into the framer. Track hit is a proxy:
the clip ladder's in-frame score decides.

**Result (2026-12-11): it fails; stopped, nothing ships.** The unchanged tracker reproduces the
seed-0 scores (117 / 116 / 116).

| Seed-0 rows | Human tracked (163) | Set A tracked (78) | Set I: lost / gained (128) | Rule |
|---|---|---|---|---|
| control | 117 -> 116 (-1) | 24 -> 28 (+4) | 10 / 9 | fails both conditions |
| resized | 116 -> 119 (+3) | 19 -> 27 (+8) | 12 / 7 | fails condition 2 |
| B | 116 -> 125 (+9) | 25 -> 28 (+3) | 4 / 11 | fails condition 2 |

- The slice gains where it was aimed: set A rises by 3-8 rows on every detector, and B's human
  rows by 9.
- But it trades rows inside the outline on every detector: 4-12 lost against 7-11 gained.
- Which part costs the inside rows was not separated, because the rule says stop: the ray
  ground metres, the dome links, or the cheaper touchline restarts.
- A likely cause, found in review and not tested: the dome link bound barely constrains. The
  05.30 camera stands at y = -5.6 m, outside the dome wall at y = -4 m. So every off-plane cut
  starts within a few metres of the camera, and two balls 8 m up over opposite far corners,
  about 110 m apart, link at 2.9 m (one step allows 9 m).
- Two details the declaration's wording does not spell out:
  - the lonely cost uses person feet on the ray ground, and the horizontal distance from feet
    to the cut;
  - `near_touchline` tests y against the touchlines at any x, so an off-plane candidate behind
    a goal line within 4 m of a touchline also gets the halved restart.
- Code: `training/world_model/ray_track.py`; `b_arm_score score --ray-calibration`. The pose
  comes from run 7 (calibration-run7.json sha256 21964ff3...).
- Rows: the seed-0 rows of EXP-HYB-07 (scoring code 0a0b2205, rows 5b40a50c; models B 0207b0c1,
  control 7241d592, resized 491501b9, person c97bed9c).
- Code: 738cdd51 (rule declared at 68369dc2).

## EXP-RAY-01: place, phase and the far/near split re-tagged on the ray model (declared 2026-12-11, before any run)

**Question.** Do the flat-homography tags behind L2, L3 and D2 (BALL_GEOMETRY_PHYSICS) and
EXP-HYB-07's far/near split put rows in the same cells as the ray camera model?

**Method.**
- Rows: the 298 step-1 error-attribution rows of Fairport 05.28 and 05.30 (±20 s windows; the
  source of L1-L3) and their proxy phase tags.
- Ray model: each game's run-7 `pose_ideal` with the ideal panorama, in metres of the declared
  60 m width (scale not certified).
- Each row gets four cells, once flat and once on the ray:
  - **place:** inside the field; within 4 m outside a line; 4-10 m outside; more than 10 m outside
    or the ray misses the ground;
  - **band:** near, middle or far third of the width, or outside;
  - **far/near:** expected ball diameter under or at least 14 px (ray: a ball resting on the
    ground at the ray's ground point);
  - **phase:** the proxy phase rules unchanged (flying, keeper, out of play, possession,
    rolling), fed ray ground points, ray expected sizes and ray ground feet.
- A row changes cell when any of its four cells differ. Each dimension's share is reported too.

**Rule (fixed before scoring).** If at least 20 % of the 298 rows change cell (60 or more), the
same change replaces L2, L3, D2 and EXP-HYB-07's far/near split with their ray versions.
Otherwise the flat figures stay, with the measured shares noted beside them.

**Result (2026-12-11): 243 of 298 rows (81.5 %) change cell, so the ray versions replace L2, L3
and D2 (BALL_GEOMETRY_PHYSICS) and EXP-HYB-07's far/near split.**

| Dimension | Rows changing cell | Largest moves |
|---|---|---|
| place | 131 (44 %) | within 4 m out -> inside 40; inside -> more than 10 m out or no ground 21; 4-10 m out -> inside 20 |
| band | 127 (43 %) | outside -> near third 33; far third -> outside 25; outside -> far third 18 |
| far/near | 107 (36 %) | far -> near 76; near -> far 21; far -> no ground point 10 |
| phase | 153 (51 %) | out of play -> flying 46; rolling -> flying 27; out of play -> rolling 21 |

- On the ray, misses are 58 % in the far third and 5 % in the near third. Outside the field or
  without a ground point, they are 69 %.
- EXP-HYB-07's far/near split on the ray holds 91 far and 69 near human rows, against 127 and
  36 flat. Tracked far / near: B 56 / 60, control 60 / 57, resized 55 / 61.
- Caveats:
  - The poses are run 7's, in metres of a declared 60 m width, and 05.30's length (119 m) is
    not certified. Places along the length near the goal lines are the least sure.
  - The phase rules are proxies, unchanged and not checked by eye.
- D2's ray version (BALL_GEOMETRY_PHYSICS): the 1,320 measured labels among all 3,001 records
  (train and validation) of EXP-HYB-07's measure (code 48e7d235, the same file as D2's 2,213
  arm labels, which leave out 05.28 and 05.30), kept to the three games with a run-7 Reolink pose (05.28, 05.30, WNY 05.30;
  140 labels). Each label's source position (tile origin plus box centre) is placed by the ray
  model, and its measured diameter is compared to the synthesized one and to the ray-expected
  one for a ball on the ground. The Dahua games' poses were not used.
- Provenance: rule declared at 68369dc2, run with the code of 738cdd51; `raytag.py` with
  phase.py's rules (diagnostic scripts kept with the run's outputs, not in the repo); inputs the ±20 s step-1
  attribution rows and their flat tags (rows-tagged.json 53be258c...) and calibration-run7.json
  (21964ff3...).

## EXP-HYB-07: detector B retrained on ball boxes measured from the image (declared 2026-12-10)

**Question.** B's training boxes are synthesized around ball centres (human-set centres, and
positions from a reference model that a person reviewed): a square of side
max(8 px, 1.2 x the flat-homography expected diameter). How far are they from the ball's real
size in the image? And does B trained on measured sizes find and keep the ball better than B
trained on the synthesized ones, with everything else held the same? DECISIONS 2026-12-10 "Ball box sizes are synthesized, they are wrong, and they will be measured from the image"
covers the box-size question.

**Step 1: measure** (`training/cli/ball_box_measure.py measure`, CPU, 14 s).
- Input: each label of B's tile set (560 px native tiles, B's run `B_conv`).
- Method: fit the ball around the label centre in its tile, from the image alone (never from a
  detector's box).
  - Lab contrast to the local background at three thresholds. The camera's sharpening halo is
    left out and the ball's dark patches are filled.
  - The radius where the ball's lightness falls fastest outward.
  - The median of these estimates is the diameter.
- A label is unmeasured when:
  - the estimates spread by more than 1.8x;
  - the blob reaches the window's edge (merged with a player or a line);
  - fewer than three estimates exist;
  - the result is outside 3 to 60 px or outside 0.4x to 4x the synthesized diameter;
  - the result is above 2.5x a synthesized diameter of at least 10 px and the blob is not clean.
- Each label also gets a place from its game's field outline: inside it, above its far edge, or
  elsewhere outside.
- Tests: synthetic discs, a halo, patches, a dark ball on sky, a ball merged with a player, no
  ball, and an irregular dark object.
- By eye, on two contact sheets, about 40 of 48 measured balls were fitted right. The misses lock
  onto a dark object that is not a ball; the cap was added for those.

**Result, step 1** (code 48e7d235, measure.json sha256 76c9efb4..., the 2,213 train labels the
arms use):

| Synthesized diameter | Labels | Measured | Measured / synthesized, quartiles |
|---|---|---|---|
| 6.7 px or less (8 px floor box) | 823 | 393 (48%) | 0.83 / 1.03 / 1.54 |
| 6.7-10 px | 469 | 222 (47%) | 0.81 / 1.17 / 1.76 |
| 10-14 px | 341 | 155 (45%) | 0.76 / 1.19 / 1.96 |
| 14 px or more | 580 | 253 (44%) | 0.68 / 1.03 / 1.59 |
| all | 2,213 | 1,023 (46%) | 0.79 / 1.07 / 1.66 |

- Unmeasured: 1,190 labels. Reasons: spread 550, touches the window 342, fewer than three
  estimates 221, out of bounds 56, capped 21.
- **The error is a per-label scatter, not a scale factor.** 31% of measured balls are more than
  1.5x their synthesized size, and 21% are under 0.75x. Some balls of 25-46 px have synthesized
  diameters of 9-17 px (balls close to the camera).
- **The error depends on place.** Medians (quartiles):
  - inside the outline: 1.27 (0.89-1.81), 711 measured;
  - above the far edge: 0.84 (0.67-1.06), 272 measured;
  - elsewhere outside: 0.80, 40 measured.
  The flat geometry under-sizes balls on the pitch and over-sizes those seen above the far edge.
- **The error depends on the game.** On Cleveland 05.09, B's validation split (not used here), the
  median is 0.86 (0.60-1.14).

**Step 2: arms** (`ball_box_measure arms`; `training/cli/train_b_arm.py`).
- Data. Both arms use B's train tiles minus four games:
  - Fairport 05.30 (the development game) and Fairport 05.28;
  - Pittsford 06.01 (validation);
  - Hilton 06.08 (frozen).
  That leaves 4,426 tiles holding 2,213 balls from 12 games: Chili Vortex 05.27 (583 balls),
  Lakefront 06.07 (560), Pittsford 05.07 (533), BU15 06.07 (192), Cuyahoga 03.21 (76), Upper 90
  05.10 (75), Western NY Flash 05.30 (72), Lakefront 06.10 (60), Irondequoit 06.04 (36), Chili
  2024 (12), NY Rush 2024 (8), RNYFC 2024 (6).
- Kept as in B, and disclosed: Irondequoit 06.04 and Lakefront 06.07 and 06.10 share a venue with
  the holdout (the venue check in `BALL_IN_FRAME_DESIGN.md`), and Western NY Flash 05.30 was
  recorded four hours before the development game, so the same park cannot be ruled out. Both
  arms keep them, so the comparison between arms is not affected, but any reading against the
  holdout later must remember that both arms (and B) saw that venue.
  Chili Vortex 05.27, the largest kept game, has no venue check against the Chili Vortex gate game
  yet; the same applies to any later gate reading.
- `control`: B's boxes unchanged (train annotations sha256 d32674d9...).
- `resized`: side max(8, 1.2 x d) on the same centres (train annotations sha256 5beef775...).
  - d is the measured diameter: 1,023 balls.
  - Otherwise d is the synthesized diameter times the median measured ratio of the ball's place
    and size band, where that cell has at least 30 measured labels: 1,152 balls.
  - Otherwise d uses the size band's median: 38 balls.
- `valid` and `test` are the same 200 train tiles in both arms (seed 0). They are used for logging
  only.
- Recipe: B's own `training_config.json` (`B_conv`, sha256 e9c211e8...), every setting as there,
  except:
  - 19 epochs and no early stopping. B's best EMA came at its 19th epoch. B's recipe sets no
    `lr_drop`, so rfdetr's managed step schedule keeps the learning rate until epoch 100, and
    warmup is 0; the trainer stops unless the recipe still holds this. Nothing is chosen on a
    validation game;
  - the end-of-run EMA weights (`last_ema.pth`) are the result;
  - seed 0 for both arms;
  - the pretrain file pinned by sha256 (d81979a9...).
- Resume: the GPU queue can stop a job. The arm then resumes from its `last.ckpt` (optimizer,
  schedule, EMA and epoch restored). The random streams are not restored: rfdetr seeds again at
  each start, so a resumed arm's later epochs draw as from a fresh start. Each start is recorded
  in the run's provenance file.
- Machine: FORTNITE-OP's RTX 3060 Ti, arms one after the other.
  - Autocast is fp16, B's own training dtype: B's "auto" resolved to fp16 on its GTX 1060. On
    Ampere, "auto" would pick bf16. TF32 matmuls stay on (rfdetr's default).
  - A precision check runs before each arm, on the pretrained model's outputs for 16 tiles: fp16
    with TF32 against fp32 with TF32 off, forward only.
  - Amended 2026-12-11, before any arm trained. The first form compared query by query. RF-DETR
    picks its decoder queries by top-k over encoder proposals, so query i is not the same object in
    two runs, and that form failed on TF32 alone (score 0.34, box 439 px).
  - Each fp32 detection scoring at least 0.3 is now paired with the other run's detection of
    highest IoU. The arm stops unless every pair agrees within 0.03 in score and 2 px in box.
  - Measured on the 3060 Ti, 174 detections, maximum score and box difference:

    | Run against fp32 | Score | Box |
    |---|---|---|
    | TF32 alone | 0.007 | 0.3 px |
    | fp16 | 0.022 | 1.4 px |
    | bf16 | 0.073 | 10.1 px |

    The tolerances were set after this measurement.
- Weights are exported to fp32 ONNX for scoring, after checking that the exporter's model holds
  exactly the stored EMA tensors, and checked against PyTorch fp32.
  - Amended 2026-12-11, before any arm trained: the ONNX check against PyTorch fp32 is order-free,
    for the same top-k reason. On the GPU smoke, a near-tie swapped two queries scoring under 0.02,
    which moved 24 slots by up to 251 px.
  - On 4 tiles, detections scoring at least 0.05 in either output are paired by IoU. All 300 query
    scores per tile are also compared after sorting. Tolerances are unchanged: 0.001 in score and
    0.1 px in box.
  - Measured on the smoke weights: paired detections within 1e-4 in score and 0.002 px in box,
    sorted scores within 3e-4.

**Step 3: score** (development only; no gate, holdout, frozen or validation game is read).
- Rows: Fairport 05.30's human-set visible ball rows outside the step-1 clip window (global
  7416-13356): 169 rows on 163 frames. Six frames hold rows from two label sets; the sidecar's last
  human row counts, so 163 are scored. Plus the 34 in-air rows of the 7 flights confirmed by eye on
  the same game.
- Windows: every 4th frame within 2 s of each row (2,989 frames, `training/cli/b_arm_score.py`).
  Each detector's rows come from `b_person_rows --frames --person-tiles` (the label-frame rows
  change) on that frame list, with the same person model; the scorer stops unless every detector
  shares the game file, outline and person boxes, and scores only the declared development games
  (Fairport 05.30 and 05.28).
- The framer's fixed-response step only marks spots seen for over 60 s, so on these windows it
  removes nothing: false rows and the track include fixed responses the framer would drop on a
  whole half, the same way for every detector.
- Detectors: `control`, `resized`, and B itself as a reference. B trained on 183 of this game's
  labels; the arms trained on none. The 127 scored rows within 2 frames of a frame B trained on
  are reported as their own subset.
- Per detector:
  - B-has-it: a row within max(40 px, 3 x expected diameter);
  - track hit: the unchanged track (`clip_framer` defaults) run on each window;
  - both, also split far (expected diameter under 14 px) and near;
  - the flights' rows;
  - false rows: rows scoring 0.2 or more that are not within the match radius on a labelled
    frame, and the share of labelled frames whose best row is not the ball.
- Reading. Each arm is one run with one seed, and seed-to-seed spread for this recipe is not
  measured. A difference is read as real only when `resized` beats `control` by at least 9 of
  the 163 scored rows (5.5%) in track hit, with neither far nor the flights going the other way.
  Anything smaller is reported as no difference shown.
- Seed reruns (declared 2026-12-11, before any arm's scoring rows were read):
  - Both arms are trained again with seed 1: same recipe, data and code (`--seed 1`, run code
    b3472475 or later), nothing else changed. They are scored on the same rows as `control-seed1`
    and `resized-seed1`.
  - They only estimate the seed-to-seed spread. The reading rule above is unchanged and is
    applied to the seed-0 arms only.
  - The spread is reported only. If either arm's seed-0 and seed-1 track hits differ by more than
    the 9-row margin, the result is reported as within the noise.

**Result, seed 0 (2026-12-11): no difference shown.** Under the declared rule, `resized` does not beat
`control`: track hit is 116 against 117 of the 163 scored rows. That is one row fewer, where the
rule needs at least 9 more.
- Paired by row, `resized` keeps the ball on 9 rows that `control` loses and loses it on 10 that
  `control` keeps.
- Far (on the flat split) and the flights do not change materially: far is 85 against 86 and the flights 9 against
  10, each one row lower for `resized`. On the flights that is 0 rows gained and 1 lost.

| Scored rows, seed 0 | B (reference) | `control` | `resized` |
|---|---|---|---|
| Track hit, all (163) | 116 | 117 | 116 |
| Track hit, far / near on the ray model (91 / 69; 3 rows have no ground point) | 56 / 60 | 60 / 57 | 55 / 61 |
| Track hit, far / near on the flat homography (127 / 36; superseded, EXP-RAY-01) | 83 / 33 | 86 / 31 | 85 / 31 |
| Track hit, flights (34 extra rows) | 10 | 10 | 9 |
| B-has-it, all | 150 | 141 | 140 |
| Best row is the ball, all | 114 | 105 | 114 |
| Mean false rows (score >= 0.2, outside the radius) | 1.56 | 1.73 | 1.99 |
| Track hit, rows within 2 frames of a frame B trained on (127) | 89 | 92 | 88 |
| Track hit, the other rows (36) | 27 | 25 | 28 |

- Read only as description; the rule decides on track hit alone:
  - with `resized`, the best-scoring row is the ball 9 more times (114 against 105);
  - it also gives more false rows (1.99 against 1.73 a frame).
- B trained on frames near 127 of the scored rows and the arms did not. On the 36 rows away from
  those frames, B scores 27, `control` 25 and `resized` 28.
- The far split and the near-trained subset both happen to hold 127 rows. They are different
  sets that share 117 rows.
- No validation numbers are compared across the arms, because their validation boxes differ.
- The seed-1 reruns are still running. Their spread will be reported beside this result as
  declared above.
- Provenance:
  - scoring code 0a0b2205 (clean); rows code 5b40a50c (export, jared-laptop); arms trained on
    b3472475 (FORTNITE-OP, RTX 3060 Ti, fp16);
  - models: B.onnx 0207b0c1..., `control` arm.onnx 7241d592... (end EMA, epoch 19), `resized`
    arm.onnx 491501b9... (end EMA, epoch 19), person c97bed9c...;
  - game heat__2026.05.30_vs_Fairport_away, game.json cd0a7148..., labels a459697b..., flights
    86b625fb..., windows.json 84c85f1e... (197 targets, 2,989 frames, stride 4, k 10, exclude
    7416-13356), subset 34f5af85..., `TrackConfig()` defaults;
  - score.json cbdb0231...;
  - row-chunk sha256s are in the results index beside the work
    (`b-box-resize-20261210/results-index.jsonl`).

---

## EXP-HYB-03: detector B on 2x-upscaled far-band tiles (declared 2026-12-10, before any run): failed the false-row gate, dropped

**Question.** In clip 1 (Fairport 05.30, global 8616-12156, development data) the second ball loss
(1:42-1:53) is the track taking B rows on spectators by the right goal line (scores 0.2-0.64)
while B scores the real far ball 0.1-0.3; the tuned track does not fix it. Does running B a second
time on 2x-upscaled tiles over the far band lift the real far ball enough that the unchanged
framer keeps it? Test time only: same model (B, sha256 0207b0c1...), no training.

**Arms.** `native`: B's own 45 tiles of 560 source px for this game's outline. `far2x`: the native
rows plus B on 66 tiles of 280 source px (each resized to the model input, so the ball is twice as
large) covering every point where the field geometry expects a ball under 8 px across, plus the
strip above the far touchline; the far tiles' rows and then the two arms' rows are merged by B's
own greedy merge (12 px, best 20). Both arms run in one process on the same decoded frame
(`training/cli/far_upscale_rows.py`).

**Data (development only).** Fairport 05.30, raw segments pinned by digest:
- every detected frame of global 8416-12352 (step 4: clip 1 and its track margin, 985 frames);
- every frame that holds a human-set visible ball row (190 rows on 183 frames, both halves;
  `ball_labels.jsonl` sha256 a459697b...). One row per frame is scored, the first in the file:
  183 rows, of which 74 expect a ball under 8 px across.
- Mark's loss-window set for clip 1 (every 20th frame of 9240-9660 and 10620-10860; 27 visible
  ball rows, human-set, sha256 0636a585...), all inside the window, scored the same way and
  reported separately.
- Not used: Fairport 05.28 (step 2 and fresh clip 1), Irondequoit 06.15 (held out).

**Measures (fixed now; `training/cli/far_upscale_measure.py`).**
1. Far recall on the 183 rows: the 74 rows expecting a ball under 8 px (also reported: the rows
   under 14 px, and the loss-window set). A hit is a row scoring at least 0.3 within
   max(12 px, 3 x the expected diameter) of the label; also at 0.5, and the median of the best
   score within that radius (0 when none).
2. False rows: rows scoring at least 0.3 in the far band and outside that radius of the frame's
   label, mean per labelled frame.
3. Framing: clip 1 re-planned with each arm's rows spliced into the stored first half (near rows,
   person rows, framer code and the tuned track settings, `config-tuned.json`, unchanged), hybrid
   arm. Scored on clip 1's 13 pinned rows (in frame, by the step's scorer), the dense losses
   (seconds lost, longest loss, on the human-set rows plus the loss-window set) and the spectator
   count: the track's ball positions (`track.json`) on frames 10621-10837 (1:42-1:53) inside
   source x 6950-7400, y 900-1150.
4. Cost: B seconds per frame for each arm on the RTX 4070 laptop. The far tiles add 66 to the
   45 native ones, so B time rises about 147% (tile count; the run reports the measured rise).

**Decision rule.** far2x goes forward as a candidate for the hybrid only if all hold:
- far hits at 0.3 on the 74 under-8 px rows of the 183-row set rise by at least 3 rows and at
  least 25%;
- false rows per frame rise by at most 1.5x (if native has none, far2x may have at most 0.1 a
  frame);
- framing loses none of the 13 clip-1 rows the native arm keeps in frame, and the spectator
  count is strictly lower than native's.
Otherwise it is reported and dropped. The under-14 px rows, the loss-window set, the 0.5 hits,
the median score and the dense losses are reported only. Adopting it also needs Mark's call on the time cost on the
customer GPU; this experiment only reports the cost. If it goes forward, the track settings are
re-checked on far2x rows. Fairport 05.30 is a training game for B, and these human-set rows were
very likely among its training targets at native tile scale, which favours the native arm; this
is a development reading. The native arm is computed in the same run (not taken from the stored
rows), so arms are compared with each other only.

**Run.** One queued job on the laptop, about 1 to 1.3 hours (1,156 frames at 111 tiles each,
about 3 s a frame, plus staging the segments and two plans). Measures 1, 2 and 4 run in the job; 3's scores
run locally on the published paths.


**Result (2026-12-10): dropped.** far2x fails the false-row gate. Its far hits and clip-1 framing
pass their gates.

| Measure | native | far2x | Gate |
|---|---|---|---|
| Far hits at 0.3, 74 rows under 8 px | 35 | 49 (+14, +40%) | at least +3 and +25%: pass |
| False rows per labelled frame (score 0.3+, far band, outside the radius) | 0.284 | 2.836 (10.0x) | at most 1.5x: **fail** |
| Clip 1 pinned rows in frame (of 13) | 12 | 13 | none of native's lost: pass |
| Spectator count (track frames on the spectators, 10621-10837) | 42 of 54 | 0 of 54 | strictly lower: pass |

Reported only:
- Far hits at 0.5 (under 8 px): 23 and 37. Median best score: 0.29 and 0.49.
- Under 14 px (144 rows): 98 and 112 hits. 14 px and up (39 rows): 37 and 37, the same, since
  far2x keeps every native row. All 183 rows: 135 and 149.
- Loss-window set (27 rows, all under 8 px): hits 6 and 11. False rows per frame: 0.185 and 2.148.
- Dense losses on clip 1: 266 positions, 43 of them human-set, the rest corroborated detector rows
  on the stored first half.
  - native: 252 in frame, 15.1 of 123.9 s lost, human 31 of 43.
  - far2x: 255 in frame, 11.7 s lost, human 32 of 43.
  - The longest loss is 8.6 s in both arms (9300-9440); far2x does not touch it.
- Plans: B rows routed 7,096 and 5,766; restarts 9 and 8.
- Cost on the RTX 4070 laptop: B takes 1.17 s a frame on the native tiles. The far tiles add
  1.53 s a frame, so B time rises 130% (the tile count suggested 147%).

**Reading.** On clip 1, the extra far-band rows did not hurt the framing. They took the track off
the spectators at the right goal line (42 frames to 0) and lifted the far ball's score. But they
also bring about ten times the confident far-band rows away from the ball, which fails the gate
fixed in advance. This is one development game that B trained on, so it favours native.
Fairport 05.30's human-set rows were among B's own training targets (see EXP-HYB-07). The framing
signal is kept as a candidate for a later, separately declared arm, after EXP-HYB-07: far tiles
with their own score floor, or the far tiles run with a retrained B.

**Provenance.**
- Code `68bc0198` (this branch before its rebase onto main). Job `067a_far_upscale_rows_20261210`
  ran on the laptop, 18:24-19:24, exit 0.
- Inputs: B sha256 `0207b0c1...`; labels `a459697b...`; loss-window set `0636a585...`; rows.json
  `4c9c70ae...`.
- Results: measure.json `0e90fe52...`. Clip-1 scores (the clip ladder's step scorer on step 1's
  pinned rows) `9d587f26...`. Dense losses `7bbd6d12...`.
- The result file and the clip ladder's results index carry the full provenance block.

---

## Scale and airborne position on Fairport 05.30 (2026-12-10)

**Question.** Eleven ball flights on Fairport 05.30, each confirmed by eye, fit a ballistic arc
best at an apparent gravity of 2.5-6 m/s² under the line-fitted pose (DECISIONS 2026-12-10, "Each
camera model gets its own lens model", #325). Fitted together with the pose and g = 9.81, they
push the field width to whatever limit is allowed (80 m, then 100 m; camera 4.2-5.2 m up). Is
the cause where B puts the ball in the air, or the scale the lines give?

**Method.**
- **Position:** B's row centre against the ball's centre in the full-resolution frame, on all 62
  rows of the 11 flights (launch row included). The ball's centre is the weighted centroid of a
  background-subtracted blob (median of the same crop 8 and 16 frames before and after) nearest
  B's centre. Each pair was then checked by eye on 4x crops. Of the 62, 7 were dropped (ball not
  visible or ambiguous). On 6 more, B sits on the ball but the blob locked onto a player, so
  their offset is taken as 0. The offset (B minus ball) is split along the arc's image velocity
  and towards the launch row.
- **Scale:** line residuals are angles, so the lines fix the pose only up to one global scale:
  they constrain the camera height per field width (h/W) and length per width (L/W), never W
  itself. For each of the seven calibration games, h/W was fixed on a grid 0.03-0.10 (L free)
  and L/W on 1.2-2.3 (h free). Rotation and camera x, y were refitted, then the held-out line
  median was read. A shape is accepted at a held-out median of 5 px or less.

**Result.**
- **B is not biased in the air.** On the 44 airborne rows (55 with launch rows), the median
  offset is 2.4 px and the median component along the velocity is 0.0 px, or 0.00 frames of
  travel at a median 17 px per frame. 11 rows are more than 5 px off (median 13.6 px). Of those,
  6 lag towards the launch and 3 lead, with no consistent sign, and none reaches half a frame of
  travel. These are rows on another object or on a partly hidden ball, not a pull along a blur
  trail; the ball shows no visible blur at this frame rate.
- **The lines do not fix the shape.**
  - On five of seven games, every h/W from 0.03 to 0.10 fits the held-out lines within 5 px.
  - 05.30 accepts 0.04-0.07, best at 0.06 (3.8 px); Western NY accepts 0.03-0.08.
  - L/W is free on every game.
  - On 05.30, a plausible field fits the lines best: width 70 m and height 4.3 m give h/W 0.061.
- **The time base is right.** The dense rows' frame timestamps give 20.000 fps (0.05 s per
  frame median; single gaps of 0.0625 s) over all 11 flights, which is the rate the arcs
  assume.
- **The vertical mapping does not explain it.** A tangent vertical mapping, and a free vertical
  pixels-per-radian ratio, both let the joint fit run the width to its bound again
  (BALL_GEOMETRY_PHYSICS G11); the free ratio went to its own bound and fitted the flights
  worse.
- **So the flights' pull is not the lines' scale, B's position, the time base or the vertical
  mapping.** Holding the shape, the apparent gravity grows with the width: 2.5-6 m/s² at 60 m
  becomes 3.8-9 m/s² at 90 m, the 11v11 limit. Most flights still need a wider field than any
  11v11 limit. That leaves the flight model, which has no drag and no spin. Drag and backspin
  lift both make a lofted ball look lighter. This is not yet tested.

**Conclusion.**
- Detection position is ruled out as the cause.
- A flight-fitted scale (design N3) is not usable until the flight model carries drag and lift,
  or a measured field size shows what gravity the pure model sees.
- Field size comes from a recorded size or the age group's prior (DECISIONS 2026-12-10, "Field
  size per game"), with a camera-height prior in every pose fit.

**Provenance.** The scripts ran outside the repository; their hashes are in each block.
- Position: `2026-12-11T01:27:07Z soccer-cam 0028ba27 airborne_pos.py:807f74ff config
  eye_codes:005661b8 blob:f30bb9c7 labels eye-flights-h1:c1f827f2(29) eye-flights-h2:48b8d780(14)
  inputs f0530-h1.json:a643a91a f0530-h2.json:ead52b3e posjobs.json:4d212550
  airborne_pos.json:4c49c6b1`. Unknown: the commit of the server checkout that ran the blob fit.
- Scale: `2026-12-11T01:27:08Z soccer-cam 0028ba27 scale_profile.py:7ea5d1a4 config
  h_over_w:7dc7834e l_over_w:d8ff66da accept_px:a19a1584 inputs spec.json:45cd94ac`.

---

## EXP-HYB-05: a crop verifier that re-scores detector-B candidates (declared 2026-12-10)

**Question.** In clip-ladder step 1 (Fairport 05.30, global 8616-12156, development data) both
camera losses come from the track choosing a cluster of B responses on spectators standing on the
right goal line near the near-right corner. B scores them 0.2-0.64 while it scores the real far
ball 0.1-0.3. Can a small classifier on a crop around each B candidate separate the ball from such
decoys, so that the framer's unchanged track choice gets a cleaner signal?

**Method** (`training/cli/b_candidate_crops.py`, `training/cli/b_verifier.py`):
- Crops: 48x48 source px around every stored B candidate of Fairport 05.30's dense rows (both
  halves, every 4th frame, the 12 best per frame) and around every human-set visible ball, cut
  from the half clips the rows were made from (display rotation applied).
- Verifier: a 6-layer CNN, 12 epochs, a quarter of every batch positives, flips, +/-4 px shifts
  and brightness jitter. New score = sqrt(B score x verifier probability); positions unchanged.
- Training data for the model that re-scores half H, so that no label of H is used:
  - ball crops and background crops from the detector's tile set (560 source px tiles), games
    Flash 2024.05.01 RNYFC, 2024.05.10 NY Rush, 2026.03.21 Cuyahoga, 2026.05.10 Upper 90;
    Heat 2024.06.20 Chili, 2026.05.07 Pittsford, 2026.05.30 Western NY Flash (the game's
    `game_id` field, both tile annotation files pinned by hash). The tiles' balls are human-set
    rows and labels from a reference model. No tile of Fairport 05.28 or 05.30, of a frozen or
    validation game, or of a game at the holdout's venue (Irondequoit 06.04, Lakefront 06.07 and
    06.10, per the venue check in `BALL_IN_FRAME_DESIGN.md`) is used. Western NY Flash 05.30 was
    recorded four hours before Fairport 05.30 and one frame cannot rule out the same park, which
    could flatter the development reading slightly;
  - the other half's human-set ball crops and the B candidates within 12 px of them (positives),
    and that half's candidates on a labelled frame farther than the dev scorer's match radius
    (max(40 px, 3 x expected diameter)) from the ball (negatives);
  - label-free fixed-spot negatives: candidates at a place (40 px cells, with neighbours) where B
    responds (score at least 0.1) on at least 40% of the detected frames within +/-30 s; at most
    6,000 per half. On Fairport 05.30 this marks 27% and 68% of the decoy-region rows scoring 0.2
    or more (halves 1 and 2). Of the human-set balls with a B row within 12 px (nearest row per
    ball), it marks 4 of 102 in half 1 (step-1 window included) and 3 of 70 in half 2. These
    settings were chosen while looking at this game's labels.
- Arms: `cross` uses the other half's data only; `self` adds half H's own fixed-spot negatives
  (no label of H is read, so this is available on any new game).
- Never trained on: the step-1 clip with its track margin and 1,200 frames each side (global
  7416-13356), Fairport 05.28 (step 2 and the fresh clip), Irondequoit 06.15, and every frozen or
  validation game.

**Measures** (fixed now), before (B) and after, per arm:
1. Decoy share: the share of first-half detected frames with a row scoring at least 0.2, and at
   least 0.3, inside source x 6950-7400, y 900-1200.
2. Real far ball: for human-set rows with expected diameter under 14 px, the best score within
   the match radius (0 when none): median, and the share at least 0.3.
3. Track choice: the clip worker's development scorer (`track_dev.py`, sha256 a44750db, default
   track settings, `TD_ALL=1` so all 190 Fairport 05.30 human-set rows count, the step-1 clip
   included; busy cost 0; the dense-rows directory pointed at the re-scored rows): track-hit,
   B-has-it and selection misses. Before: track-hit 133 of 190 (0.700), far 97 of 151.

**Decision rule.** An arm goes to the clip worker as its B rows if its track-hit rises by at least
5 rows, far track-hit does not fall, and the decoy share at 0.3 falls by at least half. If both
arms pass, the one with the higher track-hit goes (a tie goes to `cross`). Fairport 05.30's labels
are read for both the training of the other half and the score, so any pass is a development
reading; the holdout decides adoption.

**Run.** 4070 laptop, one queued job: crops (decode of both half clips, about 30-40 minutes),
then 4 verifier fits of a few minutes each.

**Result (2026-12-10): neither arm passes; B's rows stay as they are.** Code `b89d3489`
(rebased here). 53 minutes on the 4070. Each fit saw 930 or 959 positives (780 from
tiles, the rest the other half's human-set ball crops and the B candidates within 12 px of them)
and 9,875 to 16,083 negatives.

| Measure | B (before) | `cross` | `self` |
|---|---|---|---|
| Decoy share at 0.2 / 0.3 (first half) | 0.089 / 0.039 | 0.051 / 0.017 | 0.033 / 0.013 |
| Real far ball: median best score, share at 0.3 (151 rows) | 0.544, 0.695 | 0.364, 0.563 | 0.263, 0.450 |
| Track-hit (190 rows) | 133 (0.700) | 127 (0.668) | 126 (0.663) |
| Far / near track-hit | 97 / 36 | 91 / 36 | 90 / 36 |
| B-has-it, selection misses | 169, 40 | 168, 43 | 163, 40 |

- The verifier more than halves the decoy share, but it also lowers the real far ball's scores
  (median down a third to a half), and the track finds fewer far balls (rule: track-hit +5 and
  far not down; both fail; the decoy halving alone passes).
- On the step-1 clip alone (14 human-set rows, diagnostic): track-hit 10 before, 9 `cross`,
  10 `self`; in view 13, 12, 13.
- Why the far ball's scores fall was not measured here. B already scores the real far ball low
  (0.1-0.3 in the step-1 losses), so the next lever lifts the far ball itself rather than
  suppressing decoys (a track cost on long-lived busy places was already tried and did not help).

---

## EXP-HYB-04: person boxes on far-side players from tiles over the far band (declared 2026-12-10)

**Question.** The framer's player cues (nearest players, players converging, possession) need
person boxes on the far side. The deployed person pass letterboxes the whole 7680x2160 panorama
into one 1280x1280 input, so a far player about 60 source px tall arrives about 10 px tall. On
clip-ladder step 1 (Fairport 05.30) it boxed about 1 of 19 visible far players at frame 10700 and
about 6 of 20 at frame 9440. Does running the same model on tiles over the far band box most far
players, and what does it cost? Test time only: same model (sha256 `c97bed9c...`), same 0.30
threshold, no training.

**Arms** (`training/cli/person_far_tiles.py`, one process, same decoded frame):
- `full`: the deployed pass.
- `tiles1x`: `full` plus the model on one row of native-scale 1280x1280 tiles (7 on this game)
  from 300 px above the far touchline down, across the field outline's width.
- `tiles05`: `full` plus the model on 2560x2560 tiles of the same band, each resized to 1280
  (half scale, 4 tiles).
Tile boxes touching an inner tile edge are dropped; all boxes are merged by greedy IoU 0.5 NMS.

**Data** (development only): Fairport 05.30, global frames 9440 and 10700 (the step-1 frames
above; step 1 is development data), 30000 (first half) and 60000, 75000 (second half), all in
play. No other game is read.

**Measures** (fixed now):
1. Far coverage, counted by eye on each frame's far-band picture: a far player is a person whose
   feet stand inside the field outline beyond the line halfway across the field (drawn on the
   picture from the field geometry). Counted on full-resolution crops about 1,900 px wide.
   Coverage = far players boxed / far players visible, summed over the 5 frames, per arm. False far boxes: boxes in the far half on no person, per frame.
2. The tool's own count of boxes with feet in the far half, per arm (a cross-check of 1).
3. Cost: median person seconds per frame on the 4070 for `full` and for each arm's added tiles.
   On the 1060 (busy, so not measured here): its measured full pass, 57 ms per frame (42.5 s of
   person time over 750 detected frames of Fairport 05.28 in a B and person rows run), scaled by
   each arm's 4070 ratio (full + added tiles) / full; the tile-count scaling (1 + tiles) is shown
   beside it. Cost is reported and does not decide.

**Decision rule.** An arm goes forward as the release's person pass if far coverage is at least
0.75, at least 0.4 above `full`'s, with at most 1 false far box per frame on average. If both
pass, the cheaper (`tiles05`) goes forward. Otherwise both are reported and the next lever is a
model or input size made for 40-100 px people.

**Run.** 4070 laptop, one queued job, a few minutes (5 frames, 3 timed repeats).

**Result (2026-12-10): `tiles05` passes and goes forward; `tiles1x` passes too but costs more.**
Code `a2790f09`. Counted by eye on each frame's far band, one arm at a time (that arm's far boxes
drawn alone and numbered). People standing on the far touchline among the spectators (feet on
the outline) are persons but not players: they are not counted as visible, and a box on one is
listed separately; people playing on or at the touchline are counted. A box on no person: none in
any arm. A review recount (2026-12-10) found players the first count missed, all unboxed by every
arm: at 60000 two players chasing the ball along the far touchline (counted as one) and two
players hidden behind another; at 9440 a player hidden behind another and one running along the
far touchline. The table below includes them. A keeper on the left goal line at 60000, boxed by
both tile arms, stands just outside the outline and is not counted; counting him changes nothing.

| Frame | Far players visible | `full` boxed | `tiles05` boxed | `tiles1x` boxed | Touchline boxes `tiles05` / `tiles1x` |
|---|---|---|---|---|---|
| 9440 | 19 | 5 | 16 | 16 | 1 / 1 |
| 10700 | 22 | 1 | 18 | 20 | 0 / 1 |
| 30000 | 22 | 2 | 19 | 20 | 0 / 1 |
| 60000 | 22 | 1 | 18 | 17 | 1 / 3 |
| 75000 | 11 | 2 | 10 | 11 | 0 / 2 |
| **Total** | **96** | **11 (0.11)** | **81 (0.84)** | **84 (0.88)** | **2 / 8** |

- The tool's own far-half box counts (measure 2) are 11, 83 and 92. They equal the boxed players
  plus the touchline boxes, so the eye count and the tool agree.
- Missed by `tiles05` (15): players partly hidden behind another, where one box covers both or
  none does, and small players running along the far touchline. 9 of the 15 are missed by every
  arm.
- Cost on the 4070, median seconds per frame: `full` 0.061; added tiles: `tiles05` +0.220 (4 tiles),
  `tiles1x` +0.394 (7 tiles). Estimated 1060 cost per frame: `tiles05` 0.26 s (0.29 s by tile
  count), `tiles1x` 0.43 s (0.46 s), against the full pass alone at 0.057 s. For scale, B's rows
  took 2.66 s per detected frame on the 1060 in the same receipt.
- Rule: both arms clear 0.75 and are more than 0.4 above `full`, and neither has a box on no
  person, so the cheaper `tiles05` goes forward. If touchline people were counted as false boxes,
  `tiles1x` (1.6 per frame) would fail and `tiles05` (0.4) would still pass.
- One game, five frames, development data. Whether the release's person pass adopts the tiles
  belongs to the framer work that uses the cues.

**Rows for the clip loop (declared 2026-12-10).** So the clip framer's player cues can be re-tested,
`training/cli/far_person_rows.py` adds the `tiles05` boxes to the stored rows the framer reads, in
the same format and on the same frames (every 4th). The stored full-frame boxes are kept as they
are, so only the far-band additions differ; a tile box is added unless it overlaps a stored box or
a more confident tile box already added, at IoU 0.5 (EXP-HYB-04 merged all boxes by confidence
instead). Ball rows are copied unchanged. Before a half is decoded, its clip's frames (count and
presentation times) must equal the frames stored with the rows, so row u is clip frame 4u. Rows
written:
- Fairport 05.30, both halves (development), from the half clips the stored rows were made from.
  The step-1 clip (8616-12156) lies inside the first half.
- Fairport 05.28, global 16508-20448: the fresh clip 16708-20248 with the 200-frame margin the
  framer's track reads. That clip is scored only; nothing is tuned on these rows.
No label is read. 4070 laptop: first the 05.28 window and the 05.30 first half (about 75 min),
then the second half (about 55 min) as a separate job.

---

## EXP-HYB-02 follow-up: clip 1's two ball losses, track settings, a tighter far lens (2026-12-10)

*Cross-link: the track settings tuned here are superseded for new work
(`BALL_GEOMETRY_PHYSICS.md` R2, section 3).*

Clip 1 is development data from here on (its rows were used to choose the settings below).

**Losses.** Watching step 1's video, the ball was lost at 0:31-0:51 and 1:42-1:53. Both are the
track choosing a cluster of B rows on spectators standing on the right goal line near the near
corner (source x 7000-7350, y 950-1100; B scores 0.2-0.64, positions jittering 100-250 px, so the
fixed-response rule does not remove them; present in 19% of first-half detected frames) while the
real far-side ball scores only 0.1-0.3. The camera follows the track correctly.

**Track settings** (B rows, 190 human-set rows of Fairport 05.30, both halves; track hit = chosen
row within reach of the human position):

| settings | track hit | selection misses |
|---|---|---|
| defaults (miss 2.1, speed sigma 8 m/s, lonely 0.7) | 133/190 (0.700) | 40 |
| miss 3.2, speed sigma 12 m/s, lonely 0 | 150/190 (0.789) | 21 |
| the same + a cost on spots that hold rows in many frames (1.0 / 2.0 / 3.0) | 152 / 149 / 132 | 19 / 22 / 39 |

The spot cost was dropped (+2 rows at best). The person rows behind the lonely rule miss most
far-side players: a median 18 boxes a frame, of which 4 have their feet inside the field, and by
eye about 1 to 6 of some 20 far-side players are boxed; so the lonely rule penalised far balls and
player-based cues cannot be judged on these rows (far-band person tiles: EXP-HYB-04). The new
settings stay overrides (`clip_framer --config`), not defaults: as defaults they fail
`test_the_track_follows_the_moving_ball_not_a_stronger_jumping_decoy` (on a frame where the ball is
missed the track takes a strong decoy within reach instead of a miss).

**Far lens.** Lens 34/40/48/56 deg (was 40/44/50/56) with a 32 deg floor (was 36): on 21 3-minute
B-only windows of Fairport 05.30, 173/190 rows in frame with or without it, pan reversals
3.79 against 3.60 a minute. A 30 deg / 28 deg floor variant stopped the run: HiGHS' default dual
simplex ended one pan chunk with "Solve error" (status 4) on a feasible problem (interior point
and simplex without presolve solve it). A failed axis solve now retries with those algorithms
(the same problem, so the same optimum). Only if none solves it and
`PathConfig.relax_caps_on_failure` is set are the speed and acceleration caps doubled,
quadrupled, and finally dropped (the chunk's head is always kept, so the path stays continuous
at chunk seams); otherwise the plan fails. Each retry is listed in `diagnostics.json` under
`path_solve_fallbacks`.

**Renders (RTX 4070 laptop, code eb1d029c, tuned settings + far lens).** Clip 1: rows in frame
12/13 for step 1, tuned and tuned + far lens alike (the same far-side row, frame 11920); lens p50
44.1 / 42.5 / 36.9 deg; pan reversals 3.7 / 4.0 / 5.3 a minute. Over 0:31-0:51 the tuned track
leaves the spectators (0 of 98 updates on them against 37 for step 1, and on the far side for all
98); over 1:42-1:53 it does not (42 of 55 against 40). The second loss needs the far ball to
score above the spectators, a detector question. Fresh clip 1 (Fairport 05.28, first half, global
16708-20248, pinned before any path existed) was rendered against the full-game video's camera;
it is scored on human-set positions set for it, blind to the paths.

**Human-set dense rows (2026-12-10).** One position every 100 frames on fresh clip 1 (36 frames: 28
ball, 7 obscured with the position set where the ball is hidden, 1 not visible and left out) and
one every 20 frames over clip 1's two losses (35 frames: 27 ball, 5 obscured, 3 not visible).

| fresh clip 1, ball rows in frame (95% Wilson) | old (full-game video) | offline, step-1 settings | tuned | tuned + far lens |
|---|---|---|---|---|
| ball (28) | 28 (0.88-1.00) | 26 (0.77-0.98) | 24 (0.69-0.94) | 24 (0.69-0.94) |
| ball + obscured (35) | 34 | 33 | 31 | 31 |

Paired against the old camera, tuned + far lens wins 0 ball rows and loses 4 (exact sign test
p 0.125); with obscured rows, 1 and 4. Against the step-1 settings it loses 2 and wins none. The
tuned settings do not carry over to the new clip: on three of the four misses the track holds a
confident trail on another object 1,100 to 3,000 px from the ball; the fourth is the clip's first
frame, with the ball at the bottom of the panorama, which only the old camera's 70 deg view holds.

Clip 1's losses, seconds out of frame (each position stands for at most 1 s each side):

| span | old | step-1 settings | tuned | tuned + far lens |
|---|---|---|---|---|
| 0:31-0:52 (20 positions) | 7.1 | 14.7 | 8.6 | 8.6 |
| 1:42-1:54 (12 positions) | 0.0 | 0.0 | 4.0 | 6.1 |

Over 1:42-1:54 the step-1 camera counts as in frame although it was judged lost by eye: it holds
the near-corner spectators and the ball sits at the top-left edge of the view (edge margin
0.02-0.14). Ball in frame at any margin is more lenient than the eye. Verdict: neither the tuned
settings nor the far lens beat the old camera on the new clip; the clip ladder does not move to
step 2.

## EXP-HYB-02: clip ladder, step 1: a smooth offline framer on a 3-minute clip (declared 2026-12-10)

**Question.** Does an offline framer that plans the whole clip at once (one ball track, then an
L1-smoothed camera) look smoother than the automatic framer on the same clip, while keeping the
ball in frame, and does the near-band detector help it? Ladder rules: DECISIONS 2026-12-10 (b).

**Framer** (`training/cli/clip_framer.py`; measurement `training/cli/framer_measure.py`):
- Rows: detector B everywhere the field geometry expects a ball under 14 source px, the near-band
  detector where it expects 14 px or more (hybrid arm); B alone in the other arm. Fixed responses
  are removed first with the run-length rule of EXP-HYB-01 F2: B rows over the whole half, near
  rows over the span they cover (the clip plus the track margin).
- Track: shortest path over all rows (row cost -log score, a missed detected frame 2.1, a step
  between rows by its speed on the field, a jump 6.0), over the clip plus 10 s each side (near
  rows are run over that margin too, so both arms have the same context); gaps up to 2 s (the
  longest link) between linked rows are bridged on the field.
- Camera: pan, tilt and lens each one L1 fit with dead zones (ball within the middle 45% of the
  half-width costs nothing; past 90% costs ten times more), L1 weights on the first three
  differences, and caps: pan 30 deg/s and 40 deg/s^2, tilt 8 deg/s, lens 6 deg/s. Lens 40 to 56
  degrees by expected ball size, wider while the ball is bridged, 60 while lost. Pitch kept
  where the rendered view samples at most 4% outside the source; the view's sides kept inside
  the panorama.
- Values were set on synthetic tests and on a label-free development window of the same half
  (global frames 20000 to 23540: 3.7 pan reversals a minute, 158 deg of pan a minute, blank
  share at most 0.041, every tracked ball position in frame), not on the scored clip.

**Clip 1 (pinned before any camera path for it existed).** `heat__2026.05.30_vs_Fairport_away`,
first half, global frames 8616 to 12156 (3,540 frames, about 180 s), rotation 0. Rule: the
first-half 3-minute window at least 1,200 frames from the framer development windows with the
most visible human-set positions, excluding the `mined_near` rows that trained the near detector:
13 visible rows (hard 4, mid 5, diverge 2, near_close 2), none obscured. They are 11 distinct
moments: frame 8896 is set twice at the same spot (hard and diverge) and 8897 is the same ball one
frame later. Only one row (frame 9024, 14.4 px expected) falls in the near band, so the rows barely
test the near detector; the video and the routing and track counts carry that question. The four
hard rows are on the far side at the top of the panorama, where the blank-share limit stops the
view from aiming high; they are the expected misses.
B and person rows: the dense acquisition of that half (one detected frame in four). Near rows:
the best near-band checkpoint so far, round 5 treat (sha256 2d90aef8...), run fresh on the
detected frames of the clip and of its 10 s margins (global 8416 to 12356).

**Arms.** Old: the automatic framer's protected camera (the full-game run's code, 514d0948) on
the same clip's rows. New: the offline framer, hybrid rows. Reported only: the offline framer on
B rows alone. The video stacks old above new.

**Read.** Visible in frame per arm (13 rows and 11 distinct moments; floor 0.90, target 0.99), and motion per arm from
the renderer's applied view: pan reversals a minute, pan travel a minute, p95 pan speed and
acceleration, peak tilt (limit 15 deg/s), largest blank share (limit 0.05), lens percentiles.
Fairport 05.30 is a training game for B and for the near detector's background rows, and a
framer development game, so these are development readings; Mark's eye decides the step.

**Result (2026-12-10, RTX 4070 laptop, code f2985900).**

| arm | in frame, rows | in frame, moments | pan reversals/min | pan deg/min | p95 pan deg/s | p95 pan deg/s^2 | tilt reversals/min | lens reversals/min | max blank | lens p10/p50/p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| old (automatic) | 13/13 | 11/11 | 39.0 | 642 | 36.9 | 130 | 12.7 | 9.0 | 0.050 | 59/65/69 |
| new, hybrid | 12/13 | 10/11 | 3.7 | 215 | 13.3 | 9.3 | 4.7 | 5.7 | 0.041 | 42/44/51 |
| new, B only | 12/13 | 10/11 | 4.3 | 228 | 13.2 | 9.2 | 5.0 | 4.7 | 0.041 | 42/44/53 |

- The new camera moves about a tenth as often and a third as far as the old one, at a lower peak speed
  and with a fourteenth of the p95 acceleration. Ball in frame is 0.92 by row, above the floor but below
  the target.
- The one miss (frame 11920, a far-side ball near the top of the panorama) is a track error, not a
  camera limit. B scores the ball 0.23 within 3 px of the human-set position, but the shortest path
  is following a weaker far-side trail about 730 px to the right, mostly bridged, and the view stays
  with that trail. The old camera kept the ball, at its edge, with a lens about 22 degrees wider.
- The near detector barely changes this clip: 160 near rows in the tracked span, 16 on the track,
  and the same miss. Only one scoring row is in the near band. Its effect on the motion is small: pan
  travel goes from 228 to 215 deg/min.
- Time on the 4070: near rows 171 s for 985 detected frames (decode included); each plan about
  110 s on the CPU; the stacked render of two paths 342 s for 3,540 frames.

---

## EXP-GEOM-01: drawn touchlines are great circles of the panorama, not straight lines (2026-12-09)

**Question.** Is the planar pixel homography's failure on `heat__2025.07.22_vs_Fairport_away`
a bad outline or the wrong projection model, and does a fit on viewing rays (DECISIONS
2026-12-09 (d)) represent the field?

**Method.** All 76 10-point outlines in the registry (44 Dahua 4096x1800, 26 Reolink 7680x2160,
6 other). For each touchline, the distance of its three inner points from (a) the straight pixel
line through its two corners and (b) the great circle through the corner rays under the 180 degree
equirectangular model, measured in pixels. Also the mean reprojection error of the equal-spaced
rectangle for the planar and the ray fit, and an overlay of the ray fit's mapped 5 m grid,
boundary, halfway line and centre circle on four frames of 07.22 (18:31, 18:50, 19:04, 19:35).

**Result.**

| Outlines | n | inner points off straight line (median px) | off great circle (median px) | great circle closer |
|---|---|---|---|---|
| Reolink | 26 | 326 | 54 | 25 |
| Dahua | 44 | 277 | 105 | 44 |
| Dahua `.dav` only | 4 | 293 | 144 | 3 |
| processed | 2 | 99 | 82 | 1 |

07.22: near line 604/836/612 px off straight, 40/34/13 px off the great circle; far line ~30 px
either way. Reprojection: planar 1302 px (rejected), rays 289 px (inside the 66-547 px band of
the passing games). The overlay lies on the field on all four frames (camera fixed): the near
touchline follows the painted line, the centre circle and halfway line sit on the painted ones
within a metre or two, the fitted corners a few metres inside the corner flags.

**Conclusion.** The outline is right and the pixel-planar model is wrong for a camera at the
touchline. The ray fit represents it; its residual is the equal-spacing target (the human inner
points are not at the quarter marks), shared with every planar fit. On the equal-spacing metric
the ray fit is worse than planar for most Reolink outlines (median 525 against 317 px), so it is
used only as the fallback.

## EXP-HYB-01: the hybrid detection and framing loop: order of experiments (pre-declared 2026-12-09)

**Question:** does a whole-panorama near detector in front of detector B, with the automatic
framer, meet the measures in DECISIONS 2026-12-09? Smallest deciding step first.

| Step | What runs | How it is read |
|---|---|---|
| H1 | Train the near detector at 1920x544 on 231 frames from six games: 154 near frames from four games, plus 77 mid and far scenes from Fairport 05.30 and Hilton 06.08. None comes from Cleveland, BU15 or Sullivan. An earlier run at four sizes had no near ball in its training split, and its published weights were from the first epoch and returned zero or non-finite outputs; it found none. The checkpoint is chosen on training frames before Cleveland is read. | Cleveland near gate, as in DECISIONS. On a fail the checkpoint is kept, the cause is measured on training frames, and there is one retrain at the same size. The retrain reads Cleveland a second time. Before it does, a second validation game that no read has used is pinned in this entry with its positions (at least 20 near) and the same limits (0.8 of near positions found, the same alarm rate as a count rounded down), and both games must pass. |
| H2 | BU15 replay: near detector on the whole frame, B rows only in mid and far tiles, same camera recipe as the comparator | Comparator: the archived full-B camera path for these frames (sha256 460b27d6...), 78 of 85 visible and 6 of 8 obscured in frame. Visible decides; obscured, and the positions lost and gained, are reported. 77 of 85 visible is required before H3 reads Sullivan. |
| F1 | The automatic framer as it stands, on the whole Hilton 06.08 game from B and person rows at one frame in four. Candidate, two controls, labels and scorer were fixed before any camera path existed. | A descriptive baseline, per event: Hilton has 31 human-set positions in four bursts, and they were training labels for B. |
| F2 | Reject fixed detector responses before association (finding below) | Advanced only if all three hold: (a) the unchanged framer on the whole Fairport 05.30 development game shows both association paths selecting the same fixed response; (b) constructed sequences pass through both real association paths and the far cluster: a fixed response beside a moving ball, a ball that arrives, rests and leaves beside one and on one, repeated set-piece rests at one spot, a dribble through a fixed spot; (c) on Fairport 05.30 and on BU15, neither visible nor obscured in-frame count falls against the same recipe with the rule off. |
| H3 | Near-detector stream over a whole game, replayed with the stored B rows: Hilton 06.08 as a rehearsal (not independent: both detectors trained on Hilton frames), then Lakefront SC Sullivan 06.06 | Two arms, the same framer revision and flags: stored B rows alone, and the hybrid. Both camera paths and the scoring rows are locked before the read. Sullivan decides: visible in frame at 0.90 or more (binding), 0.99 the target, and no more than 0.03 under the B-alone arm; obscured, and counts lost and gained, are reported. |
| T | The H3 recipe on the GTX 1060, fresh inference | Seconds per source second, decode to camera path. Reported only. |

Lakefront SC Sullivan 06.06 has 186 human-set ball positions spread over the game. They are
not a random sample: they were labelled for sets chosen for detector disagreement (113),
near and close balls (72) and hard frames (2; one frame is in two sets), so 0.90 on them is
not the whole-game rate.
No fitted part has used the game: it is held out of B's training, the candidate selector was
fitted on seven other games, and the camera weights on BU15. The check is repeated for the
locked candidate, including any retrain and F2's values, before the read, and a second
candidate reads Sullivan only under DECISIONS item 4.

**Finding behind F2 (2026-12-09).** On two bursts of a game scored blind on 2026-12-08, the
automatic framer kept 0 of 19 visible positions in frame; its two controls kept 19 of 19. Replaying
the same association on the stored detections, without a new camera:
- One fixed response sat near the far touchline (about 1 px outside the outline at the
  median) in all 161 detected frames across both bursts, with the top score in 156 of them
  (median 0.70).
- Both association paths chose it in every frame. The framer read that as agreement and
  composed on that spot, zooming to 30 degrees in one burst and 50 in the other. The response
  nearest each labelled position ranked second at 13 of the 19.
- The existing guard flags a fixed response only when it is more than 45 px outside the outline
  and no player is within 252 px. The first condition held in no frame (the second in 102 of
  161), so the guard never fired.
- The controls did not track better. They stayed at 55 to 59 degrees and covered both places.
That game is spent. The rule was prompted by it, so its development basis is step (a), and
its values are set on development games only. On Fairport 05.30, without labels, about twelve
spots per half hold a response in 10% to 47% of detected frames, in runs of 80 to 1,660
seconds, most of them on the far touchline and the same spots in both halves.

Later, one line each, each its own candidate: depth-aware look-ahead and pan speed; a steady
camera when the ball is lost; a stopped ball stays stopped; interpolation through frames with
no visible ball; the near and mid/far detectors at several input sizes (after H1 to H3).

**H1 result (2026-12-09): the Cleveland gate was missed.** After routing, the locked
checkpoint found 0 of 28 near balls (1 of 28 before routing) and raised an alarm on 18 of 117
frames (limit 11). Mid 0 of 15 and far 0 of 74, reported only. A separate re-score of the same
weights on CPU gave the same counts. Training ran its 36 epochs with no non-finite value. The
weights are kept (sha256 ef44fd57...).

What was measured afterwards:
- On its own training frames the checkpoint found 127 of 154 near balls before routing and 107
  after (24 lie outside the near tiles). The median score at the ball was 0.45 to 0.57 in each
  of the four games. On Cleveland the median score at the ball was 0.0002, and 5 of the 28 near
  frames had any response at 0.05 or more.
- 27 of the 28 Cleveland near balls lie in near tiles, so routing did not cause the miss.
- Each training game was on one side only. The four games with near balls gave no frame without
  one, and all 77 frames without one came from two other games, where the checkpoint raised
  nothing. A frame's game was enough to tell a positive from a negative.
- The only augmentation was a horizontal flip, and the loss was still falling at the last epoch.
- Cleveland's 28 near frames come from few events: 9 from one sideline scene and 8 from one
  throw-in.

**H1 retrain, declared 2026-12-09 before it runs.** Same size, starting weights and loss. The
changes follow from the gate miss and the training-frame measurements above:
- **Training frames:** 288 from eight training-split games, none from Cleveland, BU15 or the seven
  held-out games. 172 are near balls from seven games and 116 are far scenes from eight, so seven
  games give both. Mid frames are not used.
- **Augmentation:** flip, scale 0.8 to 1.25, shift of up to 10% of each side, and mild contrast,
  saturation and brightness.
- **Checkpoint choice:** 44 epochs. The checkpoint is chosen on Chili Vortex 05.27 (away), a
  training-split game that gives no gradient: 60 near and 40 far frames. An epoch that passes
  that game's limits comes first, then the most near balls found at the alarm budget.
- **Order of reads:** the locked checkpoint must pass on Chili 05.27 (48 of 60 near, an alarm on
  at most 9 of 100 frames) before either validation game is read. A miss there stops the run
  with neither read.
- **Second validation game:** Pittsford Mustangs 06.01 (away), 28 near and 27 far frames. Limits:
  23 of 28 near found at score 0.05 after routing, and an alarm on at most 5 of 55 frames. The
  frames, as source frame numbers (the positions are those of the training annotations on
  those frames; the run's source plan, sha256 ce221912..., holds them):
  Near: 7496, 9936, 15304, 25688, 40072, 42576, 47840, 62944, 63000, 64760, 65328, 67392, 67536,
  71088, 74232, 82056, 84008, 84384, 87088, 87824, 89472, 93904, 98200, 101088, 104200, 104728,
  106208, 106448.
  Far: 6821, 8013, 11157, 12257, 14640, 19245, 20392, 22369, 23057, 23649, 28177, 28385, 29241,
  30374, 33021, 37277, 37933, 40729, 42925, 43045, 46069, 48241, 53589, 70064, 77921, 85770,
  109329.
  No near-detector training, checkpoint choice or read has used the game. It is in B's training
  split, so its positions were training labels for B, and the framer's candidate selector was
  fitted with its labels; neither is part of this score.
- **Venues.** By one frame of each game, compared by eye as in `BALL_IN_FRAME_DESIGN.md`
  section 6: Pittsford 06.01 is at that section's grass park, with BU15 06.07 and Lakefront SC
  home 06.07. Lakefront 06.07 is therefore used nowhere in this run, and no training or
  checkpoint-choice frame is from that park, so H2's BU15 replay is also on a park the near
  detector has not trained on. Chili 05.27 looks unlike that park and unlike each training
  game. Upper 90, a training game, has Cleveland's exact field outline; that was so in the
  first run too.
- **Cleveland:** the same 117 frames and limits (23 of 28, at most 11 of 117), read once more
  with the weights locked. Both validation games must pass.
- A planned frame that fails its registration check against the stored tile is dropped. Each
  game's limits are then 0.8 of its registered near frames, rounded up, and 11/117 of its
  registered frames, rounded down. Fewer than 20 registered near frames in Chili 05.27 or
  Pittsford 06.01 stops the run before training.

**Result.** H1 missed its gate; the retrain has not run. F1 is running.

**H1 retrain result (2026-12-09): the transfer limits were missed; neither validation game was
read.** The checkpoint chosen at epoch 32 found 26 of 60 near balls on Chili 05.27 at the alarm
budget (limit 48) and raised an alarm on 11 of 100 frames (limit 9), so the run stopped before
Cleveland and Pittsford 06.01. Both stay unread by this retrain. Afterwards, 36 of the 60 Chili
near positions were found to sit one frame after the frame the person judged (DECISIONS
2026-12-09 (e)). Re-scored at the judged frames, as a diagnostic only, the same weights find 31 of
60 with an alarm on 4 of 100 frames, still a miss. On its own training frames it found 108 of 172
near balls, so the recipe did not fit near balls well even where it trained.

**Scale check (2026-12-09, development only, job 060d).** Does the same recipe do better with the
near band at half scale? Two arms, one difference: `whole` is the retrain's input (the whole
panorama on a 1920x544 canvas, quarter scale); `band` is native rows 832 to 2048, every column, at
half scale on a 3840x608 canvas. Same initial weights, seed, frames, draws, augmentation and
scoring; 24 epochs each; the match radius stated in native pixels (12, or half the box). Labels at
the judged frames: training 160 near and 116 far frames from eight games, Chili 05.27 54 near and
40 far. 18 near rows were left out (13 review verdicts with no label-file row, 5 from per-segment
sets not yet checked on frames).
- Declared before the run: the band is taken only if its mean routed near hits over the last 8
  epochs beat the whole arm's by at least 5.4 (a tenth of 54), with mean alarm frames no more
  than the larger of the whole arm's and 8 (11 per 117 frames).
- Result: near hits 29.1 (whole) against 39.4 (band); alarm frames 17.3 against 21.3. The band
  failed the alarm clause, so the declared result is "whole". At the last epoch both arms found
  27 of the near balls, the band alone 18, the whole arm alone 0, neither 9.
- The band's last-epoch alarms (32 frames), by eye: about 20 on near players' feet, socks,
  knees, shorts and shirt badges; about 6 on sideline objects (two spare balls, bags,
  spectators, a corner flag); 4 on one fixed bright speck; 4 on a prediction 30 to 50 px from a
  ball at a player's feet or in his hands. On its own training frames it alarmed on 51 of 160
  near frames and on 1 of 116 frames without a near ball: near players appeared in training
  almost only beside the near ball.
Chili 05.27 had chosen the retrain's weights, so this is a development reading; nothing was
promoted.

**Round 4: background canvases (2026-12-09, development only, job 060e).** The scale check's band
arm plus background canvases: training-game frames whose labelled ball is far (above native row
732, expected diameter under 10 px, at least 10 frames from any planned frame), so the near band
holds players and no game ball. 333 candidates, all registered against their reference tiles;
per game the 120 the band model scored highest were used, 225 in all (Pittsford 05.07 120,
Fairport 05.30 71, the other five games 34). Only 36 of them drew a routed response at 0.05, so
the set is mostly ordinary far-ball background, not hard examples. The extra rows lengthen each
epoch about 1.8 times.
- Declared before the run: keep the background for the next round only if, over the last 8 of 24
  epochs on Chili 05.27, mean alarm frames are at most 10.625 (half the band arm's 21.25) and mean
  near hits at least 33.975 (39.375 less a tenth of 54).
- Result: 35.4 near hits and 7.0 alarm frames: kept. The epoch the retrain's order picks
  (epoch 13) found 40 of 54 with 9 alarm frames, against Chili's limits of 44 and 8, and no epoch
  met both. Near hits at a 9-frame alarm budget were 36.1 (scale check) against 35.0 (round 4), and
  the most hits at 8 alarm frames or fewer were 38 in both: the background lowered scores more
  than it moved the trade-off. Recall is now the limit.
- Last-epoch alarms (7 frames): white shoes or socks of near players 4, a spare ball by a bag 1,
  a white object in the far trees 1, a prediction 16 px off the ball 1.
H1, its retrain, the scale check and round 4 all trained on background frames from Hilton 06.08
(in the last two, 22 scenes, plus 7 canvases in round 4).

**Round 5: reviewed near balls from Fairport 05.30 (declared 2026-12-10, job 060f).** Does adding
near balls that a person confirmed raise recall on a game the detector has never seen? Round 4's
recipe and rows, with the changes in DECISIONS 2026-12-10: everything from Hilton 06.08 is removed
(22 scenes, 7 canvases) and Chili 05.27 is no longer read. A person reviewed 44 near-ball
candidates on Fairport 05.30 (hints from a tiled detector, each confirmed or rejected); 39 were
balls, written to the game's label file after the stored review image of every one was matched to
the labelled decoded frame. Of those 39, 24 are new near training rows; 11 are far or mid balls
(expected diameter under 14 px) and 4 sit within 10 frames of a near frame already in training.
- Two arms, one difference, same seed, recipe and scoring: `control` is round 4's training rows
  without Hilton 06.08; `treat` adds the 24 rows.
- Transfer game: Fairport 06.06 (away), read by no near-detector run before. It is the only game
  that is neither frozen, spent nor used in training with at least 20 near balls on frames known
  to be right: 28 near rows spread across the game (human-set; 27 fall on a near tile) and 28 far
  frames chosen as before, 56 frames in all. Each near row is matched to its stored review image
  before use. Caveat: Fairport 05.28 and 05.30 are in training and the club may use one park for
  all three; a frame from each looks like a different field, but that is not established.
- Declared before the run: the 24 rows are kept for the next round only if, over the last 8 of 24
  epochs on Fairport 06.06, treat's mean near hits beat control's by at least 2.8 (a tenth of 28)
  and treat's mean alarm frames are at most the larger of control's and 5 (11 per 117 frames).
  Separately, round 5 passes the transfer limits if the epoch picked by the retrain's order finds
  at least 23 of the 28 near balls with an alarm on at most 5 of the 56 frames.
- Fairport 06.06 picks treat's epoch, so a pass is a development reading; the validation games
  (Cleveland, Pittsford 06.01) stay unread until a checkpoint is locked.
- Result (2026-12-10): **not kept, and the transfer limits were missed.** All 80 planned rows
  matched their stored review images on the decoded frames. Over the last 8 epochs both arms
  found 23.9 of the 28 near balls; mean alarm frames were 11.1 (treat) and 12.1 (control),
  against a limit of 5. The epoch the retrain's order picks found 24 of 28 with 6 alarm frames
  (treat, epoch 21) and 24 with 10 (control, epoch 10). No epoch of either arm met both limits;
  every epoch from the fifth on found 21 to 25 near balls. On their own training rows at the last
  epoch, treat found 144 of 184 near balls and control 118 of 160.
- At the last epoch the same 4 near balls were missed by both arms (one of them, frame 86712, is
  not on a near tile, so it can never be a routed hit). Treat's 9 alarm frames were 7 frames with
  a near ball and 2 without (control: 9 and 1), so on this game near recall meets the limit and
  the alarms come mostly from extra responses on frames that hold a near ball. Those alarms have not yet been looked at by eye.
- Nothing was promoted; neither validation game was read.

**Round 6: the background budget of the objectness loss (declared 2026-12-10, job 060g).** What
were round 5's alarms? Re-scored on the CPU, its four checkpoints (each arm at its picked and last
epoch) reproduce its counts exactly. 15 Fairport 06.06 frames alarmed in at least one of them. By
eye: on 8 the response is a near player's shoe, sock or foot; on 2 a spare ball beside the field;
on 1 a hand; on 2 a dark object at the far edge of the field; on 1 a response 12 px from the ball
(just outside the match radius); on 1 a light patch 26 px from a ball the model missed. Each
object draws a cluster of 2 to 7 kept predictions, and a few frames hold two such objects. So the
alarms are mostly real objects that are not the ball, not repeated responses to the ball, and
merging predictions would not remove them. The loss keeps every foreground cell but only the 32
strongest background cells per image. The hypothesis is that this budget is too small to push
down every shoe in a crowded near frame. On its own training frames round 5's control alarmed on
only 13 of 160 near frames (1 of 312 others), so most of the gap is in transfer to a new game.
- Three arms, one difference: the number of strongest background cells the objectness loss keeps
  per image, 32 (round 5's control, run again), 128 and 512. All: round 5's control rows (the
  Fairport 05.30 rows were not kept), the same initial weights, seed, recipe, 24 epochs and
  scoring, read every epoch on round 5's prepared Fairport 06.06 frames (28 near, 28 far). The
  objectness sum is divided by the number of foreground cells, so a larger budget also makes the
  objectness term heavier against the box and class terms; a win cannot separate the two.
- Declared before the run: an arm with more than 32 cells qualifies if, over the last 8 epochs,
  its mean alarm frames are at most 0.75 of control's and its mean near hits at least control's
  less 2.8 (a tenth of 28). Of the qualifying arms the one with fewer mean alarm frames is kept
  (a tie goes to the smaller number); an arm whose training-only overfit test fails or whose
  objective diverges does not qualify. Separately, round 6 passes the transfer limits if the
  kept arm's epoch picked by the retrain's order finds at least 23 of 28 near balls with an
  alarm on at most 5 of 56 frames.
- Fairport 06.06 was read by round 5 and its alarms chose this change, so any pass is a
  development reading; the validation games stay unread until a checkpoint is locked. Two of
  the 15 alarm frames are spare balls, which no change to the background term should be expected
  to remove. All three arms run on the same GPU. Control is not a bit-for-bit repeat of round 5's
  (other arm order, nondeterministic GPU kernels); the difference between the two gives a rough
  measure of run-to-run noise and is reported.
- Replicate, declared as a confirmation only (it did not enter the rule): if an arm was kept,
  the same arm would be trained once more on a second GPU (a GTX 1060) with different seeds.
  Withdrawn on 2026-12-10 while round 6 was running, before any arm with a larger budget had
  started: that GPU went to other work. No replicate runs.

**Round 6 result (2026-12-10, job 060g): not kept. A larger background budget did not lower the
alarms.** Both larger budgets had more mean alarm frames than control (9.3 and 11.1 against 7.9),
by less than two runs of the control recipe differ. All three arms started from the same
initial model, passed the overfit test and did not diverge (about 36 minutes per full stage).

| Arm (K) | mean near hits, last 8 | mean alarm frames, last 8 | qualifies | epoch by the retrain's order | that epoch: near, alarm frames |
|---|---|---|---|---|---|
| 32 (control) | 22.9 | 7.9 | (control) | 24 | 23, 6 |
| 128 | 23.5 | 9.3 | no | 22 | 23, 5 (within the limits) |
| 512 | 23.8 | 11.1 | no | 18 | 24, 13 |

- No arm qualifies: each needed at most 5.9 mean alarm frames (0.75 of control's 7.9), and both
  are above control's mean. Round 6 does not pass the transfer limits.
- At a single epoch, 128 stays within the limits at epochs 16 and 22, with 23 of 28 near balls
  and 5 alarm frames. Its own mean is worse than control's, and Fairport 06.06 both picks that
  epoch and scores it, so this is not evidence for the change.
- Noise: this control repeats round 5's control except for arm order and GPU nondeterminism.
  Round 5's control had means of 23.9 near hits and 12.1 alarm frames; this one has 22.9 and 7.9.
  A difference of about 4 alarm frames between two runs of the same recipe is larger than any arm
  effect measured in rounds 5 and 6.
- Over the last 12 epochs, alarm frames change by up to 8 from one epoch to the next in control
  and 128, and by up to 4 in 512. One run's last-8 mean is too noisy to separate an effect of a
  few frames out of 56 transfer frames.
- On their own training frames, all arms finish at 121 to 123 of 160 near hits, with 17 to 21
  alarm frames of 472. The extra background cells barely changed what the model fits.
- Nothing was promoted; neither validation game was read.

---

## EXP-DEV-9: what the RTX 4070 laptop does with B's detection and 008c's propose (2026-12-06)

**Question:** JARED-LAPTOP became the primary GPU worker (FLEET.md §8). How fast does it run
B's tiled ONNX detection (TF32 on and off) and the clean-label propose at 008c's settings,
what limits it, and does it hold its clocks over a sustained run?

**Method.** One queued job, `training/worker/sc_worker/m4070_measure.ps1`:
- **Code and environment:** P 8db85f72, by git archive with a REVISION file. The venv has the
  server cleanlab venv's pins, less sam2.
- **Inputs:** each checked by sha256 (B.onnx 0207b0c1…, checkpoint_best_ema.pth dd4b2c01…, the
  calibration clip 8479b50c…).
- **Steps:** a GPU smoke test; `gpu_stage_bench detect` on the 120 s calibration clip with ORT
  defaults (TF32 on), then with `use_tf32=0`; then `gpu_stage_bench profile` around 400
  active frames of Fairport 05.30, with `clean_label_proposals propose` at b_arm's
  DETECT_ARGS (rfdetr Small, --no-tf32, software decode, tile 560, overlap 64, batch 8,
  stride 4, floor 0.05, top-k 20).
- **Load:** nvidia-smi logged temperature, SM clock, power, utilisation and throttle reasons
  every 5 s throughout.
- **Conditions:** Lenovo power mode as found (GameZone smart-fan mode 2), on AC, Jared
  signed in, Docker off.
- **Results:** `\\server\training\deploy\results\m4070`.

**Result.** The device string is `NVIDIA GeForce RTX 4070 Laptop GPU` (cc 8.9, driver
591.66). A warm fp32 matmul ran at 9.5 TFLOPS. All four steps exited 0.

| Step | s per frame | Inference | Tile prep | Decode, serial | GPU busy | GPU W | RSS |
|---|---|---|---|---|---|---|---|
| B detect, TF32 on (595 detected frames) | 1.444 | 0.637 (13.6 ms/tile p50) | 0.424 | 0.384 | 37% | 35 | 1.0 GB |
| B detect, TF32 off | 1.454 | 0.659 (14.4 ms/tile p50) | 0.417 | 0.378 | 44% | 55 | 1.0 GB |
| Propose, 008c settings (400 frames) | 0.60 (~13.3 ms/tile) | – | – | – | 76% | 71 | 1.7–2.5 GB |

- **B detection is CPU-bound here.**
  - Per-tile inference matches FORTNITE-OP's 3060 Ti (13.6 ms there too).
  - Tile prep and decode take about twice as long as on F-OP's 5800X (0.22 s each there), so
    the frame takes 1.44 s against F-OP's 1.08.
  - TF32 barely changes the time, because the GPU is waiting.
  - So the CPU-side levers (EXP-DEV-8's prep overlap, the decode overlap, tile batching) pay
    off more on this machine than on F-OP.
- **Propose** keeps the GPU 76% busy and uses 8.6 of the 16 CPU threads (software 8K decode).
- **Candidates are device-specific**, as the device-consistency rule expects: 11,885 rows here
  (sha 879f40d7 TF32 on, 72c5711c TF32 off) against F-OP's 11,886 (f813bbd9).
- **Thermals.** Over 33 min of sustained load, the GPU ran at 42–70 °C (median 57) with no
  thermal throttling. But in 139 of 293 busy samples it was held by its software power cap:
  - power median 52 W, max 94 W;
  - SM clock median 2415 MHz overall and 1785 MHz under propose (min 1560).
- **Stalls.** Two earlier runs (001, 002) sat idle for 8–9 min. Neither repeated after Windows
  updates and a reboot; the cause was not established.

**Conclusion.** The laptop runs 008c's propose at 0.60 s per frame and is fit to be the
primary GPU worker. For B's detection the CPU is the limit, not the GPU. The power cap is
the other open lever: Mark approved Lenovo Performance mode on AC (2026-12-06), and the same
job re-runs under it before any result declares this device.

---

## EXP-DEV-7: where B's ONNX detection time goes on FORTNITE-OP, and what TF32 changes (pre-declared 2026-12-06, before any run)

**Why.** B.onnx through the product `ball_detect` (the gate's ONNX path) ran 1.595 s per detected
frame on the RTX 3060 Ti (Orchestrator's calibration, 2026-12-06, Defender scanning for part of
it), against about 2.9 s on the GTX 1060 in gate item 009. An Ampere card is usually much more
than 1.8x a Pascal one, so before proposing any speed lever we measure where the time goes. The
ball-in-frame development runs (about 88,000 detected frames) are the first consumer.

**ONNX Runtime turns TF32 on by default on Ampere and later** (CUDA provider option
`use_tf32`, default 1, in ORT's documentation). So B.onnx at "CUDA defaults" is TF32 on the
3060 Ti and plain fp32 on the 1060, which has no TF32. This run also measures what that costs
in speed and how far it moves the candidates.

**Machine and code, fixed before the run.**
- FORTNITE-OP: RTX 3060 Ti 8 GB, Ryzen 7 5800X, `C:\Python313`, onnxruntime-gpu 1.24.4.
- The detection code is `D:\opstage\repo_bif` at e6373245 (`experiment/clean-ball-labels`),
  the code the development runs use. It predates #278, so it decodes serially in the loop and
  converts every frame to BGR.
- The tool is `training/tools/gpu_stage_bench.py` from this PR, run by path with the sha256
  recorded. It calls the product's `detect_video_candidates` unchanged and only times it.

**Fixture.** The calibration clip: Sullivan 06.06 seg03, first 120 s (`calib_seg03_first120s.mp4`,
sha256 8479b50c…, 2,380 frames, 595 detected at stride 4), its game.json's field polygon,
and B.onnx (sha256 0207b0c1…). Step defaults otherwise, as the calibration ran.

**Runs, in this order, in one job:**
- A: CUDA provider defaults (TF32 on);
- B: `use_tf32=0`, everything else the same;
- then `gpu_stage_bench compare A B` at the gate steward's drop-in bar: the same candidate set
  above 0.05 in every frame, the same top-1, a max score difference of at most 1e-3.

**Measured, per detected frame:**
- `inference` (`session.run`, 45 tiles per frame for B);
- `detect_other` (tile resize and normalisation, decoding the rows, NMS);
- `outside_detect` (the serial decode and BGR conversion of 4 frames).

The load profile, sampled each second, is GPU utilisation, VRAM, SM clock, power,
temperature, the process tree's CPU cores and RSS, system CPU and available RAM. Defender's
state is recorded before the job starts.

**What it decides (no result exists yet).**
- **Decode dominates (`outside_detect` the largest share):** the first lever is #278's
  decode thread for B's path.
- **Inference dominates at low GPU utilisation:** the next measurements are per-call
  overhead and tile batching.
- **Inference dominates at high GPU utilisation:** the next measurements are reduced
  precision (fp16 or TensorRT), each as a declared arm.
- **TF32 off is much slower, and A and B fail the bar:** F-OP runs at default settings are
  not the same measurement as the 1060's. Any F-OP result that must be comparable with the
  gate then needs `use_tf32=0`.

These are timing and comparison numbers. They feed no gate, selector or release choice.

### Result (run 2026-12-06 15:18-15:41, queue job `090_bench_calib_tf32`)

Both runs went through the CUDA provider; there was no fallback. Defender was idle before the
start (MsMpEng 0.003 cores; its full scan ended earlier that day). Results and their hashes are
on the server at `D:\training_data\deploy\results\bench_090` (`done.json`).

Seconds per detected frame, 595 detected frames (2,380 decoded):

| | A: CUDA defaults (TF32 on) | B: `use_tf32=0` |
|---|---|---|
| total | **1.078** | 1.259 |
| inference (45 `session.run` calls) | 0.639 (13.6 ms per call, p50) | 0.792 (17.5 ms) |
| rest of `detect` (tile resize and normalise, rows, NMS) | 0.218 | 0.239 |
| outside `detect` (serial decode and BGR conversion of 4 frames) | 0.222 | 0.228 |
| GPU utilisation, median (p90) | 68% (75%) | 75% (79%) |
| VRAM, median | 2.2 of 8 GB | |
| power, SM clock | 130 W, 1,995 MHz | |
| process: cores used, median (max); RSS | 1.4 (2.0) of 16; 1.1 GB | |
| system CPU, median | 17% | |

- **The calibration's 1.595 s was mostly Defender.** The same clip, model and code ran at
  1.078 s with Defender idle.
- **Where the time goes:** 41% of each frame is CPU work done in series while the GPU waits
  (0.22 s decode plus 0.22 s tile preparation), and the CPU is nearly idle (1.4 cores of 16).
  Overlapping that work with inference has a ceiling near 0.64 s per frame, about 1.7x.
  Inference itself runs at 68% GPU utilisation in 45 small calls per frame.
- **TF32 is 1.24x on inference, 1.17x end to end.**
- **TF32 does not pass the drop-in bar.** 283 of 595 frames differ:
  - 270 of 11,746 paired rows above 0.05 differ in score by more than 1e-3 (max 0.0079; median
    0.00013);
  - 140 of A's rows have no B row within 0.5 px. The nearest B row is within 2 px for 35, 5 px
    for 19 more, 20 px for 57 more, and further for 29; 11 of the 140 score under 0.06. The
    cause (the cross-tile merge or the top-20 cut picking a different row) is not established;
  - one frame changes its count.
- **The top-1 is identical in every frame:** the same position to the pixel, and a score
  within 0.003.

**Conclusion.** On FORTNITE-OP, the CUDA provider's default (TF32) is not the same measurement
as the 1060's fp32. Any F-OP run that is compared with the gate's runs needs `use_tf32=0`, or
declares TF32 as its own precision. The Orchestrator rules for the ball-in-frame runs.

The next lever is overlap, which should not change a single row: decode on its own thread (#278
is not in B's pinned code) and tile preparation beside inference. Precision (fp16, TensorRT) and
tile batching come after it, each as a declared arm measured against this bar.

---

## EXP-DEV-2: what a customer install runs ball detection on, and what each GPU runtime would cost (2026-12-04)

**Question:** with the onnxruntime the Windows installer ships, where does `ball_detect` run on a
customer PC, and what would each way of shipping a GPU runtime cost (installer size, speed)?
EXP-DEV-1 (branch `experiment/clean-ball-labels`) measured the candidate detectors per device;
this experiment measures the shipped runtime.

**What ships.** Unpacked `SoccerCamSetup.exe` from the CI build of main (run 47427024284,
`7z x`). `_internal/onnxruntime/capi/` contains onnxruntime 1.24.4 with:
- `onnxruntime.dll` 15 MB;
- `onnxruntime_providers_cuda.dll` 313 MB;
- `onnxruntime_providers_tensorrt.dll` 1 MB.

It has no CUDA runtime, cuBLAS, cuFFT or cuDNN DLLs, and no `DirectML.dll`. In a venv with only
the product's dependencies (the same DLL set), creating a session with
`["CUDAExecutionProvider", "CPUExecutionProvider"]` logs
`onnxruntime_providers_cuda.dll ... depends on "cublasLt64_12.dll" which is missing` and returns
`get_providers() == ["CPUExecutionProvider"]`. That held on this laptop (Iris Xe, no NVIDIA) and on
the GPU server (GTX 1060, driver 566.14, no CUDA on PATH).

**Real runs of the product step.** Clip: 200 frames of 8K Reolink footage (the
`tiny__h1.mp4` smoke clip, Spencerport away game), stride 4 = 50 detected frames, hn4 heatmap
model, the game's human-set polygon, `ball_detect` with `model_path` and `device="cuda:0"`.
The step ran through this inline driver (not committed):

```python
# python drive.py CLIP MODEL GAME_JSON WORK_DIR cuda:0
import asyncio, json, sys
from pathlib import Path
from video_grouper.pipeline.base import StepContext
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps.ball_detect import BallDetectStep, BallDetectStepConfig
clip, model, game_json, work, device = sys.argv[1:6]; work = Path(work); work.mkdir()
(work / "field.json").write_text(json.dumps({"polygon": json.load(open(game_json))["field_polygon"]}))
alerts = []
async def notify(title, msg): alerts.append(title); return True
async def main():
    m = PipelineManifest.load_or_init(work, clip, str(work / "out.mp4"))
    m.put("field_polygon_path", str(work / "field.json"))
    ctx = StepContext(group_dir=work, team_name=None, storage_path=work, notify=notify)
    await BallDetectStep(BallDetectStepConfig(model_path=model, device=device)).run(m, ctx)
asyncio.run(main())
print(json.load(open(work / "detections.json"))["model"]["execution"], alerts)
```

| case | environment | placement | s per detected frame |
|---|---|---|---|
| GPU OK, CUDA | GTX 1060 server, product venv, `torch\lib` (CUDA 12.6, cuDNN 9.10) prepended to PATH; GPU shared at 100% with another job | 156 nodes on CUDA, no alert | 2.37 |
| GPU OK, DirectML | i7-1270P laptop, Iris Xe, product deps + onnxruntime-directml 1.24.4 | 96 nodes on DirectML, no alert | 4.9 |
| as installed | GTX 1060 server, no CUDA DLLs on PATH (ball-gate smoke run via `run_pipeline_chain`, same clip and model; CPU i5-7600K) | CUDA dropped, CPU | 8.7 |
| as installed | i7-1270P laptop, product venv | CUDA dropped; 136 nodes on CPU, 72 of them Conv/ConvTranspose | 26.2 (26.8 in a first run) |

As installed, the NTFY alert and the dashboard record were written at the first detected frame
(23 s into the run).

**Per-tile model time on the GTX 1060.** One 3x1552x2560 tile (the product's tile size on an 8K
band), 2 warm-up runs then the median of 8, GPU shared at 100% with another job:

```python
import sys, time, numpy as np, onnxruntime as ort
s = ort.InferenceSession(sys.argv[1], providers=[sys.argv[2], "CPUExecutionProvider"])
x = np.random.rand(1, 3, 1552, 2560).astype(np.float32); n = s.get_inputs()[0].name
for _ in range(2): s.run(None, {n: x})
ts = [(t := time.perf_counter(), s.run(None, {n: x}), time.perf_counter() - t)[2] for _ in range(8)]
print(s.get_providers(), np.median(ts))
```

| provider | venv | s per tile |
|---|---|---|
| CUDA | product venv + `torch\lib` on PATH | 0.286 |
| DirectML | onnxruntime-directml 1.24.4 + numpy | 0.487 |
| CPU (i5-7600K) | product venv | 2.436 |

**Package sizes** (Windows wheels for cp313, DLLs only):
- CUDA bundle, 1.91 GB uncompressed:
  - nvidia-cublas-cu12 12.9.2.10: 772 MB (cublasLt64_12 669 MB);
  - nvidia-cudnn-cu12 9.5.1.17: 849 MB;
  - nvidia-cufft-cu12 11.4.1.4: 287 MB;
  - nvidia-cuda-runtime-cu12 12.9.79: 1 MB.
- The same CUDA DLLs compressed: 1.32 GB with deflate (as stored in the wheels), 931 MB with
  `7z -m0=lzma2 -mx=5 -md=64m`.
- onnxruntime-directml 1.24.4: 66 MB of DLLs, including DirectML.dll at 19 MB.
- openvino 2026.5.0: 236 MB (83 MB deflated).
- onnxruntime-openvino 1.24.1: 35 MB.

**Conclusion.** Every customer install runs ball detection on the CPU. On the same machine
that is 3.7x slower than CUDA (GTX 1060 server: 8.7 against 2.37 s per detected frame) and 5.3x
slower than DirectML (Iris Xe laptop: 26.2 against 4.9). DirectML ran the product step with its
default 2560-wide tiles on the Iris Xe: 4.9 s per detected frame, against 7.67 s at 1024-wide tiles
in EXP-DEV-1. On the 1060 DirectML takes 1.7x CUDA's time per tile and is still 5x faster than
the CPU. The options and their trade-offs are the pending DECISIONS entry of 2026-12-04.

---

## EXP-FO-01: field outline v3 trained on human-set polygons only, with no-field frames — beats v2 on every held-out placement (2026-12-03)

**Question:** can the field-outline model be trained from Mark's hand-set field polygons alone,
with no model's output anywhere in the labels, and match or beat v2 on placements neither model
trained on?

**Label lineage (checked from the data).** v2's 2,278 training labels were all labels from a
reference model, generated 2026-06-14; none of the human polygons were used. The human polygons
are the 10-point `field_polygon` in each game's `game.json` with source `human` (38 outlines set
in April 2026) or `human_field_edit` (39 saves from the field editor, July 2026). Some editor
saves started from an automatic outline, which Mark then corrected by hand; where the starting
outline was recorded, every point had been moved. The saved polygon is what is used here.

**Data.** `training.cli.generate_field_outline_labels` reads those polygons from the registry's
games. It excludes `camera__` recordings, registry-excluded games, processed (not raw) video,
polygons noted as excluded, and anything that is not exactly 10 points. 60 games remain. 30
frames are sampled per game. Frames whose camera pose differs from the game's typical frame
(setup and teardown: walls, a car, a re-aimed camera) are dropped by a gradient-similarity check
(similarity to the medoid frame < 0.6), which removed 57 frames. That leaves 1,743 field frames.
Labels are the polygon's 10 points with a per-point score of 1 inside the frame and 0 outside.

**No-field frames.** The first v3 run (no-field frames absent) passed the runtime gate on every
frame from recordings with no pitch in view (rooms, walls), where v2 passed none. So 16 frames
were sampled from each of 13 recordings with no pitch in view, all scores 0. Two samples of a
one-second clip got the same file name, so 207 distinct frames were written. Every one was checked
on contact sheets. 22 were rejected and moved aside with reasons
(`review_rejected/rejected.json` in the dataset): 16 (8 each) from two recordings that show a real
outdoor game, 4 showing an indoor futsal court, and 2 with a TV showing a match. That leaves 185
no-field frames. (The label builder now gives such same-second samples distinct names.)

**Split.** Placements are clustered by team and venue only (`--no-iou-merge`; IoU merging chained
unrelated venues into one 622-frame test set). Test: 6 field placements v2 never trained on
(heat Chili 2024-06-20, heat Chili Vortex 2026-05-27, heat Irondequoit 2026-06-04, flash RNYFC
MLS Next 2024-10-04, flash Hershey 2024-05-25, flash Saratoga 2025-05-03) plus 2 no-field
recordings. Train 1,554 / val 165 / test 209 frames (177 field + 32 no-field).

**Training.** ResNet18 from torchvision's ImageNet weights; v2 not used for weights or labels.
100 epochs max, patience 15. The checkpoint is chosen by the fewest no-field gate passes on
validation, then the lowest pixel error. Best epoch 29 of 44.

**Result** (held-out test, `training.cli.eval_field_outline`; JSON: `F:/training_checkpoints/field_outline/v3/run_field_outline_v3_neg/eval_heldout.json`,
the exported ONNX in `eval_heldout_onnx.json`; the first run in `.../run_field_outline_v3_without_no_field/eval_heldout.json`):

| model | px mean | px median | px p95 | IoU | IoU ≥ 0.90 | gate pass (field) | gate pass (no field) |
|---|---|---|---|---|---|---|---|
| **v3 (with no-field frames)** | **19.2** | **16.5** | **40.8** | **0.897** | **0.66** | **1.00** | **0.00** |
| v3 without no-field frames | 23.6 | 22.0 | 45.3 | 0.876 | 0.35 | 1.00 | 1.00 |
| v2 | 54.2 | 25.0 | 192.8 | 0.814 | 0.00 | 0.69 | 0.00 |

Pixel error is in 768x384 model space over points inside the frame; the gate is at least 6 of
10 points scoring ≥ 0.5. v3 has the lowest pixel error on all 6 field placements (13.1–23.5 px
against v2's 44.2–69.2). Its IoU is above v2's on all six and within 0.015 of the first v3 run on
the two where that run is higher. v2's error is concentrated on near-sideline points 1 and 3
(190 and 165 px): it places them close to the corners, so its near edge cuts across the field.
v2's gate fails on most Saratoga and RNYFC frames.

The exported ONNX keeps v2's interface (fp16 input `[1,3,384,768]`, `keypoints [1,10,2]`,
`scores [1,10]`). It passes `export_field_outline --check`: the signature, the drop-in through
`field_detector` on 20 frames, and parity with the checkpoint at 0.24 px maximum. Its held-out
numbers equal the checkpoint's.

**Conclusion:** v3 replaces v2. Human-set polygons are enough, and frames with no pitch are what
teach the gate to refuse a frame without a field.


## EXP-ENC-15: how high the recorder can go, and for how long — 35 Mbps is the default; no rate was free of missing frames (2026-11-29)

**Question:** EXP-ENC-14 recorded two minutes at 30 Mbps. What is the highest rate the camera can
record at for the length of a game, with the one-minute rollover running, and lose no frames?

**Setup:** build 4928 for the measurements, build 4931 at the end. Rate set with `setevbr` as in
EXP-ENC-14, with the minimum and "still" QP at 8 so that the still room demanded the full rate.
Each finished file was read from the card over HTTP and its video timing table (`stts`) parsed: a
frame is counted **missing** where a sample lasts 100 ms instead of 50. Kernel `size not enough`
messages were counted throughout and were zero in every run below.

**Result 1 — two-minute recordings, no rollover (override helper):**

| asked | recorded | missing frames |
|---|---|---|
| 30 Mbps | 30.03 | 0 |
| 35 | 35.03 | 0 |
| 40 | 40.01 | 0 |
| 45 | 45.01 | 0 (run twice) |
| 47.5 | | 2 |
| 50 | | 1 (run twice) |
| 60 | 59.93 | some (100 ms gaps) |

So the frame loss EXP-ENC-14 saw at 40 and 50 Mbps was in the live-view path, not the encoder or
the recorder: the same rates record. 45 was taken as the ceiling to test for longer.

**Result 2 — 88 minutes with rollover.** The camera was made to record through its own recording
daemon, as at a field (a router address that does not exist put in `home_macs.txt`, so the daemon
decided it was away), rolling a segment every 60 s. 84 segments, 86.8 minutes of video, 23.5 GB.
The rate was changed during the run. Counted by the rate each segment was actually recorded at:

| rate | segments | minutes | frames | missing | per minute |
|---|---|---|---|---|---|
| 45 Mbps | 22 | 23.9 | 28,725 | 9, in 8 segments | 0.38 |
| 40 | 8 | 8.1 | 9,746 | 5, in 4 segments | 0.62 |
| 35 | 34 | 34.5 | 41,397 | 2, in 2 segments | 0.06 |
| 30 | 8 | 8.1 | 9,774 | 0 | 0 |
| 20.97 (same command) | 6 | 6.0 | about 7,250 | 0 | 0 |

Every missing frame was a single one, in the middle of a segment (frame 500 to 1100 of about 1200),
never at a rollover. Rollovers did not reset the rate control. Two rollovers did not split (two
segments of about two minutes). Six more segments span a change of rate or the reset below: four
had no missing frame, one (the last at 20.97, during which the rate was changed) had 2, and one is
the reset. The segment straight after the change from 20.97 to 30 recorded 10.2 Mbps and the next
30.2; not explained.

**Result 3 — the camera's application put its own rate back once, by itself.** At 65.8 minutes
the rate-control row read the stock values again. The segment that covers it lost 19 frames
(about a second) and recorded at 11.9 Mbps until the rate was set again. The last lines of the
kernel log were the sensor interface being switched off and on and the exposure settling, which is
what a day/night switch looks like, and it was dusk; the log has no timestamps, so that is not
established. Whatever the cause, it answers the question EXP-ENC-14 left open: the rate has to be
watched and set again, not set once.

**Result 4 — missing frames are not peculiar to the higher rates.** Recordings already on the
card from 2026-08-22, made at the camera's own rate control on a quiet scene (1.2 Mbps): 4 single
missing frames in 15 minutes (0.27 a minute). Two one-minute recordings at 35 Mbps on build 4931
at the end of the day: one with none missing, one with 3 (at 14.5 s, 42.8 s and 60.4 s). All the
35 Mbps recordings of the day together: 5 missing in 38.5 minutes (0.13 a minute); 40 and 45
together: 14 in 38 minutes (0.37). **No rate tested, the camera's own included, recorded for long
with no frame missing.** What can be said is that at 30 and 35 the loss is no higher than in that
one sample at the camera's own rate, and at 40 and 45 it is about three times higher than at 35.
One more file from 2026-08-22 is a warning about all of these numbers: two minutes at 20.7 Mbps,
the camera's own rate control at its cap (scene not known), with 26 frames missing, 19.8 fps
overall. That is twenty times worse than anything measured here on a still room, so the still-room
figures may not carry over to a scene that really fills the rate. The rates were run one
after another, not interleaved, so a cause that came and went with the time of day is not ruled
out. What drops the frame is not known: the kernel logs nothing.

**Result 5 — a defect in the recording daemon, found on the way.** After the daemon deleted a
recording made at home it also removed that day's folder (`rmdir`). The camera's recorder does not
create the folder again: with recording switched on it then wrote nothing, with no error anywhere,
until the folder existed again or the camera rebooted. A camera that starts cold at a field is not
affected (the recorder makes the folder at its first recording after boot); one that was at home
and is then carried, powered, to a field on the same day would have recorded nothing.

**What was built from this (build 4931):**
- `S39_Bitrate`: 35 Mbps while the recording daemon says the camera is recording, the camera's
  own rate otherwise; settable 21 to 45 with a file on the card. It checks every 20 s and sets
  the rate again if the application has put its own back (Result 3).
- `S99_NetState`: the day's folder is left in place (Result 5), and `home_macs.txt` now adds to
  the routers baked into the build instead of replacing them.

**Checked on the camera:**
- `S39_Bitrate`, run from `/tmp` on build 4928 through a real recording started by the daemon:
  untouched at home; 35 Mbps in the encoder 12 s after recording started; set again 20 s after
  the application was made to reset it (`SetEnc`); a new rate in the file applied in 20 s; the
  application's rate back 4 s after recording stopped. **The first two runs failed and showed two
  faults the offline test had passed**: the kernel's table has stray carriage returns in front of
  the row for the main stream, so the script could not read it at all; and the table shows the old
  rate for up to 0.15 s after a write, so an immediate read-back reported a failure that was not
  one. Both are fixed, and the test's model of the table now reproduces both.
- Build 4931 after the flash: the installed script has the md5 of the source and is running; at
  home the encoder is at the stock values and nothing is recorded. The installed script, run as a
  second copy against a stand-in for the daemon's log, took the real encoder to 35 Mbps, then to
  30 with a quantiser floor of 22 from a file, then back.
- `home_macs.txt` holding only an address that is not this network's: the camera stayed home and
  did not record for 100 s (on 4928 the same file started a recording within 30 s).
- Two 45-second recordings one after the other with a home clean-up between them and no reboot:
  both wrote a file, and the day's folder was still there, empty, after each clean-up.
- A one-minute recording at 35 Mbps made on 4931: 34.95 Mbps, 1220 frames, decodes in ffmpeg
  with no error (H.265 Main, level 5.0 as declared).

**Limits, all real:**
- Still a still room forced to demand bits. On a game the encoder sits at QP 34 to 35 at the
  stock cap; with `min_qp` at its default of 25 the rate at home is 1 to 2 Mbps, so nothing here
  shows what `S39_Bitrate`'s exact command (floor 25, still QP 32) delivers on a pitch, only that
  the encoder accepts it. Whether 35 Mbps improves the far side of a pitch is not measured.
- Recording through the daemon cannot be started at home on 4931 (that is the point of the
  `home_macs.txt` change), so on 4931 the installed script was driven by a stand-in signal, and by
  the real daemon only as the same file on 4928.
- Frame loss: small counts. 2 in 34.5 minutes and 3 in 1 minute are both 35 Mbps.
- The stream declares H.265 level 5.0, Main tier, whose bitrate limit is 25 Mbps. Above that the
  file is outside what it declares. ffmpeg decodes it; no other player was tried.
- The live view loses frames above about 35 Mbps (EXP-ENC-14) while the recording does not.
- At 35 Mbps an hour is 15.8 GB against 9.4 at the stock limit.

**Camera left:** build 4931, at home, not recording, rate control at the application's values
(verified), no override flag, no `home_macs.txt`, every test clip removed by the recording daemon.

## EXP-ENC-14: the main stream above the 20.97 Mbps cap — clean to 35 Mbps, the recorder keeps up at 30, the QP floor moves (2026-11-29)

**Hypothesis:** the 20.97 Mbps ceiling is enforced only in the camera's app (EXP-ENC-06), so the
kernel's own rate-control command can run the main stream above it, at a chosen rate, with nothing
dropped, and the recorder will write it.

**Setup:** build 4928, nothing flashed for this. `setevbr` through `/proc/hdal/venc/cmd`, with
`FrameRate=20000` (thousandths) and the byte rate varied:
`vdoenc setevbr 0 1 0 <ByteRate> 20000 40 20 35 <MinQP> 51 35 <MinQP> 51 0 10 -2 50 30 <StillQP> <StillQP> <StillQP>`.
The television was off, so the scene was the still room, which needs 2.7 Mbps at the stock
settings. Demand was forced instead by lowering the minimum and "still" QP from 25 and 32 to 8
(to 4 for the last run), so that at every rate asked the byte rate, not the QP floor, was the
limit. Each run: write the command, wait 12 s, copy 120 s of the live main stream over RTSP
(`verify/stream_quality.py`), count packets, read slice QPs, count `size not enough` in `dmesg`.

**Result 1 — the rate asked is the rate delivered, up to 35 Mbps:**

| asked | delivered | frames in 120 s | longest gap | gaps over 150 ms | mean P QP | kernel drop messages |
|---|---|---|---|---|---|---|
| stock rate control | 2.73 Mbps | 2401 | 84 ms | 0 | 28 | 0 |
| 20.97 Mbps | 20.97 | 2400 | 131 ms | 0 | 17.8 | 0 |
| 26.21 Mbps | 26.21 | 2400 | 133 ms | 0 | 16.5 | 0 |
| 30.00 Mbps | 29.99 | 2399 | 151 ms | 1 | 15.7 | 0 |
| 35.00 Mbps | 34.99 | 2400 | 170 ms | 6 | 15.2 | 0 |
| 40.00 Mbps | 39.90 | 2394 | 197 ms | 43 | 14.2 | 0 |
| 50.00 Mbps | 33.88 | 1601 (13.3 fps) | 2084 ms | 95 | 12.7 | 0 |

Up to 35 Mbps every frame arrives. At 40 six frames in 2400 are missing and delivery is uneven;
at 50 a third of the frames are gone and keyframes arrive irregularly. The kernel logged no
`size not enough, drop frame` at any rate, so the losses at 40 and 50 are not the output ring
overflowing as EXP-ENC-06 expected, or not logged as that. Where they happen (the streaming server,
the 100 Mbit link, the CPU) was not found. This is the live-stream path; the recorder was tried
at 30 only.

**Result 2 — the QP floor moves.** With `MinQP` 8 the stream ran at QP 13 to 18, against a stock
floor of 25. The table in `/proc/vencrc/info` shows the new limits (`8/35/51`).

**Result 3 — the recorder keeps up at 30 Mbps.** With the rate at 30 Mbps the camera was made to
record at home for two minutes (the override helper in `camsh.py`, then `SetRecV20`). The file grew
by 75 MB every 20 s. The finished main-stream file: 455.7 MB, **30.03 Mbps, 20.00 fps, 2422 frames
in 121.1 s, longest gap 51 ms, a keyframe every 40 frames, audio present, decodes without an
error.** Starting and stopping the recording did not touch the rate control: the row in
`/proc/vencrc/info` read the same before, during and after. No kernel drop messages.

**Result 4 — what the command leaves changed, and how to undo it.** After a `setevbr` write the
rate-control row differs from the app's in more than the fields the command names: the mode reads
`EVBR(m)` instead of `EVBR(s)`, the still-QP offset `(-4)` becomes `(0)`, `bt` goes from 2 to 0 and
the maximum frame size from 3145728 to 0. None of that caused anything visible in these runs.
Undo, as in EXP-ENC-09: `SetEnc` with `bitRate=10240`, then `bitRate=20480`; the row then read
`EVBR(s) … 41943040 25/35/51 25/35/51 … 32/32/32(-4) … 2 3145728`, the app's own values.

**Conclusion:** the hypothesis holds to 35 Mbps on the live stream and to 30 Mbps through the
recorder. More bitrate is available with no patch to the camera's app: a root-filesystem script
that issues this command when recording starts (and re-issues it when the app rebuilds the encode
path) would do it. The app patch that raises the provisioned rate (lever 4, route 2 in
`FAR_FIELD_BITS.md`) is not needed to get there. At 30 Mbps a recording takes 13.5 GB an hour
against 9.4 today.

**Limits, all real:**
- The scene was a still room forced to demand bits with a QP floor of 8. A game does not look
  like that: there the stream sits at QP 34 to 35 at the cap, and what 30 Mbps does to the far side
  of a pitch was not measured. The rule of thumb (bitrate doubles per 6 QP) says about 3 QP.
- Two minutes per rate, one recording of two minutes. Nothing here shows an hour.
- The recorder was tried at 30 Mbps only; whether it keeps up at 35 is not known.
- The camera did not roll segments during the recording (the recording daemon yields while the
  override is held), so rollover at the higher rate is untested.
- Whether the app re-applies its own rate control during a game (a day/night switch, a stream
  reconfiguration) is not known; the ROI daemon had to re-apply every five minutes for that reason.
- No picture comparison: the television was off.

**Camera left:** rate control back to the app's values and verified, recording off, the override
released, and the two test clips removed by the camera's own recording daemon when it resumed.

## EXP-ENC-13: telling a pitch from a blank scene — the outline must follow the picture; the colour rule was refusing real pitches (2026-11-28)

**Why:** EXP-ENC-12 left the detector accepting any still scene of one colour (a dark web page on
the camera; flat green and sky in a port of the code), which is why the game-start hook stayed off.
The two fixes on the table were "require a stronger colour" and "look again after installing".

**Hypothesis:** an outline the network reads off the picture moves when the picture is moved; an
outline it produces out of habit, for a frame with nothing in it, does not.

**Method:** three frames (10 %, 50 % and 90 % of the way through) from each of the 24 Reolink games
of 2026 on the NAS, all 7680×2160, saved as JPEG: 72 frames, 23 outdoor grounds and the blue dome.
Negatives: flat green, sky-blue and navy frames, a sky gradient with noise, three of the camera's
own snapshots of the room, and two of the camera looking at a television showing a pitch. Each
through `fieldroi`; then again with the 768×384 network input moved down 32 rows (180 frame rows,
top row repeated) and the far line's movement divided by 32 ("follow").

**Result 1 — follow separates them, with a thin margin at one ground:**

| | follow |
|---|---|
| 69 frames from 23 games | 0.78 – 1.59 (median 1.08) |
| 3 frames from the 2026-06-08 game at Hilton (turf stadium, the pitch crossed by football lines and numbers) | 0.53, 0.60, 0.65 |
| television showing a pitch, across a room | 0.17, 0.38 (offline); 0.34, 0.34, 0.39 (on the camera, below) |
| the room, television dark or showing a web page | 0.09, 0.12, 0.21 (offline); 0.00–0.07 and 0.34, 0.38 (on the camera) |
| flat green, sky-blue, navy; sky gradient | 0.00 |

Moving the input 64 rows instead separates worse (the dome falls to 0.56–0.62). The near line does
not follow where the pitch runs to the bottom of the frame (down to −0.35), so only the far line is
asked.

**Result 2 — a stronger colour line would have been wrong, and the existing one already was.** The
colour at the middle of the claimed field has a channel spread as low as 8 on real pitches. The
five-game sample behind "measured fields' spread 46 to 118" (EXP-ENC-12) was not representative.
The rule then in force (spread ≥ 24, "the middle must be a colour") refused 4 of the 72 real
frames: all three from the Hilton turf (R 124 G 124 B 113 in full sun: bleached artificial turf is
grey) and one of grass under a low sun with lens flare (R 109 G 116 B 95). At that ground the
detector would never have said yes.

**Result 3 — with the follow check in and the colour requirement out:** 72 of 72 game frames
accepted, 10 of 10 negatives refused (9 by the follow check, the noise frame by its keypoints).
Lowest share of the claimed field matching its own middle: 0.72 (the dome; the line is 0.60).
Run with the real binary, not a port.

**Result 4 — the detector's answer drifts over a game.** Between the three frames of one game the
far or near edge moved by more than 96 rows in 2 of 24 games (near edge by 240 rows in one, far
edge by 98 in another), and by 59–83 rows in five more. Whether the camera was touched or the
detector drifted with the light is not known. Across the 72 frames the far edge is at rows 124–567
and the near edge at 1293–2022.

**Changes made:**
- `fieldroi`: a third check, "the outline follows the picture" (`MIN_FOLLOW 0.45`, midway between
  0.38 and 0.53), run only on frames that passed the others, so an accepted frame now costs two
  passes of the network. The "must be a colour" requirement is removed; "60 % of the claimed field
  is the colour of its own middle" and "not too dark" stay. A pitch in black and white is now
  accepted, in the same place.
- `S38_FieldRoi`: it keeps looking while the recording runs — 180 s after bands go in, then every
  `relook_secs` (900). Field where the bands are: nothing changes. Field elsewhere: the old bands
  stay until one more look agrees, then are replaced in one step (Result 4 is why they stay). A
  look that tells nothing: once is ignored, twice running takes the bands off and starts over.
  With no bands it tries again every 300 s. It also refuses to run a detector whose files do not
  match the checksums beside them, and kills one that has not answered in 600 s.

**On the camera (build 4926, flashed the same evening):** the new binary on the card gives the PC's
answers: a Lakefront frame, rows 191..1417, follow 1.13; a Hilton turf frame, follow 0.53, in
158 s at `nice 19` with 92 MB still available (two passes of the network; a frame refused by an
earlier check stops after one, about 80 s).
The hook, switched on and triggered by hand, was looking at the television showing a dark navy web
page — the scene 4925 installed bands for in EXP-ENC-12. Five looks, three minutes apart, each
refused by the follow check (0.00, 0.05, 0.07, 0.05, 0.03); encoder left at stock after 14 min
45 s. A second session: three looks with the Lakefront clip fullscreen on the same television
(4925: bands in 166 s) were refused at 0.34, 0.34 and 0.39, and then, the clip stopped, two more
looks at the web page were refused at 0.38 and 0.34. So both of yesterday's false accepts are
refused on the hardware, **but the same web page scored 0.00–0.07 in one session and 0.34–0.38
in the next** (the page sat a little differently on the screen), and the highest non-pitch seen
is now 0.39, on the camera, against a line of 0.45 and a weakest real pitch of 0.53. What did
not run on hardware is the hook saying yes: at home nothing the camera sees is accepted now.

**Limits:** the negatives are few and none is an outdoor scene that is neither blank nor a pitch (a
car park, a hillside, the camera lying in the grass looking along it); the margin on either side of
0.45 is under 0.1 (0.06 below, 0.08 above), and one scene moved by 0.3 between sessions, so a
single look near the line means little — the hook's two agreeing looks and its re-looks are what
it rests on, and a wider margin (a second shift, or several averaged) is the obvious next thing
to try; the frames are decoded from recordings, not the camera's own snapshots; one
model, one camera. The threshold was chosen on the same frames it is reported on.

## EXP-ENC-12: how steady is the detector on a fixed camera — within 30 rows look to look (2026-11-28)

**Why:** the game-start hook (`S38_FieldRoi`) accepts a field only when two detections in a row
agree. "Agree" needs a number: wide enough for the detector's own jitter, far narrower than a
camera being moved.

**Method:** nine frames from each of two games with the camera fixed (Lakefront outdoors, the blue
dome), taken 5 s, 8 s and 150 s into three segments spread across the game. `fieldroi` on each;
its "field rows far..near" compared.

**Result:**

| game | far edge, all nine | near edge, all nine | largest change between looks 3 s to 2.5 min apart |
|---|---|---|---|
| Lakefront | 178–199 (21 rows) | 1400–1417 (17) | 16 far, 17 near |
| blue dome | 288–320 (32) | 1610–1691 (81) | 20 far, 30 near |

All 18 frames were accepted (dome colour share 0.72–0.75).

**Conclusion:** `AGREE_ROWS=96`: above everything measured, including the 81-row drift of the
dome's near edge across a whole game, and a fraction of what re-aiming the camera does (the field
moves by hundreds of rows). Two games, one camera position each; no data from a camera actually
being raised or turned.

**The hook, as built:** off by default (`auto=0`). With `auto=1`, when recording starts it turns
the bands off, waits `settle_secs` (60; Mark: the camera may not be fully extended or lined up
yet), then looks up to five times and installs the bands only when two looks in a row agree;
otherwise the encoder stays at stock. Bands go off again when recording stops, and at boot if the
last session left them on. `verify/test_fieldroi_hook.sh`: 26 checks, eight deliberate breakages
each caught, also run under the camera's busybox `ash`.

**On the camera (build 4925 flashed the same day), manual trigger at home:** the mechanics work.
Login with the credentials read from `S99_NetState`, snapshot, detector at 75 s per look, look 1
`387..1732`, look 2 `390..1735`, "agrees", bands installed 180 s after the trigger, `S37_RoiQp`
applied all three with matching kernel echoes; switched off again afterwards.

**But what it accepted was not a field.** The camera was looking at a TV showing a dark navy web
page. The detector returned an outline with scores 0.33–0.46 (the dome scores 0.30–0.45), the
middle colour was R 62 G 68 B 90 (spread 28, just over the 24 needed to count as a colour) and
95 % of the claimed rows matched it. Two looks at a still scene agree by construction. So the
three checks together — outline found, one dominant colour, two looks agree — establish "a still
scene dominated by one colour", not "a pitch". Harmless at home; at a game it matters in one
case: the camera sits still pointing somewhere else (on the ground, at the sky) for the three
minutes after the settle wait, gets bands for that, and is put up afterwards. Nothing re-checks
after the bands are installed. Not fixed. [Fixed the same day, differently from either candidate
below where colour is concerned: EXP-ENC-13.] Candidates: look again some minutes after installing and
redo the detection if the field has moved; require a stronger colour (measured fields: spread 46
to 118; needs the 23 archived games sampled before choosing a line).

**With a pitch on the TV (the Lakefront clip, fullscreen):** look 1 `196..1641`, look 2
`173..1636`, agreed, bands `0–480 / 480–992 / 992–1840` installed 166 s after the trigger and
applied. **With the picture shifted down by a third between look 1 and look 2** (standing in for
a camera moved mid-detection): look 1 `176..1623`, then looks 2–5 were all refused by the colour
check and the hook gave up with the encoder at stock, 8 minutes after the trigger. So look 1 was
never used alone, which is the point — but the path taken was "refused", not "two outlines that
differ"; that second path has only run in the offline test. The TV's picture of the pitch sits
right on the colour line (channel spread 23–25 against 24), so this setup cannot say more.

**Review, same day (four independent reviews before merge).** Two things bear on this entry.
(1) The gap is wider than a dark web page: run through a port of the detector, a flat green
frame, a flat sky-blue frame and a sky gradient are all accepted with bands (grey, black and
noise are refused). Reproduced with the real binary for flat green and pinned in
`verify/test_fieldroi.sh` as KNOWN GAP. A camera lying on grass or pointed at the sky is the
realistic case. (2) The hook as flashed in 4925 had defects of its own, now fixed in source and
tested (41 checks) but not on the camera: its bands stayed on if it was switched off or its
settings were rejected mid-game; it read the last "recording ENABLED" line even when that was
from before the last reboot; a trigger file left while it was off fired later. None of them
explains the false accept above, which is the detector's.

## EXP-ENC-11: the field-colour check reads the colour from the field — blue turf accepted (2026-11-28)

**Why:** `fieldroi` refused any frame whose claimed field rows were not mostly green. The indoor
dome is blue turf (`flash__2026.03.21_vs_Cuyahoga_Valley_SA_home`, same camera, full-size pitch),
so there it could only be used with the check switched off. Mark: no manual bypass; sample the
middle of the field and use that as the field's colour.

**Method:** the field's colour is the per-channel median of a patch in the middle of the claimed
field (middle 30 % of the width, middle 40 % of the rows). It must be a colour (brightest channel
>= 40, spread between channels >= 24). Then the share of the claimed rows (centre 70 % of the
width) within a tolerance of that colour, in channel shares r/(r+g+b), g/(r+g+b), must be >= 60 %.
Tolerance swept on four outdoor games, the dome, camera snapshots of a room, and blank frames;
each also with the outline deliberately moved (up 35 %, down 35 %, twice as tall).

**Result** (share of claimed rows in the field's colour):

| frame | middle colour (R,G,B) | tol 0.06, outline as found | tol 0.08, as found | tol 0.08, outline moved |
|---|---|---|---|---|
| Lakefront | 140,143,97 | 0.92 | 0.96 | 0.90–0.97 |
| Chili | 111,142,63 | 0.81 | 0.86 | 0.77–0.84 |
| Fairport | 89,95,47 | 0.76 | 0.86 | 0.70–0.79 |
| Niagara | 137,131,58 | 0.83 | 0.89 | 0.76–0.88 |
| blue dome | 26,60,144 | 0.64 | **0.75** | 0.47–0.63 |
| room, desk | 61,61,61 | refused: not a colour | | |
| room with a TV | 80,78,78 | refused: not a colour | | |
| grey / black / black-and-white game frame | | refused: not a colour | | |

Tolerance 0.08 chosen: the dome clears the 60 % line with margin (0.06 left it at 0.64).
`--min-green` is removed; nothing turns the check off. `verify/test_fieldroi.sh` now also requires
the reference frame in black and white to be refused for that reason, the old option to be an
error, and (given a fifth argument) a blue-turf frame to be accepted. On the camera (build 4924)
the new binary accepted the dome frame, wrote bands 112–592 / 592–1040 / 1040–1824, and the
daemon applied them; 79 s at `nice 19`.

**What the check is worth — less than it looks.** With the outline moved, the outdoor frames
still score 0.70–0.97: grass beyond the touchline and trees are the field's colour too, so the
check cannot tell a misplaced outline from a good one outdoors. (The old green-only check could not
either.) On the dome it can, because the surroundings are yellow. It also accepted yesterday's
camera snapshot of the TV showing a pitch (middle colour 125,160,172, share 0.64), which the
green-only check had refused. So it guards against "this is not a field at all" — a blank frame,
night vision, a room with no dominant colour — and nothing more.

**Not covered:** the dome is one frame, and the model's keypoint scores there are 0.30–0.45
against up to 0.87 outdoors; its far line was about 125 rows too low (the known direction, inside
the 200-row padding). A misplaced outline needs a different check — the obvious one is agreement
between two or three snapshots taken seconds apart — and that is not built. [Built the same
day as `S38_FieldRoi`, and it does not do this job: two looks at a still scene agree whether or
not the outline is right. EXP-ENC-12.]

**Also read, from the archive:** the one Reolink game on this dome pitch,
`flash__2026.03.21_vs_Cuyahoga_Valley_SA_home` (full-size pitch, same framing), ran at about
12.5 Mbps with slice QP 31–33, under the cap. The outdoor games above sit at the cap at QP
34–35. So a dome game is the less starved case; it is still the available winter test.

## EXP-ENC-10: which QP grading for field bands — three bands at -10/-6/-3 (2026-11-28)

**Hypothesis:** at the camera's fixed bitrate, bands graded by depth (strong far, weak near) put
more quality into the far field than one rectangle over the whole field, for the same cost outside.

**Method:** the first 2 s of the EXP-ENC-02 clip (Lakefront, segment 19:21; field rows 161–1473 by
its confirmed polygon). x265 `-preset fast`, CRF, keyint 40, no B-frames, cutree off, AQ on, windows
as ffmpeg `addroi` rows. For each layout the CRF is searched until the output is the camera's own
size for those 2 s (5,242,040 B, 20.97 Mbps) within 1.5 %, so a window cannot add bits. Luma PSNR
against the source in five full-width bands.

**Result** (PSNR-Y change against no window, dB):

| layout | CRF shift | above far line 0–127 | far 128–447 | mid 448–895 | near 896–1535 | foreground 1536–2159 |
|---|---|---|---|---|---|---|
| none (CRF 30.32) | — | 38.97 | 39.54 | 35.40 | 32.59 | 32.27 |
| one rectangle −6 over rows 128–1535 | +1.97 | −2.23 | +1.73 | +1.76 | +1.97 | −3.06 |
| two bands: 128–511 at −10, 512–1535 at −4 | +1.73 | −1.87 | +4.66 | +0.94 | +0.74 | −2.67 |
| **three bands −10 / −6 / −3** | +1.67 | −1.85 | **+4.70** | **+2.19** | +0.03 | −2.58 |
| three bands −12 / −8 / −4 | +2.18 | −2.33 | +5.37 | +2.93 | +0.09 | −3.32 |
| far band only, −10 | +0.55 | −0.59 | +5.88 | −0.73 | −0.84 | −0.86 |

**Conclusion:** hypothesis holds. Against the one rectangle, three bands at −10/−6/−3 give the far
band 3 dB more and the mid field 0.4 dB more, cost the foreground and the strip above the far line
slightly less, and leave the near field where it was with no window instead of +2 dB. Nothing on
the field gets worse than stock. On game footage a field window does buy something across the
field, unlike the TV scene of EXP-ENC-09, because here the foreground pays for it.

**Chosen default: `fieldroi --bands -10,-6,-3`.** Not −12/−8/−4, although it measures higher here:
the camera's rate control has a QP floor of 25, the stream runs near 34–35 and a field window pushes
that up about 2, so −10 already puts the far band at about 26. A stronger far delta would run into
the floor on the camera in a way x265 does not model. Far-only is the cheapest way to +5.9 dB in the
far band but makes the rest of the field slightly worse, which is not the brief.

**On the camera (build 4924), the same day:** the new `fieldroi` on the SD card read a real game
frame (a 7680x2160 JPEG of this game), wrote `win0=0,0,7680,464,-10`, `win1=0,464,7680,416,-6`,
`win2=0,880,7680,752,-3`, and `S37_RoiQp` applied all three with matching kernel echoes within
30 s, then cleared them when the config was turned off. The far band starts at row 0 there because
the 200-row far padding reaches the top of the frame; the strip above the far line is about 2.5 %
of the stream (EXP-ENC-02).

**Limits:** x265 is not the camera's encoder; the source is already the camera's compressed
output, so PSNR is against that, not the scene; one clip, 2 s; sizes matched within −1.3 % to
+0.7 %, worth roughly 0.1 dB. The band cuts (22 % and 56 % of the field's height) were chosen, not
searched. Not yet run on a live game: the picture effect of this grading on the camera is
unmeasured. **The measured layout is not the one `fieldroi` writes:** the table's bands sit at
the field's own rows (128–447 / 448–895 / 896–1535), while the tool pads 200 rows above and
below (0–464 / 464–880 / 880–1632 for this game, as run on the camera). Its −10 band is 464
rows, not 320, and takes in rows 0–127, which lose 1.85 dB in this experiment. The padded
layout has not been measured.

## EXP-ENC-09: build 4923 on the camera — ten windows work, lower index wins an overlap (2026-11-28)

**Hypothesis:** the `ROIQP_MULTIWIN` handler patch behaves on the real kernel as it does under
qemu: windows on different indexes are held independently, and a bad index harms nothing. Open
question the harness could not answer: what the codec does where two windows overlap.

**Setup:** build 4923 flashed (pre-flight `test_setroi_patch.sh … multiwin` 20/20; 47 s upload,
back in 88 s). Camera at home filming the generated far-ball clip (EXP-ENC-08 b) fullscreen on the
4K TV, so the TV picture spans camera x 1470–6020 and the balls are ~9 px. Starvation as before
(`setevbr … ByteRate=150000 FrameRate=20000`, 1.2–1.3 Mbps). Detail = mean |Laplacian|.

**Result 1 — index handling.** `setroi` on indexes 0, 3 and 9 each echo their own QP and
rectangle. Indexes 10, 999999999 and −1, and path 7, print the echo and then nothing happens:
same PIDs for `device`/`router`/`recorder`, clean `dmesg`. The refusal is silent by design.

**Result 2 — two windows are independent** (A = index 0, B = index 3, disjoint rectangles in the
TV picture, QP −8, exposure Auto, 20 s scored per capture; change against no-window at 1.20 Mbps):

| windows set | detail in A | detail in B |
|---|---|---|
| A only | +5.6 % | −5.5 % |
| A and B | +2.3 % / +3.1 % (repeat) | +4.7 % / +6.6 % |
| B only (A disabled, B untouched) | −1.3 % | +8.1 % |

A keeps its gain when B is added and B keeps its gain when A alone is disabled. On 4922 the second
write would have replaced the first. (A second no-window capture taken before the starvation had
settled, at 2.4 Mbps, read −0.3 % / +0.1 %.)

**Result 3 — overlap: the lower index wins.** "Pitch" = the whole TV picture (56 % of the frame),
"far" = rows 128–831 of it. Exposure locked. Slice QP is the P-frame mean from the bitstream.

| windows | slice QP | detail, far band |
|---|---|---|
| none (two captures) | 35.8 / 35.8 | 3.30 / 3.38 |
| pitch −6 on index 0 | 39.3 | 3.32 |
| far −12 on index 0 | 40.2 | 3.71 |
| far −12 on index 9 | 39.9 | 3.62 |
| index 0 = pitch −6, index 1 = far −12 (three captures) | 39.9 / 39.8 / 39.2 | 3.39 / 3.36 / 3.31 |
| index 0 = far −12, index 1 = pitch −6 (three captures) | 43.6 / 41.4 / 41.3 | 3.68 / 3.57 / 3.47 |

With the broad window on the lower index the far band behaves exactly like pitch −6 alone, in
both the QP and the detail; swapped, it behaves like far −12. The ranges do not overlap. So a
nested or staircase layout must put the most specific window on the lowest index.

**Result 4 — a window over nearly everything that moves buys almost nothing.** Pitch −8 raised
the frame QP from 35.8 to 42.8, so the pitch itself went from ~35.8 to ~34.8. Far −12 put the far
band at ~28 (the unstarved reference is 28) and the rest of the pitch at ~40. In this scene the
room is static, so the pitch already has nearly all the bits; on a real game the field has ~36 %
(EXP-ENC-02), so a field window has more to take there. The far-band window is the result that
transfers.

**The ball count did not work at this size and is not reported.** With ~9 px balls the no-window
captures scored *above* the unstarved reference (2.5 and 3.5 on-track sightings per frame against
2.2), and the two disagreed with each other (off-track blobs 13.0 and 4.6 per frame). Two causes
found: the reference's own "tracks" include blobs that repeat at fixed spots (three spots account
for 100 of ~190 repeats), and counting blobs on a track cannot tell a moving ball from a stale copy
of one. The second applies to EXP-ENC-08's count too: its direction is backed by the contrast and
artefact numbers there, but the "59 % of reference" figure should not be leaned on. What did
separate cleanly here is false bright blobs off the tracks: 13.0 / 4.6 per frame with no window,
5.7 with pitch −8, 0.9 with far −12 (reference 0.0).

**Also learned:** `SetEnc` with unchanged values does not re-apply rate control, and an
unsupported bitrate (16384) is rejected with code 1 — so the "restore" after a `setevbr` must be a
real change through an allowed value (3072…10240, 20480) and back, checked in `/proc/vencrc/info`
(`bitrate(gop)` 41943040). A restore that did neither left the main stream at 1.2 Mbps for a few
minutes mid-session (not recording). The 4922 daemon-logging defect is fixed in 4923.

**Limits:** one scene, re-photographed off a TV; one capture per single-window setting; detail is
a proxy, not a detector; emulated starvation at 1.3 Mbps.

## EXP-ENC-08: the ROI window on the camera — it moves bits, and far balls survive (2026-11-27)

**Hypothesis:** with the stream held at a fixed bitrate, a window with a negative QP delta takes
bits from outside it and spends them inside, and that is enough to keep a far ball visible.

**Setup:** build 4922 flashed (the `setroi` format-string fix; `setroi` then echoes
`QP = -6, QPMode = 1`). Camera at home, exposure locked, filming a TV. Two looping clips driven from
Chrome so every capture sees the same content: (a) 60 s of the Lakefront full-field video from
YouTube at 7680×2160; (b) a generated 10 s clip — a still of that panorama darkened to pitch-like
levels, with ten ~6 px white balls running back and forth along fixed far-side rows, player-sized
blocks and grass shimmer. Starvation emulated with `setevbr … ByteRate=150000 FrameRate=20000`
(1.2 Mbps), because these clips need only 2–4 Mbps unstarved. Windows set with `setroi`, mode 1.

**Result (a), real footage, 60 s per capture, two alternating repeats, keyframes scored:**

| | no window | window −8 on rows 96–1119 |
|---|---|---|
| bitrate | 1.23 / 1.20 Mbps | 1.20 / 1.20 Mbps |
| slice QP | 32.6 / 32.4 | 37.0 / 36.6 |
| detail, far field (inside) | 2.92 | 3.07 (×1.049) |
| detail, mid field (inside) | 4.46 | 4.59 (×1.029) |
| detail, room upper (inside) | 1.14 | 1.29 (×1.129) |
| detail, TV sideline (outside) | 4.69 | 4.29 (×0.915) |
| detail, room lower (outside) | 2.62 | 2.41 (×0.920) |

Repeats agree to 0.1–0.4 %. Unstarved (5 Mbps allowance, clip needs 2.2) the same window raises
the bitrate instead (2.17 → 2.87 Mbps) and inside-window detail by 19–50 %, outside unchanged.
So: coordinates are pixels, negative is better, and the rate controller compensates by raising
the frame QP — about 29 inside and 37 outside here.

**Result (b), synthetic balls, 200 frames per capture.** Small bright moving blobs (peak ≥ 18
grey levels over the capture's own static background) counted in the far band, split into those
on the tracks the reference capture draws (real balls) and those off them (artefacts); chance
on-track hits subtracted.

| condition (all but the first at ~1.33 Mbps) | slice QP | real balls / frame | vs reference | artefacts / frame | median peak |
|---|---|---|---|---|---|
| reference, unstarved (3.6 Mbps) | 28 | 3.22 | 100 % | 0.00 | 35 |
| starved, no window | 34.5 | 0.35 | 11 % | 5.36 | 18 |
| starved, no window (repeat) | 34.4 | 0.27 | 8 % | 4.01 | 19 |
| starved, window −8 on rows 128–1279 | 39.1 | 1.89 | 59 % | 0.82 | 25 |
| starved, window −12 on rows 160–543 | 39.7 | 1.86 | 58 % | 1.14 | 28 |

**Conclusion:** hypothesis holds. At the same bitrate the window took far-ball detections from
about a tenth of the reference to about six tenths, and cut false bright blobs by a factor of
four to six. A −8 window over the whole pitch and a −12 window over the far band alone did
equally well on the count; the far-band one kept more contrast. Also shown end to end on the
camera: `wget` snapshot → `fieldroi` (79 s) → `roi.conf` → `S37_RoiQp` applied it within 30 s.

**Limits, all real:** the balls are synthetic and re-photographed off a TV that the camera cannot
focus on, so even the reference sees only 3.2 of 8 far balls per frame above threshold; the
starvation is 1.3 Mbps on a quiet scene, not 20 Mbps on a game; one capture per window setting;
a threshold detector, not ours. `fieldroi`'s grass-colour check rejected the TV picture (blue
cast) and was bypassed for the end-to-end run, so it is still untested on a real pitch. A first
version of the ball score matched frames by a timing marker that turned out unreadable in the
camera's view; those numbers were wrong and are not reported. `/proc/hdal/venc/info` never lists
the window. With the default disabled config `S37_RoiQp` in 4922 logs nothing (fixed in source).
**Added 2026-11-28:** the on-track count cannot tell a moving ball from a stale copy of one
(EXP-ENC-09), so treat the percentages in table (b) as direction, not size.

## EXP-ENC-07: first session on the camera — baseline, no-flash levers, detector on the camera (2026-11-27)

**Setup:** camera at home on build 4921 (found at 192.168.86.22; neither address in the repo was
right), pointed at a TV showing a soccer broadcast that fills ~55 % of the frame. Exposure locked
(Manual, shutter 125, gain 1). Live main stream captured over RTSP
(`verify/stream_quality.py capture`); QP read from slice headers. Nothing flashed.

**Results, all observed on the hardware:**

- **The trace was right.** `/proc/hdal/venc/info` PATH CONFIG for out 0: `bitrate 20971520`,
  `enc_ms 6000`. ROI table empty.
- **Rate control is EVBR, not CBR.** `/proc/vencrc/info` is the kernel's real RC state
  (`/proc/hdal/venc/info` shows the app's request, and did not change when the kernel's did). EVBR
  holds QP at its "still QP" of 32 when the scene does not demand the bitrate: this scene ran 7.6–
  9.1 Mbps at QP 31–32 against a 20.97 Mbps allowance. Setting `bitRate=5120` pins it at the cap at
  QP 33–36, the game-footage level.
- **`gop` through the API works, and is currently 2.** `gop=1` → kernel GOP 20; `gop=2` → 40.
  Keyframe share at 5 Mbps: 24.0 / 22.6 % at GOP 20, 16.5 / 11.8 % at GOP 40 (two alternating 40 s
  captures each). Mean P-slice QP 33.55 / 33.80 vs 33.24 / 33.99: no difference visible above the
  noise of a live TV picture. The June/July game footage has GOP 20, so the camera was at `gop=1`
  for those games.
- **`apply_optimal_settings` is broken on this camera.** `SetEnc` with `gop=40` returns
  `rspCode -13 "set config failed"` and changes nothing, including the bitrate sent in the same
  call. It should send `gop=2`.
- **`setroi` bug reproduced on the real kernel.** `setroi 0 0 1 -6 1 0 760 7680 900` echoes
  `QP = 0, QPMode = 0`, as `verify/test_setroi_patch.sh` predicted. The write to the mode-0555
  node succeeds. The ROI table stayed empty after that enable (QP 0); whether it lists a window
  with a non-zero QP is for build 4922 to show.
- **The kernel encodes past the "ceiling".** A `setevbr` write with FrameRate given as `20` — the
  argument is in thousandths, so the kernel took 0.02 fps and the per-frame budget became
  effectively unlimited — ran the main stream at **29.7 Mbps, QP 28, 20.07 fps**, nothing dropped,
  for over a minute. `device` did not notice or re-apply. Re-sending `SetEnc` restored its own RC.
  That write also zeroed the max-frame-size and tolerance fields, which the command cannot set.
  `setevbr`'s GOP argument changed the RC's own count (80) but not the keyframe cadence (still 40).
- **`fieldroi` runs on the camera.** Pushed to the SD card (the camera could not fetch from the PC
  through the Windows firewall; a one-shot `tcpsvd` receiver and md5 check did it). On the camera's
  own `cmd=Snap` JPEG (fetched locally with `wget` in 0.4 s): **82 s at nice 19**, MemAvailable
  120.7 → 98.0 MB, and it refused the scene (13 % grass in the claimed rows), which is correct for
  a room with a TV in it. The live stream ran 19.53 fps during the run against 20.0 before and
  after, with no gap over 87 ms.

**Conclusion:** every offline prediction that could be checked held. Two things are new: the mode
is EVBR with a QP-32 floor on quiet scenes, and the unit of `FrameRate` in the debug commands.
Not yet done: a controlled higher-bitrate run (FrameRate 20000), and everything that needs the
4922 flash. A live TV picture is too variable for small A/B differences; a looping clip would fix
that.

## EXP-ENC-06: the 20.5 Mbps ceiling fully mapped — enforced in `device`, not the kernel (2026-11-27)

**Hypothesis (from EXP-ENC-05):** the provisioned 20,971,520 is the ceiling; the instruction that
rejects a higher value is somewhere behind it, probably in the kernel.

**Method:** two subagents in parallel, one on `device`, one on the kernel modules
(`kflow_videoenc.ko`, `kdrv_h26x.ko`, `nvt_vencrc.ko`, `kdrv_builtin.ko`). Each concluded the
rejection was on the other's side. Resolved by searching `device`'s strings for bitrate messages
and following the one that names the rule; decisive lines re-read with objdump.

**Result:** the rejection is in the HDAL library statically linked into `device`: validator
`5c16b0`, `cmp w4, w3 ; b.ls` at `5c1a50`, RC bitrate (`port+228`) against PATH_CONFIG bitrate
(`port+28`), error text `"path config bitrate(%lu) must be >= HD_H26XENC_CBR: bitrate(%lu)."`,
returns −1. `b.ls` passes on equality, which is exactly why 20480 kbps works and 21504 does not.
The kernel has no bitrate bound: `NMR_VdoEnc_SetCBR` stores and forwards. The provisioned value
sizes the output bitstream ring (byte rate × buffer ms; ~15.7 MB now) out of a 768 MiB pool; an
oversized frame is dropped with a log line, not overrun. The five other loads of `0x1400000` in
`device` are Q20 constants in an unrelated gain table. The `setcbr` debug command parses without
`setroi`'s overlap bug and reaches the unchecked kernel setter.

**Conclusion:** one number at two instructions (`4983b8`, `48c098`), one comparison (`5c1a50`),
one buffer. A higher bitrate can be tried with no flash through `setcbr`; raising it properly is a
two-instruction `device` patch plus the existing `router` cap. Neither tried. The device-side
agent's statement that userspace has no such comparison was wrong, and the kernel-side agent's
that it must be in userspace was right; the buffer-length field (6000 ms) and the recorder's
tolerance of a faster stream are inferred, not verified.

## EXP-ENC-05: where the 20.5 Mbps ceiling is — `device` provisions the main path at exactly 20,971,520 bps (2026-11-27)

**Hypothesis:** the bitrate ceiling is a provisioned constant, not a hardware limit (the earlier
notes guessed "computed dynamically… likely kdrv_h26x.ko").

**Method:** static trace of the extracted firmware by a subagent, then its decisive claims re-read
with `aarch64-linux-gnu-objdump` against `app_extracted/device`.

**Result:** at VMA `4983b8` `device` loads `0x1400000` (20,971,520 = 20480 kbps × 1024) for the
main path, selects it with `csel` on a per-path flag, stores it into a config struct and calls
`hd_videoenc_set` with param 2 (`PATH_CONFIG`) at `498414`. A second load at `48c098` goes to
`obj+0x2894`. This reproduces the measured boundary exactly: 20480 kbps equals the provisioned
maximum and is accepted; 21504 (22,020,096 bps) exceeds it and is rejected. No constant in the
(20480, 21504] window exists in `router`, and no HEVC level table or `22000000` literal exists in
any of the binaries (a level-4.1 explanation I had floated is wrong).

**Conclusion:** hypothesis supported, not proven. The instruction that actually rejects was not
found — the bitrate-only setter clamps rather than rejects, so the refusal is in the full-config
path or behind the ioctl in `kflow_videoenc.ko`. Five further loads of `0x1400000` in `device`
(`55b2a0`–`55b4cc`) are uncharacterised, and the bitstream buffer is sized from this value. No
patch built. Two no-flash readings settle the rest: `PATH CONFIG` in `/proc/hdal/venc/info`, and
`dmesg` after a rejected `SetEnc`. Detail: `reolink-duo3-tweaks/docs/FAR_FIELD_BITS.md`.

## EXP-ENC-04: can the field be found on the camera — the outline model in plain C (2026-11-27)

**Hypothesis:** `field_outline_v2` is accurate enough to set a full-width ROI window's rows, and
small enough to run on the camera with no runtime.

**Method:** (a) the ONNX model on 5 frames from the middle segment of every 2026 Reolink game,
predicted top row (min y of far keypoints) and bottom row (max y of near keypoints) against
`field_polygon`. (b) `reolink-duo3-tweaks/fieldroi/fieldroi.c`: the network hand-written in C,
weights exported to a flat file; `verify/test_fieldroi.sh` compares it with onnxruntime on the same
frame, host build and static aarch64 build under qemu.

**Result:** (a) 14 human-verified games: far edge median +19 rows (too low), range −47…+152, worst
single frame +179; near edge median −93 (too high), range −493…+46, worst frame −642. The four
worst near errors are the games whose pitch runs to the bottom of the frame. Within-game scatter
~15 rows. The five `gamedata`-sourced polygons disagree with the model by 250–530 rows and repeat
across different games; they look stale, not the model. (b) keypoints within 0.25 px (768×384
space) of onnxruntime on four games; aarch64/qemu identical to host; 2.3–4.1 s and ~60 MB peak
(45 MB of it the mapped weights) on desktop x86. The network returns a confident-looking outline
for a uniform grey or black frame, so the tool adds a grass-colour check (87–93 % on real field
rows, 0 % on blank frames).

**Conclusion:** feasible. 200 rows of padding above covers every measured far-edge error, and that
padding is cheap. The near edge is the weak side where the pitch fills the frame. The 14 games were
likely in the model's training set, so these errors are optimistic; four unseen July games have no
polygons to score. Nothing has run on the camera: time, free memory and a frame source there are
all unmeasured.

## EXP-ENC-03: how much of the stream lands inside the field polygon — about a third (2026-11-27)

**Hypothesis:** most of the bitrate is spent outside the field.

**Method:** the EXP-ENC-02 clip and x265 proxy (fixed QP 35, 2 s). Three encodes: whole frame;
everything outside the confirmed `field_polygon` blacked out; everything inside it blacked out.
Separately, read `field_polygon` from every 2026 Reolink `game.json` on F: (23 games) for where the
field sits in frame.

*Note added 2026-11-28 (review): the count of 23 polygons was not re-checked against
EXP-ENC-04, which found 14 human-verified polygons, five `gamedata`-sourced ones that look
stale, and four games with none. If the stale five are among the 23, the row ranges below are
wider than the truth. The conclusion (no fixed window fits) does not depend on it.*

**Result:** whole 6,197,970 B; field only 2,264,092 B (36.5 %); outside only 4,206,529 B (67.9 %;
the two sum to 104 % because each carries its own mask edges). The polygon is 35.1 % of the frame
and 57.9 % of its own bounding rows. Across the 23 games the far touchline's top row is 110–543
(median 219) and the near touchline's bottom row 1283–2154 (median 1760); x extent is nearly full
width in all of them.

**Conclusion:** confirmed — roughly 65 % of the stream goes outside the field. One full-width ROI
window on the field's rows would recover most of it (estimated field share 36 % → ~60 %); following
the polygon needs the ten-window or QP-map routes (→ ~80 %). The window cannot be a fixed default:
the field's rows differ by hundreds of pixels game to game. Same single-clip, x265-proxy caveats as
EXP-ENC-02; the "→ 60 % / 80 %" figures are arithmetic on these shares, not measurements.

## EXP-ENC-02: what bitrate would hold far-ball detail — the far band is 4 % of the bits (2026-11-27)

**Hypothesis:** the far field needs a higher bitrate than the 20.5 Mbps the camera accepts.

**Method:** 10 s of `heat__2026.06.10_vs_Lakefront_SC_away` (segment 19:21). (a) Slice QP from the
bitstream headers (`ffmpeg -c copy -bsf:v trace_headers`). (b) Proxy for where bits go: the first
2 s cut into four full-width bands, each re-encoded with libx265 `-preset fast`, fixed QP 35 and
29, keyint 20, no B-frames, AQ off; compare sizes.

**Result:** (a) slice QP 34–35 on keyframes, 33–35 (mean 34.2) on other frames; allowed range is
25–51. (b) Share of bits at QP 35: rows 0–159 (above far touchline) 2.5 %; far band 160–479
**4.4 %**; rest of pitch 480–1471 45.1 %; foreground 1472–2159 **48.0 %**. Cost of QP 35→29: whole
frame ×1.51; far band ×1.67 (≈0.7 Mbps of a 20.7 Mbps stream).

**Conclusion:** hypothesis is true but points the wrong way. A uniform stream at QP 29 needs
31 Mbps by this proxy (a floor, since the source is already quantised) to ~41 Mbps by the
6-QP-doubles rule — beyond anything the cap search has reached. The far band alone needs under
~1.5 Mbps. Raising the cap puts ~4 % of the new bits where they are wanted; a far-band ROI window
does the same job inside the existing budget. The QP 28–29 target itself is an estimate from
quantiser step sizes, not a measured detection threshold. One clip, one game; x265 is not the
camera's encoder; per-block QP after the camera's AQ is not readable.

## EXP-ENC-01: where the Reolink main stream's bits go on game footage — keyframes take a third (2026-11-27)

**Hypothesis:** far-field blockiness is bit starvation, and the stream is at its cap during
games, so only moving bits can help.

**Method:** `reolink-duo3-tweaks/verify/stream_quality.py` on archived raw segments
(`F:\Heat_2012s\2026.06.10 - vs Lakefront SC (away)` segment 19:21, `…2026.07.12 - vs Niagara
Falls…` segment 10:00). Packet sizes for the keyframe split (exact, no decode); 100 decoded frames
from 2:00 for per-region blockiness (step energy on the 8/16/32/64 px coding grid over step energy
off it) and detail (mean |Laplacian|), regions taken inside the confirmed field polygon. Offline;
camera disconnected.

**Result:**

| | Lakefront | Niagara Falls |
|---|---|---|
| video bitrate | 20.71 Mbps | 20.57 Mbps |
| keyframe interval | 20 frames | 20 frames |
| keyframe share of bits | 34.1 % | 39.0 % |
| mean keyframe / other frame | 894 / 90.9 KB | 1023 / 84.1 KB |

Lakefront far band: detail 8.70 on keyframes → 7.36 on the last frame of the cycle (−15 %); near
band 34.0 → 32.0 (−6 %). Far-band blockiness excess on the 8/16 px grid is ~2× the near band's
(0.049/0.078 vs 0.025/0.033). The HEVC decoder exports no per-block QP (`export_side_data
venc_params` returns nothing for hevc), so QP is not read directly.

**Conclusion:** hypothesis holds — the stream is at the cap, so levers must move bits. The
largest single consumer is the 1 s keyframe cadence, which is a setting (`gop`, API range 1–2),
not firmware. Try `gop=2` before the ROI window. Both are untested on hardware; the on-camera
protocol, including the rate-limited-scene precondition, is in
`reolink-duo3-tweaks/docs/FAR_FIELD_BITS.md`. Two games, one segment each: enough to rank
the levers, not a distribution.

## EXP-BALL-72: PHASE 2 COMPOSED VERDICT — three-arm multi-geometry decisive experiment (2026-07-24)

**CLOCK PROVENANCE ((r).1):** the fleet ran ~2.2 h slow through 07-24; the laptop was
NTP-corrected ~16:20 true; the server stayed on the slow clock until after banking
(sync moment noted below). Laptop artifacts after 16:20 carry true time; server
artifacts carry the slow clock. Ordering provenance is by git history (every
pre-statement (h)–(s) committed before its number existed), not wall clocks.
SYNC MOMENT: post-banking, server read 21:13:29 pre-sync → 21:13:47 post (offset
had already converged to ≈0 on its own during the evening; day-time server stamps
remain ~2.2 h slow).

**Design:** mg_ctrl / mg_geo (gray3geo) / mg_norm (per-camera scale-norm) trained on
the same 21-game multi-geometry store (label-identical twins); referee =
compose_verdict (final rule set @ 4a0d63e (now 3b6dee6), hierarchy per (i)/(j)/(k)); instruments
SPC-18k / SPC-134 / FAIR-6k^ / IRON-18k* (stress), each reported WITH its measured
ruler ratio per (m).2; viewport tier = Pittsford-human 640 GT views (500 div-sampled
+ 140 blind ext-div) + the app viewport.

**DETECTOR TIER (12/12 pkls; ratios: SPC 0.78, FAIR 2.54, IRON 1.07):**
- geo vs ctrl: SPC rows zero (SPC-134 argmax +0.261, pm=0.060, HARD strata 0.618 vs
  0.314 — real but venue-local); FAIR-6k argmax DECISIVE −0.217 (pm=0.004);
  **(j) DISQUALIFIER fires.**
- norm vs ctrl: all SPC rows zero; FAIR-6k argmax DECISIVE −0.217; **DISQUALIFIER.**
- geo vs norm: pattern 4, nothing separates.

**VIEWPORT TIER (640 human GT views, capture@600px / median |Δcx|):**
| source | ALL | original-500 | ext-div-140 |
|---|---|---|---|
| champion (hn4+v7) | 0.542 / 450px | 0.452 / 710px | 0.864 / 122px |
| mg_ctrl | 0.644 / 294px | 0.630 / 299px | 0.693 / 222px |
| mg_geo | 0.636 / 294px | 0.622 / 293px | 0.686 / 356px |
| mg_norm | 0.662 / 290px | 0.638 / 294px | 0.750 / 232px |
| **App viewport (camera framing)** | **0.759 / 207px** | 0.708 / 211px | 0.943 / 126px |

Set composition caveats: div-sampled (failure-mode-weighted, (h): 56% stoppage);
ext-div = arm-vs-champion divergence frames (selects arm failures by construction).

**READS:**
1. **Arms do not separate at the viewport tier** — geo 19v22 / norm 28v22 event flips
   vs ctrl: zero. Combined with the detector tier: **pattern 4 among arms; no
   promotion** ((k).1: parity is not a win, and adoption requires a viewport win).
2. **The (r).2 SURPRISING branch fired:** geo/norm ride at ctrl parity despite
   rulers measured broken 1.7–2.8x on this game — the tracker's temporal machinery
   absorbs the size-conditioning damage that destroyed raw argmax. This is the
   (k).2 divergence measurement: the detector-tier veto stands formally, but what
   the pipeline consumes is far more robust than the argmax rows implied.
3. **Champion vs the app's camera framing on the Dahua holdout: the app's framing wins decisively on this
   failure-mode set** (ev5v18, sign p≈0.011; 0.759 vs 0.542). Cross-camera product
   transfer remains unsolved — consistent with the interpolation headline, NOT
   contradicting the frozen Reolink benchmark ("we crush the app's framing" was primary-family).
4. **All three mg arms beat the champion on Pittsford** (0.63–0.66 vs 0.45 on the
   original set) — a DATA effect (ctrl shows it too; arm-independent): Dahua in
   training closes most of the Dahua viewport gap. Coverage is the lever, again.
5. **Fairprobe = branch (q)(b):** the 2.54 band correction recovered geo 0.017→0.126
   (7x) but ctrl holds 0.246; veto stands; residual = intra-band waviness and/or
   appearance transfer — split by the ray-geometry fix. The (q) operator-diversity
   reading applies: venue-local gain is not fatal for THIS operator's self-covering
   fleet, but nothing here earns adoption tonight.
6. **Unified-mechanism test: NOT supported** — geo's SPC gains are ruler-error-
   independent (corr −0.001 / 0.117; SPC-134 flips 10v0 split 5/5 across error
   halves). The channel uses real venue-local signal; it is not merely a learned
   ruler correction.

**MECHANISM APPENDIX — one bug class, five anomalies ((s).3):** FAIR collapse,
Pittsford bow (1.50/2.78/1.52), SPC ±35% bow, the DEPTH-CAL cross-game collapse,
EXP-66 residuals — all one class: trace-interpolated expectation through a curved
projection, structurally wavy interior, amplified per-game by yaw. Factorization
SUPPORTED ((s).1): one shared bow curve x per-game scalar (+ yaw phase), corr 0.776.
Fix path: interim curve+scalar (days) → ray-geometry expectation (durable);
certification set SPC + FAIR-scale-error + Pittsford (Dahua row included).
A measured bug class, not a fifth story.

**VERDICT:** champions unchanged (hn4 + v7). mg_geo and mg_norm vetoed at the
detector tier ((j)), not adopted at the viewport tier (no win); mg_ctrl not adopted
(no viewport win over champion on primary family — untested there tonight; its
Pittsford edge is a data finding, not a promotion case). Detector arc CLOSES per the
07-23 (g) close condition. Day-one order (executed 07-25, fresh): stoppage-HOLD #1,
ray-geometry fix + interim curve/scalar #2, then per branch (q)(b): no channel
revisit before the ruler fix certifies.

**POWER ADDENDUM (07-25, analysis-only on banked dumps — the pre-registered
pattern-4 qualifier):** dual rule at the deciding instruments, 300 reps:
| instrument | structure | Δ=0.05 | Δ=0.10 | Δ=0.15 |
|---|---|---|---|---|
| SPC-18k (detector) | 494 fr / 9 ev | iid 0.24 / block 0.00 | 0.58 / 0.02 | 0.85 / 0.03 |
| PIT-viewport | 640 fr / 142 ev | iid 1.00 / block 0.72 | 1.00 / 0.97 | 1.00 / 1.00 |

**Qualified pattern-4 language:** the detector-tier arm zeros are WEAK nulls —
SPC-18k's 9-event structure cannot detect block effects at any tested magnitude
(passage-clustered misses are invisible to it). The VIEWPORT-tier arm parity is a
POWERED null: no effect ≥0.05 diffuse / ≥0.10 block at ≥97% power. The verdict's
"arms do not separate" claim therefore rests on the viewport tier, which is both
the objective (k) and the powered instrument — the detector tier contributes vetoes
and diagnostics only. Detector-tier event enrichment (more SPC windows/events)
remains the fix if a detector-tier null ever needs to carry weight alone.

**PARKED (surfaced tonight, no pre-statement, no action):** (i) mg-arms-vs-champion
Pittsford gap suggests a Dahua-refresh retrain of the product detector — parked for
the day-one roadmap discussion; (ii) mg_norm's suggestive viewport edge over ctrl
(28v22) — parked pending seed-2 noise band; (iii) 4070 as eval-dump node (stage
eval-game clips ~35 GB) — ops line in CURRENT STATE.

---

## EXP-BALL-71: eval_detector's FIRST-WINDOW span trap — the hn4 "Fairport anchor" scored 4/208 GT (stale early labels, 20 m off); and SPC evals have been using 134 of 1,785 labeled rows all along (2026-07-23)

**What happened:** the first Fairport anchor run returned ceiling 0.0 on 4 GT. Root cause:
`eval_detector` spans `[min(GT), min(GT)+max_frames]` (eval_detector.py:220-223). Fairport's
labels are whole-game folded (208 ball GT over frames 1,169–94,392; densest 6,000-frame
window = 47,640–53,640 with 175 GT); the default kept the 4 stragglers at the front. The
"result" was an INSTRUMENT failure — neither pre-stated anchor branch applies; anchors
re-running with `--span-lo 47640 --span-hi 53640` (Phase 2 chain's Fairport evals fixed the
same way).

**Protocol:** the default is NOT changed (SPC's historical numbers are first-window
instruments; changing the window breaks every anchor comparison). Instead **every eval on a
new game states its span explicitly**, chosen as the densest GT window (`fair_span.py`).

**Latent discovery — SPC has 1,785 labeled rows; the benchmark uses 134.** The frozen
first-window instrument is kept for continuity, but a SECOND instrument (densest/multi-window
SPC spans) can multiply eval event counts several-fold for ZERO new clicks — directly
attacking the 7-far/5-near-event starvation (EXP-BALL-70) before any new labeling. Queued
under eval enrichment.

**[ADDENDUM, same-day — the full anatomy]**
- **SPC full pool: 1,351 ball GT (1,785 was rows incl. meta/not-visible), 119 events** —
  10.8× the frozen window's 11. **Provenance is NOT protocol-uniform**: the pool mixes
  NORMAL (spc_normal1, seg spans), HARD-adversarial (clip1-5, hard, hard_review), and
  AGREEMENT-easy (agree/true_agree/dynamic_agree spans, 240 rows) sampling. → SPC-full is
  biased as an ABSOLUTE instrument; valid for PAIRED A-vs-B reads (same frames, both arms),
  with strata reportable by set name.
- **IRON is the best event instrument in the fleet: 576 ball GT, 264 full-pool events**;
  its historical evals were ALSO first-window truncated (88 GT / 20 events).
- **Span audit of the 13 fullgame-dump games: CLEAN** (99.5–100% GT coverage) — EXP-BALL-69's
  geometry-insensitivity numbers stand as measured.
- **Declared instrument registry (suffix mandatory, pre-declared per result, never chosen
  after seeing both):** SPC-134 (continuity) · SPC-18k@5473 (905 GT/37 ev) · IRON-18k@1501
  (222 GT/62 ev) · FAIR-6k@47640 (175 GT) · Pittsford-human. Phase 2 verdict pre-declares
  ALL of these; ~+4–5 h eval GPU accepted (labels-over-GPU exchange rate).
- **Re-reads of 67/68/70 on the wide instruments are NOT zero-GPU** (cached dumps only
  contain the 134-window candidates): requires 18k-window re-dumps of the gating checkpoints
  (ctrl, diff5, safe_ctrl, safe_geo ≈ 1.5 h each). Scheduled behind the Phase 2 chain —
  closed-stays-closed verification this week.

**[FAIRPORT ANCHOR RESOLUTION, 07-23 12:40 — pre-stated branch 1 fires]** Span-fixed
anchors on FAIR-6k@47640 (175 GT): hn4 ceiling 0.983 / argmax 0.726; ctrl_cur 0.971/0.663 —
**at-or-above SPC level → the self-leak behaves as modeled → proceed unchanged.** The
MAGNITUDE of the gap vs SPC-134 (argmax 0.73 vs 0.34) is NOT interpretable as difficulty:
it mixes self-leak inflation with strata composition (SPC-134 is HARD-dominated — 102/134
rows are hard-sampled — while the FAIR-6k window is span/normal-sampled). Anchors remain
context only; Phase 2 drops are computed vs each checkpoint's own SPC number per the
pinned denominator rule. (Curiosity flagged: hn4's DEPTH-CAL argmax collapses on Fairport
[NEAR 0.0] — depth calibration is game-specific; raw argmax is the diagnostic.)

---

## EXP-BALL-70: RETROACTIVE verdict audit — every closed call since EXP-BALL-46 against its metric's event-bootstrap CI (18 cached SPC dumps, zero GPU) (2026-07-23)

**Why (Mark):** prevents superseded argmax gaps being cited as measurements later. Full CI
table: `audit_ci_table.py` output (far-ceil/far-arg/near-ceil/near-arg, 95% event-bootstrap,
gap=64). SPC instrument capacity: 7-8 far events, 4-5 near events.

**Verdict classification:**

| verdict | deciding metric | audit basis |
|---|---|---|
| hn4 champion (46-era) | far-ceiling 0.965[0.85,1.00] | **stands on ceiling** |
| 58: σ5 REJECTED | 3 reads incl. ceiling 0.913 vs 0.965 (CIs overlap) | stands on **direction across three reads**; no single read resolvable |
| 59: diff5 ordering-worse | ceiling tie + argmax 0.122 vs 0.261 | ceiling-parity **stands**; argmax gap **never resolvable** (68-addendum event p=0.55) |
| 61: ph1v2 "costs nothing" | ceiling 0.957 vs 0.965 | ceiling claim **stands** — BUT far-argmax 0.104[0.02,0.15] vs ctrl 0.261[0.16,0.43] is the **only CI-SEPARATED pair in the table**: v2 person-cotraining damaged far ORDERING. Flag for any future ph1 revival. |
| 62: our viewport crushes the app's framing | 0.683 vs 0.050 R15m | **stands, effect >> any band** |
| 63: stab opt-in | all pairs overlap | "no-harm" **stands on ceiling-parity**; stab-lean was **never resolvable** |
| 64/65: selector fd/db closed | product-chain R15m halvings | stands on **large-delta direction**; CIs not yet computed at selector layer (future) |
| 67: gray3geo seesaw | argmax CIs overlap | **downgraded same-day** (CI addendum) to suggestive |
| 68: encodings CLOSED | event-level flips | **stands on direction** (explicitly not significance) |
| 51/52/53 | — | VOID by store confound (55); excluded |

**Rule going forward (G1 redefinition, DECISIONS):** gate on ceiling + viewport capture;
argmax is directional color — never gate on a metric whose CI floor exceeds the effect size
under study.

---

## EXP-BALL-69: empirical test of the geometry descriptor (13 cached dump games, zero GPU) — plain detector is geometry-INSENSITIVE within the interpolation zone; the cache has NO generalization-zone points at all (2026-07-23)

**Question (Mark):** does the champion detector's per-game far-ceiling/argmax correlate with
descriptor distance-to-nearest-training-game? Real r → stratified verdict validated + the
descriptor becomes a training-set planning tool. Absent → Phase 2's novel-geometry rows read
as a geo-channel-specific test only.

**Result (n≥20-GT rows only; n=0 far rows initially poisoned the correlation and were cut):**
far-ceiling r=+0.20/+0.10 (n=8), far-argmax r=−0.53/−0.62 (n=8, WRONG direction, within noise
at this n), near ~0 (n=13). **But the decisive observation is RANGE RESTRICTION: every cached
dump game sits at d=0.00–1.05 — the interpolation zone.** The generalization zone (d>2, where
every customer deployment lives) has zero measured points in the entire cache.

**Conclusion:** (i) within interpolation, plain-detector performance is geometry-insensitive —
Phase 2's novel-geometry rows are a geo-channel-specific read, not a general geometry effect;
(ii) the stratified protocol could not be validated OR refuted from cache — Phase 2's Dahua/
holdout evals are the first-ever generalization-zone datapoints; (iii) the descriptor's
planning value rests on the EXP-BALL-66 physics, pending those points.
Script: `G:\ballresearch\geodet\descriptor_validation.py`.

---

## EXP-BALL-68 [CORRECTED same-day]: PAIRED read of the encoding factorial — at EVENT level everything is noise (diff5 "p=0.004" was frame-inflation); nothing leans positive → ENCODINGS CLOSED on direction (2026-07-23)

**CORRECTION (Mark): flips are NOT independent trials.** Misses arrive in passages (the near
autopsy: 11 misses = one 3.6 s sequence), so the frame-level sign test inflates n. Clustering
same-direction flips within 64 source-frames into EVENTS (32/128 as sensitivity):

| pair | frame-level p | events A / B (gap 64) | EVENT p (32 / 64 / 128) |
|---|---|---|---|
| diff5 vs ctrl | 0.004 (inflated) | 4 / 7 | 0.096 / **0.549** / 0.508 |
| df3 vs ctrl | 0.169 | 6 / 9 | 0.167 / 0.607 / 1.000 |
| ctrl_stab vs ctrl_cur | 0.150 | 7 / 5 | 0.332 / 0.774 / 0.754 |
| diff5_stab vs ctrl_stab | 0.581 | 4 / 4 | 1.000 / 1.000 / 1.000 |

diff5's "22 flips" were ~7 passages. **Nothing is significant at event level in either
direction; direction remains uniformly not-positive for encodings** → the CLOSED decision
stands on direction + zero evidence of benefit, not on a significance claim. **Protocol from
now on: EVENT-level sign test (gap=64 primary) is the mandatory read for small-delta
comparisons**; frame-level p is recorded only as the inflated diagnostic. Original
frame-level text below retained for the record.

## EXP-BALL-68 [original, superseded]: PAIRED per-frame read of the encoding factorial (cached SPC dumps) — diff5 is SIGNIFICANTLY worse (p=0.004), nothing leans positive → ENCODINGS CLOSED (2026-07-23)

**Method (Mark's protocol):** single-seed argmax deltas inside the ±0.078 seed band prove
nothing; instead, per-GT-frame paired argmax on the CACHED SPC dumps (134 GT, same frames,
same GT, zero GPU): which frames flip between arms? A real effect concentrates flips one way;
seed noise scatters them. Two-sided sign test on the flip counts.

| pair | argmax A / B | flips A-only / B-only (far) | sign p |
|---|---|---|---|
| diff5 vs ctrl (v2 store) | 0.231 / 0.351 | 6 (5) / **22 (21)** | **0.004** |
| df3 vs ctrl (v2 store) | 0.291 / 0.351 | 9 (8) / 17 (14) | 0.169 |
| ctrl_stab vs ctrl_cur | 0.321 / 0.254 | 20 (19) / 11 (10) | 0.150 |
| diff5_stab vs ctrl_stab | 0.343 / 0.321 | 8 (7) / 5 (5) | 0.581 |

**Verdict:** diff5's far-ordering damage is REAL (22 far frames the control gets that diff5
loses, p=0.004) — stronger than EXP-BALL-59's "worse within noise" phrasing. df3 leans the
same direction unresolved; the stabilized twin round is pure noise; stab-vs-cur still leans
stab on far without clearing noise (EXP-BALL-63's opt-in stance unchanged). **No second seed
needed: nothing is ambiguous in a direction worth funding.** → DECISIONS: encodings CLOSED.
Reader: `G:\ballresearch\geodet\paired_read2.py` (reusable for any dump pair — this is the
required read protocol before concluding from small SPC deltas).

---

## EXP-BALL-67 [CI ADDENDUM 2026-07-23 PM]: the "seesaw" is SUGGESTIVE, not established — event-bootstrap 95% CIs OVERLAP (SPC = 7 far / 5 near events as an instrument)

Event-bootstrap CIs (gap=64, B=2000; eval-sampling noise, `loo_nn_and_bootstrap.py`):
near-argmax ctrl 0.368 CI[0.00,0.60] vs geo 0.684 CI[0.20,0.80]; far-argmax ctrl 0.391
CI[0.07,0.46] vs geo 0.252 CI[0.12,0.36] — **all overlapping**. SPC's 134 GT collapse to just
7 far + 5 near EVENTS; it cannot resolve effects smaller than ~±0.2–0.3 argmax. The paired
per-frame flip DIRECTIONS still lean seesaw, so the conclusion is downgraded to: *the channel
is consumed and plausibly acts as a position prior single-rig* — the seed-2 replicate
(queued on FORTNITE-OP) and richer eval games decide. The "never ship single-rig gray3geo"
guard stays (cheap, and the direction is one-sided). Protocol: every reported argmax/ceiling
now carries its event-bootstrap CI alongside the seed band (different noise sources).

## EXP-BALL-67 [original]: gray3geo SAFETY pair (single-rig) — the geometry channel is NOT inert: identical val recall, but on held-out SPC it acts as a NEAR-position prior (near-argmax 0.368→0.684, far 0.391→0.252). Single-rig training must never ship it (2026-07-23)

**Question (Phase 1 gate of the geometry-conditioned detector plan):** does adding the
expected-ball-size channel (`gray3geo`) change anything when trained on SINGLE-RIG data?
Prediction: no — within one camera, band-y already encodes depth, so the channel is ~redundant.

**Method:** TWIN 5-game Reolink subset stores (`geodet/crops_safe_{ctrl,geo}` — identical
crop-store-builder invocation ± `--geo-channel` (builder removed from the repository; private archive); deterministic label selection gave
byte-equal sample counts, 16,173/9,513 pos), twin hn4-recipe trains (base 24, 40 ep) on the
1060, paired SPC held-out eval (134 GT, 1,501 frames, eval_tag recipe). No human crops / no
mined negatives in either cell (twins stay twins), so ABSOLUTE numbers are subset-scale —
only the pairing is meaningful.

**Result:**

| SPC (paired) | ctrl | geo | Δ |
|---|---|---|---|
| best_val_recall (health only) | 0.388 | 0.388 | 0 — **looks inert at train time** |
| candidate ceiling ALL | 0.978 | 0.978 | 0 |
| ceiling NEAR / FAR | 1.0 / 0.974 | 0.947 / 0.983 | −1 near ball / +0.009 |
| score-argmax ALL | 0.388 | 0.313 | −0.075 |
| **score-argmax NEAR** | 0.368 | **0.684** | **+0.316** |
| **score-argmax FAR** | 0.391 | **0.252** | **−0.139** |
| a3 vmax30 +kal ALL | 0.470 | 0.291 | −0.179 |

**Conclusion — the channel is CONSUMED, and single-rig it learns the WRONG thing.** The
detection SET is preserved (ceilings ~equal) but the score ORDERING shifts hard toward near:
the same near↔far seesaw signature as the selector's field_depth (EXP-BALL-64/65). Mechanism:
with one camera geometry, the channel is ~identical in every game — it degenerates into an
absolute POSITION feature (a y-coordinate proxy), so the net learns the label-density position
bias instead of a size-consistency invariant. This is exactly the failure mode predicted for
single-rig training, now measured. Two load-bearing consequences:
1. **gray3geo must NEVER be trained single-rig** (guard thought: the trainer could warn when a
   geo store spans one camera family).
2. Phase 1's actual question — "is the channel plumbed correctly and does the net use it?" —
   is answered YES emphatically. Whether MULTI-geometry data turns it from a position prior
   into a camera-invariant size reference is precisely Phase 2's decisive experiment; this
   result neither validates nor kills that thesis. (Promotion bar stays the product VIEWPORT
   vs the app's framing, not these tracker diagnostics.)

Artifacts: `G:\ballresearch\geodet\{gate_sweep.log, dump_{ctrl,geo}.log, runs/safe_{ctrl,geo}}`;
chain scripts alongside. Val-recall identity (0.388=0.388) vs SPC divergence is also a fresh
data point for EXP-BALL-54's "val-crop recall is a health signal only" rule.

---

## EXP-BALL-66: camera↔field geometry — the OPTICS are near-deterministic (r≈0.9) but per-game hyperparameters don't correlate with them; fd+db is NOT a net win pooled over 13 games (2026-07-21/22)

Three linked results that close the selector geometry arc (64/65) and open the detector one.

**(a) fd+db multi-game addendum to EXP-BALL-64/65 — the 2-game story didn't survive 13 games.**
fd+db0.4 vs v7 on ALL 13 games with fullgame dumps + ball_labels GT (training-leaked for BOTH
models equally, so the head-to-head is fair), product chain:

| pooled (13 games) | NEAR | FAR |
|---|---|---|
| v7 (champion) | 1040/1327 = 0.784 | 800/1206 = **0.663** |
| fd+db0.4 | 1062/1327 = **0.800** | 759/1206 = 0.629 |

NEAR +0.016 / FAR −0.034 pooled = net slightly negative. The SPC/Iron held-out win was real but
came from games with little far to lose. **v7's near/far operating point is ~Pareto-optimal:
near/far REBALANCING is zero-sum without NEW information.** (Per-game table:
`G:\ballresearch\selector\geo_corr.log` + eval scripts in `G:\ballresearch\selector\`.)

**(b) Geometry↔hyperparameter correlation (Mark: "does best db scale with polygon size/position?")
— NO usable law.** Per-game best depth-balance (argmax over v7/db0.2..0.5, 13 games) vs polygon
geometry: all |r| ≤ 0.23 (height +0.23, far-width +0.23, foreshorten +0.21). best_db is scattered
(5 games want v7, 4 want db0.3, rest split). The db0.4 *near-gain* does track field POSITION in
frame (near_y +0.51, bottom-gap −0.51, center_y +0.48) — Mark's "closer camera → bigger near
balls" direction — but n=13 and the far-loss offsets it. **A training knob 3 stages downstream of
the physics is the wrong place to look for the physics.**

**(c) Direct optics (the right target) — apparent ball size IS the polygon, nearly deterministically.**
*(Cross-link 2026-12-10: these sizes come from the flat homography. Measured sizes scatter
around them per label and by place: `BALL_GEOMETRY_PHYSICS.md` G1, D2.)*
Across 63 games (every game.json with a valid 10-pt polygon), `expected_ball_diameter_px` at the
near/mid/far touchline vs polygon shape:

| relationship | r |
|---|---|
| near-ball px ↔ near-touchline pixel width | **+0.92** |
| near-ball px ↔ near-line height in frame (near_y) | **+0.90** |
| near-ball px ↔ foreground below field (bottom-gap) | **−0.90** |
| near/far size ratio ↔ 1/foreshortening | **+0.87** |

Near ball ≈ **3.5×** the far ball in every game (perspective), and the fleet splits into two
geometry families: **Dahua** (field ~half frame width, near ball ≈9–10 px) vs **Reolink** (~full
frame, ≈14–15 px) — a real ~1.5× cross-camera spread that no current detector input encodes
(crops are dewarped band pixels: band-y encodes depth *within* a camera, nothing encodes it
*across* cameras). Bonus finding: 4 stored 2024 polygons were geometrically INVERTED (near/far
swapped or raw-vs-corrected rotation space) — triggered the polygon-store cleanup (see
DECISIONS 2026-07-22).

**Conclusion / direction:** the physics is exact and computable per game
(`world_geometry.expected_ball_diameter_px`); the selector can't use it (64/65: rebalancing is
zero-sum); the detector currently trains on essentially ONE geometry (`SET_POLYGONS` →
DEFAULT_POLY_0527) so a geometry input has nothing to learn from. → **Geometry-conditioned
detector plan** (branch `feat/geometry-conditioned-detector`): expected-size input channel,
multi-geometry crop store (Dahua = labels from a reference model).
**Promotion gate = the PRODUCT VIEWPORT vs the app's framing on frozen benchmark GT v1 (match-or-beat, no
swing regression) + the same viewport comparison on a held-out Dahua game** — detector metrics
(Spencerport ceiling-far, near no-regress) are intermediate diagnostics only (Mark, 2026-07-22;
the EXP-BALL-62 lesson).
Aerial thesis: apparent size is aerial-robust while ground-plane position is aerial-fooled — a
size-reference channel lets the net learn "bigger than ground-expected here = airborne ball".

---

## EXP-BALL-65: field_depth as a selector feature (Mark's "geometry as input") — REVERTED; it suppresses near; near is a TRACKER problem, not a selector one (2026-07-21)

**Hypothesis (Mark):** condition the selector on true field position instead of correcting for
camera geometry after the fact — add `field_depth` = `world_y/field_width` (homography, 0=near..
1=far), the camera-invariant near/far axis (apparent-size `depth` bakes in frame resolution +
camera placement; a far camera makes near balls small). Implemented APPEND-ONLY (feature #15 at
the end; `load_selector` pads older nets' `keep` with False → v7 loads unchanged, product numbers
byte-identical) so it couldn't break the champion. field_depth values verified sane (range [0,1],
median 0.66, no NaN, ~23% at the far-touchline clip).

**Result (clean A/B, 14 games + v7 labels, field_depth OFF vs ON, SPC product chain):**

| SPC | near R15m | far R15m |
|---|---|---|
| v7 (champion) | 0.316 | 0.722 |
| v8 field_depth OFF | 0.316 | 0.174* |
| v8 field_depth ON | **0.158** | 0.713 |

**field_depth TRADED near AWAY** (0.316→0.158) for far — the opposite of the goal. Mechanism: the
labels from a reference model are position-biased (near gold is rare, the reference labels are noisier
near), so an explicit field-position input lets the small net LEARN that bias and suppress near
candidates. (The far "recovery" 0.174→0.713 is confounded — the OFF baseline's 0.174 was itself
the broken-baseline pnone collapse, EXP-BALL-64.) **REVERTED** from FEATURE_NAMES (the append-only
+ keep-padding backward-compat machinery in `load_selector` stays for future features).

**The load-bearing conclusion:** this is the THIRD selector-side near attempt to fail (σ was the
detector; depth-balance traded far; field_depth trades near). **Near is a TRACKER-DYNAMICS problem,
not a selector one** — consistent with the near-autopsy (fast near ball → Viterbi takes the
miss-state and the Kalman coasts away; 11/19 near misses were the miss-state over a rank-1 near
ball). The next near lever is the tracker's near-ball miss-state cost / transition model, NOT the
selector features. Selector reasoning (camera-invariance) was correct; the empirical answer is that
the selector isn't where near breaks.

*OFF baseline far 0.174 is the broken-baseline pnone collapse (14 of v7's 15 games); the faithful
15-game baseline (v8base) is training to establish a clean reference.

## EXP-BALL-64: selector depth-balance (v8) — near recovers but TRADES far; camera-invariance matters; v8 doesn't reproduce v7 → NOT promoted (2026-07-21)

**Hypothesis (from the near-autopsy, EXP near 2026-07-20):** the selector is UNDER-confident on
near-camera balls (near gold is scarce), so up-weighting near training samples by inverse
field-depth frequency lifts near without hurting far.

**Method:** the selector trainer with `--depth-balance` (new knob; trainer removed from the repository, private archive) on 14 training games' v7 labels, held-out
spc+iron. Three banding iterations, each committed — the arc is the finding:
1. global apparent-diameter bands → **no-op** (quantile bands are equal-count by construction);
2. per-game apparent-diameter (Mark: apparent size depends on polygon+frame-size, conflates cameras);
3. **camera-invariant FIELD DEPTH** (Mark: camera isn't fixed — a far camera makes near balls small):
   `world_y/field_width` from each game's homography, 0=near..1=far. Band counts confirmed near is
   genuinely the sparse band (near 6679 vs far 21864, 3.3x) in camera-invariant space.

**Result (field-depth, product chain w/ learned pnone, SPC held-out):**

| SPC | learned-argmax near | product near R15m | product far R15m |
|---|---|---|---|
| v7 (champion) | 0.30* | 0.316 | **0.722** |
| v8 db0 (baseline retrain) | 0.30 | 0.316 | **0.174** |
| v8 db1.0 (field-depth) | **0.389** | **0.474** | 0.530 |

Depth-balance WORKS as a lever: within the v8 pipeline it lifts near 0.316→0.474 AND rescues far
0.174→0.530 (better pnone calibration). Iron near 0.438→0.625. **BUT vs the champion it TRADES:
near +0.158, far −0.192 — not a free win.** And critically **my v8 BASELINE does not reproduce v7**
(far 0.174 vs 0.722 through the tracker; per-frame learned-argmax far is healthy 0.373, so the net
is fine — its `pnone`/miss-state calibration is off). Cause (verified 2026-07-21 after preserving
v7's recipe, now in the private archive): v8 trained on 14 of v7's 15 games (pittsford0507
dump cleared) + the selector's seed/val-split→temperature→`pnone` sensitivity; NOT dump staleness
(dumps predate the labels). **Decision: v7 stays champion; v8 NOT promoted. v8 differed
from v7 in training set (14 vs 15 games) and in calibration.**

**Deeper finding:** even v7's product NEAR is only 0.316 (raw tracker w=1.0 miss=0.9 was 0.067) —
the near ball is a TRACKER-DYNAMICS problem (fast near ball, Viterbi miss-state coasts away; the
autopsy's 11/19 near misses were the miss-state), not purely selector confidence. Selector
reweighting helps but can't fully fix it. Next direction (Mark 2026-07-21): make the model
**geometry-conditioned** — feed camera-invariant field position (polygon-derived) as an INPUT
FEATURE, not just a balancing weight, so near/far is a learned, camera-adaptive concept.
The `--depth-balance` knob + camera-invariant field-depth code stay as validated infrastructure.

*v7 learned-argmax near from EXP-BALL-44 protocol; product numbers this entry.

---

## EXP-BALL-63: STABILIZATION PAIR VERDICT — ceiling-neutral, ordering leans stab (within noise); refreshed data sets a NEW best ceiling (2026-07-20)

The decisive pair: hm_ctrl_cur vs hm_ctrl_stab — same seed (123), same recipe (gray3, full-40,
no patience), same-day stores with IDENTICAL positives (EXP-BALL-60), differing ONLY in
`--stabilize` decode. Held-out Spencerport (134 GT):

| SPC | ctrl_cur (raw) | ctrl_stab (stabilized) |
|---|---|---|
| CEILING far R15m | **0.974** | 0.965 |
| CEILING all / med | 0.978 / 2.2 m | 0.970 / **1.5 m** |
| rank-1 far | 0.11 | **0.22** |
| score-argmax far | 0.165 | **0.243** |
| DEPTH-CAL argmax far | 0.322 | **0.339** |

**Verdict: stabilized training data is ceiling-NEUTRAL (delta = 1 ball) with a consistent lean
toward better far ordering and tighter candidate precision — every ordering metric favors stab,
but each individually sits inside the argmax variance band (±0.078). Decision: `--stabilize`
stays opt-in for training; not mandated.** The remaining stabilization stakes: (a) deploy-time
gust tail (A/B #2, awaiting the seg7/seg11 gust GT), (b) the diff5 x stabilization interaction
(diff5_stab/diff5_cur twins running) — jitter-freed diffs were the encoding's surviving hope.

**Side finding: ctrl_cur's 0.974 ceiling-far is the NEW BEST** (hn4 0.965) — the data REFRESH
alone (the reference labels changed since v2, plus the repaired 05.10 segments) buys ~1 ball.
The champion recipe on current data beats the frozen champion artifact. Also: ctrl_stab's
full-40 gates-off tracker row collapsed like the patience runs — the "patience causes flat
scores" theory (EXP-BALL-61) is WRONG; eval_tag's gates-off protocol + the research tracker
simply can't hold a track, for any checkpoint. Selection quality is measured by the product
chain / viewport benchmark (EXP-BALL-62), not that row.

## EXP-BALL-62: the PRODUCT chain was the untapped measurement, not temporal coherence — viewport benchmark + swing metric + viewport labeling (2026-07-19)

Mark: temporal coherence is THE feature of a game ball — why untapped? Investigation: it wasn't.
The product stack (learned listwise selector v7 -> Viterbi ``rerank`` with physics transitions,
miss state, aerial bridge, OOB pin -> Kalman RTS -> planner) already implements it; the CAMPAIGN
was measuring the old research tracker (``track_ball``) instead. Full-chain replay on cached dumps,
scored on Mark's bar (planned viewport vs the app viewport on GT frames, capture = ball inside the
view):

| GT frames | OUR capture | App viewport capture | ref-missed frames -> OUR capture |
|---|---|---|---|
| Spencerport clip (hn4 cands, 134 GT, adversarial for the reference) | 0.724 (med 96 px) | 0.060 | 126 -> **0.730** |
| WHOLE windy Fairport (hn2 cands, 206 GT) | **0.971** | 0.243 | 156 -> **0.962** |

Remaining visible gaps: NEAR+MED on the hard clip (0.42, n=19) and the last ~27% of ref-missed far.
**Swing metric** (round-trip pan whips of the planned path): whips are RARE (1-2/game); the dominant
divergence mode is sustained aim difference vs the app's framing (42-54% of runtime) and GT sides with US
87:6 / 101:16 during it. New tooling (committed): swing/divergence segment finder,
``build_viewport_label_queue`` + ``viewport-label.html`` (label the EXPECTED RENDERED OUTPUT:
focal point + view width, scrubbable padded segments, interpolation for airborne spans) — Mark's
viewport labels become the product benchmark for all selector/planner changes.

## EXP-BALL-61: ph1v2 — person co-training costs the ball channel nothing; tracker-collapse PATTERN across the early-stopped re-runs (2026-07-19)

ph1v2 (out_ch=2, person sidecar, v2 store, early-stop ep23 best@13): ceiling-far **0.957**
(hn4/ctrl 0.965, -1 ball = noise) — the person head is free. Near-band best-in-family (rank-1
0.74, argmax-near 0.947); far ordering weak (argmax 0.104). PATTERN: all three patience-10
re-runs (diff5, sig50, ph1v2) collapse the eval's built-in tracker while full-40 ctrl did not —
best.pt selection on the discredited val-crop proxy favors flat score fields. **Protocol going
forward: full-40, no patience (as the ctrl_stab/ctrl_cur pair runs).** ph1v2's real payoff is the
person CHANNEL as a selector feature (candidate-on-person penalty) — next selector experiment,
scored on the viewport benchmark.

## EXP-BALL-60: the v2 twin is UNREPRODUCIBLE — label drift, hidden 4x human upweighting, archive corruption; pivot to the stab/cur PAIR design (2026-07-19)

Building `crops_reolink_stab` as a "v2 twin" (same 15 games via the new `--games` pin, same
recipe, `--stabilize`) surfaced four buried facts:

1. **Reference-label drift:** per-game reference-crop filename overlap with v2 is only **15-35%**
   (every game) — the reference labels changed since v2 was frozen (2026-07-01). v2's exact
   labels cannot be re-selected from today's inputs; any "same recipe" rebuild is a data refresh.
2. **v2's human crops are 4x-duplicated:** 6,104 human rows = 1,526 unique files, each EXACTLY 4
   rows — the historical store took ~4 append-mode `build_human_crops` passes. hn4/ctrl trained
   with human crops silently upweighted 4x. Part of the de-facto recipe nobody knew about.
3. **GT-neg drift:** stab's `--use-gt` mining produced 480 negs vs v2's 480 with **zero filename
   overlap** — the human-GT frame population has grown/changed since the hn4-era mining.
4. **Archive corruption (REPAIRED):** five 05.10 Upper 90 segments on F: are corrupt mid-file
   (CPU and NVDEC both die at frame ~1949; v2-era build read them fine → degradation since
   early July). Restored from the original D: recording dir (corrupt copies kept as `*.corrupt`).
   First attempt misattributed this to NVDEC session contention from a concurrent decoder — a
   60-frame solo probe "passed"; the deep probe found the truth. Same-day lesson as the wind
   sampling: shallow probes lie.

**Decision — pair design:** stabilization is isolated by TWO stores built from today's inputs by
the same deterministic pipeline, differing ONLY in `--stabilize`: `crops_reolink_stab` (built;
05.10 patched post-repair) vs `crops_reolink_cur` (chain running). `hm_ctrl_stab` vs `hm_ctrl_cur`
(gray3, full-40, no patience, seed 123) is the decisive comparison; hn4 anchors by recipe through
ctrl_cur. The v2-replication attempt (row-level human de-dup/re-dup etc.) was abandoned as
unfalsifiable archaeology.

**Pair symmetry, measured (stab v4 `7cdb9528` 83,924 vs cur v3 `4de2df29` 83,928):** positives
46,771/46,774 IDENTICAL (3 edge-of-crop casualties of the shift correction); human 3,913/3,914;
GT-neg frames 480/480 = 100%; background negatives 74% shared (the stabilized label coords nudge
the rng acceptance stream — sampling policy identical, specific patches differ; inherent to the
treatment and the least identity-sensitive row class). The pair premise holds where it matters.

## EXP-BALL-59: diff5 verdict — ceiling matches hn4 EXACTLY, far score-ordering WORSE; encodings don't pay on clean data (2026-07-19)

**hm_diff5** (5-ch signed-diff prelude, warm-started from the rescued ep8 ckpt, early-stop ep18
best@8, v2 store) — official eval + sweep on the Spencerport G1 clip (134 GT):

| SPC 134 GT (same rows) | ctrl (gray3) | diff5 | sig50 |
|---|---|---|---|
| CEILING far R15m | 0.965 | **0.965** | 0.913 |
| score-argmax far | 0.261 | 0.122 | ~0.12 (local 0.235) |
| DEPTH-CAL argmax far | 0.357 | 0.383 | — |
| best far config (a0.3 σ8 vmax3.5) | **0.861** | 0.443 | — |

The signed-diff channels PRESERVE detection (ceiling identical to the digit) but degrade far
score-calibration — under every comparable selection row ctrl wins. **On clean (unstabilized) data
the encoding thesis fails**; its surviving motivation is jitter-sensitivity — exactly what the
stab/cur twin round isolates. Caveats: warm-start + patience-10 (best.pt chosen by the discredited
val-crop proxy) vs ctrl's full-40; single seed.

## EXP-BALL-58: sig50 (σ=5) REJECTED on three readings — σ=4 confirmed; laptop DirectML eval path certified (2026-07-19)

**σ probe UP** (Mark's sign correction of the brief; σ-down sweep was void per EXP-BALL-50).
`hm_sig50` = hn4 recipe at σ=5.0, v2 store, early-stop ep18 (best@8). Three independent reads:
(1) LOCAL laptop stride-4 eval: ceiling-far **0.948** (hn4 0.965), argmax far 0.235;
(2) OFFICIAL server eval: ceiling-far **0.913**; (3) the built-in tracker COLLAPSES (far R15m
0.009, median 87 m) — σ=5's broader/flatter targets produce a score field track_ball cannot use.
**σ=4 stays the operating point; σ direction is closed both ways.**

**Laptop eval path certified:** hn2 re-run locally (Iris Xe DirectML, ONNX export, product
inference path, stride 4) reproduces the server anchors TO THE DIGIT (ceiling ALL 0.955 / far
0.948; argmax ALL 0.351), ±1 ball on band splits. Local evals are now bankable (~8.5 s/frame —
also re-confirming the iGPU product-floor problem). Mark's phase-union trick (stride-8 phase-0 ∪
phase-4 ≡ stride-4, valid because per-frame inference depends only on its own 3-frame history)
halved the second model's cost.

## EXP-BALL-57: wind sway MEASURED — episodic 10-13px roll gusts, 5-60px cumulative excursions, and ~6x mask-clipping on windy games; band-alignment experiment APPROVED (2026-07-18)

**Trigger:** Mark — would feat/camera-stabilization help the detection experiments? First pass
(300 consecutive mid-segment frames, center patch) said no: sub-pixel sway on calm AND windy games.
**Mark rejected it (correctly): gusts are episodic and the effect is cumulative.** Redone properly
on the windy 06.06 Fairport morning game (Mark: camera visibly moving "a foot side to side"):

1. **Audio-guided gust sampling** (loudest second per segment, L/C/R band patches): peak windows hit
   **10-13 px single-frame shifts at the band EDGES** (L 12.8 / R 10.2 vs C 4.2 = mast ROLL — the
   center-patch measure was structurally blind to it). Whole-game exposure (337 windows): 38% of
   moments >2 px, 5.6% >4 px, max 18.2 px — material diff-channel halo contamination.
2. **Cumulative excursion vs segment-start reference** (Mark's point — the polygon/homography are
   fitted ONCE): median 5-6 px, p90 11-18 px, p99 ~50 px, max 62 px; >5 px more than HALF the game,
   >10 px a quarter of it. Every geometry consumer (mask, in-field gates, expected-size, METERS) is
   silently off by the excursion for most of a windy game.
3. **Mask-clipping rate** (does drift actually cost recall?): reference balls outside the static
   far-margin mask = **21.2% windy Fairport vs 3.66% calm Spencerport** (calm baseline = genuine
   aerial/OOB exits; windy figure includes some reference junk but the gap is ~6x). Masked pixels are
   ZEROED before detection — a clipped ball is undetectable by construction, and windy-game TRAINING
   crops may contain zeroed balls with Gaussian targets painted on black (store-quality implication,
   unquantified).

**Decision (delegated by Mark): the experiment is WORTH IT — per-frame band-alignment correction,**
not the full feat/camera-stabilization port: estimate global band shift vs the polygon's reference
frame (phase-correlation, ~ms/frame) and offset the band-crop window before masking/detection.
Method lesson recorded: episodic phenomena need signal-guided sampling (audio→wind) and
edge-sensitive spatial coverage; two consecutive "clean" thin samples were wrong.

**Mark upgraded the scope (2026-07-18): stabilize-first for everything camera-motion-sensitive** —
build the correction into the pipeline (`BandStabilizer` in `iso_warp`, `--stabilize` through
detect/build/mine/eval/dump, all committed), re-run the lever round on stabilized data, run the
store build on the server while FORTNITE-OP works the unstabilized twins.

**A/B #1 result (same-day): hn4 raw vs `--stabilize`, windy Fairport seg8 — 175 human GT, NO
effect at moderate wind.** Candidate ceiling IDENTICAL to the digit (0.954/0.971/0.983 @R5/10/15m);
tracker argmax far 0.310 raw vs 0.293 stab (inside the ±0.078 argmax variance band). Seg8's
excursions (≤17 px vs the 400 px far margin) never push balls out of the mask. Two implications:
(1) the deploy-time geometry benefit concentrates in the extreme tail, not typical wind;
(2) the whole-game 21% reference-track clipping figure was inflated by reference junk + extreme
segments. Side-finding: the app's own framing collapses on the windy span (far R15m 0.063 vs our
0.310) — wind hurts the app's framing far more than our detector→tracker.

**A/B #2 pending — the extreme tail, with real GT (Mark labeling):** gust scan (1 Hz phase-corr
excursion series) found seg16 sits at a SUSTAINED ~50 px displacement from its segment start
(median 50.1, max 92.9) with its first 1300 frames in active second-half play; seg15 gusts to
16 px. Far-label sets built + served: `wind_fair0606_seg16_50px` (163 frames, the decisive set)
and `wind_fair0606_seg15_gusts` (278 frames, displacement-stratified bonus). Once labeled, re-run
both arms over 89200-96418 → ceiling-vs-excursion curve decides whether deploy-time stabilization
ships. Training-data effect (jitter-free stacks for diff encodings) is tested separately by the
`crops_reolink_stab` twin round regardless.

## EXP-BALL-56: size_cont_w with REAL measured sizes — catastrophic collapse; term unusable as implemented (2026-07-18)

**Setup:** EXP-BALL-47 Phase-4 wiring landed (candidates/2: `blob_diameter` in product code;
runtime + dumps emit per-candidate size in source px; ball_select reads both schemas). First live
test: sweep `size_cont_w ∈ {2,4,8}` on the strong physics family against `cands_spc_ctrl.pkl`
(which carries real measured sizes).

**Result:** collapse at every weight — `a0.3 sig8 vmax3.5` goes FAR **0.861 → 0.009** the moment
szc>0 (ALL 0.754 → 0.02–0.07). **Mechanism:** the term charges `w·(act−exp)²` on RAW pixel sizes,
and auto-measured blob diameters are extremely noisy (a far ball flickers ~3→15 px under 0.07 bpp
compression), so every legitimate transition pays a huge penalty and the track freezes onto
statics. EXP-BALL-47's szc=8 coach-rejection was a clean hand-measured case — it does not transfer
to measured sizes.

**Conclusion:** do NOT enable `size_cont_w` in the shipped config. The size PLUMBING stays (sizes
in candidates/2 are cheap and feed selector features/diagnostics); the continuity TERM needs a
noise-robust redesign before retry (ratio/log-scale penalty + Huber/cap, or a smoothed size
estimate). The person-CHANNEL route (ph1v2, training now) is the more promising anti-head lever.
Data: szc rows appended under "##### SPC ctrl szc sweep #####" in sweep_encoding.log.

## EXP-BALL-55 VERDICT (2026-07-18 01:26): CONFOUND CONFIRMED — the control reproduces hn4's ceiling TO THE DIGIT; the lever batch is VOID; plus a new finding: far-argmax has large seed variance

**`hm_ctrl`** (exact hn4 protocol — from-scratch, 40 ep, no patience, same box/venv — on the restored
hn4-era store view, index sha `abb28320dd23cc08`):

| metric (R15m) | ctrl | hn4 (EXP-BALL-46) | batch (51/52/53) |
|---|---|---|---|
| ceiling ALL / FAR / NEAR | **0.970 / 0.965 / 1.0** | 0.970 / 0.965 / 1.0 | 0.93–0.948 far |
| score-argmax NEAR | **0.895** | 0.895 | 0.684–0.895 |
| score-argmax FAR | 0.261 | 0.339 | 0.209–0.270 |

1. **Ceiling and near-argmax reproduce hn4 EXACTLY** → the code path is clean and the in-place store
   mutation (−480 GT negs, +782 corrnegs) fully explains the batch's ceiling cluster.
   **EXP-BALL-51/52/53's lever conclusions are VOID as comparisons vs hn4** — the levers were never
   tested on hn4's data. Re-runs (diff5 / sig50 / ph1v2, all `--index-version 2`) queued on FORTNITE-OP.
2. **NEW FINDING — far-argmax seed variance is large:** identical protocol + identical data produced
   far-argmax 0.261 (ctrl) vs 0.339 (hn4) — a ±0.04–0.08 band from the unseeded draw alone, while
   ceiling-far reproduced to 3 digits. Implication: **single-run far-argmax deltas smaller than ~0.08
   are not interpretable**; ceiling-far is the stable per-run gate metric; argmax comparisons need
   either seeds or replicates. The batch's far-argmax spread (0.209–0.270) vs the hn4/ctrl anchor pair
   (0.261–0.339) overlaps — the levers' far-argmax "regressions" were likely mostly store + noise.
3. **Log hygiene:** the "##### SPC hn4 (baseline)" section in `sweep_encoding.log` is UNRELIABLE —
   its source pkl (`cands_spc_hn4.pkl`) does not exist and its rows duplicate df3's (stale artifact of
   the 07-17 aborted-chain window). hn4's anchor numbers remain EXP-BALL-46's, from `hn4_spc_clip`.
4. **1060 characterization (task follow-up):** batch-1 = 2,465 ms per 1552×2560 tile on the shipped
   hn2 ONNX; **batch>1 is impossible with the current export** (batch dim is static — "Expected: 1").
   If dump turnaround ever matters, re-export with a dynamic batch axis first, then re-measure.

## EXP-BALL-55: the batch's confound FOUND — crops_reolink was MUTATED IN PLACE by the hn5 chain; df3/sig30b/ph1 all trained on hn5's data, not hn4's; CONTROL running (2026-07-17)

**Trigger (Mark):** three unrelated levers landing within 0.009 of each other and below BOTH
baselines is systematic, not scatter — design the control to DISCRIMINATE. Candidate 1 (hn4 was
warm-started) is ELIMINATED: `train_hn4.ps1` shows from-scratch, full 40 ep, no `--resume` (the
external brief's "warm-start lineage" description was wrong). Candidate 2 (patience undertraining)
cannot explain df3, which ran the full 40. Digging further found candidate 3:

**The store hn4 trained on is NOT the store the batch trained on.** `crops_reolink` index snapshots:
- `index.prehn5.json` (hn4's store): 83,459 items, train **77,916** (= hn4's training log exactly),
  480 GT-guarded negs present, **0 hn5 negs**.
- `index.json` (current — what df3/sig30b/ph1/ph1b ALL trained on): the hn5 chain **removed the 480
  GT-guarded negatives and added the 782 hn5 negatives in place** → train 78,218. That is
  hn5's data configuration — the negative set EXP-BALL-46 proved over-suppresses far balls (hn5
  far-argmax 0.148, family worst). Every batch run inherited it silently.

**CONTROL (running, `hm_ctrl`):** exact hn4 protocol — from-scratch, FULL 40 epochs, NO patience,
default σ/encoding, same box/venv, our branch code (default path proven byte-identical) — on a
restored hn4-era store VIEW (`crops_reolink_hn4era`: prehn5 index + junction to the shared crops
dir; all 83,459 files verified present; train=77,916 confirmed at startup). Readout ~07:00 07-18.
Interpretation: ceiling-far ≈0.965 → code path clean, store mutation was the confound, **the whole
lever batch (51/52/53) is VOID** and levers re-run on the hn4-era view; ≈0.93 → confound is
elsewhere (seed/code) — investigate before any re-run.

**Durable fix this mandates (queued):** stores must stop being mutated in place — mining writes a
NEW index version (`index_vN.json`) + the trainer takes an explicit index/version argument, so every
run records which data it saw. The silent-mutation hazard cost this batch ~3 GPU-days.

## EXP-BALL-54: the val-crop proxy INVERTS on this batch — worse than no metric (2026-07-17)

**Finding (Mark: worth its own entry):** across the five-run batch, val-crop recall ordering has NO
positive relationship to held-out quality — it inverts at the extremes:

| run | val proxy | held-out far argmax |
|---|---|---|
| ph1b | **0.410** (best) | 0.270 |
| df3 | 0.403 | **0.209** (worst) |
| ph1 | 0.397 | 0.226 |
| sig30b | 0.379 | 0.235 |
| hn4 | 0.368 (worst) | **0.339** (best) |

This is the third and decisive confirmation of the EXP-BALL-46 lesson ("val-crop recall ≠ held-out
quality") — now with a full anti-correlated table. **Implication: the proxy has been steering
`best.pt` checkpoint selection, the new `--patience` early-stop, and possibly earlier decisions —
an inverted metric is worse than no metric.** (The EXP-BALL-55 store confound may explain part of
this batch's inversion — the proxy val split lives in the same mutated store — but hn4-vs-hn2 era
data already showed the same sign.) Mitigations until a better selector exists: (a) treat val-crop
recall as a TRAINING-HEALTH signal only; (b) patience stays acceptable for wall-clock but
checkpoint SELECTION should prefer late/multiple candidates dumped against held-out (e.g.
`--save-every` + a cheap held-out mini-dump per candidate — queued); (c) never promote on proxy
numbers — G1/G2 only.

## EXP-BALL-53: ph1 person head (out_ch=2, yolo26n sidecar) — G1 FAIL on far; near preserved; val proxy now fully discredited (2026-07-17)

**Hypothesis (EXP-BALL-47 Phase-4 / external brief):** a 22 cm ball ≡ a 22 cm head, so a person-center
channel on the shared backbone is the only context that can separate them; ball channel should stop
firing on heads.

**Method:** person supervision WITHOUT a store rebuild — yolo26n over the STORED gray crops
(vision-calibrated recipe: never upscale + two-scale union @ thr 0.20; naive 1280-letterbox upscaling
detected NOTHING), annotated on FORTNITE-OP's 3060 Ti (79,183 crops, 100% of train covered, 1.85 h).
`--person-sidecar` + masked person loss (λ=0.5), out_ch=2. Two legs: `hm_ph1` (crashed at ep26 when
the box was game-loaded — peak ep20 rescued) and `hm_ph1b` (resumed overnight from ep20, early-stopped
ep25, val 0.410 @ep15 — the family's highest-ever proxy). Both dumped + swept, same protocol.

**Result (R15m, 115 far / 19 near) — the full batch:**

| run | ceiling FAR | argmax FAR | argmax NEAR | val-proxy peak |
|---|---|---|---|---|
| **hn4 (champion)** | **0.965** | **0.339** | 0.895 | 0.368 |
| df3 (EXP-51) | 0.939 | 0.209 | 0.789 | 0.403 |
| sig30b (EXP-52) | 0.93 | 0.235 | 0.842 | 0.379 |
| ph1 (ep20) | 0.93 | 0.226 | **0.895** | 0.397 |
| ph1b (resumed) | 0.93 | 0.270 | 0.684 | 0.410 |

**Conclusion: FAIL on the far gate; the least-bad of the batch.** ph1 ties hn4 on near-argmax (the
person head costs nothing near) and posts the batch-best far ranking (P(rank≤3) 0.42); ph1b's far
argmax 0.270 is the batch best but its near collapsed (0.684) — the extra proxy-val epochs traded
near ranking away. **The val-crop proxy is now fully discredited for model selection:** its ordering
across this batch (0.410 > 0.403 > 0.397 > 0.379 > hn4's 0.368) has NO relationship to held-out
quality (hn4 best, df3 worst). Person-channel value likely lives at the SELECTOR (centroids/size
gate — the original EXP-BALL-47 Phase-4 plan), not in the ball channel itself.

**Open question the whole batch raises — RUN VARIANCE:** every new run (three different single
levers) landed ceiling-far 0.93–0.939, below even hn2's 0.948. Either all three levers coincidentally
cost ceiling, or hn4's 0.965 is partly a favorable unseeded draw. **Next: a seeded/plain hn4-recipe
CONTROL re-run under patience (~6 h) to size run-to-run variance before interpreting any of these
gaps as real** — and before spending on the next lever.

## EXP-BALL-52: sig30b (fixed σ=3, CORRECTED sweep) — G1 FAIL; σ=4 stays champion (2026-07-17)

**Hypothesis (EXP-BALL-49 follow-up):** the ball is ~4–17 px but σ=4 paints a ~16 px target blob;
a sharper fixed σ=3 should stop training the net to fire on head-sized blobs (a "half-measure"
toward dynamic-σ). This redoes the run the σ-precedence footgun voided (EXP-BALL-50) — the first
training where `--sigma` actually took effect.

**Method:** `hm_sig30b` = from-scratch hn4 recipe + `--sigma 3.0` + `--patience 10` (new flag; run
early-stopped at ep33, peak val 0.379 @ep23 — patience saved ~4 h). Same held-out dump + sweep
protocol as df3/hn4.

**Result (R15m, 134 GT: 115 far / 19 near) vs hn4:**

| metric | sig30b | df3 (51) | hn4 | verdict |
|---|---|---|---|---|
| ceiling ALL / FAR | 0.94 / 0.93 | 0.948 / 0.939 | 0.970 / 0.965 | FAIL (far bar .955) |
| score-argmax ALL / FAR / NEAR | 0.321 / **0.235** / 0.842 | 0.291 / 0.209 / 0.789 | 0.418 / **0.339** / 0.895 | FAIL (far bar .32) |
| far rank r1 / P(≤3) / med / absent | 0.18 / 0.35 / 6 / 0.07 | 0.15 / 0.26 / 7 / 0.06 | (hn4 better) | — |

**Conclusion: NEGATIVE.** σ=3 regressed far argmax ~30% relative vs σ=4 (0.339→0.235) and shaved
the ceiling too — sharper targets did NOT sharpen far discrimination; they cost recall across the
board (a 3–4 px far ball may simply need the broader supervisory blob to accumulate gradient).
Both of the brief-driven levers (diff encoding, target sharpness) have now failed the same gate in
the same direction; **the hn4 recipe (gray3, σ=4, GT-guarded hard negatives) remains champion.**
Depth-scaled dynamic-σ (σ≈ball radius: ~1.5 far / ~5 near) is a DIFFERENT claim than fixed σ=3 and
remains runnable after `crops_reolink_dyn` depth completion — but two same-family failures argue
for letting the ph1 person-head result (and its held-out eval, running now) pick the direction
before more σ spend. Data: `cands_spc_sig30b.pkl`, `G:\ballresearch\encoding\{train_sig30b.log,
sweep_encoding.log}` (incl. same-protocol hn4 baseline rows appended by the chain).

## EXP-BALL-51: df3 signed-diff encoding — G1 FAIL; far discrimination REGRESSES vs hn4 (2026-07-16)

**Hypothesis (external brief + Jmot re-analysis):** replacing the two redundant gray history frames
with signed differences `(g_t, g_{t-1}-g_{t-2}, g_t-g_{t-1})` hands layer 1 a pixel-level,
direction-preserving motion signature (a ball moving > its diameter/frame leaves a clean ± lobe
pair), un-stranding the temporal signal and improving ball-vs-distractor discrimination — the thing
hn2/hn4/hn5 hard negatives have been patching.

**Method:** `hm_df3` = from-scratch hn4 recipe (crops_reolink + GT-guarded negs, base 24, 40 ep,
σ=4) + `--input-encoding diff3` (EncodingPrelude, in-graph — see the exp/detector-diff-encoding
branch). Val-crop peak 0.403 @ep17 (best in family on the weak proxy; new bests at eps 1,2,3,4,8,17
— gaps 1,1,1,4,9 — then 23 dry epochs; loss still falling = crop memorization). Dump + sweep on the
held-out Spencerport clip (134 GT: 115 far / 19 near), frame-aligned with the hn4 protocol.

**Result (R15m) vs hn4 (EXP-BALL-46):**

| metric | df3 | hn4 | verdict |
|---|---|---|---|
| ceiling ALL / FAR / NEAR | 0.948 / 0.939 / 1.0 | 0.970 / 0.965 / 1.0 | FAIL (bar: far ≥ .955) |
| score-argmax ALL / FAR / NEAR | 0.291 / **0.209** / 0.789 | 0.418 / **0.339** / 0.895 | FAIL (bar: far ≥ .32) |
| far rank: r1 / P(≤3) / med-rank / absent | 0.15 / 0.26 / 7 / 0.06 | (hn4 better across) | — |

**Conclusion: NEGATIVE, both gates failed.** The encoding didn't just fail to move far-argmax — it
regressed it ~40% relative (0.339→0.209), with near-argmax also down (0.895→0.789) and ceiling-far
slightly down. The val-crop proxy (0.403, family-best) was again anti-correlated with held-out
quality — third confirmation of the EXP-BALL-46 lesson. Plausible mechanism for the regression:
collapsing appearance to ONE gray frame costs more far-band discrimination than the diff channels
return (far balls are slow in most GT frames → weak diff signature; compression flicker lives at
ball scale → noisy diffs; and the GT-guarded hard negatives were mined against gray3 models'
confusions). **Per the plan gate: the motion/color thesis is re-examined before any superstore /
chroma build — the 55 GB store is NOT justified on this evidence.** A softer variant (replace only
one history frame, keep two appearance frames) is a possible cheap follow-up but is NOT queued.
The diff3 machinery stays (default-off, byte-identical, tested) — the negative result is the value.
Data: `G:\ballresearch\<run>\cands_spc_df3.pkl`, `G:\ballresearch\encoding\{train_df3.log,
sweep_encoding.log}`; checkpoint `runs/hm_df3/best.pt` (ep17).

## EXP-BALL-50: the σ sweep is VOID — a CLI-σ precedence footgun trained hm_sig30 at σ=4; fixed (2026-07-15)

**Trigger:** pre-flight verification of the "in-flight σ sweep" (EXP-BALL-49's `sigma_exp` task) before
reading its results.

**Finding — the footgun:** `HeatmapCropDataset.__init__` did
`self.sigma = data.get("summary", {}).get("sigma", sigma)` — the store summary **always** won over the
constructor/CLI σ, so `train_v4_heatmap --sigma X` on a prebuilt store silently trained at the store's
build-time σ. Verified against the actual sweep launcher (`G:\ballresearch\selector\sigma_exp.ps1`): it
ran `training.train_v4_heatmap --out G:/ballresearch/<run>/crops_reolink --sigma 3.0` with **no
rebuild**, and `crops_reolink`'s summary records `"sigma": 4.0`.

**Verdict on the sweep:**
- **`hm_sig30` trained at σ=4.0, not 3.0 — it is an hn4-recipe replica** (val-crop recall ~0.39 matches
  the hn4 family) and says nothing about target sharpness. Do not read `cands_spc_sig30` as a σ=3 result.
- The sweep never completed anyway: `sigma_exp.status` stuck at "dump sig30" since 07-14 17:41, the σ=2.5
  arm never started, no `sigma_exp.done`.

**Second footgun in the same family (fixed together):** `_DynSigmaDataset`/`_DepthDataset` silently
substituted a mid-field default for a missing per-item `depth` (`r.get("depth", 0.5)` / `0.0`), so
`--dynamic-sigma` on a depth-less store would have trained EVERY positive at one constant σ≈3.25 without
erroring. The live risk is real: `crops_reolink_dyn` is **partially** depth-recorded (21,133 of 45,164
positives) — it looks depth-ready and isn't.

**Fix (this commit):** (1) σ precedence — `--sigma`/constructor σ default is now a `None` sentinel; an
explicit value WINS over the store summary, `None` defers to it (fresh builds default 4.0); (2)
`require_positive_depth()` hard-fails `--dynamic-sigma`/`--far-weight` when any positive lacks `depth`,
and the datasets read `r["depth"]` strictly. Unit tests cover both.

**Next:** re-run the sweep corrected (σ=3, σ=2.5 + dynamic-σ after completing `crops_reolink_dyn` depth
coverage) — scheduled after the current multi-game hn2/4/5 dump batch drains the GPU.

## EXP-BALL-49 [CORRECTED 2026-07-14]: dynamic-σ WAS wrongly dismissed — ball size DOES vary ~4→17px with depth; my "constant size" was a flawed measurement (2026-07-13/14)

**CORRECTION (2026-07-14, after Mark challenged the constant-size claim — he was right):** the
conclusion in the original entry below (dynamic-σ dead, ball size constant) is **WRONG**. Two errors:
1. **Wrong warp.** I explained `FieldWarp` (`training/data_prep/field_warp.py`, which normalizes ball
   size from a size-vs-row gradient) — but that is unused training code. The ACTUAL product warp is
   `CropIsoWarp` (`video_grouper/inference/iso_warp.py`): a plain field-band crop
   (`img[y_top:y_bot]`) + a single **isotropic** `cv2.resize` by `scale=target_width/src_w` (same
   factor both axes). It does NOT depth-normalize — its size normalization is CROSS-CAMERA angular
   scale only (Dahua vs Reolink panorama width). Perspective is preserved, so far balls ARE smaller.
2. **Flawed measurement.** My "constant ~6px" area-threshold blob measure captured the ball's
   ~constant bright specular CORE, not its true extent — it badly under-measured near balls (17px→5px).

*(Cross-link 2026-12-10: "exact" below is superseded. The homography misses held-out lines by
69-112 px; see `BALL_GEOMETRY_PHYSICS.md` G1, D2.)*
Geometry (a projected 22 cm ball via the field homography — exact, not a pixel measure) shows the real
gradient:

| depth (far→near) | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| Cleveland diam px | 3.8 | 6.0 | 8.5 | 11.2 | 14.2 | 17.5 |
| Spencerport diam px | 3.8 | 5.7 | 7.9 | 10.3 | 13.0 | 15.9 |

A **4–4.6× range**. So **dynamic-σ IS motivated**: fixed σ=4 (target blob ≈16px) fits NEAR balls
(~17px) but is ~4× too big for FAR balls (~4px) — exactly the weak band. A depth-scaled target σ
(tight far ~1.5, broad near ~5) matches the ball. The eval-integrity + reference-GPU findings below stand;
only the dynamic-σ conclusion is reversed. Next: analyze the in-flight σ=3 fixed sweep (a half-measure —
a sharper *constant* σ helps far but hurts near), then run dynamic-σ properly (depth-scaled, tuned).
Original (wrong) analysis kept below for the record.

---

**[SUPERSEDED — the reasoning below reached the wrong conclusion; see CORRECTION above]**

**Trigger:** Mark — "the heatmap blob should NOT be a constant size; the ball gets bigger/smaller with
depth" → try dynamic-σ (Experiment A: per-sample target σ scaling with field depth) as a separate
"flavor" vs a size head (Experiment B), and keep the GPU busy overnight.

**Method:** BEFORE spending GPU-hours, measure the premise directly on the champion store
(`crops_reolink`, the hn4 data). Key realization: the detector does NOT see the source panorama — it
sees `_native_iso_warp` dewarped BAND crops. Recompute each positive crop's faithful field depth exactly
as `build_heatmap_crops` records it (`depth = clip(warp.points([(bx,by)])[0][1] / bh, 0, 1)` — the
ball's warped band-y; a pure geometric transform, no decode), then measure the ball's apparent diameter
in the crop, binned by depth (n=4712 matched positive crops across Cleveland/Cuyahoga/Pittsford).

**Result — ball diameter is FLAT across field depth:**

| dby/bh depth band | n | mean diam | median |
|---|---|---|---|
| 0.00–0.20 (far) | 836 | 5.83 | 5.97 |
| 0.20–0.30 | 1331 | 5.97 | 6.18 |
| 0.30–0.40 | 402 | 6.30 | 6.68 |
| 0.40–0.55 | 297 | 5.66 | 6.08 |
| 0.55–0.90 (near) | 326 | 5.41 | 5.53 |

If anything the FAR balls are slightly BIGGER than near — the opposite of dynamic-σ's assumption.
Vision-confirmed on rendered crops (far→near): the ball is a ~6px blob everywhere; the high-depth
"near" crops mostly contain large white PLAYERS (~80px), not a bigger ball. Depth is also heavily
concentrated (median 0.255; ~95% in 0.1–0.4), so dynamic-σ (σ 2→8 over depth 0→1) would emit σ≈3.3 for
virtually every ball regardless.

**Conclusion:** Mark's intuition holds in the SOURCE panorama, but the `iso` in `_native_iso_warp` is
literal — the isometric field-plane warp NORMALIZES apparent ball size before the detector sees it. So a
FIXED σ is correct and **dynamic-σ is not just unhelpful, it is counterproductive** (it would paint
oversized targets on near balls that aren't actually bigger). Flavor A is DEAD. The `--dynamic-sigma`
code (e94de34) is kept default-off with a "dominated — see EXP-BALL-49" note (not reverted: preserves
the machinery + the documented negative result).

**Evidence-motivated replacement (running — `sigma_exp` task):** the ball is ~6px but fixed σ=4 paints a
~16px target blob — too broad. The real lever is target SHARPNESS, not depth-dependence → a fixed-σ
sweep (σ=3, σ=2.5 vs hn4's σ=4), from scratch, same recipe (`--base 24 --epochs 40`), dumped + swept on
held-out Spencerport. Chained after the Iron dump. [results pending]

**Also this session (verification, not new experiments):**
- **Eval-integrity re-verified (hn4/hn5 CLEAN):** direct scan of `crops_reolink` for held-out
  contamination → **0** crops from Spencerport 05.31 and **0** from Iron 06.15 (the 5207 "05.31" and
  5149 "irond" hits are same-date West-Seneca and trainable 06.04-Irondequoit — date/name collisions,
  not the held-out games). The EXP-BALL-48 results — the Spencerport head-to-head
  (ours 0.71 vs the reference model 0.44) and the standalone Irondequoit result (ours 0.71, no reference
  comparison) — are NOT detector-contaminated.
- **Latent leak FIXED in `train_v4_heatmap`:** its far_label `--rebuild` path guarded only Spencerport;
  `heat_0615_*` + `iron_ourloss_spans` (both = held-out Iron 06.15) would have leaked into a rebuild.
  Added `2026.06.15` + `0615` to `HELD_OUT_TOKENS`, removed the `heat_0615` training-polygon entry.
  hn4/hn5 used a separate crop-store path that excluded the held-out games (removed from the repository;
  private archive), so no
  existing model is affected — this only hardens the far_label trainer.
- **The reference aim batch is CPU/RAM-bound, NOT GPU-bound** (Mark's correction — verified), so a GPU
  training coexists with it — which is the parallelism the overnight plan uses.

## EXP-BALL-48: oob_w — oob0 tried then REVERTED (wrong metric); + we already BEAT the reference model on Spencerport 0.71 vs 0.44 (2026-07-13)

**Trigger:** the new multi-game viewport-vs-reference sweep (`sweep_viewport.py`, scores our planned
viewport vs the reference model's corrected aim across games/configs) flagged `oob0` (oob_w=0) as the best config
on BOTH Spencerport + Chili — higher reference-agreement AND fewer divergence windows.

**Method:** validated against HUMAN GT (not just reference-agreement) via `oob_eval.py` — rerank's SELECTED
pick vs `ball_labels` at R15m, far/near bands, oob_w in {0,1,2,4}, on both held-out games.

**Result (selected recall vs GT):**

| game | band | oob_w=2 (old champion) | oob_w=0 |
|---|---|---|---|
| Spencerport 05.31 | far / near | 0.384 / 0.385 | **0.412 / 0.431** |
| Irondequoit 06.15 | far / near | 0.301 / 0.433 | **0.318 / 0.523** |

Monotonic on Spencerport (oob_w 0 best → 4 worst) with fewer miss frames (7552 vs 9281). The off-field
pin (added EXP-BALL-38 for genuine ball-exits / restart spots) was pulling the track toward field
boundaries during NORMAL play → wrong picks + misses + off-frame viewport centers (the symptom that blew
up on the BU14/Chili out-of-distribution game: plan centers ran to x=-433/7960, off-frame).

**Adopted oob_w=0, then REVERTED — I'd measured the wrong stage.** The `oob_eval.py` above scored
the RAW rerank-selected pick. But the product is the PLANNED VIEWPORT (rerank -> bridge_aerial_gaps ->
kalman -> upsample -> plan_camera). Scoring that vs GT (`adjudicate.py`, R15m, on the SHIPPED pipeline)
FLIPS the result — oob_w=2 wins on BOTH held-out games:

| planned-viewport recall vs GT | oob_w=2 | oob_w=0 |
|---|---|---|
| Spencerport all / far | **0.707 / 0.682** | 0.654 / 0.615 |
| Irondequoit all / far | **0.714 / 0.562** | 0.689 / 0.523 |

So `oob_w` reverted to **2.0** (the EXP-BALL-38 default stands). The oob pin's boundary "misses" are
GOOD — the bridge/kalman coast through them onto the ball; oob0's fewer-but-wronger raw picks smooth into
worse viewport centers. **METHODOLOGY LESSON (load-bearing): evaluate configs on the PLANNED VIEWPORT vs
human GT (`adjudicate.py`), NOT raw-selected recall (`oob_eval.py`) and NOT reference-agreement
(`sweep_viewport.py`).** reference-agreement is an actively bad objective — it pulls toward the reference model's
mediocre recall.

**BUT the adjudication surfaced the headline win: we ALREADY BEAT the reference model on Spencerport** (the only held-out game with a reference aim).
Per-GT-frame, ball-in-view @ R15m (shipped oob_w=2), Spencerport head-to-head: OURS **0.71** vs the reference
model **0.44** (net +362 frames; far 0.68 vs 0.46). Irondequoit is a standalone result with no reference
comparison (the reference model produced no aim for 06-15): OURS **0.71**, far 0.56.
On Spencerport the selector (v7) + tracker is well ahead of the reference model's own ball target on the metric that matters.
CAVEAT: the human GT skews toward HARD/far frames (some divergence-mined on the reference model failures), so 0.71
vs 0.44 is the head-to-head ON THE EVAL SET, not the uniform whole-game rate — but it IS a fair
same-frames comparison, and we're clearly ahead where it's hard.
**Data:** `adjudicate.py`, `adj_iron.py` (planned viewport vs GT); `oob_eval.py` (raw-selected, the
misleading proxy); `sweep_viewport.py` (reference-agreement).

## EXP-BALL-47: "detector misses near-aerial ball at 3:08-3:10" = near-range PERSON distractors outrank the in-candidate ball (2026-07-13)

**Trigger:** Mark's review of `spc_hn4_clip` (hn4+v7, Spencerport 05.31): "misses near-range balls in the
air directly in front of the camera — e.g. ~3:08-3:10 the ball crosses L->R and the detector doesn't
fire at all."

**Method:** mapped clip 3:08-3:10 -> global frames 7152-7232 (fps 20, camera-path g_start 3392); rendered
the detector's DEWARPED+MASKED band input (what hn4 actually sees) with all 24 candidates overlaid
(red=#1, orange=rank 1-4, green=5+), frame-by-frame (`frames_308.py`/`probe_308.py`). No human GT in this
window -> adjudicated by vision.

**Finding — NOT a recall miss; a RANKING/precision miss.** On every inspected frame the ball WAS in the
candidate set (rank ~2-4). The detector's #1 score repeatedly went to NEAR-RANGE false positives directly
in front of the camera: the COACH standing at the near touchline (his head = a big, confident, ball-like
blob — g7192 #1 pick (3047,1399) sits on him at score 0.82) + near-grass/shadow peaks
((7248,1167),(5822,1424),(3047,1399)) + recurring STATIC right-sideline distractors ((6303,68x),
(5514,362)). The ball tracks as #1 during the center-left dribble (g7152-7168), then drops to orange once
it's played L->R and a near-person peak outscores it.

**Why it reads as "camera loses the ball":** the viewport is pulled toward the confident near peak
(coach), not the ball.

**CORRECTION (2026-07-13, later — grounded in `static_diag.py` over the full Spencerport game):** an
earlier draft here claimed `static_persistence` (`static_w=2.0`) REWARDS a stationary candidate. That is
BACKWARDS — the emission is `+ static_w * pers` (a COST the Viterbi minimizes), so persistent candidates
are PENALIZED (`pers` = fraction of frames a candidate's ~2m WORLD cell is occupied, computed over the
whole game). What the occupancy map actually shows:
- It DOES catch genuinely-fixed distractors: goals/corners/far-sideline cells hit occ **0.6-0.94** (e.g.
  the recurring `(6303,686)`, `(1612,467)` peaks) -> penalized ~1.9 nats. Mark's "don't reward static"
  is already implemented for these.
- It does NOT catch the 3:08 coach: `(3047,1399)` occ = **0.012 at 2m, 0.007 in image-space** — the
  detector only false-fires on him ~1% of frames, so he is a TRANSIENT false peak, not a persistent
  object; persistence can't apply. (Coarsening to 10m makes it worse: coach 0.11 vs GT-ball regional occ
  median 0.22 / mean 0.33 — the ball legitimately dwells in busy regions/goalmouths, occ up to 0.94, so
  a hard high-occupancy veto would kill the ball AT GOALS.)
- So the coach needs the DETECTOR to stop firing on him (mining) + the size prior — NOT persistence.
- Real persistence improvement (Mark's idea, refined): a LOCATION-AWARE penalty — penalise persistent
  candidates at the SIDELINE / technical-area (where the ball never dwells) hard, stay gentle at
  goalmouths (where the ball scores). Testable on cached dumps (no retrain).

**Levers (all aimed at this exact mode):**
1. **Hard-negative mining (hn4/hn5)** — near-range person/shadow peaks are confident IN-FIELD distractors
   = the mining target; hn5's 782 negs include them. Direct fix: lower their score -> ball
   returns to #1.
2. **`size_px` prior is DORMANT** — a near coach-head peak is far larger than the perspective-expected
   near-ball diameter; the size-vs-expected penalty (`sweep_tracker._prior_size`) exists but `size_px` is
   never populated (candidates carry `None`). Wiring `size_px` through `extract_peaks` (plan Phase 3)
   would cheaply kill oversized near peaks.
3. **Selector location-aware persistence** — `static_persistence` already penalises persistent FIXED
   distractors (goals/corners/sidelines, occ 0.6-0.94) but (a) the near-range coach isn't persistently
   detected so it can't help him, and (b) it can't be a hard veto because the ball visits busy goalmouths
   (occ up to 0.94). Refinement: weight the persistence penalty by how rarely the BALL dwells at that
   location (hard on sideline/technical-area, gentle at goalmouths). See CORRECTION above.

**Caveat:** can't rule out true recall misses on the fastest airborne frames without GT labels there; but
on all inspected frames the ball was in candidates. **Data:** `frames_308.py`, `probe_308.py`,
`band_g7192.png` (sent to Mark). Cross-ref EXP-BALL-45 (distractor bucket), EXP-BALL-46 (hn4/hn5 mining).
**Next:** re-check this window with hn5 candidates on CHAIN DONE; wire `size_px` and re-eval selection.

### Size-lever prototype — the arc (2026-07-13, Mark-driven)

Prototyped the size idea on the cached flag (0:33 AR) + coach (3:08) windows. Four corrections, each
from Mark, each verified with numbers — the PRINCIPLE is right, the MEASUREMENT is the bottleneck:

1. **`size_px` from the detector heatmap is useless** (my first attempt). The heatmap is a trained
   fixed-σ gaussian, so its blob is ~constant ~13px for *everything* it fires on; `blob/expected` just
   penalised FAR candidates (tiny expected) and ignored the near distractors. Wrong signal.
2. **Measure the ACTUAL object blob in the dewarped image, not the heatmap** (Mark). Corrected
   `object_size()` (foreground-vs-grass connected component). Then the AR reads 60-82px and the coach a
   clean **210-225px** vs a ball's ~13-16px — size IS informative.
3. **The `size/expected_GROUND` ratio is aerial-unsafe** (Mark): a near AIRBORNE ball projects high in
   frame → ground homography says "far" → tiny expected → big ratio → a real aerial ball would be
   rejected (the exact far balls we want to win). So the gate must be **absolute size + shape**, not
   relative-to-position.
4. **Wire size CONTINUITY** (Mark): a ball's apparent size can only change as fast as perspective
   allows, so penalise size JUMPS — catches a small-ball→big-person handoff while ALLOWING an aerial
   ball's smooth growth (aerial-safe by construction). Added `RerankConfig.size_cont_w` (default 0;
   transition penalty on the deviation of the frame-to-frame size ratio from the expected-diameter
   ratio; smoothed per-candidate sizes to fight measurement noise).

**Results (replay on cached windows, v7 selector + champion config):**
- **Coach (in-field, clean measurement):** `size_cont_w=8` correctly REJECTS the jump to a 224px person
  (selected→None, 11/32 frames changed) while leaving size-continuous tracks alone. **Mechanism
  validated.**
- **Flag (AR at the field-edge corner):** ~no effect (1/39). Two reasons: (a) the AR reacquires through
  the MISS state and `size_cont_w` only covers direct candidate→candidate transitions (not
  miss→reacquisition); (b) the AR's object size is UNreliable at the mask edge (reads 59→14→86 even
  smoothed — at some frames it measures ball-sized).

**Conclusion:** the size-continuity mechanism works where the size is measurable; the blocker is a
**reliable image size-measurement at field edges** (foreground thresholding fails there). Real fix =
a person/object detector for size (plan Phase 4 person head), which is also the aerial-safe
"is-this-a-person" signal. Plus `size_cont_w` needs extending through miss→reacquisition (carry pre-miss
size in the miss state) and a held-out aerial-recall check before adoption. `size_cont_w` committed
default-OFF (dormant until `Candidate.size_px` is populated). The size-free alternative for the flag
remains the ANCHOR approach. **Data:** `redetect_size.py`, `replay_size.py`, `replay_coach.py`,
`resize_windows.pkl`/`resize_coach.pkl`.

## EXP-BALL-46: detector hard-neg retrain — hn4 (GT-guard) BEATS hn2 on held-out; the poison-bug arc + a second negative set; hn5 in progress (2026-07-13)

**The poison bug (caught by Mark).** The original hard-negative miner (removed from the repository; details
in the private archive) mis-handled exactly the hard frames the far-label
sets cover: on those frames it cropped the REAL BALL as a "negative." Mark caught
real game balls in the mined set. Poison: a from-scratch train
on that store teaches the detector to SUPPRESS the ball.

**Two guards added (both verified before any training).**
- `--use-gt` (GT-guard): mine only on HUMAN-GT frames, using the true ball as the exclusion centre.
  Verified min 83px from GT, 0 violations, 480 clean crops; vision-gated.
- A second, scalable negative set without human GT, built with the help of a reference model's outputs
  (method in the private archive; tooling removed from
  the repository), over the 15 training games. Held-out Spencerport/Irondequoit excluded.

**hn4 = from-scratch on `crops_reolink` (old `hardmine` negs REMOVED) + 480 GT-guarded
negs.** (Fine-tune rejected — hn3/hn3b regressed, EXP-BALL-27: hard negs belong in a FULL retrain, not
a warm-start.) 40 epochs, early-stopped ep9, best=ep5. Val-CROP recall 0.386(ep5)→0.368(ep9),
fp_on_bg 333→127 — this LOOKED like over-suppression.

**But held-out says hn4 BEATS hn2.** Candidate ceiling + score-argmax on the held-out Spencerport 05.31
clip (frames 3392–9388, 134 GT: 115 far / 19 near), R15m, via `ceiling_hn4hn2.py`:

| metric (R15m) | hn4 (best=ep5) | hn2 |
|---|---|---|
| CEILING all | **0.970** | 0.955 |
| CEILING far | **0.965** | 0.948 |
| CEILING near | 1.000 | 1.000 |
| ARGMAX all | **0.418** | 0.351 |
| ARGMAX far | **0.339** | 0.296 |
| ARGMAX near | **0.895** | 0.684 |
| RANK far absent | 0.03 | 0.05 |

Hard-neg training did exactly what it should: distractors score lower → the true ball is the top peak
more often (argmax up in EVERY band) AND the ceiling ROSE (ball still in candidates). **Lesson:
val-CROP recall ≠ held-out detector quality — judge detectors on held-out ceiling/argmax, not the
crop-val recall curve.** (An overnight "hn4 is a wash" read from the recall curve was WRONG.) Caveat:
1 clip / 1 game / mostly-far — needs the full both-games eval (Irondequoit too) to confirm.

**Viewport check:** plan-scored hn4+v7 = 0.716 human-tier ball-in-fixed-viewport, 3 loss-windows; clip
rendered + sent to Mark. (Render/plan consume the selector `.pt`, NOT the `.npz` — the `.npz` is a numpy
archive and `torch.load` chokes on it: `file in archive is not in a subdirectory: schema.npy`.)

**hn5 (in progress).** The second negative set over 15 games yielded 782 crops (~52/game) — MODEST; the
intended value is venue diversity (15 games), not raw count. hn5 =
clean positives + 782 of these negs, from-scratch, 20 epochs (best.pt on val-recall improvement).
Training done 14:46, best.pt=epoch 13 (val-crop recall 0.389, marginally above hn4's 0.386).

**hn5 RESULT — REGRESSION, DO NOT ADOPT.** 3-way held-out ceiling/argmax on the Spencerport clip
(3392-9388, R15m):

| metric | hn5 | hn4 | hn2 |
|---|---|---|---|
| CEILING far | 0.939 | **0.965** | 0.948 |
| ARGMAX all | 0.254 | **0.418** | 0.351 |
| ARGMAX far | 0.148 | **0.339** | 0.296 |
| RANK far absent | 0.06 | 0.03 | 0.05 |

hn5 is the WORST of the three — ceiling BELOW baseline hn2, and argmax-far (0.148) roughly HALF of hn2's
(0.296). The 782 hn5 negatives OVER-SUPPRESSED, especially far balls — the opposite of the
GT-guarded hn4. Note hn5's val-crop recall (0.389) was the HIGHEST of the family yet it's the worst
held-out detector — a second, stronger confirmation that val-crop recall does NOT predict held-out
(cf. hn4, where the reverse held). Likely cause: the hn5 negatives sit near ball-like far detections and
teach the net to suppress them.
**Verdict:** hn4 (GT-guarded) remains the best detector; the hn5 negative set failed.
Adopt hn4 over hn2 pending an Iron-clip confirmation; drop hn5.

**Takeaway:** the SELECTOR (v7, EXP-BALL-44) is still the biggest win, but the detector B-track is NOT
dead — GT-guarded hard-neg mining gives a real (small) held-out gain (hn4 > hn2). hn5 tests whether
scaling clean, venue-diverse negatives helps further. **Data:** `ceiling_hn4hn2.py`,
the hard-negative miner (`--use-gt`; removed from the repository). Cross-ref EXP-BALL-27
(fine-tune regression), EXP-BALL-44 (v7 selector), EXP-BALL-45 (3-cause detector diagnosis).

## EXP-BALL-45: cross-game detector difficulty — the hard games are 3 DISTINCT causes, not "lighting" (2026-07-12)

**Method:** `crossgame_diag.py` — per game with a candidate dump, our-detector-finds-reference-ball rate
(any of our top-24 within 100px of the reference model's top detection = our ceiling proxy) + the reference model median
confidence (the reference model emits a detection on ~100% of frames, so COVERAGE is uninformative — only its
CONFIDENCE discriminates). Then VISION-inspected a sample frame from the 4 hardest.

**Ranking (our_finds_ref / ref_conf):** worst Lakefront-Sullivan 06.06 (0.633/0.464), Cleveland 05.09
(0.688/0.381), Pittsford 06.01 (0.703/0.439), West Seneca 05.31 (0.706/0.501), Cuyahoga 03.21
(0.722/**0.298** — lowest conf of any game), Fairport 05.30 (0.753/0.385); easiest Pittsford 05.07
(0.902/0.714). Held-out Iron 06.15 is ABSENT (it is not in the detections archive this ranking reads) but is the true
worst by GT (ceiling 0.35).

**Visual diagnosis — low confidence is THREE distinct causes, and only ONE is lighting:**
1. **Background distractors / far play (biggest bucket, most games):** Lakefront-Sullivan + Fairport
   05.30 are multi-field TOURNAMENT complexes shot with play at the FAR touchline — the frame contains
   OTHER games' soccer balls, parked cars, tents, crowds right where the tiny far ball is; Cleveland
   adds a painted midfield logo + mottled turf. → hard-negative mining (adjacent balls, cars, logos,
   line intersections), the classic B-track.
2. **Out-of-distribution surface:** Cuyahoga 03.21 = indoor dome, deep-blue turf, flat artificial
   light, extreme fisheye → grass-trained detector is off-domain (drives the reference model's 0.298 too). Indoor
   is IN SCOPE (DECISIONS 2026-07-12) → needs turf/dome labels in DETECTOR training.
3. **Backlight:** Iron 06.15 golden-hour (the only pure lighting case) → lighting robustness /
   pre-detection tone normalization.

**Takeaway:** CORRECTS the earlier "find the rough-lighting games" framing — lighting is 1 of 3, and
the dominant, most-fixable cause is DISTRACTOR-heavy tournament venues (hard-neg mining), not sun. All
three are DETECTOR-track (raise the candidate ceiling), orthogonal to the SELECTOR track (v7/mid gold),
and confirmed by Mark against his venue memory. **Data:** `crossgame_diag.py`; frames inspected
2026-07-12. **NEXT (detector roadmap, ranked by leverage):** (a) hard-neg mining on adjacent-field
balls + clutter; (b) indoor/turf labels + training; (c) backlight tone-normalization / golden-hour data.

## EXP-BALL-44: v7 selector retrain (+226 mid, +63 near gold) — beats v5 on EVERY band, PROMOTE (2026-07-12)

**Trigger:** EXP-BALL-43 showed v6 lifted near/mid but traded ~5pts Spencerport far, and mid was the
weakest + only un-labeled band. Mark labeled 5 mid venues (240 frames) + more near. v7 retrains with
two label sources: labels from a reference model, supplemented by the consolidated human annotations
(+226 mid / +63 near; held-out excluded; far human labels at default weight).

**Result — per-band GT-in-view (`band_diag.py`, tool since removed; R=100px viewport containment), v5 / v6 / v7:**

SPENCERPORT 05.31 (n=1351: near 47 / mid 108 / far 1196)
| band | v5 | v6 | v7 |
|---|---|---|---|
| near | 0.702 | 0.787 | 0.723 |
| mid  | 0.731 | 0.852 | **0.870** |
| far  | 0.844 | 0.795 | **0.868** |
| ALL  | 0.830 | 0.799 | **0.863** |

IRONDEQUOIT 06.15 (n=576: near 166 / mid 99 / far 311; DETECTOR-limited, ceiling ~0.35, golden-hour)
| band | v5 | v6 | v7 |
|---|---|---|---|
| near | 0.578 | 0.681 | 0.627 |
| mid  | 0.747 | 0.869 | **0.869** |
| far  | 0.701 | 0.772 | **0.823** |
| ALL  | 0.674 | 0.762 | **0.774** |

**v7 beats v5 (current champion) on EVERY band on BOTH games** — near +.02/+.05, mid +.14/+.12,
far +.02/+.12, ALL +.033/+.100. The mid gold did what the band analysis predicted: MID 0.73->0.87
(Spc) / 0.75->0.87 (Iron). And v7 RECOVERED v6's far trade (Spencerport far 0.795 v6 -> 0.868 v7,
now ABOVE v5's 0.844). vs v6: v7 keeps mid, fixes far, best ALL; the only give-back is NEAR (v7
0.723/0.627 < v6 0.787/0.681, but still > v5) — v6 over-fit near, v7 balances. Irondequoit ALL rose
0.674->0.774 (+.10) despite an unchanged detector ceiling (same dump) — the selector coasts/selects
better through the golden-hour gaps but cannot exceed the 0.35 ceiling (DETECTOR-domain, GAMES.md).

**DECISION: PROMOTE v7** (strictly dominates v5 across all bands/games; mid gold transfers cleanly).
**NEXT:** (a) deploy v7 into the ball_select step (copy to models/, register, re-run EXP-BALL-42
aim-matching on v7); (b) human render-watch on a held-out clip through v7; (c) optional v8 to recover
near vs v6 by up-weighting near gold; (d) Irondequoit-type venues need the DETECTOR/lighting track,
not more selection gold. **Data:** `band_diag.py` (since removed), `selector_v7.npz` (parity 3.87e-07).

## EXP-BALL-43: v6 selector retrain — band-decomposed; near/mid WIN, far trade masked by far-heavy GT (2026-07-12)

**Context (+ a process failure to record):** `selector_v6` (the selector trainer on two label sources: labels from a
reference model, supplemented by the 15-game human adjudication labels, incl. EXP-BALL-41's ~500 near/close-ball labels; built 07-10 22:50 from
`ball_labels` consolidated 07-10 22:37, so it DID ingest the recent labels) was trained but never
written up. As a result an overnight aim-matching pass (EXP-BALL-42) ran on v5, and v6 was first
mis-read as a REGRESSION from the Spencerport aggregate alone (0.830→0.799). Decomposing by depth band
on BOTH held-out games flips that read. Lesson: a trained model with no EXPERIMENTS entry is invisible
and will be re-litigated — write up every retrain.

**Method:** `band_diag.py` (tool since removed) — champion tracker/planner, GT-in-viewport per depth band
(far d01<0.34 / mid 0.34–0.67 / near >0.67) + detector ceiling (nearest candidate ≤100px) +
selected-on-ball, selector v5 vs v6, on held-out Spencerport 05.31 and Irondequoit 06.15.

**Result — GT-in-viewport (v5 → v6):**

| band | Spencerport (n) | Irondequoit (n) |
|---|---|---|
| near | 0.702→0.787 (47) | 0.578→0.681 (166) |
| mid  | 0.731→0.852 (108) | 0.747→0.869 (99) |
| far  | 0.844→0.795 (1196) | 0.701→0.772 (311) |
| ALL  | 0.830→0.799 | 0.674→0.762 |

v6 improves NEAR and MID on BOTH games (mid +.12 each) and is a net win on Irondequoit (+.088). The
Spencerport aggregate dips ONLY because its GT is 88% far (1196/1351) and v6 traded ~5 pts of far —
the band where v5 was already strongest — for the near/mid gains. v6 is a near/mid WIN with a far
trade, not a regression.

**Detector ceiling = the other, venue-dependent wall:** Spencerport ceiling@100 ~0.68–0.77 (ball
usually IS a candidate → SELECTION-limited); Irondequoit ceiling@100 near 0.277 / mid 0.424 / far
0.379 (ball rarely a candidate → DETECTOR-limited). Selection labels lift selection-limited venues;
detector-limited venues need detector work (hard-neg / ROI detection), not selection gold.

**Conclusion / NEXT:** (1) v6's near/mid gains are real and label-driven → promote v6 or retrain v7,
but WEIGHT THE FAR GOLD so Spencerport far doesn't regress. (2) **MID is the highest-value next label
set** — weakest band (v5 0.73–0.75), the ONLY band with no dedicated GT, already +.12 from adjacent
near labels; Mark to label mid-range. (3) The bottleneck is per-venue: Spencerport=selection,
Irondequoit=detector. (4) EXP-BALL-42's aim-matching numbers were on v5; re-run on the promoted
selector once chosen. **Data:** `band_diag.py`, `v5v6.py` (server; both since removed); `selector_v6.npz`.

## EXP-BALL-42: homegrown viewport vs the reference-model ball-target — aim-matching validation (2026-07-11)

**Trigger (Mark):** stop leaning on sparse human GT — the real question is whether OUR viewport
looks the same DIRECTION as the reference model's per-frame ball target (captures the action). Validate against
the reference model's dense coordinates; human GT overrides where it exists.

**The reference (fresh aim, not the broken legacy file):** the per-game legacy app viewport sidecar
is corrupt (near-constant center, corr 0.28 vs GT). Instead used a FRESH per-frame reference
ball-target track for held-out Spencerport 05.31 (details in the private archive): 80,464 per-frame
`{xy}` targets in source px (7680×2160). Validation: **aim↔GT corr 0.773** (offset 5) — the fresh
target genuinely tracks the ball, unlike the legacy viewport file. **Preserved to F: next to the
video** (reference aim sidecar + provenance README). Idempotent.

**Harness (`may31_compare.py`):** scores against a mixed-source scoring reference — human GT on frames
that have it, the reference-model ball target on all other frames.
Metrics — RENDERING containment (reference ball inside our planned viewport rect); GT-only
ball-in-view (human override subset); RAW selection coverage + localization (FOV-independent
tracking quality: how often we select a REAL ball, not coasted, and how close it sits to the ball).

**Baseline (champion config, current code `a6def50`, full 80k-frame aim):**
RENDERING containment **0.689**, GT-in-view **0.830**, RAW selection coverage **0.421**
(up from old-code 05-27's ~0.32), localization **median 319px** (48% <300px, 62% <500px). So when
we select, the track sits on the ball; ~58% of stride-4 frames have no confident ball and coast.

**Sweep 1 — viewport FOV (raises containment but it's a framing knob, not a tracking gain):**
widening zoom + missing/deadball HFOV lifts BOTH containment and GT-in-view monotonically with NO
regression — `zoom 52/50/66` → 0.706/0.844; `zoom 56/52/72 + missing80/deadball70` → **0.729/0.854**.
RAW coverage + localization are unchanged (FOV doesn't touch selection), so the gain is just zooming
out to cover the same tracking error. `select_max_gap_frames` (coast length) has ZERO effect on
containment.

**Sweep 2 — miss_scale (coverage cannot be cheated; champion is the optimum):**
scaling the learned per-frame miss cost — 0.6 → cov 0.311, loc 265px, but containment/GT DROP to
0.655/0.780 (coasts too much); 1.5/2.5/4.0 → cov climbs 0.54/0.74/0.89 but localization DEGRADES
319→379→517→571px and containment/GT FALL (the forced "selections" are distractors dragging the
viewport off the ball). **miss_scale=1.0 (champion) is the sweet spot** — the selector's learned
`p_none` is well-calibrated; the honest 42% coverage is right, and coasting beats guessing.

**Divergence — WHO IS RIGHT when we and the reference model disagree (Mark's key question):** on the 1351
May-31 frames that have BOTH human GT and an aim value — aim&GT-both-in-viewport 785 (58%);
**aim-OUT but GT-IN 336 (25%) — we diverge from the reference model's aim yet sit on the TRUE ball**;
aim-in/GT-out 51 (4%); both-missed 179 (13%). So of the 515 frames where our viewport does NOT
contain the reference model's aim, on **336 (65%) we are on the real ball** — the divergence is the reference model being
off, not us. And the **aim itself agrees with GT only 0.693** of the time, while OUR viewport
contains the true ball 0.830 — i.e. we are closer to truth than the reference model's own target is. The 0.689
aim-containment therefore UNDERSTATES quality: chasing aim past ~0.69 would pull us OFF the real ball.
(Caveat: this GT subset was mined at hard/reference-failure points, so it over-samples divergent frames;
on easy frames we and the aim agree — that is the 58% aim&GT-both-in bucket.)

**Conclusion:** on the dense reference-aim reference the homegrown viewport already "looks the right
direction" ~69% of all frames / 83% of human-GT frames. But the divergence breakdown shows the aim
is NOT ground truth (0.69 GT-agreement on hard frames), and where we diverge from it we are on the
real ball 65% of the time — so the target is human GT, not aim-parity, and we already exceed the
aim's own truth-agreement. The current selector/rerank config is validated as the tracking-accuracy
optimum (both directions of the miss-cost lever are worse). The only clean containment lever is FOV
width, a product/framing choice with a zoom-out cost — NOT a tracking improvement. Real headroom is
in selection coverage (the 58% coast) and the both-missed 13%, which need better detections/selector
(EXP-BALL-42-retrain), not planner tuning.

**Second game — 05-27 Chili Vortex (held-out, FULL game 16/16 dump chunks, active-play frames
11196-113968, n=102773; GT n=637):** the 05-27 reference ball-target track (118,227 `{xy}`) was
preserved to F: and its frame alignment to our frames was validated (corr **0.880**). Current-code champion (v5, full game):
RENDERING containment **0.711**, RAW coverage **0.665**, localization 325px, GT-in-view **0.694**;
DIVERGENCE aim&GT-in 408, aim-OUT&GT-IN 34 (we right), aim-in&GT-out 67, both-out 128; **aim agrees
GT 0.843**. The 10/16-chunk partial (0.707 / 0.685 / 0.701, divergence 30 vs 39) predicted the full
game within ~1 pt — the early easy-window number (0.80/0.85) did NOT; always run to full or a
representative fraction.

**HONEST two-game read (do not overclaim "we beat the reference model"):** vs our OWN old-code 05-27 baseline
(rendering 0.598 / coverage 0.32) the new code is a big jump on both games (coverage ~2x). vs THE REFERENCE MODEL
it is SPLIT: on May-31 our viewport is closer to the true ball than the reference model's aim (GT-in 0.830 vs aim's
0.693 GT-agreement; divergence 336 vs 51 in our favor); on 05-27 the reference model's aim is CLOSER to the true
ball than us (0.843 vs our 0.694; divergence 34 vs 67 against us). We win where the reference model struggles
(far/hard frames, May-31) and trail where its detector is solid (05-27; both-out 128/637 ~20%, and its
aim is genuinely good at 0.84). The gap is detector COVERAGE on hard far balls, not planner/selection
tuning — consistent with EXP-BALL-43's finding that 05-27-type venues are detector-limited (low ceiling).

**Data:** F: reference aim sidecars (05.31, 05.27); harness
`G:\ballresearch\selector\may31_compare.py` (env: GAME_DIR/AIM_PATH/DUMP_DIR/OFF_RANGE, CFG=json).
**NEXT:** retrain selector/detector to attack the both-missed + coast (the real headroom, not planner
tuning).

## EXP-BALL-41: position-based CLOSE-ball GT — 500 human labels across 14 venues (2026-07-10)

**Trigger (Mark):** the aerial ball-loss at Spencerport 0:48 is a NEAR-detection failure — the
detector drops big close balls (out of its far-trained scale). Fix = more near GT, "based on
POSITION relative to the field outline, not size."

**Queue (label-queue builder `--criteria near`; builder removed from the repository):** the geometric
ball-size estimate is useless for finding close balls (an airborne ball reads 7.6px; the metric maxes ~23px
game-wide and doesn't track visual size — the dump stores no actual blob size). Close-ball frames were instead
queued (the selection used ball positions from a reference model), and Mark labelled them.
Consecutive-frame spans were tried but read as duplicates (worsened by an out-of-order manifest bug, now
fixed: frames always emitted in ascending frame_idx). A separate `--criteria kick` mode for pure-aerial arcs
was wired but needs the full selector track.

**Result:** Mark labeled **500 close balls + 15 not_visible + 6 obscured + 2 out_of_play across 14
training venues** (12 sets 100%), ~207 of them `near_misrank` (the detector demoted the ball below a
distractor — the exact failure). "I love those, they are so easy." Held-out Spencerport/Iron-06.15
excluded (validation). NEXT (EXP-BALL-42): retrain selector/detector with this gold and measure the
held-out NEAR-band metric — does it move? Baseline near SELECTED is the open problem (EXP-BALL-19/20/29).

## EXP-BALL-40: aerial look-ahead interpolation bridge — NEGATIVE (no trustworthy landing) (2026-07-10)

**Case (Spencerport ~0:48, verified on the YouTube source + decoded frames):** a keeper
punts the ball high and long (airborne 0:48 -> >0:51, players looking up, ball leaves the
top of frame). The detector can't see the airborne ball; its ground candidates are the ball's
SHADOW (0.77), players, coaches, and a real spare ball on the ADJACENT field (0.845). The ball
IS in the candidate set only when on the ground; while airborne the track goes to MISS, then
re-acquires a coach's cap on the left (0.84). Root cause = both a detection hole (no airborne
ball) AND a world-model break (an aerial ball projected to the ground plane teleports).

**Fix attempted (Mark's idea):** OFFLINE look-ahead — bridge the flight by interpolating the
viewport from the launch point to the next STABLE in-field re-acquisition found downstream
(`bridge_aerial_gaps`, config `aerial_*`). Swept gate (consecutive-miss count, exit-speed) x
mode (hold/interp) x stability-K on both held-out games.

**Result — NEGATIVE, default OFF:**
- Ungated (any >=6-frame gap): fires on 500+ fragmented misses -> Spencerport SET-A 76->116,
  ball-in-view .830->.791. Helps Irondequoit (.616->.66) only because it replaces the Kalman
  coast on many gaps, not because it finds real landings.
- Gated to real launches (exit>=1.0 m/f, >=4 misses): does NOT fire on the 0:48 punt at all
  (short, slow-exit gap indistinguishable from an occlusion) yet still nets Spencerport SET-A
  76->84; metric fragile to the look-ahead cap (200 vs 240 frames swings SET-A 84<->72).
- The interpolation TARGET is the problem: for a long punt the only "stable" post-gap track is
  a distractor (coach's cap), and the pre-launch DRIBBLE velocity points opposite the punt.
  There is nothing trustworthy to interpolate to.

**Takeaway (Mark 2026-07-10, "we lose the ball once it leaves the ground"):** the real fix is
to STOP losing it — DETECT the ball in flight, or its ground SHADOW (which stays on the field
plane, so the homography/world-model works on it directly, and Mark spotted it in-frame). That
is a detection-level change, not a tracker post-process. `bridge_aerial_gaps` kept behind the
default-off `aerial_bridge_lookahead` flag for when a trustworthy landing signal exists
(player-convergence / shadow track).

## EXP-BALL-39: re-acquisition distance bias — hold near the loss point; SET-A far-swings-we-lose 52->36 (2026-07-10)

**Trigger (Mark):** the goal is the VIEWPORT in basically the right direction, not perfect detection
— a near distractor is fine (ball comes back to where the camera points); a FAR swing to the wrong
area (far-side crowd) is the real failure. 3-way partition (ours/reference/GT): SET A = far swing where
we disagree with the reference model (93 frames, 52 of them reference-is-right = we lose); SET B = we agree with
the reference model but ball elsewhere (85, both wrong).

**Lever:** a ball lost IN-FIELD (not OOB, not aerial) reappears NEAR where it was lost, so re-acquiring
FAR from the miss state is almost always a distant distractor. Penalise re-acquisition distance beyond
`reacq_free_m` so the track HOLDS near the loss point (viewport stays in the right area) and the ball
comes back to it. New `reacq_dist_w` / `reacq_free_m`, applied only to non-OOB/non-aerial miss->cand
transitions.

**Sweep + cross-validation (full-game, scored vs human GT + the reference model):**

| | ball-in-view | right-dir | SET_A | SET_A reference-right (we lose) |
|---|---|---|---|---|
| Spencerport baseline | .799 | .919 | 93 | **52** |
| Spencerport reacq 0.07/free6 | **.830** | **.932** | **76** | **36** |
| Irondequoit baseline | .614 | .827 | (no reference data) | - |
| Irondequoit reacq 0.07/free6 | .616 | .824 | - | - |

**Result:** Spencerport ball-in-view +.031, right-dir +.013, far-swings-we-lose **-31% (52->36)**;
Irondequoit neutral (no regression). **Adopted as the default** (reacq_dist_w=0.07, reacq_free_m=6).
The champion config in plan_camera_path / ball_select inherits it. NOTE: this shifts the champion
baseline for future comparisons.

## EXP-BALL-38: blanket boundary margin HURTS (catches distractors); needs a state gate (2026-07-10)

**Trigger (Mark, reviewing clip 1):** the end-line/dome detection margin (EXP-nearby, boundary
+250 px) made the render WORSE — it catches off-field distractors (the crowd/sideline).

**A/B on the clip-1 window (g 3392-9392), same selector/config, scored ball-in-viewport vs HUMAN GT:**

| detection mask | ball-in-viewport (vs GT) | selected detections OFF-field |
|---|---|---|
| **field-only (no margin)** | **119/130 = .915** | 86/326 (26%) |
| boundary +250 margin | 78/130 = **.600** | 98/366 (27%) |

**Conclusion — Mark is right, decisively.** The blanket margin drops ball-in-viewport 31 points
(.915 -> .600): it exposes the far-side spectator row + sideline crowd, which win selection on the
MANY in-field frames far more often than the margin saves a behind-goal ball on the FEW OOB frames.
My earlier "confirmed" (EXP end-to-end on loss #1's window ALONE) was too narrow — a single OOB
window looked good; the whole clip regressed. **Blanket margin reverted; clip planning is field-only.**

**The right fix (Mark's design) — a STATE-GATED off-field search (the OOB ball-state, plan 3b):**
default IN_FIELD -> only in-field candidates eligible for selection (off-field ignored). When the
track exits the field near a boundary and finds no in-field ball -> OUT state -> off-field candidates
near the exit become eligible (catch the ball behind the goal / over the line). When an in-field
candidate is re-selected -> back to IN_FIELD (off-field ineligible again). Detection keeps the margin
(candidates must EXIST off-field); SELECTION gates them by state.

**BUILT + RESOLVED (2026-07-10, same day) — the margin degrades DETECTION, not selection; NO gate
fixes it.** A/B on the clip-1 window vs human GT:

| variant | ball-in-viewport | off-field selections |
|---|---|---|
| **field-only** | **.915** | 26% |
| margin +250, no gate | .600 | 27% |
| margin + emission gate (p3/5/8) | .638 | 21% |
| margin + edge-directional TRANSITION gate (p3/5/8) | .631 | 27% |

Both gate variants failed. The transition gate (free continuation / OOB-reentry near the single
pinned exit edge; penalise only fresh miss->offfield grabs) left off-field selection UNCHANGED at
27% — because the harmful crowd sits ~7 px behind the far touchline, reachable as an in-field->
off-field "crossing" indistinguishable from a real far-line ball. **Candidate recall settles it:
ball-in-candidates R5m field-only .731 vs margin .679** (R10m .940 vs .903). Expanding the band
REGRESSES detection — the detector was trained at far_margin=400 band height, so a taller band
shifts its heatmap AND off-field junk fills the top-24, evicting real-ball candidates BEFORE
selection runs. **DECISION: ship FIELD-ONLY (.915). `offfield_gate` stays in code (default off,
tested) but is NOT the behind-goal fix.** The real fix would be a SECOND, targeted detection pass
beyond the exit edge at the TRAINED scale, triggered by the OOB state — not band expansion. Parked:
behind-goal is a small fraction of losses, field-only is strong; revisit after more GT / if priority.

## EXP-BALL-37: Dahua VIEWPORT-to-viewport — the app's viewport is good, OURS drifts (the real gap is ours) (2026-07-10)

**Trigger (Mark, the more important question):** forget the contaminated detector GT — does our
FINAL viewport match the app's viewport on Dahua? Both are per-frame source-pixel camera centers,
verified 1:1 aligned (EXP-BALL-36); compare directly over active play. No ball GT needed.

**Result — NO, and the gap is ours.** Chili-Dahua, active play, n=77,513 overlapping frames:
our-native-vs-app-viewport center distance **median 41 m (765 px)**, only 8.3% within 15 m
(norm-7680 slightly worse: 49 m). Vision-adjudicated (both viewports drawn as boxes): the app's
viewport is on the play in every sampled frame; OURS matches on ~1/3 (e.g. g=108074 both dead-on)
but on the rest DRIFTS onto the far-side crowd / tents (g=65093, 76720 — our box aimed at empty
grass/spectators while the play is elsewhere).

**Reconciliation of the Dahua picture (all three findings together):**
1. The reference model's raw per-frame DETECTOR is noisy on Dahua (confident grass FPs, EXP-BALL-36) — BUT
2. The app's final VIEWPORT is GOOD (it stays on
   the play) — so the app viewport is a VALID product-level reference even though its raw
   detections are not a valid GT.
3. OUR viewport is genuinely WORSE on Dahua: our detector candidates land on the far-side crowd/
   tents (the bright distractors), the tracker follows them, the viewport drifts. **This is a real
   product gap on Dahua, not a benchmark artifact.**

**Conclusion / action.** The Dahua deficit is ours and it's real at the viewport level. Fix path =
improve the Dahua detector/tracker, which needs trustworthy Dahua ball GT. **Queued
`chili_dahua_spans` far-label set** (200 active-play frames, 10 windows across both halves,
stride-8, hints from our dump not the reference model; served at the far-label landing) — the first real Dahua
ball GT. Angular-norm stays parked (EXP-BALL-36). Dahua remains Reolink-minority
([[reolink_primary_dahua_artifacts]]); this quantifies the gap so the label investment is a
deliberate choice.

---

## EXP-BALL-36: Dahua investigation — angular-norm is a wash + the Dahua benchmark is MISALIGNED (2026-07-10)

**Trigger (Mark):** Dahua campath scores are poor (Chili planned-view .297, Spencerport-Dahua .416
vs Reolink ~.82). Two hypotheses on the table: (a) far-side balls are sub-training-scale on the
4096-wide Dahua pano, fixable by isotropic up-scaling ("angular normalization"); (b) it's venue
diversity, not scale (the reference-label finding). Experiments on Chili-Dahua, off cached dumps + a
16-frame sample.

**Result 1 — angular norm ≈ wash at the CANDIDATE level.** Decomposing the campath score into
detector-recall vs selection, on the tier-B GT frames: native 4096 candidate recall R5m **.179**
(R2m .072, GT-candidate median score-rank 11); norm-7680 R5m **.170** (R2m .081, median rank **7**).
Upscaling helps rank + tight-recall marginally but does NOT raise R5m — the ball is absent from the
candidate set either way ~82% of the time. Campath planned-view .297 -> .203 with norm (small
sample). **Angular normalization is not the Dahua fix** (supports hypothesis b).

**Result 2 [CORRECTED 2026-07-10 same day — my first read was wrong].** I initially reported the
Dahua benchmark as "temporally misaligned" from an offset sweep. **That was an error: noise-fitting a
0.17-recall signal.** Direct indexing check settles it — the reference model sidecars map 1:1 onto our
segments: seg NAMES match exactly (0 unmatched), and every segment's sidecar max frame index = our
game.json frame count - 1 (25214 vs 25215, ...), i.e. clean 0-index-vs-count. **No offset, no
per-segment drift.**

**The real finding — the reference model's DETECTOR is itself unreliable on Dahua, so every reference-derived GT is
contaminated.** Same-frame head-to-head (Mark's method: the reference model's detections
vs our candidate dump, verified-aligned global frames — no viewport, no benchmark):
- The reference model emits ~15.8 detections/frame (mean conf 0.13 = mostly junk); 14,899 frames carry a
  high-conf(>0.5) detection, 37% of them OUTSIDE active play (guaranteed FPs — no ball in play).
- Vision-adjudicated: the reference model's confident + temporally-consistent "ball" sits on EMPTY GRASS at conf
  **0.84 and 0.90**, even DURING active play (frames 61072, 77768) — the far-side Dahua ball is near-
  invisible, so the reference model locks onto grass/texture artifacts. Our detector correctly did NOT fire there.
- So the low "recall/agreement" (candidate-set-contains-reference-ball R5m .15) is partly US being
  RIGHT (not matching the reference model's hallucinations), not a detector deficit. The tier-B viewport
  benchmark is built from these same reference-model detections -> same contamination.

**Conclusion.** (1) The angular-norm wash (Result 1) stands — it's a RELATIVE native-vs-norm A/B
against the same GT, so "no improvement" holds even though the absolute numbers are contaminated.
(2) We CANNOT evaluate our detector's true Dahua quality with existing data: both reference-derived GT
sources are unreliable because the reference model itself fails on Dahua. (3) The ONLY path to a real Dahua
answer is a small HUMAN far-label set on Dahua active-play frames (same tool as the Reolink sets).
Dahua stays Reolink-minority ([[reolink_primary_dahua_artifacts]]); invest in Dahua labels only if
Dahua support becomes a priority. (Head-to-head artifacts are in the private archive.)

## EXP-BALL-35b: restart-spot priors — end-line exits re-enter at the goal kick / corners (2026-07-09)

**Trigger:** Iron's OOB stretches are long retrievals past the END line (-300..-500 px) where the
crossing pin is too naive — the rules place the restart at the goal area or corner arc, not the
crossing. `_restart_spots`: end-line crossings (edges 4->5 / 9->0 of the 10-point outline) expand
the pin to {crossing, goal-kick spot (mid-end-line + 6 m infield), both corners}; re-entry scores
against the NEAREST spot. Touchline exits keep the throw-in crossing. Test: goal-kick re-entry far
beyond the crossing cone beats a mid-field distractor.

**Held-out A/B (champion v5 stack):**

| game | oob off | crossing pin only | pin + restart spots |
|---|---|---|---|
| Iron bench-h | .571 (10 w) | .587 (10 w) | **.595 (9 w)** — first Iron window fixed; near -.07 |
| Spc bench-h | .782 (23 w) | .839 (18 w) | .823 (18 w) |

**Conclusions:** spots are the rules-correct design and win on the game they target (Iron); they
give back ~.016 on Spc vs pin-only (extra spots occasionally bonus a wrong re-entry near corners).
Adopted (principled over per-game tuning — refine later with crossing-to-corner distance gating if
the render shows it). Iron's near-band regression under OOB remains the open thread — its 9
remaining windows are near-band losses where the pin competes with genuine near play.

## EXP-BALL-35: out-of-bounds state — exit-crossing pin + free boundary wait; Spc benchmark .782 -> .839 (2026-07-09)

**Trigger (Mark):** 23/31 adjudicated loss windows had the ball OUT OF BOUNDS — and the detector mask
has zero margin on near/side lines, so the ball is architecturally invisible there. His physics: the
ball leaves with velocity (extrapolate the crossing), MUST return (rules), and returns NEAR where it
left (throw-in at the crossing). Measured on held-out GT (n=4 measurable exits): re-entry within
7.4-11.5 m median (p90 15 m) of the extrapolated crossing after 7-20 s; re-acquisition latency at
re-entry ZERO frames in 12/12 measurable cases; exits seen 7/11.

**Implementation (`oob_w`):** at miss entry, if the exit ray crosses the polygon (or the exit hugs
the line), pin the expectation at the boundary crossing; waiting there is nearly free (miss-to-miss
trans 0.1 vs 0.6 — a throw-in wait is correct behavior, not a guilty miss); re-entry inside a
slow-growing cone (8 m base, 20 m cap — from the measurements) gets the cone bonus. Behavior test:
bright mid-field distractor during the dead time cannot steal the track.

**Held-out A/B (champion v5 + phys 5 + bridge 2 + static 2 + pnone):**

| game | oob=0 | oob=2 |
|---|---|---|
| Spc bench-human | .782 (23 windows) | **.839 (18 windows)**, near .672->.789, cov .58->.65 |
| Iron bench-human | .571 (10 windows) | .587, far .466->.500, near -.05, teleports 258->346 |

**Conclusions:** clear win on Spencerport (5 windows fixed outright, biggest single-change benchmark
jump of the project); mixed-positive on Irondequoit — its OOB stretches are long retrievals far past
the end line (measured -300..-500 px), where a crossing pin is too naive: needs the RESTART-SPOT
priors (goal-kick box / corner arc) from the plan's ball-state design, plus its 4 lost-before-exit
windows are aerial/fast-exit territory. oob_w=2 adopted into the champion config.

## EXP-BALL-34: LOGO variance — v5 is corpus-wide, no game carries it, no game harms it (2026-07-08)

**Method:** 15 leave-one-game-out retrains (full v5 recipe: 14 supervision sets each, size_ratio
knocked out), each evaluated on both held-out eval dumps (learned argmax + champion tracker replay,
pnone x1.0 / bridge 2.0).

**Results (across the 15 drops):**

| metric | mean ± std | min–max |
|---|---|---|
| Spc argmax FAR | .428 ± .010 | .412–.452 |
| Spc argmax NEAR | .372 ± .027 | .333–.422 |
| Spc tracker FAR | .496 ± .021 | .457–.540 |
| Iron argmax FAR | .606 ± .086 | .364–.727 |
| Iron tracker FAR | .586 ± .060 | .500–.700 |

**Conclusions:**
1. **Gate PASSED.** No drop collapses held-out performance; Spencerport far argmax varies by ±1%
   (std .010) across all 15 drops — the far signal is distributed over the whole corpus.
2. The visible variance sits exactly where GT is thinnest: Iron's eval dump has only 11 far / 16
   near GT frames, so one frame = ±.06–.09 — instrument granularity, not supervision fragility.
   (Mark's 270 new Iron labels fix this panel for future whole-game LOGO.)
3. Largest single-game effect: dropping lakefront0607 dents Iron far argmax (.364 vs .606 mean) —
   a 3-frame swing, noted but not overclaimed. No game is harmful; none is irreplaceable —
   consistent with the flattening v4→v5 gains: supervision scaling is near its plateau, remaining
   gap lives in the tracker/ball-state layer.

**Data:** `G:\ballresearch\selector\logo.log`.

## EXP-BALL-33: viewport instrument CALIBRATED — 9 human-adjudicated windows, bimodal and decisive (2026-07-06)

**Method:** contiguous stride-8 span sets on held-out Spencerport (`spans` criterion; eval-only, never
trains), windows mined from the reference model's own telemetry, Mark labeling same-day (360 span labels total).
Metric = ball-in-viewport ELLIPSE (source px, half 1200x500 around the sidecar center) — raw far-band
meters are projection-noise-dominated and were retired after a vision check (EXP-BALL-32 note).

| window (how mined) | ball-in-viewport | reading |
|---|---|---|
| fast-pan excursion x2 (viewport speed >12x median) | 0.07 / 0.00 | LOSS (chasing) |
| "normal" pan speed (turned out far-side play) | 0.14 | LOSS (far blindness) |
| near-aimed, gentle pan x2 (viewport y high) | 0.00 / 0.00 | LOSS — **tracking the assistant referee** (vision-verified) |
| viewport follows own dets, static ball | 1.00 | success (trivial) |
| same, partial | 0.47 | partial tracking |
| **+ motion floor >=60 m det travel x2 (Mark's fix)** | **0.94 / 1.00** | success, DYNAMIC (med offset 228-635 px) |

**Conclusions:**
1. The metric is **bimodal**: >=0.9 when the reference model demonstrably tracks (static or dynamic), <=0.15 in
   losses; a genuine partial reads mid. T3 window semantics: agree >= 0.9 both-tracking, <= 0.15 loss.
2. Sampling the reference model's behavior on Spencerport found loss modes EVERYWHERE the telemetry looked
   interesting: fast-pan chases, far-side blindness, and a 16 s referee-follow. Its own VIEWPORT is far
   weaker than its detections (the dets->OUR tracker bar is 0.809 far / 0.845 overall) — the viewport-vs-viewport
   product comparison is a lower bar on this game than detection metrics implied.
3. Mining lesson (Mark): "viewport follows own detections" self-selects parked balls; add a detection
   PATH-LENGTH floor to find dynamic-tracking windows. The two found (250-270 m travel, 0.8-0.96
   self-consistency) adjudicated 0.94/1.00 — they double as must-match windows for our system.

**Data:** `spc_{eval,agreement,true_agree,dynamic_agree}_spans` label sets; consolidated into
Spencerport ball_labels.jsonl (eval-only). Integration run auto-fires on the Spencerport fullgame dump
(`selector_integration_run` task) with `replay_fullgame` + selector_v4.pt.

## EXP-BALL-32: physics-based transitions — full-game teleports 1328 → 18 at no accuracy cost (2026-07-06)

**Trigger (Mark):** "base it on physics — velocity + gravity predict where the ball comes down."
Built two layers (code tags: bridge v1 + 31b):
1. **Ballistic landing cone:** miss entry captures the exiting path's velocity (backpointer step,
   >= 0.8 m/f to trust, capped at flight speed); re-entry inside ``exit + v*airtime`` (cone widening
   0.4 m/f of airtime) gets 0.75*bridge_w bonus vs 0.5 for the direction-blind rate band. Unit test:
   two landings at identical rate — only the cone lands ahead.
2. **Physical transitions (`phys_sigma_px`):** full-game diagnosis showed the track NEVER missed —
   legacy budgets scale with the stride gap (25 m/f × 8 = 200 m) so candidate hops were nearly free
   (Chili: 0 miss entries, 1328 raw teleports; the aerial machinery never engaged; the eval-dump sweep
   was blind to all of this because its GT spans are too short to contain a flight). Physical mode
   prices hops with a REAL ball-speed ceiling (2.5 m/f) + depth-dependent measurement noise (px jitter
   through the local homography Jacobian — measured: ~0.02 m/px near, ~0.13 m/px at the far line, so
   far GROUND jitter is meters, not tens of meters; the huge far excursions are AIRBORNE projections,
   which now route through the miss/bridge state).

**Full-game A/B (Chili, hand-tuned emission, 587 human labels):**

| config | human-R15 | raw teleports | miss frames | fragments |
|---|---|---|---|---|
| legacy | .494 | 1328 | 0 | 161 |
| phys σ=5px | .479 | 22 | 5 | 158 |
| phys σ=5px + bridge 1.0 | .475 | 18 | 0 | 156 |

**Conclusions:**
1. Physics removes 98.6% of raw-path teleports at ~no R15 cost — the raw path becomes render-plausible,
   and the ~18-22 remaining fast events match the human-adjudicated count of REAL launches (~17
   teleport anchors on this game). The transition model now agrees with the human.
2. **Identity is unchanged (.48-.49)** — WHICH object the track holds is the EMISSION's job, and this
   A/B ran the hand-tuned emission. The integration that matters next: learned selector emission ×
   physical transitions × bridge on FULL games. Needs net persistence + a fullgame-replay mode in the
   harness — scheduled with the 15-game retrain (marathon completes tonight).
3. The stride-scaled legacy budget is a bug-shaped design: keep physical mode for all full-game work;
   eval-dump sweeps must re-tune (their spans never contain a flight, so bridge/cone effects are
   invisible there — EXP-BALL-31's gains came from rate-band shaping alone).

**Code:** `d189ecf` (cone), `2783df0` (physical transitions). Data: this table from the server inline
A/B (Chili fullgame dump + consolidated labels).

## EXP-BALL-31: aerial bridge v0 — flight-consistent miss re-entry lifts held-out FAR +0.07..+0.20 (2026-07-06)

**Hypothesis (from EXP-BALL-30):** making the miss state position/time-aware — re-entry at a
flight-consistent rate gets a bonus, faster-than-flight re-entry a quadratic penalty — lets the track
bridge launches instead of parking near the launch point, without the globally-loosened teleport gate.

**Method:** `rerank()` miss state now carries the frozen exit position + missing duration (greedy
backpointer approximation, no state blow-up). `bridge_w=0` = exact legacy. Unit test: launched ball
lands far upfield vs a brighter phantom at the launch point — legacy takes the phantom, bridge lands
with the ball. Replay sweep on both held-out dumps (v3 supervision net; learned emission, hand terms
off): w × {flat miss 0.5/0.9, pnone×0.5/1.0} × bridge {0, 1, 2}.

**Results (FAR R15, br=0 → best bridge, matched config):**
- Spc: miss=0.5 .526→**.598** · miss=0.9 .492→**.583** · pnone×1.0 .442→**.580**
- Iron: miss=0.9 .500→**.700** · pnone×0.5 .500→**.700**
- Best ALL rows: Spc w=2 miss=0.5 br=1.0 **.550** (was .506); Iron w=1 miss=0.5 br=0 .538 vs
  br-rows trading ALL for far. NEAR is the tradeoff: Spc near drops up to −0.19 on some bridge rows
  (the bridge re-enters far more eagerly; near excursions get bridged too). br=1.0 is the sane default;
  br=2.0 over-bridges.
- **Learned p_none miss costs ≈ neutral in v1** (none supervision is sparse: 439/26k frames) — keep the
  plumbing, revisit when none-volume grows.
- Caution: Iron LEARNED argmax far swung .727→.364 across supervision versions (n=11 far GT — small
  sample + near-heavy new gold). The tracker+bridge held far at .6–.7 regardless. LOGO at 15 games will
  say whether the argmax swing is noise or a near/far training tradeoff.

**Conclusions:** the aerial bridge is the first tracker-side change that moves held-out far R15 while
leaving the candidate ceiling untouched; it directly addresses the human-adjudicated failure mode
(parking through flights). Next: direction-aware bridge (launch velocity cone, not just rate), then the
full candidate × ball-state Viterbi (§3b) with out-of-frame ballistic coast.

**Code:** `4c5694f` (reranker bridge + kill_test `--bridge-w`/`--pnone-scales`).

## EXP-BALL-30: track-audit adjudication — labels vindicated; "teleports" are AERIAL balls the tracker fumbles (2026-07-06)

**Method:** label-queue builder `--criteria diverge` (builder since removed; track-audit sets, Mark's design): per game, flag
(a) human-label-vs-track disagreements >10 m, (b) raw-selection world jumps >2.5 m/frame (`teleport`),
(c) sustained miss runs — each with ±2 dump-step context frames; hint marker = the track's own position.
Mark labeled 3 full games (Chili, Pittsford 05.07, Lakefront) + 2 partial. Adjudication = meters between
his fresh click and the track position, per signal type.

**Results (fresh-click vs track, 'ball' frames):**

| game | diverge: track-on-ball / med err | teleport: track-on-ball / med err |
|---|---|---|
| Chili | 0.06 / 61.5 m | 0.18 / 34.4 m |
| Pittsford 05.07 | 0.06 / 43.9 m | 0.18 / 22.5 m |
| Lakefront | 0.00 / 53.8 m | 0.16 / 50.8 m |

**Conclusions:**
1. **Label quality vindicated:** on disagreement frames Mark's re-clicks land back on his original
   positions — the track is the one 40–60 m off (~95% of disagreements are TRACK faults). Human gold
   can be trusted at weight ×20.
2. **Mark's read from labeling: most flagged "teleports" are AERIAL balls** — the ball leaves the
   camera's vertical FOV and re-enters far upfield. The jump is real motion, not a distractor switch.
   AND the track handles those windows badly (~82% of teleport-window frames have the track >10 m off):
   it parks on the launch point / a distractor during flight and re-acquires late. This is EXP-BALL-11's
   "impossible 67 m jumps" adjudicated by a human: state-blindness, not detection failure.
3. **The aerial ball-state (plan §3b) is promoted to the top tracker lever.** Concrete v0 to test on
   cached dumps via the replay harness + continuity metric: a "relaunch" transition — long jumps whose
   direction/magnitude are consistent with the pre-gap velocity (launch cone) get reduced cost, instead
   of one global loosened teleport gate. Then: out-of-frame ballistic coast + re-acquisition cone.
4. These windows are exactly where reference supervision is BLANK — Mark's clicks there are the only supervision that exists. The diverge-set
   loop (label → consolidate → rebuild → retrain) is the mechanism to keep filling them.

**Data:** `D:/training_data/far_label/*__diverge/labels.json`; supervision rebuilt (Chili gold 386,
Lakefront 302, Pittsford 417+). **Code:** `353291b`, `5389b76`.

## EXP-BALL-29: selector v2 at 8-game scale — far GO bar cleared once two train/eval feature mismatches were fixed (2026-07-06)

**Hypothesis:** The kill test's NO-GO was a supervision-volume problem (EXP-BALL-24 re-open conditions):
at ~26k frames / 942 gold / 333 none, the listwise selector should transfer.

**Method:** 8 marathon fullgame dumps (stride 8) + selector-label supervision → the selector trainer
(now accepts fullgame dirs; held-out guard added). Eval on `cands_{spc,iron}_hn2.pkl` (stride 4), decomposed.

**Run 1 was poisoned by two train/eval mismatches (both caught by inspection before trusting results):**
1. **Stride:** `cont_*` features measured meters-per-DUMP-STEP — stride-8 train vs stride-4 eval = 2×
   systematic shift on the window family. Fix: `build_features(ef=...)` normalizes to meters-per-FRAME
   (cap 6 m/f), stride-invariant by construction + regression test.
2. **size_ratio:** fullgame dumps carry no sizes (constant 0 at train); eval dumps have real sizes on all
   36k rows. Fix: feature dropped on BOTH sides (`feature_mask` now takes single features;
   `--knockouts sweep <extras>`) until size_px is wired into the dump path.

**Result (fixed run, LEARNED argmax vs raw argmax; raw = Spc N .467/F .264, Iron N .188/F .273):**

| knockout | Spc argmax N/F | Iron argmax N/F | best replay-tracker FAR (Spc / Iron) |
|---|---|---|---|
| none (13 feats) | .322 / **.442** | **.375 / .727** | .526 / **.800** |
| −score | .356 / .388 | .188 / .364 | .498 / .600 |
| −persistence | .333 / .385 | .312 / .455 | .489 / .800 |
| −geometry | .300 / .436 | .375 / .455 | .540 / .700 |
| −window | .367 / **.485** | .250 / .727 | .620 / .700 |
| −frame | .311 / .430 | .375 / .636 | .521 / .700 |

**Conclusions:**
- **The stride fix, not more data alone, unlocked far transfer**: far argmax +0.18 (Spc) / +0.45 (Iron)
  over raw — the +0.15 far GO bar is met on BOTH held-out games. Volume also matters: same harness on the
  same-family features failed at 2-game scale.
- **Score family is the main carrier** (biggest drop when removed, val loss 1.61→2.28). Geometry no longer
  venue-overfits at 8-game scale (kill-test v1's knockout verdict reversed by venue diversity).
- **NEAR is the open problem**: Spc near argmax .322 vs raw .467 — the learned prior actively demotes near
  balls the raw score already ranked #1. Iron near improves (+0.19). Suspects: far-biased gold (all
  far-label sets), reference-weight flatness, no near-specific features. Replay-tracker near collapses in
  spots (−window Spc N .122) — the window family is what keeps near coherent.
- Emission-only replay (alpha=0, static_w=0, hand terms off) is not yet at the production hand-tuned
  SELECTED bar on Spc far (.526 vs .61 aggregate) but beats it decisively on Iron far (.80). Proper
  comparison needs per-game hand-tuned rows on the same dumps + miss_costs/anchor integration.

**Next:** near-band supervision (near gold / band-balanced loss), hand-tuned-vs-learned per-game baseline,
`-log p_none` miss_costs + kickoff anchors in the replay, LOGO variance, retrain at 15 games when the
marathon lands.

**Data:** `G:\ballresearch\selector\v2_train.log` (+ `v2_train_run1_stridebug.log`); supervision
`sel_labels_*_full.json` (8 games). **Code:** commits `0390627`, `49a4c68`.

## EXP-BALL-28: soft in-field prior (± airborne dome) — NO effect on the tracker (2026-07-04)

Mark asked whether the field polygon eliminates off-field near distractors, and whether
out-of-polygon far detections might be AIRBORNE balls. Facts + test:
- The detector input is already hard-masked to polygon + 400 px far margin (kept open on purpose:
  cropping at the far line dropped ~1/3 of very-far GT — airborne/far-corner balls sit above it).
- EXP-BALL-17 showed a HARD in-field gate does nothing (0.24→0.24, distractors are in-field). Static
  mining (EXP session 07-04) showed hn2's leaked statics cluster in the far-margin/edge zones — so
  re-tested with a SOFT support cost (w=2.0, margin 120), with and without a 400 px airborne dome
  carve-out (`sweep_tracker` rows `strong +support`, `+support+dome`), on both hn2 held-out dumps:
  **identical to baseline on every metric, both games.** `static_persistence` already keeps the
  Viterbi PATH off those objects; their damage is to per-frame RANKING (argmax/selector), not the
  smoothed track. Rows kept in the sweep for future candidate regimes.
- The airborne thread stays live as designed (§3b aerial ball-state): EXP-BALL-11's "impossible
  67 m jumps" are ground-plane projections of flying balls; the concrete follow-up is an ARC-FIT
  feature (quadratic y(t), linear x(t) over the symmetric dump window — gravity-consistency) as
  selector evidence + dome-zone flying-ball rescue. Slotted for the ball-state phase.

## EXP-BALL-27: hn3b (mined, 2 epochs) — ALSO below hn2; the fine-tune lever is closed (2026-07-04)

`hm_reolink_hn3b` = resume hn2 + mined store + **2 epochs**: held-out Spc best SELECTED far
**0.624** (a1.0/mj40) vs hn2 0.703, near ceiling recovered to 1.0 but far ceiling 0.939 (−0.019);
Iron far 0.636 vs 0.727. Combined with EXP-BALL-25/26: EVERY warm-restart fine-tune variant
(8ep plain, 8ep mined, 2ep mined) lands BELOW the hn2 checkpoint on held-out, while mining only
ever helps relative to its epoch-matched control.

**Conclusions (hn series closed):**
1. **`hm_reolink_hn2` is the production detector checkpoint.** Do not warm-restart fine-tune it
   again on this corpus — the recipe is net-negative regardless of added negatives or epoch count.
2. Mined negatives are kept in the store (they demonstrably counteract overfit); their right use is
   the next FULL training run, not a fine-tune.
3. Remaining within-corpus detector lever: **Dahua supplemental joint training** (camera-balanced,
   warp-normalized — the original v4 cross-camera design; ~50 games / many venues never yet used).
   Remaining eval lever: more held-out labels (sets queued for Mark, candidate overlays injected).

## EXP-BALL-26: first TRUE mined-negatives round — mining is real but the 8-epoch recipe cancels it (2026-07-04)

**Run:** `hm_reolink_hn3` = resume hn2 + 8 epochs on the store WITH +2,391 mined hard negatives
(fixed miner; 14 games, 51–228/game; crops vision-gated: linesman-with-flag, spectator clusters,
player heads, goal-mouths, sideline clutter — the intended distractor taxonomy). Minimal pair vs
`hm_reolink_hn2ep8` (identical but NO mined crops; both stores also carry the 4× human-crop
oversampling, which hn2 itself predates).

**Held-out Spencerport three-way:**

| metric | hn2 (peak) | +8ep control | hn3-true (mined+8ep) |
|---|---|---|---|
| ceiling ALL / far / near | 0.964 / 0.958 / 0.989 | 0.948 / 0.936 / 0.989 | 0.960 / **0.961** / 0.956 |
| score-argmax near / far | **0.467** / 0.264 | 0.222 / 0.236 | 0.289 / 0.248 |
| best SELECTED ALL / far | 0.60 / **0.703** | 0.545 / 0.624 | **0.614** / 0.691 |

Irondequoit: hn3 strong-config far 0.727 (= hn2). Val recall flat ~0.40 throughout (still blind to
all of this — EXP-BALL-25's val≠held-out caution again).

**Read:** (1) **Mining works** — vs the clean control it recovers far ceiling (+0.025), far SELECTED
(+0.067), near argmax (+0.067). (2) **The 8-epoch fine-tune destroys roughly what mining earns** —
net vs hn2 is a wash on far and a clear near-argmax regression. The mined fraction is 3% of the
store; 8 epochs of the other 97% re-overfits.

**Next (launched 05:52): `hn3b` = same mined store, 2 EPOCHS.** hn3b far SELECTED > hn2 0.703 ⇒
mining iterates with short fine-tunes (and possibly mined-crop upweighting); hn3b ≈ hn2 ⇒ the
detector is venue-limited at the current corpus and VENUE DIVERSITY becomes the primary lever (the
long-standing data-scaling diagnosis).

## EXP-BALL-25: hn1/hn2 mining NEVER RAN — gains were epochs; epochs-alone has now PEAKED (2026-07-03)

**Discovery (from the logs, while relaunching round 3).** `hn_mine.log` and `hn2_mine.log` both end in
the same crash: `AttributeError: 'dict' object has no attribute 'append'` — the miner assumed the
old bare-list `index.json` while the store has the `{"summary","items"}` form. **Zero mined hard
negatives ever entered `crops_reolink`** (exactly 1 orphan `*hardmine*` .npy exists, from today's
crash). CORRECTION to EXP-BALL-18/19/22: the "hard-neg" gains (near argmax 0.244→0.378→0.467, Spc
far ceiling →0.958) were produced by **+8 training epochs per round** (hn2 additionally trained with
the +1,526 human crops appended by the dict-aware `build_human_crops`, store 76,875→78,401). Miner
fixed (`load_index`/`save_index`, both forms, round-trip-tested; commit 8b948bd).

**Epochs-only control (accidental but clean): `hm_reolink_hn2ep8`** = hn2 + 8 more epochs on the
UNCHANGED store (tonight's first chain ran with the still-broken miner). Held-out Spencerport vs hn2:

| metric | hn2 | hn2+8ep control |
|---|---|---|
| ceiling ALL / far | 0.964 / 0.958 | 0.948 / **0.936** |
| score-argmax near / far | 0.467 / 0.264 | **0.222 / 0.236** |
| best SELECTED ALL / far | 0.60 / 0.703 | 0.545 / 0.624 |
| near med-rank | 6 | **11** |

**The epochs lever has peaked at hn2 and is now degrading** (held-in Cleveland val recall stayed
~0.40 — val does not track held-out; known caution, now quantified). Artifacts renamed
(`hm_reolink_hn2ep8`, `cands_*_hn2ep8.pkl`, `sweep_hn2ep8.log`).

**True round 3 (first honest mined-negatives run) launched 22:51** from the fixed miner
(`selector_hn3_chain`, same recipe: resume hn2 + 8 epochs, only difference = mined crops in the
store). Clean A/B against BOTH hn2 (the peak) and the epochs control: hn3 > hn2 ⇒ mining is a real
lever; hn3 ≈ control ⇒ the detector lane is data-limited ⇒ venue diversity becomes primary.

## EXP-BALL-24: selector KILL TEST — NO-GO at 2-game supervision; depth-cal rescoring a wash (2026-07-03)

**Setup (the pre-registered Phase-1 gate for the learned-selector bet).** Selection-level
labels on 2 training games (Cleveland 505 + Chili 778 frames). Training
labels: labels from a reference model, with human labels overriding them.
Listwise net (14 context features, softmax over 24+none), evaluated on the held-out hn2 dumps.
**GO required: learned argmax ≥ +0.15 over raw argmax on far AND near, BOTH games.**

**Result: NO-GO.**

| game | raw argmax (near/far) | LEARNED argmax (near/far) | best learned-emission tracker (far) | hand-tuned tracker (far) |
|---|---|---|---|---|
| Spencerport (n=420) | 0.467 / 0.264 | **0.300 / 0.294** (−0.17 / +0.03) | 0.29 | **0.703** |
| Irondequoit (n=27) | 0.188 / 0.273 | 0.375 / 0.455 (+0.19 / +0.18) | 0.60 | 0.727 |

Training never fit well (val CE ~1.9 ≈ choosing among ~7; no early stop in 60 epochs). Notable: the
training windows carried **0 none-labels and 0 gold** (the games' human labels fall outside the
dumps' 6,000-frame GT spans), and the label mass is far-biased — consistent with the near
degradation on Spc.

**Knockout diagnostics (the useful part):**
- knockout **score** → far collapses (Spc 0.215): the score family carries most of the signal.
- knockout **geometry** → far IMPROVES on both (Spc argmax 0.294→0.376, Iron 0.455→0.636): at
  2-game scale the depth/infield/size features are venue-overfit noise — the red-team's watch-item
  confirmed empirically.
- window/persistence/frame knockouts ≈ wash at this scale.

**Depth-calibrated confidence replay (B-lever 2, `sweep_tracker` DEPTH-CAL rows):** re-scoring
candidates by score-percentile-within-depth-band: Spc argmax far +0.03 / near −0.11, tracker far
0.636 vs 0.682 raw; Iron tracker far 0.636 vs 0.727 raw. **Wash-to-negative** — the raw sigmoid is
saturated, so percentiles recover no ordering information. Calibration must come from the detector's
TRAINING (which hard-neg rounds demonstrably do: hn2 near argmax 0.30→0.467).

**Decisions.**
1. Per the pre-registered branch: **B-track is now primary** — hard-neg round 3 launched
   (`selector_hn3_chain`: mine with hn2 → fine-tune → dump both held-out → sweep; first live run of
   the segment-decode miner).
2. The learned selector is NOT dead-and-buried — Iron's +0.18/+0.19 and the score-knockout collapse
   show a learnable, transferring signal exists — but it goes back on the shelf until the
   supervision is materially better: full-game dumps (not 6k windows), many more games, none-labels
   + gold overlay in-window, and geometry features dropped until venue count supports them. Do NOT
   re-run the same 2-game test expecting different results.
3. Keep: the harness (features/net/labels/kill CLI), per-frame `miss_costs`, kickoff `anchors` —
   all integration-ready when (2) is revisited.

## EXP-BALL-23: viewport-loader alignment audit — PASS, viewport math unblocked (2026-07-03)

**Why.** EXP-BALL-16 flagged all app-viewport comparisons as untrustworthy (loader misalignment
suspected). The selector iteration's acceptance protocol (T3) is a mathematical our-viewport-vs-
app-viewport comparison, so alignment had to be established first.

**Method.** Box-scratch `G:\ballresearch\selector\viewport_audit.py`: sample the converted camera-framing file
rows at 25/50/75% of a game; composite (a) the source panorama cropped at the sidecar `(x,y)` with a
crosshair vs (b) the reference-rendered video frame at the same global index (and at candidate trim
offsets). Vision-verified panel-by-panel.

**Results.**
- `flash__2024.05.01_vs_RNYFC_away` (Dahua, main-dir `-once-processed.mp4`): **3/3 pose-exact** —
  same instant, crosshair on the framed action. `(seg,f)→global` mapping + pan-center semantics RIGHT.
- `heat__2026.05.31_vs_Spencerport_gold_2_away` (Reolink, render in the upload subdir): tested offsets
  {0, 1162}: **3/3 match at offset 0** (e.g. g=60426: AR in red + identical spectator poses in both
  panels); offset 1162 clearly a different moment. So the sidecar is already on the combined/global
  axis and the subdir render aligns 1:1 — it was made from the UNTRIMMED raw (10.6 GB ≈ combined);
  the far-label +1162 trim belongs to the YouTube upload only, NOT the render.

**Verdict: viewport comparisons are trustworthy** on both the main-dir and subdir-render layouts
(cv2 frame seek verified pose-exact at sampled frames). Composites: `G:\ballresearch\selector\
vp_audit_{rnyfc,spc}\*.jpg`.

## EXP-BALL-22: RANK diagnostic + hn2 read-off — the ball is present but DEEPLY buried (2026-07-03)

**Question.** (a) When selection misses, is the GT ball ranked 2–5 by score (a context re-ranker can
fix it) or 11+/absent (the detector buries it)? (b) Did the 2nd hard-negative round (`hm_reolink_hn2`,
dumped 7/2 but never read) move anything? Tool: new `sweep_tracker` RANK section (`rank_table`) — the
GT ball = nearest candidate in meters within R15; report its 1-based score-rank per band, `--rank-only`
for fast replays. (This is the rank script the 07-03 session attempted; the `geometry` API mismatch is
resolved by using `image_to_world`/`expected_ball_diameter_px` exactly as `_ceiling` does.)

**RANK result (epoch-3 human model dumps; GT sets are hard-mined, so ranks are biased hard):**

| game (band, n) | r1 | r2–3 | r4–5 | r6–10 | r11+ | absent | med rank |
|---|---|---|---|---|---|---|---|
| Spc near (90) | 0.12 | 0.12 | 0.10 | 0.23 | **0.42** | 0.00 | 9 |
| Spc far (330) | 0.17 | 0.08 | 0.05 | 0.15 | **0.46** | 0.08 | 10 |
| Iron near (16) | 0.06 | 0.06 | 0.12 | 0.12 | **0.56** | 0.06 | 14 |
| Iron far (11) | 0.18 | 0.27 | 0.00 | 0.00 | 0.45 | 0.09 | 8 |

**hn2 read-off (Spencerport n=420 / Irondequoit n=27):**
- **Ceiling UP, no regression:** Spc ALL 0.936→**0.964**, far 0.918→**0.958**, near 0.989. Iron flat
  (0.926/0.938/0.909).
- **Near ranking improved a lot:** Spc near argmax 0.30→**0.467** (hn1 was 0.378 — still climbing),
  med rank 9→6, r11+ 0.42→0.32. **Far barely moved:** argmax 0.239→0.264, r11+ 0.46→0.44, med 10.
- **Best SELECTED:** Spc far **0.703** (a3.0/mj15/v8), near ≤0.34; Iron far **0.727** (a1.0/mj25/v12),
  near 0.75 @ a0.3/mj15/v8 (n=16, directional). The per-game optimum DISAGREES across games again
  (Spc wants α3.0, Iron α0.3) — the hand-tuned emission is fragile, same as EXP-BALL-20.
- **Confidence-hybrid identical at T=0.2..0.7 on both dumps** — raw sigmoid saturated ≥0.7 essentially
  everywhere (confirms EXP-BALL-19); raw score carries almost no usable confidence signal.

**Conclusions.**
1. On hard frames the ball is in the candidate set (absent ≤0.09) but **rank 11+ of 24 roughly 40% of
   the time** — this is NOT a "rank 2–5, light re-rank" situation. Any learned selector must lift
   deeply-buried candidates on context alone → the Phase-1 kill test (learned argmax ≥ +0.15 both
   bands, both games) is the decisive gate before building on bet (A).
2. **Hard-negative mining (B) is still climbing** (ceiling +0.04 far, near argmax +0.09 over hn1) →
   run round 3; make **hn2 the base detector** for kill-test dumps and future evals.
3. Depth-calibrated confidence is strongly motivated: scores are saturated and carry no cross-frame
   ranking signal (score_norm is per-frame-max anyway).

**Code:** `training/cli/sweep_tracker.py` (`rank_table`, `--rank-only`), `tests/test_rank_diagnostic.py`.

## EXP-BALL-21: raw per-segment decode replaces combined-video decode (2026-07-02)

**Problem.** Extracting crops/strips by sequentially decoding the per-game `combined.mp4` is slow (a
full-game `__hard` set decodes ~88k 7680×2160 HEVC frames — the human-label crop build took ~2h and a
scheduled-task time limit killed it right before the index write) and fragile (a corrupt packet
crashes the whole decode — the Flaitz game produced no far-label set at all).

**Findings (verified, not assumed).**
- `combined.mp4` is a **stream-copy concat** of the raw segments + realigned audio, so a raw-segment
  frame is **bit-identical** to the combined's `global = segment.global_offset + f` (mean-abs-diff
  0.00, incl. across a segment boundary).
- Both the combined and the raw Reolink clips are **VFR** (irregular PTS — half-frame offsets, dropped
  frames), and the raw clips are **GOP=20** (not GOP=1 as an old docstring claimed). So per-frame
  seeking must land on a keyframe and decode forward, indexed by presentation-order PTS.

**Solution.** `data_prep/segment_decode.py::extract_frames_from_segments`: map each wanted global to
`(segment, f)`, per segment build the presentation-order PTS list, seek to the keyframe ≤ each cluster
and decode forward. Corruption-isolated per segment; decodes ~one GOP per label, not the whole stream.

**Validation.** Module: 11/11 frames pixel-exact incl. cross-segment + a consecutive band. `build_far_
label_queue` (tool since removed): Flaitz (which crashed before) now builds 150/150 strips, vision-confirmed clean. `build_
human_crops`: Fairport rebuild matches old crops to ≤10/255 (NVDEC-vs-CPU decoder rounding, not
misalignment — a wrong frame is 30–80). Wired into both CLIs (the label-queue builder since removed).

**Code:** `data_prep/segment_decode.py`, the label-queue builder (removed from the repository), `cli/build_human_crops.py`.

## EXP-BALL-20: cross-game validation (Irondequoit) — generalizes, but the mj40 default was overfit (2026-07-02)

Every labeled Reolink game except Spencerport and Irondequoit 06.15 was in the dataset (Cleveland as validation, the rest training),
so the only clean 2nd held-out game is **Irondequoit 06.15** (held out from this detector; its human-label sets had been training data in the
earlier EXP-BALL-14 recall run, 2026-06-26; n=27 GT in span, so noisy but directional). Dumped with the hard-neg model,
swept:

| config | ALL | NEAR | FAR |
|---|---|---|---|
| candidate ceiling | 0.926 | 0.938 | 0.909 |
| score-argmax (no track) | 0.074 | 0.062 | 0.091 |
| baseline (tight mj6) | 0.296 | 0.188 | 0.455 |
| a0.3 mj40 v20 (shipped) | 0.296 | 0.188 | 0.455 |
| **a1.0 mj15–25 (best)** | **0.481** | **0.312** | **0.727** |

**Validated:** (1) the detector generalizes — Iron ceiling 0.91–0.94 ≈ Spencerport 0.95. (2) Teleport
loosening generalizes — far 0.455→0.727. (3) The tracker adds real value — argmax 0.07 vs tracker 0.48
(opposite of Spencerport, where argmax was competitive — Iron's candidates are noisier, so context matters
more). **Corrected:** the single-game optimum (a0.3, mj40, v20) was **Spencerport-overfit** — on Iron it
gives far 0.455 vs 0.727 at the tighter a1.0/mj25, and **α=1.0 beats α=0.3 decisively** (the hard-neg
detector's scores are now worth trusting). → robust default set to **α=1.0, mj=25, v=12** (Spc far
0.648/near 0.189; Iron far 0.545–0.727/near 0.312). Far cross-validated ~0.55–0.73 (target 0.809 — closer,
not there); NEAR still ~0.19–0.31 (target 0.978) — the open frontier (EXP-BALL-19).

## EXP-BALL-19: hard-neg fine-tune (modest far gain) + near is a TWO-part problem (2026-07-02)

**Hard-neg fine-tune** (the hard-negative miner [removed from the repository] → augment store → `train_v4_heatmap --resume best.pt`,
8 ep; re-dump + re-sweep). Fine-tuned candidates vs original, held-out Spencerport R15m:

| | far (best cfg) | near argmax | near (best tracker) | ceiling |
|---|---|---|---|---|
| original best.pt | 0.618 | 0.244 | 0.222 | far .933 / near 1.0 |
| **hard-neg best.pt** | **0.648** | **0.378** | 0.189 | far .939 / near .989 |

Hard-neg **cleaned the candidates** (old tight-teleport baseline far 0.288→0.597) and **improved near
detection** (argmax 0.244→0.378) — recall held (0.384), ceiling held. Far nudged 0.618→0.648.

**The confidence-hybrid (EXP 3) failed as a near fix:** the detector's top RAW sigmoid score is saturated
(~1.0 every frame), so "trust argmax where score≥T" collapses to plain argmax at all T. Size-consistency
can't separate a near ball from a far distractor either (both are size-consistent at their own locations).

**Near is now a diagnosed TWO-part problem:** (a) **detector near-score** — even argmax hits only 0.378
(ceiling 0.989), so a distractor still outscores the near ball **62%** of near frames; hard-neg helped but
not enough. (b) **global-path tracker** — argmax (0.378) beats every tracker config on near (≤0.189): the
single global-smooth Viterbi sacrifices the minority near-excursions (90 near vs 330 far) to keep the far
track smooth. Neither yields to a config tweak. → the near fix needs a **near-focused detector pass**
(more near GT / near-distractor hard-negs) AND a **non-global-single-path selector** (mode-aware /
per-frame-competitive — the world-model). Far (0.648, target 0.809) is candidate-quality-limited.
Cross-game validation (Irondequoit, held-out) running.

## EXP-BALL-18: the app's "viewport/sidecar" is camera FRAMING, not ball detection — real bar reset (2026-07-01)

Chasing "beat the reference model" needs a valid bar. The converted camera-framing file starts at x=3840,y=1080 = exact
frame-center of 7680×2160 (constant for the first frames) — it's the app's camera **pan center** (frames a wide
region), not the ball. The `<processed>.mp4.jsonl` sidecar `xy` is the same camera-framing signal (R15m
**0.022**, median **53 m** vs GT — a working camera is not 53 m from the ball; it frames a region with
the ball off-center). So BOTH are camera framing, **NOT the reference model's ball detection**, and `load_viewport`'s
"selected ball" docstring is mislabeled. This also finally kills the "0.15 far" premise
(EXP-BALL-08/16) — that number was the viewport too.

**Valid bars (meters vs human GT, held-out Spencerport):**
- The reference model DETECTIONS → OUR tracker: **far 0.809, near+medium 0.978** (overall 0.845) — the real "beat the reference model on detection"
  target (same tracker both sides).
- OUR candidate ceiling: **far 0.933, near 1.0** — above the reference detections' score through our tracker
  (0.809 far): the ball is in our candidates more often than that pipeline finds it; the residual is SELECTION/SCORE.
- OUR detector→tracker now (post teleport fix): far 0.618, near 0.222.

**Targets:** far **> 0.809**, near+medium **≥ 0.978**. The near gap (0.222 vs 1.0 ceiling; even argmax 0.244) is
a detector-SCORE problem — near distractors (players) outscore the near ball. → hard-negative fine-tune
(EXP-BALL-19, running overnight) is the lever for BOTH far and near.

## EXP-BALL-17: the teleport gate was the far-ball selection bug (2026-07-01)

**Setup.** Held-out Spencerport, reference-label `best.pt` (val 0.397), meters-to-human-GT. Built an offline
tracker sweep (`cli/eval_detector --dump-cands` → `cli/sweep_tracker`): cache the 1,501-frame candidate
set once (~40 min decode), then replay `world_model.reranker` under many configs in seconds — the ceiling
is candidate-fixed (the bar), only selection changes. This broke the 40-min-per-hypothesis loop.

**Cheap gates first — both FAILED (as designed to test):** in-field gate = no change (0.24→0.24; the
distractors are IN-field, not off-field). Size-consistency HARD gate DROPPED the ceiling 0.94→0.869
(rejected real balls — the pixel-blob size measure is unreliable near lines/bright patches); a soft size
prior also hurt. → candidate **gating** is not the selection fix.

**The lever = the teleport gate.** The tracker mis-selects though the ball is a candidate 94% of the
time; even NEAR balls fail (0.067, ceiling 1.0), so it's the tracker, not the candidates. Sweep:

| config | ALL R15 | NEAR | FAR | median |
|---|---|---|---|---|
| candidate ceiling (bar) | 0.948 | 1.0 | 0.933 | 2.7 m |
| score-argmax (no tracker) | 0.293 | 0.244 | 0.306 | 60.4 m |
| baseline (mj6 v2.5) | 0.24 | 0.067 | 0.288 | 51.5 m |
| **mj40 v20 (new default)** | **0.533** | 0.222 | **0.618** | **12.6 m** |

The old tight **meters-space** gate hard-excluded the true far candidate (meters are ill-conditioned near
the far touchline — EXP-BALL-11's 82.5%). Loosening it (max_jump 6→40, vmax 2.5→20 per frame) lifts far
R15m **0.288→0.618**, median **51.5→12.6 m**, and the tracker finally beats argmax (0.293). `alpha=0.3`
and `static_w=2.0` stayed best (raising alpha / cutting static both hurt); Kalman marginal-positive;
size & support priors hurt/null. Shipped as the `RerankConfig` default.

**Still open:** (1) far 0.618 < ceiling 0.933 — our candidates are noisier than the reference model's
(reference-dets→our-tracker 0.809 far); cleaner scores (hard-negatives) is the next
far lever. (2) NEAR 0.222 ≪ 1.0 ceiling and ≈ argmax — a single global-smooth path can't cheaply follow
far↔near excursions; needs per-frame trust / mode-aware selection (the world-model). (3) Validate
mj40/v20 across the held-out span before fully trusting the new default (sweep-optimum on one game).

## EXP-BALL-16: detector trained on labels from a reference model + OUR existing tracker (not the viewport) (2026-06-30)

**Hypothesis (Mark).** Our detector is better on far balls (human GT); the reference model is better on near/normal.
Train our detector on labels from a reference model, with human GT overriding them (preserving our far
advantage), so OUR **existing tracker** (fed OUR detector's detections) follows the ball to viewport
tolerance (~10–15 m) everywhere — matching the reference model in normal play, beating it on far.

**GT-grounded diagnosis (the pivotal result).** On **1,880 human far-GT balls** (frames the reference model
loses), scored in meters (diagnostic CLIs, removed from the repository; private archive):

| signal | R15 m | median err |
|---|---|---|
| candidate ceiling (ball in the reference model's detection set) | **0.97** | 0.3 m |
| **existing tracker over the reference-model detections** | **0.766** | 2.1 m |
| our evaluation rule: candidate nearest the app's viewport | 0.10 | — |
| **the app's viewport (camera framing, scored as a point)** | **0.147** | 41.2 m |

So the reference model's detector **finds** the far ball 97% of the time, and the existing tracker over the
same detections reaches 0.77. The app's viewport is a different measurement — camera framing, not a ball
track — and scored 0.15 on these frames (that viewport score was later found invalid — see "The viewport
baseline is BROKEN" below and EXP-BALL-18). **Conclusion:
detection is fine, picking the ball among the detections is what matters, and the existing tracker already
does it.** Dense tracker-vs-viewport agreement across whole games is low (median
13–50 m) because the viewport is a loose camera-centre, not a tight ball track — reinforces the above.

**Method.** Training labels: labels from a reference model, with human labels overriding them.
Training: `build_heatmap_crops` (NVDEC) → HeatmapNet base24. Held-out `heat__2026.05.31_vs_Spencerport`
(545 GT). Crop vision-gate caught 3 label bugs pre-training (warm-up, off-field, Dahua noise).
Reolink-primary first build (2024 Dahua = noisy detection + no GT anchor).

**Result (2026-07-01) — DID NOT meet the goal; the win is a precise diagnosis, not a "beat".**
Reolink build = **76,875 crops / 15 games**. Held-in Cleveland val recall peaked **0.397 @ epoch 10**
then flat → watcher early-stopped at epoch 16. Held-out eval on Spencerport (n=420 GT in the capped
span 6714–12714), R15 m:

| row | ALL | NEAR+MED (n=90) | FAR (n=330) | median |
|---|---|---|---|---|
| **OUR detector → tracker** | **0.24** | **0.067** | **0.288** | 50–65 m |
| the app's viewport (camera framing) | 0.026 | 0.044 | 0.021 | 57–66 m |
| Reference model dets → OUR tracker | 0.845 | 0.978 | 0.809 | ~3 m |
| OUR candidate ceiling | 0.948 | 1.0 | 0.933 | ~3 m |

**Read (honest):**
1. **OUR detector→tracker fails** (R15m 0.24, median 51 m) — the pipeline does NOT follow the ball. Goal not met.
2. **The viewport baseline is BROKEN** (R15m 0.026, median 57 m; within 5 m only 0.2% — not a
   credible number for a shipping product). Our viewport loader is misaligned
   (frame-index or coordinate/scale). So "0.24 > 0.026" beats a broken baseline — **meaningless**. This
   also discredits the earlier **"0.15 viewport far bar"** (EXP-BALL-16 above): same viewport-extraction
   artifact + cherry-picked frames. **Do not trust any viewport comparison until the loader is audited.**
3. **Trustworthy (viewport-independent) diagnosis:** our detector SEES the ball (ceiling 0.95, near 1.0),
   our tracker WORKS (the reference-model dets → our tracker 0.85), but **our detector → our tracker = 0.24**. The
   gap is **SELECTION**: our detector emits the ball among top-k=24 peaks *plus* many confident
   distractors (the reference model emits few, ball-focused), and the Viterbi tracker locks onto a smooth distractor
   trajectory. Tell-tale: NEAR (0.067) is WORSE than FAR (0.288) — a ball-following tracker would ace big
   near balls; ours is stuck on distractors regardless of ball position.

**Next (the real lever): candidate quality, not epochs.** Suppress distractors / calibrate peak scores /
tighten top-k so the tracker can pick the ball from our peaks (it already can from the reference model's). Separately,
**audit the viewport loader** before believing any viewport number. Detector + tracker are both
sound in isolation — the join is the whole problem.

Supersedes the far-weight dead end (EXP-BALL-13/14) and the world-model-reranker plan; the lever was
never loss-weighting or a bespoke re-ranker — it was giving the existing tracker good detections.

## EXP-PHASE-18: parent event-tap phase anchors — GT simulation validates + hardens (2026-07-02)

**Goal (Mark):** parents already tap Kickoff/Halftime/2nd-Half/Final-Whistle in moment-tagger
(`EventSyncPrompt` → `sync_anchors`). Consume those as human anchors to narrow the phase boundaries —
especially KO/END, the detector's weakest — but robustly, since parents mis-tap. Trust model: a lone/
scattered tap is the LOWEST-quality signal; ≥2 parents agreeing within 10s are a TRUSTED consensus.
Fetch gated on TTT login (a TTT feature). PR #101.

**Design:** `event_tap_anchors.build_anchors` clusters taps per boundary (≥2 within `CLUSTER_WINDOW_S`
= high confidence at the cluster median, outliers excluded; else low). `fuse_phases(anchors=…)`
reconciles: HIGH snaps to a whistle within `ANCHOR_SNAP_SEC` (that whistle IS the event) or, for a
weak (symmetric-prior, no-whistle) KO, direct-fills it; LOW only snap-fills a weak boundary. No-op
when `anchors=None`, so the validated scorecard is byte-identical.

**Method:** no real parent taps exist for the historical GT games (parents tag live games; these were
tagged by Mark), so validate by SIMULATION — `training/data_prep/phase_anchor_eval.py` synthesizes
realistic taps at the true boundaries (reaction lag + jitter) under 5 scenarios and re-fuses WITH vs
WITHOUT anchors, scoring |err| vs human GT across 38 aligned GT games (misaligned excluded, as
phase_eval).

**Result (mean boundary error, s):**
- **trusted_cluster: 155.0 → 101.5 (−53.6)** — **kickoff 262.4 → 97.4 (−165), 17/38 improved, 0 worse**;
  ALL worse=5/152, max regression **+2s** (snap jitter).
- **lone / scattered / wrong_kickoff: 0 changed, 0 worse** — low-quality + mis-labelled taps are inert.
- confidently_offset (contrived: 3 parents all agree but ~40s off): −38.8 net, but 14/152 worse
  (max +52s).

**Failure found + hardened (the sim's payoff):** an early version snapped a "kickoff" tapped at the
2nd-half time to the wrong whistle — **KO 119s → 3235s**, a catastrophe the unit tests missed. Added a
STRUCTURAL-SANITY guard (an anchor may not cross its neighbouring boundaries) + CORROBORATION (an
uncorroborated high cluster can't move a confident boundary). Both verified by re-run: wrong_kickoff →
0 changed. Dropping the weak-KO direct-fill (to also zero-out confidently_offset) was tested and
reverted — it collapsed the real KO win from −165s to −29s, i.e. the win comes from correctly filling
KOs the detector had no whistle for.

**Conclusion:** validated — trusted clusters materially improve KO with no meaningful regression, bad
taps are safe. Residual: `confidently_offset` is net-positive but not zero-regression; it needs an
unrealistic input (agreeing parents saw the same event), so accepted as a known edge. Merged (#101);
anchors default off / TTT-login-gated.

## EXP-PHASE-16: combined-video KO — strategy sweep hits a signal ceiling at 9/14 (2026-07-01)

**Goal (Mark):** get combined-video (untrimmed, production) KO decently close so it can drive the
trim. Current: **9/14** within-10s. The 5 misses: 03.21 (+527, NO whistle in the video), 05.30-Fair
(-261) + 05.30-West (-279) (warm-up whistle picked over the real KO), 06.04 (-40) + 06.10 (-42)
(small, early). The two 05.30 games are the real targets. Swept candidate localizers on the cached
combined signals vs human GT.

**Strategies tried (all measured on the 14 GT combined games):**
- **Extended bench-dip clear** (skip a warm-up whistle when a field-empty starts up to 180s after it,
  long-clear threshold 72s): FIXES 05.30-West (its bench dip 2:50-4:14 disqualifies the 0:18 warm-up
  whistle) but BREAKS 05.10 (+258) -- 05.10's first-half dip 12:26-14:02 empties for 108s and reads
  as a pre-kickoff clear. Net 0. Bench dips and first-half stoppage dips are the same size/depth.
- **Settle-point** (KO must be after the field settles into sustained play): overshoots badly
  (05.28 +352, West-Seneca +175, 06.10 +300) -- first-half stoppages reset the "settle" point.
- **Halftime-anchored symmetric KO** (find the central halftime dip, HT=whistle before it, 2H=whistle
  after, KO = HT - (END - 2H)): **1/14** -- combined HT/2H localization is too noisy to anchor from.
- **The app's camera framing as a ball-position proxy** (both the restart detector AND raw trajectory, read
  from the app's `.mp4.jsonl` camera-framing sidecar): its center "restarts" are
  scattered mid-play passes, not the kickoff. Framing trajectory around KO: 05.30-Fair's camera center
  settles static pre-KO but the move is <180px (missed) and post-KO it parks; 05.30-West's camera center
  never goes static (warm-up shooting is continuous); 05.31-Spencerport's parks at a CORNER after KO
  (not center). This framing proxy is unusable as a kickoff signal.

**Why the 2 hard games are signal-limited:**
- 05.30-Fair: the warm-up whistle (1:45, field 0.60x busy) reads MORE like a kickoff than
  05.31-Spencerport's REAL KO (2:53, 0.56x busy) -- so no field-level threshold separates them
  (raising LO past 0.56 kills Spencerport before it fixes Fairport).
- 05.30-West: the bench dip is real but indistinguishable from a first-half stoppage (same on 05.10).
- 03.21: no whistle at all -- undoable from audio.

**Conclusion:** combined KO is at its **9/14 ceiling** for the available signals (whistle +
player-curve + camera framing as a ball-position proxy). No swept strategy beats it without an equal-and-opposite regression.
FOR TRIMMING this is workable: 9 trim-correct + 06.04/06.10 (small & EARLY -> the 4-min backup makes
them safe) = 11/14 auto-trim-safe; 03.21/05.30-Fair/05.30-West -> NTFY (and 05.30-Fair/West can't be
usefully auto-trimmed anyway -- their detected KO is a warm-up whistle ~4.5min early, so trim=KO-4min
collapses to ~0). **The real unlock is a reliable KICKOFF ball-restart** (ball placed static at the
center circle, then kicked) from the HOMEGROWN ball detector -- the app's camera framing (used as a ball-position proxy) can't provide it, but
the in-house detector (once accurate) can, and that's the definitive KO signal these games need.

---

## EXP-PHASE-15: halftime anchor — dip→whistle-before, central dip, KO decoupled (2026-07-01)

**Goal (Mark's algorithm):** the field empties at halftime, but the empty region LAGS the whistle
(players run off AFTER the whistle), so HT = the WHISTLE JUST BEFORE the halftime field-empty; if no
whistle within ~2min before the decline, fall back to the DECLINE ONSET (first players leaving).
Parameterized the HT path (`PHASE_HT_MODE` / `PHASE_HT_DIP_SELECT` / `PHASE_HT_DECLINE_REJECT_SEC`)
and swept via the authoritative `phase_detect --predict` + `phase_eval` (NOT side-probes -- the
`phase_cache` disagrees with the scorecard on `--game` runs, so all tuning went through the scorecard).

**Why the old primary failed (W.Seneca):** the committed HT anchored on a central DOUBLE-blast with a
following dip. When the real halftime whistle is a SINGLE blast (W.Seneca 30:13), it's invisible to
that rule, which grabbed a stray double-blast (32:58) sitting INSIDE the empty region -> +163s late.

**Two findings from the sweep:**
1. **central dip >> longest dip.** `longest` scored 51/63 -- a first-half stoppage can be the longest
   field-empty (06.10: a deep 90s stoppage dip at 20:52 vs the real shallow central halftime dip that
   only reaches 3-4 players near center). Selecting the most-CENTRAL dip fixes this. `central`=54/63.
2. **HT feeds KO -> must decouple.** A naive dip-first (HT drives everything) fixed W.Seneca HT but
   BROKE its KO (+0->+175s): KO's symmetric prior `ko_sym = ht - (end - sh)` shifts with HT, which
   rerouted KO's fallback from `firstw` onto a warm-up whistle (3:07). Fix: keep `ht_ko` = the
   COMMITTED halftime estimate and anchor KO (`prek` window + `ko_sym`) to it, while the OUTPUT HT
   (+ 2H window) uses the dipfirst value. KO then never moves when HT is refined.

**Result (trimmed reolink, authoritative scorecard):** committed **53/63** -> dipfirst+central+decoupled
**54/63 (86%)**: KO 13/15 (unchanged), HT **14->15/18** (W.Seneca +163->-2s, no other HT regressed),
2H 14/18, END 12/12. Fixtures byte-identical (06.08/06.06-S/05.28 unchanged). Combined-video KO
unchanged **9/14** (KO decoupled). `HT_DECLINE_REJECT` 90/120/150 made no difference (a whistle is
always found in-window on these games); kept 120. Shipped as the default `PHASE_HT_MODE=dipfirst`.

**Still-missed HT (3):** 03.21 (no-whistle video), 05.30-Fairport (+18s, borderline), 06.07-BU15
(+306s -- degenerate: the field never clearly empties so there's no halftime dip to anchor). These
need a signal the whistle+curve doesn't carry; left as-is.

---

## EXP-PHASE-14: untrimmed-KO — opt-in localize + full-field BAND anchor (resolves 13) (2026-06-30)

**Goal:** push combined-video KO past b74f0a0's whistle-clear anchor without the trust-precision
collapse EXP-PHASE-13 hit when it tried the full-field anchor. Measured on the now-**16-game**
combined cache (`phase_cache_comb\`, `_combval.py --localize`), two-front gate = trimmed stays reolink
53/63 AND combined KO improves with few confident-wrong trims.

**Two changes vs b74f0a0 (both load-bearing):**
1. **Opt-in `localize`** — `fuse_phases(signals, *, localize=False)`; the trimmed CLI + fixtures fuse
   with the default (never call `locate_game_block`), `detect_phases` (production, combined) passes
   `localize=True`. This makes the 53/63 guarantee **structural** (localization CANNOT touch trimmed),
   so `locate_game_block` is now free to be aggressive without any trimmed risk. Verified: trimmed
   reolink **53/63, END 12/12 byte-identical**; 3 fixtures pass; ruff clean.
2. **Full-field BAND anchor** — KO whistle = first blast with in-field count in
   `[0.55, 1.8] × busy` (busy = p75 of the smoothed curve) AND not-cleared. EXP-PHASE-13's full-field
   anchor used only a LOWER bound and over-localized onto the **dense both-teams-warming-up crowd**
   (06.06 warm-up ~3.0× busy read as "full" → +323s, ok=True). **The UPPER bound (1.8) is the fix:** it
   rejects that crowd (06.06-Lakefront-Sullivan warm-up 2.2-3.0× excluded, real KO 1.33× kept → -1s).

**Result (combined, 14 scoreable non-truncated reolink):** KO≤10s **9/14** (b74f0a0 baseline 8/13);
**05.31-Spencerport -83s→-1s** (warm-up whistles at 0.44× busy dropped, kickoff at 0.56× kept — this
removed a b74f0a0 DANGEROUS). Trust: **7/9 trusted-KOs correct**; the 2 wrong-trusted shrank from
b74f0a0's -83/-154s to **-40s (06.04) / -42s (06.10)** — small enough that the S3 NTFY screenshot
verify-loop catches them.

**Failed levers this session (reverted / not baked):**
- *Curve block_start = onset of longest sustained high-play run:* the steadiest high-play is MID-half,
  so block_start landed at 26:02 / 37:02 etc., overshooting KO. Scored 3-4/13. Confirms EXP-PHASE-13's
  "curve head too noisy" for onset localization.
- *Bench-dip via loosened clear (`LONG_CLEAR 120→72s`, `WINDOW 75→180s`):* fixed 05.30-Western-NY
  (bench dip 2:50-4:14 skips its 0:18 warm-up whistle → 4:55 -2s) but **broke 05.10** (+258s DANGEROUS
  — its first-half dip 12:26-14:02 empties for 108s and now reads as a lineup clear). **Bench dips and
  first-half stoppage dips are indistinguishable by duration/depth/timing at 12s sampling** — loosening
  to catch one catches the other. Kept the safe 120/75.
- *Center-ball-restart refinement of the anchor:* the sidecar's center restarts are scattered mid-play
  center passes, NOT the kickoff (06.04 has zero within 75s of its real KO). Not usable as a KO signal.
- *Symmetric-prior cross-check for trust (untrust when anchor disagrees with HT-(END-2H)):* flags the
  wrong 06.04 (anchor 7:57 vs sym 8:43) but ALSO the correct 05.31-Spencerport (its 2H is -104s, so sym
  is 104s off) — no clean separation. Not baked.

**Honest bottom line:** combined KO **9/14 (64%)** vs trimmed **53/63 (84%)** — a real +1 over b74f0a0
with smaller dangerous errors and a cleaner (structural) safety guarantee, but still short of the
trimmed bar. The 5 misses are each genuinely hard from audio + player-curve alone: no-whistle video
(03.21 — correctly untrusted), warm-up whistle over a populated field with no bench dip (05.30-Fair
— untrusted), bench dip indistinguishable from a first-half dip (05.30-West — untrusted), **missing
KO whistle** (06.04, real KO 8:37 silent → anchors the 7:57 pre-kick whistle, -40s), KO field-count
below the band (06.10, 0.50× busy, -42s). 3 of 5 are correctly UNTRUSTED (→ NTFY, no regression); 2
are trusted but only -40s and caught by human verify. This is the robust ceiling for this signal set;
a materially higher combined KO needs a signal the 180° audio+curve doesn't carry (e.g. the homegrown
ball detector's kickoff-restart once it exists, or a finer head curve that still can't separate the
two dip types here).

---

## EXP-PHASE-13: untrimmed-KO fix — locate_game_block + KO anchor (partial) (2026-06-18)

**Goal:** get KO reliable on the untrimmed combined video (the production regime) toward the trimmed
53/63 bar. Iterated against CACHED combined signals (`G:\ballresearch\phase_cache_comb\`); two-front
gate = trimmed scorecard stays reolink 53/63 (END 12/12) AND combined KO improves.
**What works (committed 415a980 -> 163c2ef -> b74f0a0):**
- `locate_game_block` wraps the validated fusion (renamed `_fuse_core`): on a combined video it anchors
  to the KICKOFF WHISTLE (first blast not followed by a sustained field-clear -- warm-up whistles
  precede the teams lining up), slices signals to the game block, fuses, offsets back. Trimmed uploads
  return `(0,dur)` = byte-identical no-op (53/63 + fixtures unaffected -- verified).
- KO = the kickoff-whistle anchor on a localized video (first blast >= block_start), not the fuse's
  within-block re-derivation (05.27 KO +54 -> -1s).
- `ko_trustworthy` = whistle/kick-anchored AND not-far-from-onset AND (ok OR localized) -- so a youth
  game with an exact KO but failed HT/2H (ok=False) is still trusted if localized; wrong-KO games stay
  untrusted (fall back to NTFY, never a confident mis-trim).
**Result (combined scorecard, 8 games cached so far):** KO<=10s **4/8** (05.10 -2, 05.07 -1, 05.27 -1,
05.28 -3); trustworthy **3/8, precision 3/3** (never trusts a wrong KO). Trimmed **53/63 unchanged**.
**Failed approach (reverted):** replacing the whistle anchor with a PLAYER-CURVE "first sustained
full-field run" onset (Mark's bench-dip idea) -- the head of the curve is too noisy, so it localized
TRIMMED videos and picked wrong onsets on combined: trimmed 53->44/63, combined KO 4->1/8. The
whistle-clear anchor is more reliable than the player-curve onset. Reverted cleanly.
**Honest state:** SAFE (no confident-wrong KO; wrong ones -> NTFY) with zero trimmed regression, but
NOT yet at the trimmed bar on accuracy. Hard remaining cases: no-whistle combined video (03.21,
`n_blasts=0`, flat curve -- likely un-doable, NTFY), recording-starts-at-kickoff (05.09 GT KO=0:00,
first whistle is a foul -- edge case even trimmed), warm-up whistle mistaken for KO where no clear
follows it (05.30 -261s, the whistle-clear heuristic's weak spot). Full 18-game combined scorecard
pending the signal cache (`_cacheall` on the box, ~10 games left).

**More attempts (Mark's hints: "one clear anchor per game, work forward/back" + "combine factors:
whistle + players + static ball + timing") -- net-negative, reverted to b74f0a0:**
- *Opt-in `localize` flag* (fuse_phases localize=False default; detect_phases -> True): CLEAN idea --
  makes the trimmed 53/63 guarantee STRUCTURAL (localization never runs on trimmed) instead of relying
  on a no-op. Worth keeping if this line is resumed.
- *Combination anchor: KO whistle = first whistle over a FULL field* (both teams on; warm-up whistles
  are over a sparse field). Verified the discriminator on the signals: 05.30 kickoff 6:04 @ 11 players
  vs warm-up 1:45/2:03/2:55 @ 4-6; 05.27 9:25 @ 7 + ball-restart vs warm-up 4:50 @ 2. It **fixed 05.30
  combined KO -261 -> -2s** (real win) and lifted combined KO 4/8 -> 6/13. BUT it **OVER-localizes**:
  it localized ~7/13 games, ~5 to a WRONG block, and those pass the sanity gate self-consistently
  (06.06 +323, 05.31 +72, both ok=True), so trust precision collapsed (whistle-clear: 3/3 -> full-
  field: 2/7). No trust rule (require ok / require localized / not-far) recovered precision because the
  wrong localizations look valid. The accuracy gain is not worth the safety loss.
**Conclusion:** the whistle-clear localization (b74f0a0) is the precise sweet spot -- conservative
(localizes few games, but correctly -> precise trust), which is what a safe auto-trim needs. Reliably
LOCALIZING the game block on an untrimmed combined video is the hard open problem; player-count-based
anchors (onset, full-field) improve accuracy but over-localize. **Honest bottom line: combined KO is
accurate for ~half the whistle-capable games and SAFE (wrong KO -> NTFY) with zero trimmed regression,
but NOT at the trimmed 53/63 bar.** Next idea if resumed: a per-game CONFIDENCE score for the block
localization (only trust high-confidence blocks) rather than a binary localized flag; or anchor on the
HALFTIME multi-whistle (loud, mid-game) where present and derive KO from the equal-halves structure.

---

## EXP-PHASE-12: untrimmed (combined-video) KO fails — diagnosis (2026-06-18)

**Why:** productionizing phase detection to (maybe) replace the NTFY game-start question needs the
detector to run on the **untrimmed combined video** (warm-up -> game -> post-game), not the trimmed
game-only upload it was tuned on. Validation via `detect_phases` on combined videos (real polygon)
vs human GT: 05.10 KO -2s / 05.07 -1s (clean), but 03.21 **KO +527s with ok=True**, 05.09/05.27/05.28
hundreds of s off. So it does NOT reliably find the game start untrimmed.
**Method:** cached combined-video signals (`G:\ballresearch\phase_cache_comb\<gid>.json`) + dumped
`fuse_phases(debug=True)` internals for 03.21 (confident-wrong late), 05.27 (early, ok=False), 05.10
(clean) — so fix iteration is now instant.
**Three mechanisms:**
1. **No-whistle combined video (03.21):** `n_blasts=0` (the combined.mp4 audio lacks the whistle even
   though the trimmed upload has it) + very low counts (`med_play=4`, so the 0.6x full-field gate is
   meaningless). KO falls to the symmetric prior; HT is also misplaced; the result is internally
   symmetric (h1≈h2≈31.6) so the **sanity gate passes (ok=True)** -> a confidently-wrong shifted fit.
   This is the dangerous case (would trim 9 min into the game).
2. **Warm-up / mid-half artifacts (05.27):** first whistle 4:50 is warm-up, first multi 25:37 is a
   first-half foul; the "first whistle / first multi" heuristics grab them instead of the real HT
   (49:28), shifting everything early. Sanity gate caught it (ok=False -> NTFY). Safe but wrong.
3. **Clean structure works (05.10):** one unambiguous HT dip (field empty 51:00-57:00) + KO whistle
   10:04 -> all four within 3s. Proof the fusion logic is fine WHEN the game block is located.
**Root cause:** the fusion assumes the game fills the video (true trimmed, false untrimmed) via
"first X" heuristics; it never LOCATES the game block. The robust anchor is the **one halftime dip
with sustained play on BOTH sides** (warm-up has no such dip; post-game empties but never refills).
**Fix plan (next):** (a) locate the game block = longest sustained-activity region bracketing the one
central full-both-sides HT dip; run the (validated) fusion anchored to that block, ignoring warm-up
/post-game tails. (b) anchor KO/HT to whistles/multis WITHIN the block, not the first in the video.
(c) SAFETY: a KO not whistle/kick-anchored (symmetric-only) or a no-whistle combined video is NOT
trustworthy for trimming -> force NTFY fallback; and reject a KO far from the block's activity onset
(kills 03.21's ok=True). (d) **Two-front validation per change: must not regress trimmed 53/63** while
improving combined-video KO. Approach cleanly as a `locate_game_block` pre-step so the validated
`fuse_phases` core stays intact.

---

## EXP-PHASE-11: wind whistle FPs — no global gate possible; trailing-gust END guard (2026-06-30)

**Goal (Mark): handle wind globally, not END-only — "wind is usually all game."** Correct: the global
loudness gate (below) fixed not just 06.06-S END but also West Seneca HT (+163->-2) and 05.30 HT
(+18->0), both wind FPs at other boundaries. Wind FPs are an all-game phenomenon.
**Infrastructure:** `whistle_blasts` now also returns a per-blast peak-loudness ratio (max frame
loudness / p75); cached as `blast_loud` and populated for all GT games via a new `--recompute-whistle`
(re-runs only the audio whistle pass, keeps the slow cached player-curve + ball signals).
**Global gate -- FAILED.** Swept a global "drop blasts < Nx p75" gate: at 12x, reolink within-10s
**52 -> 44** -- it fixed 3 (06.06 END, West Seneca HT, 05.30 HT) but BROKE 7 (05.07 HT +449, 05.27
KO-275/END-747, 05.31, 06.01, 06.07, 06.10) by dropping their quieter REAL whistles. Tested
pitch-stability (loudness-independent) as the alternative axis -- ALSO fails: in poor-audio games the
real whistle is itself faint AND pitch-smeared (05.07 HT 6.8x / 394Hz spread; West Seneca END 5.5x /
289Hz; vs 06.06 clean whistles 17-25x / 11-31Hz). A wind-masked / distant-ref whistle is
indistinguishable from a wind gust by loudness OR pitch -- the separating information is not in the
audio, so ANY global gate necessarily over-prunes those games.
**Fix that works -- trailing-gust END guard.** Wind resonating at the ref pitch fires a FAINT "multi"
in the minute AFTER the real full-time whistle (06.06-S: real 80:14 ~30x, gust multis 80:51/81:03
~8-11x; the "last late multi" rule grabbed 81:03 -> +48s). Override the last late multi ONLY when it
is faint (< LOUD_GATE x p75) AND a loud multi sits within 120s before it -- that loud multi is
full-time, the faint trailer is wind. A loud multi is NOT preferred over a quiet final whistle in
general (that regressed an END to +746s by picking a loud mid-half foul), so quiet-final-whistle games
are untouched.
**Result (reolink, vs human GT):** 06.06-S END +48 -> **-1s**; reolink END **11 -> 12/12** (every
scoreable END within 3.1s), within-10s **52 -> 53/63 (84%)**, median 1.1s, KO/HT/2H unchanged, zero
regressions. LOUD_GATE default 12x (env `PHASE_LOUD_GATE`).
**Open:** HT wind FPs (West Seneca +163, 05.30 +18) are a different mechanism (not "trailing" a louder
whistle) and a loudness gate there would drop 05.07's faint 6.8x real HT -- deferred; needs a
non-loudness signal (e.g. corroborate HT against the player dip, which it already partly does).

---

## EXP-PHASE-10: remaining two full-file misses are within-tolerance edge cases (2026-06-30)

After EXP-PHASE-07/08/09 the only full-file (non-truncated) reolink misses left are both small and
both within Mark's 3-min bound; chased both, neither warrants a risky change now.

**06.06-S END +48s (whistle false positives).** GT END 80:15 is a real, loud, pitch-stable whistle
(verified by re-decoding the audio: f0 locked at 3575-3618 Hz, loudness up to ~30-37x the 75th-pct,
tonality 0.78-0.84). Mark confirmed by ear there is NO whistle at the two later detected "multis"
(80:46, 81:03). Re-decode shows those are rising/falling-pitch CROWD/VOICE sounds (80:46 glides
2842->3230 Hz, 80:55 sweeps up then down) at only ~4-12x p75 -- the STFT's +/-300 Hz pitch band
catches part of the glide, so `whistle_blasts` fires a false multi, and the END "last late multi"
rule latches onto post-game crowd noise. **Clean discriminators: pitch STABILITY (a ref whistle
holds one pitch; a cheer glides) and LOUDNESS (real is ~3-8x louder).** Not fixed: it needs a
pitch-stability/loudness filter inside `whistle_blasts`, which changes global blast detection and
requires re-decoding every game's audio + re-verifying the 52/63 -- real regression risk for a miss
already inside tolerance. Logged as the next whistle-precision improvement.

*Tried (Mark's suggestion): wind-noise reduction as a pre-filter (PR #77 `experiment/wind-noise-
reduction`).* Re-decoded 06.06-S at 16 kHz and ran the whistle STFT on the original vs `afftdn=nf=-25`,
`hp120+afftdn`, `afftdn=nr=25:nf=-30:tn=1` (tracked), and `hp120+afftdn_tracked`. **Negative result:**
every afftdn variant keeps the real 80:15 whistle BUT leaves the 80:51/80:55/81:03 gust FPs intact
(identical end-window blasts), and the tracked variant ADDS blasts (23->31 multis). afftdn removes a
broadband noise FLOOR; these FPs are a TONAL transient (a gust resonating through the mic at ~3.4 kHz),
which spectral denoise is designed to preserve -- consistent with WIND_NOISE.md (afftdn shaves only
~0.7-4.6 dB off the gust; the `noisereduce` hybrid, not on the box, is "modest" too). Conclusion: wind
denoise is the wrong tool for tonal-gust whistle FPs; the discriminator must be pitch-stability +
loudness inside `whistle_blasts`, not audio pre-cleaning.

*Follow-up experiment (06.06-S only, per Mark): a per-blast LOUDNESS gate.* Measured per detected
blast its peak loudness (xp75 frame loudness) and pitch spread. The real END whistle (80:14/80:15)
is 16-21x p75; the three gust FPs (80:51/80:55/81:03) are only 5.5-9.7x. A peak-loudness gate of
**>=10-14x p75** (comfortable margin) kills all three FPs and resolves END to 80:14 (= GT 80:15, +48s
-> ~+1s) while KEEPING every real boundary (KO 17.6/14.3x, HT 20.9/24.8x, 2H 17.4x). Loudness alone
sufficed -- pitch-stability not even needed. A referee whistle is genuinely loud + pitch-locked; the
gust whistle-through-the-mic is quieter + sweeps. **Caveat before rollout:** a global loudness gate
could drop a quieter wind-masked real whistle in another game, so a full rollout needs --recompute on
all games + full scorecard re-verify (at native 44.1kHz, re-calibrating the multiple). On 06.06-S the
fix is clean and unambiguous.

**06.10 KO +24s (upload trimmed exactly to the kickoff).** Mark confirmed the YouTube/trimmed upload
starts right at the kick (field full of players from frame 0; GT KO = 0:00 trimmed). There is no
pre-kick signature (no static-center-ball restart, no kickoff whistle in-frame) so the detector
latches onto the first in-play foul whistle at 0:24. A guard (`ko_sym<=15` + field-full-at-frame-0
-> KO=0:00) both missed 06.10 (its ko_sym is ~18s) and regressed another game's KO (13->12/15), so
it was reverted. Left as a within-tolerance limitation; not truncation (the kickoff IS captured, at
frame 0) so it is not flagged.

**State:** reolink within-10s **52/63 (83%)**, median **1.1s**; KO 13/15, HT 14/18, 2H 14/18, END
11/12. All large full-file misses fixed (EXP-PHASE-07/08/09). The remaining HT/2H reolink misses are
all in truncated games (06.07 BU15/Lakefront, West Seneca, 03.21) or dahua (no whistle).

---

## EXP-PHASE-09: 2H anchors to the FULL-field refill whistle (closes 05.28) (2026-06-30)

**Hypothesis (verified on cached signals):** 05.28 2H -92s. The 2H whistle picker took the first
whistle after the HT dip offset on2, which is a stray warm-up whistle blown while players are still
trickling back (48:06, only 5 in-field). The REAL 2H whistle is a detected blast at 49:38 (= human
GT) where the field is FULL (11 in-field = med_play); the ball model missed the 2H restart, and the
only nearby restart is a no-whistle one 86s later (51:04, a mid-half re-acquire).
**Method:** (1) `w2_full` = first whistle after on2 where the field is full (`pcount_at >= 0.6x
med_play`); use it as the refill whistle, falling back to the first whistle after on2 when none is
full. (2) when the refill whistle is full-field-corroborated, narrow the "trust a later no-whistle
ball restart over the whistle" window from 90s to **60s** -- the kickoff ball moves within ~a minute,
so a restart 86s later (05.28 51:04) is mid-half (keep the whistle), but a restart ~25s after a
pre-kickoff whistle (06.10 50:48 after 50:23) is still the kickoff (keep the restart). Isolated to
the 2H whistle/override; KO/HT/END untouched.
**Result (reolink, vs human GT):** 05.28 2H -92->**+0s**, 06.10 2H held at **-3s** (the gap-based
60s window distinguishes 06.10's 25s restart from 05.28's 86s). Reolink within-10s 51->**52/63
(81->83%)**: 2H 13->14/18, KO/HT/END unchanged, median 1.1s. No regressions.
**Conclusion:** the 2H kickoff whistle is the first whistle once BOTH teams are back in formation,
not the first whistle while players trickle on; and "is the nearby no-whistle restart the kickoff?"
is a function of its gap to that whistle (~within a minute). Remaining full-file reolink misses:
06.06-S END +48, 06.10 KO +24, and one large KO outlier (max 335s, a truncated game).

---

## EXP-PHASE-08: 2H prefers the whistled kickoff over a preceding warm-up restart (2026-06-30)

**Hypothesis (walking 05.27 with the worklist):** 05.27 2H missed by -60s -- the detector picked a
no-whistle full restart at 54:04, but the real 2H kickoff (human GT) is 60s later at 55:04, a
full+center restart with a tightly-coupled whistle (ball 55:03, whistle 55:04). The 2H picker took
the FIRST kickoff()-passing restart in the break window, so the warm-up restart beat the whistled
kickoff right after it. The KO path already handles this (nxt_ko: a no-whistle restart immediately
followed by a whistled kickoff -> trust the whistled one); the 2H path lacked it.
**Method:** before the 2H decision, if the first break-window kickoff is no-whistle, look <=75s ahead
for a whistled full kickoff and prefer it. Isolated to the 2H selection; KO/HT/END untouched.
**Result (reolink, vs human GT):** 05.27 2H -60->**+0s**. Reolink within-10s 50->**51/63 (79->81%)**:
2H 12->13/18, KO/HT/END unchanged, median 1.3->1.1s. No regressions.
**Conclusion:** the warm-up-restart-then-whistled-kickoff pattern needed the same nxt_ko treatment in
the 2H path as in KO. Does NOT help 05.28 (real 2H 49:38 has NO detected ball restart and a stray
whistle 92s before it -- the EXP-PHASE-01 ball-in-play gap, still open).

---

## EXP-PHASE-07: 06.08 KO/END — under-counted opening kickoff + collapsed final whistle (2026-06-30)

**Hypothesis (from walking 06.08 with Mark):** 06.08 (full, non-truncated) missed both KO (+163s)
and END (+315s) while HT/2H were already +0. Mark confirmed from YouTube: the real kickoff is a
center static-ball restart (1:57) + whistle (1:59), and the final whistle at 93:57 is a clear
multi ("twit..twit.....tweeeeeeeeet") with players staying on the field afterward.
**Root cause (verified on cached signals, instant re-fuse):** (1) **KO** — the 1:59 kickoff was a
CENTER restart with a tightly-coupled whistle (1.8s) but only **5** in-field detections, under the
0.6x-median full-field gate, so it was dropped from `prek` and KO jumped to a 4:42 warm-up restart.
(2) **END** — the final multi-blow collapsed into a **single** cached blast (5639.0s = 93:59; the
whole game had only one detected "multi", at 66:22, where two blasts happened to land 0.4s apart),
and because players stay on the field after full-time the player-curve last-play `off2` sat at
end-of-file (99:12). END only anchored to multis -> fell through to `off2` = +315s.
**Method:** (1) include in `prek` a center restart with a whistle <=3s AND a MODERATE field
(>=0.4x median crowd) — accepts the under-counted real kickoff but still rejects an early warm-up
whistle over a near-empty field (05.31 Spencerport: a coincidental tight whistle at 0:30 over just
2 players is NOT the kickoff; real KO is the full restart at 1:45). (2) END: when no late multi
registers, anchor to the LAST whistle blast in the valid 2H window (refs don't whistle after
full-time, so the last blast IS the collapsed final whistle). Both changes isolated to the KO/END
branches; HT/2H/sanity-gate untouched.
**Result (reolink, vs human GT):** 06.08 KO +163->**-1s**, END +315->**+1s** (HT/2H stayed +0; all
four now within 1s). 05.31 Spencerport KO restored (warm-up regression caught + gated: 0:30 ->
**2:53-8s**). Reolink within-10s **48->50/63 (76->79%)**: KO 12->13/15, END 10->11/12, HT/2H
unchanged, median 1.3s. Zero protected-boundary regressions.
**Conclusion:** the full-field gate must flex for the opening kickoff (corroborated by a tight
whistle), and END must fall back from "multi" to "last whistle of the game" when the final
multi-blow merges into one blast. Remaining full-file reolink misses: 06.10 KO +24, the youth
warm-up-on-field 2H gap (05.28, EXP-PHASE-01), and one large KO outlier (max 335s).

---

## EXP-PHASE-06: anchor HT to the dip-preceding whistle + whistle-only 2H kickoff (2026-06-30)

**Hypothesis (Mark):** the HT-selection family (05.27/05.28) and 06.01 2H miss even though the
spot-on whistle is already a detected blast — HT leans on the player-dip (which lags the whistle by
~2min as youth players walk off slowly) and 2H requires a center ball-restart (sometimes missed by
the ball model). Both ignore the whistle. Halftime is usually a multi-blow but its spread varies
(~10s spread, or a tight tweet-tweet that the <0.4s merge collapses to one), so the 5s multi
clustering registers neither.
**Method (fusion-only, cached signals -> instant re-fuse, no re-decode):** (1) recompute wide
multis from the cached `blasts` with an 11s gap (kept the 5s `multis` for htc/END). (2) when no
central 5s-multi-with-following-dip registers, anchor HT to the whistle PRECEDING the halftime dip:
take the dip-cluster onset (merge runs split by a brief mid-break refill, <=60s gap), look back 180s
(not the old 60s snap to the lagging dip) for a wide multi, else the nearest single blast. (3) 2H =
the first whistle once the field has refilled (HT dip offset `on2`); a no-whistle ball restart in the
break window only outranks it if it is <=90s after that whistle (else it is a mid-half re-acquire,
not the kickoff). Validated on the box (`--predict --gt-only` + `phase_eval --human-only`).
**Result (reolink, vs human GT):** 05.27 HT +139->**-1s**, 05.28 HT +194->**-2s**, 06.01 2H
+379->**0s** (bonus 06.08 2H -191->**0s**). Non-truncated reolink HT within-10s **9/11 -> 11/11**;
reolink within-10s 44/63 -> **48/63 (70->76%)**, median 1.6->1.3s (HT 12->14, 2H 10->12, END max
1655->314s). No protected (non-truncated reolink) boundary regressed; KO/END/sanity-gate untouched.
**Conclusion:** anchoring HT to the dip-preceding whistle and accepting a whistle-only 2H kickoff
fixes the HT-selection family + 06.01 without disturbing the KO-signature work. Cost: heat 05.28 2H
+85->-92s (non-protected; both wrong either way — a youth warm-up-on-field game with a stray whistle
after the short dip, real 2H 3min later). Remaining: 05.28 2H and the youth warm-up-on-field 2H/END
gap (EXP-PHASE-01) still need ball-in-play, and dahua KO/2H still lack a whistle.

---

## EXP-PHASE-05: signature-driven kickoff (KO/2H) + interactive GT review (2026-06-30)

**Hypothesis (Mark):** apply the kickoff signature throughout the video — whistle + static ball at
centre + (most) players on the field, then motion — to fix KO/2H, which were grabbing wrong restarts.
**Method:** interactive review (Mark verified each off-boundary on YouTube against the trimmed-raw
upload = the YouTube video, so YT time = trimmed-file time directly). Corrected GT where wrong, then
two detector passes (commits 40e7720, c6c378a): KO/2H = a CENTER ball-restart corroborated by a
kickoff whistle (tight to the ball ≤3s, OR part of the 2H "ready" multi-blast, OR no-whistle for
wind-masked games) AND a near-full field (relative threshold ~0.6×median in-play count, since YOLO
under-counts at distance so absolute counts can't separate one-team from both-team restarts). KO =
first pre-HT kick, 2H = first kick in the break window. Eval scores truncated games per-boundary.
**Result (reolink within-10s):** KO 6→**12/15**, 2H 5→**10/18**, HT 12/18, END 10/12, median **1.6s**.
Exact fixes: West Seneca KO +384→0, 05.27 KO +114→0, 05.30 2H -80→-1, 05.31 2H -50→-1, 06.06-S KO
-31→0, 05.28 KO -13→-1. GT errors caught: 06.06 KO (truncated), 06.10 HT (42:23→44:25, detector was
right), West Seneca END (truncated).
**Conclusion:** the kickoff signature works; the discriminating feature is a whistle TIGHT to the
ball (positioning whistles fire ~50-80s early), not the player count (too noisy at distance). Cost:
the 2H discriminator regressed 06.01 2H (+379) and the long/odd 06.08 (rejected) — to clean up next,
along with the HT-selection family (05.27/05.28/West Seneca grab the wrong halftime multi).

---

## EXP-PHASE-04: full-coverage phase eval — score ALL GT games, not reolink-only (2026-06-30)

**Hypothesis:** the prior "48% within-10s" was measured on ~13 reolink-heavy games (the detector was
reolink-only). The honest number across the full human-GT set (38 scoreable games, 25 dahua + 13 reolink)
will be lower, and will localize where the detector actually fails.
**Method:** dropped the reolink-only filter; made the dahua paths fire — `find_fullframe_video` (dahua
`combined_video` is often missing/odd), AUTO-detected frame + ball orientation (vote in-field persons/
detections both ways; `video_rotation` is inconsistent across the 2024 archive — raw files tagged rot=0),
`thread_type=AUTO` decode, no-audio crash guard, and `segment()` placeholder + central-multi HT for youth
games whose field never empties. Recomputed the per-game signal cache for all 25 dahua games on the box
(CPU, ~10 min/game; 4-core box, single worker — 2 parallel workers oversubscribe and are slower). Added a
video<->GT misalignment guard: exclude games where |voff+vdur - gt_dur| > 120 s (incomplete or multi-game
videos can't map to GT). Vision-verified orientation + that predictions land on real events.
**Result (vs human GT, 33 aligned games; 5 dahua excluded as data issues):**
- combined within-10s **33%** (43/132), median 49 s.
- **reolink 60%** (31/52), median **3 s** — UP from the old reolink "48%" (no-play robustness +
  symmetric HT/2H pair selection fixed 05.07/05.30/06.06). Near-perfect: Upper_90, 06.04, 05.07, 05.30.
- **dahua 15%** (12/80), median 128 s — HT/END decent (player-curve dip + order: 06.15 HT -1 s, 09.21
  HT -9 s, 07.02 2H -11 s), KO/2H poor (no usable whistle at 8-16 kHz; KO/2H lean on ball
  restarts — read from the app's camera framing as a ball-position proxy or, for some games, from
  reference-model detections — whose center-circle cluster is often mis-detected = a goal-area restart).
- 5 misaligned-video games excluded (flash 06.01 -20 min incomplete `-raw`, 10.04, 10.13 +76 min
  multi-game `combined.mp4`, heat 05.19, 05.28).
**Conclusion:** coverage solved; reolink phase detection is genuinely good (60%, median 3 s) and the
whistle is the load-bearing signal. Dahua is the open problem: with no whistle, KO/2H need a better
center-restart selection or a player-curve 2H (field-refill after the HT dip) rather than the noisy
ball-restart signal. The honest full-set number is 33%, not 48% — the 48% was a reolink-subset artifact.

## EXP-PHASE-03: multi-signal phase detector (player-curve + whistle), half-length AGNOSTIC (2026-06-28)

**Hypothesis (Mark):** the fixed-40-min assumption (EXP-PHASE-02) doesn't generalize — younger ages play 30-min
halves, tournaments are shorter, flash halves vary. Instead combine signals that don't assume a half length:
the WHISTLE (multi-blast = halftime/end) AND a PLAYER detector inside the field mask (the ~20 field players are
OFF the field during the halftime break). Add ball-at-center for kickoffs.
**Method (`G:\ballresearch\phase_detect.py`):** backbone = **player-on-field count curve**. Sample ~1 frame / 10s,
run `yolo26n.onnx` (COCO, person class, 1280px) and count persons whose foot-point is inside the field polygon.
Curve goes low -> high(1H) -> **low(halftime, field empties)** -> high(2H) -> low, with NO half-length assumption.
Segment: halftime = the longest SUSTAINED low-player run in the middle 20-80% of the game; 1H = first-play->halftime,
2H = halftime->last-play. **Whistle refinement** (when 44.1kHz trimmed audio exists): HT = multi-blast at the dip,
2H = first whistle once the field refills, END = largest late multi-blast with KO>=0 (the KO>=0 cap excludes
post-game whistles), KO = HT-(END-2H) [measured half] snapped to a kickoff whistle if one is right there. Curve +
whistle cached per game (`phase_cache/<gid>.json`) so the expensive pass runs once; idempotent. Sanity gate rejects
implausible fits (KO<0, break not 2.5-18min, half not 15-50min, |h1-h2|>3min) — never writes garbage. Writes
game_state source=`phase_video_whistle` + `_phase_meta`.
**Gotchas found + fixed:** (1) trimmed uploads are **1920x1080 anamorphically squeezed** from the 7680x2160 source
-> scale the field polygon by (0.25, 0.5), NOT uniform. (2) full-frame yolo@1280 over a 7680-wide panorama misses
small field players (catches only big sideline people); the 1920-wide trimmed file needs no tiling. (3) symmetry-only
half selection is fragile (EXP-PHASE-02's lesson); the player halftime-dip removes the half-length guess entirely.
(4) post-game whistles fooled END until the KO>=0 cap. (5) detached `python > log` is block-buffered -> use `-u`.
**Result — 6/04 Irondequoit (frame GT KO=2:37 HT=42:37 2H=50:16 END=90:09):** KO 2:41 (+4s), HT 42:34 (-3s),
2H 50:16 (0s), END 90:09 (0s); h1=h2=39.9. **All four within ~4s — never assuming 40min.** Batch over all 24
reolink: **2 new clean auto-phased games** beyond EXP-PHASE-02's 6 — heat 5/28 Fairport (40-min: KO 4:09/HT 44:17/
2H 48:06/END 88:13) and heat 6/06 Lakefront_Sullivan (**36-min** halves: KO 4:25/HT 41:05/2H 44:51/END 81:03) —
both vision-verified (kickoff = teams in formation, mid-halftime = empty field). The 36-min game proves the
half-agnostic claim. Sanity gate correctly REJECTED 3 fits whose "halftime" was a 1.3-1.8min stoppage (5/30 Fairport,
5/31 West_Seneca_14.40, 6/07 Lakefront_home) and flagged 6/08 Hilton_Flaitz (American-football-marked field, sparse
kickoff, 45-min/99-min — same game removed in EXP-PHASE-02). 3 games had no detectable halftime dip
(no-play-plateau: 5/30 Western_NY_Flash, 6/06 Fairport, 6/07 BU15).
**File-location fix (2026-06-28):** the detector first globbed `D:\soccer-cam-storage` and reported 6 "missing file"
games — WRONG. The canonical source is the **F: archive folder** (`F:\Heat_2012s\<date>...`, `F:\Flash_2013s\...`,
where game.json lives): named-subdir trimmed upload + `-raw` sibling + combined.mp4 + match_info.ini. Fixed
`files_offsets` to read the F: archive folder. After the fix: flash 3/21 processes (indoor-dome game, no whistle ->
player-curve-only, asymmetric -> rejected, manual). The rest were NOT real missing files: heat 5/07-16:12, flash
5/10-11:19, 5/30 Spencerport-19:43, 5/31 WSeneca-12:40 are **aborted false-starts** (combined.mp4 is 32-87s; each has
a real-game sibling or no game); heat 7/22 is a 2025 raw-segments-only recording (no trimmed/combined). So no real
2026 game is missing its file on F:.
**Conclusion:** the multi-signal detector clears the 10s bar without any half-length assumption, generalizes to
shorter-half games, and works on 16kHz games via the player curve alone (whistle-cut audio no longer fatal). It is
the general phase detector; EXP-PHASE-02's whistle+40min stays valid for the 6 heat-40 games already anchored.
**Failure mode found — HALFTIME WARM-UP ON FIELD (2026-06-28):** cross-checked the detector (--force, no write)
against the 3 manually-set `play_windows` games. The manuals confirm Mark's variable-half point: flash 5/09 ~34min,
flash 5/10 ~38min, heat 5/31 Spencerport ~30min halves (a fixed-40 detector misses all 3). The detector gets HT
(halftime START) RIGHT on all 3 (flash 5/10 42:09 vs PW 42.2min; Spencerport 31:50 vs 31.9min) but UNDER-estimates
2H and END because these teams **warm up on the field during halftime** -> the player-count dip is short (just the
initial clear-off), the "field refills" signal fires on the warm-up, so the 2nd half comes out too short. The sanity
gate REJECTED 2 of 3 (break <2.5min) but flash 5/10 slipped through as a symmetric-but-wrong "OK" (32min half vs real
38; END 12min early). **Lesson: the numeric gate is necessary but NOT sufficient — vision-verification (kickoff
formation + empty-halftime frame) is the real gate; only write what's been eyeballed.** The 2 written games (5/28,
6/06 Sullivan) were vision-verified; the 3 play_windows manuals are kept (better than the warm-up-shortened auto fit).
**Fix (needs ball signal):** distinguish halftime warm-up from real 2nd-half play via ball-in-play (ball moving /
ball-at-center kickoff), which separates scattered warm-up from coordinated play — pending the marathon's ball
detections reaching 2026 games. Until then, warm-up-on-field games stay manual.
**Next:** combined.mp4 fallback for the no-trimmed-file games (player curve works on 16kHz video; warmup at file
start needs handling); ball-at-center kickoff to fix the warm-up 2H/END + rescue the no-dip / rejected games
(post-marathon-on-2026); locate recordings for the 2 no-rec-dir games. Player counts could also be cached as a
per-game signal for the active-play training filter.

---

## EXP-PHASE-02: whistle template + 40-min-structure phase detector — <1s on all boundaries (2026-06-28)

**Hypothesis (Mark):** the referee whistle marks halftime/end; combined with the fixed half length (40 min for
Guzzetta/heat 2026) the whole phase structure can be pinned to ~seconds — far better than the detection-density model
(EXP-PHASE-01, ~4 min) or generic FFT-band whistle detection (EXP-012, ~2 min, "too noisy").
**Method (`G:\ballresearch\whistle_phases2.py`):** (1) STFT the game audio; per frame find the dominant 2-5.5kHz peak +
its tonality (band-energy / 1-8kHz). (2) The generic FFT band fails (crowd/wind), and matching the *exact* kickoff
spectrum fails (pea-whistle warble) — so detect by **pitch**: the ref uses ONE whistle pitch all game. (3) **Self-
calibrate the pitch via the 40-min lock:** try each candidate pitch; keep the one whose whistles form a 'halftime' with a
whistle ~40min BEFORE (kickoff) and a 2nd-half kickoff 4-13min after whose +40min lands on a whistle (end). Derive
kickoff = HT-40, end = 2H+40, snap to whistles.
**Result — 6/04 Irondequoit (Guzzetta), vs Mark's frame-precise GT:** winning pitch ~4250Hz (fit 3/3, 34 whistles).
kickoff 2:37.8 (GT 2:37), halftime 42:37.8 (GT 42:37, 1st half=40.00m), 2nd kickoff 50:16.2 (GT 50:16), end 90:09.2
(GT 1:30:09). **All four boundaries within ~1 second.** The kickoff whistle alone is weak (lower tonality under kickoff
crowd noise), but it's recovered by the HT-40 derivation + corroboration, so no separate kickoff detector is needed when
the structure locks.
**Conclusion:** whistle-pitch + 40-min self-calibrating structure-fit clears the 10s bar (~1s here). This is THE phase
detector for the 40-min-half games. Generalize/batch across Guzzetta 2026; for games where the kickoff/2H whistle is
missing, sharpen the derived restart with the ball-at-center cue in the tight post-derivation window (Mark's hint).
Supersedes EXP-PHASE-01 (density model) and the play_windows seeds for these games.
**Audio-rate scoping (important):** the whistle (~4350Hz) needs Nyquist > 4.4kHz. **2024-25 Dahua games have 8000Hz
audio (Nyquist 4kHz) -> the whistle band is CUT OFF**, so the whistle detector CANNOT work on them (this is exactly why
EXP-012 found whistles unreliable — it was run on 8kHz Dahua). **2026 Reolink: trimmed/upload audio 44.1kHz, combined.mp4
16kHz (Nyquist 8kHz) — whistle intact.** So: whistle+40min detector applies to **2026+ Reolink games**; the 2024-25
Dahua games keep their human game_state (they have it) or need the density/ball method.
**Batch input correction (2026-06-28):** combined.mp4 (16kHz) is UNRELIABLE for the batch — it cuts the whistle's upper
harmonics and (with pre/post-game crowd/PA audio) lets spurious low tones win the pitch search (6/04 picked a bogus
2050Hz with a negative kickoff). Inconsistent (6/15 happened to match its play_windows GT; others failed). **Use the
TRIMMED upload file (44.1kHz, game-only)** — reproduces 6/04 exactly (4250Hz; 2:37/42:37/50:16/90:09, all ~1s). Map
trimmed-time -> (seg,f) via `match_info.ini start_time_offset` (varies per game: 6/04=6:00, 6/15=1:00). Batch tool:
`G:\ballresearch\whistle_batch2.py` (writes game_state source=whistle_40min + `_whistle_meta`{trimmed_times,offset,pitch,
score} for traceability; writes only clean 40-min fits, logs the rest).
**Batch outcome (heat-2026, 19 games):** **7 written** with whistle-anchored game_state — 6/04 (4250, GT-validated),
5/07_18.28 (3750), 5/27 (3750), 6/01 (3850), 6/08 (3450), 6/10 (3950), 6/15 (3550, via raw-file fallback). Two refinements
proved out: (1) **pitch constraint to 3-4.8kHz** — 6/08 had a spurious 2250Hz lock; constrained, it found the real 3450Hz
whistle; 5/28's 2050Hz had no in-range whistle -> honest no-fit. (2) **raw.mp4 fallback** (44.1k/16k full recording,
offset 0) rescued 6/15 (its trimmed upload was a corrupt 52MB stub). **9 no-fit + 3 no-trimmed-file** — no-fits failed at
BOTH trimmed(44.1k) and raw(16k) in 3-4.8kHz, so it's poor ref-mic audio or non-40-min sub-games, NOT a pitch issue.
Those need the marathon's detections (ball-at-center kickoff fallback, once it reaches 2026 games) or manual phase-editor
entry. Net: whistle detector delivers sub-second phases for the games with a clean ref-whistle; ~37% of heat-2026 here.
**Auto-half-length is UNRELIABLE (don't pursue):** tried sweeping the half length (25-45min) for non-40-min leagues
(flash ~34-38min). On 6/04 it picked **half=27min** (perfectly symmetric spurious whistle pair, sym=0) over the correct
40min (sym=6s) — symmetry-only scoring rewards any coincidental symmetric pair. The half length must be a KNOWN league
constant (heat/Guzzetta 2026 = 40min, confirmed). flash halves vary per game (34-38) so even a fixed flash-half won't fit
cleanly -> flash-2026 phases need ball-at-center kickoff (post-marathon) or manual phase-editor. Whistle+fixed-40 is the
solution for the heat/Guzzetta 2026 games only.
**Vision-verification pass (2026-06-28):** decoded the frame at each detected kickoff for the 6 non-GT anchored games.
**5 confirmed game-in-progress** at kickoff (5/07_18.28, 5/27, 6/01, 6/10, 6/15) + 6/04 (frame-precise GT) = **6 verified
whistle-anchored games**. **6/08 REMOVED** — its detected kickoff (0:19, score-2, 21-min offset) was an empty
football-marked field; reverted to needs-manual. Lesson: low fit score + odd offset = "don't trust"; require score 3 +
non-empty kickoff frame.

---

## EXP-PHASE-01: train a game-phase detector on human phases (detection features) — ~4m MAE, marginal (2026-06-27)

**Hypothesis:** Mark's 27 human `game_state` sets (now in `game.json`, aligned (seg,f) space) can supervise a phase
detector (no upload offset / fps drift, unlike play_windows). Features were derived from a reference model's
outputs; the targets were the human phase annotations.
**Method:** a small phase model over those features, evaluated leave-one-game-out on the 19 games with human
phases. (Whistle dropped — corrupt-audio decode + EXP-012 already showed
it's noisy.)
**Result (LOO MAE, minutes):** kickoff 5.2 · HT-start 4.8 · 2H-start 5.2 · **game-end 2.3** · overall **4.4** (4.1 with
per-boundary calibration). game-end within-2m 12/19; kickoff/HT/2H ~5/19. Stable across feature/DP/calibration variants.
**Conclusion:** Confirms EXP-012 — detection signal is **not sharp** at warmup→1st-half and the halftime edges (ball
activity looks similar across them); **game-end is reliable** (activity stops). A trained density model alone plateaus
~4m. EXP-012's better 2.1m needed whistle + asymmetric density + crowd-energy + calibration, and still only 10/29 games
within 2m on all boundaries. **Practical use:** model is a recording-time SEED for the phase editor (better than the
offset play_windows seeds; game-end trustworthy), NOT accurate enough to auto-fill phases unverified. Phase editor
(`/static/phase-edit.html`) remains the reliable path.
**Follow-up (10s-precision attempt):** to hit a 10-second bar, tested a coarse-to-fine **kickoff fine-localizer** —
"ball at field-center, still, then burst of motion", on features derived from a reference model's outputs, in an
ORACLE +/-5min window around the human kickoff (`G:\ballresearch\kickoff_localize.py`). **FAILED: 172s MAE, 1/19
within 10s.** Those detections are too noisy to catch the placed-then-struck ball, and center-restarts (every goal kickoff) are ambiguous even in the
window. **Conclusion: 10s automated precision is NOT reachable from the ball-detection signal.** The only plausible
automated path is a trained **visual** kickoff/whistle model (big build, GPU, uncertain it reaches 10s — EXP-012 already
put sub-1m as hard). For true 10s precision, **human scrubbing in the phase editor is the reliable answer**
(frame-precise); auto-detection can only pre-seed game-end (~2m).
**Follow-up 2 (multi-blast-whistle hypothesis, 6 games):** tested "multi-blast = halftime/end" + temporal window
(`G:\ballresearch\whistle_test.py`, FFT whistle clusters w/ blast counts vs human HT/end). **Hypothesis NOT confirmed:**
the nearest **3+ multi-blast** cluster is **18-21 min** from the true HT/end (median 1125s/1295s) — i.e. 3+ clusters are
NOISE bursts in the 2-4.5kHz band (crowd/coaches/wind), they do NOT mark periods. BUT the nearest whistle cluster of
**any** count IS near the boundary: HT median 33s (4/6 within 60s, most ~23-33s), END median 43s (4/6 within 60s). So
whistle = a **coarse ~30-60s anchor**, not a 10s one, and blast-count doesn't discriminate (matches EXP-012's noise
finding). **Caveat:** the ~30s "error" may be partly human-label imprecision (manifest.db phases scrubbed to ~thumbnail
granularity) — if human GT is only ~30s-precise, 10s is unmeasurable against it and the whistle may already be at GT
precision. Untested refinement: isolate the period-end whistle by **duration/loudness** (long ref blast) not blast-count.

---

## EXP-BALL-15: does an anisotropic input squish corrupt Dahua labels from a reference model? — YES, ~16% (2026-06-26)

**Question:** does an aspect-distorting input resize, which squishes Dahua frames (50 of 73 trainable games)
vertically, materially move the top-1 ball detection behind labels from a reference model?

**Method:** 300 real frames from a done Dahua game (`flash__2024.05.10_vs_NY_Rush_away`), the same frames run
with the squished input vs an aspect-preserving input; compared top-1 in source px.

**Result:** on the 271 of 300 frames where both inputs gave a top-1 with conf ≥0.3, top-1 agrees within
15 px on **84%** (median 1.1 px), but on **~16%** of those the top-1 flips to a
**different object** (confident on both sides), plus a −8 px
systematic vertical bias that vanishes at correct geometry.

**Conclusion:** an aspect-distorting resize is a real label-quality hazard for Dahua games. This measurement
is the evidence behind the isotropic-resize rule for this repository's own preprocessing (DECISIONS 2026-06-26).

---

## EXP-BALL-14: far-band loss up-weighting (K4) vs control (K0) — NEGATIVE, far-weight HURTS (2026-06-26)

**Hypothesis:** Up-weighting the far ball's heatmap loss (`--far-weight 4`) makes the detector rank the far
ball as its argmax more often → higher far-recall. (The EXP-BALL-13 recipe, run to completion.)

**Method:** `G:\ballresearch\<run>\recall_train.py` on the GPU box. base=24 HeatmapNet, 58 training games
(N=8 curve games + the 6/15 human-label game, 232 ball labels), 30k steps, **3 seeds × {K4 far-weight=4, K0
control far-weight=0}** = 6 runs. Eval on the clean held-out Spencerport `spc_normal1` (normal/far-third) +
the hard split, meters R10/R15, vs the app viewport 0.748. Results in `recall.jsonl` (2 rows: K4, K0).

**Result (mean ± std over 3 seeds):**
| split | K4 far-weight | K0 control | App viewport |
|---|---|---|---|
| hard R15 | 0.239 ± 0.093 | **0.348 ± 0.018** | 0.11 |
| hard R10 | 0.163 | **0.277** | — |
| normal R15 | 0.039 ± 0.043 | **0.069 ± 0.052** | 0.748 |
| normal R10 | 0.015 | **0.030** | — |
| hard ceil15 | 0.723 | 0.749 | — |

**Conclusion: NEGATIVE — far-weight HURTS.** The K0 control (same data, no far-weight) **beats** K4 on BOTH
splits AND has far lower variance (hard std 0.018 vs 0.093; the K4 seeds swing 0.114–0.339). So far-band loss
up-weighting is harmful, not helpful — it destabilizes training without improving far-recall. The candidate
ceiling is unchanged (~0.72–0.75), confirming (again, per EXP-BALL-08..12) the bottleneck is **selection /
detector-recall**, not the loss shaping. K0's hard 0.348 ≈ the prior curve baseline (~0.39); normal 0.069
remains ~10× below the app viewport's 0.748 → the far/normal gap is NOT closable by a loss tweak.

**Implication / next:** abandon far-band loss weighting. The lever is **data — venue diversity** (more games).
Do NOT re-try loss-weighting variants
(this + D1 augmentation + D4 appearance-discrimination are all negative).

**Data:** `G:\ballresearch\<run>\recall.jsonl`, `recall_fw4.log` (`=== RECALL POINT K4/K0 ===`).

---

## EXP-BALL-13: targeted far-ball RECALL recipe — human labels + far-band loss + multi-seed (2026-06-24)

**Status: STAGED, NOT RUN.** Design + code complete and committed; the GPU launch is deferred until the
N=16 data-scaling curve finishes (Mark's decision: finish N=16 first, THEN run recall — one GPU on this box).
This entry is the design of record; it will be updated with RESULTS after the run. Nothing in this entry has
been executed on the GPU. The curve was confirmed byte-undisturbed at staging (orchestrator PID 3620 +
iter_run PID 21412 alive; `curve.jsonl` 4 rows N=1/2/4/8, N=16 mid-run).

**Why (what the curve proved, and what it did NOT):** the corrected data-scaling curve (EXP-BALL-02) shows
that adding games on the CURRENT recipe does NOT lift recall — held-out HARD R15 bounces
0.386 / 0.22 / 0.356 / 0.331 across N=1/2/4/8 and NORMAL R15 is flat-to-crashed 0.155 / 0.081 / 0.153 / 0.009
(N=8 collapsed on seed variance). The decomposition (EXP-BALL-08..12) localizes the wall precisely: on far
play the ball is in the detector's top-12 candidate set ~0.66–0.81 of the time, but is the per-frame ARGMAX
only ~13.5 % of the time (median 25.6 m off). DECISIONS 2026-06-24 ("stop selection engineering") concluded
the only path to reference-class far is **detector far-RECALL** — make the far ball the strongest peak. The
lever is the RECIPE, not data volume. This experiment changes the recipe along three opt-in axes.

**Hypothesis:** at least one of {fresh human labels on the failure cases, far-band loss up-weighting, reading
signal over seed variance} raises held-out far/normal R15 above the best curve row (HARD ~0.33–0.39,
NORMAL ~0.155) on the SAME held-out Spencerport eval the curve uses.

**Levers (all opt-in flags; the running curve is byte-unaffected because they default OFF and live in a NEW
runner, not the live `iter_run.py`):**
1. **Merge Mark's fresh human labels.** Two 6/15-game (`guzzetta__2026.06.15_vs_Irondequoit`) sets,
   verified counts (`action=="ball" and x is not None`): `heat_0615_normlowconf1` = **84 ball** (mid/near hard
   discrimination, the normal-field FP-on-player/shadow/goalmouth cases; every frame was pre-seeded with a hint
   from a reference model that Mark accepted or corrected — the record does not split the 84 by which),
   `heat_0615_gaps1` = **153 ball** (far, game-wide; a mix of hint-seeded frames Mark accepted or corrected and
   frames with no hint where Mark set the position). For this recall run (and its EXP-BALL-14 result) 6/15 is
   wired as a TRAINING game from its raw clip + the human-tightened polygon
   `det0615/field_polygon_0615.json` (`source: human_field_edit`) gated to Mark's active-play windows. NOTE:
   6/15 is not in the per-game label archive, so it is wired as a **human-label game** (labels = the
   two sets' accepted, corrected and set positions on the raw `…-raw.mp4`, decoded by global frame_idx — exactly the `build_heatmap_crops`
   game spec; human clicks are the high-value signal).
2. **Far-band loss up-weighting** — NEW opt-in flag `--far-weight K` on `training/train_v4_heatmap.py`
   (default `0` = the current uniform `w = 1 + 30·tgt` EXACTLY, so the curve is unaffected even if it
   re-imports). When `K>0`, the POSITIVE (ball-pixel) weight is scaled by `(1 + K·(1−depth))`, where
   `depth ∈ [0,1]` is the ball's normalized field depth (0 = far touchline / band top, 1 = near touchline);
   a far ball weighs up to `(1+K)×` a near ball, pushing the loss to make the far ball the strongest peak.
   `depth` is recorded per positive at crop-build time (`build_heatmap_crops(record_depth=True)`, additive
   index field, never gates which crops are written). Background weight (the leading `1.0`) is untouched.
3. **Multi-seed (2–3 seeds)** so the signal is read over the variance that crashed N=8 NORMAL to 0.009. The
   runner trains each {far-weight} config across seeds and reports mean ± spread on both splits.

**Eval = identical to the curve (apples-to-apples).** Same held-out Spencerport stretch `spc_stretch_s1.json`
+ `spc_poly.json`, frames 7900–11500, HARD = human far labels, NORMAL = human `spc_normal*`, metric =
`world_model.eval.evaluate_recall_metric` in METERS at R10/R15, reference baseline from the app viewport file —
reused VERBATIM from `iter_run.py`/`variant_train.py` (the recall runner shares the eval block). **CRITICAL:
`spc_normal1` (Spencerport) is the HELD-OUT eval and is asserted OUT of training** in both the repo entry
(`assemble_games` Spencerport-token guard + post-build assert) and the server runner (explicit exclusion +
assert), so no eval frame can leak into training.

**Baseline to beat (same eval):** best curve row HARD R15 ~0.33–0.39, NORMAL R15 ~0.155, the app viewport
HARD 0.11 / NORMAL 0.748.

**D1/D4 clearance (does this re-tread a failed experiment? NO — checked against the V4 heatmap failures):**
- **Failed AUGMENTATION (the "D1" augmentation entries — V4_HEATMAP_EXPERIMENTS variants I `aug3`+cutout
  "slightly hurt", H `sigma8` "no gain", and Jmot motion-channel "no help"):** those altered the INPUT
  pixels / channels / target blob. Far-band loss up-weighting touches **only the per-pixel loss weight by
  field position** and adds **human GT** — no augmentation, no new input channel, no sigma/blob change, no
  photometric/cutout transform. **NOT the failed augmentation experiment.**
- **Failed LEARNED-APPEARANCE-DISCRIMINATION (the "D4" entries — heavy random negative mining Jn8 8:1
  "destabilized focal training, made it worse"; the motion channel; the multi-task person-head concept):**
  those tried to teach ball-vs-distractor APPEARANCE via architecture/extra-negatives/extra-heads. This
  experiment changes **neither the architecture nor the negative-mining ratio** (HeatmapNet base24,
  `neg_ratio`/`neg_per_pos` unchanged from the curve) and adds **no person head**. Far-band weighting is a
  loss-reweighting by GEOMETRY (depth), and the human labels are GT, not mined hard-negatives.
  **NOT the failed appearance-discrimination experiment.** (The existing SAFE hard-negative cells in
  `iter_run.py` are also untouched and not extended.)
  Conclusion: both levers are distinct from D1 and D4; no overlap, no design change needed.

**Repo deliverables (this commit, branch `feat/homegrown-ball-detector` — generic detector-training features):**
- `training/train_v4_heatmap.py`: the `--far-weight K` flag (default 0 = byte-identical to the curve), the
  6/15 label-set wiring + 6/15-as-training-game (raw clip + human-tightened polygon, via `SET_POLYGONS`), and
  the held-out Spencerport training-exclusion guard + assert.
- `training/data_prep/heatmap_dataset.py`: `build_heatmap_crops(record_depth=...)` — additive per-positive
  field-depth metadata (default off → legacy index schema, curve unaffected).

**Server-scratch deliverable (NOT in the OSS repo, NOT executed):** `G:\ballresearch\<run>\recall_train.py`
— a recall variant of `iter_run.py` (a NEW file; the live `iter_run.py` is untouched). It builds the recall
dataset (the N=8 curve games' cached per-game crops + the two 6/15 human-label sets as a new
depth-recorded game), trains 2–3 seeds at the chosen `--far-weight`, and evals on the SAME held-out sets,
appending rows to `G:\ballresearch\<run>\recall.jsonl`. Staged; launches only after the curve frees the GPU.

**LAUNCH (deferred — run only after the curve's N=16 row appends and no curve process is alive):** see the
session report / `recall_train.py` header for the exact git-pull-on-server + launch commands (a SEPARATE
checkout `G:\ballresearch\recall_wt`, never the curve's `G:\v4bench\wt`).

---

## EXP-BALL-12: a simple smoothing baseline far-follow on OUR detector — selection-algo vs detector-is-the-wall (2026-06-24)

**Status:** DONE. CPU-only, read-only w.r.t. the curve. Did NOT disturb the running curve (orchestrator PID
3620/17348 + iter_run PID 19452/20432 alive before AND after; curve.jsonl byte-unchanged at 14:59:02 / 1384 B
/ 3 rows N=1/2/4 throughout). Scratch on the server (`G:\ballresearch\<run>\exp_ball_12.py` implementation +
`exp_ball_12_diag.py` decomposition + `exp_ball_12_mpp.py` geometry, `exp_ball_12.json`); only this doc is
repo-resident. `CUDA_VISIBLE_DEVICES=-1` — zero GPU compute, cached continuous candidate stream only, NO video
decode.

**Question (the decisive test EXP-BALL-08→11 set up):** every selector we tried is Viterbi-family (track_ball
0.153, perspective-scaled Viterbi 0.216) — all far below the app viewport (0.748) and the candidate
ceiling (~0.81). We had NOT tried a far-follow outside the Viterbi family: a simple smoothing baseline. Run it on OUR
detector's far output and find its ceiling: is selection the wall (→ jumps toward 0.748) or is our detector's
far output the wall (→ stays ~0.15–0.22)?

**Method (simple smoothing baseline + EXP-BALL-09 harness verbatim):** continuous champion-J far stream
`spc_stretch_s1.json` (3600 consecutive source frames [7900,11499], gap=1, 3600/3601 with a detection),
clean human `spc_normal1` GT (n=111, deduped vs HARD far), meters via `spc_poly.json` →
`build_field_geometry` → `evaluate_recall_metric` (identical to EXP-BALL-08/09/11). The baseline's
parameters were swept on a **DEV half** of the GT only (frames <9712, n=55); the single best config is frozen
and re-scored on the held-out TEST half (n=56) and on FULL (n=111).

**Frozen config (chosen on DEV, then frozen):** DEV R15 0.382; the initial config gives DEV 0.291 /
FULL 0.279. **Sensitivity is
benign:** over the 3×3 grid neighbourhood of the frozen config, FULL R15 ranges only 0.279–0.351 (spread
0.072) — a broad, flat optimum, not a knife-edge tune. An optional variant of the baseline adds a little
more (FULL R15 0.342 → 0.369).

**COMPARISON TABLE (spc far stream, clean human `spc_normal1` GT, meters, hits/N):**

| selector | R10 | R15 | median_m | hits/N (R15) |
|---|---|---|---|---|
| our detector's top-1, unsmoothed | 0.099 | 0.135 | 25.6 | 15/111 |
| track_ball (shipped) | 0.135 | 0.153 | 47.3 | 17/111 |
| perspective-scaled Viterbi (EXP-BALL-11) | 0.189 | 0.216 | 46.5 | 24/111 |
| **simple smoothing baseline (frozen config)** | **0.117** | **0.342** | **19.1** | **38/111** |
| simple smoothing baseline, optional variant | 0.189 | 0.369 | 19.6 | 41/111 |
| App viewport (camera framing) | 0.694 | 0.748 | 6.9 | 83/111 |

**DECOMPOSITION (`exp_ball_12_diag.py`) — feed the SAME baseline three inputs (isolates baseline vs detector):**

| input → baseline (frozen) | R10 | R15 | median_m |
|---|---|---|---|
| (C) our detector's top-1, NO smoothing (anchor) | 0.099 | 0.135 | 25.6 |
| (A) OUR detector output | 0.117 | **0.342** | 19.1 |
| (B) ORACLE per-frame pick (best top-12 cand), through the SAME baseline | 0.108 | 0.369 | 16.8 |
| (B′) ORACLE per-frame pick, NO smoothing (= candidate ceiling) | 0.595 | **0.811** | 8.0 |

Our detector's top-1 meters-err to GT: median **25.6 m**, p25 17, p75 33; only **13.5 %** within 15 m.

**KEY READ — BOTH knobs move, but neither reaches the reference model; the decomposition explains why.**
1. **The selection ALGORITHM was genuinely hurting us on far.** Replacing the meters-Viterbi + teleport gate
   with the simple smoothing baseline **more than doubles R15: 0.153 → 0.342** (and beats the EXP-BALL-11
   perspective-scaled fix 0.216). The Viterbi/teleport machinery was actively *suppressing* recoverable far
   recall (it traps on a distractor and forbids re-acquiring the ball — EXP-BALL-11). So a chunk of the far
   collapse was a selection-algorithm artifact, recoverable by simplifying. Median err also drops 47→19 m.
2. **But the baseline is itself a ~16–19 m-error floor — it CANNOT reach 0.748.** The oracle decomposition
   is decisive: a **perfect** per-frame selector scores R15 **0.811** with NO smoothing (the candidate
   ceiling), yet pushing that same perfect selection **through the baseline collapses it to 0.369**. The
   baseline *lags and averages away* the ball's true far position (it trades
   point precision for smoothness), so even given perfect detections it lands ~16 m off. Our detector-fed
   baseline (0.342) is already near that baseline-imposed ceiling (~0.37–0.41). The baseline is not a path to a
   precise far point; the app viewport's 0.748 is its **viewport** score (camera centre within ~15 m of the ball — a framing measure, not a point estimate), a
   much looser target than a point estimate.
   (Our detector's argmax-err median is 25.6 m / 13.5 % in-15 m.)

**THE EXPLICIT DECISION — it is BOTH, but the dominant remaining wall is the DETECTOR, not the selector.** The
baseline did NOT "jump toward 0.748" (it reached 0.342, ~2.2× below) and did NOT merely "stay ~0.15–0.22"
(it cleanly beat both Viterbi variants). The honest read is two-part: **(a)** the shipped meters-Viterbi/
teleport selector was over-engineered for far play and a radically simpler smoothing baseline roughly
DOUBLES far recall — so **simplify the shipped tracker on the far band** (ship the simple baseline, or at
minimum drop the teleport gate, behind a far-band flag); but **(b)** that only buys ~0.15→0.34, and the oracle
shows that through this smoothing baseline even a perfect selector drops from 0.811 to 0.369, so more selection
work through it does not help; our detector's far top-1 is only 13.5 % ball-centred (median 25.6 m off). **Our
judgement: the main remaining lever is detector far-RECALL** (raise the per-frame top-1/ceiling
quality), which is exactly what the venue-diversity curve + the new far-label sets target — NOT additional
selection engineering. Selection simplification is a real, cheap, modest win to bank; detector far-recall is
the lever that actually closes the gap.

**Near/mid regression check (does the EXP-BALL-11 perspective-scaled fix regress near/mid?) — geometric, cheap;
empirical A/B deferred (no GPU/decode).** A direct near/mid A/B of perspective-scaled-Viterbi vs shipped
`track_ball` is **NOT cheaply available**: the only near/mid GT venue (6/15 `heat_0615_normlowconf1`, 84 balls,
y median 686 — genuinely mid/near) has only the `det0615` stream, which is **stride-20 (not the gap=1 continuity
the tracker's transition/motion terms require) and carries NO MOG2 motion blobs**. A continuous gap=1
candidate+motion dump over a near/mid range would need a GPU/decode pass (forbidden — curve owns the GPU) →
**marked a FOLLOW-UP.** The cheap available evidence is geometric and is reassuring: the fix scales the
smoothness budget + teleport ceiling by **local meters-per-pixel**, and m/px falls steeply with field depth —
measured on both venue geometries: FAR ≈ 0.15 m/px, MID ≈ 0.04–0.07, NEAR ≈ 0.01–0.02 (4–15× smaller than far).
So near/mid the per-candidate scale factor is small (and with EXP-BALL-11's `max(scale,1)` guard, effectively
unchanged) — the fix does NOT loosen association near/mid, where the far-only "correct candidate looks like an
impossible teleport" pathology cannot arise (a few px of motion = tenths of a metre, far under any gate). By
construction the fix is far-band-only and cannot manufacture far-style distractor jumps near/mid; an empirical
confirmation awaits a continuous near/mid candidate stream.

**BONUS hypothesis (flagged, NOT tested — no GPU inference run):** far recall may partly depend on OUR
detector's **operating input resolution**. Our far argmax centring (13.5 % in-15 m, median 25.6 m) is the
binding wall; whether a different input resolution would raise OUR detector's far argmax is a plausible
**detector-side experiment for a future session** (it would need GPU inference, so it is only a hypothesis
here, not a result).

**Caveats (unchanged from EXP-BALL-08/09/11):** candidate stream is champion-J (the only CONTINUOUS far dump;
no continuous reference-label far stream exists without GPU/decode), so this measures the baseline on champion-J's
far output; `spc_normal1` is geometrically far-third GT (this is a far-play head-to-head); meters is the fair
metric (px-radius flatters/penalises by far-corner geometry). The verdict is robust to the stream choice: the
gap to 0.748 and the oracle-through-baseline collapse hold on any detector output of this far-recall quality.

**Curve-alive confirmation:** orchestrator 3620/17348 + iter_run 19452/20432 alive before AND after;
curve.jsonl byte-unchanged (14:59:02, 1384 B, 3 rows N=1/2/4); all analysis ran on CPU from the cached
candidate stream + container metadata only (no decode, no GPU).

---

## EXP-BALL-11: WHY the tracker does nothing on far play — the meters-smoothness/teleport prior traps it (2026-06-24)

**Status:** DONE. CPU-only, read-only w.r.t. the curve. Did NOT disturb the running curve (orchestrator PID
3620/17348 + iter_run PID 19452/20432 alive before AND after; curve.jsonl byte-unchanged at 14:59:02 / 1384 B
/ 3 rows N=1/2/4 throughout; `curve_gpu.flag=8`, GPU 70–76% on the curve's N=8 training, untouched). Scratch on
the server (`G:\ballresearch\<run>\exp_ball_11.py` diagnosis + `exp_ball_11_ab.py` prototype,
`exp_ball_11*.json`); only this doc is repo-resident. `CUDA_VISIBLE_DEVICES=-1` — zero GPU compute, cached
candidate stream only, no video decode.

**Question (the open thread from EXP-BALL-08/09):** EXP-BALL-09 showed the `track_ball` temporal tracker adds
almost nothing on continuous far play (argmax R15 0.135 → tracked 0.153 vs candidate ceiling 0.81) and the
Kalman step HURTS recall (bare rerank 0.180 → +Kalman 0.153). WHY? **Hypothesis:** the reranker's
smoothness/Viterbi cost is computed in METERS; in the far field a tiny pixel error = a huge meters error, so the
meters-smoothness prior treats the CORRECT far candidate as an implausible "jump" and suppresses it.

**Method (instrument the real run, exactly the EXP-BALL-09 harness):** replayed the production
`reranker.track_ball` on the cached continuous far stream `spc_stretch_s1.json` (3600 consecutive frames, top-12
candidate peaks + MOG2 motion/frame) scored on the clean human `spc_normal1` GT (111 far balls, meters, via
`spc_poly.json` geometry). Re-ran the reranker's Viterbi verbatim while keeping the cost/back tables (SANITY:
reproduces the production numbers exactly — bare-rerank 0.180, track_ball 0.153, argmax 0.135). For each GT frame
where the ball IS in the top-12 but the pick is wrong (the recoverable-miss set), logged, for the correct-far
candidate (closest top-12 cand to GT, ≤15 m) vs the chosen candidate: the emission terms (score / static-
persistence / motion) AND the **incoming Viterbi transition cost** (the meters-smoothness term) from the chosen-
path predecessor, plus whether the correct candidate was **teleport-forbidden** (`d_m > max_jump·gap`).

**Reranker cost recap (the thing under test):** emission `−α·score + static_w·persistence − motion_w·motion`;
**transition `(d_meters / (vmax·gap))²`** with `vmax=2.5 m/frame`, and a **hard teleport gate that REMOVES any
candidate with `d_meters > 6 m/frame` from the lattice** (`continue`).

**DIAGNOSIS (n=111 GT; 83 recoverable = ball in top-12; 63 of those picked wrong = the analyzed misses):**

| measure (of the 63 recoverable misses) | count | frac |
|---|---|---|
| **correct far candidate TELEPORT-FORBIDDEN from the chosen predecessor** (`d_m > 6 m`) | **52** | **0.825** |
| correct candidate's meters-displacement to the chosen predecessor | median **67 m**, p75 92 m, max 116 m | — |
| of those forbidden, displacement >30 m (predecessor already wildly off the ball) | 42 / 52 | 0.81 |
| of those forbidden, displacement just over the 6 m ceiling (≤15 m) | 3 / 52 | 0.06 |
| meters-per-pixel over the far stream (median / p90 / max) | 0.088 / 0.10 / 0.19 | — |

**HYPOTHESIS CONFIRMED — with a sharper mechanism than first stated.** It is not merely that the smoothness
*cost* is high for the correct far candidate; the **hard teleport gate hard-EXCLUDES it** in 82.5% of misses.
And the displacement that trips the gate is median **67 m** — far over the 6 m ceiling — because the chosen
meters-smooth track has **already locked onto a low-meters-velocity DISTRACTOR and drifted ~67 m off the ball**;
when the real far ball reappears in the candidates, the 6 m gate forbids "jumping back" to it. So the meters
prior does two compounding things in the far field: (1) it prefers a smooth-in-meters distractor path over the
real far ball (whose apparent meters-velocity is high/jumpy because meters-per-pixel is ~0.09–0.19 there), and
(2) its teleport gate then traps the track on that distractor and blocks far re-acquisition. Only 6% of the
forbidden cases are "ball genuinely moved a bit, a few px tipped it just over 6 m" — the dominant failure is the
distractor-trap cascade, which is the meters-displacement problem at root.

**PROTOTYPE A/B (diagnosis cleanly indicated a fix → built it; server scratch, behind a flag, shipped
`reranker.py` default UNTOUCHED). Same cached far stream, clean `spc_normal1` GT, meters, n=111:**

| variant | R10 | R15 | med_m | hits/111 |
|---|---|---|---|---|
| argmax (reference) | 0.099 | 0.135 | 25.6 | 15 |
| **V0 `track_ball` (production)** | 0.135 | **0.153** | 47.3 | 17 |
| V0r bare rerank (meters, 6 m gate) | 0.153 | 0.180 | 67.5 | 20 |
| **Va perspective-scaled budget+teleport (bare)** | **0.189** | **0.216** | 67.0 | **24** |
| **Va perspective-scaled + Kalman** | 0.189 | **0.216** | **46.5** | 24 |
| Vc loosen-only (max(scale,1)) + Kalman | 0.162 | 0.180 | 46.8 | 20 |
| Vb pixel-space association (bare) | 0.108 | 0.153 | 72.1 | 17 |
| Vb pixel-space + Kalman | 0.126 | 0.162 | 51.2 | 18 |

The fix that wins: scale the smoothness budget AND teleport ceiling **per-candidate by the local meters-per-
pixel** (a far candidate gets a proportionally larger meters budget), so a correct far association is no longer
an "impossible teleport." **R15 0.153 → 0.216 (+0.063, +41% relative; 24 vs 17 hits)**; Kalman then helps here
(cuts median 67→46 m without losing recall — unlike on the meters baseline where it hurt, EXP-BALL-09).
Pixel-space association (Vb) did NOT beat it (0.153) → the fix is "scale the meters budget by perspective," not
"abandon meters." Loosen-only (Vc) underperforms full scaling.

**CONCLUSION / honest read:** the hypothesis is CONFIRMED and points cleanly to a perspective-variance-weighted
association fix that gives a real but **modest** far gain (0.153→0.216). It is NOT a solution: 0.216 is still
~3.5× below the strong app viewport (0.748) and well below the candidate ceiling (~0.81). Loosening the
association recovers a fraction of the recoverable far misses but **selection remains the dominant unsolved far
bottleneck**, and the evidence points to higher detector RECALL as the real far lever. **Recommended next experiments, ranked:**
(1) **detector far-recall** is lever #1 (raise the ceiling, not just selection) — the venue-diversity curve +
the new far-label sets target exactly this; (2) ship the perspective-scaled association as a far-band flag and
re-A/B once a reference-label (not champion-J) continuous far stream exists; (3) revisit the static-persistence /
distractor-trap directly (the meters-smooth Viterbi *prefers* the static distractor before the teleport gate
ever fires — a stronger distractor repellent may matter more than the gate). **Caveats (unchanged from
EXP-BALL-09):** champion-J continuous stream (not the N-curve reference-label checkpoint — no continuous reference-label far
stream exists without GPU/decode); `spc_normal1` is geometrically far-third GT (this is a far-play head-to-head).

**Curve-alive confirmation:** orchestrator 3620/17348 + iter_run 19452/20432 alive before AND after;
curve.jsonl byte-unchanged (14:59:02, 1384 B, 3 rows N=1/2/4); `curve_gpu.flag=8` — N=8 trained on the GPU
throughout (70–76% util) and was not touched; all analysis ran on CPU from the cached candidate stream.

---

## EXP-BALL-10: is the selection collapse FAR-ONLY or WHOLE-GAME? — mid/near GT `heat_0615_normlowconf1` (2026-06-24)

**Status:** DONE. CPU-only, read-only w.r.t. the curve. Did NOT disturb the running curve (orchestrator PID
3620/17348 + iter_run PID 19452/20432 alive before AND after; curve.jsonl byte-unchanged at 14:59:02 / 1384 B
/ 3 rows N=1/2/4 throughout; `curve_gpu.flag=8` — N=8 trained on the GPU the whole time and was not touched).
Scratch on the server (`G:\ballresearch\<run>\exp_ball_10.py` + `exp_ball_10_seldecomp.py`,
`exp_ball_10*.json`, vis crops `_exp10_vis_*.png`); only this doc is repo-resident.
`CUDA_VISIBLE_DEVICES=-1` — **zero GPU compute, NO video decode** (candidate stream + GT only).

**Question (Mark's standing one, the gap EXP-BALL-08/09 left open):** EXP-BALL-08/09 measured the detector on
`spc_normal1` (top-1 R15 0.153, ceiling 0.66) — but that GT turned out to be geometrically **far-third only**
(all 113 balls y 7–392 of 2160). So the named "selection collapse" was only ever proven on FAR play. Mark
labeled a clean **mid/near** GT on the 6/15 Heat game — `heat_0615_normlowconf1` (84 ball labels, EXP-BALL-05's
hard-NORMAL set; every frame was pre-seeded with a hint from a reference model, which he accepted or
corrected). Is the collapse FAR-ONLY (→ system is close to the reference model in bulk mid/near play) or
WHOLE-GAME (→ selector overhaul mandatory)?

**GT — genuinely mid/near (the contrast that makes this informative):** `heat_0615_normlowconf1\labels.json`
(`action=="ball" and x is not None`): **84 ball** labels (+ 15 not_visible + 12 out_of_play = 111 adjudicated of
116 strips). **y min/p25/median/p75/max = 186 / 486 / 680 / 1115 / 2107**, mean 810 — spans the WHOLE field
depth, vs `spc_normal1` where 100% were y<392. Band split: **far (y<392) 18/84 (21%); mid (392–1080) 43/84;
near (y≥1080) 23/84; "NORMAL" (y≥700) 41/84**. x 61–7633 (full width). Vision-verified (saved+Read PNGs, magenta
ball marker): near f3140 (y2107) = a large crisp white/pink ball at players' feet; mid f5200 (y570) = small ball
in a goalmouth scene; far f5900 (y313) = small ball among players upper-third — a true near/mid/far spread.

**Detector identity + the reference-model baseline (BOTH are caveats — state them up front):**
- The ONLY continuous candidate stream for 6/15 is `det0615\ball_dets_0615.json`, produced by `detect_0615.py`
  = **the reference model's raw detector** (raw per-frame, top-20 candidates/frame, source
  px), NOT the reference-label N-checkpoint and NOT v4 champion-J. It carries **top-K candidates** `[cx,cy,conf]`
  conf-descending → a candidate **ceiling IS computable**. Re-running the *reference-label* detector on 6/15 needs
  GPU/decode (forbidden — curve owns the GPU; no reference-label 6/15 stream exists; no F: archive entry). So this
  measures **the reference model raw per-frame detector's** top-1 recovery + ceiling on mid/near balls — a DIFFERENT
  detector than EXP-BALL-08's reference-label detector, but the SAME *selection* failure mode (argmax-of-candidates).
- **The app's camera framing (viewport; the 0.748 baseline in EXP-BALL-08) is UNAVAILABLE for 6/15.** The 6/15
  broadcast render crashed: the `.mp4.jsonl` viewport sidecar covers only **f1..1078 (t 0–54.5s)** — ZERO
  overlap with the GT frames (3140..102120). So the reference-model baseline here is **RAW DETECTION (argmax)**, which
  is the same stream as "det top-1". (On `spc_normal1` EXP-BALL-08 scored this same reference-raw detection at
  R15 **0.000** on far balls — the anchor.)

**Method:** reused the EXP-BALL-08 harness verbatim — `world_model/geometry.build_field_geometry` on the
human-tightened 6/15 polygon (`det0615\field_polygon_0615.json`, 10 pts, `human_field_edit`) →
`world_model/eval.evaluate_recall_metric` in **meters** (homography `valid=True`, R10/R15). All 84 GT ball
frames are stride-20 aligned and have an exact entry in `ball_dets_0615.json` (0 absent). Top-1 = max-conf
candidate (argmax); ceiling = ball within R of some top-12 (and top-20) candidate. Pixel R=40 reported as a
transparency check.

**Decomposition (reference-raw detector, meters, n=84 unless noted):**

| metric | ALL (84) | FAR y<392 (18) | MID 392–1080 (43) | NEAR y≥1080 (23) |
|---|---|---|---|---|
| **detector top-1 recovery (argmax)** R15 | **0.464** (39/84) | 0.222 (4/18) | 0.465 (20/43) | **0.652** (15/23) |
| detector top-1 R10 | 0.345 (29/84) | 0.222 (4/18) | 0.302 (13/43) | 0.522 (12/23) |
| detector top-1 median err | 18.3 m | 67.6 m | 17.5 m | **7.4 m** |
| **detector candidate ceiling (top-12)** R15 | **0.845** (71/84) | 0.833 (15/18) | 0.814 (35/43) | 0.913 (21/23) |
| candidate ceiling (top-20) R15 | 0.905 (76/84) | 0.889 (16/18) | 0.907 (39/43) | 0.913 (21/23) |
| **Reference model (RAW DETECTION = det top-1)** R15 | 0.464 | 0.222 | 0.465 | 0.652 |
| App camera framing (viewport) | N/A — render crashed @ f1078, no GT overlap |
| **selection success P(top-1 hit \| ball in top-12)** R15 | 0.549 (39/71) | **0.267** (4/15) | 0.571 (20/35) | **0.714** (15/21) |
| nearest-candidate median (detection floor) | 2.4 m | 3.1 m | 3.5 m | 0.5 m |

**Compare to `spc_normal1` (far): det top-1 0.153, ceiling 0.66, selection-recovery 0.22.** reference-raw on
`spc_normal1` far = 0.000 (EXP-BALL-08).

**KEY READ — selection recovers strongly with field depth.** The candidate **ceiling is uniformly high (0.81–0.91)
across ALL bands** and the nearest-candidate median is tiny (0.5–3.5 m) everywhere → **detection is NOT the wall
in any band; the ball is almost always among the top-12 candidates.** What changes with depth is **selection**:
P(argmax = the ball | ball is in top-12) climbs **0.267 (far) → 0.571 (mid) → 0.714 (near)**. Far-third selection
(0.27) is the same collapse `spc_normal1`/EXP-BALL-09 named for the reference-label detector (its selection-recovery was
0.22 on far); near-field selection (0.71) is nearly 3× better. So the far selection collapse is real and venue/
detector-independent (the raw reference detector collapses far exactly as the reference-label detector did), and it **does not extend to mid/near
play** — there the same per-frame detector's argmax lands on the ball the majority of the time (top-1 R15 0.61 in
the NORMAL band, 0.65 near, median 7.4 m near).

**VERDICT — FAR-ONLY (far-dominant), NOT whole-game.** Mid/near top-1 recovery is dramatically HIGHER than far
(near 0.652 vs far 0.222 R15; mid 0.465), driven by selection success rising 0.27→0.71 while the candidate ceiling
stays flat-high — i.e. the selector breaks specifically in the far third (small ball + many same-pixel-size
distractors), not across the whole game. In bulk mid/near play a per-frame argmax detector is already much closer
to "right", and the EXP-BALL-08/09 "0.15 collapse + selection is the wall" headline is a **far-third phenomenon**,
not a uniform whole-game failure. **A selector overhaul is high-value FOR THE FAR THIRD specifically; it is NOT
mandatory for mid/near play.** Hits/N for every cell are in the table above.

**Caveats (flag all):** (1) **Detector identity** — this is the **reference model's raw detector**, NOT the
reference-label checkpoint; a true reference-label-detector-vs-reference-model head-to-head on 6/15 is impossible without GPU/decode (no reference-label
6/15 stream exists). The selection metric (argmax-of-candidates) is the same failure mode, and reference-raw's far
collapse (0.27 recovery / 0.22 R15) matches the reference-label detector's far collapse on `spc_normal1` (0.22 / 0.153), so the
far-vs-near *trend* is robust; the absolute mid/near reference-label number is still unmeasured. (2) **The reference-model baseline
is RAW DETECTION, not VIEWPORT** — the 6/15 render crashed, so there is no tracked-camera baseline; the "reference model"
row here equals det top-1 (it is the same stream). The strong app viewport baseline (0.748 on `spc_normal1`)
has no 6/15 analogue. (3) **GT y-distribution** — genuinely mid/near (median 680, 21% far) but it is an
active-learning set of hard cases, so it over-samples hard/ambiguous mid/near cases vs a
random mid/near sample — if anything that BIASES the recovery numbers DOWN, strengthening the FAR-ONLY verdict.
(4) **Meters** via the valid 6/15 homography (reproj OK); px-R40 numbers (much lower, e.g. top-1 7/84) are a
sanity check — far-corner px-radius badly flatters/penalizes per geometry.py's docstring, so meters is the fair
metric, as in EXP-BALL-08/09.

**Curve-alive confirmation:** orchestrator 3620/17348 + iter_run 19452/20432 alive before AND after;
curve.jsonl byte-unchanged (14:59:02, 1384 B, 3 rows N=1/2/4); `curve_gpu.flag=8` — N=8 trained on the GPU
throughout and was not touched; this analysis ran entirely on CPU from the cached candidate stream (no decode).

---

## EXP-BALL-09: full system = detector + `track_ball` temporal tracker on the CLEAN `spc_normal1` GT, head-to-head vs the app's framing (2026-06-24)

**Status:** DONE. CPU-only, read-only w.r.t. the curve. Did NOT disturb the running curve (orchestrator PID
3620/17348 + iter_run PID 19452/20432 alive before AND after; curve.jsonl byte-unchanged at 14:59:02 / 1384 B
/ 3 rows N=1/2/4 throughout; `curve_gpu.flag=8`, GPU on the curve's N=8 training, untouched). Scratch on the
server (`G:\ballresearch\<run>\exp_ball_09.py` + `exp_ball_09.json`, diagnostic `diag_09.py`); only this doc
is repo-resident. `CUDA_VISIBLE_DEVICES="-1"` — zero GPU compute, candidate stream only, no video decode.

**Question (Mark's standing one, carried from EXP-BALL-08):** EXP-BALL-08 pinned the detector's clean-GT loss
on **selection** (per-frame top-1 R15 0.153 vs candidate ceiling 0.658, vs the app viewport 0.748). What does
the FULL system — detector + the `track_ball` temporal selector (`world_model/reranker.py`:
action_density_prior → rerank[static-persistence + motion-support + meters-smooth Viterbi] → kalman RTS +
occlusion-coast) — deliver on this SAME clean human `spc_normal1` GT (111 far-third balls, Spencerport,
meters), head-to-head vs the app viewport's 0.748? track_ball caps ~0.58 on the 5 cherry-picked reference-loses clips;
it had never been scored on this continuous clean GT.

**Continuity path taken (path 2 — tracker over continuous stream, score on labeled frames):** the
`spc_normal1` GT frames are sparse (113 ball labels @ ~every-4th, frames 9464–10016), but the candidate stream
`G:\ballresearch\spc_stretch_s1.json` is **fully CONTINUOUS** — 3600 consecutive source frames [7900,11499],
gap=1 everywhere, **12 detector J-peaks (x,y,score) + 20 MOG2 motion blobs per frame**, all 113 GT frames
present. So track_ball ran over the full continuous stream (it needs the temporal continuity) and was scored
ONLY on the 111 clean `spc_normal1` GT frames (deduped vs HARD far human labels — same n=111 as EXP-BALL-08).
Reused the EXISTING `tracked_eval.py` harness logic verbatim (suppress_static_candidates →
`reranker.track_ball(suppressed, geom, motion=action)` → `evaluate_recall_metric` in meters) and the SAME
field polygon/geometry EXP-BALL-08 used (`spc_poly.json` → `build_field_geometry`). No detector re-run.

**CANDIDATE-SET CAVEAT (stated plainly, it bounds the read):** the only CONTINUOUS candidate dump that exists
is `spc_stretch_s1.json`, dated 2026-06-18 — its J-peaks are the **v4 champion-J heatmap detector**, NOT the
curve's N=4 reference-label checkpoint. (`iter_run.py` only consumes this file's `video`+`polygon`+`lo/hi` and
re-infers the curve model at labeled frames; EXP-BALL-08 re-inferred N=4 on the sparse memmap cache, which is
NOT continuous, so it cannot feed a tracker.) On this champion-J stream the detector's own argmax top-1 R15 =
0.135 and candidate ceiling R15 = 0.811 — close to but not identical to N=4's 0.153 / 0.658. So the
tracking-gain question is answered **internally consistently on one stream** (argmax → tracked → ceiling all
from the same champion-J candidates); the N=4 row is carried as the reference anchor. The verdict is robust to
this: the gap is enormous on either detector.

**Results — comparison on clean `spc_normal1` GT (meters, n=111):**

| system | R10 | R15 | median_m |
|---|---|---|---|
| detector top-1 (EXP-BALL-08, **N=4** reference-label checkpoint) | 0.072 | 0.153 | 26.9 |
| detector argmax (THIS stream, champion-J) | 0.099 | 0.135 | 25.6 |
| **detector + track_ball (THIS, champion-J stream)** | **0.135** | **0.153** | **47.3** |
| detector candidate ceiling (N=4, EXP-BALL-08) | 0.604 | 0.658 | — |
| detector candidate ceiling (THIS stream, top-12) | 0.595 | 0.811 | — |
| App viewport (camera framing) | 0.694 | 0.748 | 6.9 |

**Diagnostic (`diag_09.py`) — WHY tracking barely moves:**
- bare `rerank` (pre-Kalman) R15 = **0.180**; adding `kalman_smooth` RTS/coast → R15 **0.153** (and median
  67.5 m → 47.3 m). So the Kalman step de-jitters (lower median) but on this dim far-ball play it averages a
  mostly-wrong track and does NOT add recall — it slightly LOWERS R15. The peak of the full pipeline here is
  the bare reranker at 0.18, still nowhere near the ceiling.
- **Selection-recovery rate = 0.222.** The true ball is within 15 m of some top-12 candidate in **90/111**
  frames (≈ the 0.811 ceiling), but the reranker's pick is also within 15 m in only **20/90** of those. The
  temporal context (static-persistence + motion + smoothness) recovers the right candidate only ~1 in 5 times.
- The tracked path is NOT degenerate/stuck — picks span x 2154–7381, y 120–1479 (the whole field band); it is
  genuinely roaming among distractors, just rarely landing on the dim far ball. (Nearest-candidate-to-ball
  median = 8.0 m, p25 0.2 m — detection is fine; selection is the wall.)
- Note: `track_ball`'s action-density prior was **OFF** (no per-frame player boxes are dumped for this
  stretch). That term gave +5 pts viewport recall in EXP-31 — a possible (small) future lever, not run here.

**VERDICT — does temporal tracking close the selection gap / reach the reference model / exceed the ceiling? NO on all
three.** On the clean continuous `spc_normal1` far GT, detector + `track_ball` delivers **R15 = 0.153**
(R10 0.135, median 47 m). It does **not** close the selection gap — it improves on per-frame argmax by only
~0.02 R15 (argmax 0.135 → tracked 0.153) and stays far below the candidate ceiling (0.811 this stream / 0.658
N=4): the tracker is leaving ≥0.5 of recoverable recall on the table, the SAME selection failure EXP-BALL-08
named. It does **not** approach the app viewport's 0.748 (it is ~5× worse; the app viewport median 6.9 m vs tracked
47 m). It does **not** exceed the per-frame ceiling (tracking across no-candidate frames does not net-recover
here — bare rerank 0.18 is the high-water mark and Kalman coast slightly hurts recall). And it is **consistent
with — actually well BELOW — the prior "track_ball maxed ~0.58" claim**: that 0.58 was on 5 hand-picked
reference-loses clips at the **viewport R=15 m** scale; on this continuous clean far-play GT the same tracker
scores 0.153. So the "0.58 ceiling" does not generalize to continuous normal/far play — it was clip-selected,
exactly the "track_ball's 0.58 was cherry-picked" caveat from the tracker/selection finding. **Bottom line:
the full system (detector + track_ball) does NOT beat the app's framing (0.748) on this clean GT — selection remains the
unsolved bottleneck, and the temporal tracker as configured recovers only ~22% of the candidates the ball is
actually in.** Caveat unchanged from EXP-BALL-08: `spc_normal1` is geometrically far-third GT, so this is a
far-play head-to-head; true near/mid discrimination still needs the labeled `heat_0615_normlowconf1` set.

**Curve-alive confirmation:** orchestrator 3620/17348 + iter_run 19452/20432 alive before AND after;
curve.jsonl byte-unchanged (14:59:02, 1384 B, 3 rows N=1/2/4); `curve_gpu.flag=8` — N=8 trained on the GPU
throughout and was not touched; this re-score ran entirely on CPU from the cached candidate stream.

---

## EXP-BALL-08: HONEST normal-play number — re-score the reference-label detector on Mark's CLEAN human `spc_normal1` GT (2026-06-24)

**Status:** DONE. CPU-only, read-only w.r.t. the curve. Did NOT disturb the running curve (orchestrator PID
3620/17348 + iter_run PID 19452/20432 alive before AND after; curve.jsonl byte-unchanged at 14:59:02 / 1384 B
/ 3 rows throughout; GPU stayed 60-67% / 1770 MiB on the curve's N=8 training). Scratch on the server
(`G:\ballresearch\<run>\reeval_clean_full.py` + `inline_full.py`, `reeval_clean_N04.{json,log}`); only this
doc is repo-resident.

**Question (carried from EXP-BALL-03 / the two 2026-06-24 DECISIONS entries):** the curve's NORMAL split was a
confounded reference-derived proxy (confident reference-model detections near the app viewport, no on-field test → ~45%
off-field, ceiling-capped, circular vs the reference model). Mark has now FULLY labeled the clean human set `spc_normal1`
(`D:\training_data\far_label\spc_normal1\labels.json`: **113 `ball` + 26 `not_visible`, all `source:human`,
submitted 14:03–14:15 UTC today**). How much of the reported "NORMAL R15 ≈ 0.15 collapse" is a real model gap
vs an eval artifact?

**Method:** CPU venv `G:\v4bench\wt\.venv`, `CUDA_VISIBLE_DEVICES=-1` + `dev=cpu` (zero GPU compute). Used the
**N=4 checkpoint** (`run_N04/best.pt`, the latest COMPLETE curve row; N=8 was mid-run — untouched). Live PyAV
decode of the 8K H.265 stretch **segfaults** (0xC0000005) on this box, so re-scored from the pre-decoded
`spc_eval_cache` (rebuilt via the proven sequential-PyAV `build_eval_cache.py` to cover all 113 spc_normal1
frames; 626 want-frames, 8.5 min, exit 0). Scored top-1 (argmax) + candidate ceiling (top-12 peaks) for the
detector, the reference model's own raw max-conf **detection** (`spc_normal_dets.json`), and the app's **viewport**
(the app viewport file, = where the camera actually pointed), all in METERS via `evaluate_recall_metric`.

**KEY TIMELINE FINDING — the curve already self-corrected at N=4.** N=1 (eval 10:03) and N=2 (11:52) ran
*before* the labels existed → confounded proxy. **N=4 finished at 14:59, AFTER labeling (14:15)**, so the
EXP-BALL-03 wiring made N=4's NORMAL split ALREADY use the human `spc_normal*` GT (`n_normal=111`,
`ac_R15=0.748` — the viewport value, not the circular 0.958). My independent CPU re-score reproduces N=4's
NORMAL row **exactly** (top1 R15 0.153, ceil R15 0.658), confirming the curve row is honest.

**KEY GT FINDING — `spc_normal1` is geometrically FAR-third, not near/mid "normal play".** All 113 human balls
sit at source-y 7–392 (median 271) of 2160 → top ~13–18% of frame, near the far touchline (x 1991–4934). So
despite the "normal" name, when Mark labeled this Spencerport stretch (9464–10016) the ball was in the FAR
third the whole time. This clean GT therefore tests far-ball localization and overlaps the HARD regime — it is
NOT a near/mid-field discrimination test. (EXP-BALL-03 assumed this stretch was near/mid-field; it isn't.)

**Results (N=4 checkpoint, meters):**

| split (GT) | n | det top-1 R10 | det top-1 R15 | det ceil R10 | det ceil R15 | app-viewport R15 | reference-rawDet R15 |
|---|---|---|---|---|---|---|---|
| **NORMAL_clean** (human `spc_normal1`) | 111 | 0.072 | **0.153** | 0.604 | **0.658** | **0.748** | 0.000 |
| NORMAL at curve N=4 (human `spc_normal1`, same GT as the row above) | 111 | 0.072 | 0.153 | 0.604 | 0.658 | 0.748 | — |
| NORMAL_confounded ORIGINAL (curve **N=1**, pre-label proxy, n=283) | 283 | 0.028 | 0.155 | 0.367 | 0.629 | 0.958 | — |
| HARD (human far, curve N=4) | 236 | 0.339 | 0.356 | 0.593 | 0.712 | 0.110 | 0.411 |

**Decomposition on the CLEAN GT (N=4):** detector top-1 R15 = **0.153**, candidate ceiling R15 = **0.658**,
the app viewport R15 = **0.748**. So of the gap to a perfect 1.0: detection ceiling loses 0.34 (the ball is
in the candidate top-12 only 66% of the time) and **selection loses another 0.50** (ceiling 0.658 → top-1
0.153) — selection (picking the ball OUT of the candidates) is by far the dominant failure, exactly as the
prior "selection is the unsolved bottleneck" finding said. The app's viewport (0.748) beats the detector's
top-1 (0.153) **and** its ceiling (0.658) on this clean far GT.

**reference-baseline nuance (important, non-circular):** the reference model's *raw max-conf detection* scores **0.000** on
this clean GT — on these frames its highest-conf raw output is a low-conf (0.2–0.5) FALSE POSITIVE parked at
the far-right (~6058,609) while the true ball is at (3500,100). Its raw top-1 scores 0.000 here while the app's
**viewport** (the app's camera centre, a different stream) is the fair baseline for what the app delivers:
its camera centre is within ~15–25 m of the human-labelled far ball (R15 0.748). The confounded proxy's `ac_R15=0.958` was the
circular artifact: its GT was confident reference-model detections near the app viewport, and the app viewport was then scored against that GT.

**VERDICT — was the 0.15 collapse an artifact? NO, the detector's normal number is REAL, not an eval
artifact.** On Mark's clean human GT the detector's normal/far-play top-1 R15 is **0.153** — statistically
close to the N=1 proxy-GT number (0.155). The two differ in both checkpoint (N=1 vs N=4) and GT (proxy vs
human), so this does not isolate the effect of cleaning the GT; it does show the detector's normal number is
low on clean GT too. The proxy's circularity did
affect the **comparison**: the app viewport's 0.958 on the proxy is circular (the proxy GT was gated on that same viewport), and its score on clean GT
is 0.748 (a different scoring set, so the size of the inflation is not isolated). The
ceiling moved 0.629 (N=1, proxy) → 0.658 (N=4, human); with both checkpoint and GT changed, the cause is not isolated. So the headline "the reference-label detector collapses on normal-ish play while
the app's framing scores far higher" survives clean GT — and the decomposition pins the cause on **selection, not detection or a GT
artifact** (ceiling 0.658 ≫ top-1 0.153). Caveat to weigh next: `spc_normal1` turned out to be far-third GT,
so this confirms the collapse on FAR-ish play but still leaves true near/mid-field discrimination only
partially tested — the hard-NORMAL human set `heat_0615_normlowconf1` (EXP-BALL-05, mid/near band) is the GT
that would close that gap once labeled.

**Curve-alive confirmation:** orchestrator 3620/17348 + iter_run 19452/20432 alive before+after; curve.jsonl
unchanged (14:59:02, 1384 B, 3 rows N=1/2/4) — N=8 was training on the GPU throughout (61% util) and was not
touched; the re-score ran entirely on CPU from the memmap cache.

---

## EXP-BALL-07: SAME-VENUE far-ball visibility — 6/10 vs 6/15, both at Parma Town Hall Park (2026-06-24)

**Status:** DONE. CPU-only, read-only w.r.t. the curve/labels. Did NOT disturb the running curve (orchestrator
PID 3620, iter_run PID 19452 both alive before+after; curve advanced N=2→N=4 written, training N=8; GPU 13% /
520 MiB — untouched). Scratch on the server (`G:\ballresearch\<run>\contrast_cmp_parma\`); only this doc is
repo-resident. Snapshotted `det0610\ball_dets_0610.json` → `ball_dets_0610_contrast_snap.json` before reading.

**Why:** EXP-BALL-06 answered "did the 6/15 contrast calibration help far-ball visibility?" by comparing PRE-cal
6/04 (Irondequoit, **Camp Eastman Way**) vs POST-cal 6/15 (Irondequoit, **Parma**) — but the venues, sun, and
grass all differed, so the gain was NOT attributable to the calibration. This experiment removes the venue
confound: **PRE-cal 6/10 vs Lakefront** and **POST-cal 6/15 vs Irondequoit are BOTH at Parma Town Hall Park,
same Reolink camera, both evening kickoffs** (dir-name capture starts 18:31:10 vs 18:27:13 — ~4 min apart in
clock time and only 5 days apart in the season, so sun elevation is ~identical → sun-angle is a weak confound
here, unlike 6/04). The 6/10 detections that EXP-BALL-06 said didn't exist now do
(`det0610\ball_dets_0610.json`, 5733 frames, completed 6/24 15:50).

**Method:** CPU venv `G:\v4bench\wt\.venv`, PyAV decode. PRE far balls from confident 6/10 reference-model dets
(`ball_dets_0610_contrast_snap.json`, `{frame:[[cx,cy,conf]]}`, source 7680x2160); POST far balls from Mark's
reviewed far labels (hints he accepted or corrected, plus positions he set; `D:\training_data\far_label\heat_0615_gaps1\labels.json`, action=="ball"). 360x360
ball-centred crops + 1200x600 context crops. Quantitative proxies = EXP-BALL-06's: Rec.601 luma on a tight ball
patch (r≤9) vs a close grass annulus (r 16-42) → `lum_delta` (ball−grass mean), `grass_std`, `cnr`
(lum_delta/grass_std), `peak_delta` (brightest ball px − grass mean). **Every crop vision-checked with a magenta
ball-centre marker overlay before its metric was trusted.**

**Key finding 1 — the PRE side is data-starved (honest blocker):** of **30** confident (conf≥0.55) 6/10 far
detections vision-screened across cy 200-680, only **~3 were genuine ball-on-grass**. The rest are FALSE
POSITIVES on white field lines / the centre-circle arc, players, the referee, spectators, or empty grass — the
exact FP-attractor classes from the reference-label-filtering finding. So a clean 6-pair matched set could not be
built from 6/10 dets; this in itself confirms the reference model is weak in the far third at this venue.

**Key finding 2 — metrics on the verified-clean (quality-A) ball-on-grass crops:**

| cy | game | dLum | grassStd | cnr | peakD | vision |
|----|------|------|----------|-----|-------|--------|
| 462 | PRE 6/10 | +6.0 | 22.5 | 0.27 | 77.5 | white ball on sunlit grass |
| 497 | PRE 6/10 | +0.6 |  9.6 | 0.07 | 85.1 | white ball on grass (ball luma ≈ bright grass) |
| 334 | POST 6/15 | +27.0 | 60.9 | 0.44 | 136.4 | crisp white ball, bright grass |
| 348 | POST 6/15 | +14.3 | 15.9 | 0.89 | 111.8 | isolated white ball on sunlit grass |
| 497 | POST 6/15 | −11.5 | 18.6 | −0.62 | 84.9 | white ball but on very-bright sunlit grass; ball's shadowed underside reads darker |

A-only means: **PRE** dLum +3.3, peakD 81.3, cnr 0.2, grassStd 16.1 / **POST** dLum +9.9, peakD 111.0, cnr 0.2,
grassStd 31.8. (One PRE crop cy337 is quality-B — ball adjacent to a player, snap unreliable — excluded from
means.) The directly-matched **cy497 pair** (both clean, same cy): PRE dLum +0.6 / peakD 85.1 vs POST dLum −11.5
/ peakD 84.9 — essentially a wash.

**Interpretation (be honest about the proxy):** the far ball is only ~5-8 px, so the patch-MEAN proxies
(lum_delta, cnr) are unstable to ±3 px centring error and to whether the local grass is sun-lit or shadowed —
they do NOT robustly separate PRE from POST. The more centring-robust `peak_delta` is consistently higher POST
(111 vs 81), and by eye the POST balls are crisper bright-white spheres on lighter green turf. BUT POST's grass
is also brighter and ~2x more textured/striped (grassStd 32 vs 16), so CNR is flat (0.2 both) and the one clean
same-cy pair (cy497) is a wash. So the quantitative signal is mixed/weak, not a clean POST win.

**Confounds remaining even with venue controlled:** (1) **Auto-exposure / auto-gain + weather** — the camera's
AE and the evening's cloud/haze differ between the two dates; POST grass being brighter+more textured is as
consistent with a brighter/clearer evening (or AE) as with the calibration. (2) **Asymmetric label sources** —
POST uses Mark's reviewed labels (hints he accepted or corrected, plus positions he set); PRE uses the reference-model dets that are mostly FPs in the far third, so the PRE sample is
both smaller and selected by a detector that struggles exactly here (survivorship: the few PRE balls that ARE
real may be the easier/brighter ones). (3) cy497 PRE happens to sit on very bright sunlit grass, dragging its
dLum to ~0 — small-N sensitivity to grass illumination. N is tiny (3 PRE / 3 POST clean).

**Conclusion / verdict:** **Even with the venue confound removed (both Parma, same camera, near-identical sun),
the data do NOT cleanly show the far ball is more visible against grass post-calibration. LOW confidence in a
real calibration effect.** Directionally POST balls look a bit crisper and peak brighter (peakD 111 vs 81), but
patch-mean contrast/CNR is flat, the one clean same-cy pair is a wash, and the gain is fully confoundable by
auto-exposure / evening-light / brighter-grass differences plus the asymmetric (human-vs-FP-laden-detector) label
sources. This is a more honest NULL-ish result than EXP-BALL-06's "directionally helps": controlling venue
*shrank* the apparent effect. To actually isolate the calibration we'd need PRE+POST frames with matched
auto-exposure / identical lighting (e.g. two halves of the SAME game, or locked-exposure test footage) — visibility
alone, eyeballed off two different evenings, can't carry the claim.

**Artifacts (`G:\ballresearch\<run>\contrast_cmp_parma\`):** 6 ball crops (`{PRE,POST}cal_*_cy*.png`, 3 each),
6 context crops (`*_CONTEXT_*.png`), `COMPARISON_pre_vs_post_parma.png` (labelled side-by-side w/ metrics),
`crop_index.json` (per-crop verified centres + metrics), `picks.json`.

## EXP-BALL-06: Did the 6/15 camera contrast calibration make the far ball more visible? (2026-06-24)

**Hypothesis:** Mark's 2026-06-15 Reolink contrast calibration improves far-ball-vs-grass separability vs a
pre-calibration game (same opponent Irondequoit, same camera).
**Method:** CPU-only, read-only. Matched far-ball crops (small cy = far third, near far touchline) from PRE-cal
6/04 (`guzzetta__2026.06.04_vs_Irondequoit`, detections from the F: archive, `ball_track.json`)
and POST-cal 6/15 (`heat__2026.06.15_vs_Irondequoit_away`, Mark's reviewed far labels (accepted or corrected hints plus positions he set)
`D:/training_data/far_label/heat_0615_gaps1/labels.json`). 6 pairs matched by cy
(113/230/334/462/563/623). Full-res 360×360 ball-centered PNG crops + one 1200×600 context crop per game →
`G:/ballresearch/<run>/contrast_cmp/`. Vision-checked each; quantitative proxy = ball-patch vs surrounding-grass
annulus on Rec.601 luma (lum_delta, grass_std, CNR, peak_delta).
**Result:** Mean over 6 matched crops — PRE 6/04: CNR 0.34, dLum +7.8, peakD 54.8, grassStd 24.8;
POST 6/15: CNR 1.42, dLum +21.8, peakD 89.2, grassStd 52.1. POST ball is brighter relative to grass on every
grass-backed crop; its higher grassStd (textured/striped sunlit Parma turf) depresses the CNR ratio but the raw
ball-vs-grass luminance gap is clearly larger. Vision: on the clean ball-on-grass crops (cy230, cy334) the POST
ball is a crisp white sphere popping off bright light-green turf; the matched PRE crops sit on darker/shadowed
grass where ball luma ≈ grass luma (the ball reads mainly by shape, not brightness).
**Confounds (state plainly):** (1) DIFFERENT VENUE — 6/04 at "21 Camp Eastman Way" (dimmer evening sun, darker
deep-green grass, dark tree-line) vs 6/15 at "Parma Town Hall Park" (brighter low sun, lighter striped turf). So
lighting+grass differ, NOT just the calibration. (2) Top-row crops (cy113) are ball-airborne-against-trees in BOTH
games — background is dark foliage, not grass, so their high CNR is a background artifact, exclude from the
ball-vs-grass read. (3) Two PRE picks (cy230, cy623) and one PRE (cy563, ball-in-keeper's-hands) are
tracker-derived conf-0.05 detections that look imprecise/possibly-false on inspection; PRE far labels are noisier
than 6/15's human labels. (4) One POST crop (cy462) is a goalmouth — ball partly against the white net, the only
POST crop where it's harder to isolate (net confound, not grass). No clean same-venue pre-cal reference exists
with ball detections (6/10 vs Lakefront at Parma has none; not pursued).
**Conclusion:** The POST-cal 6/15 far ball IS more visible against grass on matched crops — both by eye and by
ball-vs-grass luminance gap (dLum +22 vs +8, peakD 89 vs 55). LOW-TO-MODERATE confidence that this is the
*calibration*: the venue/lighting difference (brighter sun + lighter turf at Parma) plausibly accounts for much or
all of the gain, and 6/04 is not a same-venue control. Directionally consistent with the calibration helping, but
NOT cleanly attributable. A same-venue (Parma) pre-cal game with ball detections would be needed to isolate the
calibration effect.
**Artifacts:** `G:/ballresearch/<run>/contrast_cmp/` — 12 ball crops (`{PRE,POST}cal_*_cy*.png`), 2 context
crops (`*_CONTEXT_*.png`), `picks.json`, `crop_index.json` (per-crop metrics).

## EXP-BALL-05: 6/15 hard-NORMAL active-learning label set `heat_0615_normlowconf1` (2026-06-24)

**Status:** DONE — set built + served + vision-verified. Additive, CPU-only; did NOT disturb the running
curve (orchestrator + iter_run), the `detect_0615.py` pass (which finished naturally during this work,
5408/5408), or Mark's `heat_0615_gaps1`/far labeling. Scratch on the server (`G:\ballresearch\`); only docs
are repo-resident.

**Why (the bottleneck this targets):** as read at the time, our detector beat the app's framing on FAR/hard balls (the reference model's raw detections, 0.411, stay ahead) but scored low on the NORMAL split (later found to be far-third only, EXP-BALL-08) —
the corrected curve's rows show it: NORMAL R15 = 0.155 (N=1) / 0.081 (N=2) on the pre-label proxy set, where the app viewport's 0.958 is circular (EXP-BALL-08); on the later human-labelled `spc_normal1` set, our N=4 detector scores 0.153 vs the app viewport's 0.748; HARD R15 = 0.386 / 0.22 vs the app viewport 0.11. The unsolved gap is normal-field *discrimination*
(true ball vs players/shadows/corner flags/goalmouth clusters), not far-ball recall. So the most valuable
active-learning GT right now is human labels on **hard-NORMAL** frames — ball in the mid/near field. This is the producer side of the EXP-BALL-03 normal-eval fix:
not just honest eval GT (`spc_normal1`), but hard *training/AL* GT on a real production game (6/15 Reolink,
first post-contrast-calibration game). (6/15's labels were training data in the EXP-BALL-13/14 recall run of
2026-06-26; from EXP-BALL-20, 2026-07-02, 6/15 is a held-out evaluation game.)

**Method:** **116** mid/near-field frames (NORMAL band, below the far third the existing FAR sets cover)
from 6/15's active play, excluding the 53 `heat_0615_gaps1` frames (frame span 1980-102120). Every
frame is **pre-seeded with a hint from a reference model**; Mark accepts it (C) or corrects it by clicking.

**Output:** `D:\training_data\far_label\heat_0615_normlowconf1\` — 116 full-frame (7680x2160) strips
(~5.4 MB each) + `manifest.json`. Manifest marks `band:"normal"` and **`far_cut:0`** so the labeler classifies
NO frame as "far": these are reached via the **Next-unlabeled (U)** sweep / the pending auto-advance fix, NOT
the far (F) sweep (`isFar()` needs hint_y ≤ FARY≤480; ours are >700). `firstUnlabeled`/`gotoUnlabeled` have no
far/seeded gate, so every selected frame is reachable today; the pre-seeded hint still renders (dashed arrow).

**Verification (live server, no restart):**
- `GET http://127.0.0.1:8642/api/far-label/heat_0615_normlowconf1` → 200, n_frames=116, band=normal,
  far_cut=0; set appears in `/api/far-label` list; `/strip/{i}` for first/mid/last → 200 image/jpeg ~5.4 MB.
- **Vision check (per the verify-label-semantics rule):** overlaid the seeded hint + tightened polygon +
  NORM_Y line on 4 frames spread across the game and Read them. Confirmed: all hints in the NORMAL mid/near
  band, on-field, inside the human polygon; hard cases — f1980's hint
  fires on a yellow-shirt player while the true ball sits far-right on the ground (a real FP-on-person the
  labeler will correct); f29280 at a player's feet/shadow; f70900 at a player by the corner
  flag; f102120 in a goalmouth scramble. These ARE the discrimination-bottleneck cases = the point.
- All protected jobs alive after the work: orchestrator (3620), iter_run/curve (280), and detect_0615
  finished cleanly on its own (DONE, 5408/5408). curve.jsonl unchanged by this work (N=1,2 rows pre-existing).

**Ready-to-click URL for Mark:**
`https://<annotation-server>/static/far-label.html?set=heat_0615_normlowconf1`
(use the **U / "Next unlabeled"** sweep — these are NORMAL, not far; C to accept the pre-seeded hint, click to
correct, N not-visible, O out-of-play).

**Conclusion:** 116-frame hard-NORMAL AL set built on the real 6/15 game, complementing the FAR
`heat_0615_gaps1` set. Once labeled it gives the first human GT on the detector's actual failure mode
(normal-field discrimination) for a production Reolink game — the highest-value labeling available now.

---

## EXP-BALL-04: 6/15 Irondequoit active-play windows persisted + wired into the active-play filter (2026-06-24)

**Status:** DONE. Additive; did NOT disturb the running curve, `detect_0615.py`, or Mark's `heat_0615_gaps1`
labeling. Scratch lives on the server (`G:\ballresearch\`); only docs are repo-resident.

**Goal:** persist Mark's exact active-play windows for `heat__2026.06.15_vs_Irondequoit_away` in the
canonical per-game store and wire them into the active-play filter so the full far-label rebuild and 6/15's
training data exclude warmup/halftime/post-game.

**Windows (Mark's YouTube timestamps; raw `…-raw.mp4`, 108160 frames @ a *measured* 19.815 fps):**
kickoff 1:36→f1902, halftime 41:36→f49459, half-end 48:53→f58117, game-end 1:28:55→f105714.
ACTIVE PLAY = `[1902,49459) ∪ [58117,105714)` (88.0% of the recording). Recomputed and confirmed against the
container (`av`: `average_rate=19.8149`, `frames=108160`, `duration=5458.5 s`) — matches Mark's frames.

**Where persisted (the EXISTING mechanism — no new format invented):** `G:\ballresearch\play_windows.json`,
the canonical active-play store for 2026 games (which have no `manifest.db`). It is consumed by
`gamedata_sources.play_windows()` (the standard per-game accessor: `manifest.db` human `game_phases` for
2024/25 → falls back to this JSON for 2026), and by the research training scripts. Entry keyed **`guzzetta__2026.06.15_vs_Irondequoit`** — the detections-archive dir convention all
existing entries use (Heat archives carry the legacy `guzzetta__` prefix; the registry id is
`heat__…`). Schema matches existing GT entries: `{fps, start, half_start, half_end, end, windows:[[a,b],…]}`.

**fps deviation (documented, intentional):** existing 2026 entries store frames as `seconds × 20` (an integer
`FPS=20` proxy in `add_play_windows.py`). 6/15's raw video is genuinely 19.815 fps, so its windows are stored
at the **true fps** (verified above). These raw-frame indices equal the archive global-frame space (concat of
the 19 segments), so they line up with the `iter_run.py` consumer's `base+f` global index without conversion.

**Wiring:**
1. **Far-label builders** `build_0615_set.py` (full) + `build_0615_set_partial.py` (partial): added an
   AUTHORITATIVE window gate — `active &= {f : inplay(f)}`, reading the windows from the canonical
   `play_windows.json`; any frame outside Mark's windows is hard-excluded. Builders compile clean; NOT re-run (Mark
   is labeling the partial set — the full rebuild waits for `detect_0615.py` to finish).
2. **Training scripts:** no code change needed; they read `play_windows.json` by exact key.

**Verification (read-only; nothing perturbed):**
- Dry-run `inplay()` on the requested indices: f1000 excluded, f5000 included, f52000 (halftime) excluded,
  f70000 included, f106000 excluded — all PASS. Boundaries half-open as specified (1902 in / 49459 out /
  58117 in / 105714 out).
- All three protected processes alive after the work: orchestrator (PID 3620), iter_run/curve (15576),
  detect_0615 (3628); detect_progress advanced 25980→27980; `curve_gpu.flag=2` unchanged.

**Conclusion:** 6/15's active play is now canonical and consumed by the existing filter with one source of
truth. The full `heat_0615_gaps1` rebuild will exclude non-active frames with no further changes. Backups: `play_windows.json.bak_0615_*`, `build_0615_set*.py.bak_winsgate_*`.

---

## EXP-BALL-03: Make the curve's NORMAL eval honest — human normal-play GT (2026-06-24)

**Status:** investigation DONE + fix wired + new human-label set built and served (awaiting Mark's clicks).
Scratch lives in `G:\ballresearch\<run>\` (NOT in repo). Does NOT disturb the running corrected curve.

**Problem (carried from EXP-BALL-02):** the curve's NORMAL split is confounded. NORMAL GT =
confident reference-model detections near the app viewport (**no on-field test**); of 283 such "normal" balls
**128 (45%) are off-field and/or outside the eroded eval band-mask** (EXP-BALL-02; an earlier version of
this entry said "120 (42%) inside the field polygon", which conflicts with that count) → the detector is
structurally unable to fire on ~45% of
"normal" targets and the NORMAL ceiling is capped ~0.55 regardless of model quality. So the NORMAL number
is partly an artifact, not a real weakness. (HARD/far split is clean — 236 human far-label frames, ≈92%
in-mask — and trustworthy: detector R15 ≈ 0.39 vs the app viewport 0.11; the reference model's raw detections score 0.411 there, EXP-BALL-08.)

**Question for this session:** can Mark's EXISTING hand-labels stand in as honest continuous NORMAL-play GT,
or is a NEW label set needed?

**Method:**
1. Inspected all `spc_clip1..5` + `spc_diverge` labels.json/manifests. They ARE dense + continuous
   (1 label every 4 source frames = ~5 fps, `ball` + `not_visible` actions, human-clicked), so they look
   like good GT — BUT the ball positions are all in the **far third** (y 104–604 of a 2160-tall frame;
   the far-label tool targets the balls the reference model loses). Vision-verified (saved+Read PNGs with the
   labeled ball + polygon drawn) 3/3 sampled frames — spc_clip2 f8435, spc_clip3 f9019, spc_clip4 f10909
   — every one is a small **far ball** near the far touchline / far goal, NOT a near/mid-field normal ball.
   The curve already ingests these as the HARD split (236 in-window frames, all from spc_clip2/3/4 +
   spc_diverge). **There is NO human GT for near/normal-play balls anywhere.**
2. Therefore: **a genuinely new normal-play set IS needed** (fork B). The existing labels correctly serve
   HARD; the NORMAL split has no honest human GT to use.

**Action taken:**
- **Built a new human-label set `spc_normal1`** with the SAME canonical tool that made `spc_clip*`
  (`G:\ballresearch\farlabel_clip.py`, full-frame strips + manifest the running annotation server serves
  from `D:\training_data\far_label\`). Stretch = **Spencerport frames 9460–10020** (sample=4 → 141 frames)
  — a continuous active-play segment INSIDE the curve's eval window [7900,11500], in the clean gap between
  spc_clip3 (ends 9447) and spc_clip4 (starts 10909), full app viewport coverage (camera pans the
  whole field, vp_x 2134–7024), so the stretch was expected to be near/mid-field normal play (EXP-BALL-08: the labelled balls turned out
  to be far-third only). URL for Mark:
  `https://<annotation-server>/static/far-label.html?set=spc_normal1`. Verified
  `GET /api/far-label/spc_normal1` → 200 with 141 frames on the live server (PID 7520, jared clone).
- **Wired the NORMAL split to prefer human `spc_normal*` labels** in `iter_run.py` AND `reeval_clean.py`
  (server scratch): HARD ingestion now excludes `spc_normal*`; NORMAL GT uses human `spc_normal*` labels
  when present, else falls back to the old reference-derived proxy (so the running curve is NOT broken before
  Mark labels). The orchestrator launches a fresh `iter_run.py` per N, so the moment `spc_normal1` is
  labeled, the next N (and any `reeval_clean.py` re-run) reports an HONEST NORMAL number with no further
  code change.

**Result:** Fork = **B (new labels needed)**. New normal-play eval set `spc_normal1` (141 frames) built and
served; NORMAL eval wiring made human-GT-first with graceful fallback. Once Mark labels the 141 frames the
curve's NORMAL R15 becomes interpretable for the first time and the venue-diversity question (does NORMAL
R15 rise with N?) can be answered honestly.

**Conclusion:** The `spc_clip*` "Spencerport human labels" are FAR-ball GT (correctly HARD), not normal-play
GT — confirmed by vision + the y-distribution. The honest NORMAL fix is one new ~141-frame human pass on a
near/mid-field stretch, not re-using existing labels. NORMAL numbers stay non-interpretable until then.

---

## EXP-BALL-02: Corrected data-scaling / venue-diversity curve (2026-06-24)

**Status:** corrected curve RE-LAUNCHED and running (server GTX 1060). Prior `curve.jsonl` (N=1..16,
6/19–6/23) is **INVALID** — see method. Scratch: `G:\ballresearch\<run>\` (NOT in repo).

**Hypothesis (carried from the reference-label plan + the prior "normal-play gap" finding):** the reference-label
detector wins big on far/hard balls but collapses on normal play; the open question is whether the
normal-play bottleneck is **venue diversity** (more games/venues) vs capacity/quantity. The curve
trains HeatmapNet (base24, no-aug, fixed 30k-step budget so only DATA DIVERSITY varies) on N = 1,2,4,8,16
archived reference-labelled games and evals in **meters** on the held-out Spencerport stretch (frames
7900–11500), split HARD (human far labels) vs NORMAL, vs the reference-model baseline.

**Method / what was found this session:**
1. **Verified the *previous* session's polygon fix is real:** `resolve_polygon()` (canonical
   `gamedata.polygon(gd.resolve(gid))` → v4_fields date+opp → manifest.db) resolves **16/16** archived
   games (15 via gamedata, 1 via v4_fields). The old fuzzy date+opp resolver matched only ~4 (archive
   games are named `guzzetta__*`/`flash__*`; polygon dirs are `heat__*`).
2. **BUT discovered a SECOND, independent bug that invalidated the entire `curve.jsonl`:** the curve
   rows N=1..16 were produced by an **older `iter_run.py`** (run 6/23 06:44, before the fix finished at
   6/23 21:24). Its run logs show 12/16 games hit `"NO polygon … skip"` and **N=16 actually trained on
   only 4 games** (`train roots (4 games)`, 44 segment-games, 20,303 labels). So every "data-scaling"
   point trained on ~4 games regardless of N — the curve was flat **by construction**, not because
   venue diversity doesn't help. `"NO polygon … skip"` does not even exist in the current code.
3. **DRYRUN of the CURRENT `iter_run.py` on all 16 games → resolves 16/16, 140 segment-games, 52,367
   labels** (+992 human overrides, 94,215 hard-negative false-fires). Confirmed the fix end-to-end
   before relaunch.
4. **Found the NORMAL-split eval is confounded** (the headline metric was partly an artifact): the
   curve's NORMAL GT = confident reference-model detections near the app viewport —
   **no on-field test.** Of 283 normal GT balls, **128 (45%) are off-field and/or fall
   outside the eroded eval band-mask** (cluster at the far-right sideline corner, x 6826–7430). So the
   detector is structurally unable to fire on ~45% of "normal" targets → ceiling capped at ~0.55,
   independent of model quality. HARD (human) GT is clean (92% in-mask) and trustworthy.

**Result:** Prior curve quarantined to `curve.jsonl.buggy4games_20260624_081941`. Corrected curve
relaunched 2026-06-24 08:19 via the detached orchestrator; N=1 confirmed training (GPU 27–72% util,
loss 0.012 @ step 2k). HARD numbers from the buggy curve already show the **real, trustworthy** signal:
detector R15 ≈ 0.39 vs **the app viewport 0.11** on hard/far balls — our detector beats the app's framing there (the reference model's raw detections score 0.411, EXP-BALL-08). NORMAL
numbers from the buggy curve are NOT interpretable (4-game training + confounded GT).

**Conclusion:** The venue-diversity question is **still open** — it was never honestly tested (curve
trained on 4 games). The corrected 16-game curve will answer it. Separately, the NORMAL eval must use a
**clean on-field + in-band GT** before its numbers mean anything (a CPU re-eval harness, `clean_eval.py`,
quantifies the artifact: raw_normal vs clean_normal=155). Two distinct bugs (fuzzy resolver; stale
binary) silently gutted the curve — re-verify game-count from the run log (`train roots (N games)`),
never trust the curve row alone.

---

## EXP-008: Field-boundary model pipeline (2026-06-11)

**Hypothesis:** A small in-house CNN can predict the 10-point field polygon closely enough — IoU ≥ 0.90 vs the reference labels, gate agreement ≥ 90%, per-point error ≤ ~8px in 768×384 — to serve as a drop-in ONNX for the field step.
**Training labels:** labels from a reference model over Reolink footage. **Model:** ResNet18 dual-head, placement split, heavy augmentation; exported to ONNX with the field step's I/O signature (parity checked). Corpus: ~33 Reolink games (7680×2160) from `D:/soccer-cam-storage`, ~9 venues, Heat-heavy plus a few Flash; Dahua footage excluded.
**Result (2026-06-12, GPU server):** 1,000 labels from a reference model over 21 Reolink games → 8 placement clusters (1 Flash + 7 Heat), split train=688 / val=66 / test=246. ResNet18, early-stopped epoch 87 (best epoch 72, val pixel error 15.1 px ≈ 2% of 768 width). Held-out **test** (davis + hilton): overall IoU 0.64, gate-agree 0.84 — but per-cluster: **davis_park IoU 0.79**, **hilton_high_school IoU 0.32**. Export parity vs the reference labels on representative frames: **IoU 0.936, gate-agree 1.00**, mean per-point delta 20.6 px; drop-in through unmodified `field_detector.py` verified (20/20), checkpoint-vs-ONNX deviation 0.25 px.
**Conclusion:** Works on normal grass venues (davis 0.79, representative-frame parity 0.94) — a viable v1 drop-in. The 0.90 bar is not met *overall* because hilton_high_school is an **American-football turf field** (yard lines, glare) where the reference labels themselves are unreliable (mean_score 0.43, zero gate-pass frames) — out-of-distribution, not a model defect. Per-point: near-center (pt 2) best (9.7 px), intermediates/corners worst (pt 1: 32.9 px). Next: exclude football-field venues or add human-corrected labels for anomalous venues; more venues would raise the floor. Winning backbone: resnet18. (Later status: the v2 field model was trained on labels from a reference model; it is not open-released, and v3 — human-set polygons only — replaces it.)
**Artifacts:** under `F:/training_checkpoints/field_outline/`, run `training/runs/field_kpts_v1/`.
**Code:** `training/field_outline/`, `training/cli/*_field_outline.py`

## EXP-007: Game phase detection from multi-ball patterns (2026-03-30)

**Hypothesis:** Warmup/halftime/postgame have multiple scattered ball detections; active play has a single ball trajectory.
**Method:** `game_phase_detector.py` — 30-second rolling windows, count frames with >3 concurrent detections spread >500px apart. Phase transitions at multi-ball/single-ball boundaries.
**Result:** Generated manifests for 9 games. Most games show clear warmup→first_half→halftime→second_half→postgame progression.
**Conclusion:** Works for standard games. FAILS for tournaments — sub-game breaks detected as single long halftime. Multi-game recordings need per-sub-game phase detection.
**Data:** `F:/training_data/game_manifests/{game_id}.json`

## EXP-006: Far-field gap detection across all rows (2026-03-30)

**Hypothesis:** ONNX trajectory gaps (missing detections between linked positions) exist in r1/r2 too, not just r0.
**Method:** `exp_allrow_gaps.py` — trajectory linking + gap detection on all tile rows.
**Result:** 19,239 gaps total. r0: 6,967, r1: 9,491, r2: 2,781. r1 has the most gaps.
**Conclusion:** Gap filling should target all rows, not just far-field. r1 (mid-field) is the biggest opportunity.
**Data:** `F:/training_data/experiments/exp_allrow_gaps.json`
**Code:** `training/experiments/exp_allrow_gaps.py`

## EXP-005: Targeted frame diff at gap positions (2026-03-29)

**Hypothesis:** Frame differencing at ONNX gap positions (where ball should be but wasn't detected) will find missed balls with fewer false positives than blind frame diff.
**Method:** `exp3b_fullscale.py` — seek to each gap frame in video, extract small region around predicted position, check for motion blob matching ball size/circularity.
**Result:** 4,570 verified motion candidates, 1,565 high-confidence (size 15-200px², circularity >0.5, on-field).
**Conclusion:** Gap-guided targeting dramatically reduces false positives vs blind frame diff. 797 Sonnet-verified as real balls.
**Code:** `training/experiments/exp3b_fullscale.py`

## EXP-004: ONNX trajectory gap mining (2026-03-29)

**Hypothesis:** When ONNX detects a ball in r0 in frames N and N+2 but not N+1, the ball is likely still there in N+1 — the model just missed it.
**Method:** `exp1_onnx_gaps.py` — gap mining on the r0 labels (labels from a reference model).
**Result:** 11,425 gap candidates across 9 games (avg 1,269/game).
**Conclusion:** Gaps are real and frequent. Most gaps are 1-3 frames — brief occlusions or model uncertainty.
**Data:** `F:/training_data/experiments/exp1_onnx_gaps.json`
**Code:** `training/experiments/exp1_onnx_gaps.py`

## EXP-003: Blind frame differencing for small balls (2026-03-28)

**Hypothesis:** Motion-based detection (frame differencing) can find small balls that ONNX misses at far-field distances.
**Method:** `frame_diff_detector.py` — compute frame diff on r0 tiles, filter by circularity >0.5 and area 15-300px², link into trajectories (min 3 frames, path >30px).
**Result:** 31,000 "moving" trajectories in 200 frames — overwhelmingly player motion, not balls.
**Conclusion:** FAILED as standalone approach. Player motion dominates. Needs: (1) player mask subtraction, (2) ONNX gap guidance to focus search, (3) tighter circularity/size filters.
**Follow-up:** EXP-005 used gap-guided targeting and succeeded.
**Code:** `training/data_prep/frame_diff_detector.py`

## EXP-002: Sonnet Vision QA for label quality (2026-03-27)

**Hypothesis:** Sonnet can reliably verify whether a tile crop contains a soccer ball.
**Method:** `label_qa_prep.py` generates 3x2 composite grids of tile crops. Sonnet classifies each as BALL/NOT_BALL. Batched at ~100/hr to stay within budget.
**Result:** 4,042 positive tiles reviewed: 33.4% true positive, 29% false positive. 4,333 negative tiles: 0.6% false negative rate.
**Conclusion:** Sonnet is excellent at confirming negatives (99.4% accuracy) and good at catching false positives. Positions r1_c5, r1_c6, r2_c4 have highest FP rates (sun glare, poor detection).
**Data:** `F:/training_data/label_qa/report.json`

## EXP-001: Tracker parameter sweep (2026-03-25)

**Hypothesis:** Optimal Kalman filter parameters for ball tracking can be found via systematic sweep.
**Method:** `review_packets/tracking_lab/experiment_log.md` — sweep gate distance (50-500px), max_miss frames (10-120), process noise, on one game segment.
**Result:** Best: gate=300, max_miss=90 achieved 95.2% coverage (frames with tracked ball / total frames).
**Conclusion:** Large gate + high persistence works for panoramic view where ball can move fast between frames. Prediction quality matters more than tight gating.
**Data:** `review_packets/tracking_lab/experiment_log.md`

## EXP-000: Label filtering heuristics (2026-03-22)

**What:** the March bootstrap labels (labels from a reference model) were cleaned of obvious false
detections before training.
**Result:** 759K → 462K detections kept (568K → 488K label files).

## EXP-PHASE-17: human-confirmed truncation re-run (NTFY overload) (2026-07-02)

**Goal (Mark):** truncation is undetectable from signals (no reliable schedule; field-dip / block-
onset / asym all overlap real vs truncated — see EXP-PHASE-16 follow-up), so capture the one bit the
human knows via a context-answerable NTFY tap, then re-run detection with it. NTFY allows **3 action
buttons** (verified against docs.ntfy.sh: "up to three user actions"); the game-start ping already
uses all 3 (Yes/No/Not-a-Game), so **overload "Yes" on the 0:00 question = "game already in progress"
= truncated_start** (no 4th button needed).

**Detector change:** `fuse_phases(..., truncated_start=, truncated_end=)` + `detect_phases(...)`
passthrough. A truncated recording's game body IS the whole file, so truncation forces
`localize=False` (no game-block localization past a missing edge) and pins the missing boundary to the
file edge: `truncated_start` → KO=0 (+ `ko_trustworthy=True`, human-confirmed), `truncated_end` →
END=dur. HT/2H (and the un-truncated edge) stay `_fuse_core`-detected. Non-truncated path is
byte-identical (defaults False; fixtures assert `times` only — 10/10 green).

**Validated on the box (cached combined signals + human GT):**
- 06.06-Fairport (trunc-start): baseline KO **5:23** → **0:00** (exact); HT −2s, END −4s.
- 05.09 (trunc-start): baseline HT **43:38 / +9min garbage**, 2H 46:51 → truncated **HT 34:07 (−4s),
  2H 43:38 (+0s)**, KO 0:00 — the false localized block had wrecked HT/2H; localize=False fixes it.
- West Seneca (trunc-end): END **59:22 (−332s)** → **64:50 (−5s)** (pinned to file end).
- Residual per-game misses (05.09 END −853s, 06.06 2H −31s) are pre-existing detection issues, not
  the truncation logic.

**Wiring (landed):** `game_start_task` overloads the 00:00 "Yes" ("Already started" label +
truncation-framed question) -> `phase_game_start.resolve_truncated_start`: trim at 0 + re-run
`detect_phases(truncated_start=True)` + persist + best-effort TTT re-push. The re-run recomputes
signals (~min); a follow-up can cache the phase_detect-step signals for an instant re-fuse.
**Still to do:** a "still playing" END-task tap for `truncated_end`, and a truncated toggle in the T2
app for the confident-but-truncated games that never get the walk (05.09 / 06.06-Fairport).

---

## EXP-STITCH-01: class-agnostic seam echo — grey fails, chroma works, automation does not yet (2026-08-19)

**Goal (Mark):** an operator "Auto" button measuring the stitch misregistration
from *whatever* is at the seam — person, car, chair, field marking — with no
detector for any object class.

**Instrument validated first.** Synthetic `a`=0.5, `d`=18 injected into real
grass from the GT frames is recovered at the correct lag in 6/6 bands, 0.23–0.57
vs clean-control 0.03–0.09.

**Grey-level echo — negative, fails its null:**
- GT frame 1104 (ball at x=3846 visibly doubled, required 17–19 px): full-height
  band×lag map at the seam statistically identical to ±400 controls (0.03–0.06,
  scattered lags). A tight window **on the doubled ball** reads 0.029–0.058 vs
  controls 0.049–0.076.
- Motion-isolated (temporal-median) variants: seam z = +0.04 vs controls.
  Blob-restricted ACF gives a systematic lag 9–11 everywhere — it measures blob
  **width**.
- 40 archived frames, many placements: seam median +0.050/p90 +0.095 vs control
  median +0.039/p90 +0.074 → **seam ÷ control p90 = 0.68**. The one 10× outlier
  is **two players standing 16 px apart**, confirmed by eye.

**Chroma — positive.** Excluding L (mown grass is a luminance texture), target
vs grass separates **9.7–13.3×**, and vs worst foreground grass **6.6–8.7×**
(with L: 3.9× and 1.35×). Frame 1104's chroma profile shows two lobes, ~45 at
−14 px and ~33 at +3 px with a dip between → separation ~17 px, ratio ~0.45.
Two-copy fit on those rows: **d = 18.0, gain 1.99**, against gain 1.14/1.19 for
frames 1088/1120 and 1.06–1.12 for four control corridors. `a` is predicted from
geometry (`a_pred` = 0.086 for the 1088 ball), making those refusals geometric.

**Automation — not yet reliable.** Chroma ranking prefers a walking person over
the ball on frame 1104; its bands vote 21–35 px, several pinned at the `D_MAX`
grid edge, and a loose gate published the median **25.5 px against 17–19**. The
disagreement is physical — the mesh nulls the ground plane, so disparity scales
with height, and a walking figure disagrees with itself.

**Shipped:** `vpe/seam_echo.py` + `POST /stitch/auto`, proposing or refusing,
never applying; null baked into `measure()` (0/325 control candidates accepted
vs 12–18 at the seam on the same archive frames); chroma reported per candidate.
Every hand-verified case refuses and says what would fix it: a flat single-height
target. Full write-up: `reolink-duo3-tweaks/docs/STITCH_CALIBRATION.md` §15.


---

## EXP-STITCH-02: seam echo withdrawn at scale - it measures a step edge (2026-08-19)

**What was tested:** the shipped `vpe/seam_echo.py` (chromatic candidate selection + two-copy fit on
the Lab-chroma profile, `a` predicted from geometry), run unmodified over the archive.

**Acceptance tests - failed:**

| frame | required | reported |
|---|---|---|
| 1104 (+6 px, real 18 px ghost) | 17-19 px | **33.0 px, published** |
| 1088 (+106 px) | ~0 / refuse | void |
| 1120 (-51 px) | ~0 / refuse | void |

**Null at scale** - 7,688 frames, 46,088 seam candidates, 90,609 controls, 28 games: seam acceptance
7.4% vs control 6.3% (**1.18x**, against the module's own `NULL_MARGIN` of 3.0). `ctl-1200` accepts
more often than the seam. d-histogram overlap 0.85; seam/control median d 31/30 px, unchanged after
matching on colour decile and row band. 96 gate settings swept, none both quiet off-seam and correct
on it.

**Mechanism:** a step edge (shirt against grass) is fitted better by two lobes than by one, so `gain`
rises on precisely the objects the chromatic gate finds best - `gain` is anti-correlated with truth
here. On f1104 all three accepted candidates were a walking player's torso/shorts/leg 37-47 px from
the seam; the ball's band ranked 15th chromatically and `max_fits=10` never fitted it. Forced onto
the ball, the fit returns d=1.

**Agreement inverts and cannot be the criterion:** within-track IQR median 1.0 px / 74% <=1 px at
*controls* vs 2.0 px / 38% at the seam. The steadiest landmark in the corpus is a control reading
d=35.0 px with IQR 0.0 over 25 looks, where truth is 0.

**Own-code flaw worth keeping:** the null guard `if ctl_ok and seam_rate < NULL_MARGIN * ctl_rate`
is skipped entirely when the controls accept nothing, which is common on a single frame - inert at
exactly the sample size the button uses, and the reason single-frame and scale runs disagreed. A null
a small sample can switch off is not a null.

**Outcome:** `/stitch/auto` is diagnostics only. `measure()` always returns `verdict="withdrawn"`
and `anchors_from_measurement` raises unconditionally; the UI has no adopt control. Colour gating was
necessary but insufficient - a fix must discriminate a **ghost** from a **step**, which is new work
with its own acceptance bar. Shards: `F:/archive/duo3_stitch/harvest/report_shards_dense/` (78
`.npz`). Full write-up: `reolink-duo3-tweaks/docs/STITCH_CALIBRATION.md` section 15.5.
