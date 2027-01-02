# Estimating a field's size from the recording

State on 2027-01-01: research. The product does not use it, and nothing waits for it
(`docs/FIELD_AND_GAMES.md`, part 1). **No accuracy is claimed: no recorded game has a measured field.**

Results from real recordings are given here only as ranges. The games, points and tables are kept
outside the public repo. Everything that can be shown on made-up cameras is in
`tests/test_field_size_from_people.py`.

## The question

Can length and width both be had to within about 10%?

- **Length: possible, not shown.** It needs both near corners to about half a degree, the height of the
  lens to a few percent, and the true angle of the lens to about half a percent. The last is not known yet.
- **Width: not reliably.** From the length and the usual shape it is within 10% for about 6 fields in 10,
  even when the length is exactly right.
- **Both: about half of all fields at best**, against about 1 in 5 for always taking 95 x 60 m.

## How it works

1. People are about equally tall all over the field. The tilt of the camera is the one at which
   their boxes come out equally tall in every part of the picture.
2. With the tilt, every point on the ground has a place, in camera heights.
3. One known length turns that into metres. The best is the height of the lens. Without it, a
   player's box is taken as 1.55 m, which is an assumption.
4. The distance between the near corners is the length. The usual shape gives the width.

Tool: `training/cli/field_size_from_people.py`.

## Length: the near touchline

Made-up camera, 95 m field, lens 4 m up and 5 m behind the line. Error of the length from each cause:

| Cause | Error of the length |
| --- | --- |
| One corner half a degree off | 3 to 4% |
| One corner one degree off | 6 to 10% |
| Both corners one degree off the same way | 12 to 20% |
| Lens angle 1% off (178.2 or 181.8 instead of 180 degrees) | 6 to 7% |
| Height of the lens 10% off | 10% |
| Tilt forwards or sideways half a degree off | 1% |
| Only half of the line seen, tilt sideways half a degree off | 9 to 11% |

Half a degree is 21 pixels in a picture 7,680 wide. The corners are 80 degrees and more to the side,
which is why so little counts for so much. A shorter field is a little easier.

**The lens angle is the weak point.** The product takes it as 180 degrees. In three recordings a lens 3%
wider would make the near touchline 15 to 29% longer. In two of them the way from goal to goal comes out 30%
longer than the touchline, though they should be equal; a wider lens narrows that gap, but then the goals
fit worse. So either the lens or the idea of flat ground is off, and it is not known which.

## Can the corners be found automatically?

- **The detected outline: not well enough.** Its near corners were 1 to 8 degrees off in three recordings.
- **Following the painted line: sometimes.** On a picture with the players averaged away, the fitted line
  passed within 1 degree of every corner. Following its paint outwards found 3 of 5 visible corners within
  0.4 degrees. The other two stopped more than 10 degrees short, at shadows and people. Both corners were
  found in one recording of three. It was adjusted on these same recordings, so new ones will do worse.
- **The edge of the picture: no.** It only says that a corner beyond it can't be seen.
- **A person's corrected outline: should do,** if the corners are placed on an enlarged picture. How
  exactly people place them has not been measured.

## Width: from the usual shape

Age group gives the format, and the format a range. Published sizes, in yards:

| Format | U.S. Soccer, length x width | The FA, recommended |
| --- | --- | --- |
| 4v4 (U7-U8); 5v5 in England | 25-35 x 15-25 | 40 x 30 |
| 7v7 (U9-U10) | 55-65 x 35-45 | 60 x 40 |
| 9v9 (U11-U12) | 70-80 x 45-55 | 80 x 50 |
| 11v11 (U13 and older) | 100-130 x 50-100 (Laws of the Game) | 90 x 55, 100 x 60, 110 x 70 |

The recommended shapes are all close to 1.5 or 1.6 long for 1 wide. Real fields vary more. In 2,680
soccer pitches mapped in six US cities (OpenStreetMap, January 2027; cities chosen away from any recorded
game), the width taken from the exact length with the usual shape of that length:

| Length | Usual shape | Width within 10% | Within 15% | 9 in 10 within |
| --- | --- | --- | --- | --- |
| 20-45 m | 1.5 | 57% | 74% | 30% |
| 45-62 m | 1.5 | 64% | 79% | 27% |
| 62-78 m | 1.6 | 60% | 75% | 25% |
| 78-90 m | 1.73 | 48% | 67% | 33% |
| 90-125 m | 1.67 | 63% | 80% | 21% |

The maps have errors of their own, and some show the turf and not the lines, so the true spread is
probably somewhat smaller. Knowing the age group as well as the length adds little: the length already
tells the format.

**All errors together**, drawn at random over those pitches, with the lens angle taken as right:

| | Length within 10% | Width within 10% | Both |
| --- | --- | --- | --- |
| Corners to 0.3 degrees, height of the lens to 3% | 92% | 55% | 52% |
| Corners to 0.3 degrees, height from the players, 8% | 71% | 49% | 40% |
| Corners to 1 degree, height of the lens to 3% | 46% | 38% | 26% |
| Always 95 x 60 m | 30% | 28% | 18% |

The width could also be read from the picture, but half a degree of tilt changes it by 12 to 23%, and no
single tilt fits all of the field.

## When it should decline

It keeps the assumed full size, and says why, when:

1. too few people were seen to give the tilt;
2. a near corner was not seen: outside the picture, hidden, or only known from the detected outline;
3. the length is outside 18-125 m;
4. with a known height of the lens, players would be under 1.2 or over 1.9 m tall;
5. the touchline and the way from goal to goal differ by more than 15%, when the goals are known;
6. the length is 81 m or more: that can't be told from full size well enough to be worth changing.

`why_decline` in the tool. The limits are judgment, not fitted. By these rules it would decline in all
three recordings with read points.

## What follows

- **The first real check** is a field measured on the day: near touchline, width, height of the lens.
  A measured touchline also gives the lens angle. That belongs to the camera, so it then counts for every
  recording made with it.
- If the lens angle turns out right or can be corrected: near corners from the painted line, confirmed or
  moved by the person on the field outline page.
- For the width, asking stays better than guessing. One number from a person is worth more than all of this.
- If it is ever connected, it comes after everything a person said and after a set format, it never blocks,
  and the Status page calls it an estimate. It changes how the ball is followed, so it needs the tracker's
  before and after counts first.

## Other findings

- Players, centre circle and goal height agree within 14% on how high the lens was, in three recordings.
  The owner's stated normal height did not fit those three.
- Towards the sides of a panorama people lean. Taking heads to be straight above feet made the length 5 to
  8% too long on made-up cameras.
- Making the centre circle round needs another tilt than the goals do. A field that is higher in the middle
  did not explain it, but that fit was not stable enough to rule it out.
- Indoors, tilt from upright edges read by eye was not usable.

## Sources

- U.S. Soccer, Player Development Initiatives (4v4, 7v7, 9v9 field sizes):
  <https://www.azsoccerassociation.org/wp-content/uploads/sites/186/2024/08/US-Soccer-Player-Development-Initiatives-PDI.pdf>
- U.S. Soccer, game formats by age: <https://www.ussoccer.com/us-way/player-development/game/game-formats>
- The FA Handbook 2025-26, section 38, goalpost and pitch sizes:
  <https://www.thefa.com/-/media/files/thefaportal/governance-docs/rules-of-the-association/2025-26/38---goalpost-and-pitch-sizes-and-line-marking.ashx>
- Laws of the Game, Law 1 (11v11: 90-120 x 45-90 m): <https://www.theifab.com/laws/latest/the-field-of-play/>
- Mapped pitches: © OpenStreetMap contributors, <https://www.openstreetmap.org/copyright>
