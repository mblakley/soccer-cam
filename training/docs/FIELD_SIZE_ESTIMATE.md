# Estimating a field's size from the recording

State on 2027-01-01: research. The product does not use it, and nothing waits for it
(`docs/FIELD_AND_GAMES.md`, part 1). **No accuracy is claimed: no recorded game has a measured field.**

## The question

Can the size be worked out to within a few yards, from how far away the lines are and how big the
players and goals look?

**The near touchline: perhaps, to about 10%, if its corners are right. The width: no, not with what
we have.**

## How it works

1. People are about equally tall all over the field. The tilt of the camera is the one at which
   their boxes come out equally tall in every part of the picture.
2. With the tilt, every point on the ground has a place, in camera heights.
3. One known length turns that into metres. The best is the height of the lens. Without it, a
   player's box is taken as 1.55 m, which is an assumption.

Tool: `training/cli/field_size_from_people.py`. Too few people gives no answer.

## Known camera heights

From the owner, 2027-01-01: the tripod's normal height is **16 ft (4.88 m)**. The indoor recordings
of 2027-01-01 were made at **about 12 ft (3.66 m)**. Older games may have been filmed at other heights.

All lengths grow in step with the height. One foot wrong is 6% at 16 ft and 8% at 12 ft; two feet are
13% and 17%. The height says nothing about the tilt or about the shape of the field.

## Results

Five development games. In three, the corners, halfway line, centre circle and goals were also read by
eye (`field_size_points.json`). Code 53d7de3a, clean; every fifth look; input hashes below.

**How high the camera was**, by rulers that do not depend on each other except for the tilt:

| Game | People 1.55 m | Circle 18.3 m | Goals 2.44 m high | In feet | Goals 7.32 m wide |
| --- | --- | --- | --- | --- | --- |
| 05.28 | 3.96 m | 3.72 m | 4.24 m | 12-14 | 3.46, 3.80 m |
| 05.30 | 3.08 m | 2.82 m | 2.98 m | 9-10 | 1.96, 2.35 m |
| 06.07 | 3.73 m | 3.54 m | 3.46 m | 11-12 | 2.33, 2.31 m |

The first three agree within 14%. None of these games was filmed from 16 ft: players' boxes would be
1.9 to 2.5 m tall. Taking 16 ft for them would make the fields 23 to 58% too long.

**The size in metres**, with people as the ruler. In brackets: the tilt half a degree lower and higher.

| Game | Near touchline, by eye | Near touchline, detected outline | Width, by eye | Goal to goal |
| --- | --- | --- | --- | --- |
| 05.28 | 87 (88-86) | 88 | 51 (59-45) | 90 (98-83) |
| 05.30 | 70 (71-70) | 126 | 54 (66-46) | 92 (105-83) |
| 06.07 | 80 (80-79) | 103 | 72 (89-61) | 103 (117-93) |
| 06.06 | not read | 87 | 51 (62-43), outline | not read |
| 06.15 | not read | 105 | 119 (166-92), outline | not read |

On 05.30 chairs hide the right corner, so the near touchline is twice its left half.

## What limits it

- **The outline's near corners.** On 06.07 the detected near right corner is 7.7 degrees from the corner
  flag, on 05.28 both are 4 to 5 degrees off. The corners are at the edge of the picture, where a degree
  is many metres. The detected outline makes two of the three touchlines 30 and 79% longer.
- **The tilt, for everything far away.** Half a degree changes the near touchline by 1% and the width by
  12 to 23%.
- **The model of flat ground and an ideal lens.** The way from goal to goal should equal the touchline. It
  does on 05.28 and is 30% longer in the other two. Goals come out too wide. A tilt half a degree higher
  brings the circle to 18.0, 18.2 and 17.7 m; but making the circle round needs a tilt 0.8 to 1.6 degrees
  lower, and then the goals are 45 to 87% too wide. So no one tilt fits all of the field. Fitting the lens
  to the marks gave the ideal lens back (width 0.999). A field that is higher in the middle did not
  explain it either, but that fit was not stable enough to rule it out. (The round circle, the lens and the
  raised middle were checked with one-off scripts on the same points, not with the tool.)
- **The height of a person's box.** It moves every length in step. Its true value is not known.

**Indoors** (2027-01-01) there were no person boxes. Tilt from upright edges read by eye, with the lens at
12 ft, made the same kind of goal 2.8 m high in one recording and 2.0 m in the other. That is not usable.

## What follows

- It stays out of the product for now. Full size, said openly and easy to correct, is safer than a
  width that can be 20% off and a touchline that depends on corners the detector misses.
- **What would settle it:** one field with the touchline, the width and the height of the lens measured
  on the day. The near touchline is the most useful of the three.
- Then, in this order: better near corners in the outline; the error of the near touchline against the
  measured one; and only then telling small fields from full ones by it. That needs far less accuracy
  than a few yards, but it has not been tested on a small field.
- If it is ever connected, it comes after everything a person said and after a set format, it never
  blocks, it says "don't know" when people are few or the corners are unsure, and the Status page calls
  it an estimate. It changes how the ball is followed, so it needs the tracker's before and after counts.

## Checks and inputs

On made-up cameras with a known size, tilt came back within 0.2 degrees, the near touchline within 2% and
the width within 6% (`tests/test_field_size_from_people.py`). An earlier version was 5 to 8% too long
there, because it took heads to be straight above feet; towards the sides of a panorama people lean.

An earlier comparison, in which people and circle plus goals agreed within 1%, is void: one fit had been
started from the other's answer.

SHA-256, first 16: `detections.json` 05.28 f44a4bbde44bfb2c, 05.30 389438a248df42c4, 06.06
099a4dc37f235424, 06.07 903b4d0bf35440a8, 06.15 07309f1dc4ccead4; `field_polygon.json` 05.28
042fa4798f908a3b, 05.30 fcc5d56c9258b275, 06.06 bd1aee568844ccc7, 06.07 15303b579ce38aaa, 06.15
39182d206d371e45; `field_size_points.json` a1f8967f10cd09be.
