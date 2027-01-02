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

## The height of the lens

The owner stated the tripod's normal height and the height used for two indoor recordings. Older games may
have been filmed at other heights. Every length grows in step with the height: 10% wrong is 10% in every
length. The height says nothing about the tilt or about the shape of the field.

## Results

Five development games. In three, the corners, halfway line, centre circle and goals were also read by
eye. Code 53d7de3a, clean; every fifth look. The games are named A to E here; which they are, the points and
the input hashes are kept outside the public repo.

**How high the camera was**, by rulers that do not depend on each other except for the tilt:

| Game | People 1.55 m | Circle 18.3 m | Goals 2.44 m high | Goals 7.32 m wide |
| --- | --- | --- | --- | --- |
| A | 3.96 m | 3.72 m | 4.24 m | 3.46, 3.80 m |
| B | 3.08 m | 2.82 m | 2.98 m | 1.96, 2.35 m |
| C | 3.73 m | 3.54 m | 3.46 m | 2.33, 2.31 m |

The first three agree within 14%. None of these games was filmed from the owner's stated normal height: the
players would be far too tall, and the fields too long.

**The size in metres**, with people as the ruler. In brackets: the tilt half a degree lower and higher.

| Game | Near touchline, by eye | Near touchline, detected outline | Width, by eye | Goal to goal |
| --- | --- | --- | --- | --- |
| A | 87 (88-86) | 88 | 51 (59-45) | 90 (98-83) |
| B | 70 (71-70) | 126 | 54 (66-46) | 92 (105-83) |
| C | 80 (80-79) | 103 | 72 (89-61) | 103 (117-93) |
| D | not read | 87 | 51 (62-43), outline | not read |
| E | not read | 105 | 119 (166-92), outline | not read |

On B chairs hide the right corner, so the near touchline is twice its left half.

## What limits it

- **The outline's near corners.** On C the detected near right corner is 7.7 degrees from the corner
  flag, on A both are 4 to 5 degrees off. The corners are at the edge of the picture, where a degree
  is many metres. The detected outline makes two of the three touchlines 30 and 79% longer.
- **The tilt, for everything far away.** Half a degree changes the near touchline by 1% and the width by
  12 to 23%.
- **The model of flat ground and an ideal lens.** The way from goal to goal should equal the touchline. It
  does on A and is 30% longer in the other two. Goals come out too wide. A tilt half a degree higher
  brings the circle to 18.0, 18.2 and 17.7 m; but making the circle round needs a tilt 0.8 to 1.6 degrees
  lower, and then the goals are 45 to 87% too wide. So no one tilt fits all of the field. Fitting the lens
  to the marks gave the ideal lens back (width 0.999). A field that is higher in the middle did not
  explain it either, but that fit was not stable enough to rule it out. (The round circle, the lens and the
  raised middle were checked with one-off scripts on the same points, not with the tool.)
- **The height of a person's box.** It moves every length in step. Its true value is not known.

**Indoors** there were no person boxes. Tilt from upright edges read by eye, with the stated height, made
the same kind of goal 2.8 m high in one recording and 2.0 m in the other. That is not usable.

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
