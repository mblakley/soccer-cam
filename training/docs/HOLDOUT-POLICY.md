# How test games are kept

Adopted on the owner's order to settle one way of holding games out and keep to it. It applies from the day it is committed.

**Every new recording is sealed until the register says otherwise. A sealed game is opened once, to judge a finished version, never to improve one.**

## 1. The register

One private, append-only file. Each line carries the hash of the line before it. It records status changes and uses: who, when, purpose, recording, software version and the authorization. It also records permitted uses while sealed, accidental exposures and findings about where inputs came from.

| status | permitted |
|---|---|
| SEALED | only the list in section 3 |
| MEASUREMENT | counts whose rule was committed first; never a pass verdict; no training; nobody looks at single misses |
| DEVELOPMENT | everything except training |
| TRAINING | everything |

- Status moves only down this table. Looking at one miss of a MEASUREMENT game makes it DEVELOPMENT.
- **Protection and eligibility are two things.** A recording without a line is protected as SEALED. It is not eligible for a verdict until its history has been checked and the result registered.
- An unresolved exposure suspends eligibility until its resolution is documented.
- **Restrictions follow every copy and everything made from a recording:** clips, crops, sound, saved runs, annotations, reports. Joined material takes the most restrictive status among its parts.
- Uses before adoption are judged by the eligibility rules committed at the time. The access rules here apply from adoption.
- Entries are written only on the written word of the owner or of whoever the owner has put in charge, and each entry names it. Authority to write an entry is not authority to spend a unit. Accidental exposures are recorded at once, by whoever finds them, without waiting for a word.
- There is no second list. An experiment may leave out more games for its own purposes; that protects nothing.

## 2. Which games are kept

Populations and eligibility are defined before any game is allocated, from file facts and the team's schedule only, without opening a picture.

- **Unit:** all recordings of one day at one place. A unit is allocated and spent together.
- **Current population:** scheduled outdoor matches on a full-size field, recorded by the current camera at its full picture width. A qualifying full game is at least 60 minutes of recording of a scheduled match.
- A recording that is not a scheduled match belongs to no population and is registered DEVELOPMENT on file facts and the schedule alone, unless it shares a day and place with a match: then it belongs to that unit and takes its protection.
- **Reserve:** with 0 to 5 eligible sealed units, the next eligible arrival stays SEALED. With 6 or more it becomes DEVELOPMENT. After units are spent the reserve fills again. Order is recording start time. A unit is eligible for the reserve only if it contains at least one qualifying full game.
- Six is a stock target. It is not a condition for opening three.
- **A verdict takes the three oldest eligible units,** and in each the first qualifying full game by recording start time. Nothing is substituted by choice.
- **A genuinely new population** with no development material gives its first two units to DEVELOPMENT; then the reserve rule applies. The current population does not qualify for this.

## 3. What is permitted while sealed

This list is complete. Everything else is forbidden. Each use is registered.

1. Copying and integrity checks.
2. Approved operational metadata, never a picture, a position, an outline or a time of play:
   - Outside the tracking pipeline (transfer, storage, combining, trimming as a file operation, upload): the length of a recording, that a stage failed and the type of the error. This may be reported to the product side and repaired.
   - Inside the pipeline (field outline, start time and phases, ball finding and choosing, camera planning, rendering): only whether a film was produced, yes or no. Which step failed and how goes to the register and the owner only, and acting on it needs the owner to spend the unit.
3. Ordinary film production by the installed release, and the owner and the team watching that film.
4. Preparation under section 4.

No research access, no help specific to the game, and no use of observations or feedback to guide development.

- **An exposure that influences development spends the unit.**
- **A problem noticed in the picture or the pipeline of a sealed game is recorded in the register and not passed to development, not even by its kind.** Reproducing it on another game does not undo the influence. If it has to be acted on, the owner spends the unit by saying so.
- Accidental breaches are registered at once.

## 4. Preparation and opening

**Early preparation.** The owner may set and lock playing times and outline early: from the original without sound, from fixed defaults, before seeing, after adoption, the delivered film, any suggestion or any reference output. Earlier exposure is recorded. Preparation authorizes no sampling and no scoring. Inputs not prepared early are made at opening under the same conditions. Watching the delivered film of any of the installed product's engines after adoption, and before the inputs are locked, disqualifies the unit if the viewer is the person who prepares those inputs. Viewing before adoption is judged under section 1, by the rules committed at the time.

**Independent preparation.** When an unresolved exposure concerns only the person who would prepare a unit's evaluation inputs, someone else may prepare them. This holds for every such unit, now and later.

- The preparer has seen no outline, film, reference output, suggestion or result for that day and place. Who they are, and their own statement of what they have and have not seen, is registered before they begin. The preparer is a person, not an agent. The preparer has had no part in developing or evaluating the tracker.
- The preparer sets both the outline and the playing times, from the original without sound, with the frozen instruction and from the fixed defaults.
- The owner gives no guidance, review or correction, and does not choose among preparations. There is one preparation.
- The inputs are locked and registered before any evaluation.
- The original exposure stays on the register and is disclosed with the verdict.
- This cures no exposure that influenced detector development or evaluation choices, and it reopens no exclusion already ruled.

This paragraph was added after adoption. One sealed unit with such an exposure was the reason for it. It was committed before anything further of any sealed unit was opened.

**Before opening,** all of these:

1. The candidate is frozen.
2. It is shown to be ready on a benchmark of spent games. That benchmark is fixed before the candidate is selected, so that leaving hard games out cannot make a candidate look ready.
3. The complete counting and failure rules are committed.
4. The owner says yes to this opening.
5. The units are registered as opened.

**The opening.** The shipped customer workflow runs from the originals alone. There is one count. The result is reported as prescribed, failures and "not decided" included. A unit is spent irrevocably when its opening is registered, even if the run then fails or is abandoned. The units then become MEASUREMENT. They are never used as independent games again. This is stricter than earlier rules that spoke of later reuse in aggregate form.

**An independent estimate of a version that falls short** needs its own authorization and consumes fresh sealed units on the same terms.

**Only the owner authorizes spending by choice.** No authorization restores lost independence.

## 5. Enforcement

- The tools ask one guard before they use a recording or anything made from it. It **stops the program** when no verified register is at hand, when identity or origin cannot be resolved, or when the use is not authorized. No command-line option overrides it.
- **When the register cannot be reached,** the guard may use the last copy whose hash chain it verified. Statuses only move toward less restriction and a recording without a line is sealed, so for a recording an old copy is as strict as the truth or stricter. A folder's name, or something made from several recordings, can be restricted later: for these the copy is not enough. With no verified copy the tool stops. Opening a game and deciding eligibility always need the register itself, because an exposure recorded since may have suspended eligibility.
- The guard covers the tools under `training/`, for recordings and for what is made from them. File facts (sizes, frame counts, times, joining files) need no permission. The product a customer installs does not contain the guard.
- A test fails when a tool opens recordings without the guard.
- Protected material is kept outside ordinary development search paths and agent workspaces, with separate read permission where practical.
- Breaches outside the guard's reach are registered like any other.

Earlier measurement rules and their amendments stay in force.
