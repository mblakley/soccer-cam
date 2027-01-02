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
- Entries are written only on the written word of the owner or of whoever the owner has put in charge, and each entry names it. Authority to write an entry is not authority to spend a unit. Accidental exposures are reported to the writer at once, by whoever finds them, and recorded without waiting for a word.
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

This paragraph was added after adoption. An unresolved exposure affecting one existing sealed unit prompted this provision. It applies equally to every qualifying unit, present and future. It was committed before anything further of any sealed unit was opened.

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

**What the guard does.**

- The tools under `training/` that open a recording ask one guard first, and so do the tools that build training data and those that start a training, except the ones named below. The guard **stops the program** when the register cannot be read and checked, when something it was asked about cannot be placed, or when the use is not authorized. No command-line option overrides it. A worker refuses that job and the labelling server that request; both write it down and go on with the others. A tool that goes through many games may leave a protected one out; the tool says so in its output or its log. The lists of the labelling server leave it out without a word on the page.
- **Placing.** The guard judges what it is asked about: each item of a list, each origin field and every other text of a set's manifest, and what a link leads to. An origin's linked folders are followed even when the file itself is not there, and one that cannot be followed is refused; a path of which nothing is on this computer is judged by its name. Each origin field must name a game by itself, whatever the others say; one that is empty, has another shape than a name or a list of names, or names nothing known is refused. An empty list of games in the manifest's own `version` record is not an origin field. There are two exceptions: an ordinary file name such as the guard's register lists says nothing and needs another origin, and a manifest that declares itself a packet of tiles from many games may carry its folder's name as its game and no video. That exception is given for the shape alone: one of two packet types, the folder's name, a video field that is null, and a game named by every frame. It does not show which tool made the packet. A file that may be a recording must carry its own name or one of the ordinary names.
- **Permits.** Three uses of a protected game can be permitted, each for one recording and one named thing. None implies another. A permit ends when the register ends it or when the status of its recording changes.
  - *Mark:* the owner marks the moments of one set drawn under a committed rule. MEASUREMENT only, and only on the one page that can show a set without anything found before: it shows the moments, their pictures, the pictures up to ten frames before and after each, and the answers a person gave at these moments on that set. Its index, its list and its progress count are cut down in the same way. No other page opens a protected game.
  - *Prepare:* the owner or the registered independent preparer sets one input, the outline or the playing times, under the frozen instruction. SEALED or MEASUREMENT. The page shows nothing that was saved before.
  - *Count:* one aggregate count by one committed rule, without any picture. MEASUREMENT only. The rule named in the permit is the rule the count is asked for, word for word.
- **No register, no use.** Nothing is allowed from a cache. A named computer that cannot reach the register may be given a copy by the writer, by the existing way of handing files over. There the copy is the register. It is only as new as its delivery; a recording is never sent to such a computer without a fresh copy delivered first. Permits do not count there.
- **The chain.** Each computer is given the hash of one line by hand and writes down the last line of every state it has seen; when it cannot, nothing may be used. All of these lines must be in the register. So a replaced register is noticed, and one cut off before a line that computer knows. **A tail cut off after the last line it saw is not noticed by a reader.** The writer notices it at the next entry, because that must name the last line, taken from the record kept apart from the register in three places.

- **Sessions of a coding assistant.** A hook in this repository's settings (`.claude/hooks/guard-games.sh`) asks the same register before a session runs a command, reads a file or searches. It refuses a call that names a path of a protected game: by the game's name, its folder's registered name or the camera's own file name, also cut short by a wildcard, and for a file that is read also by a record beside it. A session may work with a game that has an active *count* permit, because the count is run by a session; not on a computer that works from a copy. While the register cannot be read, it refuses every call that names a video and every read outside the repository. When the hook itself breaks, every call is refused. On a computer that was never told of a register it does nothing.

**What the guard does not do.**

- **The hook sees the words of a call, not what it leads to:** not what a script opens, a folder or a link whose name says nothing and that is only named in a command, a name put together from parts, a wildcard after fewer than four letters, or a search through a parent folder. A bare name without a slash counts as a folder only after the usual commands that open one. It works only for sessions started in a checkout that contains it, and a call goes on when the hook needs longer than its 15 seconds. It prevents a mistake, not an intention.
- **The hook also refuses things that are allowed.** It cannot tell what a command does, so a session cannot copy a protected recording or take its checksum, although section 3 permits both: a person does that. A command that only mentions such a path, as in a commit message, is refused too.

- It covers the tools under `training/`. The product a customer installs does not contain it. Whoever uses a tool of the product for research on a recording asks the guard first (`python -m training.data_prep.game_use ask`).
- File facts need no permission from the guard: sizes, frame counts, recording times, joining files. Playing times are not file facts. What section 3 permits is still registered as section 3 says.
- **Names are a convention, not proof of origin.** A picture store or tile set made earlier is judged by the game names in its file names, and refused when they carry none. A picture or a data file counts as its folder's. A recording copied into another game's folder under an ordinary name is taken for that game's.
- **Reads of pictures and databases cut earlier** are checked where training data is built and where a training starts, not at each read. Seven older training scripts and a speed benchmark that are handed a ready picture set do not ask. They are named in `TRAINS_WITHOUT_ASKING` in `tests/test_game_use_coverage.py`. A new trainer that this test recognizes and that is not checked makes it fail.
- **The coverage test finds chosen mistakes in the code's structure,** such as a check that is missing, comes too late, stands on another branch or asks about another input. It does not prove that the guard is asked before every read on every path. The paths that build or start training are also run against a refusal, where opening anything of the game fails the test.
- **Some of it rests on how a computer is set up, which the guard cannot check:** that a copy is called a copy (one that is set as the register is treated as the register), and that the right line was given by hand. The guard checks the writer's computer name; that prevents a mistake, not an intrusion.
- **The register has one writer by procedure. The operating system does not enforce this restriction.** Other accounts, including the labelling service, can change or replace the register. The guard checks the chain, the line given by hand and the lines remembered on that computer. It refuses a register that fails those checks. A replacement that preserves all those lines can pass, as can a shortening after the last line that computer remembers. Before adding an entry, the writer checks the last line against the independent record kept in three places. These checks do not authenticate the writer of a line. The guard is a protection against mistakes, not against deliberate alteration.
- Protected material is kept outside ordinary development search paths and agent workspaces, with separate read permission where practical.
- Breaches outside the guard's reach are registered like any other.

**What is procedure, carried out by the register's one writer.** The guard does not enforce these:

- The register has one writer: one tool, on one named computer, run by hand on a written word. The writer records on whose word a line is written, whom a permit is for and whether it is used once, and ends the permit when it is used up. The pages have no login, so they cannot check who is there.
- The writer keeps the lines of an entry until the entry is complete. If a write breaks off, the same lines are given again. The tool finishes only the entry that was begun: it notes the hash of the whole entry on the writer's computer before it writes. If that note is lost as well, the register is restored as below. Each line says how many lines of its entry still follow, so a shorter entry never passes for the one that broke off, and every reader refuses a register whose last entry is incomplete.
- On computers that work from a copy, no game is opened, no eligibility is decided and nothing is written.
- All recordings of one day and place get their lines together and are kept consistent.
- Uses, exposures, findings and eligibility are recorded, and a suspension is observed, by the writer before any permit or change of status.
- The conditions before an opening are checked by the writer, and the owner's yes is recorded with them. Spending a unit by choice is the owner's alone.
- After each entry the writer records the new last line in the three places and delivers the copies.

**If the writer's computer is replaced or renamed.** Its name stands in the first line, which cannot change.

1. Nothing is written until the register's last line has been compared with the record kept apart. If the file is lost or differs, it is restored from the kept copy that ends with the recorded line.
2. The new computer is given the recorded name, and writing goes on.
3. If that name cannot be used, a new register is started on the written word of the owner or of whoever the owner has put in charge. Its first line names the new writer, and every later line of the old register is entered again, in order and unchanged. The statuses and permits read from both must be the same. The old register is kept as it is, every computer is told the new place and a new line by hand, and what it had seen of the old one is set aside.

Earlier measurement restrictions and the existing stop list remain in force.
