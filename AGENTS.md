# Reproducible work

Follow the repository guidance in [CLAUDE.md](CLAUDE.md) and the training
records under [training/docs](training/docs/). Keep each experiment on its own
branch or worktree.

- Commit useful code, tests and the reasons for each change in small, coherent
  steps. Preserve rejected experiments and their results when they explain a
  decision. Remove disposable edits you made. Preserve work of uncertain origin
  until you can account for it.
- Before a measured run, verify the exact revision and a clean index and
  working tree, including untracked code. Commit changes first. Keep data,
  credentials, weights and generated output outside the repository. Run from
  the pinned checkout and leave it unchanged while the job runs.
- Record the revision, command and effective options, seeds, environment,
  source and model digests, label and split identities, and output receipts.
  Archive any external replay or scoring code with the private inputs. Record
  missing evidence when recovering an older result.
- Keep analysis decisions independent of PC speed. Use source timestamps,
  fixed work limits, explicit ordering and stable tie breaks. Timers measure
  performance. Vary worker delays in tests and compare decision traces when
  moving a measured run to another machine.
- Log the outcome, comparison, limitations and decision in the project docs,
  including failures. Treat estimates, cached projections and encoded-film
  measurements separately. Verify the final working tree is clean.
