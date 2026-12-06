# Release-gate runners (server side)

These scripts run on the GPU server from `G:\pipeline_work\test\gate\` and are the code the server
executes, kept here so the reviewed code is the deployed code. Paths are the server's.

- `gate_run.py` — the gate's product chains for one arm (a GPU-queue item). Records each chain's
  inputs and outputs in `chain_inputs.json` and refuses to reuse a chain that no longer matches.
- `gate_score.py` — the CPU scorer (a scheduled task). Binds every score to its inputs and writes a
  JSON `PASS_<arm>` flag only for a selectable arm over exactly the three holdouts.

The verdict and validation rules live in `training/cli/gate_verdict.py` (tested in
`tests/test_gate_verdict.py`). Deploy by copying a reviewed commit's files to the server; the
server's `repo` checkout must be at that commit, because the runners import the module from it.
