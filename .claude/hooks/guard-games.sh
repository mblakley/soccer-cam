#!/bin/bash
# PreToolUse guard: a session does not open a game that is kept for testing
# (training/docs/HOLDOUT-POLICY.md, section 5). The work is done in guard-games.py.
# Exit 2 = block; stderr is fed back to Claude as the reason.

# A computer that was never told of a register has nothing to ask: no Python is started for it.
if [ -z "$GAME_USE_REGISTER$GAME_USE_COPY$GAME_USE_HEAD" ] &&
  [ ! -e "${USERPROFILE:-$HOME}/.soccer-cam/game-use/place.json" ]; then
  exit 0
fi
here="$(cd "$(dirname "$0")" && pwd)"
for py in python3 python; do
  # Windows has a "python3" that only opens the store: one that runs is wanted
  if "$py" -c "" >/dev/null 2>&1; then
    exec "$py" "$here/guard-games.py"
  fi
done
echo "BLOCKED by .claude/hooks/guard-games.sh: there is no Python here to ask the register of game use with." >&2
exit 2
