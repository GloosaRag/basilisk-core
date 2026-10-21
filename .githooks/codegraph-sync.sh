#!/usr/bin/env sh
# Incremental codegraph update. Used by post-checkout / post-merge and by the
# Claude Code SessionStart + PostToolUse hooks (.claude/settings.json).
#
# Never blocks anything: no codegraph installed, no index yet, or a sync
# error -> exit 0 silently. The index is a navigation aid, not a gate.

ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || exit 0
. "$ROOT/.githooks/_env.sh"

command -v codegraph >/dev/null 2>&1 || exit 0
[ -d "$ROOT/.codegraph" ] || exit 0
codegraph sync -q "$ROOT" >/dev/null 2>&1 || true
exit 0
