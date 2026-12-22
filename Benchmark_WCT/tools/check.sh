#!/usr/bin/env bash
# Check this folder without any download, model or GPU, in about ten seconds:
#
#   bash tools/check.sh
#
# 1. the policy is the one that played (policy/SHA256SUMS); 2. every Python and shell script parses; 3. the arena model
# passes its static check; 4. the tables of match 1 come out again from the records; 5. the leaderboard is what the
# records give.  Needs bash, coreutils and Python 3.10 or later; no packages.  Exit status 0 only if everything passes.
set -u
cd "$(dirname "$0")/.." || exit 2
PY=${PYTHON:-python3}
bad=0
say() { printf '%-6s %s\n' "$1" "$2"; [ "$1" = ok ] || bad=$((bad + 1)); }

if ( cd policy && sha256sum -c --quiet SHA256SUMS > /dev/null 2>&1 ); then say ok "policy/SHA256SUMS"; else say FAIL "policy/SHA256SUMS"; fi

count=0 broken=""
while IFS= read -r file; do
  count=$((count + 1))
  "$PY" -I -B -c 'import ast, sys; ast.parse(open(sys.argv[1], encoding="utf-8").read(), sys.argv[1])' "$file" || broken="$broken $file"
done < <(find . -name '*.py' -not -path './third_party/*' -not -path './runs/*')
while IFS= read -r file; do
  count=$((count + 1))
  bash -n "$file" || broken="$broken $file"
done < <(find . -name '*.sh' -not -path './third_party/*' -not -path './runs/*')
if [ -z "$broken" ]; then say ok "syntax of $count scripts"; else say FAIL "syntax:$broken"; fi

if "$PY" -I -B arena/check_arena.py > /dev/null 2>&1; then say ok "arena model, static check"; else say FAIL "arena model, static check"; fi

if diff <("$PY" -I -B benchmark/analyse.py records/match1_wct_arena \
            --rules data/wct_moves_robust_s2/game_rules_vs_rules_plate_30s_wct_quad_walls.json 2>&1) \
        records/tables/match1_wct_arena.md > /dev/null; then
  say ok "the tables of match 1 come out again"
else
  say FAIL "the tables differ from records/tables/match1_wct_arena.md"
fi

if "$PY" -I -B benchmark/leaderboard.py --check > /dev/null 2>&1; then say ok "LEADERBOARD.md is what the records give"
else say FAIL "LEADERBOARD.md is out of date: run python benchmark/leaderboard.py"; fi

[ "$bad" -eq 0 ] && echo "all checks passed" || echo "$bad check(s) failed"
[ "$bad" -eq 0 ]
