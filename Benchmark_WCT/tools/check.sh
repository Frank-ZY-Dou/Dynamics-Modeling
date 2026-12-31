#!/usr/bin/env bash
# Check this folder without any download, model or GPU, in about a minute:
#
#   bash tools/check.sh                      everything below
#   bash tools/check.sh records/exam/mine    and these games of yours as well
#
# 1. the policies are the ones that played (policy/SHA256SUMS, policies/*/SHA256SUMS); 2. every Python and shell script parses; 3. the arena
# models pass their static checks and generated files match their scripts; 4. the rules of the game hold, case by case; 5. the leaderboard is
# what the records give, and every match that it counts is whole.  Needs bash, coreutils and Python 3.10 or later; 4 needs numpy and
# mujoco too and is left out without them.  Whether recorded games come out again is for `benchmark/play.py --replay`.
# Exit status 0 only if everything passes.
set -u
cd "$(dirname "$0")/.." || exit 2
PY=${PYTHON:-python3}
bad=0
say() { printf '%-6s %s\n' "$1" "$2"; [ "$1" = ok ] || bad=$((bad + 1)); }

for sums in policy/SHA256SUMS policies/*/SHA256SUMS; do
  if ( cd "$(dirname "$sums")" && sha256sum -c --quiet SHA256SUMS > /dev/null 2>&1 ); then say ok "$sums"; else say FAIL "$sums"; fi
done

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

for model in "" arena/wct_quad_v4.xml; do
  if "$PY" -I -B arena/check_arena.py $model > /dev/null 2>&1; then say ok "static check of the arena model ${model:-arena/wct_quad.xml}"
  else say FAIL "static check of the arena model ${model:-arena/wct_quad.xml}"; fi
done
for make in arena/make_*.py; do
  if "$PY" -I -B "$make" --check > /dev/null 2>&1; then say ok "an arena's files are what $make writes"
  else say FAIL "an arena's files are not what $make writes: run python $make --check"; fi
done
if ! "$PY" -I -B -c 'import numpy' > /dev/null 2>&1; then echo "-      the generated arenas are left out: no numpy"
elif said=$("$PY" -I -B arena/generate.py --check 2>&1); then say ok "$said"
else say FAIL "$said"; fi
if found=$("$PY" -I -B tools/materials.py --check 2>&1); then say ok "every source that an arena names is on the list of materials ($found)"
else say FAIL "the list of materials: $found"; fi

if ! "$PY" -I -B -c 'import numpy, mujoco' > /dev/null 2>&1; then echo "-      the rules of the game are left out: no numpy or no mujoco"
elif said=$("$PY" -B tools/test_rules.py 2>&1); then say ok "$said"
else say FAIL "the rules of the game: $(echo "$said" | tail -n 3)"; fi

if said=$("$PY" -I -B benchmark/leaderboard.py --check 2>&1); then say ok "LEADERBOARD.md is what the records give"
else say FAIL "LEADERBOARD.md: $(echo "$said" | tail -n 1)"; fi

for mine in "$@"; do
  if said=$("$PY" -I -B benchmark/leaderboard.py --entry "$mine" 2>&1); then say ok "$said"; else say FAIL "$mine: $(echo "$said" | tail -n 1)"; fi
done

[ "$bad" -eq 0 ] && echo "all checks passed" || echo "$bad check(s) failed"
[ "$bad" -eq 0 ]
