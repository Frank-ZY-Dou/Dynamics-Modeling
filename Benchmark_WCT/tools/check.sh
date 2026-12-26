#!/usr/bin/env bash
# Check this folder without any download, model or GPU, in about ten seconds:
#
#   bash tools/check.sh
#
# 1. the policies are the ones that played (policy/SHA256SUMS, policies/*/SHA256SUMS); 2. every Python and shell script
# parses; 3. the arena models pass their static checks and generated files match their scripts; 4. the
# tables of the matches come out again from the records; 5. the leaderboard is what the records give; 6. with numpy, the
# human scale is what its games give.  Needs bash, coreutils and Python 3.10 or later; no packages but for the last.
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

if "$PY" -I -B arena/check_arena.py > /dev/null 2>&1; then say ok "arena model, static check"; else say FAIL "arena model, static check"; fi
if [ -f arena/wct_quad_v4.xml ]; then
  if "$PY" -I -B arena/check_arena.py arena/wct_quad_v4.xml > /dev/null 2>&1; then say ok "arena model, version 4, static check"
  else say FAIL "arena model, version 4, static check"; fi
fi
if [ -f arena/make_quad8.py ]; then
  if "$PY" -I -B arena/make_quad8.py --check > /dev/null 2>&1; then say ok "the 8 m arena's files are what arena/make_quad8.py writes"
  else say FAIL "arena/wct_quad8.xml or wct_quad8_walls.xml is not what arena/make_quad8.py writes"; fi
fi
if [ -f arena/make_wct2017.py ]; then
  if "$PY" -I -B arena/make_wct2017.py --check > /dev/null 2>&1; then say ok "the 2017 arena's files are what arena/make_wct2017.py writes"
  else say FAIL "arena/wct_2017.xml or wct_2017_walls.xml is not what arena/make_wct2017.py writes"; fi
fi
if [ -f arena/make_wct2021.py ]; then
  if "$PY" -I -B arena/make_wct2021.py --check > /dev/null 2>&1; then say ok "the 2021 arena's files are what arena/make_wct2021.py writes"
  else say FAIL "arena/wct_2021.xml or wct_2021_walls.xml is not what arena/make_wct2021.py writes"; fi
fi
if [ -f arena/make_wct2016.py ]; then
  if "$PY" -I -B arena/make_wct2016.py --check > /dev/null 2>&1; then say ok "the 2016 arena's files are what arena/make_wct2016.py writes"
  else say FAIL "arena/wct_2016.xml or wct_2016_walls.xml is not what arena/make_wct2016.py writes"; fi
fi
if [ -f arena/make_parkour_park.py ]; then
  if "$PY" -I -B arena/make_parkour_park.py --check > /dev/null 2>&1; then say ok "the parkour park's files are what arena/make_parkour_park.py writes"
  else say FAIL "arena/parkour_park.xml or parkour_park_walls.xml is not what arena/make_parkour_park.py writes"; fi
fi
if found=$("$PY" -I -B tools/materials.py --check 2>&1); then say ok "every source that an arena names is on the list of materials ($found)"
else say FAIL "the list of materials: $found"; fi
if [ -f arena/make_rmua2022.py ]; then
  if "$PY" -I -B arena/make_rmua2022.py --check > /dev/null 2>&1; then say ok "RMUA 2022 geometry and generated arena files"
  else say FAIL "RMUA 2022 arena check failed (run arena/make_rmua2022.py --check)"; fi
fi

tables() {                                            # $1: the records of a match, $2: the data of the cerebellum it was played under,
  local rules="${3:-game_rules_vs_rules_plate_30s_wct_quad_walls.json}"   # $3: the fixed rules' game in the match's arena (version 3 if not given)
  if diff <("$PY" -I -B benchmark/analyse.py "records/$1" --rules "data/$2/$rules" 2>&1) \
          "records/tables/$1.md" > /dev/null; then
    say ok "the tables of records/$1 come out again"
  else
    say FAIL "the tables differ from records/tables/$1.md"
  fi
}
tables match1_wct_arena wct_moves_robust_s2
if [ -d records/match2_walls_clean_s4 ]; then tables match2_walls_clean_s4 wct_walls_clean_s4; fi
if [ -d records/match3_qwen_quad12 ]; then
  tables match3_qwen_quad12 wct_moves_robust_s2 quad12/game_rules_vs_rules_plate_30s_wct_quad_v4_walls.json
fi

if "$PY" -I -B benchmark/leaderboard.py --check > /dev/null 2>&1; then say ok "LEADERBOARD.md is what the records give"
else say FAIL "LEADERBOARD.md is out of date: run python benchmark/leaderboard.py"; fi

for scale in records/human_scale records/human_scale_brains records/human_scale_brains_again records/human_scale_fresh; do
  [ -d "$scale" ] || continue
  if ! "$PY" -I -B -c 'import numpy' > /dev/null 2>&1; then echo "-      $scale is left out: no numpy"
  elif "$PY" -I -B benchmark/human_scale.py --check "$scale" > /dev/null 2>&1; then say ok "$scale/human_scale.json is what its games give"
  else say FAIL "$scale/human_scale.json is not what its games give"; fi
done

[ "$bad" -eq 0 ] && echo "all checks passed" || echo "$bad check(s) failed"
[ "$bad" -eq 0 ]
