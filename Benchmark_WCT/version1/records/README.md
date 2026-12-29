# records: the recorded matches

| folder | layer compared | who played | games |
|---|---|---|---|
| `match1_wct_arena/` | brains | Haiku 5.5, Sonnet 5.5 and Opus 5.5 at medium effort; both robots under the cerebellum `moves-robust-s2` | 48 |
| `match2_walls_clean_s4/` | brains | the same three, the same settings; both robots under the cerebellum `walls-clean-s4` | 48 |
| `match3_qwen_quad12/` | brains, in version 4 of the 12 m Quad | Qwen4-35B-A3B at `reasoning_effort` low and Qwen3.8-27B at medium, open weights served by vLLM; both robots under the cerebellum `moves-robust-s2` | 16 |
| `qwen4_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | Qwen4-35B-A3B, the same settings, against the fixed rules; `moves-robust-s2` | 16 |
| `qwen38_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | Qwen3.8-27B, the same settings, against the fixed rules; `moves-robust-s2` | 16 |
| `haiku_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | Claude Haiku 5.5 at medium effort, as in matches 1 and 2, against the fixed rules; `moves-robust-s2` | 16 |
| `opus_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | Claude Opus 5.5 at medium effort, as in matches 1 and 2, against the fixed rules; `moves-robust-s2` | 16 |
| `sonnet_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | Claude Sonnet 5.5 at medium effort, as in matches 1 and 2, against the fixed rules; `moves-robust-s2` | 16 |
| `neon_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | Gemini 4 Neon at medium effort, against the fixed rules; `moves-robust-s2` | 16 |
| `astra_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | GPT-6.3 Astra at medium effort, asked through the Codex command-line client, against the fixed rules; `moves-robust-s2` | 16 |
| `terra61_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | GPT-6.1 Terra at medium effort, asked through the Codex command-line client, against the fixed rules; `moves-robust-s2` | 16 |
| `sol62_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | GPT-6.2 Sol at medium effort, asked through the Codex command-line client, against the fixed rules; `moves-robust-s2` | 16 |
| `opus56_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | Claude Opus 5.6 at medium effort, asked through the Claude Code command-line client, against the fixed rules; `moves-robust-s2` | 16 |
| `gptoss_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | gpt-oss-20b at `reasoning_effort` medium, open weights served by vLLM, against the fixed rules; `moves-robust-s2` | 16 |
| `gemma4_vs_rules/`, `inkling2_vs_rules/`, `nemotron3_vs_rules/`, `ministral3_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | Gemma 4 26B A4B, Inkling 2 Mini, Nemotron 3 Nano 30B A3B and Ministral 3 14B Reasoning, open weights served by vLLM, against the fixed rules; `moves-robust-s2` | 16 each |
| `mpc_vs_rules/`, `search_vs_rules/` | brains, reference match, in version 4 of the 12 m Quad | two programs that plan without a language model: the MPC brain (`examples/mpc_brain.py`) and the planner; `moves-robust-s2` | 16 each |
| `still_vs_rules/`, `wander_vs_rules/` | no brains, in version 4 of the 12 m Quad | two programs that know nothing of the game, one stands still, one walks from one random place to the next, in the same reference match: what a score is worth | 16 each |
| `JingdongZhang_vs_rules/` | a person as the brain, reference match, in version 4 of the 12 m Quad | Jingdong Zhang pointing at the floor on the page of `examples/human_brain.py`, in a world that waits, against the fixed rules; `moves-robust-s2`. His first complete run | 16 |
| `JingdongZhang_vs_rules_again/` | the same | the same person a second time, six minutes later, from the same eight starts, which he had then played once in each role; on the page he gave the name Ryan, and the games carry it. Not the entry | 16 |
| `pairs/` | brains, in version 4 of the 12 m Quad | a folder `<A>_vs_<B>/` for every two brains, each with the settings of its reference match; both robots under `moves-robust-s2`. With match 3 and the reference matches these are the cells of [who beats whom](../LEADERBOARD.md#who-beats-whom) | 16 each |
| `cerebellum_league.json` | cerebellums, in all nine of World Chase Tag's arenas | nine cerebellums, everyone against everyone under the fixed rules, from the board's 8 starts: outcomes only, one line a game; every game can be played again | 5,184 |
| `cerebellum_league_quad12/` | cerebellums, in version 4 of the 12 m Quad | the games of the league in that arena that are not in `cerebellums_fixed_rules_quad12/`, `platforms_vs_cerebellums/` or one of the two folders of `platforms-getup`, whole | 448 |
| `cerebellums_fixed_rules/` | cerebellums | `moves-robust-s2`, `walls-clean-s4` and `released`, each robot under its own; the fixed rules on both sides | 48 |
| `cerebellums_fixed_rules_quad12/` | cerebellums, in version 4 of the 12 m Quad | the same three, the same way | 48 |
| `platforms_vs_cerebellums/` | cerebellums, in version 4 of the 12 m Quad | `platforms`, `moves-robust-s2` and `walls-clean-s4`, the same way | 48 |
| `cerebellums_fixed_rules_quad8/` | cerebellums, in the 8 m Quad | the same three, the same way | 48 |
| `cerebellums_fixed_rules_wct2017/` | cerebellums, in the WCT 2 arena of 2017 | the same three, the same way | 48 |
| `cerebellums_fixed_rules_wct2021/` | cerebellums, in the WCT garden arena of 2021 | the same three, the same way | 48 |
| `cerebellums_fixed_rules_wct2016/` | cerebellums, in the WCT arena of 2016 | the same three, the same way | 48 |
| `cerebellums_fixed_rules_wct2026/` | cerebellums, in the 12 m Quad of 2026 | the same three, the same way | 48 |
| `cerebellums_fixed_rules_flight2018/` | cerebellums, in the arena of the Blacklist Flight Club, 2018 | the same three, the same way | 48 |
| `cerebellums_fixed_rules_meetup13/` | cerebellums, in the arena of Meetup 13, 2016 | the same three, the same way | 48 |
| `cerebellums_fixed_rules_wct2015/` | cerebellums, in the gym of 2015 | the same three, the same way | 48 |
| `cerebellums_fixed_rules_kabaddi/` | cerebellums, on the kabaddi court | the same three, the same way | 48 |
| `cerebellums_fixed_rules_khokho/` | cerebellums, on the kho-kho field | the same three, the same way | 48 |
| `cerebellums_fixed_rules_parkour/` | cerebellums, in the parkour park | the same three, the same way | 48 |
| `cerebellums_fixed_rules_rmua2022/` | cerebellums, on the RoboMaster 2022 Battlefield | the same three, the same way | 48 |
| `platforms_getup_vs_cerebellums/` | cerebellums, in version 4 of the 12 m Quad | `platforms-getup`, `moves-robust-s2` and `walls-clean-s4`, each robot under its own; the fixed rules on both sides | 48 |
| `platforms_getup_vs_platforms/` | cerebellums, in version 4 of the 12 m Quad | `platforms-getup` against `platforms`, the policy that its training started from, the same way | 16 |
| `rgb_astra_vs_rules/` | brains, onboard RGB camera track, in version 4 of the 12 m Quad | GPT-6.3 Astra through the Codex client, with the picture from its robot's camera and nothing else of the game, against the fixed rules; `moves-robust-s2` | 16 |
| `rgb_terra61_vs_rules/` | brains, onboard RGB camera track, in version 4 of the 12 m Quad | GPT-6.1 Terra through the Codex client, with the picture from its robot's camera and nothing else of the game, against the fixed rules; `moves-robust-s2` | 16 |
| `rgb_sol62_vs_rules/` | brains, onboard RGB camera track, in version 4 of the 12 m Quad | GPT-6.2 Sol through the Codex client, with the picture from its robot's camera and nothing else of the game, against the fixed rules; `moves-robust-s2` | 16 |
| `rgb_seeker_vs_rules_quad12/` | brains, onboard RGB camera track, in version 4 of the 12 m Quad | the track's brain without a model (`benchmark/seeker.py`) against the fixed rules; `moves-robust-s2` | 16 |
| `rgb_seeker_vs_rules/` | brains, onboard RGB camera track, in version 3 | the same match | 16 |
| `rgb_gemma4_vs_rules/`, `rgb_inkling2_vs_rules/`, `rgb_ministral3_vs_rules/`, `rgb_qwen38_vs_rules/`, `rgb_qwen4_vs_rules/` | brains, onboard RGB camera track, in version 4 of the 12 m Quad | the open models that can see, each with the picture from its robot's camera and nothing else, against the fixed rules; `moves-robust-s2` | 16 each |
| `strict.json` | every game of two robots from the board's starts | when each robot first stepped over the line, whether a tag was made with an arm, and whether the line would have changed who won (`benchmark/strict.py`) | |
| `fresh_starts.json` | cerebellums, in all nine of World Chase Tag's arenas | all nine again, everyone against everyone, from 16 starts that the board does not use (`benchmark/play.py --from-seed 1000`): outcomes only, one line a game; every game can be played again | 10,368 |
| `clock1000/` | brains, in version 4 of the 12 m Quad | the exam on the thinking clock, 1,000 tokens a second ([the rule](../docs/SCORING.md#the-thinking-clock)): a folder `<BRAIN>_vs_rules/` for every brain that has taken it; `-low` and `-off`: the same brain with less thinking, or none; `<BRAIN>_vs_<BRAIN>-low/` or `-off/`: against itself with less; `<BRAIN>_vs_<BRAIN>/`: against each other | 16 each |
| `clock0/` | brains, in version 4 of the 12 m Quad | the same in a world that waits: the exam of the brains with less thinking, or none, and every model against itself with less | 16 each |
| `clock1000_near/` | brains, in version 4 of the 12 m Quad | the exam on the thinking clock from 16 other starts within reach of each other. Without the states, as the next two | 32 each |
| `clock_own_speed/` | brains, in version 4 of the 12 m Quad | the exam and the match against itself with the clock at the speed at which our cards serve this model alone, 40 to 185 tokens a second | 16 each |
| `clock250/`, `clock4000/` | brains, in version 4 of the 12 m Quad | the same games of gpt-oss-20b at two other rates | 16 each |
| `exam_fresh/` | brains, in version 4 of the 12 m Quad | a folder `<BRAIN>_vs_rules/` for every brain that has taken the exam again from 16 starts that the board does not use, the same settings | 32 each |
| `exam_fresh/mpc_vs_qwen4/` | brains, in version 4 of the 12 m Quad | the MPC brain and Qwen4-35B-A3B against each other from the same 16 starts, both on `moves-robust-s2`; Qwen4 with the settings of its exam. An additional match, not a cell of the board | 32 |
| `human_scale_fresh/` | cerebellums, measured by people, in version 4 of the 12 m Quad | the same three, and four people for scale, from 8 such starts: outcomes only | 1,680 |
| `human_scale/` | cerebellums, measured by people, in five of World Chase Tag's arenas | the nine cerebellums under the fixed rules, and four people for scale, each against a stand-in for an athlete at 15 speeds in both roles (`benchmark/human_scale.py`): outcomes only, one line a game; every game can be played again | 15,600 |
| `human_scale_brains/` | brains, measured by people, in version 4 of the 12 m Quad | GPT-6.3 Astra (Codex), Gemini 4 Neon, Qwen3.8-27B, Gemma 4 26B A4B, Qwen4-35B-A3B, Claude Sonnet 5.5, gpt-oss-20b, Inkling 2 Mini, Claude Opus 5.5, Claude Haiku 5.5, Ministral 3 14B Reasoning, Nemotron 3 Nano 30B A3B, the Map-based MPC brain, the MPC brain, the Planner and the fixed rules, all on `moves-robust-s2`, found by search over 4 starting positions (`human_scale.py --search --keep`). Below `quad12/` a folder for every brain holds its games as in the matches: result, decisions with every reply, calls, states | 480 |
| `human_scale_brains_again/` | brains, the same | Qwen3.8-27B and Qwen4-35B-A3B a second time, on other machines: how far a score moves from run to run | 64 |

Every match is a round robin in an arena with walls, version 3 of the 12 m WCT Quad unless the folder's name or the
table above says otherwise (`quad12` is its version 4, see [`../arena/README.md`](../../arena/README.md)): every pair
both ways on seeds 0 to 7, 30 s a game, played seed by seed. A record names its arena, and a replay plays it there. For every game `gNN_<chaser>_vs_<evader>_seed<S>`:

| file | contents |
|---|---|
| `.result.json` | the outcome, the time, the closest approach, invalid answers, the brain and the cerebellum of each robot, and for a model its effort, answers, seconds and tokens (for the open weights and in `pairs/` these are summed from the game's `.calls.jsonl` after the game: `play.py` does not see the calls of a player it runs as a command) |
| `.decisions.jsonl` | every decision: the observation, the raw reply, the answer read from it |
| `.calls.jsonl` | matches 1 and 2, the reference matches of the Claude models and of Gemini 4 Neon, their games in `pairs/`, and the brains' human scale: every call to a model: exit status, seconds, tokens, and what was done after a call that failed. A failed call was never taken for an answer; it was tried again. The three Qwen folders, `gptoss_vs_rules/` and the open weights' games in `pairs/`: every call of [`../examples/openai_player.py`](../../examples/openai_player.py): model, effort, seconds, tokens (those of the thinking apart), why the model stopped, and the SHA-256 of the observation it was sent. A call that ended without a reply, most often at the limit of 16384 output tokens while thinking, is an invalid answer. The folders of GPT-6.3 Astra: every call of [`../examples/codex_player.py`](../../examples/codex_player.py): model, effort, seconds, tokens as the Codex client counts them (those it took from its cache and those of the thinking apart), the tries, and `items`, what the thread held besides thinking and the one reply: empty in all but 3 calls, where the model called one of the client's tools before it answered. The folders of GPT-6.2 Sol: the same, with a tool of the client in 48 calls. The folders of GPT-6.1 Terra: the same, and no call with a tool of the client. The folders of Claude Opus 5.6: every call of [`../examples/claude_player.py`](../../examples/claude_player.py): model, effort, seconds, tokens as the Claude Code client counts them (those it took from its cache and those of the thinking apart), the tries, why the model stopped, and `model_calls`, how many model calls the answer took: 1 in every one |
| `.npz` | the states of both robots at 25 a second (`qpos`, float32). A folder without them keeps their SHA-256, `states_sha256` in every `.result.json`, by which `play.py --replay` tells whether a replay is exact |

**Match 2 was played in two jobs.** In game `g28_sonnet_vs_opus_seed4` Opus once wrote its reasoning into a visible reply
(at 26.5 s). A reply is part of the next five prompts, and the safety classifier of the model's API then refused
Opus's requests at decisions 56, 57 and 58 (`stop_reason` "refusal", category `reasoning_extraction`). The first two
were answered on a second and a third try. The third was refused three times running, and the runner, which then took
every failed call for a fault on the way, stopped the match after 32 finished games. Before the match went on, one
rule was added for every model alike: a request that the API's classifier refuses three times running is the model's
missing answer to that observation, so it counts as an invalid answer and the robot stands. The match then went on
where it had stopped, with the answers already given: decision 58 was refused three more times and counts as invalid,
the last two decisions were answered, and the game ended as an escape. No other game of either match had a refusal.
The 32 games finished before the rule are not touched by it.

**Some games of `pairs/` were begun more than once.** To play a game again because a time limit had cut it is not fair as it stands: a limit cuts
the long games, in which nobody was caught yet. [`second_runs.json`](pairs/second_runs.json) says what became of every run.

- `g15_opus_vs_neon_seed7` and `g14_gptoss_vs_opus_seed7` were cut after 19.0 s and 23.5 s, when an account had reached its limit of use, and were
  played again from the start: a tag after 25.3 s and one after 29.5 s.
- Six games of Qwen3.8-27B against the Claude models were cut at the time limit of their job, after 22.5 to 28.5 s. What is known of such a game is
  that it lasts at least that long, and so must the one that takes its place. Each was played again four times from the same start, and the first of
  the four, by number, that lasted as long as the cut one stands in the records.
- The seeds 4 to 7 of the six pairs between the Claude models and the Qwen models were taken out of a batch that would not have ended in time, all
  of them, whatever their games had come to, and played anew in another. Seven of these 48 games were over by then.
- Since then every answer is kept as it comes, and a game that is cut goes on from its last one.

A competitor named `rules-on-walls-clean-s4` is the brain `rules` on the cerebellum `walls-clean-s4`. In the camera
track, a decision of the seeker has, under `shown`, what it was given: time, speed, the fate of its last answer and the
SHA-256 of the picture's pixels; `reply` is its answer in the robot's own frame and `answer` the same as a point of the
arena.

`wct.mjb` is the compiled MuJoCo model the games of a folder were played in (MuJoCo 3.16.0); it contains the Unitree G1
robot model under Unitree's BSD 3-Clause licence
([`../LICENSES/BSD-3-Clause-Unitree.txt`](../LICENSES/BSD-3-Clause-Unitree.txt)). `tables/` holds the tables of
[`../benchmark/analyse.py`](../benchmark/analyse.py) for the three matches between brains:

```bash
python benchmark/analyse.py records/match1_wct_arena --rules data/wct_moves_robust_s2/game_rules_vs_rules_plate_30s_wct_quad_walls.json
python benchmark/analyse.py records/match2_walls_clean_s4 --rules data/wct_walls_clean_s4/game_rules_vs_rules_plate_30s_wct_quad_walls.json
python benchmark/analyse.py records/match3_qwen_quad12 --rules data/wct_moves_robust_s2/quad12/game_rules_vs_rules_plate_30s_wct_quad_v4_walls.json
python benchmark/play.py --replay records/match1_wct_arena --out runs/replay       # every game again, checked state by state
python benchmark/play.py --replay records/human_scale_brains/quad12/opus_on_moves-robust-s2 --out runs/replay_opus
python benchmark/play.py --replay records/cerebellums_fixed_rules --out runs/replay_cerebellums
python benchmark/film.py records/match1_wct_arena g34_sonnet_vs_opus_seed5          # a film of one game on the CPU
```
