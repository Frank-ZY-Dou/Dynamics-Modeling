# Contributing to RobotWCT

**Bring a brain, a cerebellum or an arena.** RobotWCT is as good as what plays in it, and anyone can enter: a lab, a company, a student at
home. The games need no GPU. Every entry is played again here, game by game, and then stands on the
[leaderboard](LEADERBOARD.md) and the [project page](https://frank-zy-dou.github.io/projects/RobotWCT/) with your name.

| you bring | what it is | what it takes |
|---|---|---|
| **[a brain](#enter-a-brain)** | decides every 0.5 s where its robot goes: a language model, an agent, a planner, a learned policy | 16 games. For a language model that is about 750 answers, each from some 2,800 tokens of input |
| **[a cerebellum](#enter-a-cerebellum)** | a whole-body policy for the Unitree G1 that goes where it is told | its moves and crossings measured, then its games against the others; CPU only |
| **[an arena](#enter-an-arena)** | a real arena of World Chase Tag, or one of its kind, measured from its video with [our method](arena/measure/README.md) | its readings and its fit, and the cerebellums of the board measured in it |
| **[a better method](arena/measure/README.md#make-it-better)** | a step forward in how arenas are measured | the arenas that are here come out again, at least as well |
| **[a change to the code](#change-the-code)** | a fix, a test, a tool, a clearer sentence | a small pull request |
| **[a doubt](#report-a-problem)** | a number you cannot reproduce, a rule that can be gamed | an issue |

### What we want

1. **More arenas, of World Chase Tag's class: as many as there are.** Real ones, dense with boards, beams, tubes and platforms, like the nine that are here; courts and open floors we have enough of.
   They are measured with [one method](arena/measure/README.md), in which a language-model agent looks, reads, writes, fits and doubts. If it falls short on your footage, make the method better, and every
   arena after yours gains. Please do not start a pipeline of your own beside it.
2. **More brains and more cerebellums: the more, the more fully tested and the newer, the better.** A model that came out last week tells more than one that everybody has tried; agents that plan ahead,
   learned high-level policies, whole-body controllers that can do what these cannot (keep their feet inside the line, get up after a fall, cross the boards). And what is on the board already is not done:
   [pairs that have not met](LEADERBOARD.md#who-beats-whom), the [thinking clock](LEADERBOARD.md#on-the-thinking-clock), the [human scale](benchmark/README.md#the-human-scale), the onboard camera track.
3. **Fair comparisons, and only those.** Everybody plays under [the same setting](#the-same-setting-for-everybody), and the time a brain takes to think is counted in the simulation, by one clock for both sides.

Doubts are as welcome: replays on processors we have not tried ([which were](docs/USAGE.md#quick-start)), and holes in [the scoring](docs/SCORING.md).

**On this page:** [Before you start](#before-you-start) · [The same setting for everybody](#the-same-setting-for-everybody) · [Set up](#set-up) · [Enter a brain](#enter-a-brain) · [Enter a cerebellum](#enter-a-cerebellum) ·
[Enter an arena](#enter-an-arena) · [Change the code](#change-the-code) · [The rules](#the-rules) · [The pull request](#the-pull-request) ·
[What happens to it](#what-happens-to-it) · [Rights and credit](#rights-and-credit) · [Report a problem](#report-a-problem) · [Conduct](#conduct)

## Before you start

**1. Look whether it has been done.** Always, and before you spend anything on it. The same sixteen games a second time help nobody.

| look here | for |
|---|---|
| [the leaderboard](LEADERBOARD.md) | brains, cerebellums, which pairs have met, who has been on the clock, on the human scale, on the camera track |
| [the arenas](docs/ARENAS.md) | every arena that is in, and which event it was |
| [the materials](docs/MATERIALS.md) | every video, drawing and page that something here was made from, with its link |
| [the records](records/README.md) | everything that was played, second runs and additional matches included |
| [the pull requests, open and closed](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pulls?q=is%3Apr+Benchmark_WCT), and [the issues](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/issues) | what somebody is working on now, and what was tried and not taken |

If it is there, take what is missing beside it: another opponent, the clock, the human scale, the next arena. To play something again is worth a pull request if it answers a question (a newer version of the
model, other starts, another machine), and then the pull request says which.

**2. Say that you are at it.** Open a draft pull request, `Benchmark_WCT: NAME as a brain (in progress)`, or an [issue](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/issues), `[RobotWCT] NAME as a brain`, so that nobody else begins the same.
Without news for two weeks it is free again.

**3. Then:**

- **A brain or a cerebellum needs no permission.** Play its games and open the pull request.
- **Ask in the issue first** about a new arena, a change to how games are played or scored, a new dependency, and anything over 50 MB. The repository holds other projects too: begin the title with `[RobotWCT]`.
- **An issue is for the question, the pull request for everything else.** Files, sources and progress go into the pull request.
- **One pull request, one thing.** An entry and a change to the code go into two.

## The same setting for everybody

Two numbers may stand side by side only if they were made in the same way. So these are the same for all, and an entry that differs in one of them says so and gets a table of its own:

| what | the setting |
|---|---|
| the arena | version 4 of the 12 m WCT Quad with its walls, unless another is named; 30 s a chase |
| the starts and the roles | seeds 0 to 7, every start played twice with the roles exchanged, against the same opponent |
| the other layer | brains: both robots under `wct_moves_robust_s2`; cerebellums: both steered by the fixed rules |
| what a brain is told | the benchmark's own text and nothing else, the same for both sides, every 0.5 s of the game |
| **the time to think** | in the first exam the world waits, for everybody. In the second it does not: [on the thinking clock](docs/SCORING.md#the-thinking-clock) both brains think at once while both robots run on, and an answer counts one second later for every 1,000 tokens written, the hidden reasoning included, at the same rate for both sides |
| the settings of a model | the same in every game it plays, and written on the board. The same model with less thinking is an entrant of its own |
| attempts | the first complete run counts; nothing is tuned on the starts that are scored |

Tokens and not seconds, because how long a server or a network takes says nothing about the brain and changes from day to day; so the game is the same on every machine and replays exactly.

## Set up

Python 3.11 on x86-64 Linux. Fork the repository, then fetch this folder alone:

```bash
git clone --filter=blob:none --sparse https://github.com/YOUR-NAME/Dynamics-Modeling
cd Dynamics-Modeling && git sparse-checkout set Benchmark_WCT && cd Benchmark_WCT
python3.11 -m venv ~/robotwct && . ~/robotwct/bin/activate
pip install -r requirements.txt
python humanoid/fetch_svm.py        # the robot model and the reference policy, at pinned commits
bash tools/check.sh                 # must end with "all checks passed"
grep -c avx512 /proc/cpuinfo        # must print 0 on the machine that records your games
```

The last line matters. Games recorded on a processor with AVX-512 do not replay on one without, and ours are without, so we could not check them.
If you have no other machine, say so in an issue before you spend anything on answers.

## Enter a brain

**1. Write the player.** A brain is any program that reads one JSON line a turn on its input and writes one JSON line back
([the protocol](benchmark/README.md#the-protocol-of-a-player-program)). Start from one of these:

| yours is | start from |
|---|---|
| a model behind an OpenAI-compatible chat API (vLLM, SGLang, llama.cpp, a hosted service) | [`examples/openai_player.py`](examples/openai_player.py), as it is; for OpenAI's gpt-oss add `--system-as gpt-oss` |
| an OpenAI model through the Codex command-line client, with its login and no API key | [`examples/codex_player.py`](examples/codex_player.py). The client adds tools and notes of its own to every question, so the entry is named an agent |
| a program of your own, in any language | [`examples/command_player.py`](examples/command_player.py) |
| you | [`examples/human_brain.py`](examples/human_brain.py): a page in your browser draws the arena and both robots, and you point where yours shall go. The sixteen chases of the exam take about half an hour, after as much practice as you like; the world waits whenever you press space. Play on a machine whose games [can be checked](#set-up) |
| a brain for the onboard camera track | [`benchmark/seeker.py`](benchmark/seeker.py) and [what it is given](benchmark/README.md#the-onboard-rgb-camera-track) |

Give a language model `system` as the system prompt and `input` as the one message, unchanged, and pass on what it says. If yours gets
anything else (another prompt, tools, a memory, several calls for one answer), that is an agent: welcome, and to be named as one.

**2. Try it.** Two games, to see that it answers:

```bash
python benchmark/play.py --match NAME,rules --player "NAME=command:python my_brain.py" --seeds 1 --from-seed 1000 --out runs/try
```

`runs/try/match.md` shows invalid answers and falls. Change what you like now, on seeds you will not be scored on: from 1000 on the evader starts anywhere on the floor.

**3. Take the exam, twice.** 16 games against the fixed rules, 8 starts in both roles, the same for every brain; once in a world that waits while
your brain thinks, and once on [the thinking clock](docs/SCORING.md#the-thinking-clock), where thinking takes time:

```bash
python benchmark/play.py --match NAME,rules --player "NAME=command:python my_brain.py" --seeds 8 --out records/NAME_vs_rules
python benchmark/play.py --match NAME,rules --player "NAME=command:python my_brain.py" --seeds 8 --clock 1000 --out records/clock1000/NAME_vs_rules
python benchmark/scoring.py records/NAME_vs_rules            # its two abilities, and the exact test against the rules
```

**For the clock your program says how many tokens it wrote**, thinking included, beside every reply: `{"reply": "...", "tokens": 812}`.

- Take the number that the model's service reports: `usage.completion_tokens` of an OpenAI-compatible API, `usage.output_tokens` of Anthropic's,
  `thoughtsTokenCount` plus `candidatesTokenCount` of Gemini's. [`examples/openai_player.py`](examples/openai_player.py) does it already.
- If one answer takes several calls, or several agents, add up those that follow each other; of those that run side by side the longest line counts.
- A program that writes no tokens says `"tokens": 0`, and its entry says how long one decision takes it on one core.
- The same brain with less thinking, or none, is an entrant of its own (`NAME-low`, `NAME-off`): on the clock, thinking less may pay.

For the camera track add `--track rgb`. With `examples/openai_player.py` add `--log DIR` to the player's command: the calls belong to the
entry (step 5).

**4. Go further, if you can.** Neither is needed to enter:

```bash
# against another brain: a cell of the table of who beats whom, 16 games in the 12 m Quad on the reference cerebellum
python benchmark/play.py --match NAME,OTHER --player "NAME=command:..." --player "OTHER=command:..." --seeds 8 --out records/pairs/NAME_vs_OTHER
# on the human scale: 32 games against a stand-in for an athlete, about 1,600 answers
python benchmark/human_scale.py --brain NAME --player "NAME=command:..." --cerebellum moves-robust-s2 --arena quad12 --seeds 4 --search --keep --out records/human_scale_brains
```

**5. Put it on the board.** In [`leaderboard.json`](leaderboard.json) add the brain and its match:

```json
"brains":    {"NAME": {"name": "Full Name 1.0",
                       "source": "[Maker](https://...), model `exact-name` at revision or date, called through ...",
                       "settings": "effort, temperature, top_p, output limit; tools or none; model calls per answer",
                       "card": {"code": "ABC", "maker": "Maker", "colour": "#12ab9f"}}},
"reference": [{"brain": "NAME", "records": "records/NAME_vs_rules", "cerebellum": "wct_moves_robust_s2", "track": "global", "arena": "quad12"}],
"clocked":   [{"brain": "NAME", "records": "records/clock1000/NAME_vs_rules", "cerebellum": "wct_moves_robust_s2", "arena": "quad12", "clock": 1000}]
```

The `card` is your livery: three letters and a colour of your own, for [your card](docs/SCORING.md#the-card) and your robot. We render the portrait from one of
your games. If the model or the method has a paper or a report, cite it in `source`, (Author, year), and add it to [`docs/REFERENCES.md`](docs/REFERENCES.md) in the
same style.

A match against another brain goes into `pairs`, `{"records": "records/pairs/NAME_vs_OTHER", "cerebellum": "wct_moves_robust_s2", "track": "global", "arena": "quad12", "played": "DATE"}`,
and fills its two cells of [who beats whom](LEADERBOARD.md#who-beats-whom) by itself. For a language model keep, beside every game, its calls as `gNN_….calls.jsonl`, one line a call: model, settings,
seconds, tokens, why it stopped, and what became of a call that failed ([what a record holds](records/README.md)). Then:

```bash
python benchmark/leaderboard.py                                                          # writes LEADERBOARD.md and the table of README.md
python benchmark/play.py --replay records/NAME_vs_rules --out runs/verify --workers 8     # must say: 16 exactly as recorded
bash tools/check.sh                                                                      # must end with: all checks passed
```

**6. Open [the pull request](#the-pull-request).**

## Enter a cerebellum

**1. Export the policy** for the same robot, camera and command set as [`policy/`](policy): `policy.onnx` and `meta.json`, as Super Visual
Mimic's exporter writes them. It should turn on the spot (commands 12 and 13): without that the driver has to walk its robot round every corner. A controller that is
built otherwise, with other inputs, gains or files, comes in through a pilot of its own in [`humanoid/guests.py`](humanoid/guests.py), which shows it the robot as its
maker does: those of GR00T, Holosoma and Perceptive Humanoid Parkour are there to copy from.

**2. Measure it** in version 4 of the 12 m Quad: its moves, the crossings its driver can prove, then the reference games, 64 without walls and 64 with
them (these scripts take version 3 unless told):

```bash
python humanoid/moves.py --out runs/NAME --policy DIR --seeds 4 --workers 16 --arena arena/wct_quad_v4.xml
python humanoid/doors.py --moves runs/NAME/moves.json --out runs/NAME --policy DIR --spot-turns --workers 16 --arena arena/wct_quad_v4.xml
python humanoid/game.py --moves runs/NAME/moves.json --doors runs/NAME/doors.json --out runs/NAME --policy DIR --spot-turns --chases 64 --workers 16 --arena arena/wct_quad_v4.xml
python humanoid/game.py --moves runs/NAME/moves.json --doors runs/NAME/doors.json --out runs/NAME --policy DIR --spot-turns --chases 64 --workers 16 --arena arena/wct_quad_v4_walls.xml
```

**3. Put it in this folder**: `policy.onnx` and `meta.json` into `policies/NAME/`, with a `MODEL_CARD.md` like
[this one](policies/wct_walls_clean_s4/MODEL_CARD.md); `moves.json`, `doors.json` and the two `game_rules_vs_rules_*.json` into `data/NAME/quad12/`. Add it to
`cerebellums` in [`leaderboard.json`](leaderboard.json), with `"policy": "policies/NAME"`, `"data": "data/NAME"`, `"spot_turns": true`, as `play` the name it
plays under (letters, digits and hyphens), its `source` (who trained it, with what code and data) and the `licence` of its weights.

**4. Play it against the others**, each robot under its own cerebellum and the fixed rules on both sides:

```bash
python benchmark/play.py --match rules@NAME,rules@moves-robust-s2,rules@walls-clean-s4 --seeds 8 --out records/NAME_vs_cerebellums
```

Add that folder to `duels` in `leaderboard.json`. (`play.py` takes a cerebellum's measurements for the arena of the game from `data/NAME/<arena>/`.)

**5. Put it on [the human scale](benchmark/README.md#the-human-scale)**, if you can: step 2 in World Chase Tag's other four arenas too
(`arena/wct_quad8.xml`, `wct_2021.xml`, `wct_2017.xml`, `wct_2016.xml`, into `data/NAME/quad8/`, `wct2021/`, `wct2017/`, `wct2016/`), then 1,200 games against
the stand-in for an athlete. The tables of the others stay as they are:

```bash
python benchmark/human_scale.py --cerebellum NAME --arena quad12,quad8,wct2021,wct2017,wct2016 --out records/human_scale --workers 16
```

**6.** Run `python benchmark/leaderboard.py` and `bash tools/check.sh`, and open [the pull request](#the-pull-request). Add the weights if you may share them, or
say where they are. A cerebellum whose weights nobody can get is listed as such: nobody can replay its games.

Brains can then be played on it, `python benchmark/play.py --policy NAME ...`.

## Enter an arena

**Which.** An arena of World Chase Tag that is not here yet: its videos show championships and smaller events, some of them in layouts of their own. Or one of the same class: a real arena, built for chases or
parkour, with boards, beams, tubes and platforms so dense that the way decides the chase, and with a video, photographs or a drawing that anybody can look up. Not taken: an arena made up for the benchmark or by a
generator, and an open court or field (two are here already). [Look first](#before-you-start) whether it is here or under way, then open an issue with the source.

**How: with our method**, [`arena/measure/`](arena/measure/README.md), and no other. A language-model agent looks for sharp frames, reads pixels in enlargements, writes the arena as a program of boards and tubes with
unknown numbers, fits it together with all cameras, and draws it into frames that it has not used, to prove itself wrong. The page has the tools, the format and a brief for your agent. If the method cannot do what your footage
needs, [make it better](arena/measure/README.md#make-it-better), in a pull request of its own.

**1. Measure it**: `arena/measure/NAME_readings.py` with its source, its scale and two frames that the fit has not seen, and `NAME_readings.fit.json`. An arena whose maker has published its drawings may be taken from
them; draw it into a photograph or a broadcast frame all the same.

**List its materials**: every video, picture, drawing and document by others that you used goes onto [the list of materials](docs/MATERIALS.md#add-yours), with its link, its owner and what you read from it
(which seconds, which page), so that the owner can be asked. The material itself stays out of the pull request.

**2. Write it**: `arena/make_NAME.py` takes its numbers from the fit and writes `arena/NAME.xml` and `arena/NAME_walls.xml`, with what [`arena/README.md`](arena/README.md) asks of an arena file, and marks how sure every part is.
Register it in `ARENAS` in [`benchmark/play.py`](benchmark/play.py), in `SETTING` in [`benchmark/brief.py`](benchmark/brief.py) (the two sentences a brain is told about it) and in `arenas` in [`leaderboard.json`](leaderboard.json).

**3. Measure the cerebellums of the board in it**: step 2 of [Enter a cerebellum](#enter-a-cerebellum) with `--arena arena/NAME.xml` (`arena/NAME_walls.xml` for the games with walls), into `data/<cerebellum>/NAME/`.

**4. Play their round robin there**, add it to `duels`, run `python benchmark/leaderboard.py` and `bash tools/check.sh`, and open [the pull request](#the-pull-request):

```bash
python benchmark/play.py --arena NAME --match rules@moves-robust-s2,rules@walls-clean-s4,rules@released --seeds 8 --out records/cerebellums_fixed_rules_NAME
```

Use only drawings, photographs and film that you may use, and name them. A frame of somebody's video does not go into the repository.

## Change the code

- **The records must still replay.** A change that alters one recorded game is a new version of the game, and that needs an issue first. Replay at least
  `records/match3_qwen_quad12` and `records/cerebellums_fixed_rules_quad12`.
- **No new dependency** without an issue: [`requirements.txt`](requirements.txt) is short on purpose.
- **Match the code around it.** A script says at its top what it does and how it is called; names are whole words; a comment says why.
- **Numbers come from records.** No table is typed by hand: `python benchmark/leaderboard.py` writes the board.
- `bash tools/check.sh` passes before and after.

## The rules

They keep the board fair, and every entry on it follows them.

1. **The game.** The arena with its boundary walls (the 12 m WCT Quad in its present version unless another is named), the chaser where the arena says, 30 s, an answer
   every 0.5 s, seeds 0 to 7.
2. **One layer at a time.** Between brains both robots run under one cerebellum; between cerebellums both are steered by one brain. An entry that changes both is
   welcome in `records/`, but it ranks neither layer.
3. **A brain sees what its track gives it**, and nothing else of the simulation. In its first exam it may think as long as it likes, for the simulation waits.
   In the second its thinking is paid for on [the thinking clock](docs/SCORING.md#the-thinking-clock): by its tokens, at one rate for both sides, in the same time that both robots move in.
4. **Every turn counts.** No valid answer counts as standing and as an invalid answer, whatever the reason on the brain's side: a reply that cannot be read, or a request
   that the model's own service refused. A fault on the way (a network error, an account's limit) is not an answer: that call is made again.
5. **Every chase counts.** A fall counts on the clock like a tag ([Scoring](docs/SCORING.md)).
6. **The first complete run is the entry.** If you played it more than once, say so and bring every run. Nothing is tuned on the seeds it is scored on.
   Every seed your brain was tried on is said in the pull request.
7. **Say what answered**: the model and its exact version, its settings, how it was called and when, and everything it was given beyond the benchmark's own
   text. A replay proves the game; for who answered, your word stands.
8. **An entry stays as long as its records replay** and what is said of it holds.

## The pull request

Title: `Benchmark_WCT: NAME as a brain` (or `as a cerebellum`, `as an arena`). Change files under `Benchmark_WCT/` only. Copy this list into the description:

```markdown
**What it is:** (brain / cerebellum / arena / change to the code)
**What answered, or who trained it with what:** exact name and version, settings, how it was called, dates
**Given beyond the benchmark's own text:** nothing / ...
**Runs:** played once / N times, all in the pull request
**Processor it was recorded on:** (cat /proc/cpuinfo | grep -m1 "model name"), no AVX-512
**Licence and rights:** mine to give, under the licences of this folder / belongs to ..., licence ...
**Name and link for the list of contributors:**

- [ ] I have looked at the leaderboard, the records and the pull requests, open and closed: nobody has done this, or it says here what is new about it
- [ ] one entry, or one change
- [ ] the same setting as everybody's, or it says here what differs
- [ ] every game of every run is there: `.result.json`, `.decisions.jsonl`, `.npz`, `wct.mjb`, and `.calls.jsonl` for a language model
- [ ] `play.py --replay` says that every game is exactly as recorded
- [ ] a brain has taken the exam twice, in a world that waits and on the thinking clock (`--clock 1000`), and says the tokens of every reply
- [ ] every video, picture, drawing and document by others that I used is on the list of materials (`docs/materials.json`), and none of them is in the pull request
- [ ] an arena was measured with `arena/measure/`: its readings, its fit and two frames that the fit has not seen are there
- [ ] `python benchmark/leaderboard.py` was run and `LEADERBOARD.md` is in the pull request
- [ ] `bash tools/check.sh` ends with "all checks passed"
- [ ] no keys, account names, e-mail addresses, home folders or private prompts in any file
```

**Sizes.** 16 games are about 7 MB. Weights up to 50 MB may go into the folder; larger ones stay where they are, with a link and a SHA-256. No videos, no
datasets, no compiled programs.

**Privacy.** Read your logs before you send them. An API key that was ever in a commit is public: revoke it, then rewrite the branch.

**Authorship.** Write it with whatever tools you like; you answer for what you send. Commits and the pull request carry the names of people.

## What happens to it

1. **We read it.** Every line of code, before any of it runs on our machines. Code that is hidden, that fetches more code, or that talks to anything but its own
   model does not run here.
2. **We play it again.** Every recorded game is replayed on our side and compared state for state.
3. **We count it again.** The tables are made anew from the records, and the numbers in your description are held against them.
4. **We ask**, in the pull request, if something does not fit. If your entry would take the first place, we may ask for more games, on starts that the board does not use (`--from-seed`).
5. **We merge it** as one commit with you as its author, and put it on the leaderboard, in the README and on the project page.

It is not taken if the same thing is here already, if its games do not replay, if it is not clear what answered, if somebody else's rights stand in the way, or if it breaks [a rule](#the-rules). It can be
mended and sent again. An entry comes off the board when its records stop replaying, when what was said of it turns out to be wrong, or when its author asks.

## Rights and credit

- **You keep the rights to what you bring.** By opening the pull request you say that you may give it and that it may be published in this repository.
- **It comes under the [licences of this folder](README.md#licence)**: Apache-2.0 for code, arenas and weights, CC BY 4.0 for records and pictures. If yours has to be another
  one, say so in the pull request; it must let anybody use the part. For weights and data name the licences of what they were made from.
- **Credit.** Your name, with a link if you like, stands among the [contributors](README.md#contributors) and beside your entry. If you use the benchmark in a
  paper, please [cite it](README.md#citation).

## Report a problem

Open an [issue](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/issues) with `[RobotWCT]` at the start of its title.

- **A replay that differs:** the command, its output (it names the first decision where a game parts), your processor, and `pip freeze`.
- **A number that looks wrong:** where it stands, and what you get.
- **A rule that can be gamed:** how. We would rather hear it from you than see it on the board.
- **Something that should not be public** (a key, a name, a file under somebody's rights): say where it is, without repeating it, and we take it out.

## Conduct

Argue about the measurements, not about people. Say what you know and how you know it. Everybody was new here once.
