# Contributing to RobotWCT

**Bring a brain, a cerebellum or an arena.** RobotWCT is as good as what plays in it, and anyone can enter: a lab, a company, a student at
home. The games need no GPU. Every entry is played again here, game by game, and then stands on the
[leaderboard](LEADERBOARD.md) and the [project page](https://frank-zy-dou.github.io/projects/RobotWCT/) with your name.

> **New: version 2 of the game, since 29 December 2026.** Pull before you play: the new board counts games of version 2 alone. What was played in version 1 stays in [`version1/`](version1), with its board and with your name, and replays there.
>
> - **The rules are stricter.** Who runs over the line is out, and standing still, hiding in a narrow place or resting on a platform no longer pays: [what changed, and why](docs/SCORING.md#what-version-2-mends).
> - **A brain takes one exam, twice,** in place of matches against others: 32 chases against the fixed rules in a world that waits, and the same on the [thinking clock](docs/SCORING.md#the-thinking-clock). A public lottery draws half of the starts, from the moment
>   your pull request was opened. So [open the draft first](#before-you-start), then play.
> - **A cerebellum plays in a league of nine arenas.** Before that the driver is suited to it: four programs measure how it moves, what it crosses and how much room it needs. No GPU.
> - **New arenas with stairs, ledges, gates and holes to crawl through.** [A number draws each one](docs/ARENAS.md#arenas-whose-ground-goes-up-and-down): try your controller there, and your brain.
> - **New tools.** [`benchmark/gained.py`](benchmark/gained.py) says whose seconds were lost, the brain's or the body's, and `--resume` goes on with an exam that was cut.

| you bring | what it is | what it takes |
|---|---|---|
| **[a brain](#enter-a-brain)** | decides every 0.5 s where its robot goes: a language model, an agent, a planner, a learned policy | 32 games, and the same on the thinking clock. For a language model the first 32 take up to 1,000 answers, each from some 2,800 tokens of input |
| **[a cerebellum](#enter-a-cerebellum)** | a whole-body policy for the Unitree G1 that goes where it is told | how it moves and what it crosses measured, then its games against the others; CPU only |
| **[an arena](#enter-an-arena)** | a real arena of World Chase Tag, or one of its kind, measured from its video with [our method](arena/measure/README.md) | its readings and its fit, and the cerebellums of the board measured in it |
| **[a better method](arena/measure/README.md#make-it-better)** | a step forward in how arenas are measured | the arenas that are here come out again, at least as well |
| **[a change to the code](#change-the-code)** | a fix, a test, a tool, a clearer sentence | a small pull request |
| **[a doubt](#report-a-problem)** | a number you cannot reproduce, a rule that can be gamed | an issue |

### What we want

1. **More arenas, of World Chase Tag's class: as many as there are.** Real ones, dense with boards, beams, tubes and platforms, like the nine that are here; courts and open floors we have enough of.
   They are measured with [one method](arena/measure/README.md), in which a language-model agent looks, reads, writes, fits and doubts. If it falls short on your footage, make the method better, and every
   arena after yours gains. Please do not start a pipeline of your own beside it.
2. **More brains and more cerebellums: the more, the more fully tested and the newer, the better.** A model that came out last week tells more than one that everybody has tried; agents that plan ahead,
   learned high-level policies, whole-body controllers that can do what these cannot (keep their feet inside the line, climb as fast as an athlete climbs, get up again). And what is on the board already is not
   done: the [thinking clock](LEADERBOARD.md#on-the-thinking-clock), pairs that have not met, the onboard camera track.
3. **Fair comparisons, and only those.** Everybody plays under [the same setting](#the-same-setting-for-everybody), and the time a brain takes to think is counted in the simulation, by one clock for both sides.

### What is missing most

As of 31 December 2026. If you take one of these, [say so first](#before-you-start).

| | missing | where it stands |
|---|---|---|
| **brains** | more human players, more models and independent programs | [All entries and settings](LEADERBOARD.md#brains) include a person playing by hand, general-purpose models and a model fine-tuned for this game |
| | a brain that leads on both boards | [Qwen3.5-2B, fine-tuned for this game](LEADERBOARD.md#brains) leads the fixed rules by 20.4 s in a world that waits and 20.8 s on the thinking clock |
| | a brain that can catch faster across arenas | In nine arenas the largest gains in our [original study](docs/RESULTS.md#where-a-better-brain-pays) came from evasion. How quickly can a new brain catch an opponent? |
| | the onboard camera | one program without a model so far |
| **cerebellums** | one that is at home on stairs, ledges and in low passages | none of ours has had a flight of stairs in its training, and the best of the ten measured gets to 79 of 96 goals in [arenas without a flat way](docs/ARENAS.md#arenas-whose-ground-goes-up-and-down); three of the ten hardly ever do, and only [SONIC](policies/sonic/MODEL_CARD.md) crawls. [`humanoid/ground.py`](humanoid/ground.py) says in minutes what yours can do |
| | one that crosses every platform in stride | [`wct_platforms_sprint`](policies/wct_platforms_sprint/MODEL_CARD.md) takes 3.9 s in the 12 m Quad, the others 8.4 s and more. Still open: platforms of 0.95 m, which take it 4.4 s for the climb alone, and four arenas in which it has one proven crossing or none ([why](docs/RESULTS.md#a-crossing-pays-only-if-it-is-quicker-than-the-way-round)) |
| | one that uses its hands | none. An athlete grabs a tube and goes *through* the structure; the robots here go round it, on average 13.2 m on foot for 5.0 m in a straight line. The game gives you [a hand that is strong enough](#a-strong-hand): use it |
| | one that uses what it sees of an opponent: cuts it off, reaches out for it | none: most that have a depth camera [hold back from the robot that they chase](docs/RESULTS.md#controllers-hold-back-from-the-robot-that-they-chase) unless it is blanked out, and [`wct_moves_opponent`](policies/wct_moves_opponent/MODEL_CARD.md) has learned only to look past it |
| **arenas** | every arena of World Chase Tag that is not [here](docs/ARENAS.md) | nine are |

Doubts are as welcome: replays on processors we have not tried ([which were](docs/USAGE.md#quick-start)), and holes in [the scoring](docs/SCORING.md).

**On this page:** [Before you start](#before-you-start) · [The same setting for everybody](#the-same-setting-for-everybody) · [Set up](#set-up) · [Enter a brain](#enter-a-brain) · [Enter a cerebellum](#enter-a-cerebellum) ·
[Enter an arena](#enter-an-arena) · [Change the code](#change-the-code) · [The rules](#the-rules) · [The pull request](#the-pull-request) ·
[What happens to it](#what-happens-to-it) · [Rights and credit](#rights-and-credit) · [Report a problem](#report-a-problem) · [Conduct](#conduct)

## Before you start

**1. Look whether it has been done.** Always, and before you spend anything on it. The same games a second time help nobody.

| look here | for |
|---|---|
| [the leaderboard](LEADERBOARD.md) | brains, cerebellums, which pairs have met, who has been on the clock and on the camera track |
| [the arenas](docs/ARENAS.md) | every arena that is in, and which event it was |
| [the materials](docs/MATERIALS.md) | every video, drawing and page that something here was made from, with its link |
| [the records](records/README.md) | everything that was played, second runs and additional matches included |
| [the pull requests, open and closed](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pulls?q=is%3Apr+Benchmark_WCT), and [the issues](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/issues) | what somebody is working on now, and what was tried and not taken |

If it is there, take what is missing beside it: the clock, another opponent, the next arena. To play something again is worth a pull request if it answers a question (a newer version of the
model, other starts, another machine), and then the pull request says which.

**2. Say that you are at it.** Open a draft pull request, `Benchmark_WCT: NAME as a brain (in progress)`, or an [issue](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/issues), `[RobotWCT] NAME as a brain`, so that nobody else begins the same.
Without news for two weeks it is free again. A brain needs the draft before its exam: half of the starts are drawn when it is opened.

**3. Then:**

- **A brain or a cerebellum needs no permission.** Play its games and send them.
- **Ask in the issue first** about a new arena, a change to how games are played or scored, a new dependency, and anything over 50 MB. The repository holds other projects too: begin the title with `[RobotWCT]`.
- **An issue is for the question, the pull request for everything else.** Files, sources and progress go into the pull request.
- **One pull request, one thing.** An entry and a change to the code go into two.

## The same setting for everybody

Two numbers may stand side by side only if they were made in the same way. So these are the same for all, and an entry that differs in one of them says so and gets a table of its own:

| what | the setting |
|---|---|
| the game | version 2; the 12 m WCT Quad in its present version, unless another arena is named; 30 s a chase |
| the starts and the roles | 16 starts, each played twice with the roles exchanged, against the same opponent: the seeds 0 to 7, and eight that a [public lottery](docs/SCORING.md#the-exam-of-a-brain) draws after the entry was handed in |
| the other layer | brains: both robots under `wct_moves_robust_s2`, exactly as it stands in this folder; cerebellums: both steered by the fixed rules |
| what a brain is told | the benchmark's own text and nothing else, the same for both sides, every 0.5 s of the game |
| **the time to think** | in the first exam the world waits, for everybody. In the second it does not: [on the thinking clock](docs/SCORING.md#the-thinking-clock) both brains think at once while both robots run on, and an answer counts one second later for every 1,000 tokens written, the hidden reasoning and all calls included, at the same rate for both sides; a program without tokens pays its processor time |
| the settings of a model | the same in every game it plays, and written on the board. The same model with less thinking is an entrant of its own |
| attempts | the first complete run counts, and one that was cut goes on where it was (`--resume`); nothing is tuned on the starts that are scored |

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
| a Claude model through the Claude Code command-line client, with its login and no API key | [`examples/claude_player.py`](examples/claude_player.py). Here too the client adds notes of its own, and the entry carries its name |
| a program of your own, in any language | [`examples/command_player.py`](examples/command_player.py) |
| you | [`examples/human_brain.py`](examples/human_brain.py): a page in your browser draws the arena and both robots, and you point where yours shall go. The 32 chases of the exam take well under an hour, after as much practice as you like; the world waits whenever you press space. Play on a machine whose games [can be checked](#set-up) |
| a brain for the onboard camera track | [`benchmark/seeker.py`](benchmark/seeker.py) and [what it is given](benchmark/README.md#the-onboard-rgb-camera-track) |

Give a language model `system` as the system prompt and `input` as the one message, unchanged, and pass on what it says. If yours gets
anything else (another prompt, tools, a memory, several calls for one answer), that is an agent: welcome, and to be named as one.

**2. Try it.** Two games, to see that it answers:

```bash
python benchmark/play.py --match NAME,rules --player "NAME=command:python my_brain.py" --seeds 1 --from-seed 1000 --out runs/try
```

`runs/try/match.md` shows invalid answers and falls. Change what you like now, on seeds you will not be scored on: from 1000 on the evader starts anywhere on the floor.

**3. Hand it in.** Commit and push your program or, for a model, its line in `leaderboard.json` with its settings (step 6), and open a **draft pull request**. Half of the exam's starts
are drawn by [a public lottery](https://drand.love) in the half minute after that, so that nobody can prepare for them, or choose them:

```bash
DRAW=$(python benchmark/draw.py 28)          # 28: the number of your pull request.  The first one that you open for this entry counts
```

**4. Take the exam.** A person using [the human player](examples/human_brain.py) takes only the first exam. The thinking clock requires a token count or processor time.

For a model or program, play both exams. Each has 32 chases against the fixed rules, 16 starts in both roles; once in a world that waits while
your brain thinks, and once on [the thinking clock](docs/SCORING.md#the-thinking-clock), where thinking takes time:

```bash
python benchmark/play.py --exam NAME --draw $DRAW --player "NAME=command:python examples/my_brain.py" --out records/exam/NAME
python benchmark/play.py --exam NAME --draw $DRAW --player "NAME=command:python examples/my_brain.py" --clock 1000 --out records/clock1000/NAME
```

If it is cut, by a limit of your account or by a crash, give the same command again with `--resume`: every reply is written down as it comes, and the match goes on after the last one. Do not begin anew.

**For the clock your program says how many tokens it wrote**, thinking included, beside every reply: `{"reply": "...", "tokens": 812}`.

- Take the number that the model's service reports: `usage.completion_tokens` of an OpenAI-compatible API, `usage.output_tokens` of Anthropic's,
  `thoughtsTokenCount` plus `candidatesTokenCount` of Gemini's. [`examples/openai_player.py`](examples/openai_player.py) does it already.
- If one answer takes several calls, or several agents, one after the other or side by side, add them all up.
- A program that writes no tokens says `"tokens": 0` and `"seconds"`: the processor time that this answer took it, of all its threads and processes together ([`examples/command_player.py`](examples/command_player.py)). What it
  gets ready from the map alone, before it looks at where the robots are, costs nothing.
- The same brain with less thinking, or none, is an entrant of its own (`NAME-low`, `NAME-off`): on the clock, thinking less may pay.

The camera track has one exam, in a world that waits: add `--track rgb` and leave out the second line. With `examples/openai_player.py` add `--log DIR` to the player's command: the calls belong to the
entry (step 6).

**5. Meet another brain, if you like.** It moves no rank, but it is the better match to watch:

```bash
python benchmark/play.py --match NAME,OTHER --draw $DRAW --seeds 16 --player "NAME=command:..." --player "OTHER=command:..." --out records/pairs/NAME_vs_OTHER
```

**6. Put it on the board.** In [`leaderboard.json`](leaderboard.json) add the brain and its exams:

```json
"brains": {"NAME": {"name": "Full Name 1.0",
                    "source": "[Maker](https://...), model `exact-name` at revision or date, called through ...",
                    "settings": "effort, temperature, top_p, output limit; tools or none; model calls per answer",
                    "card": {"code": "ABC", "maker": "Maker", "colour": "#12ab9f"}}},
"exams":  [{"brain": "NAME", "records": "records/exam/NAME", "pull": 28},
           {"brain": "NAME", "records": "records/clock1000/NAME", "clock": 1000, "pull": 28}],
"pairs":  [{"records": "records/pairs/NAME_vs_OTHER"}]
```

The `card` is your livery: three letters and a colour of your own, for your card on the project page and your robot. We render the portrait from one of
your games. If the model or the method has a paper or a report, cite it in `source`, (Author, year), and add it to [`docs/REFERENCES.md`](docs/REFERENCES.md) in the
same style.

For a language model keep, beside every game, its calls as `gNN_….calls.jsonl`, one line a call: model, settings,
seconds, tokens, why it stopped, and what became of a call that failed ([what a record holds](records/README.md)). Then:

```bash
python benchmark/leaderboard.py                                                          # writes LEADERBOARD.md and the short tables of README.md
python benchmark/play.py --replay records/exam/NAME --out runs/verify --workers 8         # must say: 32 exactly as recorded
bash tools/check.sh records/exam/NAME                                                    # must end with: all checks passed
```

**7. Push the records and mark [the pull request](#the-pull-request) as ready.**

## Enter a cerebellum

**1. Export the policy** for the same robot, camera and command set as [`policy/`](policy): `policy.onnx` and `meta.json`, as Super Visual
Mimic's exporter writes them. It should turn on the spot (commands 12 and 13): without that the driver has to walk its robot round every corner. A controller that is
built otherwise, with other inputs, gains or files, comes in through a pilot of its own in [`humanoid/guests.py`](humanoid/guests.py), which shows it the robot as its
maker does: those of GR00T, Holosoma and Perceptive Humanoid Parkour are there to copy from.

**2. Measure it.** How it answers its commands, once: the driver looks ahead with that. Then, in each of the nine arenas of the league, its moves and the crossings that the driver can prove. And at the end, once, in
chases against the reference in all of them, how much room it needs beside structures:

```bash
D=policies/NAME; M=data/NAME
python humanoid/motion.py --policy $D --spot-turns --out $M --workers 16
for a in quad12=wct_quad_v4 quad8=wct_quad8 wct2026=wct_2026 wct2021=wct_2021 flight2018=flight2018 wct2017=wct_2017 wct2016=wct_2016 meetup13=wct_meetup13 wct2015=wct_2015; do
  R=$M/${a%=*}; A=arena/${a#*=}.xml
  python humanoid/moves.py --policy $D --seeds 4 --arena $A --out $R --workers 16
  python humanoid/doors.py --policy $D --spot-turns --moves $R/moves.json --motion $M/motion.json --arena $A --out $R --workers 16
done
python humanoid/course.py --policy $D --spot-turns --data $M --workers 16
```

`motion.py` says how far the robot goes on when it is told to stand, and how far the forecast can be trusted: the better a controller does what it is told, the nearer to the line it may run. `course.py` tries five
pairs of margins in every arena, 1,440 chases, the same trials as for every controller here. Where another pair is better than the least by more than two seconds, the two play again from 64 new starts, and it is kept if it leads as clearly again.

**3. Put it in this folder**: `policy.onnx` and `meta.json` into `policies/NAME/`, with a `MODEL_CARD.md` like
[this one](policies/wct_walls_clean_s4/MODEL_CARD.md), and the measurements into `data/NAME/`. Add it to
`cerebellums` in [`leaderboard.json`](leaderboard.json), with `"policy": "policies/NAME"`, `"data": "data/NAME"`, `"spot_turns": true`, as `play` the name it
plays under (letters, digits and hyphens), its `source` (who trained it, with what code and data) and the `licence` of its weights.

**If it was trained with another robot before it**, say `"sees_robots": true`. A controller with a depth camera that knows terrain alone holds back from the other robot as from an obstacle, so by
default that one is blanked out of its depth image. One that has learned what to do about an opponent may see it.

**4. Play it against the others**, each robot under its own cerebellum and the fixed rules on both sides, in all nine of World Chase Tag's arenas: it is rated when it has met everybody in all of them. The starts are
those of the league, which is there already, so only its own games are played, 288 against every opponent:

```bash
python benchmark/league.py --cerebellum NAME --draw DRAW_OF_THE_LEAGUE --out records/league --workers 16      # it stands at the top of every file of records/league
```

**5.** Run `python benchmark/leaderboard.py` and `bash tools/check.sh`, and open [the pull request](#the-pull-request). Add the weights if you may share them, or
say where they are. A cerebellum whose weights nobody can get is listed as such: nobody can replay its games.

Brains can then be played on it, `python benchmark/play.py --policy NAME ...`.

### A strong hand

The robot's own hand is a ball of 4 cm here: it touches, and it does not hold. So that the grip of a real hand is no excuse, the game has [one that is strong enough](humanoid/hands.py), for every cerebellum that wants it.

- **Ask for it:** `"hands": true` in `meta.json`. The policy then answers with 31 numbers instead of 29; the last two close the left hand and the right, if they are above zero.
- **What it does:** it closes on a structure within 2 cm of it, holds it whatever hangs on it, and opens when it is told to. It holds one point, about which it may turn, as round a tube. It does not hold the floor, nor the other robot.
- **What it does not do:** the arms stay those of the robot. They would do: a slow pull-up on both takes at most 16 of the 25 N m that the motors of elbow and shoulder give.

`python humanoid/hands.py` hangs the robot from a tube and lets it go. The driver sends its robot round a structure, or over a platform that it has proven. If yours goes through something else, [open an issue](#report-a-problem), so that the driver learns that way too.
Say in the model card that it uses the hand. For all others nothing changes: their games come out the same, state for state.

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

**2. Write it**: `arena/make_NAME.py` takes its numbers from the fit and writes `arena/NAME.xml`, with what [`arena/README.md`](arena/README.md) asks of an arena file, and marks how sure every part is.
Register it in `ARENAS` in [`benchmark/play.py`](benchmark/play.py), in `SETTING` in [`benchmark/brief.py`](benchmark/brief.py) (the two sentences a brain is told about it) and in `arenas` in [`leaderboard.json`](leaderboard.json), with
`"league": true` if it is one of World Chase Tag's.

**3. Measure the cerebellums of the board in it**: `moves.py` and `doors.py` of [Enter a cerebellum](#enter-a-cerebellum) with `--arena arena/NAME.xml`, into `data/<cerebellum>/NAME/`, and `course.py` with `--arena NAME`.

**4. Play the league there**, run `python benchmark/leaderboard.py` and `bash tools/check.sh`, and open [the pull request](#the-pull-request):

```bash
python benchmark/league.py --arena NAME --draw DRAW_OF_THE_LEAGUE --out records/league --workers 16
```

Use only drawings, photographs and film that you may use, and name them. A frame of somebody's video does not go into the repository.

## Change the code

- **The records must still replay.** A change that alters one recorded game is a new version of the game, and that needs an issue first. Replay at least
  one exam, and a sample of the league: `python benchmark/league.py --check records/league --sample 60`.
- **The rules must still hold:** `python tools/test_rules.py` tries them case by case. A rule that you mend gets a case of its own there.
- **No new dependency** without an issue: [`requirements.txt`](requirements.txt) is short on purpose.
- **Match the code around it.** A script says at its top what it does and how it is called; names are whole words; a comment says why.
- **Numbers come from records.** No table is typed by hand: `python benchmark/leaderboard.py` writes the board.
- `bash tools/check.sh` passes before and after.

## The rules

They keep the board fair, and every entry on it follows them.

1. **The game.** Version 2, the 12 m WCT Quad in its present version unless another arena is named, the chaser where the arena says, 30 s, an answer
   every 0.5 s, the 16 starts of the exam.
2. **One layer at a time.** Between brains both robots run under one cerebellum; between cerebellums both are steered by one brain. An entry that changes both is
   welcome in `records/`, but it ranks neither layer.
3. **A brain sees what its track gives it**, and nothing else of the simulation. In its first exam it may think as long as it likes, for the simulation waits.
   In the second its thinking is paid for on [the thinking clock](docs/SCORING.md#the-thinking-clock): by its tokens, at one rate for both sides, in the same time that both robots move in.
4. **Every turn counts.** No valid answer counts as standing and as an invalid answer, whatever the reason on the brain's side: a reply that cannot be read, or a request
   that the model's own service refused. A fault on the way (a network error, an account's limit) is not an answer: that call is made again.
5. **Every chase counts.** A fall counts on the clock like a tag, and so does leaving the arena ([Scoring](docs/SCORING.md)).
6. **The first complete run is the entry.** A run that was cut is not begun anew but goes on (`--resume`). If you played it more than once, say so and bring every run. Nothing is tuned on the starts it is scored on,
   and an entry that is handed in again keeps the draw of its first pull request.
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
- [ ] the draw is that of this pull request: `python benchmark/draw.py NUMBER --check ROUND:VALUE` says "right"
- [ ] `play.py --replay` says that every game is exactly as recorded
- [ ] a person has played the untimed exam, or a model or program has taken the exam twice (`--exam`), in a world that waits and on the thinking clock (`--clock 1000`), and says the tokens of every reply, or the processor seconds
- [ ] every video, picture, drawing and document by others that I used is on the list of materials (`docs/materials.json`), and none of them is in the pull request
- [ ] an arena was measured with `arena/measure/`: its readings, its fit and two frames that the fit has not seen are there
- [ ] `python benchmark/leaderboard.py` was run and `LEADERBOARD.md` is in the pull request
- [ ] `bash tools/check.sh` ends with "all checks passed"
- [ ] no keys, account names, e-mail addresses, home folders or private prompts in any file
```

**Sizes.** 32 games are about 4 MB. Weights up to 50 MB may go into the folder; larger ones stay where they are, with a link and a SHA-256. No videos, no
datasets, no compiled programs.

**Privacy.** Read your logs before you send them. An API key that was ever in a commit is public: revoke it, then rewrite the branch.

**Authorship.** Write it with whatever tools you like; you answer for what you send. Commits and the pull request carry the names of people.

## What happens to it

1. **We read it.** Every line of code, before any of it runs on our machines. Code that is hidden, that fetches more code, or that talks to anything but its own
   model does not run here.
2. **We play it again.** Every recorded game is replayed on our side and compared state for state.
3. **We count it again.** The tables are made anew from the records, and the numbers in your description are held against them.
4. **We ask**, in the pull request, if something does not fit. If your entry would take the first place, we may ask for more games, on starts of a later draw.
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
