# Results

[RobotWCT](../README.md) &nbsp;·&nbsp; [How it works](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Scoring](SCORING.md) &nbsp;·&nbsp; [Arenas](ARENAS.md) &nbsp;·&nbsp; [Usage](USAGE.md) &nbsp;·&nbsp; [Leaderboard](../LEADERBOARD.md)

What version 2 of the game has shown so far. The board is [here](../LEADERBOARD.md); what came of version 1, its models, its human scale and its league, is [there](../version1/docs/RESULTS.md).

## Controllers hold back from the robot that they chase

<p align="center"><img src="../media/dodge.webp" width="880" alt="Left: a red robot runs past a blue one, and from the same moment on a transparent red one reaches it. Right: in nine arenas the chaser touches the evader sooner, and the chase is shorter, if the evader is blanked out of its depth image"></p>

While the game was being mended, one fault would not go away: chasers ran past the evader, and over the line, however much room the driver kept. The forecast of a robot's motion that the driver looks ahead with is good to
0.32 m a second ahead (90 times of 100) as long as the other robot is far. When that one stands within 1.1 m in front of it, it is off by 0.45 to 0.71 m, and on average the robot comes 0.05 to 0.33 m less far than foretold: it sees the other one in its depth
camera and slows down. It was trained on terrain, and an opponent, so we take it, is terrain to it. With the other robot taken out of the picture the same forecast is off by 0.06 to 0.44 m there.

What does that cost in a chase? The other robot was taken out of the picture, and nothing else changed. The fixed rules steer both robots, `wct_moves_robust_s2` moves both, 192 starts:

| the other robot is seen by | the evader stays free | caught | robots that ran off |
|---|---|---|---|
| both robots | 11.5 s | 95 % | 9 |
| the chaser alone | 10.9 s | 98 % | 4 |
| the evader alone | 9.6 s | 98 % | 0 |
| neither | 9.6 s | 99 % | 1 |

Start by start, seeing the other one costs 1.8 s a chase (95%: +1.1 to +2.5, p < 0.001) if both robots see and 1.3 s a chase (95%: +0.7 to +1.9, p < 0.001) if the chaser alone does. It is the chaser's sight that matters. A controller without eyes cannot have the fault, which may be one reason why, in version 1, the blind walker of GR00T came before the controllers that can see. Not every controller gains by looking away: the PHP student stays about as it is (17.3 s and 18.3 s).

| cerebellum | its camera | time free if it sees the other robot | if that one is blanked out |
|---|---|---|---|
| `wct_moves_robust_s2` | depth | 11.5 s, 95 % caught | 9.6 s, 99 % caught |
| `wct_walls_clean_s4` | depth | 11.7 s, 98 % caught | 10.3 s, 98 % caught |
| `wct_platforms` | depth | 14.5 s, 81 % caught | 10.4 s, 100 % caught |
| `wct_platforms_getup` | depth | 14.5 s, 93 % caught | 11.4 s, 100 % caught |
| Super Visual Mimic, released policy | depth | 14.9 s, 80 % caught | 13.2 s, 91 % caught |
| PHP student | depth | 17.3 s, 71 % caught | 18.3 s, 69 % caught |
| GR00T decoupled | none | 13.0 s, 100 % caught | the same |
| Holosoma FastSAC | none | 20.6 s, 55 % caught | the same |
| SONIC | none | 10.6 s, 100 % caught | the same |

It is not this arena alone. The same in each of World Chase Tag's nine, time free if the robots see each other and if they do not, from 64 and 32 starts each:

| arena | `wct_moves_robust_s2` | `wct_platforms_getup` | Super Visual Mimic, released policy |
|---|---|---|---|
| WCT Quad | 9.9 s, 8.7 s | 11.7 s, 10.2 s | 16.9 s, 13.3 s |
| WCT 8 m Quad | 9.6 s, 7.1 s | 8.9 s, 7.5 s | 10.0 s, 8.3 s |
| WCT 7 Quad, 2026 | 11.8 s, 10.0 s | 13.8 s, 11.0 s | 15.6 s, 13.5 s |
| WCT Backyard, 2021 | 15.6 s, 13.1 s | 16.3 s, 13.6 s | 16.0 s, 14.0 s |
| Blacklist Flight Club, 2018 | 13.7 s, 9.0 s | 14.1 s, 8.4 s | 20.2 s, 16.5 s |
| WCT 2 arena, 2017 | 16.2 s, 14.5 s | 18.3 s, 14.9 s | 16.0 s, 15.5 s |
| WCT arena, 2016 | 20.2 s, 15.2 s | 22.9 s, 18.8 s | 20.5 s, 19.9 s |
| WCT Meetup 13, 2016 | 16.6 s, 13.2 s | 19.2 s, 14.7 s | 12.4 s, 12.6 s |
| Chainstore, 2015 | 10.7 s, 8.2 s | 17.4 s, 11.8 s | 15.5 s, 13.8 s |

In 26 of these 27 cells the chase is shorter without the sight of the other robot: by 2.8 s (95%: +2.3 to +3.4) on average for `wct_moves_robust_s2`, 3.5 s (95%: +2.7 to +4.3) on average for `wct_platforms_getup`, 1.8 s (95%: +0.9 to +2.7) on average for the released policy. Of the chasers under `wct_moves_robust_s2` 35 of 576 run over the line if they see the evader, and 4 if they do not.

**The same moment, twice.** Is it the sight, or do chases differ in something else by then? A simulation can be split. In chases of the fixed rules in which the chaser sees the evader, we stopped at the moment when the two came within 2 m of each
other for the first time, with nothing between them, and went on twice from the very same state: once as it was, and once with the evader taken out of the chaser's depth image from that step on, the one difference. Without the sight the chaser touched the evader within the next second and a half in 57 % of 701 such moments, with it in 37 %; 154 evaders were caught only without it and 14 only with it, and the rest of the chase lasted 5.3 s with it and 2.9 s without (p < 0.001). All robots run under `wct_moves_robust_s2`, but for the last two rows.

The chaser that sees slows down. After 1.2 s it runs 0.2 m/s slower and is 10 cm farther from the evader, but on average no farther to the side. Where only the chaser without the sight touches, the seeing one is at that moment 21 cm behind it on its way and 21 cm beside it.

| arena | such moments | caught within 1.5 s, the evader seen | not seen | caught only if it is seen | only if it is not | from then on it stays free for, seen | not seen |
|---|---|---|---|---|---|---|---|
| WCT Quad | 192 | 49 % | 66 % | 7 | 39 | 3.8 s | 2.4 s |
| WCT 8 m Quad | 64 | 66 % | 94 % | 0 | 18 | 3.1 s | 1.2 s |
| WCT 7 Quad, 2026 | 64 | 61 % | 78 % | 0 | 11 | 2.5 s | 1.5 s |
| WCT Backyard, 2021 | 63 | 27 % | 43 % | 0 | 10 | 6.0 s | 3.6 s |
| Blacklist Flight Club, 2018 | 63 | 21 % | 48 % | 2 | 19 | 7.2 s | 3.2 s |
| WCT 2 arena, 2017 | 64 | 28 % | 47 % | 1 | 13 | 4.6 s | 2.9 s |
| WCT arena, 2016 | 63 | 17 % | 44 % | 1 | 18 | 8.9 s | 4.4 s |
| WCT Meetup 13, 2016 | 64 | 14 % | 23 % | 1 | 7 | 9.5 s | 5.3 s |
| Chainstore, 2015 | 64 | 25 % | 52 % | 2 | 19 | 4.6 s | 2.9 s |
| **all nine** | 701 | 37 % | 57 % | 14 | 154 | 5.3 s | 2.9 s |
| WCT Quad, `wct_platforms_getup` | 95 | 6 % | 23 % | 3 | 19 | 6.4 s | 3.4 s |
| WCT Quad, the released policy | 91 | 29 % | 38 % | 1 | 10 | 6.2 s | 3.8 s |

Now the other robot is blanked out of every depth image, and what stands behind it is seen, unless a controller has learned what to do about an opponent and asks for it ([`sees_robots`](../CONTRIBUTING.md#enter-a-cerebellum)). In simulation
that is a line of code. On a real robot one would have to cut the other one out of the picture and guess what it hides; that has not been tried here.

**A controller that learned not to.** So we also trained `wct_moves_robust_s2` on, for 10,000 iterations, with another robot in its depth image that is not in the world: nothing collides with it, and the motion to follow stays the same
([`train_opponent.py`](../training/train_opponent.py), under two hours on one A100). That is [`wct_moves_opponent`](../policies/wct_moves_opponent/MODEL_CARD.md), which sees its opponent in every game. How long the evader stays free:

| arena | `wct_moves_robust_s2`, the robots see each other | `wct_moves_opponent`, they see each other | `wct_moves_opponent`, blanked out | `wct_moves_robust_s2`, blanked out |
|---|---|---|---|---|
| WCT Quad | 11.2 s | 8.5 s | 8.4 s | 8.5 s |
| WCT 8 m Quad | 7.8 s | 7.0 s | 7.0 s | 7.2 s |
| WCT 7 Quad, 2026 | 11.6 s | 10.7 s | 10.7 s | 10.1 s |
| WCT Backyard, 2021 | 16.9 s | 15.9 s | 15.6 s | 14.2 s |
| Blacklist Flight Club, 2018 | 13.4 s | 8.1 s | 7.7 s | 8.1 s |
| WCT 2 arena, 2017 | 15.1 s | 14.9 s | 14.5 s | 14.0 s |
| WCT arena, 2016 | 19.7 s | 15.8 s | 14.6 s | 14.6 s |
| WCT Meetup 13, 2016 | 17.7 s | 14.0 s | 13.2 s | 13.4 s |
| Chainstore, 2015 | 10.9 s | 10.3 s | 9.2 s | 9.6 s |
| **all nine** | **13.8 s** | **11.7 s** | **11.2 s** | **11.1 s** |

With both robots in each other's sight, 96 new starts in each arena, a chase ends 2.1 s (95%: +1.6 to +2.6) earlier than on `wct_moves_robust_s2`, in every one of the nine arenas, and 7 robots run over the line instead of 45. At the moments of the test above it touches the evader within a second and a half in 45 % of 702 if it sees it, and in 48 % if it does not; before the training these were 37 % and 57 %. Not all of the fault is gone: its own sight still costs it 0.5 s (95%: +0.2 to +0.8) a chase. It has learned to look past an opponent, not yet to use what it sees of one.

## Stairs ask for sight

On the flat floors of World Chase Tag's arenas a controller does not need eyes to run: SONIC, which is blind, stands fourth of ten in [the league](../LEADERBOARD.md#cerebellums). In [towns on a hillside](ARENAS.md#arenas-whose-ground-goes-up-and-down), terraces with stairs, ledges and gates and no flat way, it does. The same ten played the same league there, everyone against everyone, from 16 starts in both roles, in twelve arenas that a number drew: 17,280 chases, the fixed rules steering both robots.

| cerebellums | flat floors: rating | they fall in | towns: rating | they fall in |
|---|---|---|---|---|
| the seven with a depth camera | −3.9 s to +1.5 s | 0.0 % to 9.8 % | −1.9 s to +3.1 s | 8 % to 19 % |
| SONIC, blind | −0.6 s | 0.1 % | −12.8 s | 57 % |
| GR00T decoupled, blind | −3.2 s | 0.1 % | −14.9 s | 59 % |
| Holosoma FastSAC, blind | −11.5 s | 0.0 % | −13.8 s | 58 % |

The three blind ones take the last three places: each of them falls in more than half of its chases. Among those that see, the order changes too: `wct_platforms_getup` is first (+3.1 s), and `wct_platforms`, first on flat floors, is third. What the camera alone is worth this does not say: the seven also had things to climb in their training, and of the three we do not know that. None of ours has had a flight of stairs. [The whole table](../LEADERBOARD.md#in-towns-on-a-hillside); `python benchmark/league.py --check records/league_towns --sample 60` plays a sample of its games again.

## The body makes the chaser, the brain the runner

The league keeps the brain and changes the body: 12,960 chases, everyone against everyone in nine arenas, the fixed rules steering both robots. As chasers the ten cerebellums lie up to 10.1 s from each other, as evaders up to 2.9 s. The exam keeps the body and changes the brain, and there it is the other way round. No brain has chased much better so far than the fixed rules, which run at the other one: these catch themselves after 7.9 s on average, the best of the 22 others that know where the other robot is after 7.8 s. But the best runner stays free from them for 28.6 s. So in a chase it is the body that has to arrive, and where to flee to is a choice among many ways that end differently. ([Both boards](../LEADERBOARD.md).)

**From the same starts.** An entrant that comes later has eight other starts, for the lottery draws them anew. So we let the two best programs play from the 16 starts of the first commercial model as well, beside the board: there the map-based MPC brain comes to +10.9 s and the planner to +8.0 s, 2.0 s (95%: −0.3 to 4.4) and 5.0 s (1.1 to 8.8) less than GPT-6.3 Astra.

**The same model, examined twice.** Gemini 4 Neon took the exam twice, by two people on two accounts: the entry on the board ([#36](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/36)) and a run of ours, both at medium effort through the Antigravity client (versions 1.6.6 and 1.6.1), with one model call per answer; no answer of either run called a tool. Where the world waits its margins are +13.8 s (the entry) and +15.1 s (our run), on the thinking clock +0.2 s and +6.3 s. Our run minus the entry is +1.3 s (−4.3 to +7.2) and +6.1 s (−0.3 to +12.2); for these ranges the eight starts that both runs share were drawn again as pairs, and the eight drawn starts of each run by themselves. On the eight shared starts alone it is −1.5 s (−9.6 to +7.7) and +1.9 s (−7.7 to +10.4), and the same start came out up to 24 s apart. The two runs differ in the account, in the version of the client and in the drawn starts, and we do not say which of these made the difference. An exam tells how a model plays on average, and not how it plays one start. Our run is not on the board; its records are kept with us.

## Where a better brain pays

<p align="center"><img src="../media/where.webp" width="1000" alt="Nine arenas from above, sorted by how long an ideal evader lasts in them, and under each the seconds that a better brain gains: nothing on the left, up to fourteen seconds on the right, and nothing anywhere for the chaser"></p>

In each of the nine arenas the planner and the map-based MPC brain played both roles against the fixed rules, everybody on the reference cerebellum, from the same 64 starts (2,880 chases). As evader the better of the two stays free 7.6 s longer than the fixed rules, mean of the nine arenas, and clearly longer in eight of them. As chaser it gains nothing on average, and something clear in one of the nine. The [exam](../LEADERBOARD.md) says the same of the language models: every one of them stays free longer than the fixed rules, and none catches more than a tenth of a second sooner.

| arena | an ideal evader lasts | the better brain gains by fleeing | and by chasing | the MPC brain gains by fleeing |
|---|---|---|---|---|
| WCT 8 m Quad | 19 moves | **+1.3 s** (+1.1 to +1.5) | 0 s (−0.1 to +0.1) | +1.0 s |
| WCT 7 Quad, 2026 | 22 moves | **+0.1 s** (−0.4 to +0.8) | +0.1 s (−0.3 to +0.6) | −0.8 s |
| WCT 2 arena, 2017 | 25 moves | **+4.8 s** (+2.9 to +6.9) | +0.7 s (−0.5 to +1.7) | −1.1 s |
| WCT Backyard, 2021 | 34 moves | **+4.9 s** (+3.5 to +6.3) | +1.8 s (+0.7 to +3.0) | +3.3 s |
| WCT Quad, 12 m | 45 moves | **+10.9 s** (+9.5 to +12.3) | −0.3 s (−0.7 to +0.1) | +5.6 s |
| Blacklist Flight Club, 2018 | 50 moves | **+7.9 s** (+6.7 to +9.1) | −0.6 s (−1.6 to +0.2) | +3.5 s |
| WCT arena, 2016 | for ever | **+12.0 s** (+9.8 to +14.0) | +0.6 s (−1.1 to +2.2) | +8.6 s |
| Chainstore, 2015 | for ever | **+12.1 s** (+8.8 to +15.1) | 0 s (−1.8 to +1.7) | +5.0 s |
| WCT Meetup 13, 2016 | for ever | **+14.0 s** (+11.4 to +16.5) | −2.3 s (−4.4 to −0.3) | +2.8 s |

Brackets: the middle 95% when the starts are drawn again. A move of the map is a second at 1.2 m a second.

How much there is to gain by fleeing well depends on the arena, and the map foretells most of it. The planner solves the chase on the floor map, as a game between two ideal runners of equal pace that walk and run but do not climb ([`humanoid/search.py`](../humanoid/search.py)). In three arenas such an evader can run round something for ever. In the others the floor that a robot reaches ends somewhere, and what counts is how far the ways lead. The nine arenas come in nearly the same order by the moves that an ideal evader lasts and by the seconds that the better brain gains (Spearman's rank correlation 0.95, p < 0.001). We chose this measure after the games. The one that we had written down before them, the share of starts from which an ideal evader is never caught, gives 0.76 (p = 0.014). The two brains use such a solution themselves; the MPC brain does not, and its gain follows the order too (0.70, p = 0.024).

**Two rails, put in and taken out.** We tried this forecast on two arenas that we changed. The Quad of 2026 had two rails between the legs of its east tower that no drawing of the Quad shows. They shut its east side. We took them out, and put the same two into the 12 m Quad: 128 starts each, the evader at the same places with and without them. In the 12 m Quad the forecast holds. An ideal evader lasts 26 moves there with the rails instead of 45, and the gain of the map-based MPC brain falls from +10.5 s to +6.6 s. In the Quad of 2026 it fails. An ideal evader lasts 35 moves without the rails instead of 22, but the gain hardly changes (+0.6 s with them, +1.2 s without), for there everybody stays free longer, the fixed rules too (14.9 s instead of 10.1 s). The map shows why. Without the rails the evader of the fixed rules lasts 34 of the 35 moves by itself; in the 12 m Quad it lasts 22 of 45. So a long way out helps every evader, and a better brain pays where a simple one does not find it.

So whoever enters a brain has most to gain as the evader, and nobody has yet shown a chaser that catches sooner than "run at the other" in more than one arena. The 12 m Quad, where the exam is held, is one of the arenas that tell brains apart.

## On stairs, the body decides both roles

On flat floors a better brain keeps an evader free for longer ([above](#where-a-better-brain-pays)). In [towns on a hillside](ARENAS.md#arenas-whose-ground-goes-up-and-down) it does not, so far. The planner and the map-based MPC brain played the fixed rules in twelve of them, in both roles, from the same 16 starts in each as the rules themselves, all robots on `wct_platforms`: 768 chases, in a world that waits.

| brain | role | seconds gained on the fixed rules (95 of 100) | ends with a tag, of 192 | it falls or runs out itself |
|---|---|---|---|---|
| the fixed rules | evader | 0 | 101 | 22 |
| the planner | evader | 0.0 s (−2.4 to +2.7) | 86 | 30 |
| the map-based MPC brain | evader | +1.3 s (−0.3 to +2.8) | 46 | 59 |
| fine-tuned Qwen3.5-2B | evader | −1.4 s (−3.3 to +0.4) | 79 | 52 |
| the fixed rules | chaser | 0 | 101 | 60 |
| the planner | chaser | −0.6 s (−2.6 to +1.1) | 91 | 62 |
| the map-based MPC brain | chaser | +0.1 s (−2.2 to +2.3) | 97 | 61 |
| fine-tuned Qwen3.5-2B | chaser | −5.9 s (−7.1 to −4.7) | 27 | 54 |

The map-based MPC brain flees well: it is tagged in 46 chases, where the fixed rules are in 101. But it falls or runs out in 59, where they do in 22, and the seconds are gone. The body gives out before the plan pays. The bodies meanwhile lie far apart in these towns: the chasing halves of [their ratings](../LEADERBOARD.md#in-towns-on-a-hillside) by 13.2 s, the fleeing halves by 4.8 s. We had written down before the games that neither planner would gain more than four seconds as evader, nor anything beyond chance as chaser. Room for an entry: a brain that knows what its body can do on a stair, or a body that can do there what the brain asks.

[The model that was fine-tuned for the exam](#a-brain-trained-for-the-exam-away-from-the-exam) played the same 384 chases. It was trained in the flat arena of the exam alone: as chaser it catches 5.9 s later than the fixed rules and touches the evader in 27 of 192 chases, where they touch it in 101; as evader it is level with them.

```bash
python benchmark/play.py --match search@platforms,rules@platforms --arena map_101 --seeds 16 --from-seed 46000 --out runs/town      # one town, the planner in both roles
```

## A brain trained for the exam, away from the exam

The first place on both boards belongs to a model that was trained for this game ([#33](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/33)): a Qwen3.5-2B, fine-tuned on the answers of two teachers that learned the game against the fixed rules and nobody else, the opponent of the exam. Its author wrote with the entry that what it is worth against another opponent, in another arena or under another cerebellum had not been measured. We measured it, with the same weights, which are public now ([`RobotWCT/Qwen3.5-2B-RobotWCT-v2`](https://huggingface.co/RobotWCT/Qwen3.5-2B-RobotWCT-v2)), on a card of ours: its two exams once more, and 1,920 chases away from them. The exams came out as entered: +19.7 s where the world waits and +20.8 s on the thinking clock (entered: +20.4 s and +20.8 s). In each exam 30 of the 32 chases ended in the same state as in the entry; in 4 and 6 chases the model gave another answer to the same text at some point, at temperature 0, on another card.

| arena | as evader: longer free than the fixed rules | longer free than the map-based MPC brain | as chaser: sooner caught than by the fixed rules | sooner caught than by the map-based MPC brain |
|---|---|---|---|---|
| WCT Quad, 12 m, the arena of the exam | **+18.6 s** (+17.0 to +20.1) | +7.7 s (+6.0 to +9.0) | **+0.5 s** (+0.2 to +0.9) | +0.8 s (+0.4 to +1.3) |
| WCT Backyard, 2021 | **+10.6 s** (+8.7 to +12.5) | +5.7 s (+3.7 to +7.6) | **−6.2 s** (−9.3 to −3.2) | −8.0 s (−10.7 to −5.3) |
| WCT arena, 2016 | **+4.3 s** (+2.0 to +6.7) | −7.7 s (−10.2 to −5.2) | **−9.8 s** (−11.9 to −7.5) | −10.3 s (−12.8 to −7.9) |
| Chainstore, 2015 | **+0.1 s** (−1.9 to +2.2) | −11.9 s (−14.4 to −9.5) | **−17.3 s** (−19.6 to −14.8) | −17.2 s (−19.3 to −15.0) |
| WCT 2 arena, 2017 | **−0.2 s** (−1.9 to +1.6) | −5.0 s (−7.4 to −2.8) | **−9.2 s** (−11.5 to −7.0) | −9.9 s (−12.1 to −7.8) |
| WCT 8 m Quad | **−2.1 s** (−2.6 to −1.7) | −3.4 s (−3.8 to −3.0) | **−15.8 s** (−18.2 to −13.2) | −15.7 s (−18.1 to −13.1) |
| Blacklist Flight Club, 2018 | **−2.4 s** (−3.1 to −1.6) | −9.2 s (−10.9 to −7.6) | **−21.2 s** (−22.1 to −20.0) | −20.6 s (−21.8 to −19.1) |
| WCT 7 Quad, 2026 | **−2.7 s** (−4.2 to −1.0) | −2.8 s (−4.5 to −1.0) | **−11.8 s** (−14.1 to −9.4) | −11.9 s (−14.2 to −9.3) |
| WCT Meetup 13, 2016 | **−5.5 s** (−7.1 to −3.9) | −19.5 s (−21.6 to −17.2) | **−10.6 s** (−13.2 to −8.0) | −8.3 s (−11.3 to −5.1) |

Each number compares it with a program in the same role, against the fixed rules as opponent, on the reference cerebellum and from the same 64 starts in every arena; a minus says that the program does better. Brackets: the middle 95% when the starts are drawn again.

In the arena of the exam it stays free 18.6 s longer than the fixed rules and 7.7 s longer than the map-based MPC brain, the best of the programs where the world waits, and it catches a little sooner than both. In the eight other arenas it catches later than either of them in every one, later than the fixed rules by 6 to 21 s. As evader it is clearly better than the fixed rules in two of the eight and clearly worse in four; the map-based MPC brain stays free longer than it does in seven, and shorter in one, the Backyard of 2021.

Its lead goes with the arena and not with the body: under three other cerebellums in the 12 m Quad it stays free 17 to 18 s longer than the fixed rules do under the same one. Nor is it owed to the opponent of the exam alone: chased there by the map-based MPC brain in place of the fixed rules, it stays free 23.0 s, 4.9 s (3.3 to 6.6) longer than that brain in the same seat. In the two other arenas where it met that opponent, the Quad of 2026 and the Backyard of 2021, it is behind that brain or level with it in both roles.

So a margin on the board says how a brain plays one arena against one opponent, and an entry that was trained for the exam has learned that much. Whoever compares it with the entries that came to the exam untrained should read this table beside the board.

## What suits one controller makes another fall

The driver keeps the hips of a robot off structures, on the way that it foresees: by 0.24 m, also if it goes on for 0.15 s more as it goes. We had found that for our own reference and given it to all. Under it the PHP student, which was trained for parkour, fell in 27 of 96
chases in the 12 m arena, mostly off one and the same table in its middle: when it passes close by, it climbs onto it. With twice the room it fell in 5. So we gave it that, by a trial in this arena alone, and it was wrong again: in the 8 m arena many ways are narrower than that, and the robot stayed outside. From the same starts it was free from the reference 14.6 s less than the reference from it, and 2.5 s less once the driver let it in.

Two things came of it. Where the way on is narrower than its margin, the driver now takes what room there is. And the margins are tried where the league is played: each controller with five pairs of them in each of the nine arenas, 1,440 chases against the reference
([`humanoid/course.py`](../humanoid/course.py)). Where another pair is better than the least by more than two seconds, the two play again from 64 new starts, and it is kept if it leads by as much again, and clearly. Of the 90 pairs of a controller and an arena 19 came to a second trial, and one was changed by it: PHP student keeps 0.32 m and 0.30 s in WCT Quad, worth +4.5 s a start there.

| cerebellum | with the least room it stays free longer than the reference from it by, mean of nine arenas | falls in 288 chases | arenas in which another pair was better at first, by more than two seconds | kept after the second trial |
|---|---|---|---|---|
| `wct_moves_robust_s2` | +0.0 s | 0 | WCT Meetup 13, 2016 | the least room everywhere |
| `wct_walls_clean_s4` | −1.1 s | 2 | WCT arena, 2016; WCT Meetup 13, 2016 | the least room everywhere |
| `wct_platforms` | +1.4 s | 0 | Chainstore, 2015 | the least room everywhere |
| `wct_platforms_getup` | +0.3 s | 0 | WCT arena, 2016; WCT Meetup 13, 2016 | the least room everywhere |
| `wct_platforms_sprint` | +0.9 s | 1 | WCT Meetup 13, 2016; Chainstore, 2015; WCT arena, 2016 | the least room everywhere |
| Super Visual Mimic, released policy | −3.3 s | 27 | WCT Quad; WCT 8 m Quad; Blacklist Flight Club, 2018; WCT arena, 2016; Chainstore, 2015 | the least room everywhere |
| PHP student | −1.9 s | 12 | WCT Quad; WCT arena, 2016 | WCT Quad: 0.32 m and 0.30 s |
| GR00T decoupled | −3.3 s | 0 | – | the least room everywhere |
| Holosoma FastSAC | −11.1 s | 0 | – | the least room everywhere |
| SONIC | −1.0 s | 1 | WCT Backyard, 2021; WCT arena, 2016; Chainstore, 2015 | the least room everywhere |

## A crossing pays only if it is quicker than the way round

Three of the cerebellums were trained to cross platforms, and they do. It hardly shows in a chase. Two of them take long over it; the third, `wct_platforms_sprint`, does it in stride, but the driver seldom takes a crossing, and its games come out level with those of `wct_platforms_getup` so far. From the run-up point until the robot is down on the other side, in the 12 m arena:

| cerebellum | sides that it crosses safely | seconds for one, median | as far as it runs in that time |
|---|---|---|---|
| `wct_platforms` | 5 of 25 | 8.4 s | 20 m |
| `wct_platforms_getup` | 8 of 27 | 8.5 s | 19 m |
| `wct_platforms_sprint` | 9 of 31 | 3.9 s | 9 m |
| `wct_moves_robust_s2` | 1 of 26 | 9.5 s | 22 m |
| GR00T decoupled | 0 of 10 | – | – |

In 1,232 moments of chases in this arena we compared the way round, on foot, with the ways over all 25 sides of platforms that any of the cerebellums was tried on. A crossing would have been the quicker way in 27 % of them if it took one second from the beginning of its run-up, in 24 % at three seconds and in 21 % at five, and in none from 8 seconds on. So what would help a chaser is not another platform that it crosses safely, but one that it crosses fast, as an athlete does, in stride.

And quicker is not enough. As long as the driver took a crossing whenever it was the shorter way, the chasers of `wct_platforms_getup` crossed in 7 of 96 chases, and in those they needed 6.1 s longer than from the same starts without that skill: in the middle of a crossing a robot cannot follow what the other one does. Now the driver begins one only if it saves two seconds or more. With the crossings of today that happened once in 192 chases.

## What is left of the holes

Three players know of the holes that version 1 had and play nothing else ([`humanoid/exploits.py`](../humanoid/exploits.py)); a fourth only stands. In 1,024 chases by the fixed rules all four together got away 5 times. The best of them, the one that runs along the edge, over the line if it can, stays free for 10.0 s, the honest runner for 9.2 s, 0.8 s less: a good habit, no longer a hole. The one that climbs needs a body that can: on `wct_platforms_getup` it stays free for 5.0 s, and the honest runner on the same body for 11.1 s. [All of them, in both versions](SCORING.md#what-version-2-mends).
