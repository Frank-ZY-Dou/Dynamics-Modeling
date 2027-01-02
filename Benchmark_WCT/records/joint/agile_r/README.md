# Agile R on the 12 m Quad

Can a chaser intercept a runner that can take the same shortcuts? Both robots can duck under the bench and cross the diagonal brace.
The [first two chases](https://raw.githubusercontent.com/xsy27/Dynamics-Modeling/c4fb8fd51be9d8545beb328dae9748eae71764c4/r19-quad.mp4) show the chaser choosing where to cross again after it comes out.

In 32 paired starts against an R19.11 chaser, the R19.11 evader stayed free for 30 seconds 14 times when it planned for a chaser
that stayed on the floor and 23 times when it allowed the chaser the same crossings. In a second set the counts were 28 and 42 of 64.
Only the evader's estimate changed. Both controllers could use the crossings in every game.

| Evader's estimate | 94120–94151 | 95000–95063 |
|---|---:|---:|
| The chaser goes round | 14 of 32 | 28 of 64 |
| The chaser can cross | 23 of 32 | 42 of 64 |

These are development games with the version 2 referee at `c9848778`. Each controller reads the other robot's position at 50 Hz,
knows the layout and sets its own joint targets. The world waits. The games count towards neither board.
[Agile V11](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/34) plays under the fixed rules in the league.

## Repeat the comparison

[Code and weights](https://codeload.github.com/xsy27/Dynamics-Modeling/zip/c4fb8fd51be9d8545beb328dae9748eae71764c4) · [Model hashes](https://github.com/xsy27/Dynamics-Modeling/blob/c4fb8fd51be9d8545beb328dae9748eae71764c4/r18/models.json) · [CPU setup](https://github.com/xsy27/Dynamics-Modeling/blob/c4fb8fd51be9d8545beb328dae9748eae71764c4/r19/README.md)
· [Game fingerprints](https://github.com/xsy27/Dynamics-Modeling/blob/c4fb8fd51be9d8545beb328dae9748eae71764c4/r19/results/traces.csv)

After unpacking, `python r19/report.py` recounts the results with the Python standard library.
After the CPU setup, run these commands from the archive's `r19` directory. The second repeats the experiment with seven settings
per start, including the two above, and checks the scores and recorded arrays. The extra choices test a change of direction.

```bash
python run.py check
python run.py forks runs/forks
```

The [wider comparison](https://github.com/xsy27/Dynamics-Modeling/blob/c4fb8fd51be9d8545beb328dae9748eae71764c4/r19/results/games.csv) also includes opponents that choose goals every 0.5 seconds.
It mixes observation rates, unlike the paired comparison here.

## How often must the robot see the other one?

We repeated the same 384 games on the 12 m Quad, changing only when R19.11 gets the other robot's position.
It holds each reading until the next one. Its runner can still react every 20 ms. The opponents keep their usual clocks.

| Position updates | Chases won | Seconds to catch | Escapes won | Seconds free | Own falls / exits |
|---|---:|---:|---:|---:|---:|
| 50 Hz | 142 / 160 | 15.11 | 192 / 224 | 28.42 | 0 / 0 |
| 20 Hz | 141 / 160 | 15.13 | 191 / 224 | 28.45 | 0 / 0 |
| 10 Hz | 140 / 160 | 15.16 | 191 / 224 | 28.44 | 0 / 1 |
| 5 Hz | 142 / 160 | 15.50 | 198 / 224 | 28.80 | 0 / 1 |
| 2 Hz | 123 / 160 | 17.44 | 193 / 224 | 28.67 | 0 / 0 |

With two readings a second the chaser still won all 64 games against the fixed rules. Its wins fell from
32 to 25 against Map MPC and from 46 to 34 against the two R18 opponents. Extrapolating from the last two readings
brought the total to 134 / 160, with one fall. Both exits above occurred on the same start.

These games share 32 starts (94120–94151). Two extra opponents only chase. All times include failed chases at 30 seconds.
The chaser starts inside at (0.30, −2.60). The 384 full-rate trajectories matched the earlier ones.
[All eight settings and 3,072 game fingerprints](https://github.com/xsy27/Dynamics-Modeling/tree/0ba90d9b105329afbaaaf2252c0e35f57b5421c9/observations) · [CPU code and weights](https://codeload.github.com/xsy27/Dynamics-Modeling/zip/0ba90d9b105329afbaaaf2252c0e35f57b5421c9).
