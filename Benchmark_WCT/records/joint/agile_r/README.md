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
