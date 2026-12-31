# What must a hand withstand?

A 33.34 kg G1 model weighs **327 N**. Two hands that share the weight equally each support **164 N**. A second question matters for parkour. How quickly must a moving robot lose its downward momentum when it closes its hands on a bar?

We measured two different tasks. In 192 recorded chases the largest hand–obstacle force was **514 N** at the benchmark time step. In a separate simulation, a two-handed catch at 1 m/s with extended arms produced a **1.46 kN** peak on the more heavily loaded hand. Averaged over the most demanding 20 ms, the load reached **1.03 kN**. The catch uses an ideal grip. Its peak depends strongly on the constraint settings.

**Scope.** These are estimates of the loads that the task places on the robot. The model has no articulated fingers, tendon or gear failure, material strength, or calibrated slip law. A real hand's failure load, safety margin and service life remain unknown.

![Left, peak contact forces during 51 encounters with obstacles. Right, four force traces from a two-handed bar catch.](hand_loads/loads.webp)

## Experiment 1. How often does a hand hit the course?

We replayed all 32 version 2 games in each of six built-in program exams on the 12 m Quad. Each program played the fixed rules with Moves-robust on both robots, from the same 16 starts in both roles. The six series share a draw and can repeat a trajectory. They span 2,207.98 s of scored play. All 192 replays matched the recorded outcome, time, summary apart from runtime, decisions and saved states. The saved positions run at 25 Hz. We read forces from the physics solver at **200 Hz** during a fresh replay.

| Program | Games with hand–obstacle contact | Games played |
|---|---:|---:|
| Search | 10 | 32 |
| Percher | 4 | 32 |
| Edger | 3 | 32 |
| Hider | 2 | 32 |
| Wander | 2 | 32 |
| Still | 0 | 32 |
| **Total** | **21** | **192** |

One event is a contiguous run of solver steps with a nonzero obstacle force on the same hand of the same robot. Multiple simultaneous contact points on that hand contribute to one vector sum. A gap of one step starts a new event. We include only complete steps ending by the verdict. The detector uses the spherical hand geom of radius 40 mm. It excludes other parts of the arm, self-contact and the floor. A legal tag can involve another part of the body.

| Statistic over 51 events | Median | 95th percentile | Maximum |
|---|---:|---:|---:|
| Peak resultant force (N) | 83.5 | 226.6 | 514.1 |
| Magnitude of the vector impulse (N·s) | 0.97 | 4.20 | 8.37 |
| Peak external moment about the wrist-yaw link origin (N·m) | 2.11 | 5.61 | 13.76 |
| Duration (ms) | 15 | 45 | 70 |

These percentiles use linear interpolation. Giving every game one peak, including zero in games without contact, gives a median of 0 N and a 95th percentile of 190 N. Counting each distinct sequence of saved positions once leaves 137 trajectories, 15 with contact and 42 events. The median and 95th percentile of those event peaks are 80.5 and 246.9 N. The maximum is unchanged. The ramp and one of its posts account for 49 of 51 events. This is a description of one course and one low-level controller. It does not estimate the probability of damage.

### Does the largest hit survive a smaller time step?

The left hand of the chaser in [Wander game 22](../records/exam/wander/g22_wander_vs_rules_seed921449.result.json) hit `ltb_top` at 19.710 s. We saved the full integration state at 19.700 s and replayed 80 ms under the same sequence of motor targets. Only the solver time step changed. Each run produced one hit.

| Step (ms) | Contact duration (ms) | Peak (N) | Impulse (N·s) | Peak wrist moment (N·m) |
|---:|---:|---:|---:|---:|
| 5 | 50 | 514 | 8.37 | 13.76 |
| 2.5 | 52.5 | 472 | 8.22 | 13.34 |
| 1.25 | 55 | 471 | 8.31 | 13.29 |

This local check preserves the approach. It cannot tell us how a full game would change with a different time step. The impulse varies less than the sampled peak. For sensing and bench tests, keep the whole waveform and the interval over which it was measured.

## Experiment 2. What happens when the robot catches a bar?

None of these games used the optional grip. We therefore built a separate stress test with the same floating-base G1, gravity, actuator limits and [point grip](../humanoid/hands.py). A horizontal 48 mm diameter bar lies within the model's 20 mm reach. Once closed, a compliant point constraint ties the hand to the world and leaves it free to rotate. It can transmit unlimited force. There is no learned catch policy here.

The body starts above the floor. All joints initially have zero relative velocity and the motors hold their initial target angles. We give the whole robot a prescribed initial downward speed. The solver advances all subsequent motion. Shoulder roll starts at ±0.64 rad, separating the hands. The initial gap is about 5 mm. We reject initial collisions, joint-limit violations and nonzero starting actuator forces. The main sweep has **324 configurations** and 432 loaded-hand records.

| Variable | Values |
|---|---|
| Grip | Both hands, left only, right only |
| Initial elbow bend relative to the high-reach pose | 0°, 45°, 90° |
| Initial downward speed | 0, 0.5, 1, 2 m/s |
| Solver step | 5, 2.5, 1.25 ms |
| Grip constraint time constant | 10, 20, 40 ms at damping ratio 1 |

At rest, the vertical forces averaged over seconds 2–3 were 164.5 N on the left and 162.5 N on the right with extended arms and the default settings. One hand alone carried about 327 N. Across all static settings the sum differed from body weight by at most 0.13 N. The initial transient below at 0 m/s occurs as the grip takes up the load.

### Two hands, extended arms, 349 mm apart

The following values describe the right hand, which has the larger peak in these four runs. We use the 5 ms step and 10 ms time constant of the benchmark. Each column covers the first 100 ms. The final column is the peak of the external moment about the right wrist, which differs from motor torque.

| Initial speed (m/s) | Peak (N) | Highest 20 ms mean (N) | Impulse (N·s) | Wrist moment (N·m) |
|---:|---:|---:|---:|---:|
| 0 | 219 | 208 | 16.4 | 0.56 |
| 0.5 | 796 | 579 | 24.8 | 1.86 |
| 1 | 1,462 | 1,031 | 33.2 | 3.25 |
| 2 | 2,803 | 1,942 | 50.0 | 5.65 |

For a complete stop in time $T$, with gravity and the hands providing the only external forces, the average total upward force is $m(g+v/T)$. At 1 m/s and 100 ms, equal load sharing would require an average of **330 N per hand**. The simulation gives vertical impulses of 32.74 and 33.09 N·s and a final vertical speed of −0.007 m/s. The short peak is much larger than this full-window average. If four fingers carried the entire static vertical load equally with no palm support, each would carry approximately 41 N vertically. This illustrative load split cannot recover local contact forces.

### Which changes matter?

| Step (ms) | Time constant (ms) | Higher hand peak (N) | Highest 20 ms mean (N) | Largest grip-point separation (mm) |
|---:|---:|---:|---:|---:|
| 5 | 10 | 1,462 | 1,031 | 5.9 |
| 2.5 | 10 | 1,518 | 1,027 | 6.6 |
| 1.25 | 10 | 1,530 | 1,026 | 6.9 |
| 5 | 20 | 813 | 703 | 14.4 |
| 5 | 40 | 448 | 436 | 35.4 |

These are the same 1 m/s catches. The 20 ms mean changes little as the solver step shrinks. A softer point constraint produces a lower peak at the cost of much greater displacement. At the softest setting, displacement reaches 88 mm in the full sweep. This is numerical constraint error and cannot be read as the travel of a particular hand. At the default settings, varying hand spacing from 283 to 416 mm gives peaks of 1,460 to 1,467 N in the extended-arm catch.

## Experiment 3. Would a grip with an overload release stay closed?

We held the hand spacing at 300 mm, adjusted shoulder roll and repeated the test with three initial arm postures. A hypothetical switch opens **both** hands after the first complete 20 ms window in which either hand's norm of the mean force vector, exceeds the threshold. It never closes again. The solver continues for 500 ms in total. We ran 72 cases with 3 postures, 3 initial speeds (0, 1 and 2 m/s), 4 thresholds (200, 500, 1,000 and 2,000 N) and 2 steps (5 and 1.25 ms). Thresholds are illustrative engineering choices.

The table shows 1 m/s at a 5 ms step. The first three numeric columns come from the corresponding catch **without** release. The last two come from separate dynamic runs with the 500 N switch enabled.

| Bend | Peak by 100 ms (N) | Peak by 500 ms (N) | Highest 20 ms mean by 500 ms (N) | Opens at | Centre of mass descent by 200 ms |
|---|---:|---:|---:|---:|---:|
| 0° | 1,460 | 1,460 | 1,029 | 20 ms | 164 mm |
| 45° | 516 | 516 | 497 | Still closed at 500 ms | 24 mm |
| 90° | 426 | 511 | 504 | 125 ms | 153 mm |

At 1.25 ms steps, the same switch opened at 20 ms and 122.5 ms for the first and last poses. It stayed closed at 45°. The latter two 20 ms loads lie within 1% of the threshold. Those decisions are sensitive to the assumed switch. The 90° pose moves the unbroken grip's peak to 115 ms. Both bent poses reach a wrist actuator limit within 100 ms. Testing only the first 100 ms or optimising only the peak at the hand would miss part of the problem.

## What would establish a real limit?

Manufacturers report different tasks. These examples illustrate the missing evidence.

| Published specification | What it describes |
|---|---|
| [Unitree Dex3-1](https://www.unitree.com/Dex3-1/) | A 0.5 kg maximum load for a specified grasp on a 5 cm hard round object |
| [WUJI Hand 2](https://www.wuji.tech/en/hand2) | Peak fingertip force of at least 12 N. The [2.2 prototype manual](https://docs.wuji.tech/en/wuji-hand2/v2.2/specs) distinguishes its configuration from the final product. |
| [INSPIRE RH56E2](https://en.inspire-robots.com/product/rh56e2/) | A 30 N fingertip grip force and 15 kg overall load capacity |
| [RobotEra XHAND 1](https://docs.cloud.robotera.com/en/manuals/XHAND-1/v4.0/) | 25 kg with the palm up and 8 kg in a specified vertical bottle grasp |

None of these figures establishes a dynamic rating for the same bar, wrist, loading direction and duration. Even the palm-up and bottle figures for one product differ by more than a factor of three. We cannot infer that a named hand would fail, or that all existing hands fall short.

A useful hardware report would give the following measurements for a specific hand, wrist adapter and robot.

1. **Load path.** Measure six-axis wrist load and contact distribution over the fingers and palm. Report bar diameter, finish, friction, joint pose, mounting geometry and whether the fingers hook round the bar.
2. **Compliance and retention.** Characterise force versus displacement, slip and release delay in a guarded instrumented fixture. Compare the peak, the 20 ms mean, impulse and residual deformation for the same input pulse. Record sampling rate, bandwidth, filtering and uncertainty.
3. **Repeated loading.** Report the number of cycles, variation across specimens, backlash, temperature and the first loss of function. Separate grip slip, motor saturation and structural damage.
4. **Control.** Test whether the arms can lengthen the stop without exceeding wrist limits or losing body clearance. Check for delayed peaks. A validated grip model would require measured compliance and failure data before making a hardware claim.

The example settings here are simulation inputs. Physical testing needs a separate engineering risk assessment.

## Calculation and reproduction

In [MuJoCo](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-contactforce), we read each contact wrench after the second part of a physics step, rotate it into world coordinates and take the force on the hand. With $p_i$ the contact position and $w$ the wrist-yaw link origin, the net external moment is $\sum_i ((p_i-w)\times F_i + M_i)$. We use $\max_t\|\sum_i F_i(t)\|$ for peak force, the norm of the integrated force vector for impulse, and the largest norm of a moving average vector for the 20 ms statistic. Equality forces use the three translational rows of the active connect constraint. The sum agrees with the free base's translational constraint force. The whole-body vertical impulse discrepancy is at most 1.47 N·s over the full sweep at 5 ms and 0.36 N·s at 1.25 ms. It is under 0.01 N·s for the four reference curves.

Use the [benchmark setup](../README.md#quick-start) and the existing recorded games. We used Python 3.11, MuJoCo 3.16.0 and the pinned x86-64 CPU environment. The study uses version 2 records as of [5485ea70](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/5485ea70cc03f162108023c155bbff342e35c861/Benchmark_WCT). Run from `Benchmark_WCT/`.

```bash
python tools/hand_loads.py --out runs/hand_loads --workers 8
for file in docs/hand_loads/*.csv; do cmp "$file" "runs/hand_loads/$(basename "$file")"; done
```

[Source](../tools/hand_loads.py) · [Games including zeros](hand_loads/games.csv) · [Contact events](hand_loads/contacts.csv) · [Hit refinement](hand_loads/refinement.csv) · [Full sweep](hand_loads/bar.csv) · [Both hand traces](hand_loads/trace.csv) · [Spacing sweep](hand_loads/width.csv) · [Matched spacing](hand_loads/fixed.csv) · [Release tests](hand_loads/release.csv)

A blank steady force means the run started in motion. A blank opening time means the grip stayed closed through 500 ms. The sampled peak is the largest solver value and can miss faster transients. Step size and compliance sweeps describe sensitivity to model assumptions. They do not supply confidence intervals for hardware.
