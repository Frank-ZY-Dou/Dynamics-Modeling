# Leaderboard

The board of [version 2 of the game](docs/SCORING.md#what-version-2-mends), played since 29 December 2026. Version 1's is [here](version1/LEADERBOARD.md).

| | what it is | what it does | examples |
|---|---|---|---|
| **Brain** | the high-level controller | reads where both robots are every 0.5 s and answers where its robot should go | a language model, an agent, any program |
| **Cerebellum** | the low-level controller | turns "go there" into 29 joint targets at 50 Hz, and brings the crossings its driver has proven | [`policy/`](policy), [`policies/wct_walls_clean_s4/`](policies/wct_walls_clean_s4), Super Visual Mimic's released policy |

Brains are compared on the same cerebellum, by one exam that is the same for all. Cerebellums are compared under the same brain, in a league. Both kinds of entry are welcome as pull requests:
[enter a brain](CONTRIBUTING.md#enter-a-brain), [enter a cerebellum](CONTRIBUTING.md#enter-a-cerebellum).

<!-- tables: written by benchmark/leaderboard.py; do not edit by hand -->

## Brains

*The exams of version 2 are being played.*

### On the thinking clock

*No brain has taken it in version 2 yet.*

### Head to head

*No two brains have met in version 2 yet.*

## Cerebellums

*The league of version 2 is being played.*

## What was entered

| brain | source | settings |
|---|---|---|
| **Fixed rules (the reference brain)** | this repository: [`humanoid/agents.py`](humanoid/agents.py) | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) |

| cerebellum | what | source | licence of the weights |
|---|---|---|---|
| **`wct_moves_robust_s2`** | Super Visual Mimic's network retrained for this arena, with turns on the spot ([model card](policy/MODEL_CARD.md)) | trained for this benchmark ([`training/`](training)) with the training code of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) ([Liu et al., 2026](docs/REFERENCES.md#liu2026)) at commit `6db2a22`, on its clips rebuilt for this arena and on moves made with the motion matcher of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) ([Wu et al., 2026](docs/REFERENCES.md#wu2026)) | Apache-2.0 |
| **`wct_walls_clean_s4`** | the same network trained on clips with walls beside the way, without randomized motor gains and pushes ([model card](policies/wct_walls_clean_s4/MODEL_CARD.md)) | trained for this benchmark ([`training/`](training)) with the training code of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) ([Liu et al., 2026](docs/REFERENCES.md#liu2026)) at commit `6db2a22`, on its clips rebuilt for this arena and on moves made with the motion matcher of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) ([Wu et al., 2026](docs/REFERENCES.md#wu2026)) | Apache-2.0 |
| **Super Visual Mimic, released policy** | as its authors released it; it does not turn on the spot | the authors of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) ([Liu et al., 2026](docs/REFERENCES.md#liu2026)): the policy of their web demo, [supervisualmimic.github.io](https://github.com/SuperVisualMimic/supervisualmimic.github.io) at commit `1cbf225`, not changed here | Apache-2.0 |
| **GR00T decoupled** | the decoupled whole-body control of GR00T N1.5 and N1.6 for legs and waist, blind, with the arms held still ([model card](policies/groot_decoupled/MODEL_CARD.md)) | NVIDIA: [GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) at commit `1e1ec4f`, not changed | NVIDIA Open Model License |
| **Holosoma FastSAC** | Amazon FAR's walking policy for the G1, told a speed and a turning rate, blind ([model card](policies/holosoma_fastsac/MODEL_CARD.md)) | Amazon FAR: [Holosoma](https://github.com/amazon-far/holosoma) ([Amazon FAR et al., 2025](docs/REFERENCES.md#holosoma2025)) at commit `efd7676`, not changed | Apache-2.0 |
| **PHP student** | the depth student of Perceptive Humanoid Parkour, as its authors released it: steps, climbs and runs; it does not turn on the spot ([model card](policies/php_student/MODEL_CARD.md)) | the authors of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) ([Wu et al., 2026](docs/REFERENCES.md#wu2026)): their release `student-assets-v1`, not changed | Apache-2.0 |
| **SONIC** | NVIDIA's motion tracker with its planner: the planner draws a motion from a speed and a direction, the tracker follows it; blind ([model card](policies/sonic/MODEL_CARD.md)) | NVIDIA: [GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC) ([Luo et al., 2025](docs/REFERENCES.md#luo2025)) at revision `6733128`, not changed; its networks (865 MB) are fetched by [`humanoid/fetch_sonic.py`](humanoid/fetch_sonic.py), not included | NVIDIA Open Model License |
| **`wct_platforms`** | the same network trained further on run-ups that start off the ideal line and on low, thin decks: crosses platforms more often ([model card](policies/wct_platforms/MODEL_CARD.md)) | trained for this benchmark ([`training/`](training)) with the training code of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) ([Liu et al., 2026](docs/REFERENCES.md#liu2026)) at commit `6db2a22`, on its clips rebuilt for this arena and on moves made with the motion matcher of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) ([Wu et al., 2026](docs/REFERENCES.md#wu2026)) | Apache-2.0 |
| **`wct_platforms_getup`** | the network of `wct_platforms` trained further to get up after a fall ([model card](policies/wct_platforms_getup/MODEL_CARD.md)) | trained for this benchmark ([`training/`](training)) with the training code of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) ([Liu et al., 2026](docs/REFERENCES.md#liu2026)) at commit `6db2a22`, from the weights of `wct_platforms`, on its clips rebuilt for this arena and on moves made with the motion matcher of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) ([Wu et al., 2026](docs/REFERENCES.md#wu2026)) | Apache-2.0 |

<!-- end of tables -->

These tables are counted from [`records/`](records) by [`benchmark/leaderboard.py`](benchmark/leaderboard.py); none of their numbers is typed in. An entry stays as long as its records replay.
