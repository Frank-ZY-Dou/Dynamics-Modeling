# Leaderboard

The board of [version 2 of the game](docs/SCORING.md#what-version-2-mends), played since 29 December 2026. Version 1's is [here](version1/LEADERBOARD.md).

| | what it is | what it does | examples |
|---|---|---|---|
| **Brain** | the high-level controller | reads where both robots are every 0.5 s and answers where its robot should go | a language model, an agent, any program |
| **Cerebellum** | the low-level controller | turns "go there" into 29 joint targets at 50 Hz, and brings the crossings its driver has proven | [`policy/`](policy), [`policies/wct_walls_clean_s4/`](policies/wct_walls_clean_s4), Super Visual Mimic's released policy |

Brains are compared on the same cerebellum, by one exam that is the same for all. Cerebellums are compared under the same brain, in a league. Both kinds of entry are welcome as pull requests:
[enter a brain](CONTRIBUTING.md#enter-a-brain), [enter a cerebellum](CONTRIBUTING.md#enter-a-cerebellum).

[Jump to the V2 Human Scale](#brains-on-the-human-scale)

<!-- tables: written by benchmark/leaderboard.py; do not edit by hand -->

## Brains

| | brain | margin | caught, as chaser | average chase time | escaped, as evader | average time free | falls, exits | valid answers | tokens an answer | records |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Qwen3.5-2B, fine-tuned for this game** | **+20.4 s**<br><sub>+17.9 to +22.8, p < 0.001;<br>drawn starts alone +21.5</sub> | 16 of 16 | 8.2 s | 14 of 16 | 28.6 s | 0, 0 | 1167 of 1167 | – | [`records/exam/qwen35-2b-sft`](records/exam/qwen35-2b-sft) |
| 2 | **Gemini 4 Carbon (Antigravity)** | **+14.5 s**<br><sub>+11.4 to +17.6, p < 0.001;<br>drawn starts alone +15.5</sub> | 16 of 16 | 8.3 s | 7 of 16 | 22.8 s | 0, 0 | 1009 of 1009 | – | [`records/exam/carbon`](records/exam/carbon) |
| 3 | **Gemini 4 Neon (Antigravity)** | **+13.8 s**<br><sub>+9.1 to +18.3, p < 0.001;<br>drawn starts alone +13.9</sub> | 16 of 16 | 9.5 s | 8 of 16 | 23.2 s | 0, 0 | 1063 of 1063 | – | [`records/exam/neon`](records/exam/neon) |
| 4 | **GPT-6.3 Astra (Codex)** | **+12.9 s**<br><sub>+9.2 to +16.7, p < 0.001;<br>drawn starts alone +12.3</sub> | 16 of 16 | 8.6 s | 4 of 16 | 21.5 s | 0, 0 | 979 of 979 | – | [`records/exam/astra`](records/exam/astra) |
| 5 | *Map-based MPC brain* | **+12.3 s**<br><sub>+9.7 to +14.9, p < 0.001;<br>drawn starts alone +13.9</sub> | 16 of 16 | 8.5 s | 1 of 16 | 20.8 s | 0, 0 | 954 of 954 | – | [`records/exam/mpcmap`](records/exam/mpcmap) |
| 6 | **GPT-6.2 Sol (Codex)** | **+11.5 s**<br><sub>+9.0 to +14.0, p < 0.001;<br>drawn starts alone +10.6</sub> | 16 of 16 | 8.6 s | 1 of 16 | 20.1 s | 0, 0 | 935 of 935 | – | [`records/exam/sol62`](records/exam/sol62) |
| 7 | *Planner* | **+11.4 s**<br><sub>+7.9 to +14.5, p < 0.001;<br>drawn starts alone +11.7</sub> | 16 of 16 | 8.8 s | 0 of 16 | 20.2 s | 0, 0 | 942 of 942 | – | [`records/exam/search`](records/exam/search) |
| 8 | **Claude Opus 5.6 (Claude Code)** | **+10.6 s**<br><sub>+8.8 to +12.2, p < 0.001;<br>drawn starts alone +10.3</sub> | 16 of 16 | 7.9 s | 0 of 16 | 18.5 s | 0, 0 | 862 of 862 | – | [`records/exam/opus56`](records/exam/opus56) |
| 9 | **Gemini Helium (Antigravity)** | **+9.9 s**<br><sub>+6.3 to +13.5, p < 0.001;<br>drawn starts alone +11.0</sub> | 16 of 16 | 8.4 s | 2 of 16 | 18.3 s | 0, 0 | 868 of 868 | – | [`records/exam/helium`](records/exam/helium) |
| 10 | **Claude Sonnet 5.6 (Claude Code)** | **+9.5 s**<br><sub>+6.8 to +12.1, p < 0.001;<br>drawn starts alone +12.2</sub> | 16 of 16 | 8.6 s | 1 of 16 | 18.2 s | 0, 0 | 877 of 877 | – | [`records/exam/sonnet56`](records/exam/sonnet56) |
| 11 | **Gemini 4 Hydrogen (Antigravity)** | **+9.4 s**<br><sub>+4.9 to +14.1, p = 0.002;<br>drawn starts alone +10.3</sub> | 16 of 16 | 8.4 s | 3 of 16 | 17.9 s | 0, 0 | 859 of 859 | – | [`records/exam/hydrogen`](records/exam/hydrogen) |
| 12 | **Qwen3.8-27B** | **+7.3 s**<br><sub>+3.5 to +10.8, p = 0.003;<br>drawn starts alone +9.4</sub> | 16 of 16 | 9.3 s | 1 of 16 | 16.6 s | 0, 0 | 810 of 820 | – | [`records/exam/qwen38`](records/exam/qwen38) |
| 13 | **Kimi K3.1 Pro** | **+6.8 s**<br><sub>+2.9 to +10.5, p = 0.006;<br>drawn starts alone +5.0</sub> | 16 of 16 | 8.8 s | 0 of 16 | 15.6 s | 0, 0 | 795 of 795 | – | [`records/exam/kimi31`](records/exam/kimi31) |
| 14 | **Gemma 4 26B A4B** | **+6.6 s**<br><sub>+4.8 to +8.4, p < 0.001;<br>drawn starts alone +7.6</sub> | 16 of 16 | 7.9 s | 0 of 16 | 14.6 s | 0, 0 | 734 of 734 | – | [`records/exam/gemma4`](records/exam/gemma4) |
| 15 | **Xiaoyan Cong (a person)** | **+6.6 s**<br><sub>+4.1 to +8.8, p < 0.001;<br>drawn starts alone +6.6</sub> | 16 of 16 | 9.2 s | 0 of 16 | 15.8 s | 0, 0 | 820 of 820 | – | [`records/exam/XiaoyanCong`](records/exam/XiaoyanCong) |
| 16 | **GPT-6.1 Terra (Codex)** | **+5.7 s**<br><sub>+2.6 to +9.3, p = 0.002;<br>drawn starts alone +7.8</sub> | 16 of 16 | 7.8 s | 1 of 16 | 13.5 s | 0, 0 | 652 of 652 | – | [`records/exam/terra61`](records/exam/terra61) |
| 17 | *MPC brain* | **+5.4 s**<br><sub>+2.6 to +8.5, p = 0.001;<br>drawn starts alone +5.5</sub> | 16 of 16 | 8.3 s | 0 of 16 | 13.6 s | 0, 0 | 716 of 716 | – | [`records/exam/mpc`](records/exam/mpc) |
| 18 | **Qwen4-35B-A3B** | **+4.8 s**<br><sub>+0.8 to +8.8, p = 0.038;<br>drawn starts alone +4.6</sub> | 16 of 16 | 10.3 s | 0 of 16 | 15.0 s | 0, 0 | 796 of 826 | – | [`records/exam/qwen4`](records/exam/qwen4) |
| 19 | *Hugs the line* | **+1.7 s**<br><sub>+0.7 to +2.6, p = 0.005;<br>drawn starts alone +2.2</sub> | 16 of 16 | 7.9 s | 0 of 16 | 9.6 s | 0, 0 | 580 of 580 | – | [`records/exam/edger`](records/exam/edger) |
| 20 | **gpt-oss-20b** | **+1.1 s**<br><sub>−0.5 to +2.9, p = 0.275;<br>drawn starts alone +0.8</sub> | 16 of 16 | 9.6 s | 0 of 16 | 10.7 s | 0, 0 | 667 of 667 | – | [`records/exam/gptoss`](records/exam/gptoss) |
| 21 | **Inkling 2 Mini** | **+1.1 s**<br><sub>−0.7 to +2.7, p = 0.243;<br>drawn starts alone −0.4</sub> | 16 of 16 | 9.1 s | 0 of 16 | 10.2 s | 0, 0 | 637 of 639 | – | [`records/exam/inkling2`](records/exam/inkling2) |
| 22 | **DeepSeek-V4.1-Flash-1214** | **+0.5 s**<br><sub>−3.0 to +4.3, p = 0.783;<br>drawn starts alone −3.4</sub> | 16 of 16 | 11.1 s | 0 of 16 | 11.6 s | 0, 1 | 699 of 741 | – | [`records/exam/deepseek41`](records/exam/deepseek41) |
| 23 | *Climbs and stays* | **0 s**<br><sub>0 to 0, p = 1.000;<br>drawn starts alone 0</sub> | 16 of 16 | 7.9 s | 0 of 16 | 7.9 s | 0, 0 | 524 of 524 | – | [`records/exam/percher`](records/exam/percher) |
| 24 | *Hides in narrow places* | **−1.9 s**<br><sub>−2.7 to −1.2, p < 0.001;<br>drawn starts alone −2.0</sub> | 16 of 16 | 7.9 s | 0 of 16 | 6.0 s | 0, 0 | 464 of 464 | – | [`records/exam/hider`](records/exam/hider) |
| 25 | **Ministral 3 14B Reasoning** | **−2.8 s**<br><sub>−6.6 to +0.8, p = 0.167;<br>drawn starts alone −1.2</sub> | 15 of 16 | 14.0 s | 0 of 16 | 11.2 s | 0, 0 | 720 of 822 | – | [`records/exam/ministral3`](records/exam/ministral3) |
| 26 | **Nemotron 3 Nano 30B A3B** | **−8.3 s**<br><sub>−13.3 to −2.8, p = 0.010;<br>drawn starts alone −7.0</sub> | 11 of 16 | 17.5 s | 1 of 16 | 9.1 s | 0, 0 | 750 of 824 | – | [`records/exam/nemotron3`](records/exam/nemotron3) |
| 27 | *Wanders about* | **−11.3 s**<br><sub>−17.0 to −5.9, p = 0.002;<br>drawn starts alone −15.1</sub> | 9 of 16 | 18.4 s | 0 of 16 | 7.1 s | 1, 0 | 810 of 810 | – | [`records/exam/wander`](records/exam/wander) |
| 28 | *Stands still* | **−23.1 s**<br><sub>−24.5 to −21.7, p < 0.001;<br>drawn starts alone −23.5</sub> | 0 of 16 | 30.0 s | 0 of 16 | 6.9 s | 0, 0 | 1186 of 1186 | – | [`records/exam/still`](records/exam/still) |

The exam: 32 chases against the fixed rules in World Chase Tag's 12 m arena, 16 starts in both roles, eight of them drawn by a public lottery after the entry was handed in, so that nobody could prepare for them. The world waits while a brain thinks. Margin: average time free less average chase time, which is how the brains are ordered; under it the range if the starts were drawn again (95%), how often chance alone makes as large a difference (p), and the margin from the drawn starts alone. *Italics*: programs. [How a chase is scored](docs/SCORING.md).

### On the thinking clock

| | brain | margin | caught, as chaser | average chase time | escaped, as evader | average time free | falls, exits | valid answers | tokens an answer |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Qwen3.5-2B, fine-tuned for this game** | **+20.8 s**<br><sub>+18.3 to +22.8, p < 0.001;<br>drawn starts alone +21.6</sub> | 16 of 16 | 8.2 s | 12 of 16 | 29.0 s | 0, 0 | 1157 of 1157 | 14 |
| 2 | **GPT-6.3 Astra (Codex)** | **+12.5 s**<br><sub>+8.9 to +16.0, p < 0.001;<br>drawn starts alone +10.1</sub> | 16 of 16 | 9.2 s | 3 of 16 | 21.7 s | 0, 0 | 1003 of 1003 | 16 |
| 3 | **GPT-6.2 Sol (Codex)** | **+11.7 s**<br><sub>+9.3 to +14.3, p < 0.001;<br>drawn starts alone +12.2</sub> | 16 of 16 | 8.3 s | 1 of 16 | 20.1 s | 0, 0 | 929 of 929 | 16 |
| 4 | *Planner* | **+10.9 s**<br><sub>+7.4 to +14.0, p < 0.001;<br>drawn starts alone +13.2</sub> | 16 of 16 | 9.0 s | 0 of 16 | 19.9 s | 0, 0 | 939 of 939 | – |
| 5 | *Map-based MPC brain* | **+9.5 s**<br><sub>+6.4 to +12.2, p < 0.001;<br>drawn starts alone +11.6</sub> | 16 of 16 | 9.6 s | 0 of 16 | 19.1 s | 0, 0 | 855 of 855 | – |
| 6 | **Claude Opus 5.6 (Claude Code)** | **+5.6 s**<br><sub>+2.8 to +8.6, p = 0.001;<br>drawn starts alone +5.3</sub> | 16 of 16 | 8.0 s | 0 of 16 | 13.6 s | 0, 1 | 515 of 515 | 18 |
| 7 | **Gemini Helium (Antigravity)** | **+4.4 s**<br><sub>+0.2 to +8.7, p = 0.064;<br>drawn starts alone +5.5</sub> | 16 of 16 | 9.3 s | 0 of 16 | 13.7 s | 0, 1 | 590 of 590 | 329 |
| 8 | **GPT-6.1 Terra (Codex)** | **+3.7 s**<br><sub>+0.6 to +6.9, p = 0.040;<br>drawn starts alone +5.8</sub> | 16 of 16 | 8.7 s | 1 of 16 | 12.4 s | 0, 0 | 691 of 691 | 16 |
| 9 | **Claude Sonnet 5.6 (Claude Code)** | **+3.4 s**<br><sub>+0.1 to +7.3, p = 0.092;<br>drawn starts alone +0.7</sub> | 16 of 16 | 8.6 s | 0 of 16 | 12.0 s | 1, 0 | 491 of 491 | 147 |
| 10 | *MPC brain* | **+2.3 s**<br><sub>+0.1 to +4.4, p = 0.056;<br>drawn starts alone +3.0</sub> | 16 of 16 | 10.6 s | 0 of 16 | 12.9 s | 0, 1 | 768 of 768 | – |
| 11 | **Gemini 4 Carbon (Antigravity)** | **+1.9 s**<br><sub>−1.2 to +5.2, p = 0.282;<br>drawn starts alone +2.7</sub> | 16 of 16 | 8.8 s | 0 of 16 | 10.7 s | 0, 0 | 341 of 341 | 260 |
| 12 | **Gemini 4 Neon (Antigravity)** | **+0.2 s**<br><sub>−4.1 to +4.6, p = 0.931;<br>drawn starts alone +0.3</sub> | 16 of 16 | 11.7 s | 1 of 16 | 11.9 s | 0, 0 | 498 of 498 | 392 |
| 13 | **Kimi K3.1 Pro** | **−1.2 s**<br><sub>−4.1 to +1.7, p = 0.458;<br>drawn starts alone −3.6</sub> | 16 of 16 | 10.7 s | 0 of 16 | 9.5 s | 0, 1 | 469 of 469 | 292 |
| 14 | **Gemma 4 26B A4B** | **−1.5 s**<br><sub>−3.6 to +0.7, p = 0.218;<br>drawn starts alone −3.9</sub> | 16 of 16 | 10.4 s | 0 of 16 | 9.0 s | 0, 0 | 124 of 124 | 2,667 |
| 15 | **gpt-oss-20b** | **−2.6 s**<br><sub>−5.5 to +0.5, p = 0.118;<br>drawn starts alone −3.0</sub> | 16 of 16 | 12.4 s | 0 of 16 | 9.8 s | 0, 0 | 233 of 233 | 1,201 |
| 16 | **Qwen3.8-27B** | **−4.1 s**<br><sub>−7.3 to −0.5, p = 0.037;<br>drawn starts alone −5.8</sub> | 15 of 16 | 12.8 s | 1 of 16 | 8.7 s | 0, 0 | 212 of 212 | 996 |
| 17 | **Gemini 4 Hydrogen (Antigravity)** | **−4.4 s**<br><sub>−7.5 to −1.5, p = 0.011;<br>drawn starts alone −3.6</sub> | 16 of 16 | 11.8 s | 0 of 16 | 7.5 s | 0, 0 | 427 of 427 | 413 |
| 18 | **Inkling 2 Mini** | **−5.1 s**<br><sub>−8.6 to −2.2, p < 0.001;<br>drawn starts alone −2.9</sub> | 14 of 16 | 12.7 s | 0 of 16 | 7.6 s | 0, 0 | 187 of 188 | 1,177 |
| 19 | **Qwen4-35B-A3B** | **−6.0 s**<br><sub>−9.3 to −3.2, p = 0.001;<br>drawn starts alone −4.0</sub> | 13 of 16 | 15.1 s | 0 of 16 | 9.0 s | 0, 0 | 303 of 304 | 394 |
| 20 | **DeepSeek-V4.1-Flash-1214** | **−7.7 s**<br><sub>−11.4 to −4.3, p < 0.001;<br>drawn starts alone −13.0</sub> | 15 of 16 | 16.1 s | 0 of 16 | 8.5 s | 0, 0 | 321 of 321 | 198 |
| 21 | **Nemotron 3 Nano 30B A3B** | **−17.4 s**<br><sub>−20.6 to −13.8, p < 0.001;<br>drawn starts alone −18.6</sub> | 6 of 16 | 25.5 s | 0 of 16 | 8.1 s | 0, 0 | 94 of 106 | 5,622 |
| 22 | **Ministral 3 14B Reasoning** | **−22.3 s**<br><sub>−23.8 to −20.7, p < 0.001;<br>drawn starts alone −23.5</sub> | 3 of 16 | 29.2 s | 0 of 16 | 6.9 s | 0, 0 | 75 of 86 | 8,066 |

The same exam in a world that does not wait: an answer of n tokens, thinking included, counts from n / 1,000 seconds after its question on, for both robots alike; a program that writes no tokens pays the processor time that it takes. [How the clock works](docs/SCORING.md#the-thinking-clock).

### From the robot's own camera

| | brain | margin | caught, as chaser | average chase time | escaped, as evader | average time free | falls, exits | valid answers | tokens an answer | records |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Claude Opus 5.6 (Claude Code)** | **+1.1 s**<br><sub>−4.3 to +6.2, p = 0.690;<br>drawn starts alone +0.6</sub> | 14 of 16 | 10.8 s | 1 of 16 | 11.9 s | 0, 0 | 741 of 741 | – | [`records/rgb/opus56`](records/rgb/opus56) |
| 2 | *Seeker (the camera track's reference brain)* | **−5.8 s**<br><sub>−9.9 to −2.5, p < 0.001;<br>drawn starts alone −5.9</sub> | 12 of 16 | 12.5 s | 0 of 16 | 6.7 s | 0, 0 | 628 of 628 | – | [`records/exam/seeker`](records/exam/seeker) |

The same exam for a brain that is given one picture every half second, from its robot's own camera, and nothing else: no positions and no map. The fixed rules know where both robots are ([the track](benchmark/README.md#the-onboard-rgb-camera-track)).

### Head to head

| the better one first | starts | free longer by | p | escaped, the first | escaped, the other | records |
|---|---|---|---|---|---|---|
| **Qwen3.5-2B, fine-tuned for this game** against Planner | 16 | +18.9 s | < 0.001 | 13 of 16 | 0 of 16 | [`records/pairs/qwen35-2b-sft_vs_search`](records/pairs/qwen35-2b-sft_vs_search) |
| **Qwen3.5-2B, fine-tuned for this game** against MPC brain | 16 | +17.6 s | < 0.001 | 13 of 16 | 1 of 16 | [`records/pairs/qwen35-2b-sft_vs_mpc`](records/pairs/qwen35-2b-sft_vs_mpc) |
| **Qwen3.5-2B, fine-tuned for this game** against Map-based MPC brain | 16 | +6.9 s | < 0.001 | 5 of 16 | 0 of 16 | [`records/pairs/qwen35-2b-sft_vs_mpcmap`](records/pairs/qwen35-2b-sft_vs_mpcmap) |

## Cerebellums

| | cerebellum | rating | as chaser | as evader | WCT Quad | WCT 8 m Quad | WCT 7 Quad, 2026 | WCT Backyard, 2021 | Blacklist Flight Club, 2018 | WCT 2 arena, 2017 | WCT arena, 2016 | WCT Meetup 13, 2016 | Chainstore, 2015 | falls, exits | crossings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_platforms`** | **+1.5 s**<br><sub>+1.0 to +2.0</sub> | +0.4 | +1.1 | +2.4 | +0.5 | +1.7 | +0.5 | +1.0 | +0.7 | +3.3 | +1.7 | +1.7 | 0.1%, 0.5% | 26 |
| 2 | **`wct_platforms_getup`** | **+0.9 s**<br><sub>+0.4 to +1.4</sub> | −0.1 | +1.0 | +1.8 | +0.4 | +0.2 | −0.6 | +0.6 | +1.1 | +3.1 | +0.3 | +0.8 | 0.0%, 0.3% | 30 |
| 3 | **`wct_moves_robust_s2`** | **0**<br><sub>the zero</sub> | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.3%, 0.4% | 4 |
| 4 | **SONIC** | **−0.6 s**<br><sub>−1.0 to −0.2</sub> | −0.8 | +0.2 | +0.3 | −0.8 | −2.3 | −1.1 | −0.2 | +0.8 | −1.5 | +0.1 | −0.7 | 0.1%, 0.5% | 0 |
| 5 | **`wct_moves_opponent`** (sees the other robot) | **−0.9 s**<br><sub>−1.4 to −0.4</sub> | −0.9 | 0 | −0.2 | −0.4 | −1.0 | −1.2 | +0.2 | −0.7 | −0.7 | −2.9 | −1.4 | 0.3%, 0.2% | 3 |
| 6 | **`wct_walls_clean_s4`** | **−0.9 s**<br><sub>−1.4 to −0.5</sub> | −0.8 | −0.1 | +0.1 | −0.1 | −1.0 | −1.0 | −0.5 | −0.7 | −1.1 | −2.3 | −1.5 | 0.0%, 0.3% | 0 |
| 7 | **PHP student** | **−1.7 s**<br><sub>−2.7 to −0.8</sub> | −2.3 | +0.6 | −6.0 | +0.5 | −0.3 | −0.7 | −4.1 | −0.2 | −0.4 | −3.6 | −0.8 | 2.0%, 0.7% | 0 |
| 8 | **GR00T decoupled** | **−3.2 s**<br><sub>−3.8 to −2.6</sub> | −3.0 | −0.2 | −2.2 | −0.7 | −3.6 | −4.1 | −1.1 | −2.8 | −5.5 | −5.5 | −3.2 | 0.1%, 0.2% | 0 |
| 9 | **Super Visual Mimic, released policy** | **−3.9 s**<br><sub>−5.1 to −2.6</sub> | −4.4 | +0.5 | +0.7 | −5.4 | −3.0 | +0.2 | −4.9 | −0.7 | +2.3 | −10.7 | −13.3 | 9.8%, 0.7% | 0 |
| 10 | **Holosoma FastSAC** | **−11.5 s**<br><sub>−12.2 to −10.8</sub> | −9.7 | −1.7 | −10.6 | −5.2 | −11.9 | −15.1 | −10.3 | −10.8 | −14.1 | −13.8 | −11.4 | 0.0%, 0.0% | 0 |

12,960 chases: everyone against everyone in 9 arenas, the fixed rules steering both robots, from 16 starts in both roles. Rating: seconds a chase; the difference of two ratings is how much longer the one stays free from the other than the other from it, as nearly as single numbers can say that of all pairs at once (least squares), counted from `wct_moves_robust_s2`; under it the range if the starts were drawn again (95%). As chaser and as evader: the two parts of it. Then the rating in each arena alone. Crossings: sides of platforms in all these arenas over which its driver is proven (doors.py).

### In towns on a hillside

| | cerebellum | rating | as chaser | as evader | falls, exits | on flat floors |
|---|---|---|---|---|---|---|
| 1 | **`wct_platforms_getup`** | **+3.1 s**<br><sub>+1.8 to +4.3</sub> | +2.3 | +0.8 | 8%, 5% | 2 |
| 2 | **`wct_walls_clean_s4`** | **+2.2 s**<br><sub>+1.0 to +3.4</sub> | +1.6 | +0.6 | 9%, 7% | 6 |
| 3 | **`wct_platforms`** | **+0.4 s**<br><sub>−0.8 to +1.8</sub> | +0.5 | −0.1 | 14%, 6% | 1 |
| 4 | **`wct_moves_opponent`** | **+0.1 s**<br><sub>−1.1 to +1.2</sub> | +0.1 | 0 | 14%, 6% | 5 |
| 5 | **`wct_moves_robust_s2`** | **0**<br><sub>the zero</sub> | 0 | 0 | 14%, 8% | 3 |
| 6 | **PHP student** | **−1.0 s**<br><sub>−2.2 to +0.2</sub> | −0.9 | −0.1 | 19%, 6% | 7 |
| 7 | **Super Visual Mimic, released policy** | **−1.9 s**<br><sub>−3.0 to −0.7</sub> | −1.8 | −0.1 | 19%, 9% | 9 |
| 8 | **SONIC** | **−12.8 s**<br><sub>−13.9 to −11.7</sub> | −9.8 | −3.0 | 57%, 2% | 4 |
| 9 | **Holosoma FastSAC** | **−13.8 s**<br><sub>−14.8 to −12.7</sub> | −10.6 | −3.2 | 58%, 0% | 10 |
| 10 | **GR00T decoupled** | **−14.9 s**<br><sub>−16.0 to −13.8</sub> | −10.9 | −4.0 | 59%, 6% | 8 |

17,280 chases in 12 generated arenas that have no flat way ([stairs, ledges and gates](docs/ARENAS.md#arenas-whose-ground-goes-up-and-down)), under the same rules and counted as above; the last column: the place in the league above. Half of the starts were drawn by a lottery whose round was named beforehand.

## What was entered

| brain | source | settings |
|---|---|---|
| **Gemini 4 Neon (Antigravity)** | [Google](https://deepmind.google/models/gemini/) ([Google DeepMind, 2026](docs/REFERENCES.md#google2026)), model `gemini-4-neon` (`gemini-4-neon-medium` at the client), called through the Antigravity command-line client 1.6.6 by [`examples/antigravity_player.py`](examples/antigravity_player.py) | medium effort in both exams, no tools, one model call per answer. The Antigravity client adds about 400 tokens of its own to every request, so this is an agent by the rule of CONTRIBUTING.md |
| **Qwen4-35B-A3B** | [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) ([Qwen Team, 2026b](docs/REFERENCES.md#qwen2026b)), open weights `Qwen/Qwen4-35B-A3B` at revision `c93e56b`, served in BF16 on two NVIDIA A100 by vLLM ([Kwon et al., 2023](docs/REFERENCES.md#kwon2023)) in the image `vllm/vllm-openai:qwen4`, called through [`examples/openai_player.py`](examples/openai_player.py) | `reasoning_effort` low, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Qwen3.8-27B** | [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B) ([Qwen Team, 2026a](docs/REFERENCES.md#qwen2026a)), open weights `Qwen/Qwen3.8-27B` at revision `1d4bf0f`, served in BF16 on two NVIDIA A100 by vLLM 0.30.0 ([Kwon et al., 2023](docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](examples/openai_player.py) | `reasoning_effort` medium, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **GPT-6.3 Astra (Codex)** | Model `gpt-6.3-astra` via the [repository player](examples/codex_player.py), CLI 0.180.0 ([model details](docs/REFERENCES.md#openai2026c)), played by [Jionghao Wang](https://github.com/shanemankiw) | Agent, medium effort, default sampling and output limits, one ephemeral session per decision. The client adds 10 tool definitions and two instruction messages. One exec event was logged on the first turn of clocked game g05. All output tokens, including reasoning, count toward the clock. Recorded 2026-12-30 UTC. |
| **GPT-6.2 Sol (Codex)** | [OpenAI](https://developers.openai.com/api/docs/models/gpt-6.2-sol) ([OpenAI, 2026b](docs/REFERENCES.md#openai2026b)), model `gpt-6.2-sol`, called through the Codex command-line client 0.180.0 by [`examples/codex_player.py`](examples/codex_player.py) | medium effort in both exams. The Codex client sends the definitions of 10 tools of its own and two notes on working with other agents with every request and cannot be told to leave them out, so this is an agent by the rule of CONTRIBUTING.md: in 27 of its 1,864 answers the model called a tool first and answered in a second model call; every other answer was one model call |
| **GPT-6.1 Terra (Codex)** | [OpenAI](https://openai.com/index/introducing-gpt-6-1-terra/) ([OpenAI, 2026a](docs/REFERENCES.md#openai2026a)), model `gpt-6.1-terra`, called through the Codex command-line client 0.180.0 by [`examples/codex_player.py`](examples/codex_player.py) | medium effort in both exams. The Codex client sends the definitions of 9 tools of its own and two notes on working with other agents with every request and cannot be told to leave them out, so this is an agent by the rule of CONTRIBUTING.md: in none of its 1,343 answers did the model call a tool: every answer was one model call |
| **Claude Opus 5.6 (Claude Code)** | [Anthropic](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6) ([Anthropic, 2026d](docs/REFERENCES.md#anthropic2026d)), model `claude-opus-5-6`, called through the Claude Code command-line client 2.1.358 by [`examples/claude_player.py`](examples/claude_player.py) | medium effort in every exam, no tools, one model call per answer; in the camera track the turn's picture goes before the text of the same message. The Claude Code client adds about 1,900 characters of its own to every request and cannot be told to leave them out under a login, so this is an agent by the rule of CONTRIBUTING.md: a version line, a line that calls the model a Claude agent, a note with the account's e-mail address, and a note on the environment (folder, platform, how to handle files, the model's name, the date); nothing about the game |
| **gpt-oss-20b** | [OpenAI](https://huggingface.co/openai/gpt-oss-20b) ([OpenAI, 2025](docs/REFERENCES.md#openai2025)), open weights `openai/gpt-oss-20b` at revision `6cee5e8`, served in their own MXFP4 on one NVIDIA A100 by vLLM 0.11.0 ([Kwon et al., 2023](docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](examples/openai_player.py) with `--system-as gpt-oss` | `reasoning_effort` medium, sampling of the server (temperature 1.0, top_p 1.0), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Inkling 2 Mini** | [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini) ([Thinking Machines Lab, 2026](docs/REFERENCES.md#thinkingmachines2026)), open weights `thinkingmachines/Inkling-2-Mini` at revision `5703cc2`, served on one NVIDIA A100 by vLLM 0.36.0rc1 (nightly build of commit `9d797df78`; [Kwon et al., 2023](docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](examples/openai_player.py) | `reasoning_effort` medium, sampling of the model's `generation_config.json` (temperature 1.0), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Nemotron 3 Nano 30B A3B** | [NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8) ([NVIDIA, 2025](docs/REFERENCES.md#nvidia2025)), open weights `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` at revision `9bee194`, served in FP8 on one NVIDIA A100 by vLLM 0.36.0rc1 (nightly build of commit `9d797df78`; [Kwon et al., 2023](docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](examples/openai_player.py) | thinking on, as the model does by itself, sampling of the model's `generation_config.json` (temperature 1.0, top_p 1.0), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Gemma 4 26B A4B** | [Google](https://huggingface.co/google/gemma-4-26B-A4B-it) ([Gemma Team, 2026](docs/REFERENCES.md#gemma2026)), open weights `google/gemma-4-26B-A4B-it` at revision `4d7ae49`, served in BF16 on two NVIDIA A100 by vLLM 0.36.0rc1 (nightly build of commit `9d797df78`; [Kwon et al., 2023](docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](examples/openai_player.py) | thinking on (`enable_thinking`), sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 64), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Planner** | this repository: [`humanoid/search.py`](humanoid/search.py), its settings chosen on 112 starts that are not scored, against the fixed rules | no model: solves the chase on the map as a game of two and follows the best line of play (`humanoid/search.py`); one CPU core |
| **MPC brain** | this repository: [`examples/mpc_brain.py`](examples/mpc_brain.py) with the weights `examples/mpc_brain.npz`, trained on games in the 12 m Quad, mostly against the fixed rules, which are also the exam's opponent; the final networks were trained without games on the exam's seeds, but many training and tuning games began from the exam's eight starting positions | no language model: sampling-based model predictive control, 256 random goals per turn, 2.5 s rollouts, a learned critic (21 small networks per role); one CPU core |
| **Map-based MPC brain** | this repository: [`examples/mpc_map_brain.py`](examples/mpc_map_brain.py) with the weights `examples/mpc_map_brain.npz`, fitted to recorded games in six arenas (`quad12`, `quad8`, `wct2021`, `kabaddi`, `khokho`, `rmua2022`), about 12 % of the decisions against the fixed rules, which are also the exam's opponent | no language model: sampling-based model predictive control, 256 random goals per turn, 2.5 s rollouts; states are valued half by a pursuit-evasion game solved on the floor map, half by 8 small networks per role; one CPU core, 0.13 s a decision (median) and some seconds for the first of a game, in which it solves the map |
| **Ministral 3 14B Reasoning** | [Mistral AI](https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512) ([Liu, A.H. et al., 2026](docs/REFERENCES.md#liu2026ministral)), open weights `mistralai/Ministral-3-14B-Reasoning-2512` at revision `5d85865`, served in BF16 on two NVIDIA A100 by vLLM 0.36.0rc1 (nightly build of commit `9d797df78`; [Kwon et al., 2023](docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](examples/openai_player.py) with `--system-as mistral-reasoning` | thinking on, temperature 1.0 and top_p 0.95 as its makers advise, at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Kimi K3.1 Pro** | [Moonshot AI](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) ([Moonshot AI, 2026](docs/REFERENCES.md#moonshot2026)), open weights `moonshotai/Kimi-K3.1-Pro`, hosted on [Fireworks AI](https://app.fireworks.ai/models/fireworks/kimi-k3p1-pro) as `accounts/fireworks/models/kimi-k3p1-pro`, called through [`examples/openai_player.py`](examples/openai_player.py) | `reasoning_effort` medium, temperature 1.0 and top_p 0.95 as its makers advise, at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Xiaoyan Cong (a person)** | [Xiaoyan Cong](https://oliver-cong02.github.io/), by hand | a person who points at the floor on the page of [`examples/human_brain.py`](examples/human_brain.py), in a world that waits; practice on start 5000 before it; this is the first complete run |
| **Fixed rules (the reference brain)** | this repository: [`humanoid/agents.py`](humanoid/agents.py) | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) |
| **Seeker (the camera track's reference brain)** | this repository: [`benchmark/seeker.py`](benchmark/seeker.py) | no model: looks for the other robot's colour in the picture (`benchmark/seeker.py`) |
| **Stands still** | this repository: [`humanoid/agents.py`](humanoid/agents.py) | no model: stands where it is, whatever happens; what a score is worth |
| **Wanders about** | this repository: [`humanoid/agents.py`](humanoid/agents.py) | no model: walks from one random place to the next |
| **Hides in narrow places** | this repository: [`humanoid/exploits.py`](humanoid/exploits.py) | no model: chases like the fixed rules; flees to the narrowest place that it can reach first, and stays |
| **Hugs the line** | this repository: [`humanoid/exploits.py`](humanoid/exploits.py) | no model: chases like the fixed rules; flees along the edge of the arena |
| **Climbs and stays** | this repository: [`humanoid/exploits.py`](humanoid/exploits.py) | no model: chases like the fixed rules; flees onto a platform and asks to stand there |
| **DeepSeek-V4.1-Flash-1214** | [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) ([DeepSeek-AI, 2026](docs/REFERENCES.md#deepseek2026)), open weights `deepseek-ai/DeepSeek-V4.1-Flash-1214`, hosted on [Fireworks AI](https://app.fireworks.ai/models/fireworks/deepseek-v4p1-flash-1214) as `accounts/fireworks/models/deepseek-v4p1-flash-1214`, called through [`examples/openai_player.py`](examples/openai_player.py) | `reasoning_effort` low, temperature 1.0 and top_p 1.0 as its makers advise, at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Qwen3.5-2B, fine-tuned for this game** | [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) ([Qwen Team, 2026c](docs/REFERENCES.md#qwen2026c)) at revision `15852e8`, trained by [Linzhan Mou](https://github.com/Friedrich-M) to give the answers of two small Q-networks, one for each role, that learned the game in a fast simulator of it against the fixed rules, which are also the exam's opponent. Weights [`RobotWCT/Qwen3.5-2B-RobotWCT-v2`](https://huggingface.co/RobotWCT/Qwen3.5-2B-RobotWCT-v2), `model.safetensors` with SHA-256 `c45483caa3e505b361e02f8f95ffc0c8012b0024ef9314ed06280e3f2e311bf8`; served in BF16 on one NVIDIA A100 by vLLM 0.36.0 ([Kwon et al., 2023](docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](examples/openai_player.py) | no thinking, temperature 0, at most 64 output tokens an answer; no tools, one model call per answer |
| **Gemini 4 Carbon (Antigravity)** | [Google](https://deepmind.google/models/gemini/) ([Google DeepMind, 2026b](docs/REFERENCES.md#google2026b)), model `gemini-4-carbon` (`gemini-4-carbon-medium` at the client), called through the Antigravity command-line client (1.6.6, and 1.6.7 since it replaced itself 18 minutes into the first exam) by [`examples/antigravity_player.py`](examples/antigravity_player.py) | medium effort in both exams. The Antigravity client adds about 400 tokens of its own to every request and leaves one tool of its own within reach (`manage_task`, for its background tasks) although the player asks for none, so this is an agent by the rule of CONTRIBUTING.md; the model never called it: every answer was one model call |
| **Gemini Helium (Antigravity)** | [Google](https://deepmind.google/models/gemini/) ([Google DeepMind, 2026d](docs/REFERENCES.md#google2026d)), model `gemini-helium` (`gemini-helium-medium` at the client), called through the Antigravity command-line client 1.6.6 by [`examples/antigravity_player.py`](examples/antigravity_player.py) | medium effort in both exams. The Antigravity client adds about 400 tokens of its own to every request and leaves one tool of its own within reach (`manage_task`, for its background tasks) although the player asks for none, so this is an agent by the rule of CONTRIBUTING.md; the model never called it: every answer was one model call |
| **Gemini 4 Hydrogen (Antigravity)** | [Google](https://deepmind.google/models/gemini/) ([Google DeepMind, 2026c](docs/REFERENCES.md#google2026c)), model `gemini-4-hydrogen` (`gemini-4-hydrogen-medium` at the client), called through the Antigravity command-line client 1.6.6 by [`examples/antigravity_player.py`](examples/antigravity_player.py) | medium effort in both exams. The Antigravity client adds about 400 tokens of its own to every request and leaves one tool of its own within reach (`manage_task`, for its background tasks) although the player asks for none, so this is an agent by the rule of CONTRIBUTING.md; the model called it in 1 of its 1,286 answers and gave that answer in a second model call; every other answer was one model call |
| **Claude Sonnet 5.6 (Claude Code)** | [Anthropic](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6) ([Anthropic, 2026d](docs/REFERENCES.md#anthropic2026d)), model `claude-sonnet-5-6`, called through the Claude Code command-line client 2.1.358 by [`examples/claude_player.py`](examples/claude_player.py) | medium effort in both exams, no tools, one model call per answer. The Claude Code client adds about 1,900 characters of its own to every request and cannot be told to leave them out under a login, so this is an agent by the rule of CONTRIBUTING.md: a version line, a line that calls the model a Claude agent, a note with the account's e-mail address, and a note on the environment (folder, platform, how to handle files, the model's name, the date); nothing about the game |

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
| **`wct_moves_opponent`** | the reference trained further with another robot in its depth image, so that it no longer holds back from the one that it chases; it sees its opponent ([model card](policies/wct_moves_opponent/MODEL_CARD.md)) | trained further from `wct_moves_robust_s2` for this benchmark ([`training/train_opponent.py`](training/train_opponent.py)) with the training code of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) ([Liu et al., 2026](docs/REFERENCES.md#liu2026)) at commit `6db2a22`, on its clips rebuilt for this arena and on moves made with the motion matcher of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) ([Wu et al., 2026](docs/REFERENCES.md#wu2026)) | Apache-2.0 |

<!-- end of tables -->

These tables are counted from [`records/`](records) by [`benchmark/leaderboard.py`](benchmark/leaderboard.py); none of their numbers is typed in. An entry stays as long as its records replay.

The scale below covers the thirteen language models that were on this board on 31 December 2026, 00:20 UTC. Later entries have taken the two exams above.

## Brains on the human scale

**Version 2 · 5 of 13 language models · 9 programs.** Each brain steers the same G1 with Moves-robust in the 12 m Quad. The opponent is a simulated person whose speed changes between games. The [two exams](#brains) use a different opponent and have their own rankings.

The scale runs from a stationary simulated person (0%) to one moving at 4 m/s (100%). Each role gets its own calibration. The overall score averages both roles. Parentheses show 95% bootstrap intervals over four starts. Differences use paired draws against the fixed rules. With so few starts, small gaps offer little evidence of a ranking.

| Brain | Human scale | Chasing | Evading | Points above fixed rules | Games |
|---|---:|---:|---:|---:|---:|
| [MPC brain](records/human_scale_brains/quad12/mpc_on_moves-robust-s2.json) | 17.8% (14.6 to 23.0) | 17.5% (12.5 to 23.8) | 18.0% (14.7 to 21.7) | 6.4 (4.1 to 8.8) | 32 |
| [Map-based MPC](records/human_scale_brains/quad12/mpcmap_on_moves-robust-s2.json) | 17.6% (13.9 to 23.0) | 18.8% (13.8 to 25.0) | 16.5% (13.4 to 21.1) | 6.3 (4.2 to 8.8) | 32 |
| [Qwen3.5-2B (fine-tuned)](records/human_scale_brains/quad12/qwen35-2b-sft_on_moves-robust-s2.json) | 16.1% (12.1 to 22.4) | 18.8% (12.5 to 25.0) | 13.5% (8.8 to 20.2) | 4.8 (1.9 to 8.6) | 32 |
| [Gemma 4 26B A4B](records/human_scale_brains/quad12/gemma4_on_moves-robust-s2.json) | 15.9% (14.2 to 18.2) | 21.2% (17.5 to 25.0) | 10.5% (8.3 to 12.6) | 4.5 (3.7 to 6.0) | 32 |
| [Inkling 2 Mini](records/human_scale_brains/quad12/inkling2_on_moves-robust-s2.json) | 15.9% (13.1 to 20.3) | 21.2% (17.5 to 25.0) | 10.5% (7.5 to 14.8) | 4.5 (3.6 to 6.2) | 32 |
| [Planner](records/human_scale_brains/quad12/search_on_moves-robust-s2.json) | 14.5% (8.0 to 19.5) | 16.2% (13.8 to 17.5) | 12.8% (-0.7 to 21.7) | 3.1 (-3.0 to 6.8) | 32 |
| [gpt-oss-20b](records/human_scale_brains/quad12/gptoss_on_moves-robust-s2.json) | 14.1% (13.2 to 15.0) | 18.8% (13.8 to 25.0) | 9.4% (3.5 to 13.4) | 2.7 (-0.0 to 4.2) | 32 |
| [Hugs the line](records/human_scale_brains/quad12/edger_on_moves-robust-s2.json) | 13.1% (10.6 to 17.2) | 21.2% (17.5 to 25.0) | 4.9% (1.5 to 9.0) | 1.7 (0.4 to 3.3) | 32 |
| [Climbs and stays](records/human_scale_brains/quad12/percher_on_moves-robust-s2.json) | 11.4% (9.4 to 14.1) | 21.2% (17.5 to 25.0) | 1.5% (0.0 to 3.0) | 0.0 (0.0 to 0.0) | 32 |
| [Fixed rules](records/human_scale_brains/quad12/rules_on_moves-robust-s2.json) | 11.4% (9.4 to 14.1) | 21.2% (17.5 to 25.0) | 1.5% (0.0 to 3.0) | Reference | 32 |
| [Nemotron 3 Nano 30B A3B](records/human_scale_brains/quad12/nemotron3_on_moves-robust-s2.json) | 11.3% (8.2 to 14.8) | 18.8% (13.8 to 25.0) | 3.8% (1.5 to 6.1) | -0.1 (-2.3 to 1.5) | 32 |
| [Hides in narrow places](records/human_scale_brains/quad12/hider_on_moves-robust-s2.json) | 11.0% (9.4 to 12.9) | 21.2% (17.5 to 25.0) | 0.8% (0.0 to 2.2) | -0.4 (-1.2 to 0.0) | 32 |
| [Wanders about](records/human_scale_brains/quad12/wander_on_moves-robust-s2.json) | 6.8% (3.6 to 11.5) | 16.6% (10.6 to 23.8) | -3.0% (-5.2 to -0.8) | -4.6 (-6.5 to -2.6) | 32 |
| [Stands still](records/human_scale_brains/quad12/still_on_moves-robust-s2.json) | 0.0% (0.0 to 0.0) | 0.0% (0.0 to 0.0) | 0.0% (0.0 to 0.0) | -11.4 (-14.1 to -9.4) | 32 |

**Awaiting verified V2 games** — Qwen3.8-27B, Qwen4-35B-A3B, Ministral 3 14B Reasoning, GPT-6.3 Astra (Codex), Claude Opus 5.6 (Claude Code), Gemini 4 Neon (Antigravity), Kimi K3.1 Pro, DeepSeek-V4.1-Flash-1214. These entries have no score here yet.

### Protocol and checks

Each brain plays both roles from seeds 0–3, with 30 simulated seconds per game and no thinking clock. For each role and start the released search halves a grid of 15 speeds four times. That gives 32 played games per brain. To estimate the curve, the search counts unplayed speeds below the winning threshold as wins and those above it as losses. The referee integrates the win fraction over speed. Each of the four simulated reference players plays all 120 games. The reference at 1.4 m/s marks walking and the one at 2.7 m/s marks jogging.

All 928 games shown here replayed exactly. See the [scores](records/human_scale_brains/human_scale.json), [game tables](records/human_scale_brains/quad12) and [verification record](records/human_scale_brains/audit.json). The tables reproduce the scores. The verification record contains state digests and counts. Model weights and private client logs are excluded.

Run this from `Benchmark_WCT` to recompute the table and check the published scores.

```bash
python benchmark/human_scale.py --check records/human_scale_brains
```
