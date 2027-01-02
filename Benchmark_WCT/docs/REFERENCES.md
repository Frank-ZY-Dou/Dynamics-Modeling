# References

[RobotWCT](../README.md) &nbsp;·&nbsp; [How it works](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Scoring](SCORING.md) &nbsp;·&nbsp; [Arenas](ARENAS.md) &nbsp;·&nbsp; [Leaderboard](../LEADERBOARD.md)

The papers, reports, rules and drawings this benchmark rests on, in Harvard style: in the text (Author, year), here in full. Behind each: what it is used for. The licences of the parts that are included are in [`NOTICE`](../NOTICE).

## Controllers and motions

<a id="holosoma2025"></a>Amazon FAR, et al. (2025) *Holosoma*. Software. Available at: [github.com/amazon-far/holosoma](https://github.com/amazon-far/holosoma) (Accessed: 25 December 2026).<br><sub>Used for a cerebellum on the board, its FastSAC walking policy.</sub>

<a id="liao2026"></a>Liao, Q., Shao, Y., Long, J., Zakka, K., Horowitz, R., Abbeel, P. and Sreenath, K. (2026) 'SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model', *Conference on Robot Learning (CoRL 2026)*. arXiv:2610.28480. Available at: [arxiv.org/abs/2610.28480](https://arxiv.org/abs/2610.28480).<br><sub>Used for the code that Super Visual Mimic builds on.</sub>

<a id="liu2026"></a>Liu, Y., You, H., Yu, X., Yu, E.Y., Ji, Y., Zhang, S., Fan, C. and Abraham, I. (2026) 'Super Visual Mimic: Learning Perceptive Humanoid Control in Hours', arXiv:2612.23596. Available at: [arxiv.org/abs/2612.23596](https://arxiv.org/abs/2612.23596).<br><sub>Used for the training code and the network of our five cerebellums, and the released policy beside them on the board.</sub>

<a id="luo2025"></a>Luo, Z. et al. (2025) 'SONIC: Supersizing Motion Tracking for Natural Humanoid Whole-Body Control', arXiv:2511.07820. Available at: [arxiv.org/abs/2511.07820](https://arxiv.org/abs/2511.07820).<br><sub>Used for a cerebellum on the board, its motion tracker with the planner.</sub>

<a id="schulman2017"></a>Schulman, J., Wolski, F., Dhariwal, P., Radford, A. and Klimov, O. (2017) 'Proximal Policy Optimization Algorithms', arXiv:1707.06347. Available at: [arxiv.org/abs/1707.06347](https://arxiv.org/abs/1707.06347).<br><sub>Used for the expert whose motions taught `wct_platforms_getup` to get up, for those that taught `wct_platforms_sprint` to stop quickly and to run over a board, and for the teacher of `heuristic_program`.</sub>

<a id="weng2026"></a>Weng, J. (2026) *Learning Beyond Gradients*. 7 May. Available at: [trinkle23897.github.io/learning-beyond-gradients](https://trinkle23897.github.io/learning-beyond-gradients/) (Accessed: 2 January 2027).<br><sub>Used for the idea of `heuristic_program`: a controller as a program that an agent improves from its failures.</sub>

<a id="wu2026"></a>Wu, Z., Huang, X., Yang, L., Zhang, Y., Chen, X., Abbeel, P., Duan, R., Kanazawa, A., Sferrazza, C., Shi, G. and Liu, C.K. (2026) 'Perceptive Humanoid Parkour: Chaining Dynamic Human Skills via Motion Matching', *Robotics: Science and Systems (RSS 2026)*. arXiv:2602.15827. Available at: [arxiv.org/abs/2602.15827](https://arxiv.org/abs/2602.15827).<br><sub>Used for the motions our cerebellums learned from, and the motion matcher that made the turns on the spot.</sub>

## Simulation and software

<a id="harris2020"></a>Harris, C.R. et al. (2020) 'Array programming with NumPy', *Nature*, 585(7825), pp. 357–362. [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).<br><sub>Used for the arithmetic of the driver, the camera and the pictures.</sub>

<a id="kwon2023"></a>Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C.H., Gonzalez, J., Zhang, H. and Stoica, I. (2023) 'Efficient Memory Management for Large Language Model Serving with PagedAttention', *Proceedings of the 29th Symposium on Operating Systems Principles*, Koblenz, Germany, pp. 611–626. [doi:10.1145/3600006.3613165](https://doi.org/10.1145/3600006.3613165).<br><sub>Used for vLLM, which served the open-weight models.</sub>

<a id="todorov2012"></a>Todorov, E., Erez, T. and Tassa, Y. (2012) 'MuJoCo: A physics engine for model-based control', *2012 IEEE/RSJ International Conference on Intelligent Robots and Systems*, Vilamoura-Algarve, Portugal, pp. 5026–5033. [doi:10.1109/IROS.2012.6386109](https://doi.org/10.1109/IROS.2012.6386109).<br><sub>Used for the simulator of every game.</sub>

<a id="unitree2024"></a>Unitree Robotics (2024) *unitree_ros: the G1 robot description* [Computer software]. Available at: [github.com/unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros).<br><sub>Used for the robot.</sub>

<a id="zakka2026"></a>Zakka, K., Liao, Q., Yi, B., Le Lay, L., Sreenath, K. and Abbeel, P. (2026) 'mjlab: A Lightweight Framework for GPU-Accelerated Robot Learning', arXiv:2601.22074. Available at: [arxiv.org/abs/2601.22074](https://arxiv.org/abs/2601.22074).<br><sub>Used for the framework the policies were trained in, and the robot's visual shells in our films.</sub>

<a id="zakka2022"></a>Zakka, K., Tassa, Y. and MuJoCo Menagerie Contributors (2022) *MuJoCo Menagerie: A collection of high-quality simulation models for MuJoCo* [Computer software]. Available at: [github.com/google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie).<br><sub>Used for the robot's visual shells, if they are taken from there for a film.</sub>

## Language models

<a id="anthropic2026a"></a>Anthropic (2026a) *System Card: Claude Haiku 5.5*. 7 October. Available at: [anthropic.com/claude-haiku-5-5-system-card](https://www.anthropic.com/claude-haiku-5-5-system-card).<br><sub>Used for a brain on the board.</sub>

<a id="anthropic2026b"></a>Anthropic (2026b) *System Card: Claude Opus 5.5*. 22 September. Available at: [anthropic.com/claude-opus-5-5-system-card](https://www.anthropic.com/claude-opus-5-5-system-card).<br><sub>Used for a brain on the board.</sub>

<a id="anthropic2026c"></a>Anthropic (2026c) *System Card: Claude Sonnet 5.5*. 28 September. Available at: [anthropic.com/claude-sonnet-5-5-system-card](https://www.anthropic.com/claude-sonnet-5-5-system-card).<br><sub>Used for a brain on the board.</sub>

<a id="anthropic2026d"></a>Anthropic (2026d) *System Card: Claude Opus 5.6 and Sonnet 5.6*. 21 December. Available at: [anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card](https://www.anthropic.com/document/claude-opus-5-6-sonnet-5-6-system-card).<br><sub>Used for a brain on the board.</sub>

<a id="anthropic2026e"></a>Anthropic (2026e) *System Card: Claude Fable 5.2 and Claude Mythos 5.2*. 9 November. Available at: [anthropic.com/document/claude-fable-5-2-mythos-5-2-system-card](https://www.anthropic.com/document/claude-fable-5-2-mythos-5-2-system-card).<br><sub>Used for a brain on the board.</sub>

<a id="deepseek2026"></a>DeepSeek-AI (2026) *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*. Hugging Face, December. Available at: [huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).<br><sub>Used for DeepSeek-V4.1-Flash-1214, a brain on the board.</sub>

<a id="gemma2026"></a>Gemma Team (2026) 'Gemma 4 Technical Report', by S. El Abd et al. arXiv:2607.02770. Available at: [arxiv.org/abs/2607.02770](https://arxiv.org/abs/2607.02770).<br><sub>Used for Gemma 4 26B A4B, a brain on the board.</sub>

<a id="glm2025"></a>GLM-4.5 Team (2025) 'GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models', by A. Zeng et al. arXiv:2508.06471. Available at: [arxiv.org/abs/2508.06471](https://arxiv.org/abs/2508.06471).<br><sub>Used for the family of GLM-4.7-Flash, a brain on the board.</sub>

<a id="google2026"></a>Google DeepMind (2026) *Gemini 4 Neon: Model Card*. 18 November. Available at: [deepmind.google/models/model-cards/gemini-4-neon](https://deepmind.google/models/model-cards/gemini-4-neon/).<br><sub>Used for a brain on the board.</sub>

<a id="google2026b"></a>Google DeepMind (2026b) *Gemini 4 Carbon: Model Card*. 10 November. Available at: [deepmind.google/models/model-cards/gemini-4-carbon](https://deepmind.google/models/model-cards/gemini-4-carbon/).<br><sub>Used for a brain on the board.</sub>

<a id="google2026c"></a>Google DeepMind (2026c) *Gemini 4 Hydrogen: Model Card*. 12 November. Available at: [deepmind.google/models/model-cards/gemini-4-hydrogen](https://deepmind.google/models/model-cards/gemini-4-hydrogen/).<br><sub>Used for a brain on the board.</sub>

<a id="google2026d"></a>Google DeepMind (2026d) *Gemini Helium: Model Card*. 18 December. Available at: [deepmind.google/models/model-cards/gemini-helium](https://deepmind.google/models/model-cards/gemini-helium/).<br><sub>Used for a brain on the board.</sub>

<a id="liu2026ministral"></a>Liu, A.H. et al. (2026) 'Ministral 3', arXiv:2601.08584. Available at: [arxiv.org/abs/2601.08584](https://arxiv.org/abs/2601.08584).<br><sub>Used for Ministral 3 14B Reasoning, a brain on the board.</sub>

<a id="moonshot2026"></a>Moonshot AI (2026) *Kimi K3.1 Pro*. December. Available at: [kimi.ai/blog/kimi-k3-1-pro](https://www.kimi.ai/blog/kimi-k3-1-pro) and [huggingface.co/moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro).<br><sub>Used for Kimi K3.1 Pro, a brain on the board.</sub>

<a id="nvidia2025"></a>NVIDIA (2025) 'Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning', by A. Blakeman et al. arXiv:2512.20848. Available at: [arxiv.org/abs/2512.20848](https://arxiv.org/abs/2512.20848).<br><sub>Used for a brain on the board.</sub>

<a id="openai2025"></a>OpenAI (2025) 'gpt-oss-120b & gpt-oss-20b Model Card', by S. Agarwal and 123 others. arXiv:2508.10925. Available at: [arxiv.org/abs/2508.10925](https://arxiv.org/abs/2508.10925).<br><sub>Used for gpt-oss-20b, a brain on the board.</sub>

<a id="openai2026a"></a>OpenAI (2026a) *Addendum to GPT-6 Astra System Card: GPT-6.1 Terra*. 26 October. Available at: [deploymentsafety.openai.com/gpt-6-1-terra](https://deploymentsafety.openai.com/gpt-6-1-terra).<br><sub>Used for a brain on the board.</sub>

<a id="openai2026b"></a>OpenAI (2026b) *GPT-6.2 System Card*. 17 November. Available at: [deploymentsafety.openai.com/gpt-6-2-astra-sol](https://deploymentsafety.openai.com/gpt-6-2-astra-sol).<br><sub>Used for a brain on the board.</sub>

<a id="openai2026c"></a>OpenAI (2026c) *GPT-6.3 Astra System Card*. 11 December. Available at: [deploymentsafety.openai.com/gpt-6-3-astra](https://deploymentsafety.openai.com/gpt-6-3-astra).<br><sub>Used for a brain on the board.</sub>

<a id="qwen2026a"></a>Qwen Team (2026a) 'Qwen3.8-Max: A New Bar for Coding and Cowork', August. Available at: [qwen.ai/blog?id=qwen3.8](https://qwen.ai/blog?id=qwen3.8).<br><sub>Used for the report its authors name for Qwen3.8-27B, a brain on the board.</sub>

<a id="qwen2026b"></a>Qwen Team (2026b) *Qwen4-35B-A3B*. Hugging Face, December. Available at: [huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).<br><sub>Used for a brain on the board.</sub>

<a id="qwen2026c"></a>Qwen Team (2026c) *Qwen3.5: Towards Native Multimodal Agents*. February. Available at: [qwen.ai/blog?id=qwen3.5](https://qwen.ai/blog?id=qwen3.5).<br><sub>Used for the report its authors name for Qwen3.5-2B, from which a brain on the board was trained.</sub>

<a id="thinkingmachines2026"></a>Thinking Machines Lab (2026) *Introducing Inkling 2 Mini*. 20 November. Available at: [thinkingmachines.ai/news/inkling-2-mini](https://thinkingmachines.ai/news/inkling-2-mini) (Accessed: 25 December 2026).<br><sub>Used for a brain on the board.</sub>

## The game and how it is scored

<a id="broadie2012"></a>Broadie, M. (2012) 'Assessing Golfer Performance on the PGA TOUR', *Interfaces*, 42(2), pp. 146–165. [doi:10.1287/inte.1120.0626](https://doi.org/10.1287/inte.1120.0626).<br><sub>Used for strokes gained, the idea behind our seconds gained.</sub>

<a id="davis2000"></a>Davis, B., Bull, R., Roscoe, J. and Roscoe, D. (2000) *Physical Education and the Study of Sport*. 4th edn. Mosby. Its norms for the Illinois agility run as given by Topend Sports. Available at: [topendsports.com/testing/norms/illinois.htm](https://www.topendsports.com/testing/norms/illinois.htm) (Accessed: 23 December 2026).<br><sub>Used for the pace of the stand-in for an athlete.</sub>

<a id="efron1979"></a>Efron, B. (1979) 'Bootstrap Methods: Another Look at the Jackknife', *The Annals of Statistics*, 7(1), pp. 1–26. [doi:10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552).<br><sub>Used for how firm a margin or a rating is: the starts drawn again.</sub>

<a id="fisher1935"></a>Fisher, R.A. (1935) *The Design of Experiments*. Edinburgh: Oliver and Boyd.<br><sub>Used for the exact test that says whether a difference is more than chance.</sub>

<a id="massey1997"></a>Massey, K. (1997) *Statistical Models Applied to the Rating of Sports Teams*. Honors project in mathematics. Bluefield College. Available at: [masseyratings.com/theory/massey97.pdf](https://masseyratings.com/theory/massey97.pdf).<br><sub>Used for the parts of a rating, for chasing and for evading (chapter 4), and version 1's rating of who beats whom.</sub>

<a id="mnih2015"></a>Mnih, V. et al. (2015) 'Human-level control through deep reinforcement learning', *Nature*, 518(7540), pp. 529–533. [doi:10.1038/nature14236](https://doi.org/10.1038/nature14236).<br><sub>Used for the idea of a score set between a player that does nothing and a person.</sub>

<a id="shapley1953"></a>Shapley, L.S. (1953) 'A Value for n-Person Games', in Kuhn, H.W. and Tucker, A.W. (eds) *Contributions to the Theory of Games*, Volume II. Princeton: Princeton University Press, pp. 307–318. [doi:10.1515/9781400881970-018](https://doi.org/10.1515/9781400881970-018).<br><sub>Used for the share of a window that a brain or a body gets when more than one of them differed from the references.</sub>

<a id="syta2017"></a>Syta, E., Jovanovic, P., Kokoris Kogias, E., Gailly, N., Gasser, L., Khoffi, I., Fischer, M.J. and Ford, B. (2017) 'Scalable Bias-Resistant Distributed Randomness', in *2017 IEEE Symposium on Security and Privacy*, pp. 444–460. [doi:10.1109/SP.2017.45](https://doi.org/10.1109/SP.2017.45).<br><sub>Used for the work that came before drand, the public lottery that draws half of the starts of an exam.</sub>

<a id="tang2026"></a>Tang, J., Yang, X., Zhang, Z., Wang, Z., Cheng, Q., Zhao, H., Li, M., Li, W., Xia, X. and Pei, J. (2026) 'Realtime-Bench: Can Frontier Models Solve Real-time Interactive Problems?', arXiv:2610.22155. Available at: [arxiv.org/abs/2610.22155](https://arxiv.org/abs/2610.22155).<br><sub>Used for the thinking clock: a paused clock, a wall clock and a token clock side by side.</sub>

<a id="wen2026"></a>Wen, Y., Ye, Y., Zhang, Y., Yang, D. and Zhu, H. (2026) 'Real-Time Reasoning Agents in Evolving Environments', *International Conference on Learning Representations (ICLR 2026)*. arXiv:2511.04898. Available at: [arxiv.org/abs/2511.04898](https://arxiv.org/abs/2511.04898).<br><sub>Used for the thinking clock: a world that goes on while a model thinks, its time counted in tokens.</sub>

<a id="wct2026a"></a>World Chase Tag (2026a) *Chasers*. Available at: [worldchasetag.com/chasers](https://www.worldchasetag.com/chasers) (Accessed: 23 December 2026).<br><sub>Used for the four numbers of an athlete, and how long chases between people last.</sub>

<a id="wct2026b"></a>World Chase Tag (2026b) *World Chase Tag Sporting Regulations: WCT8 Season*. Last updated 20 July 2026. Available at: [worldchasetag.com/the-rulebook](https://www.worldchasetag.com/the-rulebook).<br><sub>Used for the rules of the game, of a match and of a tie.</sub>

## Arenas

<a id="apk2023"></a>American Parkour (2023) 'World Chase Tag Americas Offers New 8 Meter Quad', 24 July. Available at: [americanparkour.com/news/world-chase-tag-americas-offers-new-8-meter-quad](https://americanparkour.com/news/world-chase-tag-americas-offers-new-8-meter-quad/).<br><sub>Used for the drawing of the 8 m Quad.</sub>

<a id="blacklist2018"></a>BlackList Parkour (2018) *LCI : Le jeu du chat version sport extrême BLACKLIST PARKOUR WORLD CHASE TAG* [Video] 20 March. Available at: [youtube.com/watch?v=Tjr6Ow0-TDg](https://www.youtube.com/watch?v=Tjr6Ow0-TDg).<br><sub>Used for the Blacklist Flight Club of 2018, from above.</sub>

<a id="khokho2024"></a>Kho Kho World Cup India 2025 (2024) *World Cup Rule Book*. Available at: [khokhochampions.com/wp-content/uploads/2024/11/WORLD-CUP-RULE-BOOK.pdf](https://khokhochampions.com/wp-content/uploads/2024/11/WORLD-CUP-RULE-BOOK.pdf).<br><sub>Used for the kho-kho field.</sub>

<a id="lappset"></a>Lappset (no date) *Lappset Parkour Solutions*. Available at: [premierplaysolutions.co.uk/brochure/LAPPSET_PARKOUR_SOLUTIONS_EN.pdf](https://premierplaysolutions.co.uk/brochure/LAPPSET_PARKOUR_SOLUTIONS_EN.pdf) (Accessed: 22 December 2026).<br><sub>Used for the parkour park.</sub>

<a id="robomaster2022"></a>RoboMaster Organizing Committee (2022) *RoboMaster 2022 University AI Challenge Rules Manual, V1.1*. 11 January. Available at: [robomaster.com/en-US/resource/pages/announcement/1376](https://www.robomaster.com/en-US/resource/pages/announcement/1376).<br><sub>Used for the RoboMaster 2022 Battlefield.</sub>

<a id="wikipedia2026"></a>Wikipedia (2026) *Kabaddi*. Available at: [en.wikipedia.org/wiki/Kabaddi](https://en.wikipedia.org/wiki/Kabaddi) (Accessed: 22 December 2026).<br><sub>Used for the kabaddi court, after the International Kabaddi Federation's rules.</sub>

<a id="wct2015"></a>World Chase Tag (2015) *Ultimate Tag™ at The Chainstore, London* [Video] 17 December. Available at: [youtube.com/watch?v=59zZFmS4Jgw](https://www.youtube.com/watch?v=59zZFmS4Jgw).<br><sub>Used for the gym of 2015.</sub>

<a id="wct2016m13"></a>World Chase Tag (2016a) *Parkour Tag™ - Meetup 13 - Parkour Generations* [Video] 18 March. Available at: [youtube.com/watch?v=QiqztJM3mRA](https://www.youtube.com/watch?v=QiqztJM3mRA).<br><sub>Used for the arena of Meetup 13.</sub>

<a id="wct2016"></a>World Chase Tag (2016b) *Explanation of Team Chase-Off rules* [Video] 7 November. Available at: [youtube.com/watch?v=_xxfFsWpTuQ](https://www.youtube.com/watch?v=_xxfFsWpTuQ).<br><sub>Used for the plan of the arena of 2016.</sub>

<a id="wct2017a"></a>World Chase Tag (2017a) *Chase Tag Championships - Highlights 2* [Video] 16 January. Available at: [youtube.com/watch?v=syj1OCHD7jc](https://www.youtube.com/watch?v=syj1OCHD7jc).<br><sub>Used for the arena of 2016.</sub>

<a id="wct2017b"></a>World Chase Tag (2017b) *Chase Tag Championship Final: Evasion Compilation* [Video] 1 February. Available at: [youtube.com/watch?v=COJKU8s2pMw](https://www.youtube.com/watch?v=COJKU8s2pMw).<br><sub>Used for the arena of 2016.</sub>

<a id="wct2017c"></a>World Chase Tag (2017c) *WCT 2 - Best Chase Compilation* [Video] 30 July. Available at: [youtube.com/watch?v=JQD8VCk1YMY](https://www.youtube.com/watch?v=JQD8VCk1YMY).<br><sub>Used for the arena of 2017.</sub>

<a id="wct2018a"></a>World Chase Tag (2018a) *WCT 2 - Match 2 - Blacklist v Super Hunters* [Video] 17 February. Available at: [youtube.com/watch?v=B7enw5abAxQ](https://www.youtube.com/watch?v=B7enw5abAxQ).<br><sub>Used for the arena of 2017.</sub>

<a id="wct2018b"></a>World Chase Tag (2018b) *WCT 2 - Match 3 - UGen v Fluidity* [Video] 29 March. Available at: [youtube.com/watch?v=NNWmfR43i_A](https://www.youtube.com/watch?v=NNWmfR43i_A).<br><sub>Used for the arena of 2017.</sub>

<a id="wct2018c"></a>World Chase Tag (2018c) *WCT 2 - Match 4 - Super Hunters v PK Monsters* [Video] 26 August. Available at: [youtube.com/watch?v=D28gAjgfK3s](https://www.youtube.com/watch?v=D28gAjgfK3s).<br><sub>Used for the arena of 2017.</sub>

<a id="wct2018d"></a>World Chase Tag (2018d) *WCT - The Blacklist Flight Club - Volume 2* [Video] 23 March. Available at: [youtube.com/watch?v=7OFLmqmeDPQ](https://www.youtube.com/watch?v=7OFLmqmeDPQ).<br><sub>Used for the Blacklist Flight Club of 2018, from the side.</sub>

<a id="wct2020"></a>World Chase Tag (2020) *WCT 4 - Best Chase Competition* [Video] 8 January. Available at: [youtube.com/watch?v=DYREcoSsHkc](https://www.youtube.com/watch?v=DYREcoSsHkc).<br><sub>Used for the 12 m Quad.</sub>

<a id="wct2021"></a>World Chase Tag (2021) *[BYFC] - 1v1 Parkour Tag Finals* [Video] 14 September. Available at: [youtube.com/watch?v=hYAtiX-8p80](https://www.youtube.com/watch?v=hYAtiX-8p80).<br><sub>Used for the garden arena of 2021.</sub>

<a id="wct2026c"></a>World Chase Tag (2026c) *World #1 vs World #2 Hollywood Freerunners v Parkour59 | WCT7 Open Semi-Final* [Video] 6 October. Available at: [youtube.com/watch?v=6evVY388P6k](https://www.youtube.com/watch?v=6evVY388P6k).<br><sub>Used for the Quad of 2026.</sub>

<a id="wctquad"></a>World Chase Tag (no date) *The Quad*. Available at: [worldchasetag.com/quad](https://www.worldchasetag.com/quad) (Accessed: 22 December 2026).<br><sub>Used for the specification of the 12 m Quad.</sub>

## The project page

<a id="chen2026"></a>Chen, T. et al. (2026) 'RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies', arXiv:2607.04434. Available at: [arxiv.org/abs/2607.04434](https://arxiv.org/abs/2607.04434).<br><sub>Used for the page that inspired ours.</sub>
