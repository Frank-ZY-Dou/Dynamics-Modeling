# PlayGround_Reconstruction

A Unitree G1 with two Wuji Hand 2.2 hands recreates an [11.67-second dishwashing clip](https://x.com/_vztu/status/2135278593303629870) in MuJoCo. The right hand scrubs the top plate while the left grips the rim and throws the plate into the rear basin.

<p align="center">
  <a href="https://raw.githubusercontent.com/Frank-ZY-Dou/Dynamics-Modeling/main/PlayGround_Reconstruction/dishwashing/media/dishwashing.mp4">
    <picture>
      <source media="(min-width: 540px)" srcset="dishwashing/media/real-to-sim.webp">
      <img src="dishwashing/media/real-to-sim.gif" alt="Original footage on the left and the G1 simulation on the right, played in sync" width="846">
    </picture>
  </a>
</p>

[Full sequence](https://raw.githubusercontent.com/Frank-ZY-Dou/Dynamics-Modeling/main/PlayGround_Reconstruction/dishwashing/media/dishwashing.mp4) · [Fixed camera](https://raw.githubusercontent.com/Frank-ZY-Dou/Dynamics-Modeling/main/PlayGround_Reconstruction/dishwashing/media/hands.mp4) · [First grip at 0.1×](https://raw.githubusercontent.com/Frank-ZY-Dou/Dynamics-Modeling/main/PlayGround_Reconstruction/dishwashing/media/first-grip.mp4) · [Code and replay](dishwashing/)

## Progress

- **19 plates in one continuous run.** All 19 were scrubbed, lifted and landed in the rear basin. The [stack](dishwashing/results/stack.json) dropped 145 mm on a fixed floor, leaving seven plates. Only the robot joints have motors. Gravity and contact determine the plate trajectories.
- **Zero recontacts after release.** No plate touched a hand, arm or sponge again after separation. An [independent replay](dishwashing/results/independent.json) reproduced all 22,008 simulation steps exactly on the tested build.
- **One-piece sponge.** The [foam model](dishwashing/results/foam_measures.json) measures 111 × 82 × 64 mm at rest. Contact loads produced up to 7.1 mm of local compression and 13.4 mm of fold rise.

## Limitations

- **Motion.** The [throws](dishwashing/media/motion.png) are slower on screen, averaging 29.7 px/frame against 36.3 in the clip. At 1080 × 1920, mean centre errors were 83.8 px for plates (165 marks) and [139 px for the sponge](dishwashing/results/audit.json). First contact averaged [4.7 cm](dishwashing/results/landings.csv) from manually estimated targets. The single camera cannot resolve hidden landing positions.
- **Contact and cleaning.** The simulator uses simplified contact shapes. The detailed foam deformation and water flow do not feed back into the dynamics. Scrubbing reached every [initially stained cell](dishwashing/media/cleaning.png) in the light-film model, covering 83.5% of the upper face on average. The model cannot establish real cleanliness.
- **Transfer.** The base is fixed, the left thumb has a passive pick and the right hand starts with the sponge. The controller was tuned offline for this stack. Balance, plate breakage and hardware operation remain untested.
