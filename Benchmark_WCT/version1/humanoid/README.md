# humanoid: two G1 robots, their controller, driver and referee

| file | contents |
|---|---|
| `fetch_svm.py` | fetches Super Visual Mimic's compiled G1 model, released policy and source at pinned commits into `third_party/svm/`, each file checked |
| `g1.py`, `svm.py` | the G1 of that model in our own scenes; the policy at its controls at 50 Hz, with its depth image ray-cast in closed form; several robots in one world, each seeing the others |
| `check_svm.py` | accepts our port against the authors' recorded states, then measures the policy on their clips |
| `guests.py` | controllers of other makers behind the same fifteen commands (`policies/`: those whose `meta.json` names a `family`), each shown the robot as its maker shows it, with its own motor gains |
| `check_guest.py` | what a controller makes of each command, alone on a flat floor: speeds, turning rates, falls, changes of command |
| `camera.py` | the picture of a robot's own camera, for the onboard RGB camera track: ray-cast in closed form, no OpenGL |
| `terrain.py` | the floor map of an arena: where a robot can stand, the platforms and their edges |
| `navigate.py` | the driver: plans the way on the floor map, chooses walking or running, lines up and crosses platforms |
| `moves.py` | what a policy can do at each platform: getting on, over and down, from many run-ups |
| `doors.py` | how well the driver itself takes the robot over each platform, from anywhere, in 24 trials; the crossings a game may use |
| `agents.py`, `llm.py` | what a player sees and may answer; the fixed rules; the text a language model gets |
| `game.py` | a game under World Chase Tag rules, adapted to robots, and its referee; each robot can run under its own policy, with its own proven crossings |
| `person.py` | a stand-in for an athlete at any speed, for the human scale: the robot's body carried at a person's pace over floor and structures, with a mind of its own |
| `chase.py`, `match.py` | earlier stages: two robots steered by simple rules; the fixed-rule baseline |
| `processes.py` | plays games side by side, each in a process of its own: one that the system kills loses only its own game |
| `render.py`, `replay.py` | films and picture sheets on the CPU, every pixel a ray cast by MuJoCo |

Games are run through [`../benchmark/play.py`](../benchmark/play.py). The rules, as they carry over to robots: the
chaser starts where the arena says (in the 12 m arena on the floor behind the Frontline, which a walking robot cannot
cross; in its superseded version 3 on the Starter Plate), the evader on open floor at least 4 m away on foot; any contact is a tag (whether an
arm made it is recorded); 30 s without one is an escape (World Chase Tag has 20 s, for people three times as fast); a
robot that falls loses.
