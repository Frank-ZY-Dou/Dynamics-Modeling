# humanoid: two G1 robots, their controller, driver and referee

| file | contents |
|---|---|
| `fetch_svm.py` | fetches Super Visual Mimic's compiled G1 model, released policy and source at pinned commits into `third_party/svm/`, each file checked |
| `g1.py`, `svm.py` | the G1 of that model in our own scenes; the policy at its controls at 50 Hz, with its depth image ray-cast in closed form; several robots in one world; from the depth image of a controller that knows terrain alone the others are blanked out |
| `check_svm.py` | accepts our port against the authors' recorded states, then measures the policy on their clips |
| `guests.py` | controllers of other makers behind the same fifteen commands (`policies/`: those whose `meta.json` names a `family`), each shown the robot as its maker shows it, with its own motor gains |
| `check_guest.py` | what a controller makes of each command, alone on a flat floor: speeds, turning rates, falls, changes of command |
| `camera.py` | the picture of a robot's own camera, for the onboard RGB camera track: ray-cast in closed form, no OpenGL |
| `terrain.py` | the floor map of an arena: where a robot can stand, the platforms and their edges |
| `navigate.py` | the driver: plans the way on the floor map, looks 1.6 s ahead, keeps off structures and inside the line, lines up and crosses platforms |
| `motion.py` | how a robot answers its commands: measured once for every controller, for the driver to look ahead with |
| `hands.py` | a strong hand, for a controller that wants one: it holds the structure that it touches until it is told to let go; everybody else plays as before |
| `course.py` | how much room a robot needs beside structures: tried in chases against the reference, the same for every controller |
| `ground.py` | what a controller can do with ground that goes up and down: ledges, stairs, ramps, gates and low passages, 24 trials each |
| `moves.py` | what a policy can do at each platform: getting on, over and down, from many run-ups |
| `doors.py` | how well the driver itself takes the robot over each platform, from anywhere: the quickest safe run-up, chosen on 24 trials and proven on 24 others; the crossings a game may use |
| `agents.py`, `llm.py` | what a player sees and may answer; the fixed rules; the text a language model gets |
| `game.py`, `referee.py` | a game under World Chase Tag rules, adapted to robots, and its referee; each robot can run under its own policy, with its own proven crossings |
| `exploits.py`, `search.py` | players that look for holes in the rules; a planner that needs no model |
| `person.py` | a stand-in for an athlete at any speed: the robot's body carried at a person's pace over floor and structures, with a mind of its own |
| `processes.py` | plays games side by side, each in a process of its own: one that the system kills loses only its own game |
| `render.py`, `replay.py` | films and picture sheets on the CPU, every pixel a ray cast by MuJoCo |

Games are run through [`../benchmark/play.py`](../benchmark/play.py). The rules, as they carry over to robots, are at the top of [`referee.py`](referee.py), case by case in [`../tools/test_rules.py`](../tools/test_rules.py), and
explained in [`../docs/SCORING.md`](../docs/SCORING.md#one-chase-one-number). The chaser starts where the arena says (in the 12 m arena on the floor behind the Frontline, which a walking robot cannot cross), the evader on
open floor at least 4 m away on foot.
