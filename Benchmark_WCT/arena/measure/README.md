# measure: an arena from its video

Seven of World Chase Tag's arenas came here in this way, and the next ones shall too: one method for all, so that every arena can be checked alike
and every improvement serves all of them. A language-model agent that runs commands and looks at pictures does the work; a person sets the goal and
judges the pictures. An arena takes the agent about two hours, and no GPU.

| file | what it does |
|---|---|
| [`look.py`](look.py) | the eyes: chooses sharp frames, enlarges them with a pixel grid, draws the fitted model into a frame |
| [`views.py`](views.py) | the fit: cameras, boards, tubes and rings as named numbers, least squares on the pixels; its first lines explain the format |
| [`suggest.py`](suggest.py) | shows which dimensions are uncertain and suggests which points to look for in other pictures |
| [`evaluate_suggestions.py`](evaluate_suggestions.py) | hides some of the fitting pixels and compares three ways to choose which ones to read again |
| [`find.py`](find.py) | the helper: proposes readings near the places that a first fit foretells, edges of boards and middle lines of tubes, for a readings file written like [`wct2026_readings.py`](wct2026_readings.py). Look at every one that it proposes. Needs OpenCV |
| `*_readings.py` | an arena as a program: its source, its names, what was read where. [`wct2021_readings.py`](wct2021_readings.py) is the best one to learn from |
| `*_readings.fit.json` | the numbers that came out, with their formal errors |

**You need** a video that anybody can look up, as sharp as there is (4K is worth a lot), with the arena filmed from at least two places; one length that is
known from elsewhere, such as a part of World Chase Tag's kit; and the packages of [`requirements.txt`](../../requirements.txt).

## The loop

**1. Look.** Find the sharp frames that show the arena from places far apart, seven at least. Put two aside at once: the fit will not see them, and at the end they
say how good it is.

```bash
python arena/measure/look.py frames VIDEO.mp4 frames --every 0.5 --keep 60        # t0269.8.jpg is the frame at 269.8 s
```

**2. Read.** Enlarge a corner, a foot, a joint, and write down its pixel. A guessed pixel does more harm than a missing one.

```bash
python arena/measure/look.py grid frames/t0269.8.jpg 2676 1253 corner.png
```

**3. Write.** The arena is a program, `NAME_readings.py`, in which every unknown number is a name: a board has five (its middle, its turn, its two sides) and a height, a tube
six (its two ends), a camera seven. **What is built alike shares a name.** The corners of a table share its height, a foot stands under its corner, two equal tables share
their sides, shots from one tripod share its place. These relations stand in for what no frame shows.

**4. Fit** the arena and all cameras together. Begin with the few parts that hold the cameras, two tables and a long beam, and add the others one by one.

```bash
python arena/measure/views.py arena/measure/NAME_readings.py                      # writes NAME_readings.fit.json
```

To decide where to look again, read the fit beside the readings file. Run `views.py` again first if you have changed the readings.

```bash
python arena/measure/suggest.py arena/measure/flight2018_readings.py --top 5
```

For each part (the name before the last dot), the report shows the length or coordinate with the largest formal error, in centimetres.
For example, the seven pictures that name `rear.y` in Flight Club come from five camera places. A, C and D share the same three
position names. When only one place sees a part, look for it from another side. A shared dimension keeps its own name.
The second table ranks `LOOSE` measurements separately because the first fit was held fixed. Neither table uses the check frames.
These errors depend on the assumed scale and pixel noise. A small error can still go with a wrong model or a wrong scale.

To ask for more readings, try the following. In picture B a shoe and a rail obscure the foot of the ramp. Exclude that
rectangle in the original pixels. Repeat `--exclude` for other obstructions.

```bash
python arena/measure/suggest.py arena/measure/flight2018_readings.py --next --top 5
python arena/measure/suggest.py arena/measure/flight2018_readings.py --next --top 5 --exclude B 1060 405 1200 495
```

The tool projects a point already read elsewhere into each fitting picture where it is missing. It skips free locations
(`?`), points outside the image and excluded regions. **Inspect each suggestion in the picture.** A person can block the view
and two parts can look alike. Use `look.py grid` to read the real pixel. Never copy the predicted pixel into the fit.
If the first suggestion is hidden, exclude it and ask again. Later suggestions assume you took the earlier ones.

Gain estimates how much a reading would reduce the sum of the variances of the fitted lengths and coordinates, as a share
of the original sum. The calculation uses the weighted derivatives at the saved fit. It keeps the correlations with cameras
and angles and updates the covariance after each choice. It assumes independent pixel noise and a locally linear model.
The gain says nothing about visibility or an error in the scale. Check the actual effect in the pictures put aside.

**5. Doubt.** Draw the model into the frames, above all into those that the fit has not seen, and try to prove it wrong.

```bash
python arena/measure/look.py draw arena/measure/NAME_readings.py s269.8 frames/t0269.8.jpg drawn.png
```

The report also moves every box as a whole, foretold from everything else in the picture: a box that stands wrong as a whole shows there and not in its single corners.

A reading far off is a misread pixel, a wrong idea of what the thing is, or a part that is missing. Compare what must be alike: equal tables, the places of a camera on
a stand, parts of the kit and their drawings, people and their height. Then go back to 2, until frames that you have not used show nothing new.

## Test the suggestions

```bash
python arena/measure/test_suggest.py
python arena/measure/evaluate_suggestions.py arena/measure/flight2018_readings.py --seeds 5 --hide 64 --add 1 5 10
```

For each split, fit from `START` with 64 readings hidden. Leave at least two camera places for each hidden point and at least
ten readings in any picture from which one is taken. Give all three methods the same list of hidden points that still project
inside their pictures, without the measured pixels. This assumes somebody has checked visibility. Choose ten readings at
random, ten spread across pictures and landmarks, or the ten suggested by the reduced fit. Freeze each order before
revealing any pixels. Restore the first one, the first five and all ten in turn. Refit each set from the same start.

One line of JSON per split and budget gives the errors on each `CHECKS` picture before and after adding readings. For a comparison,
average the frame medians within a split, then across splits. Compare the frame maxima separately. A lower predicted
variance does not guarantee a lower median miss. This test needs check pictures, which the 2016 and 2017 fits lack.

## Four habits

- **Say how sure every part is**, in the script that writes the arena: `FIT`, placed from two camera places or more; `ONE`, seen from one place, with what was borrowed from the parts
  beside it; `EST`, in no frame, a guess.
- **Set `LAST_STAGE = True`.** With hundreds of names the damped steps end centimetres short of the minimum; this takes the fit down to it. (The arenas of 2016, 2017 and 2021 were published without it and stay as they are.)
- **What is read less surely does not move the cameras.** Put it into `LOOSE`: it is placed after the fit, with everything else held.
- **Heights decide.** A robot 1.32 m tall walks under a beam at 1.60 m and not under one at 1.10 m. Version 3 of the Quad had two beams half a metre too high; nothing in the
  drawing objected, and robots walked where the real arena is closed ([the story](../README.md#the-wct-quad)). Read every beam that a way could lead under from two camera places.

## From the fit to an arena

`arena/make_NAME.py` takes its numbers from `NAME_readings.fit.json` and writes `arena/NAME.xml` and `arena/NAME_walls.xml`; [`make_wct2021.py`](../make_wct2021.py) is there to copy from. No
number is typed into the XML by hand, and `--check` says whether the two files are what the script writes. Then go on with [step 3 of Enter an arena](../../CONTRIBUTING.md#enter-an-arena).

Say how good it is, in numbers. Ours:

| arena | video | readings | median miss | two frames that the fit has not seen |
|---|---|---|---|---|
| 2026 | one, 1920 x 1080 | 3,043 in 22 frames | 0.7 px | foretold to 1.5 and 2.1 cm (median) |
| 2021 | one, 3840 x 2160 | 748 in 23 frames | 9.5 px | 2.6 and 5.9 cm |
| [2018](flight2018.md) | two, 1920 x 1080 and 1280 x 720 | 256 in 10 frames | 7.1 px | four frames: 3.4, 4.7, 2.8 and 4.8 cm; and a second, separate measurement 6 cm away |
| 2017 | four, 1280 x 720 | 262 in 7 frames | 4.0 px | none was put aside |
| 2016 | two, 1920 x 1080 | 120 in 7 frames, 55 more placed with the cameras held | 5.5 px | none was put aside |
| Meetup 13, 2016 | one, 1920 x 1080, a wide lens | 1,213 in 29 frames | 1.5 px | three frames: 2.9, 2.4 and 1.4 cm |
| 2015 | one, 1920 x 1080, a wide lens | 687 in 12 frames | 1.8 px | 3.9 and 4.8 cm |

The frames themselves belong to somebody: they stay on your disk, and the readings name the video and the second.

## A brief for your agent

Any agent with a shell that can look at pictures will do. This is what to tell it; fill in the first line:

```text
Measure the World Chase Tag arena in this video, so that robots can play in it: LINK. The arena shall be called NAME.
Work in this repository and with its method. Read arena/measure/README.md, arena/measure/views.py and arena/measure/wct2021_readings.py first.
Go round the loop: look, read, write, fit, doubt. Read every pixel in an enlargement (look.py grid) and look at every enlargement yourself; never guess one.
Put two sharp frames aside from the start (CHECKS). Give parts that are built alike the same names. Fix the scale by one known length and say where it comes from.
After every fit draw the model into the frames (look.py draw) and look at the drawings. Explain every reading that is far off, or take it out and say so.
Mark every part FIT, ONE or EST. Beams that a robot 1.32 m tall could walk under need two camera places.
Then write arena/make_NAME.py after arena/make_wct2021.py, and report: readings, frames, camera places, median miss, the miss in the frames put aside, and what you are not sure of.
Ask before you download anything. Keep the frames out of the repository.
```

## Make it better

The method is not finished, and it gets better by use. If it fails on your footage, mend it here, in a pull request of its own, rather than start another beside it: arenas that were measured in
different ways cannot be compared, and an arena nobody else can measure again cannot be checked. What it lacks most:

- a camera followed through a whole shot, so that a pan gives a hundred frames and not one;
- readings proposed by a program for any arena and lens, as `find.py` does for one kind of file, with an error for every one;
- a hint, after every fit, which reading would help most next, and which beam is not yet sure enough for a robot's way;
- things that bend: nets, mats, curved walls.

A change is judged by the arenas that are here: `views.py --selftest` passes, the six fits come out again (say by how much they moved), and the two frames put aside in 2021 are foretold at least as
well as now.
