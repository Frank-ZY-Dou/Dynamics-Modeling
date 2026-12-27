# Blacklist Flight Club, 2018

The shopping centre in Noisy-le-Grand has two distinctive features in both recordings.
Red diagonal strips cross the tiled floor, and the dark platforms at opposite ends of
the course carry the words CHAT and ARCADES. The long beam with the short crosspiece
is between them. The shots from high up look across the CHAT platform. The rings of
light, spectators and television graphics are outside the model.

| Source | Pixels | Fit frames in seconds | Check frames in seconds |
|---|---|---|---|
| [World Chase Tag, The Blacklist Flight Club, Volume 2](https://www.youtube.com/watch?v=7OFLmqmeDPQ) | 1920 × 1080 | A 151.5, B 4.5, C 15.5, D 7.5 | [G 62.5](https://youtu.be/7OFLmqmeDPQ?t=62), [N 38.5](https://youtu.be/7OFLmqmeDPQ?t=38) |
| [BlackList Parkour, LCI report](https://www.youtube.com/watch?v=Tjr6Ow0-TDg) | 1280 × 720 | E 69.0, F 71.5, J 74.0, K 76.0, L 67.5, M 72.3 | [H 73.0](https://youtu.be/Tjr6Ow0-TDg?t=73), [P 68.2](https://youtu.be/Tjr6Ow0-TDg?t=68) |

Times run from the start of each upload. Use the first frame at or after the given time,
at the original video size, including the broadcast graphics. A, C and D share a low camera position.
With B tied to the same position the near rail misses by 48 px. Fitting B separately
moves its camera centre about 22 cm and brings its worst miss down to 25 px.
The overhead camera moves and each shot has its own position.
G and H were reserved before measurement. After freezing the geometry we read
two more frames, N and P. All four test other instants from the same two recordings.
P is only 0.7 s after L. It gives little independent evidence about camera position.

The centre of the stem of the middle T is the origin while fitting. Positive y runs towards
the ARCADES platform. Positive x runs to the right when facing that way. No dimensioned plan
was available. The scale comes from the thickness of the tubes, 48.3 mm: the stem of the
middle T is 2.02 m long ([below](#the-same-arena-measured-twice)). Any scale error applies
to the whole layout.

## Repeat the measurement

Extract at the times in the table from the corresponding full-resolution upload.
For example, the low view at 4.5 seconds can be read with the following commands.

```sh
ffmpeg -ss 4.5 -i volume2.mp4 -frames:v 1 -q:v 1 B.jpg
python arena/measure/look.py grid B.jpg 990 803 B-grid.png
python arena/measure/views.py arena/measure/flight2018_readings.py
python arena/measure/look.py draw arena/measure/flight2018_readings.py B B.jpg B-overlay.png
python arena/make_flight2018.py --check
python arena/verify_flight2018.py
```

The fit uses 256 readings across ten frames. The median residual is 7.11 px.
The largest miss is 30.4 px on the far corner of the western beam in E.
The east beam is visible from the side in A, C and D. J also shows its south end,
and J and M show the feet at its north end. In F the near end of the bridge blends
into a rail, so only the two far corners were read there.
With the cameras held fixed, ten more readings along the foot of the banners
give a rectangular floor. The arena file takes the line from the second measurement,
which has 48 points on it, and shifts the origin to the centre of that rectangle.

For each point below, `views.py` estimated the camera from the other points
in the same frame and predicted the omitted point with the geometry frozen.

| Frame | Points | Median | Worst | Median at fitted distance | Worst at fitted distance |
|---|---:|---:|---:|---:|---:|
| G | 24 | 12.1 px | 22.1 px | 3.4 cm | 11.1 cm |
| H | 23 | 8.3 px | 21.1 px | 4.7 cm | 14.2 cm |
| N | 24 | 7.6 px | 21.7 px | 2.8 cm | 6.4 cm |
| P | 13 | 11.4 px | 58.8 px | 4.8 cm | 19.9 cm |

The largest miss is the high front joint on the right of the CHAT frame in P.
With that joint omitted, its predicted pixel is (591, 190) against (544, 155)
read from the frame. The TV panel hides the near ends of two boards. With only
12 other points to place the camera, this view gives a weak check on that rail.
We retained the reading and left the geometry unchanged.

The centimetres convert image residuals using fitted focal length and range.
A uniform scale change leaves all pixel predictions unchanged.

The nine surfaces are the central T, the east beam, the two large decks,
the western T including its inclined arm, the rear beam and the short bridge.
The generator uses the fitted joints for three rail frames and estimates the legs.
Some small clamps, braces and feet are omitted. The fit tests only the measured landmarks.
The equipment colours, robot starts and invisible safety walls are simulation choices.

The high frame shares a height and width at both ends. Its rear joints can
be seen against the shopfront in A and C and from above in E, F and M.

## The same arena measured twice

Before this measurement was known, the arena had been measured from World Chase Tag's recording
alone: 715 readings in 13 frames of the camera beside the south-east corner, median miss 0.7 px
([`flight2018_second.json`](flight2018_second.json)). That fit takes its scale from the tubes.
Over 467 places a tube of 48.3 mm is as wide as the tubes in the pictures, to 1 %, when the
stem of the middle T is 2.02 m long. The heights that follow are those of World Chase Tag's kit:
the dark platforms stand at 0.56 and 0.59 m (kit 0.60), the two high boards at 1.59 m (1.62),
the tops of the frames at 1.82 to 1.87 m (1.85).

With one scale for both, 31 corners and joints lie 6 cm apart in plan (median, 20 cm at most)
and 3 cm in height (7 cm at most). Neither is best at everything. The second sees sharply, but
from one place, so its depth is weak: held against all 340 readings of the ten frames and the
four checks above, it misses them by 4.5 cm (median) where this fit misses them by 3.2 cm. The
places in the arena file are therefore those of this fit. The second gives what this one lacks,
marked SECOND in the [generator](../make_flight2018.py): the scale, the line, the narrow beam
between the high boards and the ARCADES frame, and the heights of the rails and ties.
