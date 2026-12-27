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
moves its camera centre about 26 cm and brings its worst miss down to 25 px.
The overhead camera moves and each shot has its own position.
G and H were reserved before measurement. After freezing the geometry we read
two more frames, N and P. All four test other instants from the same two recordings.
P is only 0.7 s after L. It gives little independent evidence about camera position.

The centre of the stem of the middle T is the origin while fitting. Positive y runs towards
the ARCADES platform. Positive x runs to the right when facing that way. No dimensioned plan
was available. As in [the 2017 reconstruction](wct2017_readings.py), the provisional scale
takes a long straight board to be 2.44 m. Here it is the stem of the middle T.
The freely fitted east and west beams come out at 2.46 and 2.42 m. They agree
with that choice if all three boards were cut alike. Any scale error applies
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
give a rectangular floor about 8.35 m east to west by 8.25 m south to north.
The east line is the least certain, with just two readings. The XML shifts
the origin to the centre of this rectangle.

For each point below, `views.py` estimated the camera from the other points
in the same frame and predicted the omitted point with the geometry frozen.

| Frame | Points | Median | Worst | Median at fitted distance | Worst at fitted distance |
|---|---:|---:|---:|---:|---:|
| G | 24 | 12.1 px | 22.1 px | 4.1 cm | 13.3 cm |
| H | 23 | 8.3 px | 21.1 px | 5.7 cm | 17.1 cm |
| N | 24 | 7.6 px | 21.7 px | 3.3 cm | 7.7 cm |
| P | 13 | 11.4 px | 58.8 px | 5.8 cm | 24.0 cm |

The largest miss is the high front joint on the right of the CHAT frame in P.
With that joint omitted, its predicted pixel is (591, 190) against (544, 155)
read from the frame. The TV panel hides the near ends of two boards. With only
12 other points to place the camera, this view gives a weak check on that rail.
We retained the reading and left the geometry unchanged.

The centimetres convert image residuals using fitted focal length and range.
A uniform scale change leaves all pixel predictions unchanged. An independently
known length is needed to check absolute dimensions.

The nine surfaces are the central T, the east beam, the two large decks,
the western T including its inclined arm, the rear beam and the short bridge.
The generator uses the fitted joints for three rail frames. It estimates the
legs, hidden connections and bracing. Some small clamps, braces and feet are
omitted. The fit tests only the measured landmarks. The equipment colours,
robot starts and invisible safety walls are simulation choices.

The high frame shares a height and width at both ends. Its rear joints can
be seen against the shopfront in A and C and from above in E, F and M.
The chaser starts facing north in the west aisle. Even with a clear path
from there to every start, a robot following the fixed rules can cross a line.
