# Blacklist Flight Club, 2018

The shopping centre in Noisy-le-Grand has two distinctive features in both recordings.
Red diagonal strips cross the tiled floor, and the dark platforms at opposite ends of
the course carry the words CHAT and ARCADES. The long beam with the short crosspiece
is between them. The shots from high up look across the CHAT platform. The rings of
light, spectators and television graphics are outside the model.

| Source | Pixels | Fit frames in seconds | Held out before measurement |
|---|---|---|---|
| [World Chase Tag, The Blacklist Flight Club, Volume 2](https://www.youtube.com/watch?v=7OFLmqmeDPQ) | 1920 × 1080 | A 151.5, B 4.5, C 15.5, D 7.5 | [G 62.5](https://youtu.be/7OFLmqmeDPQ?t=62) |
| [BlackList Parkour, LCI report](https://www.youtube.com/watch?v=Tjr6Ow0-TDg) | 1280 × 720 | E 69.0, F 71.5, J 74.0, K 76.0, L 67.5, M 72.3 | [H 73.0](https://youtu.be/Tjr6Ow0-TDg?t=73) |

Times run from the start of each upload. Use the first frame at or after the given time,
at the original video size, including the broadcast graphics. The low camera in
A through D shares one position. The overhead camera moves and each shot has its own position.
The two checks come from the same cameras and test the fit on other frames.

The centre of the stem of the middle T is the origin while fitting. Positive y runs towards
the ARCADES platform. Positive x runs to the right when facing that way. No dimensioned plan
was available. As in [the 2017 reconstruction](wct2017_readings.py), the provisional scale
takes a long straight board to be 2.44 m. Here it is the stem of the middle T.
Any scale error applies to the whole layout.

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

The fit uses 244 readings across ten frames. The median residual is 8.63 px.
With the cameras held fixed, ten more readings along the foot of the banners
give a rectangular floor about 8.3 m east to west by 8.2 m south to north.
The east line is the least certain, with just two readings. The XML shifts
the origin to the centre of this rectangle.

For each point below, `views.py` estimated the camera from the other points
in the same frame and predicted the omitted point with the geometry frozen.

| Frame | Points | Median | Worst | Median at fitted distance | Worst at fitted distance |
|---|---:|---:|---:|---:|---:|
| G | 24 | 11.9 px | 28.0 px | 3.8 cm | 14.2 cm |
| H | 23 | 8.8 px | 22.9 px | 6.7 cm | 18.7 cm |

The centimetres convert image residuals using fitted focal length and range.
A uniform scale change leaves all pixel predictions unchanged. An independently
known length is needed to check absolute dimensions.

The nine surfaces are the central T, the east beam, the two large decks,
the western T including its inclined arm, the rear beam and the short bridge.
The generator uses the fitted joints for three rail frames. It estimates the
legs, hidden connections and bracing. Some small clamps, braces and feet are
omitted. The fit tests only the measured landmarks. The equipment colours,
robot starts and invisible safety walls are simulation choices.

The east beam is clearest in A, C and D, all from the same position.
Its height comes from aligning the top with the visible feet on the floor.
The rear of the high frame uses the spacing and height of its front posts.
These two single-view estimates need a clearer view from the opposite side.
The chaser starts facing up the western aisle. In short walking tests the
southern centre start led the chaser back across the south line. Even with
the western start the fixed rules can still carry a robot beyond the lines.
