# Front/back and up/down cues (the processing applied to sources)

As of audiospace 0.8.5. This lists the processing that the library
(`audiospace/`) and the Localization Tool (the listening test app,
`demo/localization_app.py`) apply to sources to make front and back, and up
and down, easier to tell apart. (日本語版は [CUES.md](CUES.md)。)

The counts are:

- Front/back cues: 4 (measured HRTF, quieter sounds behind, more muffled
  sounds behind, head wobble) and 1 user action (turning with the left and
  right arrows)
- Up/down cues: 6 (full-sphere measured HRTF, reference sound, head tilt,
  up/down emphasis, floor reflection, directional reflections of a space) and
  1 user action (turning the face up and down with Page Up and Page Down)
- Common to both: distance attenuation and the reverb send

For each one, this gives what it does, its setting at start, its numbers and
where it is in the code. At the end it describes one problem that was found
and fixed while this list was being written.

"At start" means the value when the Localization Tool starts with no saved
settings (for example, the first time). The tool carries most of its settings
over to the next start, such as the HRTF, head wobble, front/back emphasis
and space. Head tilt, up/down emphasis, floor reflection, repeat and the
reference sound are not carried over: the first three always start off, and
the last two always start on.

## Front/back cues

### 1. Measured HRTF (differences in tone caused by the pinna)

Because of the shape of the pinna, sounds from the front and sounds from
behind differ in tone. audiospace uses the Viking HRTF (measured on a KEMAR
dummy head fitted with 20 different silicone pinnae) and convolves each
source with the HRTF of the measured direction nearest to it. There is no
interpolation.

- At start: pinna E (chosen in listening tests)
- With the synthetic HRIR there is no front/back difference in tone (front
  and back are numerically identical). Only cues 2 onward then remain
- Where: `HrirSet.indices_for` in `audiospace/hrtf.py` (chooses the nearest
  direction); the convolution is in `audiospace/convolver.py`

### 2. Quieter sounds behind (an artificial cue)

The further behind a sound is, the lower its volume. The strength is set by
"Front/back emphasis, percent" in the settings.

- Formula: volume = 1 − strength × (1 − cos azimuth) ÷ 2 × elevation weight.
  Azimuth 0 is the front
- The elevation weight above the horizontal is cos elevation (about 0.71 at
  45 degrees up). Below, it stays at 1 down to 45 degrees down and weakens
  from there towards straight down (√2 × cos elevation, about 0.71 at 60
  degrees down). It has no effect straight up or straight down (there is no
  front or back there)
- The weight stays at 1 down to 45 degrees down so that, combined with the
  up/down emphasis, a low sound behind does not end up as bright as a level
  sound behind
- At the starting 35 percent: 0.825 times (about −1.7 dB) at the side and
  0.65 times (about −3.7 dB) straight behind. The front does not change
- The strength is capped at 90 percent (so that a sound straight behind does
  not disappear)
- Where: `front_back_gain_many` in `audiospace/geometry.py`, called from
  `_place_spatial` in `audiospace/engine.py`. The volume changes smoothly
  within a block

### 3. More muffled sounds behind (an artificial cue)

The further behind a sound is, the more of its highs are cut. The strength
is set by the same "Front/back emphasis" as in 2.

- A first-order low-pass filter. The strength is rounded to 24 steps, and
  sources on the same step are processed together
- As in 2, the strength is multiplied by the elevation weight. It is not
  applied straight up or straight down
- At the starting 35 percent, the highs of a sound straight behind are −3 dB
  at about 8.9 kHz (about −2.6 dB at 8 kHz). A mild muffling
- At 90 percent, the highs of a sound straight behind are −3 dB at about
  690 Hz and about −21 dB at 8 kHz
- These two frequencies are for a sample rate of 48 kHz. At 44.1 kHz they
  are about 8.2 kHz at 35 percent and about 640 Hz at 90 percent
- Combined with occlusion (a sound behind a wall), the sound is muffled by
  both multiplied together. Neither cancels the other
- Where: `_buckets_for` and `_coeff_of` in `audiospace/engine.py`

### 4. Head wobble (a small side-to-side turning of the head)

Turns the listener automatically a little to the left and right. When the
head turns, sounds in front and sounds behind move in opposite directions, so
front and back can be told apart regardless of the listener's pinnae.

- "Head wobble" in the settings. At start: Standard (8 degrees, 0.45 Hz, a
  period of about 2.2 seconds)
- Subtle is 4 degrees at 0.6 Hz and Strong is 14 degrees at 0.35 Hz. Subtle
  and Standard follow a sine wave; Strong follows a triangle wave
- Where: `HeadWobble` and `WOBBLE_PRESETS` in `audiospace/motion.py`. The
  engine computes the directions with the wobbled facing every block

### User action: turning with the left and right arrows

The left and right arrow keys turn you 15 degrees on the spot. The sounds do
not move, so the way a sound moves when you turn tells you whether it is in
front or behind. Answers are taken as "the direction as seen from where you
face now".

### Tools for training the cues (not processing)

- Ctrl+Shift+F2 Compare 8 directions: numpad 1 to 9 (except 5) play a level
  sound from that direction. Not scored
- F7 Training: asks more often about the directions you got wrong
- F8 Choose a pinna: tries several pinnae to find one that suits you
- F11 Measure the head wobble effect: alternates questions with and without
  head wobble and compares them
- Ctrl+F2 Rotation test: answer which way a sound travels half a circle
  (counterclockwise or clockwise for a level circle, front to back or back to
  front overhead). Confusing front and back makes the direction sound
  reversed. With pinna E and 35 percent front/back emphasis, the brightness
  halfway through a circle starting from the left is −8.9 dB counterclockwise
  (passing behind) and +2.2 dB clockwise (passing in front)

## Up/down cues

### 1. Full-sphere measured HRTF (differences in tone up and down caused by the pinna)

Uses the 1513 directions of the Viking HRTF (elevations from 45 degrees down
to 90 degrees up). As for front and back, each source is convolved with the
HRTF of the nearest measured direction.

- The default HRTF (horizontal) and the synthetic HRIR have directions in the
  horizontal plane only. So the up/down tests of the Localization Tool work
  only when a measured Viking pinna is chosen as the HRTF. With anything else
  chosen, the tool refuses to start them
- A game using the library can use the full sphere of the default pinna E
  (1513 directions, the SOFA measurements unchanged) with
  `SpatialPlayer.open(full_sphere=True)`. It does not need sofar
- Down goes only to 45 degrees, because the measurements stop there
- This is the cue where individual pinnae differ most. "Choose a pinna for
  up and down" (Ctrl+F8) finds one that suits you. In the listening records
  made during development, pinna E (chosen for front and back) was not among
  the best for up and down

### 2. Reference sound (a level sound from the same azimuth first)

Before the question sound, a level sound from the same azimuth plays. You can
answer by comparing whether the second sound is above or below the first.

- Numpad * turns it on and off. On at start. Used only in the up/down tests
- 0.5 seconds between the reference and the question sound, and 1.5 seconds
  between pairs when repeating (if these were the other way round, you could
  not tell which sound is the reference)
- Where: `play_at` (the `with_reference` argument) in
  `demo/localization_app.py`

### 3. Head tilt (tilting the head towards each shoulder)

Tilts the listener's head towards each shoulder in turn. Sounds above and
below move left and right in opposite directions, and only level sounds in
front do not move. This movement is heard through the difference between the
two ears, so it does not depend on individual pinnae. It is the up/down
counterpart of head wobble.

- "Head tilt" in the settings. Off at start
- Subtle is 6 degrees at 0.4 Hz, Standard 12 degrees at 0.35 Hz and Strong 20
  degrees at 0.3 Hz (all follow a sine wave)
- The amplitudes are larger than for head wobble, because how far a sound 45
  degrees up moves left and right is roughly sin(amplitude) × cos(45 degrees),
  which is less than how far head wobble moves a sound in front
- Where: `ROLL_PRESETS` in `audiospace/motion.py`. The engine adds it to the
  listener's roll angle

### 4. Up/down emphasis (an artificial cue)

Lifts the highs of sounds that are higher up and cuts the highs of sounds
that are lower down. This also follows the tendency of hearing that high-pitched sounds seem to come
from above. It is not natural, but it is easy to learn.

- "Up/down emphasis, percent" in the settings. 0 (off) at start
- A feature of the library (`SpatialEngine.elevation_emphasis`,
  `SpatialPlayer.set_emphasis`). The Localization Tool passes the value of
  the setting as it is
- Changes the range above 3 kHz (an RBJ high shelf). The change is
  proportional to elevation: at 100 percent, +12 dB straight up, +6 dB at 45
  degrees up, 0 dB level and −6 dB at 45 degrees down
- Half of the change is offset by the overall volume. Straight up at 100
  percent, the highs get +6 dB and the lows −6 dB. The brightness changes, but
  the loudness hardly does
- The elevation is as seen from the face. Facing up with Page Up makes level
  sounds darker
- It acts at once on sounds that are playing, including the circling sound of
  the F2 preview. The floor reflection is darkened according to its own
  direction (down)
- Rounded to 1 dB steps, and sources on the same step are processed together
- Where: `_emphasis_steps`, `_emphasis_sos` and `_apply_elevation_emphasis`
  in `audiospace/engine.py`
- History: until 2026-10-16, the Localization Tool baked it into the sound
  when making it (adding or subtracting a high-passed part of the original).
  That form cancelled itself just below 3 kHz and missed its target: −7.8 dB
  in the lows and +5.7 dB in the highs straight up

### 5. Floor reflection (Localization Tool)

Adds the sound that bounces off the floor, a little later than the direct
sound. The higher up the sound is, the longer the gap between the direct
sound and the reflection.

- "Floor reflection" in the settings. Off at start
- The floor is 3 m below the ears (deep enough that a sound 4 m away at 45
  degrees down is not below the floor). The reflection gets a gain of 0.6
  (what the floor absorbs; distance attenuation applies separately)
- The delays for a sound 4 m away: 17.5 milliseconds straight up, 15.4
  milliseconds at 45 degrees up, 9.4 milliseconds level and 0.7 milliseconds
  at 45 degrees down
- The reflection really arrives from below 45 degrees down (56 degrees down
  for a level sound 4 m away, straight down for a sound straight up). Its
  direction is moved up to 45 degrees down, the edge of the measured range,
  keeping its azimuth. Played from straight down, all azimuths at 45 degrees
  down would be equally near as the nearest measured directions, and the
  sound could lean to one side. The time gap keeps its true value
- The reflection is not sent to the reverb (the reverb would be doubled). The
  reference sound gets a reflection too
- The engine does the delaying (`play(..., delay_s=)`). The reference sound,
  the question sound and the reflections are played inside `together()`, so
  they all count from the same moment
- **Changed on 2026-11-18:** before that, the tool played a copy with silence
  added in front. So when the delay was shorter than about 11 milliseconds
  (level and 45 degrees down), the start of the reflection was partly faded
  in. Also, the sounds were started separately, so now and then only the
  reflection came about 11 milliseconds late. Now the reflection starts
  exactly as the data starts. On the same day, the fade-in of sounds played
  without a delay was removed too (see "Common to both" below), so the direct
  sound and the reflection now start with the same shape
- Where: `floor_image` and `_play_one` in `demo/localization_app.py`

### 6. Directional reflections of a space (library)

When you choose a room or a street in "Space" in the settings, sound bouncing
off the floor, walls and ceiling arrives from each surface's direction,
coloured by its material. The floor and ceiling reflections also serve as
up/down cues.

- None at start. While a space is chosen, it takes the place of the "Reverb"
  setting
- A space includes the floor or ground reflection, so do not combine it with
  the floor reflection of 5 (the floor reflection would be doubled)
- Where: `EarlyReflections` in `audiospace/early.py`, `Space` in
  `audiospace/acoustics.py`

### User action: turning the face up and down with Page Up and Page Down

Turns the face 15 degrees up or down at a time (up to 90 degrees either
way). The sounds do not move, so facing up brings sounds above towards the
front. In the up/down tests, answer with the height of the sound as seen from
your body, whichever way your face points. If you listen to a low sound with
your face turned far up, it goes beyond the measured range (down to 45
degrees) and will not sound right.

### Tools for training the cues (not processing)

- Shift+F2 Compare heights: numpad / 8 5 2 play a sound straight up, up,
  level and down in front of you. Not scored
- Ctrl+F3 Up/down test from the front: the azimuth is fixed at the front and
  only the height changes
- Ctrl+F8 Choose a pinna for up and down: the up/down version of F8. It tries
  pinnae one after another with the up/down test from the front

## Common to both

- Distance attenuation: full volume up to the reference distance, then
  falling in inverse proportion to distance (inverse_clamped, as in OpenAL).
  Question sounds play 4 m away
- Reverb send: 0.3 for question sounds, 0 for the floor reflection
- Repeat: the question sound repeats until you answer with the numpad
  (numpad 0 turns it on and off; on at start). This is not processing, but if
  speech covers the sound, you can just wait to hear it again
- Onset: a sound plays exactly as its data, from the first sample (library).
  **Changed on 2026-11-18:** before that, sounds played without a delay (the
  direct sound, the reference sound and short-delay reflections) faded in
  from gain 0 over their first 11 milliseconds or so. So the noise bursts and
  the beep had a weakened attack, and the click (a single first sample) was
  silent. **Listening records from before that date were made with a
  different onset**

## A problem fixed: sounds straight up got front/back processing from their nominal azimuth

(Found on 2026-10-16 while this list was being written, and fixed the same
day.)

Front/back cues 2 and 3 (quieter and more muffled sounds behind) used to look
**only at the azimuth**, not at the elevation. This caused the following:

- A sound straight up is the same point whatever azimuth it is given with,
  but the azimuth remained in the computation. At the starting 35 percent, a
  sound straight up given with azimuth 0 stayed at full volume, while one
  given with azimuth 180 dropped to 0.65 times and was muffled
- The up/down test of Shift+F3 (which mixes azimuths) treats straight-up
  questions as "the same sound whatever the azimuth", but their volume and
  tone actually changed with the azimuth. This did not happen with Ctrl+F3
  (fixed in front), where the azimuth is always 0
- Sounds behind at 45 degrees up were as quiet and muffled as sounds straight
  behind at ear level

The fix: the strength of the front/back processing is multiplied by
cos(elevation) (`elevation_weight` in `audiospace/geometry.py`). With this,
it has no effect straight up and straight down, is about 0.71 times at 45
degrees up and down, and is unchanged at the horizontal.

On the same day, to work with the up/down emphasis, the weight was changed
so that the lower side keeps its full strength down to 45 degrees down (see
front/back cue 2).

A test checks that a sound straight up played with azimuth 0 and with
azimuth 180 gives exactly the same output (before the fix, the largest
difference was 0.037).
