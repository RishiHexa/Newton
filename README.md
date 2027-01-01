# Welspun

Tells you the finished size (width, length, height) of a sheet folded around a board, before anyone folds it.

**Start:** double-click `Fold Planner.bat`, or run `python foldbbox/fold_planner.py`.
It needs Python with `warp`, `newton`, `imgui-bundle` and `Pillow`, and an NVIDIA GPU is recommended.
The first start on a computer compiles the fold engine, which can take up to a minute. Start it once before a demo.

## Using it

The app opens on *Best case*: a 224 x 400 mm board at the front left corner, which folds level everywhere.
The four buttons at the top left load a ready-made run:

- **Best case:** as above.
- **Centred:** a longer board, 224 x 488 mm, in the middle of the cloth. Also level everywhere.
- **Real run:** the hand fold in the reference video, in its order. Its sizes are estimates from the footage.
  Measured in the video: about 240 x 275 x 45 mm. Layer looseness is set so the tallest point matches that height.
- **Estimate run:** the same sheet with a 245 x 370 mm board, rolled up fully. Level everywhere.

*Reset* returns to the run you opened or saved last. A board position is kept as the distance from the cloth's left and front edges, or centred.

1. **Sheet:** pick a standard size or type width, length and cloth thickness.
2. **Board:** type its size and its distance from the left and front edges. Or select *Place the board* in the
   sequence and drag the board on the top view.
3. **Fold sequence:** *Add a fold*, then click a step to change it. Drag steps to reorder them, or use Up and Down.
   *Templates* holds ready-made sequences.
4. The finished size, next to the step buttons on the last step, updates after every change.

*Units* at the top right shows and takes every length in mm, cm or inches. It changes only what is shown: plans are
saved and folded in mm, whatever the unit. The app starts in mm; `--unit in` or `--unit cm` starts it in another one.

### Define your own run

1. Press *New run*. It keeps the sheet and board sizes and starts with a flat sheet, seen from above.
2. Drag across the cloth to draw the fold line. The shaded side moves, the thin outline shows where it lands.
   Click the other side to move that one, drag the line to shift it, or type its distance and angle.
3. Press *Fold* (or Enter). The picture shows the folded packet, ready for the next line. *Undo* takes a fold back.
4. *Place the board* puts the board on at that point. Drag it into place, then choose *Draw fold* to go on.
   Folds from *Add a fold* can be mixed in.
5. Type a name in the top bar and press *Save run*. The run then has its own button under *My runs*.
   The files are in `plans/my-runs/`; delete a file to remove the run.

*Draw folds* above the 3D view does the same for any plan. The new fold comes after the step on screen.
Lines within 3 degrees of level or upright become straight and catch the middle of the cloth and the board's edges.
Hold Shift for 15 degree steps. For a small angle, type it. Lines stay where they were drawn: if you change the sheet
or an earlier fold afterwards, check the later lines.

To walk through the folding, press *From start* under the 3D view, then *Next* (or the arrow keys). Every single fold
is described, and the part that moves next is shaded magenta on the packet. The cards below jump to any fold.

**Make a clean fold** finds the nearest board size (within 20%) that leaves no part-layers, so the packet is flat. It
changes the board size and moves the board to the front left corner of the cloth. Undo brings the old board back.

| Fold | What it does |
|---|---|
| Fold in half | One side over the other. The two ends finish level. |
| Fold a flap | A set depth, or a share of the current size. Drag its line on the top view. |
| Fold over the board | Folds what sticks out past one board edge, with an optional gap. |
| Roll the board | Turns the board over with the cloth around it. |
| Wrap to board size | Repeats until nothing sticks out, by folding flaps over or by rolling the board. |
| Fold along a line | Any angle. Draw it with *Draw folds* or on the top view. |

Folds placed before *Place the board* are pre-folds. If a step cannot be done, the plan stops there and says why.
Untick *Board can be folded* for a rigid board: folds that would bend it are then refused.

Left-drag turns the 3D view, right-drag moves it, the wheel zooms. Blue is the board, orange the bounding box,
magenta the fold line.

**Export result** writes `exports/<plan>-<time>/`: `result.json`, `steps.csv`, `plan.json` and `view.png`.
Sizes are in mm; in cm or inches, `steps.csv` has them in that unit as well, in extra columns.

### Colours and names

*Colour items* above the 3D view (*Colour layers* for a fitted sheet) gives every cloth its colour, with its name at
the top of the picture. A kind of cloth has the same colour in every run, alone or in a set: flat sheet green,
pillowcases yellow, fitted sheet red, stiffener blue. Several of one kind are shades of that colour. A name that ends
in "hidden" belongs to something that cannot be seen from this side: turn the packet or press *See through*. Colours
stay on when you open another run. They are not part of a plan and change no size.

### Fitted sheets

Under *Sheet*, choose *Fitted* and give the mattress width, length and wall height. *152TC fitted sheet* under
*My runs* is the sequence of `reference_video/152TC.mp4` from 1:18, except that the strip is folded in even thirds (steps 4 and 5).
In the video the front end stops short, which leaves a ledge in the packet.

- The sheet starts halved across its length, one end tucked into the other, crease on the right, elastic pulled in.
  That shape is simulated once as soft cloth. The 152 x 203 x 35 cm one is stored; another size takes about 5 s.
- *Fold in half*, *Fold a flap* and drawn lines at any angle work as on a flat sheet. The folds are exact and stiff,
  and carry the gathers with them. There is no board for a fitted sheet yet.
- *Colour layers* shows the outer panel, inner panel, inner walls and outer walls in shades of red, each with its name.
- *Turn into cloth* loosens the step on screen and lets it settle, in about 7 s. All layers are carried by one shared
  movement, so they do not pass through each other, also where they stand on edge in a fold. About 0.7 % of the mesh
  edges still cross another layer, at the gathered rim of the starting sheet; in the finished block it is about 2 %.
- Width and length follow from the fold lines. The height does not predict anything: it is layers x thickness x
  *Layer looseness*, and more where few layers lie over each other. Looseness 1.8 is set to look like the video.
  The height shown is lower than that pile, see *What the number depends on*.

### Pillowcases

Under *Sheet*, choose *Pillowcases* and give the size and how many are folded together. Each one is a bag of two
layers, sewn on three sides and open at the back. They fold like a fitted sheet, without a board. *152TC pillowcases*
is the sequence of the video from 1:46: two cases, 125 mm in from the right and the left, a third from the front, then
the back over it. The depths are read from the footage, good to about 15 mm.

### Sets

Under *Sheet*, choose *Set* to place saved runs on each other and fold them together. *152TC set* is the last part of
the video, from 2:02: the pillowcases and then the fitted sheet on the front end of the flat sheet's strip, and the
back end over them.

- *Place a run* puts the finished packet of one of *My runs* on the pile. Choose where on the first run it goes.
- The first run lies at the bottom. A fold goes around the pile, so the strip closes over the others like a book cover.
  The fold line may only cross one of the runs.
- A set keeps the names of the run files, not copies. Save a change to a run, open the set again, and it follows.
- *Colour items* shows the flat sheet green, pillowcases yellow, the fitted sheet red and stiffeners blue, each with its
  name. *Turn into cloth* takes 15 to 30 s for a full set.
- The height is the sum of the runs as folded, so it is loose. The settled height is lower.
- *Press the pile* takes the air out by hand before the set is closed. Looseness 1 means the layers lie on each other.
- *Close an end tight* folds an end of the first run up the side of the pile and over it, without a loop of air. *Fold a
  flap* and *Fold in half* still go around in a wide curve. *152TC set* is closed tight,
  with the pillowcases and fitted sheet 25 mm from the front end, so the strip's two ends finish level.
- *Open the end again* undoes the last fold of the first run, right after it is placed. *Distance* places a run a set
  number of mm from the front end.
- *300TC set* follows `reference_video/300TC.mp4` from 2:39: one end of the flat sheet is opened, the pillowcases and
  the fitted sheet go on it, that end goes over them, and the end that stayed folded covers all of it. Nothing is
  pressed. Fold depths, cloth thickness (0.35 mm) and stiffener (190 x 640 mm) are estimates. The fabric bag, side
  stiffeners and paper band are left out.
- *500TC King set* is a 110 x 104 in flat sheet, a 76 x 80 x 17 in fitted sheet and four 20 x 40 in pillowcases, folded in
  the order of `reference_video/500TC.mp4` and closed like the 300TC set. The stiffener (250 x 820 mm) is chosen so that the
  strip's last end finishes level. Cloth thickness (0.35 mm) and looseness are those of the 300TC runs, not measured. The
  bag, side stiffeners and paper band are left out. The size sheet gives 35.5" x 25.5" after folding, read here as cm.
- *See through* shows the stiffener solid. *Natural drape* under *Cloth and accuracy* makes *Turn into cloth* sink the
  layers to the cloth's own thickness and softens cloth without a stiffener. It is on for the 300TC runs only.
- *Put on the sleeve* is the last step: a paper band around the width. Type its inside height, the width of the band and
  the paper thickness. A pack that is higher is pressed down to it; the finished size includes the paper.
  - The height is then the one you typed, not a prediction. The app adds what it takes: only air, or a pressure in kPa
    that squeezes the layers, from the cloth thickness and *Fabric softness*. A sleeve that is too low is refused.
  - The whole pack goes down evenly, because the stiffener spreads the pressure. Without one, the ends beside the band
    stand higher in reality. The sleeve fits the width of the pack; it does not make it narrower.
  - It starts at 80 mm, an estimate from the 152TC video, good to about 75 to 90 mm. Measure a real sleeve.
    *152TC set* itself is shown without a sleeve.

## What the number depends on

- The height shown is the average of two: the tallest point of the folded packet with its air and wrinkles (the orange
  box), and the thickest place without them (layers x cloth thickness, plus boards). Both are in the exports: `height` is
  the tallest point, `height without air` and `height shown` are the others. With looseness 1 and no gathers they are
  equal. A sleeve that holds the pack down sets the height itself. *Turn into cloth* shows its own tallest point.
- Height is mostly *number of layers x cloth thickness*. The 0.35 mm default is an estimate from the reference
  video, not a measurement. Measure a pressed stack of the real cloth and divide by the number of layers.
- The packet is pressed after each fold, so no air stays between layers. Turn this off under *Cloth and accuracy*
  to see the loose packet. Plans with an angled fold are not pressed yet, so their height can read a little high.
- Sizes are rounded to the precision grid (5 mm for a bed sheet, finer for small sheets). The app says so when it
  rounds. Choose a finer one under *Cloth and accuracy*.
- *Turn into cloth* (above the 3D view) loosens the fold on screen and lets it settle as soft cloth, live. *Again*
  repeats it, *Exact fold* goes back. Only the real folds keep their bend, so the cloth spans hollows.
  It shows how the packet looks and is not measured against real cloth: the creases are random and
  add 1 to 2.5 mm of height, so take the size from *Exact fold*.
- `foldbbox/fold_plan.py plan.json --compare DIR` (command line) folds a plan three ways: exact, cloth-like, and with
  Newton cloth physics.
- *Cloth and accuracy* has four sliders for the live cloth. None of them changes the finished size (softness decides
  whether a sleeve can close), which is for the thickness you typed in, under a light hand (1 kPa).
  - *Elasticity*: how far the cloth gives when pulled tight while folding. Let go, free ends shrink back towards the
    last fold; cloth held between two folds stays stretched and thinner. Elastic cloth also hangs down sooner.
  - *Packing pressure*: thins every layer under the load on it. Let go and most of the thickness springs back, not all.
  - *Fabric softness*: how much of the thickness pressure can squeeze.
  - *Wrinkle height*: looks only, the wrinkles are random.

  The share that springs back (70 %), the cloth weight (150 g/m2), the thinning of stretched cloth and the example
  values next to the sliders are typical figures, not measured ones.
- Folds are drawn as nested half ellipses between the layers they join, so layers do not cut through each other.
- Where the fold leaves a hollow, for example between two end flaps, the layers above are drawn spanning it. Only
  heights inside the packet change, not its size.

## Files

| File | |
|---|---|
| `foldbbox/fold_planner.py` | the app (Newton ViewerGL and ImGui) |
| `foldbbox/fold_plan.py` | plan format, runner and command line: `python foldbbox/fold_plan.py plans/reference-video.json` |
| `foldbbox/fitted_fold.py` | folds the fitted sheet and pillowcases on their own mesh, and the live cloth of these and of sets |
| `foldbbox/set_fold.py` | places finished runs on each other, folds them together and puts the sleeve on |
| `foldbbox/fitted_cloth.py` | cuts, sews and settles the fitted sheet; `fitted_152x203x35.npz` is the stored result |
| `foldbbox/bends.py` | draws folds so that layers never cross |
| `foldbbox/cloth_sim.py` | the live cloth behind *Turn into cloth* (Warp) |
| `foldbbox/fold_warp.py`, `fold_line.py`, `cloth_settle.py` | fold engines |
| `foldbbox/view_fold.py` | the earlier engineering viewer |
| `foldbbox/test_*.py` | tests; run each file with Python |
