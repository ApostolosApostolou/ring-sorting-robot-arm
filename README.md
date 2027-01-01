# Sorting rings with a robot arm and a camera

A small robot arm looks at a ring, decides whether it is good or bad, and pushes it to the correct side. This README is a short tutorial on how that works, from the geometry of the arm to the finished loop.

![The arm sorts a good ring to one side and a cracked ring to the other](docs/images/demo.gif)

**[Watch the full demo on YouTube](https://youtube.com/shorts/SeyzgDSQpek)**

## The task

Imagine a factory where rings arrive on a conveyor belt and someone has to remove the faulty ones. Here the robot does it. Every ring gets one of three verdicts:

| Verdict | Meaning | Goes to |
|---|---|---|
| `good` | correct outer diameter, no crack | good side |
| `wrong_size` | outer diameter outside 40 ± 2 mm | bad side |
| `cracked` | there is a gap across the ring | bad side |

**Hardware:** a 4-joint arm with Dynamixel AX-12A servos, a stylus (a thin rod) as its tool, a USB camera mounted next to the stylus, and a few dark rings on a light surface.

The arm has no gripper. It puts the stylus into the hole of the ring and drags it.

## The loop

Calibration is done once. After that, the robot repeats the same loop for every ring: look, inspect, locate, drag, and return for the next one.

![System overview: calibration is done once, then the sorting loop runs for every ring](docs/images/system_overview.png)

[`main_mission.py`](src/main_mission.py) runs the loop. To make it work, we need to answer five questions.

## Step 1: Where is the tip of the arm?

The first joint turns the whole arm left and right. The other three move it in a vertical plane, so most of the geometry can be drawn in 2D:

<img src="docs/images/arm_geometry.png" width="560" alt="Side view of the arm with link lengths in mm and joint angles">

**Forward kinematics** goes from joint angles to tip position. Add up the links one by one to get the horizontal reach $`r`$ and the height $`z`$:

```math
\begin{aligned}
r &= a_2\cos q_2 + a_3\cos(q_2+q_3) + a_4\cos(q_2+q_3+q_4) \\
z &= d_1 + a_2\sin q_2 + a_3\sin(q_2+q_3) + a_4\sin(q_2+q_3+q_4)
\end{aligned}
```

The base angle then gives $`x = r\cos q_1`$ and $`y = r\sin q_1`$.

**Inverse kinematics** goes the other way: we know where the tip should be and need the angles. It can be solved directly:

1. Turn the base towards the target: $`q_1 = \text{atan2}(y, x)`$.
2. Choose the stylus angle $`\psi`$ (here −90°, straight down) and step back along the stylus to find the wrist: $`r_w = r - a_4\cos\psi`$ and $`h_w = z - d_1 - a_4\sin\psi`$.
3. The two long links and the line to the wrist form a triangle, so the law of cosines gives the elbow:

```math
\cos q_3 = \frac{r_w^2 + h_w^2 - a_2^2 - a_3^2}{2\,a_2 a_3}
```

4. $`q_2`$ follows from the same triangle, and $`q_4 = \psi - q_2 - q_3`$ keeps the stylus vertical.

If $`\cos q_3`$ falls outside −1 to 1, the point is out of reach. There are usually two solutions, and we always take the one with the elbow up, away from the table.

Code: [`kinematics.py`](src/kinematics.py)

## Step 2: What does the camera really see?

A camera gives pixels, but the robot needs millimetres. Calibration provides the link between them:

- **The lens.** Photograph a printed checkerboard from many angles. Since the real size of the squares is known, OpenCV can work out the focal length, the image centre and the lens distortion. We used 29 photos and got an average error of 0.63 pixels.
- **The camera position.** Measure where the camera sits relative to the stylus tip. It moves with the arm, so forward kinematics then tells us where it is at any moment.
- **The table height.** Hold the stylus above the table at a known pose and measure the gap.

Measure these on the real robot. Our base turned out to be 69 mm high instead of the nominal 50 mm, more than enough to make the stylus miss.

Code: [`calib_intrinsics.py`](src/calib_intrinsics.py), [`camera_check.py`](src/camera_check.py)

## Step 3: Is the ring good or bad?

No machine learning is needed here. The rings are dark and the table is light, so classic image processing is enough:

![From camera image to threshold mask to measured rings](docs/images/detection_steps.png)

1. **Separate** the rings from the table with a brightness threshold, picked automatically with Otsu's method.
2. **Keep only ring shapes:** large enough, round, with a hole, and fully inside the image.
3. **Fit circles** to the outer and inner edges. A fit uses hundreds of edge points, so a reflection that hides part of the edge does little harm.
4. **Measure** the outer diameter in millimetres (using step 4) and compare it with 40 ± 2 mm.
5. **Look for cracks.** Walk around the ring and compare the brightness at each angle with the brightness 10° to either side. A crack is a narrow line that stands out from both neighbours.

A crack can look *bright*, when the table shows through, or *dark*, when it is in shadow. The rings are almost black already, so a shadow is only slightly darker in absolute terms. That is why dark cracks are judged by the relative drop:

```python
score_b = bright - np.maximum(np.roll(bright, s), np.roll(bright, -s))  # brighter than both sides
side    = np.minimum(np.roll(dark, s), np.roll(dark, -s))
score_d = (side - dark) / np.maximum(side, 1)                           # fraction darker than both sides
```

Code: [`detect_rings.py`](src/detect_rings.py)

## Step 4: Where is the ring, in millimetres?

One pixel does not define a point in space. It defines a *ray* that starts at the camera. But we know the ring lies on the table, so its position is where the ray meets the plane of the ring tops:

<img src="docs/images/camera_ray.png" width="560" alt="A ray from the camera through a pixel meets the ring-top plane at the ring">

With the camera at $`o_c`$ and the ray direction $`d`$, both in robot coordinates:

```math
p = o_c + t\,d, \qquad t = \frac{z_{table} + h_{ring} - o_{c,z}}{d_z}
```

So one camera and one image are enough to get a 3D position, as long as the object lies on a known surface. We use the *measured* joint angles to compute the camera position, not the commanded ones, because the servos never stop exactly where they are told to.

Code: [`vision.py`](src/vision.py)

## Step 5: How do we move the ring?

The stylus follows four points: above the ring, down into the hole, across to the drop point, and up again.

**Move in a straight line.** If every joint simply turns to its final angle, the tip travels along a curve and could leave the hole or hit the table. Instead, we divide the line into many small steps and solve the inverse kinematics for each one. The servos get a new target 20 times per second.

**Start and stop gently.** The position along the line follows a smooth curve, with $`\tau`$ going from 0 to 1 during the move:

```math
s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5
```

Speed and acceleration are zero at both ends, so the arm does not jerk.

**Check first, then move.** The whole path is checked for reach and joint limits before the stylus goes down. If any part fails, the ring is skipped, so the arm never gets stuck halfway because of an unreachable point.

Code: [`MyRobot.py`](src/MyRobot.py) (motion), [`dxl.py`](src/dxl.py) (servo communication)

## Try it yourself

You need a similar arm with four AX-12A servos and a USB camera. Install the code first:

```bash
git clone https://github.com/ApostolosApostolou/ring-sorting-robot-arm.git
cd ring-sorting-robot-arm
pip install -r requirements.txt
cd src
```

Then go through the scripts in this order. Keep the area around the arm clear: **most scripts first move it to its home pose, straight up**, and the servos stay powered when a script ends.

1. Enter your own values in [`robot_params.py`](src/robot_params.py): link lengths, joint offsets, serial port, camera number, and the camera's position relative to the stylus tip (`T45`). If the camera position is wrong, the arm will miss the rings.
2. `python demo_points.py` moves the arm to a few points. Check that they are where you expect.
3. `python calib_intrinsics.py` calibrates the lens with a printed checkerboard. It expects 8 × 6 inner corners and 30 mm squares. For another board, change `BOARD` and `SQUARE_MM` at the top of the file.
4. `python camera_check.py` helps you measure the table height (press T), which also goes in `robot_params.py`. Then click a point in the image and press G: the stylus should stop right above it, which tests everything so far.
5. `python detect_rings.py` shows live detection without sorting.
6. `python main_mission.py` runs the full loop.

`capture_rings.py` is optional. It saves photos of your own rings, which is useful for tuning the detection. Two of our photos are in [`src/data/rings`](src/data/rings), so you can check the detection before connecting the arm: `python detect_rings.py data/rings/20261110_141005_000.png`.

> **Note:** this was only tested on Linux. It should also work on Windows and macOS, but the serial port has a different name there (for example `COM3` on Windows). Also check that the camera's autofocus is really off, because the calibration only holds for a fixed focus.

## Limitations and ideas

- It needs dark rings on a light, flat table. Other colours need a different way to separate them from the background.
- The crack check was tuned on a handful of rings. More photos in different lighting would make it more reliable.
- While dragging, the arm trusts its servos and geometry, and nothing corrects the tip position. The camera could confirm afterwards that the ring arrived.
- Rings are handled one at a time and must be lying still. Following a moving belt would be a good next step.

## About

This was a team project for a university robotics course.
