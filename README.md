<h1 align="center">A Christmas Sleigh Ride in Newton</h1>

<p align="center">
  <a href="docs/images/christmas_sleigh/ride.mp4?raw=true">
    <img src="docs/images/christmas_sleigh/village.jpg" width="100%" alt="Four antlered Go2 robots pull G1 and a sleigh full of presents past a snowman and a row of Christmas trees.">
  </a>
</p>

<p align="center">
  <a href="docs/images/christmas_sleigh/ride.mp4?raw=true"><strong>Download the film</strong></a> (0:56 · 1080p · 50 fps · 67 MB)
  &nbsp; · &nbsp; <a href="#run-the-example">Run the example</a>
  &nbsp; · &nbsp; <a href="newton/examples/multiphysics/example_christmas_sleigh.py">View source</a>
</p>

Four Unitree Go2s in antlers pull a sleigh through a snowy village. A Unitree G1 holds the reins with one hand and waves with the other. After the last bend, look back for two long tracks in the snow between the paw prints.

[Newton](https://github.com/newton-physics/newton) simulates the ride with [`SolverStyle3D`](docs/solvers/style3d.rst). The film opens with an offline render set to *Jingle Bells* and cuts to Newton Viewer for a snowball fight.

*P.S. Don’t stop at “Merry Christmas.” 😉*

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/christmas_sleigh/gallop.jpg">
    <img width="32%" src="docs/images/christmas_sleigh/gallop.webp" alt="Two Go2s galloping in staggered strides, with antlers and red noses.">
  </picture>
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/examples/example_christmas_sleigh.jpg">
    <img width="32%" src="docs/images/christmas_sleigh/wave.webp" alt="G1 waving from the sleigh in a red coat, Santa hat and green scarf.">
  </picture>
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/christmas_sleigh/bells.jpg">
    <img width="32%" src="docs/images/christmas_sleigh/bells.webp" alt="A snowball breaks apart on impact and sends the bells swinging.">
  </picture>
  <br>
  <em>Captured in Newton Viewer</em>
</p>

## Run the example

Install [Git LFS](https://git-lfs.com/) and [uv](https://docs.astral.sh/uv/). The example includes both trained policies, so you can start the ride right away.

```bash
git lfs install
git clone --branch merry_christmas --single-branch https://github.com/SynReal/newton.git
cd newton
uv run --extra examples -m newton.examples christmas_sleigh
```

On an existing checkout of this branch, run `git lfs pull` for the [holiday assets](newton/examples/santa_assets). If you already have the example dependencies installed, run `python -m newton.examples christmas_sleigh`.

Newton downloads the robot models on first use. To use local models, append `--asset-root /path/to/newton-assets`. That directory should contain `unitree_go2` and `unitree_g1`.

*Tested on Windows with Python 3.12 and an NVIDIA GeForce RTX 4090.*

## Try it in the viewer

Five seconds into the ride, the tracking camera switches to G1’s point of view. Watch for the glance toward the cottages on the left before the camera turns back to the team.

| Control | Action |
| --- | --- |
| <kbd>C</kbd> | Switch between the tracking camera and a free camera. |
| <kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd> | Move the free camera. Drag with the left mouse button to look around. |
| <kbd>B</kbd> | Throw a snowball toward the cursor. |
| <kbd>P</kbd> | Replay the ride from the hilltop. |

**Can you hit just one bell?** Once the team stops, move the free camera behind the sleigh. Aim at one of the four bells and press **B**. Each bell swings on its own joint.

## How the ride works

[`SolverStyle3D`](newton/_src/solvers/style3d/solver_style3d.py) advances the robots, sleigh, presents and cloth together. Each [simulation frame](newton/examples/multiphysics/christmas/scene.py) takes four 5 ms substeps.

- The Go2s share a [gait policy](newton/examples/multiphysics/christmas/drive.py). They stagger their strides and respond to the tension in their own towlines. Once the sleigh stops on level ground, each dog taps a paw in its own rhythm.
- A [second policy](newton/examples/multiphysics/christmas/rider.py) balances G1 in the seat. The [coat, belt, hat and scarf](newton/examples/multiphysics/christmas/outfit.py) start as USD garment panels. Ten presents can shift freely inside the [cloth sack](newton/examples/multiphysics/christmas/costume.py).
- Each [snowball](newton/examples/multiphysics/christmas/snowballs.py) consists of eight irregular rigid pieces. They launch at the same velocity and scatter on impact. The example reuses six balls in order. Set `--snowballs 3` and the fourth throw reuses the first ball.

<details>
<summary>Train the two policies and run with your own checkpoints</summary>

The [training script](newton/examples/multiphysics/christmas/train.py) evaluates variations of each controller in parallel Newton simulations. Run these commands from the repository root.

```bash
uv run --extra examples -m newton.examples.multiphysics.christmas.train team --worlds 24 --generations 18 --seed 1224 --output team.npz
uv run --extra examples -m newton.examples.multiphysics.christmas.train rider --worlds 14 --generations 24 --seed 609 --output rider.npz
uv run --extra examples -m newton.examples christmas_sleigh --team-policy team.npz --rider-policy rider.npz
```

</details>

---

[Newton](https://github.com/newton-physics/newton) · [Code license](LICENSE.md) · [Documentation license](newton/licenses/CC-BY-4.0.txt) · [Third-party notices](newton/licenses)
