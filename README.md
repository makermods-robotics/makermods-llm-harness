# makermods-llm-harness

Let a coding agent drive a MakerMods arm (Metal or Maker), on real hardware or in a simulator.

This is **agent as policy**, not code as policy. The agent does not write one program up front and hope it works.
It looks through the cameras, moves, reads what happened and decides again, the whole way through the task. The
harness makes that loop safe (every motion is checked against the table, keep-out zones and joint limits) and fast
(the arm keeps moving while the model thinks).

## Speed

"Pick up the plastic cup and place it in the wooden tray", on a real Metal arm, driven by a coding agent
(Codex, GPT-6.2 Astra) from the camera images. Before on the left, now on the right, played at 8× speed:

![The cup task before and now, side by side](docs/assets/cup_task.gif)

| | Before | Now | |
|---|---|---|---|
| Total | 279 s | 87 s | **3.2× faster** |
| Arm moving | 101 s | 23 s | 4.3× |
| Arm waiting for the model | 178 s | 64 s | 2.8× |
| Requests from the model | 28 | 10 | |

![Pick up the cup and place it in the tray: 279 s before, 87 s now](docs/assets/speedup.svg)

One run each. The cup ended in the tray both times.

What changed:

- **Programs, not single actions.** The agent runs Python in a kernel that stays alive (`llm-harness py`), so one
  step does many moves.
- **Pipelining.** `kernel.queue(fn)` returns at once. The arm runs the action while the agent writes the next one.
- **Check a whole plan in one call.** `r.reachable([...])` replaces trial and rejection.
- **Move until contact.** `until="contact"` replaces stepping down a centimetre at a time.
- **Speed limits you set per robot.** The run above used 80 deg/s (30 near the table) in place of 20 (5).
- **A home pose that looks at the table.** `home:` in the robot file sets where `home` goes. The run above used
  30 cm up with the wrist camera pointing 60 degrees down, so the first picture already shows the scene.

These ideas come from [making-rua-fast](https://github.com/fast-rua/making-rua-fast) (Apache-2.0), the code behind
"Getting Robot-Use Agents to Run in Real Time". This harness is a separate implementation of them for the MakerMods
arms.

## Install

Python 3.10 or newer. The arm SDKs ([metal-arm](https://github.com/makermods-robotics/metal-arm-sdk),
[maker-arm](https://github.com/makermods-robotics/maker-arm-sdk)) are installed with it.

```bash
pip install "makermods-llm-harness[mujoco,mcp,agent] @ git+https://github.com/makermods-robotics/makermods-llm-harness"
```

## Try it in the simulator

```bash
llm-harness sim                  # terminal 1: a simulated Metal arm (--arm maker, --mujoco)
```

```bash
llm-harness py <<'PY'            # terminal 2
print(r.look())                  # one image of every camera
def reach(r):
    r.home()
    r.move([0.31, 0.03, 0.54], pitch=-5)
kernel.queue(reach)
PY
llm-harness py --wait 30         # the action's report: how it ended, the arm, a camera image
llm-harness op quit
```

One action at a time works too: `llm-harness op home`, `llm-harness op nudge 0 0 -0.05`, `llm-harness op stop`.

## Browser controls

Run `llm-harness ui --sim` and open the private link it prints. The simulator starts above a red cube.
Click **Open** and **Point down**, then click **−25** on the Z row six times to reach Z 35 mm.
Click **Close**, lift twice with **+25** on Z, move left with **+50** on Y, then open to drop the cube.
Those heights apply only to this demo.

For a calibrated single-arm session, run `llm-harness ui` on the same machine as `llm-harness serve`.
The panel shows both cameras, the tool pose, table clearance and measured jaw opening. The camera names
default to `top` and `<arm>_wrist` (or `wrist`). Use `--top` and `--wrist` for other names.

**Check cameras** shows the configured sources. The robot profile, arm key and camera names are
independent labels. Verify the physical mounts with motors off. The panel shows raw frames. Set
the top view's base directions and the wrist view's tool directions only if known. Click between
the wrist image's jaw tips to mark their midpoint. A fisheye view changes with depth, so this is
a visual aid. Guides reset on reload. The simulator supplies its own axes and grid spacing.

Each signed button sends its displayed number of millimetres or degrees. Use **Preview** to check
Point down or a signed offset (up to 150 mm or 180°) without moving. Review the target, time and
nearest joint limit before clicking **Move**. A rejected target can offer a smaller checked step.
The harness plans again from live state before moving. **Auto** uses the allowed joint speeds.
The 5 and 10°/s options can further limit jogs and rotations. The near-table speed limit still applies.

For unobstructed travel, **Queue in clear space** accepts up to two extra X, Y or Z+ presses during
one jog. The predicted XYZ is approximate. Each step needs new images, arm feedback and a checked
path above the queue clearance threshold. The harness cannot see the bottle or tray in its table
model. Use single steps near objects. Lost feedback pauses pending moves for manual resumption.
**Clear pending** discards future presses and lets the current jog finish. **Stop** also interrupts
the active move. Closing the tab discards unsent presses. If the panel detects the move's HTTP connection
closing, it requests cancellation of that move. Use **Stop** and verify the hold before leaving the panel.

For a Jetson, run both commands from this checkout on the Jetson in separate terminals. This example
uses the single-arm `bench` profile configured below.

```bash
llm-harness serve --robot bench
llm-harness ui --top top --wrist left_wrist
```

From the computer running the browser, forward the port with `ssh -N -L 8765:127.0.0.1:8765 user@jetson`
using the Jetson's SSH login. Use the same port at both ends. Open the loopback link printed by the panel, including
the private key after `#`. Anyone with the link and access to that port can control the arm.

For faster previews, install `python -m pip install -e ".[webrtc]"` in the environment running
`llm-harness ui`. Both cameras then use encrypted WebRTC over UDP when the browser can reach the
panel host directly. No external relay is configured. The camera labels show the transport and the
number of distinct frames received per second. If UDP is unavailable, pictures fall back to HTTP
over TCP. Commands, including Stop, always use the loopback HTTP connection.

Use one controller at a time. Check the workspace and keep the physical power switch within reach.
When motors are off, **Home** enables the arm and moves it to its ready pose. **Stop** or **Esc** requests
a hold through the session. Closing the tab leaves the session running.
Release the object, click **Rest** and confirm the motors are off before ending the session.

## On a real arm

Set the arm up with its SDK first (`metal-arm rig init --detect`, `metal-arm scan`). Then:

```bash
llm-harness robot init bench --arm metal --from-rig --arms left --cameras top left_wrist
llm-harness robot check bench        # read-only: joints, temperatures, one image per camera
llm-harness calibrate --robot bench  # touch the table, then record the folded rest pose
llm-harness serve --robot bench      # Ctrl-C or `llm-harness op quit` rests the arm and ends it
```

Keep a hand on the power switch. The harness checks every motion, but it does not see people.

Real sessions record each configured camera continuously, including time between commands. Look under
`videos/` in the printed run directory. Use `--no-record` for snapshots only.
[Recording and playback](docs/OPERATING.md#continuous-video) covers file names and shutdown.

### Metal arms on macOS

Use Python 3.10 or newer. From this checkout, with Homebrew available, install the USB library for
`gs_usb` adapters and check the devices without moving the arms.

```bash
brew install libusb
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
metal-arm doctor
metal-arm ports
metal-arm cameras list
```

Allow camera access for the app running the harness. The Mac uses `index:N` camera IDs. Verify the views
on the Mac, since indices can change and the built-in camera can appear in the list. With a rig that
already names the two arms and three external cameras, create a new profile with

```bash
llm-harness robot init bench --arm metal --from-rig --arms left right --cameras top left_wrist right_wrist
llm-harness robot check bench
```

Set the measured base poses and keep-out zones in the profile and verify table and rest calibration
before motion. Check the three image paths from `robot check` before starting the session.

## Connect an agent

| Way | Command |
|---|---|
| A coding agent (Claude Code, Codex) runs the CLI | `llm-harness py` and `llm-harness op` against `llm-harness serve` |
| MCP tools | `llm-harness mcp --connect` |
| Built-in model loop | `llm-harness run "pick up the red cube" --sim` |

Point the agent at [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md). `llm-harness py` runs the agent's code as your user,
without a sandbox, and works on Linux and macOS.

For **GPT-6.3 Astra in Codex**, select the model in Codex and use the CLI. The simulator example above checks
that Codex can read the camera grid, queue a motion and inspect the report. The CLI needs no model API key.
The `--model` option on `llm-harness run` selects a model on the built-in Anthropic provider.

If the arm is connected to a Jetson, run the CLI on the Jetson. The image paths it prints are on that machine.
On a bench with two wrist cameras and an overhead camera, check the wrist labels against the overhead view
before moving.

## Docs

| | |
|---|---|
| [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) | Driving the arm from the kernel: look, check, queue, read the report |
| [docs/OPERATING.md](docs/OPERATING.md) | The operator's side: calibration, stopping, what each result means |
| [docs/REFERENCE.md](docs/REFERENCE.md) | Every command and action, the safety model, two arms, the Python API |
| [docs/backends.md](docs/backends.md) | The simulators, and plugging in your own |

## Development

```bash
uv venv --python 3.12
uv pip install -e ".[dev,mujoco,mcp,agent]"
.venv/bin/python -m pytest -q
```

Tests run on the simulators only; none opens a device.

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
