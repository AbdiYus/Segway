# Segway

A two-wheeled balancing robot built from scratch: a nonlinear model derived
with Lagrange's method, three controllers (LQR, linear MPC, nonlinear MPC),
an unscented Kalman filter, and a real-time 3D simulator to try them in.

## Install

Install [acados](https://docs.acados.org/installation/index.html) first. Then:

```
pip install -r requirements.txt
```

When pulling, include the acados submodule: `git pull --recurse-submodules`.

## Run

From the project root:

```
python -m src.main
```

The first run generates and compiles C code for the plant and the MPCs into
`acados_build/` folders, which takes a while. Later runs reuse it.

In the window:

- **State** tab: live readout, controller dropdown, push / tilt / reset,
  and simulation speed (0 = paused).
- **Plots** tab: pitch, rates and torques over time, with their limits.
- **Set Goal** tab: double-click on the map to send the robot to a point.

## How it works

Every 20 ms the sensors are read, the observer updates its estimate, and the
controller computes a new torque. The torque is held while the true plant is
integrated in 10 ms steps. The observer never sees the true state, only the
noisy sensor readings, just as on the real robot.

```mermaid
flowchart LR
    subgraph Segway["Segway (replaces the hardware)"]
        Plant["Plant<br/>nonlinear model, acados IRK<br/>every 10 ms"]
        Sensors["Sensors<br/>IMU + encoders<br/>noise, quantization"]
    end

    subgraph Loop["ControlLoop (the brain), every 20 ms"]
        Observer["Observer<br/>UKF"]
        Position["Dead reckoning<br/>x, y"]
        Controller["Controller<br/>LQR / linear MPC / NMPC"]
    end

    Plant -- "true state" --> Sensors
    Sensors -- "measurement z" --> Observer
    Observer -- "state estimate" --> Position
    Observer -- "state estimate" --> Controller
    Position -- "position on switch" --> Controller
    Goal(["Goal (x_g, y_g)<br/>from the UI"]) --> Controller
    Controller -- "torque u<br/>(held 20 ms)" --> Plant
    Controller -. "u for next prediction" .-> Observer

    Plant -- "pose" --> Renderer["Renderer + UI<br/>PyVista, Dear ImGui"]
```

The whole system rests on one model. It is derived once and shared by the
plant, the observer and the controllers, so they all describe the same robot.

```mermaid
flowchart TD
    Config["configuration.py<br/>parameters and tuning"] --> Dyn
    Dyn["dynamics.py<br/>SymPy: Lagrange → M(q) q̈ = b<br/>CasADi: ẋ = f(x, u), A, B"]

    Dyn --> Plant["simulator/plant.py<br/>acados integrator"]
    Dyn --> Sens["models/sensors.py<br/>h(x, u)"]
    Dyn --> UKF["observers/ukf.py"]
    Dyn --> LQR["controllers/lqr.py<br/>A, B → K"]
    Dyn --> LMPC["controllers/linear_mpc.py<br/>A, B → QP"]
    Dyn --> NMPC["controllers/nonlinear_mpc.py<br/>f(x, u) + x, y"]
    Sens --> UKF
```

## Code structure

```
src/
├── main.py              Entry point: builds a segway and starts the simulator
├── models/              What the robot is
│   ├── configuration.py   All parameters and tuning, in one place (frozen dataclasses)
│   ├── dynamics.py        Equations of motion (SymPy → CasADi), linearization A, B
│   └── sensors.py         IMU and encoder model: h(x, u), and measure() with noise
├── controllers/         State estimate → torque
│   ├── base.py            Controller protocol and ControllerType
│   ├── lqr.py             Discrete LQR around upright
│   ├── linear_mpc.py      Linear MPC (acados), polar guidance to the goal
│   └── nonlinear_mpc.py   Nonlinear MPC (acados, RTI), x, y in the model, LQR fallback
├── observers/           Measurement → state estimate
│   ├── base.py            Observer protocol and ObserverType
│   ├── ukf.py             Unscented Kalman filter (the one in use)
│   └── kalman.py          Linear Kalman filter (not wired in yet)
├── simulator/           Everything that runs in time
│   ├── segway.py          One robot: plant, sensors, motors, and its ControlLoop
│   ├── control_loop.py    Observer + controller, swappable at runtime
│   ├── plant.py           The true plant (acados integrator)
│   ├── world.py           All segways sharing one clock
│   ├── simulator.py       World + window, advanced in real time
│   └── utility.py         History (for plots) and the real-time pacer
└── renderer/            Only draws, knows nothing about control
    ├── renderer.py        3D scene (PyVista/VTK inside a Dear ImGui window)
    ├── ui.py              Control panel, plots and goal map (Dear ImGui, ImPlot)
    ├── plots.py           Offline matplotlib plots
    └── generate_3d_model.py   Builds the OBJ meshes in 3d_models/
```

Each part depends only on the parts above it in this list: `models` knows
nothing about control, the controllers know nothing about the simulator, and
the renderer only draws what it is told.

## Conventions

- **State:** `x = [s, ṡ, θ, θ̇, ψ, ψ̇]`. `s` is the distance driven along the
  heading, `θ` is the yaw (positive counter-clockwise) and `ψ` is the pitch
  (0 upright, positive leaning forward).
- **Input:** `u = [τ_l, τ_r]` wheel torques in Nm, positive driving forward.
  Equal torques drive, and `τ_r > τ_l` turns left.
- **Frames:** right-handed, x forward, y left, z up.
- **Units:** SI throughout, angles in radians.

## Adding a controller or observer

1. Implement the protocol in `controllers/base.py` or `observers/base.py`.
2. Add a member to `ControllerType` or `ObserverType`.
3. Register it in `Segway.create_controller_and_observer()` in
   `simulator/segway.py`.

It then appears in the controller dropdown. Tuning weights live at the top of
`simulator/segway.py`, and limits and sample time in `models/configuration.py`.

## Tech stack

SymPy and CasADi (model), acados with HPIPM (plant integration and MPC),
SciPy (LQR, discretization), FilterPy (UKF), PyVista/VTK (3D rendering),
Dear ImGui and ImPlot through imgui-bundle (control panel and plots).
