# P85GL on the ROS 2 / MuJoCo mock, 23 December 2026

The driver in `ros2_bridge/tools/dummy_loop.py` calls the same persistent worker as the P85GL GUI loop. A script handles saved poses, operator acknowledgements and retries. The Qt window is outside this test. Each run starts at the measurement pose and requests B0 through B4 in order. A cap crossing 5.9 mm of travel in SimPlant triggers the confirmation. The script allows one retry after 400 policy steps, and aborts on a rejected return. The final retreat is part of the test.

The base is at 0.20 m. The single route uses rl_start_flip_20 for perception and control. The classic route uses rl_look for perception and rl_look_flip for control. Both use the same original P85GL checkpoint, an independent local ROS domain, remapped topics, synthetic uncompressed camera frames, zero configured image delay and a stationary board. The camera uses the calibration model used by the detector. Physical occlusions, Spot displacement, operator reaction time and errors in the real camera transform are outside this model. Saved-pose transfers use joint interpolation with no dynamic collision response. The mock holds the six finger joints fixed. The fixture increases their solver armature and zeroes their actuator input to prevent internal contacts from moving the arm at rest. The fixture checks drift for one second before each run.

## Reading the results

- `attempts.csv` contains one row per attempt. A pressed result records cap activation. Check bridge_exit and retreat_ok separately. Timing starts at the first attempt, after mock initialization. button_confirmed_s is cumulative elapsed time to the mock supervisor acknowledgement. The worker loads ObsCore and PPO once per run.
- `loop4_single`, `loop4_classic` and `loop5_single` use the original visual geometry, with all caps modelled as extended. `loop6_single`, `loop6_classic` and `loop7_single` account for the 6 mm displacement of confirmed caps in both Measure and tracking. These are engineering runs with asynchronous timing. The sample does not establish a success probability.
- `replay.csv` compares the same synthetic snapshots from loop4 with and without the cap correction. Errors use the known nominal pose of the fixture. The target index also gives the number of already latched buttons for this particular sequence.
- `single.pdf` and `single.png` show loop6_single timing and filtered force, plus the paired replay for loop4_single. Force is sampled every 24 ms. Peaks in the text logs are computed at the physics rate. A finger touching a cap at activation does not prove a centred press or exclude additional contact. The saved plant.csv contains sampled normal contact loads and filtered net force. They are different measurements.

## Run locally

From the repository root with ROS Humble sourced and the robosuite Python environment, use a fresh output directory for each run.

```bash
python ros2_bridge/tools/dummy_loop.py /tmp/p85gl_single_run --route single --retry --domain 186
python ros2_bridge/tools/dummy_loop.py /tmp/p85gl_classic_run --route classic --retry --domain 187
python ros2_bridge/tools/summarize_loop.py /tmp/p85gl_single_run/loop_*.jsonl
```

## Observations

| Run | Latches | Confirmed retreats | Last acknowledgement (s) | Sequence time (s) | Peak filtered force (N) |
|---|---:|---:|---:|---:|---:|
| loop4_single | 5 | 4 | 95.35 | 97.35 | 44.3 |
| loop4_classic | 4 | 3 | 117.41 | 118.71 | 156.7 |
| loop5_single | 4 | 3 | 73.82 | 75.14 | 111.0 |
| loop6_single | 5 | 5 | 98.61 | 100.12 | 63.6 |
| loop6_classic | 1 | 0 | 24.50 | 26.48 | 51.0 |
| loop7_single | 5 | 5 | 144.85 | 146.39 | 77.9 |

The two complete runs recorded finger contact at all ten activations. Sampled support by other robot geometry exceeded 5 N during B2 in loop6 and B0 in loop7. The two successful runs used 47.9 and 95.0 seconds of policy time up to acknowledgements, respectively. Return travel took 11.4 and 10.6 seconds. The classic runs ended early, so these tests cannot establish the time saving for a full sequence. The force guard acts on sampled feedback and cannot bound instantaneous simulator force.

The repeat plots are in repeat.pdf and repeat.png. In stagnation.csv the 20 s / three-cycle rule fired early during B0 in loop7 at 24.26 s. That attempt succeeded after 30.96 s of control. No stagnation-based intervention was enabled.
