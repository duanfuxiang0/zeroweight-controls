# ZeroWeight R5

A 14,529-byte (14.5 kB) steering controller for [comma’s Controls Challenge v2](https://github.com/commaai/controls_challenge). It runs model predictive control in Python and NumPy (0.25 ms P95 step latency), with no neural network in the controller.

On 5,000 simulated drives, R5 scored **46.613** against **110.255** for the supplied PID controller. That’s a **57.7% reduction in total cost**. Both tracking error and jerk went down.

| Controller | Lateral acceleration cost | Jerk cost | Total cost ↓ |
|---|---:|---:|---:|
| Default PID | 1.695 | 25.490 | 110.255 |
| ZeroWeight R5 | 0.543 | 19.476 | **46.613** |

For context against causal controllers on the [archived leaderboard](https://comma.ai/leaderboard#controls_challenge) (excluding entries that optimize actions offline per segment or probe/reset the simulator RNG):

| Entry | Method | Category | Total cost ↓ |
|---|---|---|---:|
| `JasonMo123` | CEM MPC + BC transformer | Neural + MPC | 33.595 |
| `utkarshgill` | PPO + MPC | Neural + MPC | 42.206 |
| `kaileh57` | Gauss-Newton MPC | White-box | 44.320 |
| `bheijden` | PPO | Neural | 45.756 |
| **ZeroWeight R5 (local)** | **LPV MPC + closed-loop FIR (`14,529` bytes)** | **White-box (Heuristic Learning)** | **46.613** |
| `jonoomph` | ML PID | Neural | 50.633 |
| Default `pid` | Official baseline PID | White-box | 110.255 |

These are local results from the upstream evaluator. The [challenge is archived](https://comma.ai/leaderboard#controls_challenge). This is a simulation experiment, with no claim of an official rank or real-world driving performance.

[Controller](zeroweight_r5.py) · [Download the original HTML report](https://raw.githubusercontent.com/duanfuxiang0/zeroweight-controls/main/report.html) · [Checksums](SHA256SUMS)

![The first five simulated drives from eval.py, comparing target lateral acceleration with R5 and PID](rollouts.png)

## How it works

At 10 Hz, the controller plans 14 steering increments and applies only the first. A nonlinear map converts steering commands into an effective input. A speed-dependent step-response model predicts lateral acceleration, and a constrained optimizer trades tracking error against abrupt changes in acceleration.

The key change in R5 was to predict where the model will be wrong. A linear filter uses the last 10 prediction errors to correct the next 14 predictions. Its gain rises from 0.28 to 0.63 between 17 and 29 m/s. The filter coefficients were fitted offline by ridge regression. All coefficients are in the source file.

The controller was developed with **heuristic learning** ([Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/), [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)) using **GPT-6.3 Astra** and closed-loop simulation feedback. R5 development routes excluded the first 5,000 files. Earlier generations used some overlapping routes, so this is a public benchmark result, not a fully unseen test. The upstream simulator itself uses ONNX.

## Reproduce the report

Run these commands from this repository with Python 3.11 installed. The simulator and dataset come from upstream.

```sh
git clone https://github.com/commaai/controls_challenge.git
cd controls_challenge
git checkout 826392a2e8487a848206fd6f48810fefe4623263
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt numpy==1.26.4 onnxruntime==1.32.0
python -c "from tinyphysics import download_dataset, DATASET_PATH; DATASET_PATH.exists() or download_dataset()"
cp ../zeroweight_r5.py controllers/
python eval.py --model_path ./models/tinyphysics.onnx --data_path ./data \
  --num_segs 5000 --test_controller zeroweight_r5 --baseline_controller pid
```

Open the generated `controls_challenge/report.html`. Keep the relative data path because the simulator seeds each rollout from its path. Total cost is 50 times lateral acceleration cost plus jerk cost, computed before rounding.
