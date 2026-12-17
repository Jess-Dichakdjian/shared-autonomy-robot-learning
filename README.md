# Uncertainty-Aware Shared Autonomy for Robotic Manipulation

MSc in Robotics and Mechatronics Engineering, Politecnico di Milano · Visiting research at University College London

**Can a robot recognise when it needs help early enough for a person to correct a manipulation error?** This thesis evaluates a pretrained vision-language-action policy (LeRobot π0.5) with a frozen Gaussian process (GP) monitor in LIBERO simulation.

On one pick-and-place task, the monitor flagged all four autonomous failures, but only **two warnings arrived before the first incorrect plate interaction**. In one live trial, a human corrected the grasp and π0.5 finished the placement within the original action budget.

[Autonomous rollout · MP4](docs/evidence/2026-12-17/autonomous.mp4) · [Human-assisted recovery · MP4](docs/evidence/2026-12-17/teleoperation_complete.mp4) · [Protocol and results](docs/december-simulation.md) · [Evidence files](docs/evidence/2026-12-17/)

## How control changes hands

The instruction is *pick up the black bowl next to the ramekin and place it on the plate*. A second black bowl makes target selection consequential.

1. **Predict.** π0.5 uses the instruction, scene and wrist images, and robot state to predict a chunk of 50 actions.
2. **Check uncertainty.** Before executing a new chunk, the GP scores the normalised robot state. A score above the frozen threshold can request assistance once per episode.
3. **Intervene.** The simulator pauses with cached camera views. An operator can take control through the browser cockpit and correct the grasp.
4. **Resume.** Handback clears the queued actions. π0.5 predicts again from the corrected state in the same episode. Human and autonomous actions share a 280-action limit.

The research contribution is the integration and evaluation of monitoring, intervention and handback. The experiments use pretrained weights from [LeRobot](https://github.com/huggingface/lerobot) and the [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) simulator.

## Simulation results · 17 December 2026

| Question | Observed result |
|---|---|
| How robust was π0.5? | **11/15 successes** over 2,351 actions. Both controls succeeded. Moving the target −4 or −6 cm along world X produced timeouts at both seeds. |
| Which episodes drew warnings? | Historical GP flagged **4/4 failures and 0/11 successes**. The pilot flagged all 15 at the same cutoff. |
| Did warnings precede incorrect contact? | **2/4 failures**. Warnings came early at −4 cm and late at −6 cm. |
| Could an operator recover the task? | **1/4 genuine interventions succeeded**. Trials 1, 2 and 4 reached the action limit. |

![First GP warnings and gripper contact with the plate across four autonomous failures](docs/evidence/2026-12-17/timing.png)

**Trial 3** · GP pause after 100 actions → 114 human actions → handback at 214 → 63 autonomous actions → formal LIBERO success at 277, reward 1.0. The [recording](docs/evidence/2026-12-17/teleoperation_complete.mp4) holds the final observation for 2.5 extra seconds. The episode ended on successful placement without requiring a subsequent release.

[All autonomous outcomes](docs/evidence/2026-12-17/steps.png) · [Matched GP scores](docs/evidence/2026-12-17/matched.png) · [Four trial records](docs/evidence/2026-12-17/corrections.csv)

## Check the evidence and reproduce the setup

From the repository root, check the publication files and recompute the episode counts with Python 3 and GNU coreutils. No weights or simulator are needed for these checks.

```bash
(cd docs/evidence/2026-12-17 && sha256sum -c SHA256SUMS)
python3 docs/evidence/2026-12-17/verify.py
```

The [reproduction guide](docs/december-simulation.md#reproduction) identifies dependencies, checkpoint hashes and commands. The repository includes the [policy adapter](thesis_vla/pi05.py), [LIBERO evaluator](scripts/evaluate_libero_pi05.py) and [GP inference interface](thesis_vla/gp/inference.py). The December perturbation runner, frozen GP files and live cockpit remain in the research workspace. A fresh clone supports evidence checks and a baseline evaluation with external assets. Full live replication requires those additional components.

Earlier milestones include a separate [20-episode task-0 evaluation](docs/pi05_spatial20_results.md), [offline GP baseline](docs/gp_baseline.md) and [simulation smoke test](experiments/libero_mock_policy_smoke_2026-10-17/README.md). These are excluded from the December task-1 totals.

## Limits and next steps

This is a small development study on one task and one saved initial state. The two seeds share that state. Trials 2–4 gave the operator privileged simulator diagnostics. The observed recovery demonstrates feasibility, with repeatability, causal benefit and generalisation still open.

Next steps are repeat interventions under fixed conditions, evaluation on distinct initial states and a held-out assessment. Physical robot validation remains planned. Before supervised hardware trials, validate camera and action-frame calibration, latency, workspace limits, emergency stopping and handback behaviour.
