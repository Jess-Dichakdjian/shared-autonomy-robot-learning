# Shared autonomy in LIBERO · 17 December 2026

[Project overview](../README.md) · [Published evidence](evidence/2026-12-17/) · [October task-0 study](pi05_spatial20_results.md)

## Experiment design

The December evaluation used **LIBERO-Spatial task 1**, saved state index 0. The instruction identifies the black bowl next to the ramekin. The goal is `On(akita_black_bowl_1, plate_1)`. LIBERO checks contact, relative height and horizontal separation below 3 cm. A subsequent gripper release is unnecessary for this predicate.

LeRobot π0.5 ran locally on CPU using memory-mapped safetensors, the checkpoint processors and two camera views. Each prediction generated 50 seven-dimensional actions. The monitor used the checkpoint-normalised eight-dimensional robot state captured at the prediction boundary. All steps count executed simulator actions, including each internal action of a multi-step human command.

The [15 autonomous episodes](evidence/2026-12-17/autonomous.csv) varied one factor at a time. Seed 1101 covered a control, target X shifts of ±2, ±4 and −6 cm, target Y shifts of ±2 cm, distractor X shifts of ±2 cm and two table colours. Seed 1102 repeated the control and the −4 and −6 cm X shifts. Both seeds used identical starting joint positions for the −4 cm condition. These are cross-seed comparisons within one saved state.

| Condition | Successes | Interpretation |
|---|---:|---|
| Unperturbed | 2/2 | Both matched controls completed |
| Target X −4 cm | 0/2 | Both reached 280 actions |
| Target X −6 cm | 0/2 | Both reached 280 actions |
| Other changes | 9/9 | Single observation per condition |

![Action count per autonomous episode, with four timeouts at 280](evidence/2026-12-17/steps.png)

In the recorded audit, the gripper moved the plate instead of lifting the target in the four timeouts. The largest target lift in those episodes was under 1 cm. Contact with the plate can also occur during a successful placement. Here the timing analysis uses the first gripper–plate contact in the four failed autonomous references only.

## Frozen uncertainty comparison

The pilot and historical checkpoints were replayed on the same [57 fresh prediction boundaries](evidence/2026-12-17/boundaries.csv). For each model, divide each of seven predictive standard deviations by its fitted target scale, then take the root mean square. The historical validation-selected threshold was **0.8421057488361606**. It was transferred to the pilot without recalibration. No GP or policy was retrained in this evaluation.

| Model | Failed episodes flagged | Successful episodes flagged | Failure boundaries above cutoff | Success boundaries above cutoff |
|---|---:|---:|---:|---:|
| Pilot | 4/4 | 11/11 | 20/24 | 22/33 |
| Historical | 4/4 | 0/11 | 13/24 | 0/33 |

![Pilot and historical GP scores at decisions 0, 50 and 100 for matched seeds](evidence/2026-12-17/matched.png)

The pilot first crossed at 50 in every run. The historical monitor separated outcomes in this development sample, but only half of the failures had a warning before the first incorrect interaction. Longer trajectories also have more warning opportunities. These data cannot establish predictive accuracy or a population false-alarm rate.

| Target X | Seed | First historical warning | First incorrect contact | Contact action minus warning step |
|---|---:|---:|---:|---:|
| −4 cm | 1101 | 100 | 120 | +20 |
| −4 cm | 1102 | 100 | 123 | +23 |
| −6 cm | 1101 | 150 | 119 | −31 |
| −6 cm | 1102 | 150 | 120 | −30 |

The warning step counts completed actions. For example, a pause after 100 leaves 19 full actions before action 120. Negative differences mean the warning came late. These are autonomous reference timings. A live intervention changes the subsequent trajectory.

## Live GP-triggered correction

All four genuine trials used target X −4 cm, seed 1101. After action 100 the historical GP scored 0.8497235366. The live rule was a strict exceedance on a fresh prediction with one request available. The cockpit retained the paused state and cached observations. On handback it discarded the action queue and requested a new prediction.

| Trial | Initial autonomous | Human | Handback after | Further autonomous | End | Reward |
|---|---:|---:|---:|---:|---|---:|
| 1 | 100 | 180 | — | 0 | Timeout at 280 | 0 |
| 2 | 100 | 136 | 236 | 44 | Timeout at 280 | 0 |
| 3 | 100 | 114 | 214 | 63 | Success at 277 | 1 |
| 4 | 100 | 112 | 212 | 68 | Timeout at 280 | 0 |

[Trial records](evidence/2026-12-17/corrections.csv) combine the saved configuration, GP event, action sources, transitions, terminal action and outcome for each run. Trial 1 exhausted the budget in human mode. Trials 2–4 added a budget display and privileged bowl positions and distances for the operator. π0.5 did not receive these overlays. The operator could learn from earlier trials.

Trial 2 ended 4.90 cm from the plate centre in XY. In Trial 3 the operator established the grasp and π0.5 completed placement during its second post-handback chunk. Trial 4 returned control earlier but the bowl was still elevated when it passed over the plate. The final gap was 3.63 cm and the simulator recorded truncation. Action budget alone cannot explain the difference. Grasp geometry and handback state remain hypotheses.

**Evidence scope.** One recovery in four attempts demonstrates feasibility. The interface changed, the repeated trials share one scene and no randomised intervention comparison was performed. This snapshot closes at Trial 4. It excludes integration tests, historical D06, reserved cases and subsequent trials. No physical robot validation is claimed.

## Reproduction

### Verify published data

From the repository root on Linux, run the following checks. The checks verify the published files and recompute descriptive counts from CSVs. They cannot independently reconstruct model predictions from raw trajectories.

```bash
(cd docs/evidence/2026-12-17 && sha256sum -c SHA256SUMS)
python3 docs/evidence/2026-12-17/verify.py
```

The [control video](evidence/2026-12-17/autonomous.mp4) shows seed 1101, 109 actions plus reset. The [Trial 3 presentation copy](evidence/2026-12-17/teleoperation_complete.mp4) shows reset and 277 actions followed by 50 repeats of the actual final camera pair at 20 fps. The hold adds no actions. Videos show simulator observations, excluding operator pauses and UI overlays.

### Baseline from a clone

Use Python 3.12, a compatible CPU PyTorch build, OSMesa, LIBERO assets and authorised access to the required tokenizer. The December policy environment contained LeRobot 0.6.2, PyTorch 2.11.0+cpu, MuJoCo 3.8.1 and Robosuite 1.4.0. The separate GP environment used scikit-learn 1.9.1 and joblib 1.6.0. See the [policy requirements](../requirements-pi05-wsl.txt) and [GP dependencies](../requirements-gp.txt).

Use [lerobot/pi05_libero_finetuned_v044](https://huggingface.co/lerobot/pi05_libero_finetuned_v044) revision `7152f13e34c6c115d808aea0e5d08aca74eac14b` and verify all seven files against the [December SHA-256 manifest](evidence/2026-12-17/checkpoint.sha256). Set PI05_DIR to the absolute local snapshot directory. Cache the tokenizer and assets before offline inference. The asset helper downloads the current dataset, so use the [recorded asset revision](ucl_workstation_setup.md) when pinning the environment.

```bash
python3.12 -m venv .venv-pi05
source .venv-pi05/bin/activate
python -m pip install -r requirements-pi05-wsl.txt
python scripts/download_libero_assets.py
manifest="$PWD/docs/evidence/2026-12-17/checkpoint.sha256"
(cd "${PI05_DIR:?Set PI05_DIR}" && sha256sum -c "$manifest") || exit 1
mkdir -p outputs
python scripts/evaluate_libero_pi05.py --checkpoint "$PI05_DIR" \
  --suite libero_spatial --task-id 1 --seed 1101 --episodes 1 \
  --execute-steps 50 --max-steps 280 --device cpu --gl osmesa \
  --output "$(mktemp -d outputs/baseline.XXXXXXXX)"
```

This is the tracked baseline evaluator. It uses its standard loader and reset path and may require more RAM than the December loader. It does not pin the December saved state or apply the perturbation batch. A baseline run is not an exact replication.

### Research workspace only

The December batch, cockpit and GP checkpoints are external to this publication. The recorded base commit was `0ba83d4f974ac82ba10a84f9c03d25b584ad42be`. Exact reruns also require the archived loader, manifest, local environment and operator. The raw saved-state SHA-256 was `d116842e01703fbea595511db813a3816c8d9f2302b4e979ebec4f15b7a750a2`.

| GP file | SHA-256 |
|---|---|
| Historical models-validation.joblib | `de2ef0deb70764f585563b73eb09cf249322a869a917b293fd544f60b70a185f` |
| Pilot models.joblib | `ebb9f79b7cc8e9cf49fbf29338675eeb6eecf474781bf7294c3ea11225b7c359` |

Only load trusted joblib files. The live worker checks the historical digest before deserialisation. With the original research workspace provisioned, run the batch and interactive session separately. The interactive command requires a human operator and waits for an actual GP request.

```bash
bash outputs/robustness_v1/reproduce.sh
bash scripts/correction/launch.sh --live-gp --seed 1101
```

The shared summaries omit raw state dumps, private paths, model files and operator identifiers. Future releases should package portable experiment launchers and document access to frozen models before claiming full replication from a clone.
