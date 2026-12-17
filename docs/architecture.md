# System architecture

> **17 December 2026** · See the [current simulation results and protocol](december-simulation.md) and [verified evidence](evidence/2026-12-17/). The architecture below records the October milestone. Its plans and hardware constraints reflect that date.

---

## October 2026 archive

## October evaluation path

LIBERO Spatial task 0
  -> synchronized agent-view and wrist RGB cameras plus robot state
  -> LeRobot LIBERO observation processing
  -> task instruction tokenization and pi0.5 policy interface
  -> predicted action chunk (batch, time, 7)
  -> LeRobot policy and environment postprocessors
  -> validated seven-value relative OSC action
  -> LIBERO simulation
  -> trajectory, metrics, configuration, seed and video logging

The path supports both mock policies and real pretrained inference. The first
successful full pretrained episode was verified on UCL on 30 October 2026:
EGL runs on GPU 0, active inference on GPU 1, and the unused vocabulary heads
remain in CPU RAM. Guarded placement preserves all weights and precision; the
original image function receives an explicit active-parameter device. See
pi05_memory_placement.md for bitwise consistency tests and measured results.
The real LeRobot pi0.5 tokenizer and preprocessors/postprocessors have been
exercised against synthetic LIBERO observations, but pretrained policy weights
have not been loaded on the Lenovo.

The initial 30 October 2026 UCL CUDA/EGL attempt strictly loaded the pinned
pretrained weights, then exhausted GPU memory transferring the first real
LIBERO observation before prediction. The subsequent CPU-head placement solved
that memory blocker without changing the action computation. Both attempts
remain separately documented.

## Observation and action contract

- Cameras: agent view and wrist view, each RGB, 256x256, synchronized per step.
- State: LeRobot LIBERO processor maps end-effector position (3), quaternion
  converted to axis-angle (3), and two gripper positions into an eight-value
  observation.state.
- Language: the LIBERO task instruction is passed through LeRobot's pi0.5
  tokenizer/preprocessor.
- Policy action: pi0.5 emits a chunk with shape (1, T, 7).
- Environment action: each chunk item passes through policy and LIBERO
  postprocessors, then finite/range validation and clipping into the
  seven-dimensional relative OSC interface.
- Lifecycle: reset clears queued actions and calls the policy reset hook.
  Evaluation runs in torch.inference_mode() and records action latency.

The earlier MuJoCo hover pilot uses a separate seven-joint-target plus gripper
distance interface. Those action spaces have different semantics and are not
interchanged.

## Planned extension points

Uncertainty estimation, intervention decisions and XR correction are not yet
implemented. They can be added around the validated evaluator after a real
pretrained baseline is established, while preserving the evaluator's logging
and task contracts.
