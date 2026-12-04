# CSEG516-01 Project

Structured Latent Mortality Policy Improvement (SL-MPI) for offline reinforcement learning under persistent unobserved confounding.

[View presentation](Presentation.pdf) · [Download presentation](https://github.com/doeun7kim/CSEG516-01-Project/raw/refs/heads/main/Presentation.pdf)

[Overview](#overview) · [Repository structure](#repository-structure) · [Getting started](#getting-started) · [Trained models](#4-download-and-evaluate-neural-baselines) · [Training](#training) · [Results](#results-and-statistical-verification) · [Sources](#baselines-and-external-code)

## Overview

Historical treatment records can lead an algorithm to avoid an effective treatment. Clinicians may prescribe the treatment more often to patients with a high-risk characteristic. If the risk characteristic is unrecorded, the treated group's higher mortality may be wrongly attributed to treatment. The omitted characteristic influences both treatment selection and outcome, creating unobserved confounding (UC).

This project studies offline reinforcement learning (RL), which learns a policy for repeated decisions from a fixed dataset. The goal is to reduce death probability over 20 treatment decisions when a hidden patient characteristic remains fixed throughout each episode. A wrong decision can worsen the patient's condition and affect the risks faced at later decisions. The policy must therefore account for how each treatment changes the patient's condition and future treatment options.

SL-MPI connects a structured patient model to a controller that uses observed history:

| Stage | Model behavior |
|---|---|
| Estimate patient responses | Fit two persistent hidden groups from complete trajectories, modeling historical treatment choices and patient responses together. Select a small set of predictors and jointly modeled vital signs using validation data. |
| Summarize patient history | Update the probability of group membership after each response. Store the updated probability on an 81-value grid so the controller can use a compact history summary. |
| Improve treatment decisions | Track which patient groups reach each memory and observed-state combination. Use the arriving group proportions in three backward policy-improvement passes targeting 20-step mortality. |

Under exact evaluation in a fixed fitted model, the policy updates cannot increase predicted mortality. The public synthetic Sepsis benchmark supports lower mortality in 168 of 175 configured comparisons. Against each condition's lowest-mortality competitor, SL-MPI has a statistically supported advantage in three of five conditions. The other two comparisons remain inconclusive. Component ablations, repeated learning seeds, and confidence intervals assess the contribution and reliability of the method. Mortality, discharge, and unresolved episodes are reported together to show the consequences of the objective.

## Repository structure

| Location | Contents |
|---|---|
| [Presentation.pdf](Presentation.pdf) | Project report with the problem, method, implementation, experiments, and conclusions |
| [code/main_model/](code/main_model/) | Patient-model fitting, belief memory, and mortality policy improvement |
| [code/baselines/](code/baselines/) | Baseline implementations and paper adaptations |
| [code/shared/](code/shared/) | Simulator definitions, latent models, and planning utilities |
| [code/experiments/](code/experiments/) | Experiment runners and component controls |
| [runtime/sequential_insulin/scripts/](runtime/sequential_insulin/scripts/) | Executable module copies used by the reproduction commands |
| [tools/](tools/) | Data preparation, training, evaluation, and verification entry points |
| [experiments/](experiments/) | Saved outcomes and statistical analyses, with [comparison results](experiments/final/), [learning-seed results](experiments/reliability/), and [component controls](experiments/mechanisms/) |
| [checkpoints/](checkpoints/) | A main-model checkpoint and three trained neural baseline checkpoints with evaluation settings |
| [third_party/SOURCES.csv](third_party/SOURCES.csv) | External sources, pinned revisions, and implementation scope |

<details>
<summary>Main model modules</summary>

The corresponding Python files in `code/` and `runtime/` are identical. The reproduction command imports the runtime copies, so changes to a module should be applied to both locations.

| Module | Responsibility |
|---|---|
| [patient_model.py](code/main_model/patient_model.py) | Assemble the fitted patient-model variants. |
| [sparse_transition_model.py](code/main_model/sparse_transition_model.py) | Select and fit sparse transition predictors. |
| [behavior_policy_model.py](code/main_model/behavior_policy_model.py) | Estimate the historical treatment-selection rule. |
| [initial_state_model.py](code/main_model/initial_state_model.py) | Estimate the initial patient-state distribution. |
| [belief_memory.py](code/main_model/belief_memory.py) | Represent and update finite belief memory. |
| [policy_improvement.py](code/main_model/policy_improvement.py) | Improve actions using joint occupancies. |
| [mortality_planning.py](code/main_model/mortality_planning.py) | Apply the mortality objective to planning and backward improvement. |
| [policy_construction.py](code/main_model/policy_construction.py) | Construct the mortality policy and component controls. |
| [policy_evaluation.py](code/main_model/policy_evaluation.py) | Compute outcomes by probability propagation. |

</details>

## Getting started

### 1. Install the environment

Use Python 3.10. Dependencies are pinned in [requirements.txt](requirements.txt), including NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, scikit-learn 1.7.2, and PyTorch 2.5.1.

```bash
git clone https://github.com/doeun7kim/CSEG516-01-Project.git
cd CSEG516-01-Project
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

| Workload | Hardware |
|---|---|
| SL-MPI fitting and evaluation | NumPy/SciPy CPU operations. Reproduction was checked with two CPU threads and 16 GB of memory. |
| Neural baselines | PyTorch with a compatible GPU and CUDA installation. |

### 2. Prepare the benchmark

The public synthetic Sepsis artifacts come from [Kausik et al.](https://proceedings.mlr.press/v238/kausik24a.html), based on the simulator of [Oberst and Sontag](https://proceedings.mlr.press/v97/oberst19a.html). Access requires no account approval.

```bash
python tools/reproduce.py prepare
```

The `prepare` command downloads and verifies the two pinned upstream objects, then creates `runtime/sequential_insulin/data/processed/sepsis_source.npz`. Run preparation once. To use another prepared file for training or evaluation, pass `--data PATH`.

<details>
<summary>Environment, observations, and preprocessing</summary>

| Item | Definition |
|---|---|
| Observations | Heart rate, blood pressure, oxygen, glucose, and three treatment indicators |
| State space | 720 categorical observed states |
| Hidden variable | Binary diabetes-related type, fixed within each episode |
| Actions | Eight on/off combinations of antibiotics, ventilation, and vasopressors |
| Objective | Minimize death probability within 20 decisions |
| Training reward | -1 on death, 0 otherwise |
| Discount | 1 |
| Death | At least three of four vital signs are abnormal |
| Discharge | All vital signs normal and all treatment indicators off |
| Unresolved | Neither terminal event occurs by the horizon |

The preparation command checks SHA-256 digests and file sizes against the bundled Git Large File Storage (LFS) pointers and preserves the released arrays. The transition array has shape `(2, 8, 720, 720)`, corresponding to patient type, action, current state, and next state. Exact evaluation uses the released transition probabilities.

Logged episodes start in nonterminal states. The learner receives observed states, treatments, responses, rewards, and episode boundaries. Hidden labels and true transitions are reserved for data generation and evaluation.

</details>

### 3. Evaluate the included checkpoint

The repository includes one checkpoint for profile `main`, `rho=0`, dataset ID `8101`.

```bash
python tools/reproduce.py evaluate \
  --profile main --rho 0 --seed 8101 --verify-saved
```

Expected outcomes for this checkpoint:

| Output | Value | Interpretation |
|---|---:|---|
| `mortality` | 0.0066103740 | Death probability, lower is better |
| `discharge` | 0.0000000000 | Discharge probability, higher is better |
| `unresolved` | 0.9933896260 | Probability of remaining active at step 20 |
| `return` | -0.0066103740 | Discharge probability minus death probability |
| `matches_saved_result` | `true` | Reproduces the saved outcome within the verification tolerance |

Values above are rounded for display. The command checks the full values with absolute tolerance `1e-10`.

The [example checkpoint](checkpoints/final_confirmation/main/shock_0/seed_8101/mortality_policies/main) contains fitted parameters, the action table, configuration, and integrity digests. Keep all checkpoint files together. To evaluate another condition, train a policy for that condition and pass the resulting checkpoint directory with `--checkpoint`.

### 4. Download and evaluate neural baselines

The repository also includes the trained mortality-focused neural baselines below. Each checkpoint uses profile `main`, `rho=0`, dataset ID `8101`, and the first learning repetition. Each model was fitted on 16,000 episodes, with 4,000 validation episodes. The retained training step is 2,000, as specified by the [study configuration](experiments/final/final_model_freeze.json).

| Trained model | Download | Implementation |
|---|---|---|
| Recurrent implicit Q-learning (IQL) | [iql.pt](https://github.com/doeun7kim/CSEG516-01-Project/raw/refs/heads/main/checkpoints/neural/iql.pt) | [HistoryIQL](runtime/sequential_insulin/scripts/three_recurrent.py) |
| Recurrent fitted Q iteration (RNN-FQI) | [rnn_fqi.pt](https://github.com/doeun7kim/CSEG516-01-Project/raw/refs/heads/main/checkpoints/neural/rnn_fqi.pt) | [CausalQ with the FQI loss](code/baselines/causal_dqn.py) |
| Causal deep Q-network (Causal-DQN) adaptation | [causal_dqn.pt](https://github.com/doeun7kim/CSEG516-01-Project/raw/refs/heads/main/checkpoints/neural/causal_dqn.pt) | [CausalQ](code/baselines/causal_dqn.py) |

The accompanying [configuration](checkpoints/neural/config.json) records model settings, integrity digests, fixed seeds, and saved evaluation outcomes. A repository clone includes all three weights and the configuration. For individual downloads, keep the files together under `checkpoints/neural/`.

After preparing the benchmark, evaluate one model on 20,000 simulated episodes:

```bash
python tools/evaluate_neural.py --kind iql
```

To reproduce the saved evaluation of all three models, use the original 500,000-episode simulation and fixed seed schedule:

```bash
python tools/evaluate_neural.py --episodes 500000 --verify-saved
```

| Model | Mortality (%) ↓ | Discharge (%) ↑ | Unresolved (%) |
|---|---:|---:|---:|
| IQL | 4.8234 | 43.2624 | 51.9142 |
| RNN-FQI | 5.9580 | 0.0098 | 94.0322 |
| Causal-DQN adaptation | 9.4258 | 43.0520 | 47.5222 |

These values describe the representative single-fit checkpoints. Study estimates below average 20 datasets and three learning repetitions per dataset. The evaluator checks weight integrity, loads parameters strictly on CPU, and reports whether the simulation reproduces each saved outcome. A 20,000-episode check has more simulation variation than the full evaluation.

## Training

### Fit and evaluate a policy

```bash
python tools/reproduce.py train \
  --profile main --rho 0 --seed 8101 --episodes 20000
```

Training uses a 16,000/4,000 episode training/validation split. The fitting procedure selects structure by observed validation likelihood and refits the selected structured model on all 20,000 episodes.

Default training output:

```text
runtime/sequential_insulin/results/reproduction/main/shock_0/seed_8101/
├── world.joblib     Fitted patient model
├── policies.npz     Treatment action table
├── frozen.json      Controller configuration and integrity digests
└── training.json    Data configuration and fixed seeds
```

Evaluate the trained controller:

```bash
python tools/reproduce.py evaluate \
  --profile main --rho 0 --seed 8101 \
  --checkpoint runtime/sequential_insulin/results/reproduction/main/shock_0/seed_8101 \
  --verify-saved
```

Use `--output PATH` for a separate training directory. Training protects nonempty directories against overwriting. Smaller `--episodes` values are exploratory and do not reproduce the fixed study. The `--verify-saved` example above targets the included study configuration. For exploratory fits, omit `--verify-saved`.

<details>
<summary>Main-model hyperparameters</summary>

| Parameter | Value |
|---|---|
| Latent groups | 2 |
| Belief grid | 81 uniform probability values |
| Horizon | 20 |
| Policy-improvement passes | 3 |
| Structure refinement | 15 steps |
| Final graph refit | 30 steps |
| Behavior-rule refinement | 50 updates |
| Initial-distribution refinement | 10 updates |
| Count-pooling candidates | 0.1, 0.5, 2, 5, 20, 100 |

</details>

### Conditions

| Profile | Joint next-state transformation | `rho` |
|---|---|---|
| `main` | Shift heart rate and blood pressure together | 0, 0.1, 0.3 |
| `external` | Flip oxygen and shift glucose together | 0.1, 0.3 |

`rho` is the probability of applying the joint transformation. The transformation can change both dependence between vital signs and each variable's marginal category probabilities. Performance differences across `rho` therefore reflect the combined distribution shift. Confounding and behavior-policy exploration stay fixed. The external profile is a second mechanism family within the same simulator.

```bash
python tools/reproduce.py train \
  --profile external --rho 0.1 --seed 8401 --episodes 20000
```

### Dataset and learning seeds

Each condition uses 20 independent datasets and three learning seeds per dataset. Heart-rate/blood-pressure dataset IDs are 8101–8120. Oxygen/glucose IDs are 8401–8420.

| Source of randomness | Rule for dataset ID `s` |
|---|---|
| Generated patient records | `1000 * s + 1` |
| Model fitting | `s`, `s + 100000`, `s + 200000` |

For example, the second learning repetition of dataset `8101` uses:

```bash
python tools/reproduce.py train \
  --profile main --rho 0 --seed 8101 --learning-seed 108101 --episodes 20000
```

Changing the learning root preserves the generated patient records. A different root adds a `learning_<root>/` directory to the default output path.

## Results and statistical verification

Across five benchmark conditions, the study compares SL-MPI with 35 configured comparators, including adapted algorithms, objective variants, and internal controls. The [fixed analysis design](experiments/final/design.json) specifies the comparisons.

Mortality-focused comparators assess the same primary objective. Methods trained on the original return optimize discharge minus death, so their mortality comparisons describe objective tradeoffs. The 16,000-episode control matches fitting size with the neural baselines. Architectures, computation, and tuning budgets remain method-specific.

| Algorithm-comparison outcome | Comparisons |
|---|---:|
| Supported SL-MPI mortality advantage | 168 / 175 |
| Inconclusive ordering | 7 / 175 |
| Significantly higher SL-MPI mortality | 0 / 175 |

The strongest configured competitor is identified separately in each condition by its lowest mean mortality. SL-MPI has a supported advantage in three of the five comparisons. The mean mortality reduction ranges from -0.00116 to +0.06676 percentage points, so the closest methods have much smaller differences than the overall comparison count conveys.

| Condition | Lowest-mortality competitor | Mortality reduction (percentage points) | Supported SL-MPI advantage |
|---|---|---:|---|
| HR/BP, `rho=0` | CAPS, unrestricted fitted model | +0.00824 | Yes |
| HR/BP, `rho=0.1` | CAPS, shared model | +0.06676 | Yes |
| HR/BP, `rho=0.3` | CAPS, shared model | +0.04509 | Yes |
| O₂/glucose, `rho=0.1` | CAPS, unrestricted fitted model | -0.00116 | Inconclusive |
| O₂/glucose, `rho=0.3` | CAPS, shared model | +0.00235 | Inconclusive |

Positive reductions mean lower mortality for SL-MPI. [Paired effect estimates and simultaneous confidence intervals](experiments/final/mortality_closest_comparisons.csv) quantify these small differences. Inconclusive comparisons leave the ordering uncertain and do not establish equivalence.

Outcomes are averaged over three learning repetitions within each dataset. Inference uses the resulting 20 independent dataset means per condition. Lower mortality can accompany fewer discharges and more unresolved episodes, so the mortality advantage should be read alongside discharge and unresolved probabilities.

<details>
<summary>Comparison family and statistical tests</summary>

| Comparison group | Count |
|---|---:|
| Algorithm configurations across five conditions | 175 |
| Component variants | 65 |
| Matched fitting size | 20 |
| Total | 260 |

All 260 paired tests use a single Holm correction family with threshold `0.00625`. A supported mortality advantage requires a positive mean mortality reduction and a Holm-adjusted p-value below that threshold. Pointwise 95% Student-t confidence intervals use the 20 dataset means. Saved sensitivity results include paired cluster bootstrap, sign-flip, and Wilcoxon tests.

</details>

### Known-model mortality reference

The [oracle gap table](experiments/final/oracle_gap.csv) compares the learned mean mortality with the optimum achievable when the response model is known and treatments still depend on observed history. The oracle knows the simulator's transition probabilities, type prior, and initial-state distributions. It infers each patient's hidden type from observations.

The computation brackets the optimal 20-step mortality, $D^\star$, between a lower bound $L$ and an achieved upper bound $B$:

1. For a fixed future decision rule, mortality is affine in the probability of the binary patient type. Minimizing over rules gives a concave optimal mortality function of that belief.
2. A linear interpolation between adjacent points of a concave function lies below the function. Backward dynamic programming with this interpolation gives a lower bound. The calculation uses 20 decisions and uniform grids of 81, 161, 321, and 641 belief values. The reported lower endpoint uses 641 values.
3. A feasible controller stores one of 161 belief values and uses three mortality-improvement passes. Exact probability propagation under the true model gives its mortality, the upper bound $B$.

Thus $L\le D^\star\le B$. For reported mean mortality $\overline D$, the excess above the optimum lies in $[\overline D-B,\overline D-L]$. These brackets describe numerical approximation of the optimum. Confidence intervals over training datasets address sampling uncertainty separately.

After benchmark preparation, recompute all five conditions:

```bash
python tools/check_oracle_bounds.py
```

For one condition, add `--index 0` through `--index 4`, following the order of the condition table. The command checks all four grid resolutions and the achieved policy mortality against the [retained reference values](experiments/mechanisms/oracle_reference/), with absolute tolerance `1e-10`. It also checks concavity, improvement under grid refinement, and lower-bound ordering. The [verification results](experiments/mechanisms/oracle_bound_verification.json) record all five reproduced brackets. Calculations use float64 arithmetic. The reference is used for evaluation only.

### Verify the package and saved analysis

```bash
python tools/verify_package.py
python tools/finalize_study.py check
python tools/check_policy_weighted_bound.py
```

| Command | Checks |
|---|---|
| `verify_package.py` | Source parsing, matching runtime copies, fixed seeds, imports, and local documentation links |
| `finalize_study.py check` | Paired effects, confidence intervals, and Holm decisions reconstructed from saved outcomes |
| `check_policy_weighted_bound.py` | The estimation-error bound on 500 finite-memory examples |

The verification commands use saved outcomes and small verification examples without retraining the baselines.

To reconstruct the unified analysis from the retained algorithm and component tables:

```bash
python tools/finalize_study.py analyze
python tools/finalize_study.py check
```

## Baselines and external code

The [source manifest](third_party/SOURCES.csv) records upstream URLs, pinned revisions, and how each source is used. SL-MPI's fitting and control modules are project implementations built on established latent-variable estimation and finite-memory planning. External benchmark artifacts and the imported expectation-maximization (EM) routine are identified below.

<details>
<summary>Baseline methods, source papers, and implementation scope</summary>

| Method/material | Project files | Original source and implementation scope |
|---|---|---|
| SL-MPI | `code/main_model/` | Project latent-model, belief-memory, and mortality-control implementation. General EM and finite-state policy improvement are established methods. |
| Sepsis benchmark | `sepsis_core.py` | Public kernel/state definitions from [Kausik et al.](https://proceedings.mlr.press/v238/kausik24a.html) and the [off-policy repository](https://github.com/hetankevin/off-policy). The simulator originates from [Oberst and Sontag](https://proceedings.mlr.press/v97/oberst19a.html). Logging and evaluation utilities are project implementations. |
| BC / constant policy | `sepsis_core.py`, mortality baseline scripts | Behavior cloning (BC) and tuned constant actions serve as imitation and fixed-action controls. |
| FQI | `sepsis_core.py`, recurrent baseline scripts | Finite-state and recurrent fitted Q iteration (FQI), based on [Ernst et al.](https://www.jmlr.org/papers/v6/ernst05a.html). The original tree learner is not reproduced. |
| CQL | `sepsis_core.py`, `uc_latent.py`, `mortality_baselines.py` | Finite-state conservative Q-learning (CQL) updates and mortality variants inspired by [Kumar et al.](https://arxiv.org/abs/2006.04779). |
| RFQI | `sepsis_core.py`, `mortality_baselines.py` | Robust fitted Q iteration (RFQI) adaptation of [Bruns-Smith and Zhou](https://arxiv.org/abs/2302.00662). The source paper assumes a different confounder process, so the original guarantee does not automatically apply to the persistent-type benchmark. |
| KL-DRO / latent-KL | `baseline_comparison.py`, `mortality_baselines.py` | Distributionally robust optimization (DRO) with Kullback–Leibler (KL) constraints on transitions or type weights. [Robust-RL-Sum](https://github.com/Laixishi/Robust-RL-Sum) is an algorithm/source reference rather than a reproduced implementation. |
| Kausik EM | `kausik_em.py`, `run_official_uc_em.py` | Calls external `off-policy/mcmix/emalg.py`. Soft-prior, numerical-stability, and Numba-cache changes are documented in the wrapper. Not the whole [paper](https://proceedings.mlr.press/v238/kausik24a.html) pipeline. |
| Delphic | `delphic_world_models.py`, `run_delphic_variational.py` | Project variational-world and finite-horizon adaptation of [Pace et al.](https://arxiv.org/abs/2306.01157). |
| CAPS | `caps_mortality.py`, `constrained_baselines.py` | Finite-action Constraint-Adaptive Policy Switching (CAPS) from [Chemingui et al.](https://arxiv.org/abs/2412.18946), with [upstream code](https://github.com/yassineCh/CAPS). Matched CAPS shares the SL-MPI world, memory, and candidate library. The original continuous-action training workflow is not run. |
| Causal-DQN | `causal_dqn.py`, `mortality_neural.py` | Observed-history, discrete-action adaptation of the causal deep Q-network (DQN) method from [Li et al.](https://arxiv.org/abs/2510.21110), with [upstream code](https://github.com/CausalAILab/Confounding-Robust-Deep-Reinforcement-Learning). Evaluation uses Sepsis rather than the original Atari tasks. |
| CFQL-inspired | `baseline_comparison.py` and grid scripts | Finite-action comparator inspired by Causal Flow Q-Learning (CFQL) from [Li et al.](https://arxiv.org/abs/2602.02847), with [upstream code](https://github.com/CausalAILab/Causal-Flow-Q-Learning-for-Robust-Offline-Reinforcement-Learning). The project comparator omits the full continuous-action flow policy. |
| IQL / RNN-FQI | `three_recurrent.py`, `mortality_neural.py` | Project PyTorch implementations of implicit Q-learning (IQL) and FQI with a recurrent neural network (RNN). IQL reference [Kostrikov et al.](https://arxiv.org/abs/2110.06169) and [upstream code](https://github.com/ikostrikov/implicit_q_learning). |
| Sparse structure ideas | `sparse_transition_model.py` | Inspired by [BECAUSE](https://arxiv.org/abs/2407.10967). The project uses sparse structure selection and does not reproduce the BECAUSE bilinear identification algorithm or include a BECAUSE baseline. |
| Anchored controllers | Reference-policy control modules | Internal controls, including the return-focused sparse anchor. |
| Matched mechanism controls | `code/experiments/diagnostics/mechanism_controls.py` | Project-written single-type, response-only fitting, current-state controller, and deployment-filter controls isolate the effects of SL-MPI components. |

</details>

### Optional Kausik EM dependency

The Kausik adapter imports `off-policy/mcmix/emalg.py` from the pinned upstream checkout. Fetch the upstream repository before running the adapter:

```bash
mkdir -p runtime/sequential_insulin/vendor
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/hetankevin/off-policy.git \
  runtime/sequential_insulin/vendor/off-policy
git -C runtime/sequential_insulin/vendor/off-policy \
  checkout ed813bf0dd2e6504677cf0056ffd3acbf62f9000
```

The manifest's checkout paths identify optional external dependencies. Only the two benchmark LFS pointers are bundled under those paths. External copyright and license notices remain in the upstream checkout. Paper-inspired adaptations and imported code have separate scope descriptions in the table. An external dependency's license applies to that dependency.

### Reproduction scope

The standalone commands support main-model training, main-model and neural checkpoint evaluation, and statistical reconstruction. Baseline and ablation source is included for inspection. Running the full baseline study additionally requires the runners' saved fitting artifacts and configurations. The package does not provide a single command for retraining every baseline.
