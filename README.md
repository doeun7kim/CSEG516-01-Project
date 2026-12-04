# CSEG516-01 Project

Structured Latent Mortality Policy Improvement (SL-MPI) for offline reinforcement learning under persistent unobserved confounding.

**Author:** 김도은 (20211168)
**Repository:** [doeun7kim/CSEG516-01-Project](https://github.com/doeun7kim/CSEG516-01-Project)

## Overview

Historical treatment choices can depend on a patient characteristic missing from the learning data. If that characteristic also affects outcomes, observed treatment groups can differ in underlying risk. SL-MPI fits a persistent latent patient model and learns a history-dependent policy that minimizes death probability over 20 treatment decisions.

The implementation combines:

1. Two latent patient groups fitted from complete observed trajectories.
2. Sparse transition predictors and validation-based selection of jointly modeled responses.
3. A finite-memory controller with 81 stored type-probability values.
4. Three backward policy-improvement passes using the joint distribution of patient type, memory, and observed state.

Policy improvement is monotone in the fixed fitted model under exact evaluation. Performance in the simulator also depends on estimation error.

### Main implementation

| Module | Responsibility |
|---|---|
| [patient_model.py](code/main_model/patient_model.py) | Assemble the fitted patient-model variants. |
| [sparse_transition_model.py](code/main_model/sparse_transition_model.py) | Select and fit sparse transition predictors. |
| [behavior_policy_model.py](code/main_model/behavior_policy_model.py) | Estimate the historical treatment-selection rule. |
| [initial_state_model.py](code/main_model/initial_state_model.py) | Estimate the initial patient-state distribution. |
| [belief_memory.py](code/main_model/belief_memory.py) | Represent and update finite belief memory. |
| [policy_improvement.py](code/main_model/policy_improvement.py) | Improve actions using joint occupancies. |
| [policy_construction.py](code/main_model/policy_construction.py) | Construct the mortality policy and component controls. |
| [policy_evaluation.py](code/main_model/policy_evaluation.py) | Compute outcomes by probability propagation. |

## Repository structure

```text
code/
  main_model/          Model fitting and mortality policy improvement
  baselines/           Project implementations and paper adaptations
  shared/              Simulator, latent models, and planning utilities
  experiments/         Experiment runners and component controls
runtime/
  sequential_insulin/
    scripts/           Executable copies preserving module import paths
tools/
  reproduce.py         Prepare data, train, and evaluate
  verify_package.py    Verify sources, seeds, and local links
  finalize_study.py    Reconstruct and check paired statistical results
  check_policy_weighted_bound.py
experiments/
  final/               Unified comparison results and analysis design
  reliability/         Individual learning-seed outcomes
  mechanisms/          Component and matched-fitting-size outcomes
checkpoints/           One retained main-model example
third_party/
  SOURCES.csv          Upstream URLs, revisions, and implementation scope

```

The corresponding Python files in `code/` and `runtime/` have identical contents. Keep both copies synchronized when modifying a module. The training command imports runtime copies.

## Installation

Use Python 3.10. The verified environment uses NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, scikit-learn 1.7.2, and PyTorch 2.5.1.

```bash
git clone https://github.com/doeun7kim/CSEG516-01-Project.git
cd CSEG516-01-Project
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

```

SL-MPI uses NumPy/SciPy CPU operations. Main-model reproduction was checked with two CPU threads and 16 GB of allocated memory. Neural baselines use PyTorch with a compatible GPU/CUDA installation.

## Benchmark and data preparation

The public Sepsis artifacts come from [Kausik et al.](https://proceedings.mlr.press/v238/kausik24a.html), based on the simulator of [Oberst and Sontag](https://proceedings.mlr.press/v97/oberst19a.html). No account approval is required.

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

```bash
python tools/reproduce.py prepare

```

The command downloads the two pinned upstream objects, checks their SHA-256 digests and sizes against the included Git LFS pointers, and creates:

```text
runtime/sequential_insulin/data/processed/sepsis_source.npz

```

The transition array has shape `(2, 8, 720, 720)`. Exact policy evaluation is relative to this released numerical kernel. This is a synthetic benchmark.

Preparation preserves the released arrays. Logged episodes start in nonterminal states. The learner receives observed states, treatments, responses, rewards, and episode boundaries. Hidden labels and true transitions are reserved for generation and evaluation.

## Quick evaluation

The repository includes one checkpoint for profile `main`, `rho=0`, dataset ID `8101`.

```bash
python tools/reproduce.py evaluate \
  --profile main --rho 0 --seed 8101 --verify-saved

```

Expected aggregate outcomes:

```text
mortality:    0.006610374011816331
discharge:    0.0
unresolved:   0.9933896259881837
return:      -0.006610374011816331
matches_saved_result: true

```

The [example checkpoint](checkpoints/final_confirmation/main/shock_0/seed_8101/mortality_policies/main) contains fitted parameters, the action table, configuration, and integrity digests. Other conditions can be trained with the commands below.

## Training

```bash
python tools/reproduce.py train \
  --profile main --rho 0 --seed 8101 --episodes 20000

```

The model uses a 16,000/4,000 episode training/validation split. It selects structure by observed validation likelihood and refits the selected structured model on all 20,000 episodes.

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

Default training output:

```text
runtime/sequential_insulin/results/reproduction/main/shock_0/seed_8101/
  world.joblib
  policies.npz
  frozen.json
  training.json

```

Evaluate the trained controller:

```bash
python tools/reproduce.py evaluate \
  --profile main --rho 0 --seed 8101 \
  --checkpoint runtime/sequential_insulin/results/reproduction/main/shock_0/seed_8101 \
  --verify-saved

```

Use `--data PATH` for another prepared benchmark file and `--output PATH` for a separate training directory. A nonempty training directory is protected against overwriting. Smaller `--episodes` values are exploratory and do not reproduce the fixed study.

### Conditions

| Profile | Joint next-state transformation | rho |
|---|---|---|
| main | Shift heart rate and blood pressure together | 0, 0.1, 0.3 |
| external | Flip oxygen and shift glucose together | 0.1, 0.3 |

`rho` is the probability of applying the joint transformation. Confounding and action coverage stay fixed. The external profile is a second mechanism family within the same simulator.

```bash
python tools/reproduce.py train \
  --profile external --rho 0.1 --seed 8401 --episodes 20000

```

### Dataset and learning seeds

Each condition uses 20 independent datasets and three learning seeds per dataset. HR/BP dataset IDs are 8101–8120. Oxygen/glucose IDs are 8401–8420.

For dataset ID s, the data-generation seed is 1000s+1. Learning roots are s, s+100000, and s+200000. For example:

```bash
python tools/reproduce.py train \
  --profile main --rho 0 --seed 8101 --learning-seed 108101 --episodes 20000

```

Changing the learning root preserves the generated patient records. A different root adds a `learning_<root>/` directory to the default output path.

## Results and statistical verification

The fixed design is in [experiments/final/design.json](experiments/final/design.json). Outcomes are averaged over the three learning repetitions within each dataset before inference.

- 175 comparisons cover 35 configured comparators across five conditions.
- 65 comparisons cover component variants.
- 20 comparisons cover matched fitting size.
- All 260 paired tests use a single Holm family with threshold 0.00625.
- Pointwise 95% Student-t intervals use the 20 independent dataset means.
- Saved sensitivity results include paired cluster bootstrap, sign-flip, and Wilcoxon tests.

SL-MPI meets the mortality-advantage criterion in 168 of 175 algorithm comparisons. Seven remain inconclusive. No comparison shows significantly higher SL-MPI mortality under the same rule. Lower mortality can accompany lower discharge and more unresolved episodes.

The 35 configurations include adapted algorithms, objective variants, and internal controls. They are not 35 independent paper implementations.

```bash
python tools/verify_package.py
python tools/finalize_study.py check
python tools/check_policy_weighted_bound.py

```

The statistical check reconstructs every paired effect, interval, and Holm decision from the saved dataset outcomes. The bound check evaluates 500 finite-memory examples. These checks do not retrain baselines.

To reconstruct the unified analysis from the retained algorithm and component tables:

```bash
python tools/finalize_study.py analyze
python tools/finalize_study.py check

```

## Baselines and external code

| Method/material | Project files | Original source and implementation scope |
|---|---|---|
| SL-MPI | `code/main_model/` | Project latent-model, belief-memory, and mortality-control implementation. General EM and finite-state policy improvement are established methods. |
| Sepsis benchmark | `sepsis_core.py` | Public kernel/state definitions from [Kausik et al.](https://proceedings.mlr.press/v238/kausik24a.html), [off-policy code](https://github.com/hetankevin/off-policy); simulator origin [Oberst and Sontag](https://proceedings.mlr.press/v97/oberst19a.html). Project logging and evaluation utilities. |
| BC / constant policy | `sepsis_core.py`, mortality baseline scripts | Behavior cloning and tuned constant actions are control procedures, not new-paper reproductions. |
| FQI | `sepsis_core.py`, recurrent baseline scripts | Finite-state/recurrent fitted Q iteration; foundational reference [Ernst et al.](https://www.jmlr.org/papers/v6/ernst05a.html). The original tree learner is not reproduced. |
| CQL | `sepsis_core.py`, `uc_latent.py`, `mortality_baselines.py` | Finite-state penalized updates and mortality variants inspired by [Kumar et al.](https://arxiv.org/abs/2006.04779). |
| RFQI | `sepsis_core.py`, `mortality_baselines.py` | Robust Bellman adaptation of [Bruns-Smith and Zhou](https://arxiv.org/abs/2302.00662). Their confounder assumptions differ from persistent confounding; their guarantees are not transferred automatically. |
| KL-DRO / latent-KL | `baseline_comparison.py`, `mortality_baselines.py` | Finite-state KL-robust controls; [Robust-RL-Sum](https://github.com/Laixishi/Robust-RL-Sum) is an algorithm/source reference, not a native pipeline reproduction. |
| Kausik EM | `kausik_em.py`, `run_official_uc_em.py` | Calls external `off-policy/mcmix/emalg.py`. Soft-prior, numerical-stability, and Numba-cache changes are documented in the wrapper. Not the whole [paper](https://proceedings.mlr.press/v238/kausik24a.html) pipeline. |
| Delphic | `delphic_world_models.py`, `run_delphic_variational.py` | Project variational-world and finite-horizon adaptation of [Pace et al.](https://arxiv.org/abs/2306.01157). |
| CAPS | `caps_mortality.py`, `constrained_baselines.py` | Finite-action switching from [Chemingui et al.](https://arxiv.org/abs/2412.18946); [code](https://github.com/yassineCh/CAPS). The native continuous-action DSRL pipeline is not run. Matched CAPS shares the SL-MPI world, memory, and candidate library. |
| Causal-DQN | `causal_dqn.py`, `mortality_neural.py` | Observed-history/discrete-action adaptation of [Li et al.](https://arxiv.org/abs/2510.21110); [code](https://github.com/CausalAILab/Confounding-Robust-Deep-Reinforcement-Learning). Not an Atari reproduction. |
| CFQL-inspired | `baseline_comparison.py` and grid scripts | Finite-action comparator inspired by [Li et al.](https://arxiv.org/abs/2602.02847); [code](https://github.com/CausalAILab/Causal-Flow-Q-Learning-for-Robust-Offline-Reinforcement-Learning). Does not implement the full continuous-action flow policy. |
| IQL / RNN-FQI | `three_recurrent.py`, `mortality_neural.py` | Project PyTorch recurrent implementations; IQL reference [Kostrikov et al.](https://arxiv.org/abs/2110.06169), [code](https://github.com/ikostrikov/implicit_q_learning). |
| Sparse structure ideas | `sparse_transition_model.py` | Inspiration from [BECAUSE](https://arxiv.org/abs/2407.10967); no reproduction of its bilinear identification algorithm and no final BECAUSE baseline. |
| Anchored controllers | Reference-policy control modules | Internal controls, including the return-focused sparse anchor. |
| Matched mechanism controls | `code/experiments/diagnostics/mechanism_controls.py` | Project-written single-type, response-only fitting, current-state controller, and deployment-filter controls. These are diagnostics of SL-MPI components. |

[third_party/SOURCES.csv](third_party/SOURCES.csv) records upstream URLs, revisions, and use. Its checkout paths identify optional external dependencies. Only the two benchmark Git LFS pointers are bundled under those paths.

The Kausik adapter requires the pinned upstream EM code:

```bash
mkdir -p runtime/sequential_insulin/vendor
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/hetankevin/off-policy.git \
  runtime/sequential_insulin/vendor/off-policy
git -C runtime/sequential_insulin/vendor/off-policy \
  checkout ed813bf0dd2e6504677cf0056ffd3acbf62f9000

```

External copyright and license notices remain in the upstream checkout. Paper-inspired adaptations are distinguished from imported code in the table. No project-wide license is inferred from an external dependency's license.

The supported standalone workflow covers main-model training, checkpoint evaluation, and statistical reconstruction. Baseline and ablation source is included for inspection. The archived full-study runners additionally require their saved fitting artifacts and configurations. Full baseline retraining is not a one-command workflow from this package.

## Troubleshooting

| Issue | Resolution |
|---|---|
| Missing benchmark | Run data preparation or pass the prepared file with --data. |
| Existing output directory | Choose a new --output path. |
| Missing checkpoint | Train the requested condition or pass --checkpoint explicitly. |
| Checkpoint integrity failure | Restore the matching world, policy, and metadata files. |
| Saved-result mismatch | Check profile, rho, dataset ID, horizon, policy name, and checkpoint. |
| Missing external EM module | Fetch the pinned dependency using the commands above. |
