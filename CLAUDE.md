@AGENTS.md

# Claude Code‑specific instructions

## Before every coding session

### Always read
- `docs/P1_STATUS.md` — current P1 state, trusted baseline, unresolved issues, next task.
- `docs/P1_DECISIONS.md` — binding design decisions; do not reverse without approval.
- `constraints.md` — encoding, directory names, and ZIP structure rules are non‑negotiable.

### Read when training or comparing models
- `docs/P1_EXPERIMENTS.md` — all experiment records, trusted/untrusted markers.

### Do NOT modify
- `AGENTS.md` unless the user explicitly asks.
- Raw CSV data files under `线上阶段数据集/`.

## Claude Code / DeepSeek as implementation agent

1. **You implement and debug — you do not redesign.** The user owns model architecture, loss function, validation protocol, and feature engineering decisions.
2. **Do not unilaterally change** the model architecture, validation split, evaluation metric, or loss function.
3. **If a specification is ambiguous or conflicts with the code, stop and report.** Do not guess.
4. **Do not "fix" issues outside the task scope** (e.g., if asked to fix validation, do not also refactor features).
5. **Do not start long‑running training** (>1 minute GPU) without explicit user approval.
6. **Report after every logical chunk:** files changed, tests run, commands executed, unresolved issues.

## Stage completion checklist

After completing a logical stage:
1. Update `docs/P1_STATUS.md` with new progress, test results, and current stage.
2. If any training or benchmarking was done, update `docs/P1_EXPERIMENTS.md`.
3. If a long‑term design decision was made, update `docs/P1_DECISIONS.md`.
4. Run `git status` and commit all related changes.
5. Push to the current branch.

## Rules of engagement
1. **One stage at a time.** Do not jump ahead to later phases without approval.
2. **Do not start long‑running training** unless the user explicitly requests it.
3. **After every logical chunk of work** update `docs/P1_STATUS.md` (or create it if missing).
4. **Run existing tests after changes.** If `pytest` is configured, run it. If a smoke test exists, run it.
5. **Report what files you changed** and why, in plain language.
6. **Never modify raw CSV data files** under `线上阶段数据集/`.
7. **Never overwrite another agent's uncommitted work.** Check `git status` before starting.
8. **Major changes → new branch.** Use `git switch -c <descriptive-branch-name>`.
9. **After training**, log results to `docs/P1_EXPERIMENTS.md` with: commit hash, validation scheme, model, change description, MAPEAUC, and notes.

## Packaging & submission
- Problem 1 directory: `model/` (**lowercase** m).
- `results.csv` must be **UTF‑8‑SIG** (BOM). Source files must be **UTF‑8** (no BOM).
- ZIP must contain files at root level — no nested project folder.
- Use `tools/submit_pack.py` to build `submit.zip`; it runs validation checks automatically.

## Project layout (key directories)
```
Huawei_contest/
├── AGENTS.md              ← single source of truth (shared rules)
├── CLAUDE.md              ← this file (Claude‑specific, imports AGENTS.md)
├── constraints.md         ← hard constraints (encoding, dirs, ZIP)
├── schema.md              ← exact I/O formats
├── docs/                  ← contest docs + P1_STATUS / P1_EXPERIMENTS / P1_DECISIONS
├── p1_predict/            ← Problem 1: training (not submitted) + model/ (submitted)
├── p2_schedule/           ← Problem 2: C++ solver
├── tools/                 ← packaging & validation scripts
└── 线上阶段数据集/         ← competition data (do NOT modify)
```

## Python environment

All Python commands (training, inference, tests) must run inside the **`huawei_contest`** conda environment:

```bash
conda run -n huawei_contest python <script>.py
conda run -n huawei_contest python -m unittest <test_module>
```

| Package | Version | Notes |
|---|---|---|
| Python | 3.13.9 | conda env `huawei_contest` |
| PyTorch | 2.12.0 | CUDA 12.8; `conda run -n huawei_contest` required |
| NumPy | — | Only library available for submission inference |

The base conda environment does **not** have PyTorch installed — direct `python` / `pytest` invocations will fail with `ModuleNotFoundError: No module named 'torch'`.

## Hardware
| GPU | VRAM | CUDA | Driver |
|---|---|---|---|
| RTX 5080 | 16 GB | 13.2 | 595.97 |

Available for Problem 1 training (PyTorch). Inference is CPU‑only NumPy.
