@AGENTS.md

# Claude Code‑specific instructions

## Before every coding session
- Read `docs/P1_STATUS.md` for current project state (if it exists).
- Read `constraints.md` — encoding, directory names, and ZIP structure rules are non‑negotiable.
- Do **not** modify `AGENTS.md` unless the user explicitly asks.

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

## Hardware
| GPU | VRAM | CUDA | Driver |
|---|---|---|---|
| RTX 5080 | 16 GB | 13.2 | 595.97 |

Available for Problem 1 training (PyTorch). Inference is CPU‑only NumPy.
