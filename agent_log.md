# Agent log (Homework 2, LipFD)

Agent: Claude Code, running in the Claude desktop app, with Claude in Chrome for browser work in Colab. Models: Claude Haiku 5.5 did the Session 1 work below; the session then switched to Claude Sonnet 5.5, at the final handover of Session 1.

## Session 1: Stage 1 preparation (2026-12-11)
- **Task given (user):** read the Stage brief; create the project folder; patch `validate.py` (fixes #4, #5) keeping the original; build a Colab notebook for Stage 1 only; stop and wait for the user's numbers before Stage 2.
- **Done by the agent:**
  - Cloned the authors' repo (commit 3ed140a) to `repo_src/`. Copied it to `code/`.
  - Read `validate.py` and `data/datasets.py`. Confirmed: label 1 = fake (positive class); AP computed on 0/1 predictions; confusion-matrix unpacking wrong.
  - Patched `code/validate.py`. Kept `code/validate_orig.py`.
  - Tested the metric code on a 5-sample hand-made case (`checks/test_metrics_fix.py`). Original gave FPR 0.5000 / FNR 0.3333; hand computation and patched code give FPR 0.3333 / FNR 0.5000.
  - Built `LipFD_colab.ipynb` (Stage 1). It checks the GPU, Drive, the checkpoint and dataset counts; writes the original and patched validate files; runs both; saves logs and a CSV to Drive.
- **Wrong turns / corrections:**
  - In the browser, the first click opened the wrong example notebook (read-only, nothing changed). Corrected by reloading the Colab home page and clicking the right notebook.
  - A leftover Playwright browser process held a profile lock; the agent closed that process (its own, started earlier) before retrying.
- **Where the user intervened:**
  - Installed Node.js and Playwright (the agent could not install system software or enter passwords).
  - Connected the Claude in Chrome extension in their own Chrome, where they are signed in to Colab.
- **Not yet done:** Stage 1 numbers (the user runs the notebook on a T4 and pastes the output). Stage 2 onward.

## Session 2: Stage 1 run and switch to the Colab CLI (2026-12-11)
- User asked how the browser control works and suggested the Colab CLI to save tokens. Agent switched.
- CLI could not connect (Python certificate bundle missing); fixed by setting SSL_CERT_FILE to certifi's bundle.
- First run failed: the validation archive has a top-level `val/` folder. Extraction path fixed.
- User stopped the second run (no visible progress) and asked for a clear plan. Agent terminated the session, asked a planning agent for advice, and proposed a 5-step plan. User approved.

## Session 3: experiments and report (2026-12-11)
- Agent read the paper (helper agent), wrote `setup_colab.py`, `lipfd_eval.py`, `analyze.py`.
- Self-check confirmed the evaluation input tensors equal the authors' dataset class.
- Drive approval by the user (needed several tries because of the terminal key press).
- Ran 15 conditions on a T4. Automatic script downloaded results and terminated the session.
- Main result: accuracy 95.30 vs paper 95.27. Extra experiment: swapping audio changes accuracy only to 93.39.
- Wrote REPORT.md and REPORT.docx. Retraining (ablations, backbone) was not done.
- Compute: balance 199.75 -> 197.16 units over all attempts.
