# LipFD reproduction: how to run it again

Report: `REPORT.docx` / `REPORT.md`.

On Google Drive (`MyDrive/lipfd/`): `files/` (checkpoint and validation set), `results/` (scores), `code/` (scripts).

Run from this folder on the Mac:

```bash
export SSL_CERT_FILE=$(python3 -m certifi)
colab new -s lipfd --gpu T4
colab drivemount -s lipfd
colab upload -s lipfd scripts/lipfd_eval.py /content/lipfd_eval.py
colab exec -s lipfd -f scripts/setup_colab.py --timeout 1500
echo '!cd /content/LipFD && python -u /content/lipfd_eval.py' | colab exec -s lipfd --timeout 1800
colab stop -s lipfd
```

Finished conditions are skipped because their score files are already on Drive.
To run one again, delete its file in `MyDrive/lipfd/results/`.

Recompute tables and figures on the Mac (needs numpy, scikit-learn, matplotlib): `python scripts/analyze.py`.
`LipFD_colab.ipynb` is the earlier Stage 1 notebook; the scripts above replace it.

## Credits

`repo_src/` is the authors' code from https://github.com/AaronComo/LipFD (commit 3ed140a), unmodified.
`code/` is a working copy with the fixes listed in `CHANGELOG_FIXES.md`.
Paper: Liu et al., "Lips Are Lying", NeurIPS 2024, arXiv:2401.15668.
