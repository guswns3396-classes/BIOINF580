# BIOINF 580 Final Project: Student Package

Contents
- `Final_Project_YourUniqueName.ipynb`: assignment, starter code, evaluation functions. Rename it with your unique name.
- `predict_template.py`: copy to `predict.py` and fill in.
- `requirements.txt`: replace with your own package versions.

What to submit: one zip, `Final_Project_YourUniqueName.zip`, containing
1. `Final_Project_YourUniqueName.ipynb` (run top to bottom, outputs visible, both reports and the AI use statement written)
2. `predict.py`
3. `weights/` (your final saved models)
4. `requirements.txt`

Before submitting
- Restart the kernel and run all cells.
- Run `check_submission()` at the end of the notebook. A function that errors or returns the wrong shape scores 0 performance points for that task.
- Do not include data files (PTB-XL, DermaMNIST-C, or the cache file `ptbxl_leadI_100hz.npz`).

Data (downloaded by the notebook)
- Task 1: PTB-XL v1.0.3, 100 Hz files (about 1 GB)
- Task 2: DermaMNIST-C, 224 x 224 (about 1.1 GB)
A GPU is strongly recommended for Task 2.
