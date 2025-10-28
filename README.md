# LLM Chat (LLM)

Short instructions to set up and run the chatbot project in this folder.

## What this repo contains
- Source code to run a local LLM-based chat (entrypoint: `Interface.py`).
- A `chat` virtual environment is used locally (excluded from git by `.gitignore`).
- Dependency list is in `requirements1.txt` (edit or freeze to `requirements.txt` after you validate the environment).

## Prerequisites
- Python 3.10 (recommended to match the original venv). Use the system Python or WSL Python.
- Git for version control.
- (Optional) GPU + CUDA if you plan to run quantized models locally — follow PyTorch installation instructions for the correct CUDA wheel for your system.

## Quick setup (PowerShell)
```powershell
# from repo root
Set-Location -Path 'C:\Users\Karan Joshi\Desktop\code\Python\LLM'

# create venv named 'chat' (only do this if you don't already have the venv)
python -m venv chat

# activate
.\chat\Scripts\Activate.ps1

# install PyTorch first (see https://pytorch.org/get-started/locally/ for the correct command for CUDA)
# Example (CPU-only):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# then install the project requirements (adjust file if you finalized requirements.txt)
pip install -r requirements1.txt
```

## Quick setup (WSL / Bash)
```bash
# from repo root under WSL
cd /mnt/c/Users/Karan\ Joshi/Desktop/code/Python/LLM

# create venv
python3 -m venv chat
source chat/bin/activate

# install PyTorch first (use the appropriate wheel / index from https://pytorch.org)
# Example (CUDA 12.1 wheel installation may differ):
# pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision

# install other deps
pip install -r requirements1.txt
```

Notes on PyTorch / bitsandbytes compatibility
- For GPU quantized inference, `bitsandbytes` and `torch` versions must match. If you keep `torch==2.1.0+cu121`, consider a bitsandbytes version compatible with it (e.g., `bitsandbytes==0.42.0`) or upgrade torch to a version required by newer `bitsandbytes` releases. Install torch first, then bitsandbytes.

## Run the chatbot
```bash
# Activate the venv and run
source chat/bin/activate   # (WSL)
# or in PowerShell: .\chat\Scripts\Activate.ps1
python Interface.py
```

## Git & GitHub
- This repo excludes virtualenvs and large model files via `.gitignore`.
- Recommended workflow:
  - Keep code and small scripts in git.
  - Keep large models out of git. Use Git LFS if you must store large binaries in the repo.

Enable Git LFS (optional) and track model files:
```bash
git lfs install
git lfs track "*.gguf" "*.safetensors" "*.pth" "*.pt" "*.bin" "faiss_index_file/*"
git add .gitattributes
git commit -m "chore: track large model artifacts with Git LFS"
git push
```

## Freeze dependencies (after you confirm everything works)
```bash
source chat/bin/activate
pip freeze > requirements.txt
git add requirements.txt
git commit -m "chore: add pinned requirements.txt"
git push
```

## Where to store model files
- Recommended: host weights on Hugging Face Hub, S3, or a local folder outside of git and load them at runtime (update `Interface.py` to point to the path or HF repo).

## Troubleshooting tips
- If `gh` is not found when creating a GitHub repo, install the GitHub CLI or create the repo via the web UI and add `origin` manually.
- If pip fails with dependency conflicts, try installing PyTorch first, then other dependencies. Use a clean venv and install heavy binary packages individually.

## Contact / Next steps
- After you validate a working environment, run `pip freeze > requirements.txt` and commit it. If you want, I can (a) enable Git LFS for you, (b) create a small GitHub Actions workflow for tests, or (c) help finalize a safe `requirements.txt` pinned file.

---
Small README with the essentials to get you started. Keep model files out of git unless you intend to use LFS.