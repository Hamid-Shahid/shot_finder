import os
from pathlib import Path

# Keeps Hugging Face's own files inside the project instead of the home folder.
# It has to be set before any AI library is imported.
os.environ.setdefault(
    "HF_HOME", str(Path(__file__).resolve().parents[2] / "data" / "models" / ".huggingface")
)
