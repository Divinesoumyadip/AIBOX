"""
Master training script.

Runs the complete ML pipeline in order:
  1. Fetch/assemble real source photographs
  2. Generate synthetic dataset from real photos
  3. Train Random Forest
  4. Train CNN (30 epochs)
  5. Run ablation study and tune fusion weights on validation set

Run from project root: python ml/train_all.py
"""

import subprocess
import sys
from pathlib import Path

TRAINING_DIR = Path(__file__).parent / "training"
EVAL_DIR     = Path(__file__).parent / "evaluation"


def run_script(script_path: Path, description: str) -> None:
    """Run a Python script and exit on failure."""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"{'='*60}")
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(script_path.parent),
    )
    if result.returncode != 0:
        print(f"\n❌ FAILED: {description}")
        sys.exit(result.returncode)
    print(f"✅ DONE: {description}")


def main() -> None:
    """Run full training pipeline."""
    print("ImageQC — Full ML Training Pipeline")
    print("Estimated time: 30-60 min on CPU, 10-15 min on GPU\n")

    run_script(TRAINING_DIR / "fetch_source_images.py",  "Fetch/assemble real source photographs")
    run_script(TRAINING_DIR / "generate_dataset.py",     "Generate synthetic dataset from real photos")
    run_script(TRAINING_DIR / "train_rf.py",             "Train Random Forest classifier")
    run_script(TRAINING_DIR / "train_cnn.py",            "Train CNN 30 epochs (PyTorch)")
    run_script(EVAL_DIR     / "ablation_study.py",       "Ablation study + tune fusion weights on val set")

    print("\n" + "="*60)
    print("✅ Full training pipeline complete!")
    print("Artifacts saved to: artifacts/")
    print("Start the API: cd backend && uvicorn main:app --reload")
    print("="*60)


if __name__ == "__main__":
    main()
