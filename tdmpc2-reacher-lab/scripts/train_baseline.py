"""VS Code entry: 300k-step baseline; run only after train_smoke.py succeeds."""

from train import main

if __name__ == "__main__":
    main(default_config="baseline.yaml")
