"""VS Code entry: run a small pipeline check before any long experiment."""

from train import main

if __name__ == "__main__":
    main(default_config="smoke.yaml")
