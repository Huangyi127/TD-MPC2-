# Third-party code and attribution

This project uses the official [TD-MPC2 implementation](https://github.com/nicklashansen/tdmpc2), Copyright (c) Nicklas Hansen (2023), under its MIT License. The exact revision is recorded in `upstream.json`. `scripts/bootstrap_upstream.py` downloads the repository with its original `LICENSE`; the network, losses, optimizer updates, planner and replay implementation are imported without modifications.

Meta-World is provided by the [Farama Foundation](https://github.com/Farama-Foundation/Metaworld) under its MIT License. MuJoCo and all other installed dependencies retain their own licenses. The repository-level Apache-2.0 license does not relicense any upstream work.

The project-specific work consists of the Coffee Push V3 interface, experiment configuration, training orchestration, local logging, paired evaluation, plotting and documentation. Neither successful training nor real-robot deployment is implied by the presence of this code.

When distributing upstream code or binaries, preserve their notices and license files. No upstream source is copied into Git history here; the downloaded checkout is ignored and reproducible from its pinned revision.
