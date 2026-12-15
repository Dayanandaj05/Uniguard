# UniGuard Offline & Engineering Rules

These rules are binding for all development, scripts, tests, and AI assistance on this repository:

- **(a) No web browsing, no new downloads without asking:** Internet bandwidth is strictly limited (~2 GB total). Do not browse the web or install/download any package, weight, or dataset not explicitly approved.
- **(b) Never write inside `data_root`:** The external dataset drive (`data/`) is NTFS and mounted read-only on macOS. All caches, checkpoints, weights, Hugging Face caches, logs, and outputs must live on the Mac internal disk. Startup path validation must raise a clear error if `cache_dir` or any output path resolves inside `data_root`.
- **(c) Tests use `pytest` `tmp_path` and SYNTHETIC data only:** Unit and integration tests must never require the external dataset drive to be mounted and must never modify real project directories.
- **(d) Keep synthetic data out of `outputs/results/`:** Nothing produced from synthetic data may be written to `outputs/results/`. Real result files written to `outputs/results/` must include a `"data_source"` field identifying the dataset/split used.
- **(e) No hard-coded metrics anywhere:** Never invent, estimate, or hard-code performance numbers. Every reported metric must come from a script output file.
- **(f) Show real command output:** Always report exact commands run and their real terminal output, including full errors if something fails.
- **(g) Clean, viva-ready code:** Keep modules small and single-purpose, include type hints and docstrings, and add concise comments explaining non-obvious design choices.

