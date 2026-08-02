# Chronos

Chronos is a local engineering-memory daemon that watches a Git project and
records high-signal development evidence for later retrieval.

## Installation

From the Chronos repository, install the CLI in editable mode:

```bash
pip install -e .
```

## Usage

Open any Git project and start Chronos from its root (or a subdirectory):

```bash
cd any-project
chronos run
```

Chronos detects the repository, loads or creates its local `.chronos` state,
and starts watching the project. Stop the daemon with `Ctrl+C`.

Chronos records high-signal engineering activity while leaving generated local
runtime state outside its autonomous source-control commits.

For autonomous summaries and memory extraction, start the daemon from a shell
that has one supported provider API key configured.
