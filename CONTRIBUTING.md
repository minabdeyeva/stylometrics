# Repository workflow

The course document `Работа с GitHub.docx` defines GitHub Flow:

1. `main` is the working branch. Create a short topic branch from it for each
   change (for example `add-xlsx-export` or `feature/docker`).
2. `exam-base` is the empty starting point and must stay empty. Do not add
   code to it and do not merge PRs into it.
3. Before a PR, pull the latest `main`, push your topic branch, and open a PR
   **into `main`**. The description must state what changed, which commands
   were run and the result.
4. Request a reviewer from the team. Do not merge before `Approve`; address
   review comments in the same branch.
5. Before submission, merge approved PRs into `main`, create `submission` from
   the final `main` commit, and open the final PR `submission -> exam-base`.
   Leave that PR open and do not modify `submission` afterwards.

Run before every commit:

```bash
make check   # lint + format + pre-commit + unit tests
make test    # unit + integration tests (needs downloaded models)
```

Install: `make install` (or `uv sync --locked --extra dev`, then the spaCy model
and `python scripts/download_resources.py`; see README).
