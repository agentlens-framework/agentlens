# Source snapshot for edit-location agreement

These files are copies of source files from the open-source projects behind the AgentLens-Bench tasks (astropy, django, matplotlib, seaborn, flask, requests, xarray, pylint, scikit-learn, sphinx, sympy). Each one is taken at its task's SWE-bench Verified base commit.

- **Layout:** `<task_id>/<path in the repository>`
- **Base commits:** `manifest.json` lists each task's repository and base commit.
- **Purpose:** [`edits.py`](../../edits.py) uses them to find the function each edit falls in. Only files that baseline runs edited are included.
- **Regenerating:** `python leaderboard/fetch_sources.py`
- **Licences:** each file remains under its project's licence.
