"""Execute notebooks 01-04 in order and save them with their outputs (about 15 minutes)."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NB = Path(__file__).resolve().parents[1] / "notebooks"
for path in sorted(NB.glob("0*.ipynb")):
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=3600, kernel_name="python3",
                   resources={"metadata": {"path": str(NB)}}).execute()
    nbformat.write(nb, path)
    print("executed", path.name)
