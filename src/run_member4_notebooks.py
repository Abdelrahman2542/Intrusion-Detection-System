"""Execute member 4 notebooks locally with this Python interpreter, without Colab."""
import argparse
import os
from pathlib import Path
import sys
import time


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", choices=["all", "deep-learning", "svm"], default="all")
    parser.add_argument("--base-dir", type=Path, default=root,
                        help="Project data and artifact folder; defaults to this repository")
    args = parser.parse_args()

    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager

    base = args.base_dir.expanduser().resolve()
    if not (base / "models/preprocessor.joblib").is_file():
        parser.error(f"Shared preprocessor not found under {base}")
    temporary = root / ".tmp/member4"
    temporary.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "IDS_PROJECT_DIR": str(base), "PYTHONHASHSEED": "42",
        "MPLCONFIGDIR": str(temporary / "matplotlib"),
        "IPYTHONDIR": str(temporary / "ipython"),
        "JUPYTER_RUNTIME_DIR": str(temporary / "jupyter-runtime"),
        "TF_CPP_MIN_LOG_LEVEL": "2",
    })
    names = {"deep-learning": "05_deep_learning.ipynb", "svm": "07_svm.ipynb"}
    selected = list(names.values()) if args.notebook == "all" else [names[args.notebook]]
    print(f"Training member 4 models under {base}; active app aliases/config are preserved.", flush=True)
    # Sequential execution avoids concurrent updates to the shared member 4 CSV/metadata.
    for name in selected:
        path = root / "notebooks" / name
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]

        def progress(cell, cell_index, **kwargs):
            print(f"{name}: cell {cell_index + 1}/{len(notebook.cells)} ({cell.cell_type})", flush=True)

        started = time.perf_counter()
        client = NotebookClient(
            notebook, km=manager, timeout=3600,
            resources={"metadata": {"path": str(root)}}, on_cell_start=progress,
        )
        try:
            client.execute(env=env)
        except Exception:
            nbformat.write(notebook, temporary / f"failed-{name}")
            raise
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
        # Update source notebook only after every cell succeeds; models/CSV are saved per section.
        nbformat.write(notebook, path)
        print(f"Saved executed {name} ({time.perf_counter() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
