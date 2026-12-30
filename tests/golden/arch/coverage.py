"""Which golden file covers which arch deployment: writes coverage.tsv from the recorded files (README.md here).

    uv run python tests/golden/arch/coverage.py

One row per preset and deployment.
"""

import json
from pathlib import Path

import pyarrow

HERE = Path(__file__).resolve().parent


def read(path: Path) -> dict:
    with pyarrow.input_stream(str(path), compression="zstd") as stream:
        return json.loads(stream.read())


def compared(golden: dict, name: str) -> tuple[str, int]:
    """How a deployment is compared, and the number of batches it runs."""
    answers = golden["answers"]
    # A variant can extend the base deployment name with another parameter.
    # Count each batch only for the most specific matching deployment.
    prefix = f"{name} "
    variants = tuple(f"{other} " for other in golden["built"] if other.startswith(prefix))
    batches = sum(
        context.startswith(prefix) and not context.startswith(variants)
        for context in golden["evaluations"]
    )
    if f"{name} priced" not in answers:
        return "not built", 0
    return "priced" if answers[f"{name} priced"] else "structure only: profile.db lacks rows", batches


def main() -> None:
    lines = ["preset\tdeployment\tgolden file\tcompared\tbatches"]
    files = {path.stem.removesuffix(".json"): read(path) for path in (HERE / "deployments").glob("*.zst")}
    listed = json.loads((HERE / "deployments.json").read_text())["deployments"]
    for name, deployment in listed.items():
        tag = deployment["arch"]["type"]
        how, batches = compared(files[tag], name)
        if how == "not built":
            how += ": its capture is not published"
        lines += [f"{preset}\t{name}\tdeployments/{tag}\t{how}\t{batches}" for preset in deployment["presets"]]
    (HERE / "coverage.tsv").write_text("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} rows")


if __name__ == "__main__":
    main()
