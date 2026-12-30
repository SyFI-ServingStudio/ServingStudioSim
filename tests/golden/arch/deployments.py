"""List every arch deployment a tracked preset uses, for the golden tests (README.md here).

    uv run python tests/golden/arch/deployments.py          # write deployments.json
    uv run python tests/golden/arch/deployments.py --check  # is it up to date?

Reads `presets/`: the run and prediction configs, the public and public_sim presets with every member, and the simulation of
every alignment case. Needs the simulator binary (for its schema) and the Hugging Face captures the presets name.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from launcher.__main__ import expand_preset  # noqa: E402
from launcher.alignment_campaign.check import capture_stand_in, host_for  # noqa: E402
from launcher.alignment_campaign.pack import load_pack  # noqa: E402
from launcher.alignment_campaign.render import case_documents  # noqa: E402
from launcher.corpus import resolve_hf_references  # noqa: E402
from launcher.exec import binary_path  # noqa: E402
from launcher.schema.expand import normalize_arch  # noqa: E402
from launcher.schema.loader import schema_from_dict  # noqa: E402
from public_api import preset as public_preset  # noqa: E402
from public_api import sim_preset  # noqa: E402
from public_api.sources import introspect  # noqa: E402

PRESETS = ROOT / "presets"
LISTED = Path(__file__).with_name("deployments.json")
# A file of the workload dataset in the local cache.
CACHED = re.compile(r".*/datasets--UW-SyFI--servingstudio-workload/snapshots/(\w+)/(.+)")

# What a worker's params limit a rank's share of a step to.
WORKER_LIMITS = ("max_batch_tokens", "max_num_seqs", "pd_decode_rank_cap")


def portable(value):
    """A file as every machine names it: by dataset reference, or relative to the repository."""
    if not isinstance(value, str):
        return value
    if cached := CACHED.fullmatch(value):
        return f"hf://datasets/UW-SyFI/servingstudio-workload@{cached[1]}/{cached[2]}"
    return value.removeprefix(f"{ROOT}/")


class Deployments:
    def __init__(self) -> None:
        document = introspect(binary_path("release"), ["list-params"])
        self.registry = schema_from_dict(document)
        providers = document["providers"]["arch"]
        self.defaults = {
            tag: {
                p["name"]: p["default"]
                for p in document["arch_common"] + spec["params"] + spec.get("worker_inputs", [])
                if "default" in p
            }
            for contract in providers.values()
            for tag, spec in contract.items()
        }
        self.found: dict[str, dict] = {}

    def add(self, source: str, gpu: str, arch: dict, backends: dict | None = None, worker: dict | None = None) -> None:
        arch = {name: portable(value) for name, value in arch.items()}
        # Goldens build standalone selectors for the same limits as each run.
        if worker:
            # Field order also determines the names of the existing golden cases.
            # Keep the sizing inputs beside the other shape parameters.
            bound = self.registry.prediction_arch(arch, worker)
            added = {k: v for k, v in bound.items() if k not in arch}
            if added and "model_config" in arch:
                keys = list(arch)
                at = keys.index("model_config")
                if "max_num_batched_tokens" in added:
                    before = ("fp8", "cudagraph_capture_sizes")
                    at = max((i + 1 for i, k in enumerate(keys) if k in before), default=at)
                keys[at:at] = added
                arch = {k: bound[k] for k in keys}
            else:
                arch = bound
        defaults = self.defaults[arch["type"]]
        kept = {name: value for name, value in arch.items() if defaults.get(name) != value}
        deployment = {"gpu": gpu, "arch": kept}
        if backends:
            # The keys start with the name the deployment gives its model.
            deployment["backends"] = backends
        entry = self.found.setdefault(json.dumps(deployment, sort_keys=True), {**deployment, "workers": [], "presets": set()})
        entry["presets"].add(source)
        if worker:
            entry["workers"].append(worker)

    def add_run(self, source: str, run: dict) -> None:
        for role, pool in run["pools"].items():
            for group in pool["groups"]:
                self.add(source, group["gpu"], group["arch"], (run.get("backends") or {}).get(role), group["worker"])

    def add_run_config(self, source: str, config: dict) -> None:
        config.pop("analyze_subjects", None)
        for run in expand_preset(config, self.registry, str(PRESETS / source)):
            self.add_run(source, run)

    def add_config(self, path: Path) -> None:
        source = str(path.relative_to(PRESETS))
        config = yaml.safe_load(path.read_text())
        if isinstance(config, dict) and "deployment" in config:
            self.add_run_config(source, config)
        elif isinstance(config, dict) and "arch" in config:
            for arch in config["arch"].values():
                self.add(source, config["gpu"], normalize_arch(resolve_hf_references(arch), self.registry))
        # Anything else lists cases, backends or a trace's provenance.

    def add_public(self) -> None:
        archs = {}
        for path in public_preset.preset_paths():
            source = str(path.relative_to(PRESETS))
            members = public_preset.members(public_preset.load(path), self.registry)
            archs[path.parent.name, path.stem] = members
            for member in members:
                self.add(source, member["gpu"], resolve_hf_references(member["arch"]))
        for path in sim_preset.sim_preset_paths():
            source = str(path.relative_to(PRESETS))
            for member in sim_preset.members(sim_preset.load(path)):
                for pool in member["pools"].values():
                    for arch in archs[path.parent.name, pool["arch_preset"]]:
                        if all(arch["labels"][name] == value for name, value in pool["arch_params"].items()):
                            self.add(source, arch["gpu"], resolve_hf_references(arch["arch"]), worker=pool["worker"])

    def add_alignment(self) -> None:
        for campaign in sorted((PRESETS / "alignment").glob("*/campaign.yaml")):
            pack = load_pack(campaign.parent)
            for case in pack.cases:
                with tempfile.TemporaryDirectory() as scratch:
                    documents = case_documents(pack, capture_stand_in(pack, case), host_for(pack, None), Path(scratch), ROOT)
                for document in documents.values():
                    if "deployment" in document:
                        self.add_run_config(str(campaign.parent.relative_to(PRESETS)), document)

    def document(self) -> dict:
        """The deployments by arch type, each named by the params that tell it apart from the others of its type."""
        lists: dict[str, str] = {}
        by_type: dict[str, list[dict]] = {}
        for _, entry in sorted(self.found.items()):
            sizes = entry["arch"].get("cudagraph_capture_sizes")
            if sizes:
                key = json.dumps(sizes)
                lists.setdefault(key, f"up_to_{max(sizes)}_{len(sizes)}_sizes")
                entry["arch"] = {**entry["arch"], "cudagraph_capture_sizes": lists[key]}
            by_type.setdefault(entry["arch"]["type"], []).append(entry)
        named = {}
        for tag, entries in sorted(by_type.items()):
            flat = [
                {"gpu": entry["gpu"], **entry["arch"],
                 **({"backends": next(iter(entry["backends"])).split(".")[0]} if "backends" in entry else {})}
                for entry in entries
            ]
            names = [name for name in dict.fromkeys(name for params in flat for name in params) if len({json.dumps(params.get(name)) for params in flat}) > 1]
            for entry, params in zip(entries, flat, strict=True):
                label = " ".join(f"{name}={short(params[name])}" for name in names if name in params) or "only"
                name = f"{tag}: {label}"
                assert name not in named, f"two deployments are named {name}: {entry} {named[name]}"
                workers = entry.pop("workers")
                # A run that sets no limit admits any step.
                limits = {limit: max(worker[limit] for worker in workers) for limit in WORKER_LIMITS if workers and all(worker.get(limit) for worker in workers)}
                if limits:
                    entry["worker_limits"] = limits
                named[name] = {**entry, "presets": sorted(entry["presets"])}
        return {"cudagraph_capture_sizes": {name: json.loads(sizes) for sizes, name in lists.items()}, "deployments": named}


def short(value) -> str:
    """`hf://…@<revision>/<a>/<b>/<c>/capture/<date>/manifest.json` → `<a>/<b>/<c>/<date>/manifest`."""
    if isinstance(value, str) and value.startswith("hf://"):
        return value.split("@")[1].split("/", 1)[1].replace("/capture/", "/").removesuffix(".json")
    if isinstance(value, str) and "/" in value:
        return Path(value).stem if value.startswith("model/") else value.removesuffix(".json")
    return value if isinstance(value, str) else json.dumps(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    deployments = Deployments()
    for path in sorted(PRESETS.rglob("*")):
        if path.suffix in (".yaml", ".json") and path.relative_to(PRESETS).parts[0] not in ("public", "public_sim", "alignment"):
            deployments.add_config(path)
    deployments.add_public()
    deployments.add_alignment()
    text = json.dumps(deployments.document(), indent=1, ensure_ascii=False)
    # One line per list.
    text = re.sub(r"\[\s+((?:[^\[\]{}])*?)\s+\]", lambda match: "[" + re.sub(r",\s+", ", ", match[1]) + "]", text) + "\n"
    if args.check:
        if LISTED.read_text() != text:
            sys.exit(f"{os.path.relpath(LISTED)} is not what presets/ uses: rerun this without --check, then `just update-arch-golden deployment_tests`")
    else:
        LISTED.write_text(text)
    print(f"{len(deployments.found)} deployments")


if __name__ == "__main__":
    main()
