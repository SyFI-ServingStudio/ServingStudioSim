"""The public deployments, built once when the service starts.

A deployment is one member of a public preset (:mod:`public_api.preset`): the
preset's id (``<checkpoint>/<arch type>``, its path under ``presets/public``)
and one value of each axis it sweeps. Every member is built structure-only by
``simulator cost-trees --kernel-configs``, one call per preset, in parallel,
with its capture references (``hf://...``) resolved to the local Hugging Face
cache. The index keeps, per member, its cost tree and the shape of a
``timing-predict`` case, and per kernel config any member asks profile.db for,
its grid and the members and roles that ask.

The documents name a config by ``id``: a hash of its kind, GPU and identity
(``KernelConfig::identity``: every field but ``gpu_name`` and ``backends``,
each ``Dim`` at its value). A leaf's config is found from the leaf's own Rust
config the same way, so a tree's leaf and the Kernels page name one config.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from launcher.corpus import resolve_hf_references
from launcher.schema.loader import schema_from_dict
from profiling.db.storage import canonical_json
from public_api import preset as public_preset
from public_api.forked import forked_map

REPO_ROOT = public_preset.REPO_ROOT
# Members built by one ``cost_trees`` call.
_MEMBERS_PER_CALL = 4


class UnknownDeployment(LookupError):
    """No public preset has this id."""


class BadMember(ValueError):
    """Axis values that name no member of the preset. ``space`` describes the
    members instead of listing them: the preset's ``axes``, ``derived`` names
    and ``constraints``."""

    def __init__(self, message: str, space: dict) -> None:
        super().__init__(message)
        self.space = space


def config_id(kind: str, gpu: str, identity: dict) -> str:
    """The id a config is published under."""
    text = canonical_json({"kind": kind, "gpu": gpu, "identity": identity})
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def scalar_identity(identity: dict) -> tuple[dict, list[str]]:
    """The scalar fields of an identity, and the names of the structured ones
    (an MoE config's expert demand runs to a hundred kilobytes)."""
    scalars, structured = {}, []
    for name, value in identity.items():
        if isinstance(value, (dict, list)):
            structured.append(name)
        else:
            scalars[name] = value
    return scalars, structured


def _text(value: Any) -> str:
    """How an axis value is spelled in a query string."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _repo_path(value: Any) -> Any:
    """A path under this checkout as a repo-relative path; anything else as is."""
    if isinstance(value, str) and value.startswith(str(REPO_ROOT) + "/"):
        return value[len(str(REPO_ROOT)) + 1 :]
    return value


@dataclass
class Member:
    """One deployment: a preset's member, built."""

    preset: str
    params: dict[str, Any]
    gpu: str
    # As the preset writes it, every param filled: capture references stay
    # `hf://`, the model config is repo-relative.
    arch: dict[str, Any]
    # As the binary reads it: captures resolved to local files.
    block: dict[str, Any]
    contract: str | None = None
    gpus_per_replica: int | None = None
    predict: dict | None = None
    # The arch's own KV cache (`cost-trees` `kv_cache`): `attention_shards`
    # and the `layout`, bytes over one partition. None for an FFN side.
    kv_cache: dict | None = None
    sections: list[dict] = field(default_factory=list)
    error: str | None = None
    # profile.db rows its kernels lack, {kind: count} and {config id: count}
    # (:meth:`DeploymentIndex.check`); None until checked.
    missing: dict[str, int] | None = None
    missing_configs: dict[str, int] | None = None


@dataclass
class Config:
    """One kernel config some member asks profile.db for."""

    id: str
    kind: str
    profile_kind: str
    gpu: str
    identity: dict
    grid: dict
    # {(preset, member index): sorted roles}
    uses: dict[tuple[str, int], list[str]] = field(default_factory=dict)


@dataclass
class Preset:
    id: str
    checkpoint: str
    arch: str
    gpu: str
    axes: list[dict]
    members: list[Member]
    # The preset's `derived` names and `constraints` (`public_preset.space`).
    space: dict = field(default_factory=lambda: {"derived": {}, "constraints": []})


def _axes(preset: dict) -> list[dict]:
    """The axes a preset sweeps, in its order: ``{name, values}``, and for a
    compound group the fields each row binds (its nulls left out)."""
    axes = [
        {"name": name, "values": list(values)} for name, values in preset.get("sweep", {}).items()
    ]
    for name, rows in preset.get("compound", {}).items():
        axes.append(
            {
                "name": name,
                "values": list(rows),
                "rows": {
                    label: {k: v for k, v in row.items() if v is not None}
                    for label, row in rows.items()
                },
            }
        )
    return axes


def _section(section: dict, configs: list[str | None]) -> dict:
    """One manifest section's kernel slots, ``{section, slots}``; ``configs``
    is each slot's config id. A prediction gives the tree itself, as the
    Analyzer reads it."""
    slots = [
        {
            "name": slot["name"],
            "kernel": slot["kind"],
            "config": config,
            "backends": slot["kernel_config"].get("backends", []),
        }
        for slot, config in zip(section["slots"], configs, strict=True)
    ]
    return {"section": section["section"], "slots": slots}


def _kept(built: list[dict]) -> dict:
    """What the index keeps of one ``cost_trees`` call, ``built``: per member,
    its fields, sections (:func:`_section`) and the roles it uses each config
    for, ``{config id: sorted roles}``; and each config the call names, once,
    by id, as the JSON text of its record. Runs in the worker that parsed
    ``built``, so the main process neither parses a slot's whole kernel config
    nor a config twice: a call's members share most of their configs, and the
    configs repeat across calls (12,913 records, 1,072 distinct)."""
    members, configs = [], {}
    for member in built:
        if member["error"]:
            members.append({"contract": member["contract"] or None, "error": member["error"]})
            continue
        records = member["kernel_configs"]["configs"]
        ids = [
            config_id(record["kind"], record["gpu_name"], record["identity"]) for record in records
        ]
        roles: dict[str, set[str]] = {}
        for cid, record in zip(ids, records, strict=True):
            roles.setdefault(cid, set()).update(use["role"] for use in record["uses"])
            if cid not in configs:
                configs[cid] = json.dumps(
                    {
                        key: record[key]
                        for key in ("kind", "profile_kind", "gpu_name", "identity", "grid")
                    }
                )
        members.append(
            {
                "contract": member["contract"] or None,
                "error": member["error"],
                "gpus_per_replica": member["gpus_per_replica"],
                "predict": member["predict"],
                "kv_cache": member.get("kv_cache"),
                # The simulator names the record each slot's kernel reads.
                "sections": [
                    _section(section, [None if i is None else ids[i] for i in slots])
                    for section, slots in zip(
                        member["cost_manifest"]["sections"], member["slot_configs"], strict=True
                    )
                ],
                "uses": {cid: sorted(cid_roles) for cid, cid_roles in roles.items()},
            }
        )
    return {"members": members, "configs": configs}


def predictable(member: Member) -> bool:
    """Whether a member can be timed: it builds and profile.db has every row
    its kernels ask for."""
    return not member.error and member.missing == {}


def default_member(members: list, usable: Callable[[Any], bool]):
    """The member a reader opens a preset on: the first ``usable`` one, else
    the first that builds, else the first."""
    return (
        next((m for m in members if usable(m)), None)
        or next((m for m in members if not m.error), None)
        or members[0]
    )


def find_member(
    preset_id: str, axes: list[dict], space: dict, members: list, params: dict[str, Any]
):
    """``(position, member)`` of the one of ``members`` whose ``axes`` values are
    ``params``: each axis, no other name, compared as a query string spells
    them. Raises :class:`BadMember` otherwise, saying which axis value is not
    one of the axis's or which of the ``space``'s constraints drop the
    combination."""
    names = [axis["name"] for axis in axes]
    described = {"axes": axes, **space}
    given = {name: _text(value) for name, value in params.items()}
    missing = [name for name in names if name not in given]
    unknown = sorted(set(given) - set(names))
    if missing or unknown:
        raise BadMember(
            f"{preset_id} takes exactly its axes {names}"
            + (f"; missing {missing}" if missing else "")
            + (f"; unknown {unknown}" if unknown else ""),
            described,
        )
    for position, member in enumerate(members):
        if all(_text(member.params[name]) == given[name] for name in names):
            return position, member
    labels = {}
    for axis in axes:
        value = next((v for v in axis["values"] if _text(v) == given[axis["name"]]), None)
        if value is None:
            raise BadMember(
                f"{preset_id} has no member {given}: {axis['name']} is one of "
                f"{[_text(v) for v in axis['values']]}",
                described,
            )
        labels[axis["name"]] = value
    failed = public_preset.failed_constraints(axes, space, labels)
    reason = f": the preset's constraints {failed} drop it" if failed else ""
    raise BadMember(f"{preset_id} has no member {given}{reason}", described)


class DeploymentIndex:
    """Every public deployment and kernel config, built from the presets."""

    def __init__(
        self,
        sim_commit: str | None,
        case_fields: dict,
        models: dict,
        arch_names: dict[str, str] | None = None,
    ) -> None:
        self.sim_commit = sim_commit
        self.case_fields = case_fields
        self.models = models
        # Each arch type's reader-facing name (model/arch_catalog.yaml).
        self.arch_names = arch_names or {}
        self.presets: dict[str, Preset] = {}
        self.configs: dict[str, Config] = {}

    # -- building ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        cost_trees: Callable[[list[dict]], list[dict]],
        list_params: dict,
        *,
        sim_commit: str | None,
        paths: list[Path] | None = None,
        jobs: int = 8,
    ) -> DeploymentIndex:
        """Load each preset, expand and complete its members against the schema,
        resolve their captures and build them, one ``cost_trees`` call per preset."""
        catalog = yaml.safe_load(public_preset.MODEL_CATALOG.read_text())
        registry = schema_from_dict(list_params)
        arch_catalog = yaml.safe_load(public_preset.ARCH_CATALOG.read_text()) or {}
        arch_names = {arch: entry["name"] for arch, entry in arch_catalog.items()}
        index = cls(sim_commit, list_params.get("predict_cases", {}), catalog, arch_names)
        for path in public_preset.preset_paths() if paths is None else paths:
            preset = public_preset.load(path, catalog)
            preset_id = f"{path.parent.name}/{path.stem}"
            members = [
                Member(
                    preset=preset_id,
                    params=member["labels"],
                    gpu=member["gpu"],
                    arch={k: _repo_path(v) for k, v in member["arch"].items()},
                    block={"gpu": member["gpu"], "arch": resolve_hf_references(member["arch"])},
                )
                for member in public_preset.members(preset, registry)
            ]
            if preset["arch"]["type"] not in arch_names:
                raise ValueError(
                    f"{path}: arch {preset['arch']['type']!r} has no name in "
                    f"{public_preset.ARCH_CATALOG.name}"
                )
            index.presets[preset_id] = Preset(
                id=preset_id,
                checkpoint=preset["checkpoint"],
                arch=preset["arch"]["type"],
                gpu=members[0].gpu,
                axes=_axes(preset),
                members=members,
                space=public_preset.space(preset),
            )
        # A large preset's members split into several calls, so one preset does
        # not leave the other workers idle while it builds.
        chunks = [
            (preset, start, preset.members[start : start + _MEMBERS_PER_CALL])
            for preset in index.presets.values()
            for start in range(0, len(preset.members), _MEMBERS_PER_CALL)
        ]
        # Each chunk is built and its JSON parsed in a forked worker
        # (public_api.forked), which sends back only what the index keeps.
        builds = forked_map(
            lambda chunk: _kept(cost_trees([m.block for m in chunk[2]])), chunks, jobs
        )
        for (preset, start, members), kept in zip(chunks, builds, strict=True):
            index._add_configs(kept["configs"])
            for position, (member, result) in enumerate(
                zip(members, kept["members"], strict=True), start=start
            ):
                index._add(preset.id, position, member, result)
        return index

    def check(self, missing_specs: Callable[[Member], dict[str, int]], *, jobs: int = 8) -> None:
        """Ask profile.db, per built member, which rows its kernels lack.
        ``missing_specs`` counts them by the kernel's dotted role, the role its
        config lists in ``uses``."""
        built = [
            (preset.id, position, member)
            for preset in self.presets.values()
            for position, member in enumerate(preset.members)
            if not member.error
        ]
        role_configs: dict[tuple[str, int], dict[str, Config]] = {}
        for config in self.configs.values():
            for key, roles in config.uses.items():
                role_configs.setdefault(key, {}).update(dict.fromkeys(roles, config))
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            reports = pool.map(missing_specs, [member for _, _, member in built])
            for (preset_id, position, member), by_role in zip(built, reports, strict=True):
                configs = role_configs.get((preset_id, position), {})
                member.missing, member.missing_configs = {}, {}
                for role, count in by_role.items():
                    config = configs.get(role)
                    if config is None:
                        raise RuntimeError(f"{preset_id} {member.params}: no config uses {role}")
                    member.missing[config.kind] = member.missing.get(config.kind, 0) + count
                    member.missing_configs[config.id] = (
                        member.missing_configs.get(config.id, 0) + count
                    )

    def _add_configs(self, configs: dict[str, str]) -> None:
        """Index the configs :func:`_kept` sent that are new here; the first
        record of an id is the one kept, as members are added in order."""
        for cid, text in configs.items():
            if cid not in self.configs:
                record = json.loads(text)
                self.configs[cid] = Config(
                    id=cid,
                    kind=record["kind"],
                    profile_kind=record["profile_kind"],
                    gpu=record["gpu_name"],
                    identity=record["identity"],
                    grid=record["grid"],
                )

    def _add(self, preset_id: str, position: int, member: Member, kept: dict) -> None:
        """Fill ``member`` from its :func:`_kept` entry; its configs are
        already indexed (:meth:`_add_configs`)."""
        member.contract = kept["contract"]
        member.error = kept["error"]
        if member.error:
            return
        member.gpus_per_replica = kept["gpus_per_replica"]
        member.predict = kept["predict"]
        member.kv_cache = kept["kv_cache"]
        member.sections = kept["sections"]
        for cid, roles in kept["uses"].items():
            self.configs[cid].uses[(preset_id, position)] = roles

    # -- lookups -------------------------------------------------------------------

    def preset(self, preset_id: str) -> Preset:
        if preset_id not in self.presets:
            raise UnknownDeployment(preset_id)
        return self.presets[preset_id]

    def member(self, preset_id: str, params: dict[str, Any]) -> tuple[int, Member]:
        """The member whose axis values are ``params``: each axis, no other
        name, compared as a query string spells them."""
        preset = self.preset(preset_id)
        return find_member(preset_id, preset.axes, preset.space, preset.members, params)

    # -- documents -----------------------------------------------------------------

    def catalog(self) -> dict:
        """Every checkpoint, in the model catalog's order, with its presets.
        A preset is described by its parameters, not by its members: its
        ``axes``, ``derived`` names and ``constraints``, how many members they
        make (``configurations``) and how many of those can be timed
        (``predictable``; None until checked), and the member a reader opens
        on (``default``). One member's details are its tree (:meth:`tree`)."""
        by_checkpoint: dict[str, list[Preset]] = {}
        for preset in self.presets.values():
            by_checkpoint.setdefault(preset.checkpoint, []).append(preset)
        return {
            "sim_commit": self.sim_commit,
            "case_fields": self.case_fields,
            "checkpoints": [
                {
                    "checkpoint": checkpoint,
                    **entry,
                    "presets": [
                        {
                            "id": preset.id,
                            "arch": preset.arch,
                            "arch_name": self.arch_names.get(preset.arch),
                            "contract": next(
                                (m.contract for m in preset.members if m.contract), None
                            ),
                            "gpu": preset.gpu,
                            "axes": preset.axes,
                            **preset.space,
                            "configurations": len(preset.members),
                            "predictable": (
                                None
                                if any(m.missing is None and not m.error for m in preset.members)
                                else sum(1 for m in preset.members if predictable(m))
                            ),
                            "default": default_member(preset.members, predictable).params,
                        }
                        for preset in by_checkpoint.get(checkpoint, [])
                    ],
                }
                for checkpoint, entry in self.models.items()
            ],
        }

    def tree(self, preset_id: str, params: dict[str, Any]) -> dict:
        """One member's kernels: each section's slots and the configs they
        read. A prediction's tree names its leaves by these slot indices."""
        _, member = self.member(preset_id, params)
        configs = {}
        for section in member.sections:
            for slot in section["slots"]:
                config = self.configs[slot["config"]]
                scalars, structured = scalar_identity(config.identity)
                configs[config.id] = {
                    "kind": config.kind,
                    "identity": scalars,
                    "structured": structured,
                    # profile.db rows this member asks of it and lacks; None until checked.
                    "missing": (
                        None
                        if member.missing_configs is None
                        else member.missing_configs.get(config.id, 0)
                    ),
                }
        return {
            "sim_commit": self.sim_commit,
            "preset": preset_id,
            "params": member.params,
            "gpu": member.gpu,
            "arch": member.arch,
            "arch_name": self.arch_names.get(self.presets[preset_id].arch),
            "contract": member.contract,
            "gpus_per_replica": member.gpus_per_replica,
            "predict": member.predict,
            "kv_cache": member.kv_cache,
            "error": member.error,
            "missing": member.missing,
            "sections": member.sections,
            "configs": configs,
        }

    def kind_configs(self, kind: str) -> list[Config]:
        return [config for config in self.configs.values() if config.kind == kind]

    def uses(self, config: Config) -> list[dict]:
        """Who asks for a config: ``{preset, params, roles}`` per member."""
        return [
            {
                "preset": preset_id,
                "params": self.presets[preset_id].members[position].params,
                "roles": roles,
            }
            for (preset_id, position), roles in config.uses.items()
        ]
