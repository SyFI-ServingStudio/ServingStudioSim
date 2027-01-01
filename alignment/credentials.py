"""What counts as a credential in a capture.

One rule for every place that must keep one out: the config
(`python_runtime.environment`), the engine's environment and a published bundle.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_CREDENTIAL_NAME = re.compile(
    r"(?:^|_)(?:KEY|PAT|AUTH|[A-Z0-9]*(?:APIKEY|ACCESSKEY|SECRETKEY|PRIVATEKEY|TOKEN|SECRET"
    r"|PASSWORD|PASSWD|PASSPHRASE|CREDENTIALS?|AUTHORIZATION))(?:_|$)"
)
#: Where a credential is kept, or a number of LLM tokens: `HF_TOKEN_PATH`, `NUM_TOKEN_BLOCKS`.
_NOT_A_VALUE = re.compile(
    r"^(?:NUM|MAX|MIN)_|_(?:PATH|FILE|DIR|SOCK|BLOCKS|COUNT|SIZE|LENGTH|LIMIT|BUDGET)$"
    r"|TOKEN_IDS?$"
)

# What to look for in a file. Three patterns that each start with plain words: one pattern
# of everything, or a look-behind in front, searches gigabytes ten times slower. What stands
# before a match is therefore checked in `find_credential`.
_VALUE = rb"(?P<value>[!#-&(-+\--~]%s)"
#: An environment-style name with a value: `NAME=value`, JSON or YAML, or the protobuf
#: string pair nsys stores.
_VARIABLE = re.compile(
    rb"(?P<name>(?:KEY|PAT|AUTH|TOKEN|SECRET|PASSWORD|PASSWD|PASSPHRASE|CREDENTIALS?"
    rb"|AUTHORIZATION)(?:_[A-Z0-9_]+)?)"
    rb"(?:=|\x12(?:[\x01-\x7f]|[\x80-\xff][\x01-\x7f])|[\"']?: ?)[\"']?" + _VALUE % b"{1,64}"
)
#: A config key, searched in lower-cased data. An unquoted short value is prose.
_CONFIG_KEY = re.compile(
    rb"(?P<name>key|token|secret|password|passwd|passphrase|authorization)"
    rb"[\"']?(?:=|: ?)\[?(?:[\"'](?=[^\"']{1,64}[\"'])"
    + (_VALUE % b"{1,64}")
    + rb"|(?P<bare>[!#-&(-+\--~]{8,64}))"
)
#: A command-line option and its value, in one string or in a list of them.
_OPTION = re.compile(
    rb"--(?P<name>[a-z][a-z_-]{2,40})(?:=|[\"']?,?\s{1,40}(?:- )?)[\"']?" + _VALUE % b"{1,64}"
)
#: `cache_key: ...` is no credential, `api_key: ...` is.
_CONFIG_NAME = re.compile(
    r"(?:(?:api|access|secret|private)[_-]?key|(?:access|auth|refresh|bearer|api|hf)[_-]?token"
    r"|secret|pass\w+|authorization)$"
)
_KNOWN_FORMAT = re.compile(
    rb"(?:hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}"
    rb"|github_pat_\w{30,}|sk-[A-Za-z0-9_-]{30,}|rpa_[A-Z0-9]{30,}|pplx-[A-Za-z0-9]{30,}"
    rb"|AKIA[0-9A-Z]{16}(?![A-Za-z0-9])|xox[abprs]-[A-Za-z0-9-]{20,}"
    rb"|(?P<login>://[^\s/@?#\"'\x00-\x1f\x7f-\xff]{1,4000}@)|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)
#: No value, or a reference to one.
_PLACEHOLDER = re.compile(rb"(?i:null|none|true|false)\b|\$|<|\{|\*\*\*|--")
#: Shorter names (`KEY=`, `PAT=`) turn up by chance in gigabytes of compressed data.
_MIN_NAME = 5


def is_credential_name(name: str) -> bool:
    """Whether a variable or config key called `name` holds a credential."""
    upper = name.upper().replace("-", "_")
    return bool(_CREDENTIAL_NAME.search(upper)) and not _NOT_A_VALUE.search(upper)


def find_credential(data: bytes) -> str | None:
    """What credential `data` holds in plain text, without its value, or None."""
    for match in _KNOWN_FORMAT.finditer(data):
        if match["login"] is not None:
            return "a URL with a login"
        if not re.match(rb"[A-Za-z0-9_-]", data[max(0, match.start() - 1) : match.start()]):
            return match.group(0)[:4].decode() + "..."
    for pattern, text in ((_VARIABLE, data), (_CONFIG_KEY, data.lower()), (_OPTION, data)):
        for match in pattern.finditer(text):
            name = match["name"]
            if pattern is not _OPTION:
                before = text[max(0, match.start() - 64) : match.start()]
                name = re.search(rb"[A-Za-z0-9_-]*$", before).group(0) + name
            name = name.decode()
            if (
                len(name) >= _MIN_NAME
                and is_credential_name(name)
                and (pattern is not _CONFIG_KEY or _CONFIG_NAME.search(name))
                and not _PLACEHOLDER.match(match["value"] or match["bare"])
            ):
                return name
    return None


def readable_credentials(proc: Path = Path("/proc")) -> list[str]:
    """Names of the credentials in the environment of any process this one can read."""
    found = set()
    for path in proc.glob("[0-9]*/environ"):
        try:
            entries = path.read_bytes().split(b"\0")
        except OSError:  # another user's, or gone
            continue
        for entry in entries:
            name, _, value = os.fsdecode(entry).partition("=")
            if value and is_credential_name(name):
                found.add(name)
    return sorted(found)
