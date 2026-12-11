from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = ROOT / "prompts"


class PromptError(ValueError):
    """Raised when a prompt spec or its variables are invalid."""


@dataclass(frozen=True)
class PromptSpec:
    id: str
    version: int
    description: str
    system: str
    template: str
    schema_path: Path
    temperature: float
    max_tokens: int
    variables: dict[str, dict]
    changelog: str

    @property
    def schema(self) -> dict:
        return json.loads(self.schema_path.read_text(encoding="utf-8"))

    def render(self, values: dict[str, object]) -> tuple[str, str]:
        values = dict(values)
        for name, meta in self.variables.items():
            if name not in values and "default" in meta:
                values[name] = meta["default"]
        declared = set(self.variables)
        missing = {
            name
            for name, meta in self.variables.items()
            if meta.get("required", True) and name not in values
        }
        extra = set(values) - declared
        if missing:
            raise PromptError(f"{self.id} v{self.version}: missing variables {sorted(missing)}")
        if extra:
            raise PromptError(f"{self.id} v{self.version}: unknown variables {sorted(extra)}")
        system = Template(self.system).substitute(values)
        prompt = Template(self.template).substitute(values)
        return system, prompt


def active_versions(root: Path = PROMPTS_DIR) -> dict[str, int]:
    registry = tomllib.loads((root / "registry.toml").read_text(encoding="utf-8"))
    return {key: int(value) for key, value in registry["active"].items()}


def load_prompt(
    prompt_id: str,
    version: int | None = None,
    root: Path = PROMPTS_DIR,
) -> PromptSpec:
    if version is None:
        version = active_versions(root)[prompt_id]
    path = root / prompt_id / f"{version}.toml"
    if not path.exists():
        raise PromptError(f"prompt not found: {prompt_id} v{version}")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    schema_path = (path.parent / data["output_schema"]).resolve()
    if not schema_path.exists():
        raise PromptError(f"schema not found for {prompt_id} v{version}: {schema_path}")
    return PromptSpec(
        id=data["id"],
        version=int(data["version"]),
        description=data.get("description", ""),
        system=data["system"],
        template=data["template"],
        schema_path=schema_path,
        temperature=float(data.get("temperature", 0.0)),
        max_tokens=int(data.get("max_tokens", 800)),
        variables=data.get("variables", {}),
        changelog=data.get("changelog", ""),
    )


def list_prompts(root: Path = PROMPTS_DIR) -> list[PromptSpec]:
    specs: list[PromptSpec] = []
    for prompt_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for version_file in sorted(prompt_dir.glob("*.toml")):
            specs.append(load_prompt(prompt_dir.name, int(version_file.stem), root))
    return specs
