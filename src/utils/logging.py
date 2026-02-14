from __future__ import annotations
from pathlib import Path
from typing import Any, Dict
import json
from rich.console import Console
from rich.table import Table

console = Console()

def save_json(path: str | Path, obj: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")

def pretty_print_cfg(cfg: Dict[str, Any]) -> None:
    table = Table(title="Run Config")
    table.add_column("Key", style="bold")
    table.add_column("Value")
    for k, v in cfg.items():
        table.add_row(str(k), str(v)[:1200])
    console.print(table)

def log(msg: str) -> None:
    console.print(f"[bold cyan]>>[/bold cyan] {msg}")
