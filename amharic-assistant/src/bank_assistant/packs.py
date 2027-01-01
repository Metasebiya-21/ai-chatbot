"""One folder for each company that uses the assistant. The code and the model know no company; everything about one is in its pack.

pack.json:
    parts    ["bank", "shop"] = a bank's app with a shop inside, ["bank"], or ["shop"] = a shop of its own, where no banking exists
    name     what the shop is called (only ["shop"]; a bank's names are in the file "names")
    start    requests to tap on an empty screen (only ["shop"])
and the files, each a path from the folder of pack.json: pages, names, banks, prompt (the model's instructions, {names} and {pages} to fill in), shop (products,
stores and orders; made up today, the company's own interface later). A real company's pack stays outside this repository.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

FILES = ("pages", "names", "banks", "prompt", "shop")


@dataclass(frozen=True)
class Pack:
    parts: tuple[str, ...]
    files: dict[str, Path]
    name: str = ""
    start: tuple[str, ...] = ()

    @classmethod
    def load(cls, folder: Path) -> Pack:
        d = json.loads((folder / "pack.json").read_text(encoding="utf-8"))
        files = {k: folder / d[k] for k in FILES if k in d}
        if missing := [str(f) for f in files.values() if not f.exists()]:
            raise FileNotFoundError(f"The pack {folder} names files that are not there: {', '.join(missing)}")
        parts = tuple(d["parts"])
        if parts not in (("bank",), ("bank", "shop"), ("shop",)):
            raise ValueError(f"parts is {list(parts)}, but must be bank, bank and shop, or shop")
        if needed := {"pages", "shop"} - files.keys() if parts == ("shop",) else {"shop"} - files.keys() if "shop" in parts else set():
            raise ValueError(f"The pack {folder} needs: {', '.join(sorted(needed))}")
        return cls(parts, files, d.get("name", ""), tuple(d.get("start", ())))

    @property
    def shop_only(self) -> bool:
        return self.parts == ("shop",)

    def settings(self) -> dict[str, str]:
        """A bank's pack as the variables that its files had before there were packs."""
        names = {"pages": "ASSISTANT_DOCUMENTS", "names": "ASSISTANT_NAMES", "banks": "ASSISTANT_BANKS", "prompt": "ASSISTANT_MIND_PROMPT", "shop": "ASSISTANT_SHOP_FILE"}
        return {**{names[k]: str(f) for k, f in self.files.items()}, "ASSISTANT_SHOP": "on" if "shop" in self.parts else "off"}
