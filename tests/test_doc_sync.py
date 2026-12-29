"""Executable doc-sync checks for colab-gpu-llm-service.

Enforces that SKILL.md and README*.md stay in sync with:
- scripts/colab_kernel.py MODELS (slugs + server aliases) and archived_models.ARCHIVED_MODELS
- SKILL.md section 0 anchor referenced by colab_cli.py unauthorized errors
- Relative Markdown links across all tracked .md files
"""
from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

import archived_models
import colab_kernel

MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


class DocSyncTests(unittest.TestCase):
    def test_no_document_names_a_colab_cli_release(self) -> None:
        """It is named in pyproject.toml and colab_path.py; a document that repeats it is wrong after the next bump."""
        for path in [*REPO.glob("*.md"), *(REPO / "references").glob("*.md")]:
            self.assertNotIn("google-colab-cli==", path.read_text(encoding="utf-8"), path.name)

    def test_no_active_doc_or_script_uses_retired_kernel_flags_or_wrappers(self) -> None:
        """--sync-magpie/--no-sync-magpie and make_*_notebook.py wrappers are retired."""
        retired_flags = ("--no-sync-magpie", "--sync-magpie")
        wrapper_re = re.compile(r"make_(?:\*|<[^>]+>|[a-z0-9_]+)_notebook\.py")
        targets = [REPO / "SKILL.md", *(REPO / "references").glob("*.md"), *(REPO / "scripts").glob("*.py")]
        for path in targets:
            text = path.read_text(encoding="utf-8")
            rel = path.relative_to(REPO).as_posix()
            for flag in retired_flags:
                self.assertNotIn(flag, text, f"{rel} still mentions retired flag {flag}")
            self.assertIsNone(wrapper_re.search(text), f"{rel} still references retired make_*_notebook.py wrapper")

    def test_skill_model_registry_matches_code(self) -> None:
        skill = (REPO / "SKILL.md").read_text(encoding="utf-8")
        self.assertRegex(skill, r"(?m)^## 0\.", "SKILL.md must keep section 0 heading referenced by colab_cli.py")
        for slug, cfg in colab_kernel.MODELS.items():
            self.assertIn(f"`{slug}`", skill, f"active model slug {slug!r} missing from SKILL.md")
            alias = cfg.get("alias", "")
            if alias:
                self.assertIn(f"`{alias}`", skill, f"active model alias {alias!r} missing from SKILL.md")
        for slug in archived_models.ARCHIVED_MODELS:
            self.assertIn(f"`{slug}`", skill, f"archived model slug {slug!r} missing from SKILL.md")

    def test_relative_markdown_links_resolve(self) -> None:
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, capture_output=True)
        if listed.returncode != 0:
            self.skipTest("not a git checkout")
        broken = []
        for rel in listed.stdout.decode("utf-8").split("\0"):
            if not rel or not rel.endswith(".md"):
                continue
            path = REPO / rel
            if not path.is_file():
                continue
            text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
            for m in MD_LINK_RE.finditer(text):
                raw = m.group(1).strip()
                if not raw or raw.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                target = raw.split("#")[0].split(" ")[0].strip()
                if not target or any(ch in target for ch in "<>{}*") or target.startswith("/"):
                    continue
                if not (path.parent / target).resolve().exists():
                    broken.append(f"{rel} -> {raw}")
        self.assertEqual(broken, [], f"broken relative Markdown links: {broken}")


if __name__ == "__main__":
    unittest.main()
