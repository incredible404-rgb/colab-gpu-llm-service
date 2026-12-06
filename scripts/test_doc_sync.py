"""Executable doc-sync checks for colab-gpu-llm-service.

Enforces that SKILL.md and README*.md stay in sync with:
- scripts/colab_path.py COLAB_CLI_VERSION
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

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import archived_models  # noqa: E402
import colab_kernel  # noqa: E402
import colab_path  # noqa: E402

MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


class DocSyncTests(unittest.TestCase):
    def test_colab_cli_version_matches_docs(self) -> None:
        want = colab_path.COLAB_CLI_VERSION
        for name in ("SKILL.md", "README.md", "README.en.md"):
            text = (REPO / name).read_text(encoding="utf-8")
            mentions = re.findall(r"google-colab-cli(?:==|\s+)([0-9]+\.[0-9]+\.[0-9]+)", text)
            self.assertTrue(mentions, f"{name} does not state google-colab-cli version")
            bad = [v for v in mentions if v != want]
            self.assertEqual(bad, [], f"{name} has stale google-colab-cli version(s) {bad}; expected {want}")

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
