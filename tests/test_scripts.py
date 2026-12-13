"""Unit tests for scripts/check_math.py and scripts/check_site.py."""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

build_site = importlib.import_module("build_site")
check_math = importlib.import_module("check_math")
check_site = importlib.import_module("check_site")


class CheckMathTests(unittest.TestCase):
    def test_prose_lines_skips_code_fences_and_strips_inline_code(self) -> None:
        markdown = "\n".join(
            [
                "本文 `\\[ignored\\]` あり",
                "```latex",
                r"\[x = 1\]",
                "```",
                "~~~markdown",
                "$$inline$$",
                "~~~",
                "````md",
                "```",
                r"\begin{equation}x\end{equation}",
                "````",
                "末尾の本文",
            ]
        )
        lines, fence_offset = check_math.prose_lines(markdown)
        self.assertIsNone(fence_offset)
        self.assertEqual(
            lines,
            [
                (0, "本文 `\\[ignored\\]` あり", "本文  あり"),
                (11, "末尾の本文", "末尾の本文"),
            ],
        )

    def test_prose_lines_reports_unclosed_code_fence(self) -> None:
        markdown = "前段\n```python\nx = 1\n"
        lines, fence_offset = check_math.prose_lines(markdown)
        self.assertEqual(fence_offset, 1)
        self.assertEqual(lines, [(0, "前段", "前段")])

    def test_markdown_strings_extracts_constant_and_fstring_mo_md_calls(self) -> None:
        source = "\n".join(
            [
                "import marimo as mo",
                'mo.md("定数ブロック")',
                'mo.md(f"値={x}")',
                'other("無視")',
                "mo.md(variable)",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.py"
            path.write_text(source, encoding="utf-8")
            extracted = check_math.markdown_strings(path)
        self.assertEqual(extracted, [(2, "定数ブロック"), (3, "値=EXPR")])

    def test_regex_rules_for_math_delimiters_and_lists(self) -> None:
        for bad in (r"\[x\]", r"\begin{equation}", r"\end{align*}", r"\begin{gather}"):
            self.assertIsNotNone(check_math.UNSUPPORTED.search(bad), bad)
        for ok in (r"\\\[x\\\]", r"\begin{aligned}", r"\end{aligned}", "$$"):
            self.assertIsNone(check_math.UNSUPPORTED.search(ok), ok)

        self.assertIsNotNone(check_math.DISPLAY_DELIMITER.fullmatch("  $$  "))
        self.assertIsNone(check_math.DISPLAY_DELIMITER.fullmatch("$$x$$"))
        self.assertIsNone(check_math.DISPLAY_DELIMITER.fullmatch("text $$"))

        for list_like in ("- x", "  + y", "* z", "1. item"):
            self.assertIsNotNone(check_math.MARKDOWN_LIST_ITEM.match(list_like), list_like)
        for math_line in ("-x", "+y", "*z", "1.5", r"\frac{1}{2}"):
            self.assertIsNone(check_math.MARKDOWN_LIST_ITEM.match(math_line), math_line)

    def _run_check_math_on_markdown(self, markdown_body: str) -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            notebooks = root / "notebooks"
            notebooks.mkdir()
            (notebooks / "nb.py").write_text(
                f"import marimo as mo\nmo.md({markdown_body!r})\n",
                encoding="utf-8",
            )
            stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
            with (
                mock.patch.object(check_math, "ROOT", root),
                mock.patch.object(check_math, "NOTEBOOKS", notebooks),
                redirect_stdout(stdout_buf),
                redirect_stderr(stderr_buf),
            ):
                rc = check_math.main()
            return rc, stdout_buf.getvalue(), stderr_buf.getvalue()

    def test_main_accepts_valid_display_math(self) -> None:
        md = "解説\n\n$$\n\\begin{aligned}\na &= b \\\\\n-c &= d\n\\end{aligned}\n$$\n"
        rc, out, err = self._run_check_math_on_markdown(md)
        self.assertEqual(rc, 0)
        self.assertIn("valid", out)
        self.assertEqual(err, "")

    def test_main_rejects_unsupported_unbalanced_inline_and_list_like_math(self) -> None:
        cases = [
            (r"\[x = 1\]", "unsupported display math delimiter"),
            ("$$\nx = 1\n", "unbalanced $$ delimiters"),
            ("$$x = 1$$", "put $$ on a line by itself"),
            ("$$\n- x\n$$\n", "resembles a Markdown list item"),
            ("```python\nx = 1\n", "unclosed Markdown code fence"),
        ]
        for md, expected_msg in cases:
            with self.subTest(expected=expected_msg):
                rc, _, err = self._run_check_math_on_markdown(md)
                self.assertEqual(rc, 1)
                self.assertIn(expected_msg, err)


class CheckSiteTests(unittest.TestCase):
    def test_link_parser_collects_supported_tags_only(self) -> None:
        parser = check_site.LinkParser()
        parser.feed(
            '<a href="a.html">A</a>'
            '<link rel="stylesheet" href="style.css">'
            '<img src="fig.png">'
            '<script src="app.js"></script>'
            '<source src="clip.mp4">'
            '<video src="v.mp4"></video>'
            '<iframe src="ignored.html"></iframe>'
            '<a href="">empty</a>'
        )
        self.assertEqual(
            parser.links,
            ["a.html", "style.css", "fig.png", "app.js", "clip.mp4", "v.mp4"],
        )

    def test_local_target_filters_external_and_resolves_relative_paths(self) -> None:
        doc = Path("/tmp/site/sub/page.html")
        for non_local in (
            "https://example.com/a",
            "http://example.com/b",
            "//cdn.example.com/c.js",
            "#section-1",
            "data:image/png;base64,AAAA",
            "blob:https://example.com/123",
        ):
            self.assertIsNone(check_site.local_target(doc, non_local), non_local)

        resolved = check_site.local_target(doc, "../assets/my%20plot.png?v=1#top")
        self.assertEqual(resolved, Path("/tmp/site/assets/my plot.png").resolve())

    def test_check_manifest_detects_valid_stale_and_modified_html(self) -> None:
        notebook_src = "import marimo\napp = marimo.App()\n"
        html_src = "<!doctype html><html><body>ok</body></html>"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            notebooks = root / "notebooks"
            site = root / "site"
            (notebooks / "math").mkdir(parents=True)
            (site / "math").mkdir(parents=True)
            nb_path = notebooks / "math" / "demo.py"
            html_path = site / "math" / "demo.html"
            nb_path.write_text(notebook_src, encoding="utf-8")
            html_path.write_text(html_src, encoding="utf-8")
            (site / "index.html").write_text("<a href='math/demo.html'>Demo</a>", encoding="utf-8")
            manifest_path = site / "notebooks-manifest.json"
            manifest = {
                "version": 1,
                "notebooks": {
                    "math/demo.py": {
                        "source_sha256": hashlib.sha256(nb_path.read_bytes()).hexdigest(),
                        "html": "math/demo.html",
                        "html_sha256": hashlib.sha256(html_path.read_bytes()).hexdigest(),
                    }
                },
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with (
                mock.patch.object(build_site, "NOTEBOOKS", notebooks),
                mock.patch.object(build_site, "SITE", site),
                mock.patch.object(check_site, "ROOT", root),
                mock.patch.object(check_site, "SITE", site),
            ):
                self.assertEqual(check_site.check_manifest(), [])

                # ソース変更で stale HTML を検出する
                nb_path.write_text(notebook_src + "# edited\n", encoding="utf-8")
                stale = check_site.check_manifest()
                self.assertTrue(any("stale HTML source mapping" in msg for msg in stale), stale)

                # ソースを戻して HTML 改変を検出する
                nb_path.write_text(notebook_src, encoding="utf-8")
                html_path.write_text(html_src + "<!-- tampered -->", encoding="utf-8")
                tampered = check_site.check_manifest()
                self.assertTrue(any("modified generated HTML" in msg for msg in tampered), tampered)


if __name__ == "__main__":
    unittest.main()
