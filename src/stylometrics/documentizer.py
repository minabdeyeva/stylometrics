"""Export trope reports to JSON, CSV, Markdown, text and HTML."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any

from .models import TropeMatch, TropeReport


class Documentizer:
    """Turn a :class:`TropeReport` (or generic data) into durable files."""

    def __init__(self, max_examples_per_trope: int = 30) -> None:
        self.max_examples_per_trope = max_examples_per_trope

    def save(
        self,
        data: Any,
        out_dir: str | Path,
        formats: tuple[str, ...] = ("json", "md", "csv", "txt"),
        stem: str = "stylometrics",
    ) -> dict[str, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        handlers = {
            "json": ("json", self.to_json),
            "md": ("md", lambda d, p: Path(p).write_text(self.to_markdown(d), encoding="utf-8")),
            "csv": ("csv", self.to_csv),
            "txt": ("txt", lambda d, p: Path(p).write_text(self.to_text(d), encoding="utf-8")),
            "text": ("txt", lambda d, p: Path(p).write_text(self.to_text(d), encoding="utf-8")),
            "html": ("html", lambda d, p: Path(p).write_text(self.to_html(d), encoding="utf-8")),
            "xlsx": ("xlsx", self.to_xlsx),
        }
        for fmt in formats:
            fmt = fmt.lower().lstrip(".")
            if fmt not in handlers:
                raise ValueError(f"Unsupported format: {fmt}")
            suffix, handler = handlers[fmt]
            path = out / f"{stem}.{suffix}"
            handler(data, path)
            paths[fmt] = path
        return paths

    def to_json(self, data: Any, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self._to_dict(data), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return target

    def to_xlsx(self, data: Any, path: str | Path) -> Path:
        """Write a spreadsheet with exactly the three requested columns."""
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Alignment, Font
        except ImportError as exc:  # pragma: no cover - dependency is in pyproject
            raise RuntimeError("openpyxl is required for XLSX export.") from exc

        report = self._as_report(data)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Tropes"
        headers = [
            "name of the trope",
            "the example of the trope",
            "the sentence in which it was used",
        ]
        sheet.append(headers)
        for cell in sheet[1]:
            cell.font = Font(bold=True)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
        for match in report.filter():
            sheet.append([match.trope, match.text, match.sentence_text or match.text])
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.column_dimensions["A"].width = 22
        sheet.column_dimensions["B"].width = 45
        sheet.column_dimensions["C"].width = 100
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        workbook.save(target)
        return target

    def to_csv(self, data: Any, path: str | Path) -> Path:
        report = self._as_report(data)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "trope",
            "rule",
            "sentence_id",
            "confidence",
            "text",
            "head_id",
            "char_start",
            "char_end",
            "explanation",
            "sentence_text",
        ]
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for match in report.filter():
                row = match.to_dict(include_sentence_text=True)
                writer.writerow({key: row.get(key, "") for key in fields})
        return target

    def to_text(self, data: Any, max_examples: int | None = None) -> str:
        report = self._as_report(data)
        limit = max_examples or self.max_examples_per_trope
        meta = report.meta or {}
        lines = ["STYLOMETRICS REPORT", "=" * 72]
        if meta.get("source"):
            lines.append(f"Source: {meta['source']}")
        if "sentences" in meta:
            lines.append(f"Sentences analysed: {meta['sentences']:,}")
        lines.append(f"Total matches: {len(report.matches):,}")
        lines += ["", "SUMMARY", "-" * 72]
        for trope, count in report.counts.items():
            lines.append(f"{trope:<18} {count:>6}")
        if not report.counts:
            lines.append("(no matches above threshold)")
        lines.append("")
        for trope in sorted(report.tropes):
            matches = sorted(
                report.tropes[trope], key=lambda m: (-m.confidence, m.sentence_id, m.char_start)
            )
            lines += [f"{trope.upper()} ({len(matches)})", "-" * 72]
            for match in matches[:limit]:
                lines.append(
                    f"[{match.sentence_id}] {match.confidence:.2f} <{match.rule_id}> {match.text!r}"
                )
                if match.sentence_text:
                    lines.append(f"    sentence: {match.sentence_text}")
                if match.explanation:
                    lines.append(f"    why: {match.explanation}")
                lines.append("")
            if len(matches) > limit:
                lines.append(f"... {len(matches) - limit} more {trope} matches")
        return "\n".join(lines).rstrip() + "\n"

    def to_markdown(self, data: Any, max_examples: int | None = None) -> str:
        report = self._as_report(data)
        limit = max_examples or self.max_examples_per_trope
        meta = report.meta or {}
        lines = ["# Stylometrics report", ""]
        if meta.get("source"):
            lines.append(f"**Source:** `{meta['source']}`")
        if "sentences" in meta:
            lines.append(f"**Sentences analysed:** {meta['sentences']:,}")
        lines.append(f"**Total matches:** {len(report.matches):,}")
        lines += ["", "## Summary", "", "| Trope | Matches |", "| --- | ---: |"]
        for trope, count in report.counts.items():
            lines.append(f"| {trope} | {count} |")
        lines.append("")
        for trope in sorted(report.tropes):
            matches = sorted(
                report.tropes[trope], key=lambda m: (-m.confidence, m.sentence_id, m.char_start)
            )
            lines += [f"## {trope.title()} ({len(matches)})", ""]
            for match in matches[:limit]:
                lines.append(f"- **{match.confidence:.2f}** — {self._highlight(match)}")
                lines.append(f"  - rule: `{match.rule_id}`")
                if match.explanation:
                    lines.append(f"  - {match.explanation}")
            if len(matches) > limit:
                lines.append(f"- *… {len(matches) - limit} more*")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def to_html(self, data: Any, max_examples: int | None = None) -> str:
        report = self._as_report(data)
        limit = max_examples or self.max_examples_per_trope
        parts = [
            "<!doctype html><meta charset='utf-8'><title>Stylometrics report</title>",
            "<style>body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;line-height:1.5}"
            "mark{background:#ffe08a;padding:0 .15em}.m{border-left:3px solid #ccc;padding:.4rem 1rem;margin:.6rem 0}"
            ".meta{color:#555}.rule{font-family:monospace;color:#555}</style>",
            "<h1>Stylometrics report</h1>",
        ]
        meta = report.meta or {}
        if meta.get("source"):
            parts.append(f"<p class='meta'>Source: {html.escape(str(meta['source']))}</p>")
        parts.append(f"<p class='meta'>Matches: {len(report.matches):,}</p>")
        for trope, count in report.counts.items():
            parts.append(f"<h2>{html.escape(trope)} ({count})</h2>")
            matches = sorted(
                report.tropes[trope], key=lambda m: (-m.confidence, m.sentence_id, m.char_start)
            )
            for match in matches[:limit]:
                parts.append("<div class='m'>")
                parts.append(
                    f"<div><strong>{match.confidence:.2f}</strong> <span class='rule'>{html.escape(match.rule_id)}</span></div>"
                )
                parts.append(f"<div>{self._highlight_html(match)}</div>")
                if match.explanation:
                    parts.append(f"<div class='meta'>{html.escape(match.explanation)}</div>")
                parts.append("</div>")
        return "\n".join(parts)

    @staticmethod
    def _as_report(data: Any) -> TropeReport:
        if isinstance(data, TropeReport):
            return data
        if isinstance(data, list) and (not data or isinstance(data[0], TropeMatch)):
            return TropeReport(matches=list(data))
        raise TypeError("Documentizer expects a TropeReport or a list of TropeMatch")

    def _to_dict(self, data: Any) -> Any:
        if isinstance(data, TropeReport):
            return data.to_dict(include_sentence_text=True)
        if isinstance(data, TropeMatch):
            return data.to_dict(include_sentence_text=True)
        if isinstance(data, list):
            return [self._to_dict(item) for item in data]
        if isinstance(data, dict):
            return {key: self._to_dict(value) for key, value in data.items()}
        return data

    @staticmethod
    def _highlight(match: TropeMatch) -> str:
        sentence = match.sentence_text or match.text
        if not match.sentence_text:
            return f"**{match.text}**"
        start, end = match.char_start, match.char_end
        if not (0 <= start <= end <= len(sentence)):
            return f"**{match.text}**"
        return sentence[:start] + f"**{sentence[start:end]}**" + sentence[end:]

    @staticmethod
    def _highlight_html(match: TropeMatch) -> str:
        sentence = match.sentence_text or match.text
        start, end = match.char_start, match.char_end
        if not (0 <= start <= end <= len(sentence)):
            return html.escape(sentence)
        return (
            html.escape(sentence[:start])
            + "<mark>"
            + html.escape(sentence[start:end])
            + "</mark>"
            + html.escape(sentence[end:])
        )


__all__ = ["Documentizer"]
