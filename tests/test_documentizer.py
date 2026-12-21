from __future__ import annotations

import csv
import json

import pytest

from stylometrics.documentizer import Documentizer
from stylometrics.models import TropeMatch, TropeReport

pytestmark = pytest.mark.unit


def make_report():
    return TropeReport(
        matches=[
            TropeMatch(
                trope="metaphor",
                rule_id="metaphor.copular",
                sentence_id=0,
                token_ids=[0, 1, 2, 3],
                text="Her heart was a stone",
                head_id=3,
                confidence=0.74,
                evidence={},
                explanation="test",
                sentence_text="Her heart was a stone.",
            ),
            TropeMatch(
                trope="simile",
                rule_id="simile.like_np",
                sentence_id=1,
                token_ids=[0, 1],
                text="like coals",
                head_id=1,
                confidence=0.75,
                evidence={},
                explanation="test",
                sentence_text="Her eyes were like coals.",
            ),
        ],
        meta={"sentences": 2},
    )


def test_export_all_formats(tmp_path):
    paths = Documentizer().save(
        make_report(), tmp_path, formats=("json", "md", "csv", "txt", "xlsx")
    )
    assert all(p.exists() for p in paths.values())
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["summary"]["total_matches"] == 2
    with paths["csv"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert "# Stylometrics report" in paths["md"].read_text(encoding="utf-8")
    assert "STYLOMETRICS REPORT" in paths["txt"].read_text(encoding="utf-8")


def test_xlsx_has_exact_three_columns(tmp_path):
    from openpyxl import load_workbook

    path = Documentizer().to_xlsx(make_report(), tmp_path / "out.xlsx")
    sheet = load_workbook(path).active
    assert [c.value for c in sheet[1]] == [
        "name of the trope",
        "the example of the trope",
        "the sentence in which it was used",
    ]
    assert [c.value for c in sheet[2]] == [
        "metaphor",
        "Her heart was a stone",
        "Her heart was a stone.",
    ]
    assert sheet.max_row == 3
