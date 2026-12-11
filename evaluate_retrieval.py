"""Evaluate passage retrieval and fit a relevance cutoff on labeled questions."""

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter

from index_storage import publish_manifest
from retrieval_quality import RERANKER, plan_question


class Case(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    split: Literal["calibration", "holdout"]
    file: str | None = None
    page: int | None = Field(default=None, ge=1)
    kind: str | None = None
    quote: str | None = None


def metrics(rows: list[dict], cutoff: float) -> dict:
    positive = sum(row["answerable"] for row in rows)
    negative = len(rows) - positive
    accepted = [row for row in rows if row["relevance"] >= cutoff]
    correct = sum(row["evidence_found"] for row in accepted)
    return {
        "cases": len(rows),
        "gold_evidence_recall_at_6": sum(row["evidence_found"] for row in rows) / max(1, positive),
        "supported_acceptance": correct / max(1, positive),
        "unsupported_accepts": len(accepted) - correct,
        "unanswerable_rejected": sum(
            not row["answerable"] and row["relevance"] < cutoff for row in rows
        ) / max(1, negative),
    }


def evaluate(cases_path: Path, calibration_path: Path, collection: str, gather, *, calibrate: bool) -> dict:
    cases = TypeAdapter(list[Case]).validate_json(cases_path.read_text(encoding="utf-8-sig"))
    if not cases:
        raise ValueError("Provide at least one labeled question")
    rows = []
    for case in cases:
        hits, coverage = gather(collection, case.question, plan_question(case.question))
        found = case.file is not None and any(
            Path(hit.file).name.casefold() == case.file.casefold()
            and (case.page is None or hit.page <= case.page <= hit.page_end)
            and (case.kind is None or case.kind == hit.kind)
            and (case.quote is None or " ".join(case.quote.casefold().split()) in
                 " ".join(hit.text.casefold().split()))
            for hit in hits
        )
        rows.append({
            "split": case.split, "answerable": case.file is not None,
            "evidence_found": found, "relevance": min(coverage, default=0.0),
        })
    training = [row for row in rows if row["split"] == "calibration"]
    holdout = [row for row in rows if row["split"] == "holdout"]
    if calibrate:
        if any(len({row["answerable"] for row in group}) < 2 for group in (training, holdout)):
            raise ValueError("Calibration and holdout each require answerable and unanswerable cases")
        # Leave a margin between the closest unsupported and supported calibration results.
        bad = max((row["relevance"] for row in training if not row["evidence_found"]), default=0.0)
        good = min(
            (row["relevance"] for row in training if row["evidence_found"] and row["relevance"] > bad),
            default=bad,
        )
        cutoff = math.sqrt(bad * good) if bad else good / 2
        cutoff = max(cutoff, math.nextafter(bad, 1.0))
        if metrics(training, cutoff)["supported_acceptance"] == 0:
            raise ValueError("No cutoff rejected unsupported results while retaining supported calibration results")
        report = {"calibration": metrics(training, cutoff), "holdout": metrics(holdout, cutoff)}
        if report["holdout"]["unsupported_accepts"] or not report["holdout"]["supported_acceptance"]:
            raise ValueError(f"Cutoff did not pass the holdout check: {report['holdout']}")
        publish_manifest(calibration_path, {
            "collection": collection, "reranker": RERANKER, "threshold": cutoff, **report,
        })
    else:
        from retrieval_quality import threshold

        cutoff = threshold(calibration_path, collection)
        if cutoff is None:
            return {"threshold": None, "rows": rows}
        report = {"calibration": metrics(training, cutoff), "holdout": metrics(holdout, cutoff)}
    return {"threshold": cutoff, **report, "rows": rows}
