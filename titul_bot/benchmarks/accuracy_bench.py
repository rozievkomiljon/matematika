"""Real-sample accuracy benchmark for the external (non-ArUco) BMB scan pipeline.

Runs the exact production external path (document warp -> region crops ->
Vision OCR -> SymPy grading) against four photographed/scan sample sheets with
hand-verified ground truth, and reports header / MCQ / open accuracy, latency
and which model tier served each pass.

Usage (from ``titul_bot/``):
    python benchmarks/accuracy_bench.py --out benchmarks/results_before.json
    python benchmarks/accuracy_bench.py --routing paid --out benchmarks/results_paid.json
    python benchmarks/accuracy_bench.py --routing model:particle-ai/particle-1:free \
        --passes mcq --out benchmarks/results_particle.json

Requires ``OCR_MODE=real`` and a valid ``OCR_API_KEY`` in ``.env``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from app.config import settings
from app.services import ocr_service
from app.services.math_grader import is_equivalent
from app.services.omr_engine import read_image, warp_document_fallback

GT = json.loads((Path(__file__).parent / "ground_truth.json").read_text(encoding="utf-8"))


class _UsageCollector(logging.Handler):
    """Collect ``OCR ok model=... tier=...`` log lines in call order."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.events: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        m = re.search(r"OCR ok model=(\S+) tier=(\S+) latency=(\d+)ms", msg)
        if m:
            self.events.append(
                {"model": m.group(1), "tier": m.group(2), "latency_ms": int(m.group(3))}
            )


class _FastFailOCR(ocr_service.OpenAICompatibleVisionOCR):
    """Per-model probing: no exponential backoff so 429s fail fast."""

    _RETRY_DELAYS: tuple[float, ...] = ()


def _name_match(ocr_name: str, truth: str) -> bool:
    def compact(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    return compact(ocr_name) == compact(truth)


def _build_provider(routing: str) -> ocr_service.OpenAICompatibleVisionOCR:
    if routing == "auto":
        return ocr_service.OpenAICompatibleVisionOCR()
    if routing == "paid":
        return _FastFailOCR(
            auto_free=False,
            model=settings.OCR_PAID_FALLBACK_MODEL,
            fallback_model="",
        )
    if routing.startswith("model:"):
        mid = routing[len("model:") :]
        return _FastFailOCR(auto_free=False, model=mid, fallback_model="")
    raise SystemExit(f"unknown routing: {routing}")


async def _mcq_only(provider, warped_bytes, sections, answer_key, closed_qs):
    """Isolate the closed-MCQ pass (no header/open) for per-model quality probes."""
    import base64

    import numpy as np

    from app.services.omr_engine import crop_external_bmb_regions

    img = cv2.imdecode(np.frombuffer(warped_bytes, np.uint8), cv2.IMREAD_COLOR)
    regions = crop_external_bmb_regions(img)
    left_b64 = base64.b64encode(regions["mcq_left"]).decode("ascii")
    right_b64 = base64.b64encode(regions["mcq_right"]).decode("ascii")
    closed_map = {q: ("A-F" if int(q) >= 33 else "A-D") for q in closed_qs}
    last_q = closed_qs[-1]
    last_opt = closed_map[last_q]
    prompt = (
        "You are reading the closed multiple-choice bubble section of a math exam answer sheet.\n"
        "Image 1 is the LEFT half and Image 2 is the RIGHT half (with slight overlap in the middle).\n"
        f"Expected closed questions ({len(closed_qs)} total): 1..{last_q}.\n"
        f"Read ONLY questions 1..{last_q}; do NOT output extra questions outside this range.\n"
        "Inspect each numbered row carefully and identify the single filled/shaded bubble letter "
        "(A-D or A-F). If a row appears in both halves, trust the clearer view. "
        'If a row has no bubble filled, use "".\n'
        "Return ONLY compact flat JSON mapping each question number to its letter: "
        f'{{"1":"A","2":"B",...,"{last_q}":"{last_opt}"}}.'
    )
    with ocr_service._ocr_validator_scope(
        ocr_service._make_closed_validator(closed_qs, closed_map)
    ):
        res = await provider._vision_json_multi(
            images_b64=[left_b64, right_b64], prompt=prompt, fallback={}, max_tokens=4096
        )
    return ocr_service._normalize_closed_answers(res, closed_map)


async def bench_sample(
    key: str, sample: dict, provider, passes: str, effort: str | None
) -> dict:
    img = read_image(str(Path(__file__).parent / sample["image"]))
    if img is None:
        raise SystemExit(f"cannot read {sample['image']}")
    t0 = time.perf_counter()
    warped = warp_document_fallback(img)
    ok, buf = cv2.imencode(".jpg", warped, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    warped_bytes = buf.tobytes() if ok else b""
    warp_ms = int((time.perf_counter() - t0) * 1000)

    variant = sample["variant"]
    answer_key = GT["keys"][sample.get("key", variant)]
    sections = GT[sample.get("sections", "sections_45")]
    closed_qs = [
        str(q)
        for s in sections
        if s["type"] in ("mcq_4", "mcq_6")
        for q in range(s["start"], s["end"] + 1)
    ]
    open_labels = [
        f"{q}{ab}" if s["type"] == "open_ab" else str(q)
        for s in sections
        if s["type"] in ("open_single", "open_ab")
        for q in range(s["start"], s["end"] + 1)
        for ab in (("a", "b") if s["type"] == "open_ab" else ("",))
    ]

    collector = _UsageCollector()
    ocr_logger = logging.getLogger("app.services.ocr_service")
    ocr_logger.addHandler(collector)
    prev_level = ocr_logger.level
    ocr_logger.setLevel(logging.INFO)
    token = None
    if effort is not None and hasattr(ocr_service, "_ocr_reasoning_effort_scope"):
        token = ocr_service._ocr_reasoning_effort_scope(effort)
        token.__enter__()
    t1 = time.perf_counter()
    try:
        if passes == "mcq":
            closed_norm = await _mcq_only(
                provider, warped_bytes, sections, answer_key, closed_qs
            )
            result = {
                "student_name": "",
                "variant": None,
                "closed_answers": closed_norm,
                "open_answers": {},
            }
        else:
            result = await provider.extract_full_sheet(
                warped_bytes,
                sections,
                answer_key,
                closed_questions=closed_qs if passes in ("all", "mcq") else [],
                open_questions=open_labels if passes in ("all", "open") else [],
            )
    finally:
        if token is not None:
            token.__exit__(None, None, None)
        ocr_logger.removeHandler(collector)
        ocr_logger.setLevel(prev_level)
    ocr_ms = int((time.perf_counter() - t1) * 1000)

    closed = result.get("closed_answers", {}) or {}
    opened = result.get("open_answers", {}) or {}
    mcq_correct = 0
    mcq_wrong: list[str] = []
    mcq_blank: list[str] = []
    for q in closed_qs:
        sel = (closed.get(q) or {}).get("selected")
        truth = sample["closed"][q]
        if not sel:
            mcq_blank.append(q)
            mcq_wrong.append(q)
        elif str(sel).strip().upper() == truth:
            mcq_correct += 1
        else:
            mcq_wrong.append(f"{q}:{sel}!={truth}")
    open_correct = 0
    open_wrong: list[str] = []
    for lbl in open_labels:
        val = (opened.get(lbl) or {}).get("value", "")
        truth = sample["open"][lbl]
        if val and is_equivalent(val, truth):
            open_correct += 1
        else:
            open_wrong.append(f"{lbl}:{val!r}!={truth}")
    return {
        "sample": key,
        "name_ok": _name_match(result.get("student_name", ""), sample["student_name"]),
        "name_read": result.get("student_name", ""),
        "variant_ok": (
            str(result.get("variant") or "") == variant
            or (sample.get("variant_optional") and not result.get("variant"))
        ),
        "variant_read": result.get("variant"),
        "mcq_correct": mcq_correct,
        "mcq_total": len(closed_qs),
        "mcq_blank": mcq_blank,
        "mcq_wrong": mcq_wrong,
        "open_correct": open_correct,
        "open_total": len(open_labels),
        "open_wrong": open_wrong,
        "warp_ms": warp_ms,
        "ocr_ms": ocr_ms,
        "ocr_calls": collector.events,
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--routing", default="auto")
    ap.add_argument("--passes", default="all", choices=["all", "mcq", "open", "header"])
    ap.add_argument("--effort", default=None, choices=["none", "low"])
    ap.add_argument("--samples", default=",".join(GT["samples"]))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if settings.OCR_MODE != "real":
        raise SystemExit("OCR_MODE must be real for accuracy benchmarking")
    provider = _build_provider(args.routing)
    rows = []
    for key in args.samples.split(","):
        key = key.strip()
        if not key:
            continue
        try:
            row = await bench_sample(key, GT["samples"][key], provider, args.passes, args.effort)
        except Exception as exc:  # noqa: BLE001 - record model unavailability
            row = {
                "sample": key, "error": str(exc)[:200],
                "name_ok": False, "variant_ok": False,
                "mcq_correct": 0, "mcq_total": 0, "mcq_blank": [], "mcq_wrong": [],
                "open_correct": 0, "open_total": 0, "open_wrong": [],
                "warp_ms": 0, "ocr_ms": 0, "ocr_calls": [],
            }
            print(f"{key:6s} UNAVAILABLE: {str(exc)[:120]}")
            rows.append(row)
            continue
        rows.append(row)
        print(
            f"{key:6s} name={'OK' if row['name_ok'] else 'FAIL':4s} "
            f"var={'OK' if row['variant_ok'] else 'FAIL':4s} "
            f"MCQ={row['mcq_correct']:2d}/{row['mcq_total']} "
            f"open={row['open_correct']:2d}/{row['open_total']} "
            f"ocr={row['ocr_ms']}ms calls={[(c['model'].split('/')[-1], c['tier']) for c in row['ocr_calls']]}"
        )
        if row["mcq_wrong"]:
            print("   mcq issues:", ", ".join(row["mcq_wrong"]))
        if row["open_wrong"]:
            print("   open issues:", ", ".join(row["open_wrong"]))
    summary = {
        "routing": args.routing,
        "passes": args.passes,
        "effort": args.effort,
        "rows": rows,
        "avg_mcq_pct": round(
            100.0 * sum(r["mcq_correct"] for r in rows) / max(1, sum(r["mcq_total"] for r in rows)), 2
        ),
        "avg_open_pct": round(
            100.0 * sum(r["open_correct"] for r in rows) / max(1, sum(r["open_total"] for r in rows)), 2
        ),
        "name_ok": sum(1 for r in rows if r["name_ok"]),
        "variant_ok": sum(1 for r in rows if r["variant_ok"]),
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved", args.out)


if __name__ == "__main__":
    asyncio.run(main())
