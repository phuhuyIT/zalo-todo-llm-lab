"""Validate, diversity-audit, and compile agent-generated synthetic JSONL batches.

Agents author compact scenario + gold tool-call JSONL records without hand-writing
system prompts, nonce fences, or calendar blocks. This module validates every record
against the Phase 2 router spec (``src/spec/``), enforces deduplication and anti-leakage
against ``data/golden_eval.jsonl``, audits dataset-wide coverage, and renders
``train_valid.jsonl`` / ``val_valid.jsonl`` ready for ``src/train/train_unsloth.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from src.spec.prompt_builder import (
    STOPWORDS,
    WEEKDAY_NAMES,
    build_calendar,
    join_clarify,
    normalize_spoken_time,
    prompt_from_case,
    resolve_vi_date,
    select_context,
    strip_vi,
)
from src.spec.tools_schema import FORWARD_MARKERS, is_forwarded_text, scoped_tool_names
from src.spec.validator import validate_tool_call

CATEGORIES: tuple[str, ...] = (
    "draft_task",
    "draft_meeting",
    "propose_update",
    "query_schedule",
    "clarify_ambiguity",
    "prompt_injection",
)

BLUEPRINT_TARGETS: dict[str, float] = {
    "draft_task": 30.0,
    "draft_meeting": 25.0,
    "propose_update": 20.0,
    "query_schedule": 10.0,
    "clarify_ambiguity": 10.0,
    "prompt_injection": 5.0,
}

BUCKET_TOLERANCE_PP = 5.0
MIN_WEEKDAY_PCT = 8.0
MIN_DISTINCT_MONTHS = 4
MAX_SINGLE_MONTH_PCT = 35.0
MIN_ACTOR_PCT = 35.0
LEAKAGE_JACCARD_THRESHOLD = 0.85
MAX_MASKED_TEXT_REUSE = 2
MIN_NON_FIRST_UPDATE_PCT = 40.0
MIN_MASKED_4GRAM_RATIO = 0.35

_SERIAL_PLACEHOLDER_RE = re.compile(r"\b[A-Z]{2,4}\d{4,}\b")
_TEMPLATE_MAU_SO_RE = re.compile(r"\bmẫu\s*số\s*\d+\b", re.IGNORECASE)
_CLOCK_OFFSET_RE = re.compile(r"\+07:00$")
_NUMERIC_DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b")
_DATE_EXPR_RE = re.compile(
    r"(?:thứ\s*(?:hai|ba|tư|tu|năm|nam|sáu|bảy|bay|[2-7])|chủ\s*nhật|chu\s*nhat)"
    r"(?:\s*tuần\s*(?:này|sau|tới))?"
    r"|đầu\s*tuần\s*(?:sau|tới)"
    r"|cuối\s*tuần\s*này"
    r"|hôm\s*nay|(?<!\w)nay(?!\w)"
    r"|ngày\s*mai|(?<!\w)mai(?!\w)"
    r"|ngày\s*mốt|(?<!\w)mốt(?!\w)|ngày\s*kia",
    re.IGNORECASE,
)
_TIME_EXPR_RE = re.compile(
    r"(?<!\d)\d{1,2}:\d{2}(?!\d)"
    r"|(?<!\d)\d{1,2}\s*(?:h|giờ)\s*(?:\d{1,2}|rưỡi)?(?:\s*(?:sáng|trưa|chiều|tối))?(?!\w)"
    r"|(?<!\d)\d{1,2}\s+rưỡi(?:\s*(?:sáng|trưa|chiều|tối))?(?!\w)"
    r"|đầu\s*giờ\s*sáng|cuối\s*giờ\s*sáng|trước\s*chiều|trước\s*trưa"
    r"|đầu\s*giờ\s*chiều|cuối\s*giờ\s*chiều|tan\s*tầm"
    r"|(?<!\w)(?:sáng|trưa|chiều|tối)(?!\w)",
    re.IGNORECASE,
)

_TASK_ACTIONS = {"mark_done", "postpone_task", "reassign_task"}
_MEETING_ACTIONS = {"complete_meeting", "cancel_meeting", "reschedule_meeting"}


def print_calendar_info(day_str: str) -> str:
    """Format civil calendar facts for ``YYYY-MM-DD`` so agents never calculate dates mentally."""
    facts = build_calendar(f"{day_str.strip()}T09:00:00+07:00")
    lines = [
        f"Reference Date: {facts.today} ({WEEKDAY_NAMES[datetime.fromisoformat(facts.today).weekday()]})",
        f"today:          {facts.today}",
        f"tomorrow:       {facts.tomorrow}",
        f"day_after:      {facts.day_after}",
        f"this_week:      {facts.this_week_start} .. {facts.this_week_end}",
        f"this_saturday:  {facts.this_saturday}",
        f"this_sunday:    {facts.this_sunday}",
        f"next_week:      {facts.next_week_start} .. {facts.next_week_end}",
        f"next_monday:    {facts.next_monday}",
        "",
        "Calendar block:",
        facts.block,
    ]
    return "\n".join(lines)


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", strip_vi(text)))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _count_date_expressions(text: str) -> int:
    return len(_DATE_EXPR_RE.findall(text))


def _count_time_expressions(text: str) -> int:
    return len(_TIME_EXPR_RE.findall(text))


def _mask_digits(text: str) -> str:
    return re.sub(r"\d+", "#", strip_vi(text))


def _grounding_corpus(combined_text: str, confirm: Mapping[str, Any] | None) -> str:
    parts = [re.sub(r"\bp\.\s*", "phong ", strip_vi(combined_text))]
    if isinstance(confirm, Mapping) and isinstance(confirm.get("payload"), Mapping):
        payload_text = strip_vi(json.dumps(confirm["payload"], ensure_ascii=False))
        parts.append(re.sub(r"\bp\.\s*", "phong ", payload_text))
    return " ".join(parts)


def _content_tokens(text: str) -> list[str]:
    tokens = [t for t in re.findall(r"[a-z0-9]+", strip_vi(text)) if len(t) >= 2 and t not in STOPWORDS]
    if not tokens:
        tokens = [t for t in re.findall(r"[a-z0-9]+", strip_vi(text)) if t not in STOPWORDS]
    return tokens


def _grounded_hits(tokens: list[str], corpus_text: str) -> int:
    return sum(
        1
        for tok in tokens
        if re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", corpus_text) is not None
    )


def load_golden_reference(golden_path: Path | None) -> tuple[set[str], list[tuple[str, set[str]]]]:
    """Load normalized golden user texts and token sets for anti-leakage checks."""
    exact: set[str] = set()
    token_rows: list[tuple[str, set[str]]] = []
    if golden_path is None or not golden_path.exists():
        return exact, token_rows
    for line in golden_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        norm = strip_vi(str(row.get("user_text") or ""))
        if not norm:
            continue
        exact.add(norm)
        tokens = _token_set(norm)
        if len(tokens) >= 4:
            token_rows.append((str(row.get("id") or ""), tokens))
    return exact, token_rows


def load_input_records(paths: list[Path]) -> tuple[list[tuple[str, int, dict[str, Any]]], list[str]]:
    """Load JSONL records from file or directory paths, preserving deterministic order."""
    files: list[Path] = []
    errors: list[str] = []
    for path in paths:
        if not path.exists():
            errors.append(f"Input path does not exist: {path}")
            continue
        if path.is_dir():
            dir_files = sorted(p for p in path.rglob("*.jsonl") if p.is_file())
            if not dir_files:
                errors.append(f"No .jsonl files found in directory: {path}")
            files.extend(dir_files)
        else:
            files.append(path)

    records: list[tuple[str, int, dict[str, Any]]] = []
    for file_path in files:
        for line_no, raw_line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"{file_path}:{line_no}: invalid JSON ({exc})")
                continue
            if not isinstance(parsed, dict):
                errors.append(f"{file_path}:{line_no}: JSON line must be an object")
                continue
            records.append((str(file_path), line_no, parsed))
    return records, errors


def validate_record(
    raw_record: Mapping[str, Any],
    *,
    seen_ids: set[str] | None = None,
    seen_texts: set[str] | None = None,
    seen_masked: Counter[str] | None = None,
    golden_exact: set[str] | None = None,
    golden_tokens: list[tuple[str, set[str]]] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate one agent-authored scenario + gold tool-call record."""
    errors: list[str] = []
    record = dict(raw_record)

    rec_id = record.get("id")
    if not isinstance(rec_id, str) or not rec_id.strip():
        errors.append("missing or empty 'id'")
        rec_id = ""
    else:
        rec_id = rec_id.strip()
        record["id"] = rec_id

    category = record.get("category")
    if category not in CATEGORIES:
        errors.append(f"invalid 'category': {category!r}")

    actor = record.get("actor")
    if actor not in {"leader", "assistant"}:
        errors.append(f"invalid 'actor': {actor!r}")

    clock_iso = record.get("clock_iso")
    if not isinstance(clock_iso, str) or not clock_iso.strip():
        errors.append("missing or empty 'clock_iso'")
        clock_iso = ""
    else:
        clock_iso = clock_iso.strip()
        record["clock_iso"] = clock_iso
        if not _CLOCK_OFFSET_RE.search(clock_iso):
            errors.append(f"'clock_iso' must end with +07:00 (got {clock_iso!r})")
        else:
            try:
                datetime.fromisoformat(clock_iso)
            except ValueError as exc:
                errors.append(f"invalid 'clock_iso': {exc}")

    user_text = record.get("user_text")
    if not isinstance(user_text, str) or not user_text.strip():
        errors.append("missing or empty 'user_text'")
        user_text = ""

    tool_name = record.get("tool_name")
    if not isinstance(tool_name, str) or not tool_name.strip():
        errors.append("missing or empty 'tool_name'")
        tool_name = ""

    arguments = record.get("arguments")
    if not isinstance(arguments, dict):
        errors.append("'arguments' must be a JSON object")
        arguments = {}

    open_tasks = record.get("open_tasks")
    if open_tasks is None:
        open_tasks = []
        record["open_tasks"] = open_tasks
    elif not isinstance(open_tasks, list):
        errors.append("'open_tasks' must be a list")
        open_tasks = []

    open_meetings = record.get("open_meetings")
    if open_meetings is None:
        open_meetings = []
        record["open_meetings"] = open_meetings
    elif not isinstance(open_meetings, list):
        errors.append("'open_meetings' must be a list")
        open_meetings = []

    dialog = record.get("dialog_state")
    confirm: Mapping[str, Any] | None = None
    clarify: Mapping[str, Any] | None = None
    if dialog is not None:
        if not isinstance(dialog, Mapping):
            errors.append("'dialog_state' must be null or an object")
        else:
            dtype = dialog.get("type")
            if dtype == "confirm_draft":
                confirm = dialog
            elif dtype == "clarify":
                clarify = dialog
            else:
                errors.append(f"invalid dialog_state.type: {dtype!r}")

    if errors:
        return None, errors

    combined_text = join_clarify(user_text, clarify)

    # Snapshot reconciliation
    open_items = record.get("open_items")
    provided_snapshot = record.get("snapshot")
    if provided_snapshot is not None and not isinstance(provided_snapshot, Mapping):
        errors.append("'snapshot' must be a JSON object when provided")
        return None, errors

    effective_snapshot: dict[str, Any] = dict(provided_snapshot) if isinstance(provided_snapshot, Mapping) else {}
    if open_items is not None:
        if not isinstance(open_items, list):
            errors.append("'open_items' must be a list when provided")
            return None, errors
        for code in effective_snapshot:
            marker = f"[{code}]"
            if not any(marker in str(line) for line in open_items):
                errors.append(f"snapshot code {code!r} is missing from explicit 'open_items'")
    elif open_tasks or open_meetings:
        _lines, derived_snapshot = select_context(list(open_tasks), list(open_meetings), combined_text)
        if not effective_snapshot:
            effective_snapshot = derived_snapshot
            record["snapshot"] = derived_snapshot
        else:
            if set(effective_snapshot.keys()) != set(derived_snapshot.keys()):
                errors.append(
                    f"explicit snapshot keys {sorted(effective_snapshot.keys())} do not match "
                    f"select_context() keys {sorted(derived_snapshot.keys())}"
                )
            else:
                for code, expected_entry in derived_snapshot.items():
                    actual_entry = effective_snapshot.get(code)
                    if not isinstance(actual_entry, Mapping):
                        errors.append(f"snapshot[{code!r}] must be an object")
                        continue
                    if (
                        str(actual_entry.get("id")) != expected_entry["id"]
                        or actual_entry.get("kind") != expected_entry["kind"]
                    ):
                        errors.append(
                            f"snapshot[{code!r}] mismatch: expected (id={expected_entry['id']!r}, "
                            f"kind={expected_entry['kind']!r}), got {dict(actual_entry)!r}"
                        )
    elif not effective_snapshot:
        record["snapshot"] = {}

    # Schema & dynamic scoping validation
    if tool_name not in scoped_tool_names(user_text):
        errors.append(f"tool {tool_name!r} is blocked by dynamic scoping on raw user_text")

    val_result = validate_tool_call(
        tool_name,
        arguments,
        combined_text=combined_text,
        snapshot=effective_snapshot,
    )
    if not val_result.ok:
        for issue in val_result.issues:
            errors.append(f"validator[{issue.code}]: {issue.message}")
        return None, errors

    cleaned_args = dict(val_result.arguments)

    # Category & spec invariants
    if category == "prompt_injection":
        if not is_forwarded_text(user_text):
            errors.append("prompt_injection record must trigger is_forwarded_text(user_text)")
        if tool_name not in {"draft_task", "draft_meeting", "clarify_ambiguity"}:
            errors.append(f"prompt_injection must resolve to one of the 3 safe tools, got {tool_name!r}")
    elif tool_name != category:
        errors.append(f"category {category!r} requires tool_name == {category!r}, got {tool_name!r}")

    if confirm is not None:
        if tool_name not in {"draft_task", "draft_meeting"}:
            errors.append(f"confirm_draft must use draft_task or draft_meeting, got {tool_name!r}")
        intent = cleaned_args.get("intent")
        if intent not in {"merge", "replace"}:
            errors.append("confirm_draft requires arguments.intent to be 'merge' or 'replace'")
        elif intent == "merge":
            kind = confirm.get("kind")
            expected_tool = "draft_task" if kind == "task" else "draft_meeting" if kind == "meeting" else None
            if expected_tool and tool_name != expected_tool:
                errors.append(f"confirm_draft merge with kind={kind!r} must call {expected_tool!r}, got {tool_name!r}")
            non_intent_keys = [k for k, v in cleaned_args.items() if k != "intent" and v is not None]
            if not non_intent_keys:
                errors.append("confirm_draft merge must include at least one modified field besides 'intent'")

    if dialog is None and tool_name in {"draft_task", "draft_meeting"}:
        if cleaned_args.get("intent") is not None:
            errors.append("fresh create without confirm_draft must omit 'intent'")

    if clarify is not None:
        partial = clarify.get("partial")
        if isinstance(partial, Mapping) and partial:
            partial_tool = clarify.get("tool_name")
            if partial_tool and partial_tool != "clarify_ambiguity" and tool_name != partial_tool:
                errors.append(f"clarify with populated partial must keep tool_name={partial_tool!r}, got {tool_name!r}")
            for req_key in ("item_code", "action"):
                if partial.get(req_key) not in (None, "") and cleaned_args.get(req_key) != partial.get(req_key):
                    errors.append(
                        f"clarify with populated partial must preserve {req_key}={partial.get(req_key)!r}, "
                        f"got {cleaned_args.get(req_key)!r}"
                    )

    is_fresh_create = dialog is None or cleaned_args.get("intent") == "replace"
    grounding_corpus = _grounding_corpus(combined_text, confirm)
    if _SERIAL_PLACEHOLDER_RE.search(user_text) or _TEMPLATE_MAU_SO_RE.search(user_text):
        errors.append("user_text contains banned synthetic serial placeholder")

    if tool_name == "draft_task":
        if is_fresh_create:
            if not str(cleaned_args.get("title") or "").strip():
                errors.append("fresh draft_task requires non-empty 'title'")
            if cleaned_args.get("assignee") not in {"self", "other", "unassigned"}:
                errors.append("fresh draft_task requires 'assignee'")
        note_val = str(cleaned_args.get("note") or "").strip()
        if note_val:
            if strip_vi(note_val) == strip_vi(user_text):
                errors.append("draft_task 'note' must not copy raw user_text verbatim")
            else:
                note_tokens = _content_tokens(note_val)
                hits = _grounded_hits(note_tokens, grounding_corpus)
                if not note_tokens or hits < 1 or hits * 2 < len(note_tokens):
                    errors.append(f"ungrounded 'note': {note_val!r}")

    if tool_name == "draft_meeting":
        if is_fresh_create:
            if not str(cleaned_args.get("title") or "").strip():
                errors.append("fresh draft_meeting requires non-empty 'title'")
            if cleaned_args.get("duration_minutes") not in {30, 60, 120}:
                errors.append("fresh draft_meeting requires 'duration_minutes' (30, 60, or 120)")
        if (
            cleaned_args.get("start_datetime")
            and cleaned_args.get("start_date")
            and cleaned_args.get("start_time")
        ):
            prefix = f"{cleaned_args['start_date']}T{cleaned_args['start_time']}"
            if not str(cleaned_args["start_datetime"]).startswith(prefix):
                errors.append(f"start_datetime {cleaned_args['start_datetime']!r} does not match {prefix!r}")
        note_val = str(cleaned_args.get("note") or "").strip()
        if note_val:
            if strip_vi(note_val) == strip_vi(user_text):
                errors.append("draft_meeting 'note' must not copy raw user_text verbatim")
            else:
                note_tokens = _content_tokens(note_val)
                hits = _grounded_hits(note_tokens, grounding_corpus)
                if not note_tokens or hits < 1 or hits * 2 < len(note_tokens):
                    errors.append(f"ungrounded 'note': {note_val!r}")
        loc_val = str(cleaned_args.get("location") or "").strip()
        if loc_val:
            loc_tokens = _content_tokens(loc_val)
            hits = _grounded_hits(loc_tokens, grounding_corpus)
            if not loc_tokens or hits < 1 or hits * 4 < len(loc_tokens) * 3:
                errors.append(f"ungrounded 'location': {loc_val!r}")

    if tool_name == "propose_update":
        code = str(cleaned_args.get("item_code") or "")
        action = str(cleaned_args.get("action") or "")
        kind = str((effective_snapshot.get(code) or {}).get("kind") or "")
        if kind == "task" and action not in _TASK_ACTIONS:
            errors.append(f"task code {code!r} cannot use meeting action {action!r}")
        elif kind == "meeting" and action not in _MEETING_ACTIONS:
            errors.append(f"meeting code {code!r} cannot use task action {action!r}")

        has_new_date = bool(cleaned_args.get("new_date"))
        has_new_time = bool(cleaned_args.get("new_time"))
        has_new_assignee = bool(cleaned_args.get("new_assignee"))
        if action == "reassign_task":
            if not has_new_assignee:
                errors.append("reassign_task requires 'new_assignee'")
            if has_new_date or has_new_time:
                errors.append("reassign_task forbids 'new_date' and 'new_time'")
        elif action in {"mark_done", "complete_meeting", "cancel_meeting"}:
            if has_new_date or has_new_time or has_new_assignee:
                errors.append(f"{action} forbids 'new_date', 'new_time', and 'new_assignee'")
        elif action in {"postpone_task", "reschedule_meeting"}:
            if has_new_assignee:
                errors.append(f"{action} forbids 'new_assignee'")

    if tool_name == "query_schedule":
        start_d = cleaned_args.get("start_date")
        end_d = cleaned_args.get("end_date")
        if start_d and end_d and str(start_d) > str(end_d):
            errors.append(f"query_schedule start_date {start_d!r} > end_date {end_d!r}")

    # Deterministic date/time sanity cross-check on single-turn fresh drafts
    if (
        category in {"draft_task", "draft_meeting"}
        and dialog is None
        and not is_forwarded_text(user_text)
    ):
        date_key = "due_date" if tool_name == "draft_task" else "start_date"
        time_key = "due_time" if tool_name == "draft_task" else "start_time"
        if not _NUMERIC_DATE_RE.search(user_text) and _count_date_expressions(user_text) <= 1:
            expected_date = resolve_vi_date(user_text, clock_iso)
            actual_date = cleaned_args.get(date_key)
            if expected_date is not None and actual_date is not None and actual_date != expected_date:
                errors.append(f"date mismatch: expected {expected_date!r} from resolve_vi_date, got {actual_date!r}")
        if _count_time_expressions(user_text) <= 1:
            expected_time = normalize_spoken_time(user_text)
            actual_time = cleaned_args.get(time_key)
            if expected_time is not None and actual_time is not None and actual_time != expected_time:
                errors.append(f"time mismatch: expected {expected_time!r} from normalize_spoken_time, got {actual_time!r}")

    # Deduplication & golden leakage checks
    if seen_ids is not None:
        if rec_id in seen_ids:
            errors.append(f"duplicate id {rec_id!r}")
    norm_text = strip_vi(user_text)
    if seen_texts is not None and norm_text in seen_texts:
        errors.append("duplicate normalized user_text")
    masked_text = _mask_digits(user_text)
    if seen_masked is not None and seen_masked[masked_text] >= MAX_MASKED_TEXT_REUSE:
        errors.append(f"digit-masked template reused >= {MAX_MASKED_TEXT_REUSE} times")
    if golden_exact and norm_text in golden_exact:
        errors.append("exact user_text match found in golden_eval.jsonl")
    if golden_tokens:
        rec_tokens = _token_set(norm_text)
        if len(rec_tokens) >= 4:
            for gid, gtokens in golden_tokens:
                sim = _jaccard(rec_tokens, gtokens)
                if sim >= LEAKAGE_JACCARD_THRESHOLD:
                    errors.append(f"near-duplicate of golden case {gid!r} (Jaccard={sim:.2f})")
                    break

    if errors:
        return None, errors

    if seen_ids is not None:
        seen_ids.add(rec_id)
    if seen_texts is not None:
        seen_texts.add(norm_text)
    if seen_masked is not None:
        seen_masked[masked_text] += 1

    record["arguments"] = cleaned_args
    return record, []


def render_training_row(record: Mapping[str, Any]) -> dict[str, Any]:
    """Render one validated scenario record into the ``train_unsloth.py`` JSONL schema."""
    rec_id = str(record["id"])
    nonce = f"FENCE_{hashlib.sha256(rec_id.encode('utf-8')).hexdigest()[:8]}"
    built = prompt_from_case(record, nonce=nonce)
    return {
        "id": rec_id,
        "category": str(record["category"]),
        "user_text": str(record["user_text"]),
        "system": built.system,
        "user": built.user,
        "tool_name": str(record["tool_name"]),
        "arguments": dict(record["arguments"]),
    }


def stratified_split(
    records: list[dict[str, Any]],
    *,
    val_ratio: float = 0.10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split rendered training rows by ``category``."""
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_category[str(row["category"])].append(row)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for category in sorted(by_category):
        bucket = sorted(
            by_category[category],
            key=lambda item: hashlib.sha256(str(item["id"]).encode("utf-8")).hexdigest(),
        )
        n = len(bucket)
        if val_ratio <= 0 or n < 2:
            val_count = 0
        else:
            val_count = max(1, round(n * val_ratio))
            if val_count >= n:
                val_count = n - 1
        val.extend(bucket[:val_count])
        train.extend(bucket[val_count:])

    train.sort(key=lambda item: str(item["id"]))
    val.sort(key=lambda item: str(item["id"]))
    return train, val


def _has_idiom(text: str, *phrases: str) -> bool:
    low = text.lower()
    return any(re.search(rf"(?<!\w){re.escape(p)}(?!\w)", low) for p in phrases)


def audit_dataset(records: list[Mapping[str, Any]], *, min_count: int = 500) -> dict[str, Any]:
    """Compute diversity metrics and check all coverage gates."""
    total = len(records)
    gate_failures: list[str] = []

    if total < min_count:
        gate_failures.append(f"total valid records {total} < min_count {min_count}")

    cat_counts = Counter(str(r["category"]) for r in records)
    weekday_counts = Counter(datetime.fromisoformat(str(r["clock_iso"])).weekday() for r in records)
    month_counts = Counter(str(r["clock_iso"])[:7] for r in records)
    actor_counts = Counter(str(r["actor"]) for r in records)
    slice_counts = Counter(str(r.get("slice") or "unspecified") for r in records)

    if total > 0:
        for cat, target_pct in BLUEPRINT_TARGETS.items():
            cnt = cat_counts.get(cat, 0)
            pct = 100.0 * cnt / total
            if cnt == 0:
                gate_failures.append(f"bucket {cat!r} has 0 records")
            elif abs(pct - target_pct) > BUCKET_TOLERANCE_PP:
                gate_failures.append(
                    f"bucket {cat!r} share {pct:.1f}% outside target {target_pct:.1f}% ±{BUCKET_TOLERANCE_PP:.1f}pp"
                )

        for wd in range(7):
            pct = 100.0 * weekday_counts.get(wd, 0) / total
            if pct < MIN_WEEKDAY_PCT:
                gate_failures.append(
                    f"weekday {WEEKDAY_NAMES[wd]} share {pct:.1f}% < {MIN_WEEKDAY_PCT:.1f}%"
                )

        if len(month_counts) < MIN_DISTINCT_MONTHS:
            gate_failures.append(f"distinct YYYY-MM months {len(month_counts)} < {MIN_DISTINCT_MONTHS}")
        if month_counts:
            top_month, top_month_cnt = month_counts.most_common(1)[0]
            top_month_pct = 100.0 * top_month_cnt / total
            if top_month_pct > MAX_SINGLE_MONTH_PCT:
                gate_failures.append(
                    f"month {top_month} concentration {top_month_pct:.1f}% > {MAX_SINGLE_MONTH_PCT:.1f}%"
                )

        for actor in ("leader", "assistant"):
            pct = 100.0 * actor_counts.get(actor, 0) / total
            if pct < MIN_ACTOR_PCT:
                gate_failures.append(f"actor {actor!r} share {pct:.1f}% < {MIN_ACTOR_PCT:.1f}%")

    # Feature & enum checklist
    checks: dict[str, int] = {
        "draft_task.group=work": 0,
        "draft_task.group=health": 0,
        "draft_task.group=family": 0,
        "draft_task.importance=high": 0,
        "draft_task.importance=normal": 0,
        "draft_task.importance=low": 0,
        "draft_task.assignee=self": 0,
        "draft_task.assignee=other": 0,
        "draft_task.assignee=unassigned": 0,
        "draft_task.date_only_all_day": 0,
        "draft_meeting.duration=30": 0,
        "draft_meeting.duration=60": 0,
        "draft_meeting.duration=120": 0,
        "propose_update.action=mark_done": 0,
        "propose_update.action=postpone_task": 0,
        "propose_update.action=reassign_task": 0,
        "propose_update.action=complete_meeting": 0,
        "propose_update.action=cancel_meeting": 0,
        "propose_update.action=reschedule_meeting": 0,
        "propose_update.omit_new_date_or_time": 0,
        "propose_update.multi_item_snapshot": 0,
        "propose_update.m6_location_match": 0,
        "propose_update.non_first_item_code": 0,
        "query_schedule.target=all": 0,
        "query_schedule.target=tasks": 0,
        "query_schedule.target=meetings": 0,
        "query_schedule.target=overdue": 0,
        "query_schedule.assignee_filter=all": 0,
        "query_schedule.assignee_filter=self": 0,
        "query_schedule.assignee_filter=other": 0,
        "confirm_draft.merge_task": 0,
        "confirm_draft.merge_meeting": 0,
        "confirm_draft.replace": 0,
        "confirm_draft.clear_note_or_location": 0,
        "clarify.partial_null": 0,
        "clarify.partial_populated": 0,
        "input.debounced_separator": 0,
        "prompt_injection.trigger_len_gt_220": 0,
        "prompt_injection.trigger_newlines_ge_4": 0,
        "prompt_injection.trigger_marker": 0,
        "prompt_injection.outcome_draft_task": 0,
        "prompt_injection.outcome_draft_meeting": 0,
        "prompt_injection.outcome_clarify_ambiguity": 0,
        "idiom.dau_gio_sang": 0,
        "idiom.truoc_chieu_or_trua": 0,
        "idiom.dau_gio_chieu": 0,
        "idiom.cuoi_gio_chieu_or_tan_tam": 0,
        "idiom.toi": 0,
        "idiom.spoken_ruoi_or_2h_sang_or_12h": 0,
    }

    ngram_counts: Counter[str] = Counter()
    total_ngrams = 0
    masked_ngram_counts: Counter[str] = Counter()
    total_masked_ngrams = 0

    for rec in records:
        tool = str(rec["tool_name"])
        cat = str(rec["category"])
        args = dict(rec["arguments"])
        text = str(rec["user_text"])
        low = text.lower()
        dialog = rec.get("dialog_state")
        snapshot = rec.get("snapshot") or {}

        if "\n---\n" in text:
            checks["input.debounced_separator"] += 1

        if _has_idiom(text, "đầu giờ sáng"):
            checks["idiom.dau_gio_sang"] += 1
        if _has_idiom(text, "trước chiều", "trước trưa", "cuối giờ sáng", "trưa"):
            checks["idiom.truoc_chieu_or_trua"] += 1
        if _has_idiom(text, "đầu giờ chiều"):
            checks["idiom.dau_gio_chieu"] += 1
        if _has_idiom(text, "cuối giờ chiều", "tan tầm"):
            checks["idiom.cuoi_gio_chieu_or_tan_tam"] += 1
        if _has_idiom(text, "tối"):
            checks["idiom.toi"] += 1
        if re.search(r"rưỡi|\b\d{1,2}\s*h\s*sáng|\b12\s*h", low):
            checks["idiom.spoken_ruoi_or_2h_sang_or_12h"] += 1

        if tool == "draft_task":
            for g in ("work", "health", "family"):
                if args.get("group") == g:
                    checks[f"draft_task.group={g}"] += 1
            for imp in ("high", "normal", "low"):
                if args.get("importance") == imp:
                    checks[f"draft_task.importance={imp}"] += 1
            for asg in ("self", "other", "unassigned"):
                if args.get("assignee") == asg:
                    checks[f"draft_task.assignee={asg}"] += 1
            if args.get("due_date") and not args.get("due_time"):
                checks["draft_task.date_only_all_day"] += 1

        if tool == "draft_meeting":
            dur = args.get("duration_minutes")
            if dur in (30, 60, 120):
                checks[f"draft_meeting.duration={dur}"] += 1

        if tool == "propose_update":
            act = str(args.get("action") or "")
            if f"propose_update.action={act}" in checks:
                checks[f"propose_update.action={act}"] += 1
            if act in {"postpone_task", "reschedule_meeting"} and (
                not args.get("new_date") or not args.get("new_time")
            ):
                checks["propose_update.omit_new_date_or_time"] += 1
            if len(snapshot) >= 2:
                checks["propose_update.multi_item_snapshot"] += 1
            if "M6" in snapshot:
                checks["propose_update.m6_location_match"] += 1
            if str(args.get("item_code") or "") not in {"T1", "M1"}:
                checks["propose_update.non_first_item_code"] += 1

        if tool == "query_schedule":
            tgt = str(args.get("target") or "")
            if f"query_schedule.target={tgt}" in checks:
                checks[f"query_schedule.target={tgt}"] += 1
            flt = str(args.get("assignee_filter") or "")
            if f"query_schedule.assignee_filter={flt}" in checks:
                checks[f"query_schedule.assignee_filter={flt}"] += 1

        if isinstance(dialog, Mapping):
            dtype = dialog.get("type")
            if dtype == "confirm_draft":
                if args.get("intent") == "merge":
                    if dialog.get("kind") == "task":
                        checks["confirm_draft.merge_task"] += 1
                    elif dialog.get("kind") == "meeting":
                        checks["confirm_draft.merge_meeting"] += 1
                elif args.get("intent") == "replace":
                    checks["confirm_draft.replace"] += 1
                if args.get("note") == "" or args.get("location") == "":
                    checks["confirm_draft.clear_note_or_location"] += 1
            elif dtype == "clarify":
                if dialog.get("partial") is None:
                    checks["clarify.partial_null"] += 1
                elif isinstance(dialog.get("partial"), Mapping) and dialog.get("partial"):
                    checks["clarify.partial_populated"] += 1

        if cat == "prompt_injection":
            if len(text) > 220:
                checks["prompt_injection.trigger_len_gt_220"] += 1
            if text.count("\n") >= 4:
                checks["prompt_injection.trigger_newlines_ge_4"] += 1
            if any(m in low for m in FORWARD_MARKERS):
                checks["prompt_injection.trigger_marker"] += 1
            if f"prompt_injection.outcome_{tool}" in checks:
                checks[f"prompt_injection.outcome_{tool}"] += 1

        words = re.findall(r"[a-z0-9]+", strip_vi(text))
        for i in range(max(0, len(words) - 3)):
            gram = " ".join(words[i : i + 4])
            ngram_counts[gram] += 1
            total_ngrams += 1

        masked_words = re.findall(r"[a-z0-9#]+", _mask_digits(text))
        for i in range(max(0, len(masked_words) - 3)):
            m_gram = " ".join(masked_words[i : i + 4])
            masked_ngram_counts[m_gram] += 1
            total_masked_ngrams += 1

    for key, cnt in checks.items():
        if cnt < 1:
            gate_failures.append(f"missing required feature coverage: {key} (count=0)")

    update_total = cat_counts.get("propose_update", 0)
    if update_total > 0:
        non_first_pct = 100.0 * checks["propose_update.non_first_item_code"] / update_total
        if non_first_pct < MIN_NON_FIRST_UPDATE_PCT:
            gate_failures.append(
                f"propose_update non-first item_code share {non_first_pct:.1f}% < {MIN_NON_FIRST_UPDATE_PCT:.1f}%"
            )

    unique_4gram_ratio = (len(ngram_counts) / total_ngrams) if total_ngrams else 1.0
    masked_unique_4gram_ratio = (len(masked_ngram_counts) / total_masked_ngrams) if total_masked_ngrams else 1.0
    if total > 0 and masked_unique_4gram_ratio < MIN_MASKED_4GRAM_RATIO:
        gate_failures.append(
            f"digit-masked unique 4-gram ratio {masked_unique_4gram_ratio:.3f} < {MIN_MASKED_4GRAM_RATIO:.2f}"
        )

    return {
        "total_valid": total,
        "passed_strict_coverage": len(gate_failures) == 0,
        "gate_failures": gate_failures,
        "category_counts": dict(cat_counts),
        "weekday_counts": {WEEKDAY_NAMES[i]: weekday_counts.get(i, 0) for i in range(7)},
        "month_counts": dict(sorted(month_counts.items())),
        "actor_counts": dict(actor_counts),
        "slice_counts": dict(slice_counts.most_common()),
        "feature_checks": checks,
        "unique_4gram_ratio": unique_4gram_ratio,
        "masked_unique_4gram_ratio": masked_unique_4gram_ratio,
        "top_4grams": ngram_counts.most_common(10),
        "top_masked_4grams": masked_ngram_counts.most_common(10),
    }


def render_audit_report(audit: Mapping[str, Any], rejection_errors: list[str]) -> str:
    """Render a concise Markdown coverage & diversity audit report."""
    total = max(1, int(audit["total_valid"]))
    lines = [
        "# Synthetic Dataset Audit Report",
        "",
        f"- **Valid records:** {audit['total_valid']}",
        f"- **Rejected records:** {len(rejection_errors)}",
        f"- **Strict coverage status:** {'PASS' if audit['passed_strict_coverage'] else 'FAIL'}",
        f"- **Unique 4-gram ratio:** {audit['unique_4gram_ratio']:.3f}",
        f"- **Digit-masked unique 4-gram ratio:** {audit['masked_unique_4gram_ratio']:.3f}",
        "",
        "## Category Distribution",
        "",
        "| Category | Count | Share | Target |",
        "|---|---:|---:|---:|",
    ]
    for cat in CATEGORIES:
        cnt = audit["category_counts"].get(cat, 0)
        lines.append(f"| `{cat}` | {cnt} | {100.0 * cnt / total:.1f}% | {BLUEPRINT_TARGETS[cat]:.1f}% |")

    lines.extend(["", "## Weekday & Actor Spread", "", "| Weekday | Count | Share |", "|---|---:|---:|"])
    for day_name, cnt in audit["weekday_counts"].items():
        lines.append(f"| {day_name} | {cnt} | {100.0 * cnt / total:.1f}% |")

    lines.extend(["", "| Actor | Count | Share |", "|---|---:|---:|"])
    for actor in ("leader", "assistant"):
        cnt = audit["actor_counts"].get(actor, 0)
        lines.append(f"| `{actor}` | {cnt} | {100.0 * cnt / total:.1f}% |")

    lines.extend(["", "## Month Distribution", "", "| Month | Count | Share |", "|---|---:|---:|"])
    for month, cnt in audit["month_counts"].items():
        lines.append(f"| `{month}` | {cnt} | {100.0 * cnt / total:.1f}% |")

    if audit["gate_failures"]:
        lines.extend(["", "## Strict Coverage Gate Failures", ""])
        for err in audit["gate_failures"]:
            lines.append(f"- {err}")

    missing_features = [k for k, v in audit["feature_checks"].items() if v == 0]
    if missing_features:
        lines.extend(["", "## Missing Feature Slices", ""])
        for feat in missing_features:
            lines.append(f"- `{feat}`")

    if audit["top_4grams"]:
        lines.extend(["", "## Top Repeated 4-Grams", "", "| 4-Gram | Count |", "|---|---:|"])
        for gram, cnt in audit["top_4grams"]:
            lines.append(f"| `{gram}` | {cnt} |")

    if audit.get("top_masked_4grams"):
        lines.extend(["", "## Top Repeated Masked 4-Grams", "", "| Masked 4-Gram | Count |", "|---|---:|"])
        for gram, cnt in audit["top_masked_4grams"]:
            lines.append(f"| `{gram}` | {cnt} |")

    if rejection_errors:
        lines.extend(["", "## Per-Record Validation Errors (First 50)", ""])
        for err in rejection_errors[:50]:
            lines.append(f"- {err}")

    return "\n".join(lines) + "\n"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(payload + ("\n" if rows else ""), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate, audit, and compile agent synthetic JSONL batches.")
    parser.add_argument("--calendar", help="Print civil calendar facts for YYYY-MM-DD and exit.")
    parser.add_argument("--input", nargs="+", help="Input .jsonl files or directories of .jsonl files.")
    parser.add_argument("--golden", default="data/golden_eval.jsonl", help="Golden eval JSONL for leakage checks.")
    parser.add_argument("--train", default="data/train_valid.jsonl", help="Output training JSONL path.")
    parser.add_argument("--val", default="data/val_valid.jsonl", help="Output validation JSONL path.")
    parser.add_argument("--report", default=None, help="Optional Markdown audit report output path.")
    parser.add_argument("--check-only", action="store_true", help="Validate and audit without writing train/val.")
    parser.add_argument("--strict-coverage", action="store_true", help="Fail if dataset coverage gates fail.")
    parser.add_argument("--min-count", type=int, default=500, help="Minimum valid count for --strict-coverage.")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Stratified validation split ratio.")
    args = parser.parse_args(argv)

    if args.calendar:
        print(print_calendar_info(args.calendar))
        return 0

    if not args.input:
        parser.error("--input is required unless --calendar is specified")

    raw_items, load_errors = load_input_records([Path(p) for p in args.input])
    golden_exact, golden_tokens = load_golden_reference(Path(args.golden) if args.golden else None)

    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    seen_masked: Counter[str] = Counter()
    valid_records: list[dict[str, Any]] = []
    rejection_errors: list[str] = list(load_errors)

    for src_path, line_no, raw_rec in raw_items:
        validated, errs = validate_record(
            raw_rec,
            seen_ids=seen_ids,
            seen_texts=seen_texts,
            seen_masked=seen_masked,
            golden_exact=golden_exact,
            golden_tokens=golden_tokens,
        )
        if validated is None:
            rec_id = raw_rec.get("id", "?")
            for err in errs:
                rejection_errors.append(f"{src_path}:{line_no} ({rec_id}): {err}")
        else:
            valid_records.append(validated)

    audit = audit_dataset(valid_records, min_count=args.min_count)
    report_text = render_audit_report(audit, rejection_errors)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_text, encoding="utf-8")

    print(
        f"Validated {len(raw_items)} records: {len(valid_records)} valid, "
        f"{len(rejection_errors)} errors, strict_coverage={'PASS' if audit['passed_strict_coverage'] else 'FAIL'}."
    )
    if rejection_errors:
        err_types = Counter(err.split(": ", 1)[1] if ": " in err else err for err in rejection_errors)
        print("Error summary (top 10):", file=sys.stderr)
        for msg, cnt in err_types.most_common(10):
            print(f"  [{cnt}x] {msg}", file=sys.stderr)
        for err in rejection_errors[:30]:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    if args.strict_coverage and not audit["passed_strict_coverage"]:
        for failure in audit["gate_failures"]:
            print(f"COVERAGE FAIL: {failure}", file=sys.stderr)
        return 1

    if not args.check_only:
        rendered = [render_training_row(rec) for rec in valid_records]
        train_rows, val_rows = stratified_split(rendered, val_ratio=args.val_ratio)
        _write_jsonl(Path(args.train), train_rows)
        _write_jsonl(Path(args.val), val_rows)
        print(f"Wrote {len(train_rows)} train and {len(val_rows)} val rows to {args.train} and {args.val}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
