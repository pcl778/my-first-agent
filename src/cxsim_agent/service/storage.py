import json
import logging
import re
import sqlite3
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ..acl import redact_unauthorized_doc_ids
from ..schemas import DocumentMeta, InternalTrace, PublicResponse, QueryRequest
from .schemas import (
    AuditTraceRecord,
    FeedbackRequest,
    FeedbackResponse,
    FeedbackSummary,
    TicketRecord,
)

logger = logging.getLogger(__name__)
_TICKET_COLUMNS = ("idempotency_key", "resolution_note", "resolved_by", "resolved_at", "candidate_case_id")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _mounted_tools(trace: InternalTrace) -> list[str]:
    raw = trace.evidence_signals.get("mounted_tools")
    if isinstance(raw, str):
        return [item.strip() for item in raw.split(",") if item.strip()]
    return []


class ServiceStorage:
    def __init__(self, db_path: Path, fallback_jsonl: Path, candidate_cases_jsonl: Path | None = None):
        self.db_path = Path(db_path)
        self.fallback_jsonl = Path(fallback_jsonl)
        self.candidate_cases_jsonl = Path(candidate_cases_jsonl) if candidate_cases_jsonl else self.fallback_jsonl.parent / "candidate_cases.jsonl"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.fallback_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.audit_write_failures = 0
        self._lock = threading.RLock()
        self.connection = sqlite3.connect(self.db_path, check_same_thread=False, timeout=5)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA busy_timeout=5000")
        self._create_tables()

    def close(self) -> None:
        with self._lock:
            self.connection.close()

    def export_m5_snapshot(self, destination: Path) -> None:
        """After stopping writes, point the legacy service at this separate 10-column copy.

        M5 uses SELECT * with extra=forbid and positional INSERT. Keep the M6 database
        intact so resolution and idempotency metadata remain available for recovery.
        """
        destination.touch(exist_ok=False, mode=0o600)
        try:
            snapshot = sqlite3.connect(destination)
            try:
                with self._lock:
                    self.connection.backup(snapshot)
                with snapshot:
                    snapshot.execute("BEGIN IMMEDIATE")
                    snapshot.execute("DROP INDEX idx_tickets_idem")
                    for name in _TICKET_COLUMNS:
                        snapshot.execute(f"ALTER TABLE escalation_tickets DROP COLUMN {name}")
            finally:
                snapshot.close()
        except Exception:
            destination.unlink(missing_ok=True)
            raise

    def _create_tables(self) -> None:
        with self._lock:
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS audit_traces (
                    request_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, tenant_id TEXT NOT NULL,
                    user_id TEXT NOT NULL, thread_id TEXT NOT NULL, route_taken TEXT NOT NULL,
                    mounted_tools TEXT NOT NULL, node_trace_json TEXT NOT NULL, tool_calls_json TEXT NOT NULL,
                    token_usage_json TEXT NOT NULL, latency_ms_json TEXT NOT NULL, internal_reason TEXT NOT NULL,
                    status TEXT NOT NULL, trace_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS escalation_tickets (
                    ticket_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, status TEXT NOT NULL,
                    request_id TEXT NOT NULL, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL, reason TEXT NOT NULL, user_query TEXT NOT NULL, safe_summary TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS user_feedback (
                    feedback_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, request_id TEXT NOT NULL,
                    ticket_id TEXT, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, resolved INTEGER NOT NULL,
                    rating INTEGER NOT NULL, feedback_type TEXT NOT NULL, comment TEXT NOT NULL
                );
                """
            )
            with self.connection:
                self.connection.execute("BEGIN IMMEDIATE")
                columns = {row[1] for row in self.connection.execute("PRAGMA table_info(escalation_tickets)")}
                for name in _TICKET_COLUMNS:
                    if name not in columns:
                        self.connection.execute(f"ALTER TABLE escalation_tickets ADD COLUMN {name} TEXT")
                self.connection.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_tickets_idem "
                    "ON escalation_tickets(tenant_id, user_id, idempotency_key) WHERE idempotency_key IS NOT NULL"
                )

    def record_audit(self, trace: InternalTrace, *, status: str, thread_id: str) -> None:
        payload = trace.model_dump(mode="json")
        with self._lock, self.connection:
            self.connection.execute(
                """INSERT OR REPLACE INTO audit_traces
                (request_id, created_at, tenant_id, user_id, thread_id, route_taken, mounted_tools,
                 node_trace_json, tool_calls_json, token_usage_json, latency_ms_json, internal_reason,
                 status, trace_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    trace.request_id, _now(), trace.tenant_id, trace.user_id, thread_id,
                    trace.route_taken, _json(_mounted_tools(trace)),
                    _json(trace.node_trace), _json([call.model_dump(mode="json") for call in trace.tool_calls]),
                    _json(trace.token_usage), _json(trace.latency_ms), trace.internal_reason,
                    status, _json(payload),
                ),
            )

    @staticmethod
    def _audit_trace(row: sqlite3.Row) -> AuditTraceRecord:
        raw_trace = json.loads(row["trace_json"]) if row["trace_json"] else {}
        return AuditTraceRecord(
            request_id=row["request_id"],
            created_at=row["created_at"],
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            thread_id=row["thread_id"],
            status=row["status"],
            route_taken=row["route_taken"],
            internal_reason=row["internal_reason"],
            mounted_tools=json.loads(row["mounted_tools"]) if row["mounted_tools"] else [],
            node_trace=json.loads(row["node_trace_json"]) if row["node_trace_json"] else [],
            tool_calls=json.loads(row["tool_calls_json"]) if row["tool_calls_json"] else [],
            token_usage=json.loads(row["token_usage_json"]) if row["token_usage_json"] else {},
            latency_ms=json.loads(row["latency_ms_json"]) if row["latency_ms_json"] else {},
            llm_calls=int(raw_trace.get("llm_calls", 0)),
            steps=int(raw_trace.get("steps", 0)),
            clarification_turns=int(raw_trace.get("clarification_turns", 0)),
            evidence_signals=dict(raw_trace.get("evidence_signals") or {}),
            retrieved_chunks=list(raw_trace.get("retrieved_chunks") or []),
        )

    def list_audit_traces(
        self, *, tenant_id: str, limit: int = 20, thread_id: str | None = None
    ) -> list[AuditTraceRecord]:
        query = "SELECT * FROM audit_traces WHERE tenant_id = ?"
        args: list[object] = [tenant_id]
        if thread_id is not None:
            query += " AND thread_id = ?"
            args.append(thread_id)
        query += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self.connection.execute(query, args).fetchall()
        return [self._audit_trace(row) for row in rows]

    def get_audit_trace(self, request_id: str, *, tenant_id: str) -> AuditTraceRecord | None:
        with self._lock:
            row = self.connection.execute(
                "SELECT * FROM audit_traces WHERE request_id = ? AND tenant_id = ?",
                (request_id, tenant_id),
            ).fetchone()
        return self._audit_trace(row) if row else None

    def record_audit_safe(self, trace: InternalTrace, *, status: str, thread_id: str) -> bool:
        try:
            self.record_audit(trace, status=status, thread_id=thread_id)
            return True
        except Exception as exc:
            logger.exception("audit write failed for request %s", trace.request_id)
            record = {
                "error": str(exc), "failed_at": _now(), "request_id": trace.request_id,
                "tenant_id": trace.tenant_id, "user_id": trace.user_id, "thread_id": thread_id,
                "status": status, "trace": trace.model_dump(mode="json"),
            }
            with self._lock:
                self.audit_write_failures += 1
                try:
                    with self.fallback_jsonl.open("a", encoding="utf-8") as file:
                        file.write(_json(record) + "\n")
                except Exception:
                    logger.exception("audit fallback write failed for request %s", trace.request_id)
            return False

    def create_ticket(
        self,
        *,
        request: QueryRequest,
        response: PublicResponse,
        trace: InternalTrace,
        docs: Sequence[DocumentMeta],
        idempotency_key: str | None = None,
    ) -> TicketRecord:
        reason = next(
            (str(call.arguments.get("reason", "")) for call in trace.tool_calls if call.tool_name == "escalate_to_human"),
            "escalated_to_human",
        )
        reason, _ = redact_unauthorized_doc_ids(reason, request.user, docs)
        question, _ = redact_unauthorized_doc_ids(request.question, request.user, docs)
        answer, _ = redact_unauthorized_doc_ids(response.answer_text, request.user, docs)
        now = datetime.now(UTC)
        created_at = now.isoformat()
        day = now.strftime("%Y%m%d")
        prefix = f"TICKET-{day}-"
        with self._lock, self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            if idempotency_key is not None:
                existing = self.connection.execute(
                    "SELECT * FROM escalation_tickets WHERE tenant_id=? AND user_id=? AND idempotency_key=?",
                    (request.user.tenant_id, request.user.user_id, idempotency_key),
                ).fetchone()
                if existing:
                    return self._ticket(existing)
            row = self.connection.execute(
                "SELECT COALESCE(MAX(CAST(substr(ticket_id, ?) AS INTEGER)), 0) + 1 AS n "
                "FROM escalation_tickets WHERE ticket_id LIKE ?",
                (len(prefix) + 1, f"{prefix}%"),
            ).fetchone()
            ticket_id = f"{prefix}{row['n']:03d}"
            self.connection.execute(
                """INSERT INTO escalation_tickets
                (ticket_id, created_at, status, request_id, tenant_id, user_id, thread_id,
                 reason, user_query, safe_summary, idempotency_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (ticket_id, created_at, "open", trace.request_id, request.user.tenant_id,
                 request.user.user_id, request.thread_id, reason, question, answer[:240], idempotency_key),
            )
        return TicketRecord(
            idempotency_key=idempotency_key,
            ticket_id=ticket_id, status="open", request_id=trace.request_id,
            tenant_id=request.user.tenant_id, user_id=request.user.user_id,
            thread_id=request.thread_id, reason=reason, user_query=question,
            safe_summary=answer[:240], created_at=created_at,
        )

    @staticmethod
    def _ticket(row: sqlite3.Row) -> TicketRecord:
        return TicketRecord(**dict(row))

    def list_tickets(
        self, *, tenant_id: str, user_id: str, request_id: str | None = None
    ) -> list[TicketRecord]:
        query = "SELECT * FROM escalation_tickets WHERE tenant_id = ? AND user_id = ?"
        args: list[str] = [tenant_id, user_id]
        if request_id is not None:
            query += " AND request_id = ?"
            args.append(request_id)
        with self._lock:
            rows = self.connection.execute(query + " ORDER BY created_at", args).fetchall()
        return [self._ticket(row) for row in rows]

    def get_ticket(
        self, ticket_id: str, *, tenant_id: str, user_id: str
    ) -> TicketRecord | None:
        with self._lock:
            row = self.connection.execute(
                "SELECT * FROM escalation_tickets WHERE ticket_id = ? AND tenant_id = ? AND user_id = ?",
                (ticket_id, tenant_id, user_id),
            ).fetchone()
        return self._ticket(row) if row else None

    def list_tenant_tickets(self, tenant_id: str, status: str | None = None) -> list[TicketRecord]:
        with self._lock:
            rows = self.connection.execute(
                "SELECT * FROM escalation_tickets WHERE tenant_id=? AND (? IS NULL OR status=?) ORDER BY created_at",
                (tenant_id, status, status),
            ).fetchall()
        return [self._ticket(row) for row in rows]

    def resolve_ticket(
        self, ticket_id: str, *, tenant_id: str, resolver_id: str, resolution_note: str,
        export_candidate_case: bool = True, suggested_category: str = "refusal_out_of_scope",
    ) -> TicketRecord | None:
        # Resolver may have more access than the requester. Mask document IDs conservatively.
        def mask(text: str) -> str:
            return re.sub(r"DOC-[A-Z]{3}-\d{2}", "相关制度", text, flags=re.IGNORECASE)

        def draft_text(text: str) -> str:
            text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[邮箱]", mask(text))
            return re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "[手机号]", text)

        with self._lock, self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            row = self.connection.execute(
                "SELECT * FROM escalation_tickets WHERE ticket_id=? AND tenant_id=?", (ticket_id, tenant_id)
            ).fetchone()
            if not row:
                return None
            ticket = self._ticket(row)
            now = datetime.now(UTC)
            if ticket.status == "open":
                ticket.status = "resolved"
                ticket.resolution_note = mask(resolution_note)
                ticket.resolved_by = resolver_id
                ticket.resolved_at = now.isoformat()
            export = export_candidate_case and not ticket.candidate_case_id
            if export:
                ticket.candidate_case_id = f"CAND-{now:%Y%m%d}-{uuid4().hex[:6]}"
            self.connection.execute(
                """UPDATE escalation_tickets SET status='resolved', resolution_note=:resolution_note,
                resolved_by=:resolved_by, resolved_at=:resolved_at, candidate_case_id=:candidate_case_id
                WHERE ticket_id=:ticket_id AND tenant_id=:tenant_id""", ticket.model_dump(),
            )
            if export:
                draft = {
                    "candidate_case_id": ticket.candidate_case_id, "review_status": "pending_human_review",
                    "source_ticket_id": ticket_id, "source_request_id": ticket.request_id, "tenant_id": tenant_id,
                    "suggested_category": suggested_category, "question": draft_text(ticket.user_query),
                    "human_resolution_note": draft_text(ticket.resolution_note or ""), "created_at": now.isoformat(),
                }
                self.candidate_cases_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with self.candidate_cases_jsonl.open("a", encoding="utf-8") as file:
                    file.write(_json(draft) + "\n")
            return ticket

    def record_feedback(self, payload: FeedbackRequest) -> FeedbackResponse:
        feedback_id, created_at = f"FEEDBACK-{uuid4().hex}", _now()
        with self._lock, self.connection:
            self.connection.execute(
                "INSERT INTO user_feedback VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    feedback_id, created_at, payload.request_id, payload.ticket_id,
                    payload.user.tenant_id, payload.user.user_id,
                    int(payload.resolved), payload.rating, payload.feedback_type, payload.comment,
                ),
            )
        return FeedbackResponse(feedback_id=feedback_id, created_at=created_at)

    def feedback_summary(self, tenant_id: str) -> FeedbackSummary:
        with self._lock:
            rows = self.connection.execute(
                "SELECT resolved, rating, feedback_type FROM user_feedback WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchall()
        by_type: dict[str, int] = {}
        for row in rows:
            by_type[row["feedback_type"]] = by_type.get(row["feedback_type"], 0) + 1
        return FeedbackSummary(
            tenant_id=tenant_id,
            total=len(rows),
            resolved_rate=(sum(row["resolved"] for row in rows) / len(rows) if rows else None),
            avg_rating=(sum(row["rating"] for row in rows) / len(rows) if rows else None),
            by_type=by_type,
        )
