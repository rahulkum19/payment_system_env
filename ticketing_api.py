"""
Lightweight REST Ticketing Service (FastAPI + SQLite).
Simulates an external incident tracker (like Jira / PagerDuty) so monitors
can auto-open alerts and SRE agents can triage and update tickets via HTTP.
"""

from datetime import datetime, timezone
import os
import sqlite3
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

DB_PATH = os.environ.get("TICKETS_DB_PATH", "tickets.db")

app = FastAPI(title="Payment Company Incident Ticketing API")


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db() -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id TEXT PRIMARY KEY,
                priority TEXT NOT NULL,
                status TEXT NOT NULL,
                service TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                resolution_note TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )


_init_db()


class TicketCreate(BaseModel):
    id: str
    priority: str = "P1"
    service: str = "payments"
    title: str
    description: str


class TicketUpdate(BaseModel):
    status: Optional[Literal["OPEN", "IN_PROGRESS", "RESOLVED"]] = None
    resolution_note: Optional[str] = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/admin/reset")
def reset_tickets() -> dict[str, str]:
    """Internal endpoint called by the OpenEnv harness between episodes."""
    with _get_conn() as conn:
        conn.execute("DELETE FROM tickets")
    return {"status": "cleared"}


@app.get("/tickets")
def list_tickets(status: Optional[str] = None) -> list[dict]:
    with _get_conn() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM tickets WHERE status = ? ORDER BY priority ASC, id ASC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM tickets ORDER BY priority ASC, id ASC"
            ).fetchall()
    return [dict(r) for r in rows]


@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: str) -> dict:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    return dict(row)


@app.post("/tickets", status_code=201)
def create_ticket(ticket: TicketCreate) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO tickets
                (id, priority, status, service, title, description, resolution_note, created_at, updated_at)
            VALUES (?, ?, 'OPEN', ?, ?, ?, '', ?, ?)
            """,
            (
                ticket.id,
                ticket.priority,
                ticket.service,
                ticket.title,
                ticket.description,
                now,
                now,
            ),
        )
    return get_ticket(ticket.id)


@app.patch("/tickets/{ticket_id}")
def update_ticket(ticket_id: str, patch: TicketUpdate) -> dict:
    existing = get_ticket(ticket_id)
    new_status = patch.status if patch.status is not None else existing["status"]
    new_note = (
        patch.resolution_note
        if patch.resolution_note is not None
        else existing["resolution_note"]
    )
    now = datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        conn.execute(
            "UPDATE tickets SET status = ?, resolution_note = ?, updated_at = ? WHERE id = ?",
            (new_status, new_note, now, ticket_id),
        )
    return get_ticket(ticket_id)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("TICKETING_PORT", "8090"))
    uvicorn.run(app, host="127.0.0.1", port=port)
