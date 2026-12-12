import sqlite3
from pathlib import Path


DATABASE_FILE = Path("data/processed/inventory_assistant.sqlite3")


def _connect():
    DATABASE_FILE.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_FILE)
    connection.row_factory = sqlite3.Row

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS recommendation_snapshots (
            run_id TEXT NOT NULL,
            store_id TEXT NOT NULL,
            product_id TEXT NOT NULL,
            on_hand REAL,
            forecast_30_day_units REAL,
            reorder_point REAL,
            suggested_order_qty INTEGER,
            status TEXT,
            forecast_confidence TEXT,
            captured_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (run_id, store_id, product_id)
        )
        """
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS approval_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            store_id TEXT NOT NULL,
            product_id TEXT NOT NULL,
            decision TEXT NOT NULL
                CHECK (decision IN ('approved', 'rejected')),
            suggested_order_qty INTEGER NOT NULL,
            actor TEXT NOT NULL,
            decided_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    connection.commit()
    return connection


def save_recommendation_snapshot(run_id: str, plan) -> None:
    """Save the calculated recommendation rows for one analysis run."""
    with _connect() as connection:
        for row in plan.to_dict("records"):
            connection.execute(
                """
                INSERT OR REPLACE INTO recommendation_snapshots (
                    run_id,
                    store_id,
                    product_id,
                    on_hand,
                    forecast_30_day_units,
                    reorder_point,
                    suggested_order_qty,
                    status,
                    forecast_confidence
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    str(row.get("store", "")),
                    str(row["product_id"]),
                    row.get("on_hand"),
                    row.get("forecast_30_day_units"),
                    row.get("reorder_point"),
                    int(row.get("suggested_order_qty", 0)),
                    row.get("status"),
                    row.get("forecast_confidence"),
                ),
            )


def record_approval(
    run_id: str,
    store_id: str,
    product_id: str,
    decision: str,
    suggested_order_qty: int,
    actor: str = "demo_manager",
) -> None:
    """Append an approval decision. This does not create an order."""
    if decision not in ("approved", "rejected"):
        raise ValueError("Decision must be 'approved' or 'rejected'.")

    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO approval_events (
                run_id,
                store_id,
                product_id,
                decision,
                suggested_order_qty,
                actor
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                str(store_id),
                str(product_id),
                decision,
                int(suggested_order_qty),
                actor,
            ),
        )


def get_latest_approval(
    run_id: str,
    store_id: str,
    product_id: str,
):
    """Return the most recent decision for this recommendation, if any."""
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT decision, suggested_order_qty, actor, decided_at
            FROM approval_events
            WHERE run_id = ? AND store_id = ? AND product_id = ?
            ORDER BY event_id DESC
            LIMIT 1
            """,
            (run_id, str(store_id), str(product_id)),
        ).fetchone()

    return dict(row) if row else None