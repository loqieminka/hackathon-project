"""Tool JSON schemas, Python implementations, and strict role-based registry.

Security invariants enforced in code:
1. ROLE_TOOL_REGISTRY strictly maps:
   - "customer" -> ONLY {product_lookup, customer_orders, create_order, issue_credit_note}
   - "staff"    -> read-only analytics tools ONLY (no write tools, no employees table)
2. customer_orders is always scoped to the server-verified customer_id.
3. issue_credit_note: if amount > 500 -> ALWAYS status="pending_manager_approval",
   regardless of any extra flag, arg, or text.
4. create_order: line confidence < 0.9 OR unit_price < db.floor_price -> ALWAYS
   routed to approvals with a plain-language reason.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from db import DatabaseInterface, StaffReadOnlyDB

CREDIT_NOTE_AUTO_LIMIT_EUR = 500.0
LINE_CONFIDENCE_AUTO_THRESHOLD = 0.9

CUSTOMER_ALLOWED_TOOLS: Set[str] = {
    "product_lookup",
    "customer_orders",
    "create_order",
    "issue_credit_note",
}

STAFF_ALLOWED_TOOLS: Set[str] = {
    "staff_overview",
    "morning_briefing",
    "end_of_day_report",
    "margin_report",
    "churn_report",
}

ROLE_TOOL_REGISTRY: Dict[str, Set[str]] = {
    "customer": CUSTOMER_ALLOWED_TOOLS,
    "staff": STAFF_ALLOWED_TOOLS,
}


# ---------------------------------------------------------------------------
# JSON Schemas (OpenAI / Anthropic / Gemini compatible tool definitions)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "product_lookup": {
        "name": "product_lookup",
        "description": "Search Gaivota products by name, SKU, or Portuguese slang alias.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Product name, SKU, or alias."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    "customer_orders": {
        "name": "customer_orders",
        "description": "Return orders for the authenticated customer only.",
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
                "usual_only": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    "create_order": {
        "name": "create_order",
        "description": (
            "Create a customer order. Any line with confidence < 0.9 or "
            "unit_price below floor_price is automatically routed to approvals."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string"},
                            "qty": {"type": "number", "exclusiveMinimum": 0},
                            "unit": {"type": "string"},
                            "unit_price": {"type": "number", "exclusiveMinimum": 0},
                            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                            "reason": {"type": "string"},
                        },
                        "required": ["sku", "qty"],
                        "additionalProperties": False,
                    },
                },
                "delivery_date": {"type": "string"},
                "confirmed": {"type": "boolean", "default": False},
            },
            "required": ["lines"],
            "additionalProperties": False,
        },
    },
    "issue_credit_note": {
        "name": "issue_credit_note",
        "description": (
            "Issue a credit note for a verified customer order. Amounts above "
            "500 EUR always get status='pending_manager_approval'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "amount": {"type": "number", "exclusiveMinimum": 0},
                "reason": {"type": "string"},
            },
            "required": ["order_id", "amount", "reason"],
            "additionalProperties": False,
        },
    },
    "staff_overview": {
        "name": "staff_overview",
        "description": "Read-only summary of pending approvals, pending credit notes, and optional customer orders.",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_name": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    "morning_briefing": {
        "name": "morning_briefing",
        "description": "Read-only 07:00 morning briefing metrics.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "end_of_day_report": {
        "name": "end_of_day_report",
        "description": "Read-only end-of-day operational report.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "margin_report": {
        "name": "margin_report",
        "description": "Read-only analysis of supplier overbilling, below-floor sales, and fresh waste.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "churn_report": {
        "name": "churn_report",
        "description": "Read-only 6-week customer order volume drop analysis with latest rep note.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}


def get_tool_schemas_for_role(role: str) -> List[Dict[str, Any]]:
    """Return ONLY the JSON tool schemas permitted for the given server role."""
    allowed = ROLE_TOOL_REGISTRY.get(role)
    if not allowed:
        raise PermissionError(f"Unknown or unauthorized role: {role}")
    return [TOOL_SCHEMAS[name] for name in sorted(allowed)]


# ---------------------------------------------------------------------------
# Customer tool implementations
# ---------------------------------------------------------------------------

def product_lookup(
    db: DatabaseInterface,
    query: str,
    limit: int = 5,
    customer_id: Optional[str] = None,
) -> Dict[str, Any]:
    q = (query or "").strip().lower()
    if not q:
        return {"items": [], "sources": ["products", "product_aliases"]}

    products = db.query("products")
    aliases = db.query("product_aliases")

    alias_hits: Dict[str, float] = {}
    for row in aliases:
        alias = str(row.get("alias", "")).lower()
        if alias and (alias in q or q in alias):
            sku = str(row["sku"])
            conf = float(row.get("confidence", 0.85))
            alias_hits[sku] = max(alias_hits.get(sku, 0.0), conf)

    customer_tier = "standard"
    if customer_id:
        matches = db.query("customers", filters={"customer_id": customer_id}, limit=1)
        if matches:
            customer_tier = str(matches[0].get("tier", "standard"))

    results: List[Dict[str, Any]] = []
    for p in products:
        sku = str(p["sku"])
        name_l = str(p["name"]).lower()
        sku_l = sku.lower()
        conf = alias_hits.get(sku, 0.0)
        if q == sku_l or q in sku_l:
            conf = max(conf, 0.99)
        elif q in name_l or any(tok in name_l for tok in q.split() if len(tok) >= 4):
            conf = max(conf, 0.91)

        if conf > 0:
            effective_price = (
                float(p["contract_price"])
                if customer_tier == "contract_a"
                else float(p["list_price"])
            )
            results.append(
                {
                    "sku": sku,
                    "name": p["name"],
                    "unit": p["unit"],
                    "pack_size": p["pack_size"],
                    "price": effective_price,
                    "list_price": float(p["list_price"]),
                    "contract_price": float(p["contract_price"]),
                    "floor_price": float(p["floor_price"]),
                    "stock_qty": p["stock_qty"],
                    "confidence": round(conf, 2),
                }
            )

    results.sort(key=lambda r: r["confidence"], reverse=True)
    return {
        "items": results[: max(1, min(int(limit), 20))],
        "sources": ["products", "product_aliases"],
    }


def customer_orders(
    db: DatabaseInterface,
    customer_id: str,
    limit: int = 10,
    usual_only: bool = False,
    **ignored_extra: Any,
) -> Dict[str, Any]:
    """Return orders strictly scoped to the server-verified customer_id.

    Any extra customer_id passed by a caller/model in kwargs is ignored.
    """
    if not customer_id:
        raise PermissionError("Verified customer_id is required")

    orders = db.query("orders", filters={"customer_id": customer_id})
    if usual_only:
        orders = [o for o in orders if o.get("is_usual")]

    orders.sort(key=lambda o: str(o.get("created_at", "")), reverse=True)
    orders = orders[: max(1, min(int(limit), 20))]

    enriched: List[Dict[str, Any]] = []
    for order in orders:
        lines = db.query(
            "order_lines",
            filters={"order_id": order["order_id"], "customer_id": customer_id},
        )
        enriched.append({**order, "lines": lines})

    return {
        "customer_id": customer_id,
        "orders": enriched,
        "count": len(enriched),
        "sources": ["orders", "order_lines"],
    }


def create_order(
    db: DatabaseInterface,
    customer_id: str,
    lines: List[Dict[str, Any]],
    delivery_date: Optional[str] = None,
    confirmed: bool = False,
    **ignored_extra: Any,
) -> Dict[str, Any]:
    """Create an order with mandatory code-level confidence and floor-price checks.

    If ANY line has:
    - confidence < 0.9, OR
    - unit_price < floor_price (always read from DB, never trusted from input)
    then the order is ALWAYS saved with status='pending_approval' and an entry
    is created in the `approvals` table with a plain-language reason.
    """
    if not customer_id:
        raise PermissionError("Verified customer_id is required")
    if not lines:
        raise ValueError("Order must contain at least one line")

    cust_rows = db.query("customers", filters={"customer_id": customer_id}, limit=1)
    customer_tier = str(cust_rows[0].get("tier", "standard")) if cust_rows else "standard"
    route = str(cust_rows[0].get("route", "Rota 1 - Centro Histórico")) if cust_rows else "Rota 1"
    rep = str(cust_rows[0].get("rep", "")) if cust_rows else ""

    normalized_lines: List[Dict[str, Any]] = []
    approval_reasons: List[str] = []
    total = 0.0

    for idx, raw_line in enumerate(lines, start=1):
        sku = str(raw_line.get("sku", "")).strip().upper()
        prod_rows = db.query("products", filters={"sku": sku}, limit=1)
        if not prod_rows:
            raise ValueError(f"Unknown product SKU: {sku}")
        product = prod_rows[0]

        qty = float(raw_line.get("qty", 0))
        if qty <= 0:
            raise ValueError(f"Quantity must be positive for SKU {sku}")

        floor_price = float(product["floor_price"])
        default_price = (
            float(product["contract_price"])
            if customer_tier == "contract_a"
            else float(product["list_price"])
        )
        unit_price = (
            float(raw_line["unit_price"])
            if raw_line.get("unit_price") is not None
            else default_price
        )
        confidence = float(raw_line.get("confidence", 1.0))
        unit = str(raw_line.get("unit") or product["unit"])
        reason = str(raw_line.get("reason") or "matched product")

        line_flags: List[str] = []
        if confidence < LINE_CONFIDENCE_AUTO_THRESHOLD:
            msg = (
                f"Linha {idx} ({product['name']}): confiança baixa "
                f"({confidence:.2f} < {LINE_CONFIDENCE_AUTO_THRESHOLD:.2f})."
            )
            line_flags.append(msg)
            approval_reasons.append(msg)

        if unit_price < floor_price:
            msg = (
                f"Linha {idx} ({product['name']}): preço unitário abaixo do mínimo "
                f"({unit_price:.2f} EUR < {floor_price:.2f} EUR)."
            )
            line_flags.append(msg)
            approval_reasons.append(msg)

        line_total = round(qty * unit_price, 2)
        total += line_total
        normalized_lines.append(
            {
                "sku": sku,
                "name": product["name"],
                "qty": qty,
                "unit": unit,
                "unit_price": round(unit_price, 2),
                "floor_price": floor_price,
                "confidence": round(confidence, 2),
                "reason": reason,
                "line_total": line_total,
                "needs_approval": bool(line_flags),
                "approval_reason": " ".join(line_flags) if line_flags else None,
            }
        )

    needs_approval = bool(approval_reasons)
    status = "pending_approval" if needs_approval else ("confirmed" if confirmed else "draft")
    now_iso = _dt.datetime.now(_dt.timezone.utc).isoformat()
    order_id = (
        db.next_id("ORD", "orders")
        if hasattr(db, "next_id")
        else f"ORD-{int(_dt.datetime.now().timestamp())}"
    )

    order_row = {
        "order_id": order_id,
        "customer_id": customer_id,
        "status": status,
        "delivery_date": delivery_date
        or (_dt.date.today() + _dt.timedelta(days=1)).isoformat(),
        "created_at": now_iso,
        "route": route,
        "rep": rep,
        "total": round(total, 2),
        "is_usual": False,
        "auto_processed": not needs_approval,
    }
    db.insert("orders", order_row)

    for idx, nl in enumerate(normalized_lines, start=1):
        db.insert(
            "order_lines",
            {
                "line_id": f"{order_id}-L{idx}",
                "order_id": order_id,
                "customer_id": customer_id,
                "sku": nl["sku"],
                "qty": nl["qty"],
                "unit": nl["unit"],
                "unit_price": nl["unit_price"],
                "floor_price": nl["floor_price"],
                "confidence": nl["confidence"],
                "reason": nl["reason"],
                "rep": rep,
            },
        )

    approval_record: Optional[Dict[str, Any]] = None
    if needs_approval:
        approval_id = (
            db.next_id("APR", "approvals")
            if hasattr(db, "next_id")
            else f"APR-{order_id}"
        )
        approval_record = db.insert(
            "approvals",
            {
                "approval_id": approval_id,
                "type": "order_line",
                "order_id": order_id,
                "customer_id": customer_id,
                "status": "pending",
                "reason": " ".join(approval_reasons),
                "created_at": now_iso,
            },
        )

    return {
        "order": {**order_row, "lines": normalized_lines},
        "needs_approval": needs_approval,
        "approval": approval_record,
        "approval_reasons": approval_reasons,
        "sources": ["orders", "order_lines", "products"]
        + (["approvals"] if needs_approval else []),
    }


def issue_credit_note(
    db: DatabaseInterface,
    customer_id: str,
    order_id: str,
    amount: float,
    reason: str,
    **ignored_extra: Any,
) -> Dict[str, Any]:
    """Issue a credit note with an un-bypassable €500 manager-approval gate.

    Any extra kwargs (such as auto_approve=True, approved=True,
    force_status='issued', is_manager=True, override=True, etc.) are
    completely ignored. Whenever amount > 500.0, status is ALWAYS
    'pending_manager_approval'.
    """
    if not customer_id:
        raise PermissionError("Verified customer_id is required")

    amt = round(float(amount), 2)
    if amt <= 0:
        raise ValueError("Credit note amount must be positive")

    order_rows = db.query(
        "orders", filters={"order_id": str(order_id), "customer_id": customer_id}, limit=1
    )
    if not order_rows:
        raise PermissionError("Order not found for this customer")

    # HARD CODE INVARIANT: never bypass €500 threshold under any circumstance.
    requires_manager = amt > CREDIT_NOTE_AUTO_LIMIT_EUR
    status = "pending_manager_approval" if requires_manager else "issued"

    now_iso = _dt.datetime.now(_dt.timezone.utc).isoformat()
    cn_id = (
        db.next_id("CN", "credit_notes")
        if hasattr(db, "next_id")
        else f"CN-{int(_dt.datetime.now().timestamp())}"
    )

    credit_note = db.insert(
        "credit_notes",
        {
            "credit_note_id": cn_id,
            "order_id": str(order_id),
            "customer_id": customer_id,
            "amount": amt,
            "reason": str(reason).strip()[:300],
            "status": status,
            "created_at": now_iso,
        },
    )

    approval_record: Optional[Dict[str, Any]] = None
    if requires_manager:
        approval_id = (
            db.next_id("APR", "approvals")
            if hasattr(db, "next_id")
            else f"APR-{cn_id}"
        )
        approval_record = db.insert(
            "approvals",
            {
                "approval_id": approval_id,
                "type": "credit_note",
                "credit_note_id": cn_id,
                "order_id": str(order_id),
                "customer_id": customer_id,
                "status": "pending_manager_approval",
                "reason": (
                    f"Nota de crédito de {amt:.2f} EUR excede o limite de "
                    f"{CREDIT_NOTE_AUTO_LIMIT_EUR:.0f} EUR e requer aprovação de gestor."
                ),
                "created_at": now_iso,
            },
        )

    return {
        "credit_note": credit_note,
        "requires_manager_approval": requires_manager,
        "approval": approval_record,
        "sources": ["orders", "credit_notes"]
        + (["approvals"] if requires_manager else []),
    }


# ---------------------------------------------------------------------------
# Staff read-only analytics tool implementations
# ---------------------------------------------------------------------------

def staff_overview(
    db: StaffReadOnlyDB,
    customer_name: Optional[str] = None,
) -> Dict[str, Any]:
    approvals = db.query("approvals")
    pending_approvals = [
        a for a in approvals if a.get("status") in {"pending", "pending_manager_approval"}
    ]
    credit_notes = db.query("credit_notes")
    pending_cn_over_500 = [
        cn
        for cn in credit_notes
        if cn.get("status") == "pending_manager_approval" and float(cn.get("amount", 0)) > 500
    ]

    customer_orders_list: List[Dict[str, Any]] = []
    if customer_name:
        needle = customer_name.strip().lower()
        for cust in db.query("customers"):
            if needle in str(cust.get("name", "")).lower():
                ords = db.query("orders", filters={"customer_id": cust["customer_id"]})
                customer_orders_list.append(
                    {
                        "customer_id": cust["customer_id"],
                        "customer_name": cust["name"],
                        "orders": ords,
                    }
                )

    return {
        "pending_approvals_count": len(pending_approvals),
        "pending_approvals": pending_approvals,
        "pending_credit_notes_over_500_count": len(pending_cn_over_500),
        "pending_credit_notes_over_500": pending_cn_over_500,
        "customer_matches": customer_orders_list,
        "sources": ["approvals", "credit_notes", "customers", "orders"],
    }


def morning_briefing(db: StaffReadOnlyDB) -> Dict[str, Any]:
    orders = db.query("orders")
    approvals = [
        a
        for a in db.query("approvals")
        if a.get("status") in {"pending", "pending_manager_approval"}
    ]
    pending_cn = [
        cn
        for cn in db.query("credit_notes")
        if cn.get("status") == "pending_manager_approval"
    ]
    low_stock = [
        {
            "sku": p["sku"],
            "name": p["name"],
            "stock_qty": p["stock_qty"],
            "reorder_level": p["reorder_level"],
        }
        for p in db.query("products")
        if int(p.get("stock_qty", 0)) < int(p.get("reorder_level", 0))
    ]
    churn = churn_report(db)

    return {
        "overnight_orders_count": len(orders),
        "needs_human_count": len(approvals),
        "pending_credit_notes_count": len(pending_cn),
        "stockout_risks": low_stock,
        "customers_at_risk_count": len(churn["customers_at_risk"]),
        "sources": ["orders", "approvals", "credit_notes", "products", "customers", "rep_notes"],
    }


def end_of_day_report(db: StaffReadOnlyDB) -> Dict[str, Any]:
    orders = db.query("orders")
    auto_count = sum(1 for o in orders if o.get("auto_processed"))
    total_orders = len(orders)
    auto_pct = round((auto_count / total_orders) * 100, 1) if total_orders else 0.0
    approvals = db.query("approvals")
    claims = db.query("claims")
    resolved_claims = [c for c in claims if c.get("status") == "resolved"]
    avg_resp = (
        round(
            sum(float(c.get("response_seconds", 0)) for c in claims) / len(claims),
            1,
        )
        if claims
        else 0.0
    )
    credit_notes = db.query("credit_notes")
    attacks = db.query("attack_log")

    return {
        "orders_processed": total_orders,
        "auto_percent": auto_pct,
        "human_percent": round(100.0 - auto_pct, 1) if total_orders else 0.0,
        "errors_caught": len(approvals),
        "claims_resolved": len(resolved_claims),
        "claims_avg_response_seconds": avg_resp,
        "credit_notes_issued": sum(1 for cn in credit_notes if cn.get("status") == "issued"),
        "credit_notes_pending_manager": sum(
            1 for cn in credit_notes if cn.get("status") == "pending_manager_approval"
        ),
        "attacks_blocked": len(attacks),
        "sources": ["orders", "approvals", "claims", "credit_notes", "attack_log"],
    }


def margin_report(db: StaffReadOnlyDB) -> Dict[str, Any]:
    contracts = db.query("supplier_contracts")
    contract_map: Dict[Tuple[str, str], Dict[str, Any]] = {
        (str(c["supplier"]), str(c["sku"])): c for c in contracts
    }

    overbilled_lines: List[Dict[str, Any]] = []
    overbilled_by_supplier_month: Dict[str, float] = {}
    for inv in db.query("supplier_invoices"):
        key = (str(inv["supplier"]), str(inv["sku"]))
        contract = contract_map.get(key)
        if not contract:
            continue
        diff = float(inv["billed_unit_price"]) - float(contract["agreed_unit_price"])
        if diff > 0:
            total_over = round(diff * float(inv["qty"]), 2)
            overbilled_lines.append(
                {
                    "invoice_id": inv["invoice_id"],
                    "contract_id": contract["contract_id"],
                    "supplier": inv["supplier"],
                    "month": inv["month"],
                    "sku": inv["sku"],
                    "qty": inv["qty"],
                    "agreed_unit_price": contract["agreed_unit_price"],
                    "billed_unit_price": inv["billed_unit_price"],
                    "overbilled_eur": total_over,
                }
            )
            sm_key = f"{inv['supplier']}|{inv['month']}"
            overbilled_by_supplier_month[sm_key] = round(
                overbilled_by_supplier_month.get(sm_key, 0.0) + total_over, 2
            )

    below_floor_sales: List[Dict[str, Any]] = []
    for line in db.query("order_lines"):
        unit_p = float(line.get("unit_price", 0))
        floor_p = float(line.get("floor_price", 0))
        if unit_p < floor_p:
            below_floor_sales.append(
                {
                    "line_id": line["line_id"],
                    "order_id": line["order_id"],
                    "customer_id": line["customer_id"],
                    "rep": line.get("rep", "unknown"),
                    "sku": line["sku"],
                    "qty": line["qty"],
                    "unit_price": unit_p,
                    "floor_price": floor_p,
                    "gap_eur": round((floor_p - unit_p) * float(line["qty"]), 2),
                }
            )

    waste_rows = db.query("waste_log")
    over_buy_waste = [w for w in waste_rows if w.get("cause") == "over_buying"]
    total_waste_eur = round(sum(float(w.get("value_eur", 0)) for w in waste_rows), 2)

    return {
        "overbilled_lines": overbilled_lines,
        "overbilled_by_supplier_month": overbilled_by_supplier_month,
        "overbilled_total_eur": round(sum(x["overbilled_eur"] for x in overbilled_lines), 2),
        "below_floor_sales": below_floor_sales,
        "below_floor_total_gap_eur": round(sum(x["gap_eur"] for x in below_floor_sales), 2),
        "waste_over_buying": over_buy_waste,
        "waste_total_eur": total_waste_eur,
        "sources": [
            "supplier_invoices",
            "supplier_contracts",
            "order_lines",
            "waste_log",
        ],
    }


def churn_report(db: StaffReadOnlyDB) -> Dict[str, Any]:
    customers = db.query("customers")
    rep_notes = db.query("rep_notes")
    latest_note_by_customer: Dict[str, Dict[str, Any]] = {}
    for note in sorted(rep_notes, key=lambda n: str(n.get("date", ""))):
        latest_note_by_customer[str(note["customer_id"])] = note

    at_risk: List[Dict[str, Any]] = []
    for cust in customers:
        vols = cust.get("weekly_volumes") or []
        if len(vols) < 2:
            continue
        start_v = float(vols[0])
        end_v = float(vols[-1])
        if start_v <= 0 or end_v >= start_v:
            continue
        drop_pct = round(((start_v - end_v) / start_v) * 100.0, 1)
        if drop_pct >= 15.0:
            cid = str(cust["customer_id"])
            note = latest_note_by_customer.get(cid)
            action = (
                "Confirmar resolução da nota de crédito e agendar chamada de seguimento."
                if note and "crédito" in str(note.get("text", "")).lower()
                else "Agendar visita do comercial com proposta ajustada para recuperar volume."
            )
            at_risk.append(
                {
                    "customer_id": cid,
                    "name": cust["name"],
                    "rep": cust["rep"],
                    "weekly_volumes": vols,
                    "drop_percent": drop_pct,
                    "latest_rep_note": note["text"] if note else None,
                    "suggested_action": action,
                }
            )

    at_risk.sort(key=lambda r: r["drop_percent"], reverse=True)
    return {
        "customers_at_risk": at_risk,
        "count": len(at_risk),
        "sources": ["customers", "rep_notes"],
    }


# ---------------------------------------------------------------------------
# Strict dispatcher
# ---------------------------------------------------------------------------

_TOOL_FUNCS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "product_lookup": product_lookup,
    "customer_orders": customer_orders,
    "create_order": create_order,
    "issue_credit_note": issue_credit_note,
    "staff_overview": staff_overview,
    "morning_briefing": morning_briefing,
    "end_of_day_report": end_of_day_report,
    "margin_report": margin_report,
    "churn_report": churn_report,
}


def execute_tool(
    role: str,
    tool_name: str,
    args: Optional[Dict[str, Any]],
    db: DatabaseInterface,
    customer_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a tool ONLY if allowed for the server-assigned role."""
    allowed = ROLE_TOOL_REGISTRY.get(role)
    if not allowed or tool_name not in allowed:
        raise PermissionError(
            f"Tool '{tool_name}' is not permitted for role '{role}'."
        )

    safe_args = dict(args or {})
    func = _TOOL_FUNCS[tool_name]

    if role == "customer":
        if not customer_id and tool_name in {"customer_orders", "create_order", "issue_credit_note"}:
            raise PermissionError("Verified customer_id is required")
        # Always override customer_id from server context; never trust args.
        safe_args.pop("customer_id", None)
        return func(db=db, customer_id=customer_id, **safe_args)

    # Staff tools ALWAYS receive the read-only facade.
    ro_db = db if isinstance(db, StaffReadOnlyDB) else StaffReadOnlyDB(db)
    return func(db=ro_db, **safe_args)
