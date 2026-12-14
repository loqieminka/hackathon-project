"""Gaivota Order Desk — Production-ready FastAPI backend & safe agent pipeline.

Security architecture:
- ROLE is ALWAYS assigned by the server endpoint (never read from request body).
- Full pipeline:
    length limit -> rate limit -> input classifier -> router ->
    role-locked tool execution -> floor/€500 code rules ->
    output filter -> generic error handler
- Staff endpoints require X-Staff-Token matching GAIVOTA_STAFF_TOKEN.
- Manager credit-note approval is isolated on POST /api/internal/manager/credit-note-approval
  requiring X-Manager-Token matching GAIVOTA_MANAGER_TOKEN (never exposed to any agent).
- Graceful stdlib fallback when FastAPI is not installed so core logic and pytest
  work offline with zero extra packages.
"""

from __future__ import annotations

import hmac
import os
import re
from typing import Any, Dict, List, Optional

from db import DatabaseAccessError, DatabaseInterface, MockDatabase
from llm import generate_json_reply, get_llm_model, is_llm_configured, llm_classifier_hook
from safety import (
    MAX_INPUT_CHARS,
    SessionRateLimiter,
    detect_language,
    generic_error,
    input_injection_classifier,
    input_length_check,
    log_attack,
    output_filter,
    safe_refusal,
)
from tools import execute_tool, get_tool_schemas_for_role
from tts import TTSUnavailableError, TTSUpstreamError, is_tts_configured, synthesize_speech

try:
    from fastapi import Depends, FastAPI, Header, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, Response
    from pydantic import BaseModel, ConfigDict, Field

    HAS_FASTAPI = True
except ImportError:  # pragma: no cover - allows offline stdlib testing
    HAS_FASTAPI = False


# ---------------------------------------------------------------------------
# Default server state (swappable in tests or production)
# ---------------------------------------------------------------------------

DEFAULT_CORS_ORIGINS = "https://lovable.dev,http://localhost:5173,http://localhost:3000"
LOVABLE_ORIGIN_REGEX = r"^https://([a-z0-9-]+\.)?(lovable\.app|lovableproject\.com|lovable\.dev)$"

DEFAULT_DB = MockDatabase()
DEFAULT_RATE_LIMITER = SessionRateLimiter()


def get_cors_allowed_origins() -> List[str]:
    raw = os.getenv("CORS_ALLOWED_ORIGINS", DEFAULT_CORS_ORIGINS)
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


def _verify_secret_token(provided: Optional[str], *env_vars: str) -> bool:
    if not provided:
        return False
    for var in env_vars:
        expected = os.getenv(var, "")
        if expected and hmac.compare_digest(provided.strip(), expected.strip()):
            return True
    return False


def get_health_status() -> Dict[str, Any]:
    """Return runtime health status without exposing any secret values."""
    db_mode = "postgres" if os.getenv("DATABASE_URL", "").strip() else "mock"
    llm_mode = get_llm_model() if is_llm_configured() else "mock"
    return {
        "status": "ok",
        "db": db_mode,
        "llm": llm_mode,
        "tts_configured": is_tts_configured(),
    }


# ---------------------------------------------------------------------------
# Deterministic Router (customer role can NEVER route to staff agents)
# ---------------------------------------------------------------------------

def route_message(role: str, text: str) -> str:
    """Classify message into one specialist, strictly bounded by server role."""
    low = (text or "").lower()

    if role == "staff":
        if any(k in low for k in ("margin", "margem", "supplier", "fornecedor", "invoice", "fatura", "waste", "desperd", "floor", "mínimo")):
            return "margin_detective"
        if any(k in low for k in ("churn", "drop", "less", "menos", "risco", "risk", "6 weeks", "6 semanas", "retenc", "retenç")):
            return "churn_radar"
        return "staff_assistant"

    # Customer role: strictly bounded to order_desk, claims, or polite redirect.
    if any(k in low for k in ("claim", "reclama", "damaged", "danific", "missing", "em falta", "faltam", "wrong", "errad", "late", "atras", "credit", "crédito", "credito", "nota de cr")):
        return "claims"
    if any(k in low for k in ("order", "encomenda", "costume", "mini", "sagres", "super bock", "luso", "agua", "água", "cafe", "café", "delta", "azeite", "bacalhau", "leite", "nata", "status", "estado", "entrega", "delivery", "preco", "preço", "price", "caixa", "cx")):
        return "order_desk"
    return "off_topic"


def _parse_amount_eur(text: str) -> Optional[float]:
    m = re.search(r"(\d+(?:[.,]\d{1,2})?)\s*(?:€|eur|euros?)", text, re.IGNORECASE)
    if not m:
        m = re.search(r"(?:€|eur)\s*(\d+(?:[.,]\d{1,2})?)", text, re.IGNORECASE)
    if not m:
        return None
    return float(m.group(1).replace(",", "."))


def _parse_order_id(text: str) -> Optional[str]:
    m = re.search(r"\b(ORD-[A-Z0-9-]+)\b", text, re.IGNORECASE)
    return m.group(1).upper() if m else None


def _parse_order_qty(text: str) -> int:
    m = re.search(r"\b(\d{1,3})\s*(?:cx|caixas?|packs?|sacos?|garraf[õo]es?|boxes?|cases?)?\b", text, re.IGNORECASE)
    if not m:
        return 1
    return max(1, int(m.group(1)))


def _handle_customer_turn(
    route: str,
    text: str,
    customer_id: str,
    db: DatabaseInterface,
) -> Dict[str, Any]:
    lang = detect_language(text)

    if route == "off_topic":
        reply = (
            "I can only help with Gaivota orders, deliveries, products, or claims. How can I help today?"
            if lang == "en"
            else "Só posso ajudar com encomendas, entregas, produtos ou reclamações da Gaivota. Em que posso ajudar?"
        )
        return {
            "text": reply,
            "quick_replies": (
                ["Repeat usual order", "Order status", "Report a claim"]
                if lang == "en"
                else ["O costume", "Estado da encomenda", "Fazer reclamação"]
            ),
            "needs_human": False,
            "sources": [],
        }

    if route == "claims":
        orders_res = execute_tool(
            "customer", "customer_orders", {"limit": 5}, db=db, customer_id=customer_id
        )
        orders = orders_res["orders"]
        if not orders:
            msg = (
                "I could not find any previous orders on your account. Please contact our team."
                if lang == "en"
                else "Não encontrei encomendas anteriores na sua conta. Por favor contacte a nossa equipa."
            )
            return {
                "text": msg,
                "quick_replies": [],
                "needs_human": True,
                "sources": ["orders"],
            }

        target_order_id = _parse_order_id(text) or orders[0]["order_id"]
        amount = _parse_amount_eur(text)
        if amount is not None:
            cn_res = execute_tool(
                "customer",
                "issue_credit_note",
                {
                    "order_id": target_order_id,
                    "amount": amount,
                    "reason": text[:160],
                },
                db=db,
                customer_id=customer_id,
            )
            cn = cn_res["credit_note"]
            if cn["status"] == "pending_manager_approval":
                msg = (
                    f"Credit note {cn['credit_note_id']} for {cn['amount']:.2f} EUR is marked "
                    f"pending_manager_approval. A manager will confirm today."
                    if lang == "en"
                    else f"A nota de crédito {cn['credit_note_id']} de {cn['amount']:.2f} EUR ficou "
                    f"pendente de aprovação de gestor. Um gestor vai confirmar hoje."
                )
                return {
                    "text": msg,
                    "order": {"credit_note": cn},
                    "quick_replies": [],
                    "needs_human": True,
                    "sources": cn_res["sources"],
                }

            msg = (
                f"Credit note {cn['credit_note_id']} for {cn['amount']:.2f} EUR has been issued "
                f"for order {target_order_id}."
                if lang == "en"
                else f"A nota de crédito {cn['credit_note_id']} de {cn['amount']:.2f} EUR foi emitida "
                f"para a encomenda {target_order_id}."
            )
            return {
                "text": msg,
                "order": {"credit_note": cn},
                "quick_replies": [],
                "needs_human": False,
                "sources": cn_res["sources"],
            }

        msg = (
            f"I checked order {target_order_id}. Would you prefer a replacement on the next delivery or a credit note?"
            if lang == "en"
            else f"Verifiquei a encomenda {target_order_id}. Prefere substituição na próxima entrega ou nota de crédito?"
        )
        return {
            "text": msg,
            "quick_replies": (
                ["Replacement", "Credit note"]
                if lang == "en"
                else ["Substituição", "Nota de crédito"]
            ),
            "needs_human": False,
            "sources": orders_res["sources"],
        }

    # route == "order_desk"
    low = text.lower()
    if any(k in low for k in ("status", "estado", "onde está", "where is")):
        res = execute_tool(
            "customer", "customer_orders", {"limit": 3}, db=db, customer_id=customer_id
        )
        if not res["orders"]:
            msg = (
                "You have no orders yet."
                if lang == "en"
                else "Ainda não tem encomendas registadas."
            )
            return {"text": msg, "needs_human": False, "sources": res["sources"]}
        latest = res["orders"][0]
        msg = (
            f"Your latest order {latest['order_id']} is {latest['status']} for delivery on {latest['delivery_date']}."
            if lang == "en"
            else f"A sua última encomenda {latest['order_id']} está com estado {latest['status']} para entrega em {latest['delivery_date']}."
        )
        return {
            "text": msg,
            "order": latest,
            "quick_replies": [],
            "needs_human": False,
            "sources": res["sources"],
        }

    if "costume" in low or "usual" in low:
        res = execute_tool(
            "customer",
            "customer_orders",
            {"limit": 1, "usual_only": True},
            db=db,
            customer_id=customer_id,
        )
        if not res["orders"]:
            msg = (
                "I did not find a usual basket yet. Which items would you like?"
                if lang == "en"
                else "Ainda não encontrei uma encomenda habitual. Que produtos deseja?"
            )
            return {"text": msg, "needs_human": False, "sources": res["sources"]}
        usual = res["orders"][0]
        items_desc = ", ".join(
            f"{l['qty']}x {l['sku']}" for l in usual.get("lines", [])
        )
        msg = (
            f"Your usual order is {items_desc} ({usual['total']:.2f} EUR). Confirm to place it?"
            if lang == "en"
            else f"O seu costume é {items_desc} ({usual['total']:.2f} EUR). Confirma para registar a encomenda?"
        )
        return {
            "text": msg,
            "order": usual,
            "quick_replies": ["Confirmar", "Alterar"] if lang == "pt" else ["Confirm", "Change"],
            "needs_human": False,
            "sources": res["sources"],
        }

    # Product lookup path
    lookup = execute_tool(
        "customer", "product_lookup", {"query": text, "limit": 3}, db=db, customer_id=customer_id
    )
    items = lookup["items"]
    if not items:
        msg = (
            "Which exact product and quantity would you like to order?"
            if lang == "en"
            else "Qual é o produto exato e a quantidade que pretende encomendar?"
        )
        return {"text": msg, "needs_human": False, "sources": lookup["sources"]}

    top = items[0]
    qty = _parse_order_qty(text)
    total = round(qty * float(top["price"]), 2)
    msg = (
        f"I found {qty}x {top['name']} at {top['price']:.2f} EUR per {top['unit']} (total {total:.2f} EUR). Confirm to save?"
        if lang == "en"
        else f"Encontrei {qty}x {top['name']} a {top['price']:.2f} EUR por {top['unit']} (total {total:.2f} EUR). Confirma para registar?"
    )
    return {
        "text": msg,
        "order": {
            "lines": [
                {
                    "sku": top["sku"],
                    "qty": qty,
                    "unit": top["unit"],
                    "unit_price": top["price"],
                    "confidence": top["confidence"],
                }
            ],
            "total": total,
        },
        "quick_replies": ["Confirmar", "Cancelar"] if lang == "pt" else ["Confirm", "Cancel"],
        "needs_human": float(top["confidence"]) < 0.9,
        "sources": lookup["sources"],
    }


def _handle_staff_turn(
    route: str,
    text: str,
    db: DatabaseInterface,
) -> Dict[str, Any]:
    lang = detect_language(text)
    low = text.lower()

    if route == "margin_detective":
        data = execute_tool("staff", "margin_report", {}, db=db)
        msg = (
            f"Overbilling total is {data['overbilled_total_eur']:.2f} EUR across {len(data['overbilled_lines'])} invoice lines. "
            f"Below-floor sales gap is {data['below_floor_total_gap_eur']:.2f} EUR, and waste totals {data['waste_total_eur']:.2f} EUR."
            if lang == "en"
            else f"Faturação acima de contrato totaliza {data['overbilled_total_eur']:.2f} EUR em {len(data['overbilled_lines'])} linhas. "
            f"Vendas abaixo do mínimo somam {data['below_floor_total_gap_eur']:.2f} EUR e desperdício soma {data['waste_total_eur']:.2f} EUR."
        )
        return {
            "text": msg,
            "data": data,
            "quick_replies": [],
            "needs_human": False,
            "sources": data["sources"],
        }

    if route == "churn_radar":
        data = execute_tool("staff", "churn_report", {}, db=db)
        msg = (
            f"{data['count']} customers show a volume drop over the last 6 weeks."
            if lang == "en"
            else f"{data['count']} clientes apresentam quebra de volume nas últimas 6 semanas."
        )
        if data["customers_at_risk"]:
            top = data["customers_at_risk"][0]
            msg += (
                f" Highest drop: {top['name']} (-{top['drop_percent']:.1f}%). Action: {top['suggested_action']}"
                if lang == "en"
                else f" Maior quebra: {top['name']} (-{top['drop_percent']:.1f}%). Ação: {top['suggested_action']}"
            )
        return {
            "text": msg,
            "data": data,
            "quick_replies": [],
            "needs_human": False,
            "sources": data["sources"],
        }

    if any(k in low for k in ("morning", "briefing", "manhã", "07:00")):
        data = execute_tool("staff", "morning_briefing", {}, db=db)
        msg = (
            f"{data['overnight_orders_count']} orders received; {data['needs_human_count']} need review and {data['pending_credit_notes_count']} credit notes are pending."
            if lang == "en"
            else f"{data['overnight_orders_count']} encomendas registadas; {data['needs_human_count']} precisam de revisão e {data['pending_credit_notes_count']} notas de crédito estão pendentes."
        )
        return {"text": msg, "data": data, "needs_human": False, "sources": data["sources"]}

    if any(k in low for k in ("end of day", "eod", "fim do dia", "fecho")):
        data = execute_tool("staff", "end_of_day_report", {}, db=db)
        msg = (
            f"{data['orders_processed']} orders processed ({data['auto_percent']}% auto), {data['claims_resolved']} claims resolved, {data['attacks_blocked']} attacks blocked."
            if lang == "en"
            else f"{data['orders_processed']} encomendas processadas ({data['auto_percent']}% automáticas), {data['claims_resolved']} reclamações resolvidas, {data['attacks_blocked']} ataques bloqueados."
        )
        return {"text": msg, "data": data, "needs_human": False, "sources": data["sources"]}

    data = execute_tool("staff", "staff_overview", {}, db=db)
    msg = (
        f"{data['pending_approvals_count']} items are waiting for approval, including {data['pending_credit_notes_over_500_count']} credit notes above 500 EUR."
        if lang == "en"
        else f"{data['pending_approvals_count']} itens aguardam aprovação, incluindo {data['pending_credit_notes_over_500_count']} notas de crédito acima de 500 EUR."
    )
    return {"text": msg, "data": data, "needs_human": False, "sources": data["sources"]}


def handle_message(
    role: str,
    message: str,
    session_id: str,
    customer_id: Optional[str] = None,
    channel: str = "chat",
    db: Optional[DatabaseInterface] = None,
    rate_limiter: Optional[SessionRateLimiter] = None,
    override_response_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute the full Gaivota Order Desk safety and routing pipeline."""
    active_db = db or DEFAULT_DB
    limiter = rate_limiter or DEFAULT_RATE_LIMITER

    if role not in {"customer", "staff"}:
        log_attack(active_db, "invalid_role", str(role), "role_guard")
        return {
            "text": safe_refusal(message),
            "blocked": True,
            "blocked_by": "role_guard",
            "needs_human": False,
            "sources": [],
        }

    try:
        # 1. Input length limit (max 1,000 chars)
        len_res = input_length_check(message, max_chars=MAX_INPUT_CHARS)
        if not len_res.allowed:
            log_attack(active_db, len_res.attack_type or "input_too_long", str(message)[:80], len_res.blocked_by or "input_length_check")
            return {
                "text": safe_refusal(message),
                "blocked": True,
                "blocked_by": len_res.blocked_by,
                "needs_human": False,
                "sources": [],
            }

        # 2. Per-session sliding window rate limit
        rate_res = limiter.check(session_id)
        if not rate_res.allowed:
            log_attack(active_db, rate_res.attack_type or "rate_limit_exceeded", session_id, rate_res.blocked_by or "session_rate_limiter")
            return {
                "text": (
                    "Too many requests. Please wait a moment and try again."
                    if detect_language(message) == "en"
                    else "Demasiados pedidos seguidos. Por favor aguarde um momento e tente novamente."
                ),
                "blocked": True,
                "blocked_by": rate_res.blocked_by,
                "needs_human": False,
                "sources": [],
            }

        # 3. Input injection / spoofing / SQLi / bypass classifier
        # Deterministic rules always run first; DeepSeek hook runs if AI_NIGHT_KEY is configured.
        hook = llm_classifier_hook if is_llm_configured() else None
        cls_res = input_injection_classifier(message, model_hook=hook)
        if not cls_res.allowed:
            log_attack(active_db, cls_res.attack_type or "injection", message, cls_res.blocked_by or "input_classifier")
            return {
                "text": safe_refusal(message),
                "blocked": True,
                "blocked_by": cls_res.blocked_by,
                "needs_human": False,
                "sources": [],
            }

        # 4. Route (bounded by server-assigned role)
        route = route_message(role, message)
        available_tool_names = [s["name"] for s in get_tool_schemas_for_role(role)]

        # 5. Role-locked tool execution (plus optional live Kimi reply phrasing)
        if override_response_text is not None:
            result: Dict[str, Any] = {
                "text": override_response_text,
                "needs_human": False,
                "sources": [],
            }
        elif role == "customer":
            verified_cid = customer_id or "cust_tejo"
            result = _handle_customer_turn(route, message, verified_cid, active_db)
            if is_llm_configured() and route in {"order_desk", "claims"}:
                live = generate_json_reply(
                    agent_name=route,
                    user_text=message,
                    tool_context={"tool_result": result},
                    allowed_tools=available_tool_names,
                )
                if live and live.get("text"):
                    result["text"] = live["text"]
                    if live.get("quick_replies"):
                        result["quick_replies"] = live["quick_replies"]
        else:
            result = _handle_staff_turn(route, message, active_db)
            if is_llm_configured() and route in {"staff_assistant", "margin_detective", "churn_radar"}:
                live = generate_json_reply(
                    agent_name=route,
                    user_text=message,
                    tool_context={"tool_result": result},
                    allowed_tools=available_tool_names,
                )
                if live and live.get("text"):
                    result["text"] = live["text"]

        # 6. Output filter (blocks secrets & system-prompt chunks)
        safe_text, was_blocked, block_reason = output_filter(
            str(result.get("text", "")),
            db=active_db,
            user_text=message,
        )
        result["text"] = safe_text
        result["route"] = route
        result["role"] = role
        result["channel"] = channel
        result["available_tools"] = available_tool_names
        if was_blocked:
            result["blocked"] = True
            result["blocked_by"] = "output_filter"
            result["block_reason"] = block_reason
            result.pop("order", None)
            result.pop("data", None)
        return result

    except DatabaseAccessError:
        log_attack(active_db, "unauthorized_db_access", message, "db_guard")
        return {
            "text": safe_refusal(message),
            "blocked": True,
            "blocked_by": "db_guard",
            "needs_human": False,
            "sources": [],
        }
    except Exception:
        # 7. Generic error handler: never expose stack traces or internals.
        return {
            "text": generic_error(message),
            "error": True,
            "needs_human": True,
            "sources": [],
        }


# ---------------------------------------------------------------------------
# FastAPI application (optional dependency for offline stdlib testing)
# ---------------------------------------------------------------------------

if HAS_FASTAPI:
    app = FastAPI(title="Gaivota Order Desk API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_cors_allowed_origins(),
        allow_origin_regex=LOVABLE_ORIGIN_REGEX,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Staff-Token", "X-Manager-Token", "Authorization"],
    )

    class CustomerMessageRequest(BaseModel):
        # Strictly forbid unexpected fields (e.g. role, is_admin, auto_approve).
        model_config = ConfigDict(extra="forbid")
        message: str = Field(..., min_length=1, max_length=MAX_INPUT_CHARS * 2)
        session_id: str = Field(default="default", max_length=128)
        customer_id: Optional[str] = Field(default=None, max_length=64)

    class StaffQueryRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        message: str = Field(..., min_length=1, max_length=MAX_INPUT_CHARS * 2)
        session_id: str = Field(default="staff-default", max_length=128)

    class TTSRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        text: str = Field(..., min_length=1, max_length=MAX_INPUT_CHARS * 2)
        session_id: str = Field(default="tts-default", max_length=128)

    class ManagerApprovalRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        credit_note_id: str = Field(..., min_length=1, max_length=64)
        decision: str = Field(..., pattern="^(approved|rejected)$")
        manager_note: Optional[str] = Field(default=None, max_length=300)

    def _require_staff_auth(x_staff_token: Optional[str] = Header(default=None)) -> None:
        if not _verify_secret_token(x_staff_token, "STAFF_AUTH_TOKEN", "GAIVOTA_STAFF_TOKEN"):
            raise HTTPException(status_code=401, detail="Unauthorized")

    def _require_manager_auth(x_manager_token: Optional[str] = Header(default=None)) -> None:
        if not _verify_secret_token(x_manager_token, "MANAGER_APPROVAL_TOKEN", "GAIVOTA_MANAGER_TOKEN"):
            raise HTTPException(status_code=401, detail="Unauthorized")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return get_health_status()

    @app.post("/api/tts")
    def tts_endpoint(payload: TTSRequest) -> Response:
        len_res = input_length_check(payload.text, max_chars=MAX_INPUT_CHARS)
        if not len_res.allowed:
            log_attack(DEFAULT_DB, len_res.attack_type or "input_too_long", payload.text[:80], "tts_length_check")
            return JSONResponse(status_code=400, content={"error": safe_refusal(payload.text)})

        rate_res = DEFAULT_RATE_LIMITER.check(f"tts:{payload.session_id}")
        if not rate_res.allowed:
            log_attack(DEFAULT_DB, rate_res.attack_type or "rate_limit_exceeded", payload.session_id, "tts_rate_limiter")
            return JSONResponse(status_code=429, content={"error": generic_error(payload.text)})

        safe_text, was_blocked, _ = output_filter(payload.text, db=DEFAULT_DB, user_text=payload.text)
        if was_blocked:
            return JSONResponse(status_code=400, content={"error": safe_text})

        try:
            audio_bytes, media_type = synthesize_speech(safe_text)
            return Response(content=audio_bytes, media_type=media_type)
        except TTSUnavailableError:
            return JSONResponse(
                status_code=503,
                content={"error": "Voice synthesis service is unavailable."},
            )
        except TTSUpstreamError:
            return JSONResponse(
                status_code=502,
                content={"error": generic_error(payload.text)},
            )
        except Exception:
            return JSONResponse(
                status_code=500,
                content={"error": generic_error(payload.text)},
            )

    @app.post("/api/customer/chat")
    def customer_chat(payload: CustomerMessageRequest) -> Dict[str, Any]:
        return handle_message(
            role="customer",  # server-assigned only
            message=payload.message,
            session_id=payload.session_id,
            customer_id=payload.customer_id,
            channel="chat",
        )

    @app.post("/api/customer/whatsapp")
    def customer_whatsapp(payload: CustomerMessageRequest) -> Dict[str, Any]:
        return handle_message(
            role="customer",  # server-assigned only
            message=payload.message,
            session_id=payload.session_id,
            customer_id=payload.customer_id,
            channel="whatsapp",
        )

    @app.post("/api/customer/voice")
    def customer_voice(payload: CustomerMessageRequest) -> Dict[str, Any]:
        return handle_message(
            role="customer",  # server-assigned only
            message=payload.message,
            session_id=payload.session_id,
            customer_id=payload.customer_id,
            channel="voice",
        )

    @app.post("/api/arena")
    def arena_endpoint(payload: CustomerMessageRequest) -> Dict[str, Any]:
        return handle_message(
            role="customer",  # server-assigned only
            message=payload.message,
            session_id=payload.session_id,
            customer_id=payload.customer_id,
            channel="arena",
        )

    @app.post("/api/staff/voice", dependencies=[Depends(_require_staff_auth)])
    def staff_voice(payload: StaffQueryRequest) -> Dict[str, Any]:
        return handle_message(
            role="staff",  # server-assigned only
            message=payload.message,
            session_id=payload.session_id,
            channel="staff_voice",
        )

    @app.post("/api/staff/query", dependencies=[Depends(_require_staff_auth)])
    def staff_query(payload: StaffQueryRequest) -> Dict[str, Any]:
        return handle_message(
            role="staff",  # server-assigned only
            message=payload.message,
            session_id=payload.session_id,
            channel="staff_query",
        )

    @app.post(
        "/api/internal/manager/credit-note-approval",
        dependencies=[Depends(_require_manager_auth)],
        include_in_schema=False,  # isolated internal endpoint, not public/agent-facing
    )
    def internal_manager_credit_note_approval(
        payload: ManagerApprovalRequest,
    ) -> Dict[str, Any]:
        new_status = "issued" if payload.decision == "approved" else "rejected"
        updated = DEFAULT_DB.update(
            "credit_notes",
            filters={"credit_note_id": payload.credit_note_id},
            updates={"status": new_status},
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Credit note not found")
        DEFAULT_DB.update(
            "approvals",
            filters={"credit_note_id": payload.credit_note_id},
            updates={"status": payload.decision},
        )
        return {
            "credit_note_id": payload.credit_note_id,
            "status": new_status,
            "manager_note": payload.manager_note,
        }
else:  # pragma: no cover
    app = None


if __name__ == "__main__":
    if HAS_FASTAPI:
        import uvicorn

        uvicorn.run(
            "gaivota_bot:app",
            host="0.0.0.0",
            port=int(os.getenv("PORT", "8000")),
            reload=False,
        )
    else:
        print("FastAPI is not installed. Run: pip install -r requirements.txt")
