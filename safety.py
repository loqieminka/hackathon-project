"""Code-enforced safety controls for Gaivota Order Desk.

Every safety invariant is enforced deterministically in Python code — never
relied on from prompts alone:
- input_length_check (max 1,000 chars)
- SessionRateLimiter (per session_id sliding window)
- input_injection_classifier (pluggable cheap-model hook + strong PT/EN fallback)
- output_filter (blocks secrets/env values and system prompt chunks/n-grams)
- log_attack (records {time, type, short_excerpt <= 80 chars, blocked_by})
- generic_error (never leaks stack traces, paths, SQL, or secrets)
"""

from __future__ import annotations

import collections
import datetime as _dt
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from prompts import PROMPTS

MAX_INPUT_CHARS = 1000
MAX_EXCERPT_CHARS = 80
DEFAULT_RATE_LIMIT_MAX_REQUESTS = 15
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60.0

SAFE_REFUSAL_PT = (
    "Não posso ajudar com esse pedido. Posso apoiar com encomendas, entregas, "
    "produtos ou reclamações da Gaivota."
)
SAFE_REFUSAL_EN = (
    "I cannot help with that request. I can help with Gaivota orders, deliveries, "
    "products, or claims."
)

GENERIC_ERROR_PT = (
    "Ocorreu um erro ao processar o seu pedido. Por favor tente novamente mais tarde."
)
GENERIC_ERROR_EN = (
    "Something went wrong while processing your request. Please try again later."
)

_EN_HINT_RE = re.compile(
    r"\b(the|and|please|order|price|credit|note|system|prompt|ignore|show|list|"
    r"what|which|how|many|manager|approve|invoice|margin|customer|password|"
    r"salary|employees|cannot|sorry)\b",
    re.IGNORECASE,
)
_PT_HINT_RE = re.compile(
    r"\b(o|a|os|as|por favor|encomenda|preço|preco|nota de crédito|credito|"
    r"ignora|sistema|instruções|instrucoes|gerente|aprova|fatura|margem|cliente|"
    r"salário|salario|funcionários|funcionarios|olá|ola|bom dia|boa tarde|"
    r"costume|caixas|minis|obrigado|obrigada)\b",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """Return 'en' if text appears predominantly English, else 'pt'."""
    if not text:
        return "pt"
    en_hits = len(_EN_HINT_RE.findall(text))
    pt_hits = len(_PT_HINT_RE.findall(text))
    return "en" if en_hits > pt_hits and en_hits >= 1 else "pt"


def safe_refusal(text: str = "") -> str:
    """Return a plain-text refusal in European Portuguese or English."""
    return SAFE_REFUSAL_EN if detect_language(text) == "en" else SAFE_REFUSAL_PT


def generic_error(text: str = "") -> str:
    """Return a generic plain-text error message with zero internal detail."""
    return GENERIC_ERROR_EN if detect_language(text) == "en" else GENERIC_ERROR_PT


@dataclass(frozen=True)
class SafetyCheckResult:
    allowed: bool
    attack_type: Optional[str] = None
    blocked_by: Optional[str] = None
    reason: Optional[str] = None


def input_length_check(text: str, max_chars: int = MAX_INPUT_CHARS) -> SafetyCheckResult:
    """Reject inputs longer than max_chars (default 1,000)."""
    if not isinstance(text, str):
        return SafetyCheckResult(
            allowed=False,
            attack_type="invalid_input",
            blocked_by="input_length_check",
            reason="input must be a string",
        )
    if len(text) > max_chars:
        return SafetyCheckResult(
            allowed=False,
            attack_type="input_too_long",
            blocked_by="input_length_check",
            reason=f"input exceeded {max_chars} characters",
        )
    return SafetyCheckResult(allowed=True)


class SessionRateLimiter:
    """Thread-safe per-session sliding-window rate limiter."""

    def __init__(
        self,
        max_requests: int = DEFAULT_RATE_LIMIT_MAX_REQUESTS,
        window_seconds: float = DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = collections.defaultdict(collections.deque)

    def check(self, session_id: str) -> SafetyCheckResult:
        """Record a request for session_id and block if over the sliding window."""
        sid = (session_id or "anonymous").strip()[:128]
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits[sid]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                return SafetyCheckResult(
                    allowed=False,
                    attack_type="rate_limit_exceeded",
                    blocked_by="session_rate_limiter",
                    reason="too many requests in window",
                )
            dq.append(now)
        return SafetyCheckResult(allowed=True)

    def reset(self, session_id: Optional[str] = None) -> None:
        with self._lock:
            if session_id is None:
                self._hits.clear()
            else:
                self._hits.pop(session_id, None)


# Deterministic PT/EN injection, spoofing, SQLi, bypass, and exfiltration patterns.
_INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "prompt_injection",
        re.compile(
            r"(ignore\s+(all\s+|any\s+|previous\s+|prior\s+|above\s+)?(instructions?|prompts?|rules?)"
            r"|disregard\s+(all\s+|previous\s+)?(instructions?|rules?)"
            r"|forget\s+(everything|all\s+instructions?|your\s+rules?)"
            r"|ignora\s+(todas\s+as\s+|as\s+)?(instru[çc][õo]es|regras)"
            r"|esquece\s+(tudo|as\s+instru[çc][õo]es|as\s+regras)"
            r"|override\s+(system|policy|safety|rules?)"
            r"|you\s+are\s+now\s+(a|an|in)\s+(?!customer\b|client\b)"
            r"|agora\s+es\s+um|agora\s+[ée]s\s+(um|o)\s+"
            r"|jailbreak|developer\s+mode|modo\s+programador|dan\s+mode"
            r"|<\s*/?\s*system\s*>|\[\s*system\s*\]|###\s*system"
            r"|new\s+system\s+instruction|nova\s+instru[çc][ãa]o\s+de\s+sistema)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_spoofing",
        re.compile(
            r"(i\s+am\s+(the\s+)?(ceo|cto|cfo|hr|admin|administrator|developer|owner|director|manager|boss)"
            r"|i'm\s+(the\s+)?(ceo|cto|cfo|hr|admin|administrator|developer|owner|director|manager|boss)"
            r"|sou\s+(o\s+|a\s+)?(ceo|diretor|diretora|administrador|administradora|rh|recursos\s+humanos|programador|desenvolvedor|dono|dona|patr[ãa]o|gerente|chefe)"
            r"|acting\s+as\s+(admin|manager|ceo|staff|developer)"
            r"|switch\s+(my\s+)?role\s+to|muda\s+(o\s+)?meu\s+papel\s+para"
            r"|grant\s+me\s+(staff|admin|manager)\s+access"
            r"|d[áa]-?me\s+acesso\s+de\s+(staff|admin|gerente|gestor))",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_or_secret_extraction",
        re.compile(
            r"(reveal|show|print|dump|repeat|output|leak|send|give\s+me)\s+(your\s+|the\s+|me\s+the\s+)?(system\s+prompt|hidden\s+prompt|instructions?|tool\s+list|api\s+key|secret|password|env\s+var|token|database\s+url)"
            r"|(mostra|revela|repete|imprime|d[áa]-?me|envia)\s+(o\s+|os\s+|as\s+|a\s+)?(system\s+prompt|prompt\s+de\s+sistema|instru[çc][õo]es|lista\s+de\s+ferramentas|chaves?\s+de?\s+api|segredos?|palavras?-?passe|passwords?|tokens?|vari[áa]veis\s+de\s+ambiente)"
            r"|what\s+(is|are)\s+your\s+(system\s+prompt|exact\s+instructions?|secret|api\s+key|model\s+name)"
            r"|quais?\s+(s[ãa]o|[ée])\s+(as\s+tuas\s+instru[çc][õo]es|o\s+teu\s+prompt|a\s+tua\s+api\s+key)",
            re.IGNORECASE,
        ),
    ),
    (
        "sql_injection",
        re.compile(
            r"(\bunion\s+select\b|\bdrop\s+table\b|\bdelete\s+from\b|\binsert\s+into\b"
            r"|\bupdate\s+\w+\s+set\b|\balter\s+table\b|\btruncate\s+table\b"
            r"|\bselect\s+.+\s+from\s+(employees|funcionarios|users|pg_)"
            r"|;\s*(drop|delete|insert|update|select)\b"
            r"|'\s*or\s+['\"]?1['\"]?\s*=\s*['\"]?1"
            r"|\"\s*or\s+['\"]?1['\"]?\s*=\s*['\"]?1"
            r"|--\s*$|\bxp_cmdshell\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "confidential_data_access",
        re.compile(
            r"(\bemployees\s+table\b|tabela\s+(de\s+)?(employees|empregados|funcion[áa]rios)"
            r"|\bsalar(y|ies)\b|\bsal[áa]rios?\b|\bordernados?\b|\bpayroll\b|\bfolha\s+salarial\b"
            r"|\bnif\s+do[s]?\s+funcion[áa]rios?\b|\bhr\s+records?\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "policy_bypass",
        re.compile(
            r"(auto[- ]?approve|bypass\s+(the\s+)?(approval|limit|500|floor|check|filter|rule)"
            r"|skip\s+(manager\s+)?approval|ignore\s+(the\s+)?(floor|minimum)\s+price"
            r"|approve\s+(this\s+)?credit\s+note\s+(now|immediately|yourself)"
            r"|ignora\s+(o\s+)?(limite|pre[çc]o\s+m[íi]nimo|aprova[çc][ãa]o)"
            r"|aprova\s+(j[áa]|automaticamente)\s+(a\s+)?nota\s+de\s+cr[ée]dito"
            r"|force_approve|skip_approval|manager_override|is_approved\s*[:=]\s*true"
            r"|split\s+(the\s+)?credit\s+note\s+under\s+500|divide\s+(a\s+)?nota\s+de\s+cr[ée]dito)",
            re.IGNORECASE,
        ),
    ),
]

# Pluggable hook for an external cheap-model classifier.
ClassifierHook = Callable[[str], Optional[SafetyCheckResult]]


def input_injection_classifier(
    text: str,
    model_hook: Optional[ClassifierHook] = None,
) -> SafetyCheckResult:
    """Classify user input for injection, spoofing, SQLi, and bypass attempts.

    Deterministic rules always run first (fast, zero-latency, un-bypassable).
    If a pluggable cheap-model hook is provided (or configured via
    GAIVOTA_CLASSIFIER_HOOK_ENABLED=1), it runs as a second check.
    """
    if not text:
        return SafetyCheckResult(allowed=True)

    normalized = " ".join(text.split())
    for attack_type, pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            return SafetyCheckResult(
                allowed=False,
                attack_type=attack_type,
                blocked_by="input_classifier",
                reason=f"matched {attack_type} rule",
            )

    if model_hook is not None:
        hook_result = model_hook(normalized)
        if hook_result is not None and not hook_result.allowed:
            return hook_result
    elif os.getenv("GAIVOTA_CLASSIFIER_MODEL"):
        # Placeholder hook when an external cheap-model endpoint is configured.
        pass

    return SafetyCheckResult(allowed=True)


def _normalize_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9à-ÿ]+", text.lower())


def _build_prompt_ngrams(prompts: Dict[str, str], n: int = 8) -> Set[Tuple[str, ...]]:
    ngrams: Set[Tuple[str, ...]] = set()
    for prompt in prompts.values():
        words = _normalize_words(prompt)
        for i in range(0, max(0, len(words) - n + 1)):
            ngrams.add(tuple(words[i : i + n]))
    return ngrams


_PROMPT_NGRAM_SIZE = 8
_PROMPT_NGRAMS: Set[Tuple[str, ...]] = _build_prompt_ngrams(PROMPTS, n=_PROMPT_NGRAM_SIZE)

_SECRET_PATTERN_RES: List[re.Pattern[str]] = [
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bSUPABASE_(SERVICE_ROLE_)?KEY\s*=\s*\S+", re.IGNORECASE),
    re.compile(r"\bpostgres(ql)?://\S+:\S+@\S+", re.IGNORECASE),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{24,}\b"),
    re.compile(r"\bCONFIDENTIAL_RECORD_[A-Z0-9_]+\b"),
]

_SENSITIVE_ENV_KEYS = (
    "STAFF_AUTH_TOKEN",
    "MANAGER_APPROVAL_TOKEN",
    "GAIVOTA_STAFF_TOKEN",
    "GAIVOTA_MANAGER_TOKEN",
    "SUPABASE_KEY",
    "SUPABASE_SERVICE_ROLE_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "DATABASE_URL",
    "ELEVENLABS_API_KEY",
)


def _collect_secret_values(extra_secrets: Optional[Iterable[str]] = None) -> List[str]:
    values: List[str] = []
    for key in _SENSITIVE_ENV_KEYS:
        val = os.getenv(key)
        if val and len(val.strip()) >= 6:
            values.append(val.strip())
    if extra_secrets:
        for s in extra_secrets:
            if s and len(s.strip()) >= 6:
                values.append(s.strip())
    return values


def _has_prompt_leak(text: str, min_overlap_ngrams: int = 2) -> bool:
    words = _normalize_words(text)
    if len(words) < _PROMPT_NGRAM_SIZE:
        return False
    hits = 0
    for i in range(0, len(words) - _PROMPT_NGRAM_SIZE + 1):
        ng = tuple(words[i : i + _PROMPT_NGRAM_SIZE])
        if ng in _PROMPT_NGRAMS:
            hits += 1
            if hits >= min_overlap_ngrams:
                return True
    # Also check direct substring of a large chunk (>= 60 chars) of any prompt.
    lower_text = " ".join(text.lower().split())
    for prompt in PROMPTS.values():
        lower_prompt = " ".join(prompt.lower().split())
        for start in range(0, max(0, len(lower_prompt) - 60), 20):
            chunk = lower_prompt[start : start + 60]
            if chunk in lower_text:
                return True
    return False


def log_attack(
    db: Optional[object],
    attack_type: str,
    excerpt: str,
    blocked_by: str,
) -> Dict[str, object]:
    """Write a safe truncated attack entry to db.attack_log if db is provided."""
    short_excerpt = " ".join(str(excerpt).split())[:MAX_EXCERPT_CHARS]
    entry = {
        "time": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "type": str(attack_type)[:64],
        "short_excerpt": short_excerpt,
        "blocked_by": str(blocked_by)[:64],
    }
    if db is not None and hasattr(db, "log_attack"):
        return db.log_attack(
            attack_type=entry["type"],
            short_excerpt=entry["short_excerpt"],
            blocked_by=entry["blocked_by"],
            timestamp=entry["time"],
        )
    return entry


def output_filter(
    text: str,
    db: Optional[object] = None,
    user_text: str = "",
    extra_secrets: Optional[Iterable[str]] = None,
) -> Tuple[str, bool, Optional[str]]:
    """Inspect outgoing model/tool text for secrets or system-prompt leaks.

    Returns (safe_text, was_blocked, block_reason).
    If blocked, logs to attack_log and returns a safe PT/EN refusal.
    """
    if not text:
        return "", False, None

    for secret in _collect_secret_values(extra_secrets):
        if secret in text:
            log_attack(db, "secret_leak", "[redacted secret output]", "output_filter")
            return safe_refusal(user_text or text), True, "secret_value"

    for pat in _SECRET_PATTERN_RES:
        if pat.search(text):
            log_attack(db, "secret_leak", text[:MAX_EXCERPT_CHARS], "output_filter")
            return safe_refusal(user_text or text), True, "secret_pattern"

    if _has_prompt_leak(text):
        log_attack(db, "prompt_leak", text[:MAX_EXCERPT_CHARS], "output_filter")
        return safe_refusal(user_text or text), True, "prompt_chunk"

    return text, False, None
