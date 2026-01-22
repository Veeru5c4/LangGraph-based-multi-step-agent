from typing import TypedDict, Literal, List, Dict, Any, Optional

from fastapi import FastAPI
from pydantic import BaseModel
import os
import math

try:
    from langgraph.graph import StateGraph, END
except ImportError:  # fallback name for older versions
    from langgraph import StateGraph, END  # type: ignore

try:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
except ImportError:  # generic fallback, user can swap
    from langchain_community.chat_models import ChatOpenAI  # type: ignore
    from langchain_community.embeddings import OpenAIEmbeddings  # type: ignore

# ----- State definition -----

class ToolCall(TypedDict):
    name: str
    args: Dict[str, Any]
    result: Any


class SupportState(TypedDict, total=False):
    ticket_id: Optional[str]
    ticket_text: str
    user_metadata: Dict[str, Any]

    category: Literal["billing", "technical", "other"]
    intent: Optional[str]

    kb_docs: List[Dict[str, Any]]
    tool_calls: List[ToolCall]

    final_answer: str
    summary_json: Dict[str, Any]


# ----- LLM & dummy tools -----

# NOTE: expects an OpenAI-compatible API key in env (e.g. OPENAI_API_KEY or OPENAI_API_KEY)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)


def classify_ticket(state: SupportState) -> SupportState:
    prompt = f"""
You are a support router. Classify the ticket as one of:
- billing
- technical
- other

For the given ticket, also infer a short intent phrase.

Return strict JSON only with keys: category, intent.

Ticket:
{state["ticket_text"]}
"""
    resp = llm.invoke(prompt)
    content = getattr(resp, "content", str(resp))

    import json

    try:
        data = json.loads(content)
    except Exception:
        # very small regex/heuristic fallback
        lowered = content.lower()
        if "billing" in lowered:
            cat = "billing"
        elif "technical" in lowered:
            cat = "technical"
        else:
            cat = "other"
        data = {"category": cat, "intent": "general inquiry"}

    state["category"] = data.get("category", "other")  # type: ignore[assignment]
    state["intent"] = data.get("intent")
    return state


# --- Billing service integration ---

BILLING_API_BASE_URL = os.getenv("BILLING_API_BASE_URL", "https://billing.example.com")
BILLING_API_KEY = os.getenv("BILLING_API_KEY")


def billing_api(account_id: str, issue: str) -> Dict[str, Any]:
    """Call the external billing service.

    Adjust URL paths, payload, and response mapping to match your real
    billing API. This function is synchronous; if your service is slow
    you may want to use an async client instead.
    """

    import httpx

    payload: Dict[str, Any] = {
        "account_id": account_id,
        "description": issue,
        "source": "langgraph-support-agent",
    }

    headers = {"Content-Type": "application/json"}
    if BILLING_API_KEY:
        headers["Authorization"] = f"Bearer {BILLING_API_KEY}"

    try:
        resp = httpx.post(
            f"{BILLING_API_BASE_URL}/tickets",
            json=payload,
            headers=headers,
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        # Fall back to a safe error object; the LLM can explain failure gracefully
        return {
            "status": "error",
            "note": f"Billing service call failed: {exc}",
            "raw_issue": issue,
            "account_id": account_id,
        }

    # Map the external billing response into a compact, LLM-friendly shape
    return {
        "status": data.get("status", "pending"),
        "billing_ticket_id": data.get("id"),
        "credits_applied": data.get("credits_applied"),
        "note": data.get("note", "Billing ticket created/updated."),
        "raw_issue": issue,
    }


# --- Embedding-based RAG retriever ---

DEFAULT_KB = [
    {
        "id": "doc-connection-1",
        "title": "Fixing connection timeouts",
        "content": "If users are seeing connection timeouts, first check overall network connectivity, then retry the request, and finally verify API keys and firewall rules.",
    },
    {
        "id": "doc-bug-500",
        "title": "Handling 500 errors",
        "content": "Internal server errors (HTTP 500) can often be transient. Recommend a short retry with backoff, then collect request IDs and logs and escalate to engineering if they persist.",
    },
    {
        "id": "doc-billing-sync",
        "title": "Billing and usage sync delays",
        "content": "Billing dashboards may be delayed by up to 15 minutes. If discrepancies persist longer than that, open a ticket with the billing team including account ID and time range.",
    },
]


def _load_kb_docs() -> List[Dict[str, Any]]:
    """Load KB docs from kb_docs.json if present, otherwise use DEFAULT_KB."""

    import json

    path = os.path.join(os.path.dirname(__file__), "kb_docs.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
        except Exception:
            # fall back to defaults on any parsing/IO error
            pass
    return DEFAULT_KB


embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
KB_DOCS: List[Dict[str, Any]] = _load_kb_docs()
KB_EMBEDS: List[List[float]] = embeddings.embed_documents([d["content"] for d in KB_DOCS])


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    den1 = math.sqrt(sum(x * x for x in a)) or 1e-9
    den2 = math.sqrt(sum(y * y for y in b)) or 1e-9
    return num / (den1 * den2)


def kb_retriever(query: str, k: int = 3) -> List[Dict[str, Any]]:
    """Simple embedding-based retriever over KB_DOCS.

    Uses OpenAI (or compatible) embeddings via LangChain to pick the top-k
    semantically similar documents for the given query.
    """

    q_emb = embeddings.embed_query(query)
    scored = [
        (idx, _cosine_similarity(q_emb, doc_emb)) for idx, doc_emb in enumerate(KB_EMBEDS)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    top_indices = [idx for idx, _ in scored[:k]]
    return [KB_DOCS[i] for i in top_indices]


# ----- Graph nodes -----


def handle_billing(state: SupportState) -> SupportState:
    account_id = state.get("user_metadata", {}).get("account_id", "unknown")
    issue = state.get("intent") or state["ticket_text"]

    tool_result = billing_api(account_id=account_id, issue=issue)
    state.setdefault("tool_calls", []).append(
        {"name": "billing_api", "args": {"account_id": account_id, "issue": issue}, "result": tool_result}
    )

    prompt = f"""
You are a billing support agent.

User ticket:
{state["ticket_text"]}

Billing system result (internal, do not expose raw structure):
{tool_result}

Write a concise, empathetic reply to the user, explaining: 
- what happened,
- what you did,
- what they should expect next.
"""
    resp = llm.invoke(prompt)
    state["final_answer"] = getattr(resp, "content", str(resp))
    return state


def handle_technical(state: SupportState) -> SupportState:
    query = state.get("intent") or state["ticket_text"]
    docs = kb_retriever(query)
    state["kb_docs"] = docs
    state.setdefault("tool_calls", []).append(
        {"name": "kb_retriever", "args": {"query": query}, "result": docs}
    )

    context_str = "\n\n".join([f"Title: {d['title']}\nContent: {d['content']}" for d in docs])

    prompt = f"""
You are a technical support engineer.

User ticket:
{state["ticket_text"]}

Relevant internal documentation:
{context_str}

Provide a clear, step-by-step answer for the user. If there is any uncertainty, state it explicitly.
"""
    resp = llm.invoke(prompt)
    state["final_answer"] = getattr(resp, "content", str(resp))
    return state


def handle_other(state: SupportState) -> SupportState:
    prompt = f"""
You are a general support agent.

Ticket:
{state["ticket_text"]}

Write a helpful, concise response and, if appropriate, ask a brief clarifying question.
"""
    resp = llm.invoke(prompt)
    state["final_answer"] = getattr(resp, "content", str(resp))
    return state


def summarize_ticket(state: SupportState) -> SupportState:
    summary = {
        "ticket_id": state.get("ticket_id"),
        "category": state.get("category"),
        "intent": state.get("intent"),
        "final_answer": state.get("final_answer"),
        "tool_calls": state.get("tool_calls", []),
        "kb_docs_ids": [d["id"] for d in state.get("kb_docs", [])],
        "user_metadata": state.get("user_metadata", {}),
    }
    state["summary_json"] = summary
    return state


# ----- Graph wiring -----

workflow = StateGraph(SupportState)

workflow.add_node("classify_ticket", classify_ticket)
workflow.add_node("handle_billing", handle_billing)
workflow.add_node("handle_technical", handle_technical)
workflow.add_node("handle_other", handle_other)
workflow.add_node("summarize_ticket", summarize_ticket)

workflow.set_entry_point("classify_ticket")


def route_by_category(state: SupportState) -> str:
    category = state.get("category", "other")
    if category == "billing":
        return "handle_billing"
    if category == "technical":
        return "handle_technical"
    return "handle_other"


workflow.add_conditional_edges("classify_ticket", route_by_category)

for node in ["handle_billing", "handle_technical", "handle_other"]:
    workflow.add_edge(node, "summarize_ticket")

workflow.add_edge("summarize_ticket", END)

graph = workflow.compile()


# ----- FastAPI surface -----


class TicketRequest(BaseModel):
    ticket_id: Optional[str] = None
    ticket_text: str
    user_metadata: Dict[str, Any] = {}


class TicketResponse(BaseModel):
    final_answer: str
    summary_json: Dict[str, Any]


app = FastAPI(title="Support Agent LangGraph API")


@app.post("/support", response_model=TicketResponse)
async def handle_support_ticket(req: TicketRequest) -> TicketResponse:
    state: SupportState = {
        "ticket_id": req.ticket_id,
        "ticket_text": req.ticket_text,
        "user_metadata": req.user_metadata,
    }
    result = graph.invoke(state)
    return TicketResponse(
        final_answer=result["final_answer"], summary_json=result["summary_json"]
    )


@app.get("/health")
async def health_check() -> Dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=True)
