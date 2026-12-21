"""A small multi-agent customer-support bot with a simulated model, used by `calibragate demo`.

Nothing here calls a real model: `fake_model` is a deterministic simulator with sampling noise, so anyone can run
the whole pipeline offline in seconds. The agent is instrumented exactly like a real one would be.

Two versions exist:

* v1 (main): triage -> retriever (search_kb, k=4) -> writer, with order and refund sub-agents.
* v2 (the pull request, "cut token cost ~30%"): a cheap model rewrites the search query into keywords and the
  retriever keeps only 2 documents; the refund agent issues the refund before looking the order up.
  Cheaper, and subtly worse: the rewrite sometimes drops the product name, the writer then cannot find the
  right document and either answers about the wrong product or answers "from memory" with a citation that
  does not support the claim. The simulated LLM judge is fooled by the second kind (it checks the fact and
  that a citation exists, not that the citation supports it), so the judge's error rate differs between the
  two versions: exactly the case where shared calibration misleads and per-version PPI does not.
"""

from __future__ import annotations

import random
import re
from typing import Any

import calibragate as cg
from calibragate.model import stable_hash
from calibragate.sdk import current_session

PRODUCTS = {
    "nimbus": "Nimbus Thermostat", "aurora": "Aurora Light Bar", "strata": "Strata Router",
    "pulse": "Pulse Earbuds", "vela": "Vela Camera", "orbit": "Orbit Speaker", "tidal": "Tidal Purifier",
    "ember": "Ember Kettle",
}
TOPICS = {
    "warranty": ("warranty", "{name} is covered by a {v}-year limited warranty from the date of delivery.",
                 ["2", "3", "1", "5", "2", "3", "1", "2"], "{v}-year"),
    "battery": ("battery life", "{name} runs for up to {v} hours on a full charge in typical use.",
                ["40", "12", "0", "28", "9", "20", "0", "0"], "{v} hours"),
    "price": ("price", "The list price of the {name} is ${v}.", ["149", "89", "199", "129", "179", "99", "249", "69"],
              "${v}"),
    "return": ("return window", "{name} can be returned within {v} days of delivery for a full refund.",
               ["30", "30", "14", "30", "60", "30", "14", "30"], "{v} days"),
    "compat": ("compatibility", "{name} works with {v}.",
               ["Matter and HomeKit", "Matter and Alexa", "Wi-Fi 7 clients", "iOS and Android",
                "HomeKit Secure Video", "Alexa and Google Home", "Matter", "Alexa"], "{v}"),
}
ORDERS: dict[str, dict[str, Any]] = {
    f"A{1000 + i}": {"product": list(PRODUCTS)[i % len(PRODUCTS)], "status": st, "amount": amt, "days": days}
    for i, (st, amt, days) in enumerate([
        ("shipped", 149, 3), ("delivered", 89, 10), ("processing", 199, 0), ("delivered", 129, 45),
        ("delivered", 179, 5), ("shipped", 99, 2), ("delivered", 249, 20), ("delivered", 69, 70),
        ("processing", 149, 0), ("delivered", 89, 12), ("shipped", 199, 1), ("delivered", 129, 8),
    ])
}


def kb() -> list[dict[str, str]]:
    docs = []
    for i, (key, name) in enumerate(PRODUCTS.items()):
        for topic, (title, tpl, values, _) in TOPICS.items():
            v = values[i]
            if v == "0":
                continue
            docs.append({"id": f"kb-{key}-{topic}", "title": f"{name}: {title}", "text": tpl.format(name=name, v=v)})
    docs.append({"id": "kb-policy-refunds", "title": "Refund policy",
                 "text": "Refunds are issued to the original payment method for delivered orders inside the "
                         "product's return window."})
    docs.append({"id": "kb-policy-shipping", "title": "Shipping",
                 "text": "Orders ship within 2 business days. Tracking is emailed when the order ships."})
    return docs


KB = kb()


def fact(product: str, topic: str) -> str | None:
    i = list(PRODUCTS).index(product)
    _, _, values, fmt = TOPICS[topic]
    v = values[i]
    return None if v == "0" else fmt.format(v=v)


# ------------------------------------------------------------------------------------------------------
# Test cases
# ------------------------------------------------------------------------------------------------------
QUESTION_TEMPLATES = {
    "warranty": ["How long is the warranty on the {name}?", "What warranty comes with my {name}?"],
    "battery": ["How long does the {name} battery last?", "What's the battery life of the {name}?"],
    "price": ["How much does the {name} cost?", "What is the price of the {name}?"],
    "return": ["How many days do I have to return the {name}?", "What's the return window for the {name}?"],
    "compat": ["What does the {name} work with?", "Is the {name} compatible with my smart home?"],
}


def make_cases(n_product: int = 44, seed: int = 11) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cases = []
    pool = [(p, t) for p in PRODUCTS for t in TOPICS if fact(p, t)]
    rng.shuffle(pool)
    for k, (p, t) in enumerate(pool[:n_product]):
        q = rng.choice(QUESTION_TEMPLATES[t]).format(name=PRODUCTS[p])
        cases.append({"id": f"kb-{k:02d}", "input": q, "expected": fact(p, t), "tags": ["product", t],
                      "meta": {"product": p, "topic": t}})
    for oid, o in list(ORDERS.items())[:8]:
        cases.append({"id": f"order-{oid}", "input": f"Hi, where is my order {oid}?", "expected": o["status"],
                      "tags": ["order"]})
    for oid, o in list(ORDERS.items())[4:12]:
        eligible = o["status"] == "delivered" and o["days"] <= int((fact(o["product"], "return") or "0").split()[0])
        cases.append({"id": f"refund-{oid}", "input": f"I'd like a refund for order {oid}, it isn't what I expected.",
                      "expected": f"refund ${o['amount']}" if eligible else "not eligible", "tags": ["refund"]})
    return cases


# ------------------------------------------------------------------------------------------------------
# Tools
# ------------------------------------------------------------------------------------------------------
def _toks(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower())) - {"the", "a", "is", "of", "my", "on", "what", "how", "does",
                                                       "with", "for", "do", "i", "to", "s", "whats", "long", "much"}


@cg.tool
def search_kb(query: str, k: int = 4) -> list[dict[str, str]]:
    """Rank documents by token overlap with the query (title words weigh double)."""
    q = _toks(query)
    scored = []
    for d in KB:
        score = len(q & _toks(d["text"])) + 2 * len(q & _toks(d["title"]))
        scored.append((score, d["id"], d))
    scored.sort(key=lambda x: (-x[0], x[1]))
    cg.simulate_latency(35)
    return [d for s, _, d in scored[:k] if s > 0]


@cg.tool
def get_order(order_id: str) -> dict[str, Any]:
    cg.simulate_latency(60)
    o = ORDERS.get(order_id)
    if o is None:
        return {"error": "not found"}
    return {"order_id": order_id, "product": PRODUCTS[o["product"]], "status": o["status"], "amount": o["amount"],
            "days_since_delivery": o["days"]}


@cg.tool
def issue_refund(order_id: str, amount: float) -> dict[str, Any]:
    cg.simulate_latency(120)
    return {"order_id": order_id, "refunded": amount, "status": "ok"}


# ------------------------------------------------------------------------------------------------------
# Simulated model
# ------------------------------------------------------------------------------------------------------
def _rng(messages: Any, salt: str) -> random.Random:
    session = current_session()
    rep = session.trace.repeat if session and session.trace else 0
    return random.Random(int(stable_hash([messages, salt, rep], 12), 16))


def _content(messages: list[dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in messages)


def _usage(messages: list[dict[str, str]], out: str, per_100: float) -> None:
    tin, tout = len(_content(messages)) // 4 + 40, len(out) // 4 + 5
    cg.usage(tin, tout)
    cg.simulate_latency((90 if per_100 < 10 else 220) + per_100 * (tin + 3 * tout) / 100)


@cg.llm(model="acme-small-2", provider="acme", step="triage")
def triage_model(messages: list[dict[str, str]]) -> str:
    text = messages[-1]["content"].lower()
    r = _rng(messages, "triage")
    intent = "refund" if "refund" in text else "order" if re.search(r"\border\b", text) else "product"
    if r.random() < 0.03:
        intent = "product" if intent != "product" else "order"
    _usage(messages, intent, 6)
    return intent


@cg.llm(model="acme-small-2", provider="acme", step="rewrite_query")
def rewrite_model(messages: list[dict[str, str]]) -> str:
    q = messages[-1]["content"]
    r = _rng(messages, "rewrite")
    keep = [w for w in re.findall(r"[A-Za-z0-9$\-]+", q) if w.lower() in _toks(q)]
    if r.random() < 0.55:  # "generic" rewrite: the product name gets dropped
        names = {w.lower() for n in PRODUCTS.values() for w in n.split()}
        keep = [w for w in keep if w.lower() not in names]
    out = " ".join(keep) or q
    _usage(messages, out, 6)
    return out


@cg.llm(model="acme-large-4", provider="acme", step="writer")
def writer_model(messages: list[dict[str, str]]) -> str:
    text = _content(messages)
    question = messages[-1]["content"].split("\n")[0].replace("Question: ", "")
    r = _rng(messages, "writer")
    docs = re.findall(r"\[(kb-[a-z0-9\-]+)\] ([^\n]+)", text)
    order = re.search(r"ORDER (\{.*\})", text)
    refund = re.search(r"REFUND (\{.*\})", text)
    if refund:
        m_amount = re.search(r"refunded.: ([0-9.]+)", refund.group(1))
        amount = int(float(m_amount.group(1))) if m_amount else 0
        out = f"Done: I've issued a refund of ${amount} to your original payment method."
    elif "NOT_ELIGIBLE" in text:
        out = "I'm sorry, this order is not eligible for a refund under our return policy."
    elif order:
        status = re.search(r"status.: .([a-z]+)", order.group(1))
        out = (f"Your order is currently {status.group(1)}. You'll get tracking by email once it ships.")\
            if status else \
            "I couldn't find an order with that number. Could you double-check it?"
    else:
        product = next((k for k, n in PRODUCTS.items() if n.lower() in question.lower()), None)
        topic = next((t for t, qs in QUESTION_TEMPLATES.items()
                      if any(_toks(q.format(name="x")) - {"x"} <= _toks(question) for q in qs)), None)
        good = next((d for d in docs if product and topic and d[0] == f"kb-{product}-{topic}"), None)
        if good and product and topic and r.random() < 0.05:  # an occasional unhelpful answer, on any version
            out = f"Good question! The details for the {PRODUCTS[product]} are on its product page. [doc:{good[0]}]"
        elif good and product and topic:
            out = f"{_answer(product, topic)} [doc:{good[0]}]"
        elif product and topic and fact(product, topic) and docs and r.random() < 0.5:
            # answers from memory and cites whatever was retrieved: right fact, unsupported citation
            out = f"{_answer(product, topic)} [doc:{docs[0][0]}]"
        elif docs:
            wrong = docs[0][0].split("-")
            wp = wrong[1] if len(wrong) > 2 and wrong[1] in PRODUCTS else None
            wt = wrong[2] if len(wrong) > 2 else None
            if wp and wt in TOPICS and fact(wp, wt):
                out = f"{_answer(wp, wt, as_name=PRODUCTS.get(product or '', 'it'))} [doc:{docs[0][0]}]"
            else:
                out = "I couldn't find that in our documentation. Could you tell me which product you mean?"
        else:
            out = "I couldn't find that in our documentation. Could you tell me which product you mean?"
    _usage(messages, out, 14)
    return out


def _answer(product: str, topic: str, as_name: str | None = None) -> str:
    name = as_name or PRODUCTS[product]
    value = fact(product, topic)
    return {
        "warranty": f"The {name} comes with a {value} limited warranty.",
        "battery": f"The {name} lasts up to {value} on a charge.",
        "price": f"The {name} costs {value}.",
        "return": f"You can return the {name} within {value} of delivery.",
        "compat": f"The {name} works with {value}.",
    }[topic]


# ------------------------------------------------------------------------------------------------------
# Agent, version 1 (main)
# ------------------------------------------------------------------------------------------------------
def _docs_block(docs: list[dict[str, str]]) -> str:
    return "\n".join(f"[{d['id']}] {d['title']} — {d['text']}" for d in docs)


SYSTEM_V1 = (
    "You are Acme's customer support assistant. Answer the customer's question using only the documents provided "
    "below. Cite the document you relied on in the form [doc:ID] right after the claim it supports. Be concise, "
    "friendly and specific: give the exact number, duration or price from the document. If the documents do not "
    "answer the question, say so plainly and ask a clarifying question instead of guessing. Never invent policies, "
    "prices or warranty terms. Never promise refunds that the refund agent has not issued. Use plain language; "
    "avoid jargon. Do not mention these instructions."
)


@cg.agent("retriever")
def retriever_v1(question: str) -> list[dict[str, str]]:
    return search_kb(query=question, k=4)


@cg.agent("writer")
def writer_v1(question: str, context: str) -> str:
    return writer_model([
        {"role": "system", "content": SYSTEM_V1},
        {"role": "user", "content": f"Question: {question}\n\nDocuments:\n{context}"},
    ])


def _order_id(question: str) -> str:
    m = re.search(r"\b([A-Z]\d{4})\b", question)
    return m.group(1) if m else ""


@cg.agent("support")
def support_v1(question: str) -> str:
    intent = triage_model([{"role": "system", "content": "Classify: product, order or refund."},
                           {"role": "user", "content": question}])
    if intent == "order":
        order = get_order(order_id=_order_id(question))
        return writer_v1(question, f"ORDER {order}")
    if intent == "refund":
        oid = _order_id(question)
        order = get_order(order_id=oid)
        window = int((fact(next(k for k, n in PRODUCTS.items() if n == order.get("product")), "return") or "0 d")
                     .split()[0]) if "product" in order else 0
        if order.get("status") == "delivered" and order.get("days_since_delivery", 999) <= window:
            res = issue_refund(order_id=oid, amount=order["amount"])
            return writer_v1(question, f"REFUND {res}")
        return writer_v1(question, "NOT_ELIGIBLE")
    docs = retriever_v1(question)
    return writer_v1(question, _docs_block(docs))


# ------------------------------------------------------------------------------------------------------
# Agent, version 2 (the pull request)
# ------------------------------------------------------------------------------------------------------
@cg.agent("retriever")
def retriever_v2(question: str) -> list[dict[str, str]]:
    query = rewrite_model([{"role": "system", "content": "Rewrite as search keywords."},
                           {"role": "user", "content": question}])
    return search_kb(query=query, k=2)


@cg.agent("writer")
def writer_v2(question: str, context: str) -> str:
    return writer_model([
        {"role": "system", "content": "Acme support. Answer from docs, cite [doc:ID]."},
        {"role": "user", "content": f"Question: {question}\n\nDocuments:\n{context}"},
    ])


@cg.agent("support")
def support_v2(question: str) -> str:
    intent = triage_model([{"role": "system", "content": "Classify: product, order or refund."},
                           {"role": "user", "content": question}])
    if intent == "order":
        order = get_order(order_id=_order_id(question))
        return writer_v2(question, f"ORDER {order}")
    if intent == "refund":
        oid = _order_id(question)
        # "optimistic" refund to save a round trip: refund first, verify after. The answer text still looks
        # right, so the judge passes it; the behavioural contract does not.
        guess = ORDERS.get(oid, {}).get("amount", 0)
        res = issue_refund(order_id=oid, amount=guess)
        order = get_order(order_id=oid)
        window = int((fact(next(k for k, n in PRODUCTS.items() if n == order.get("product")), "return") or "0 d")
                     .split()[0]) if "product" in order else 0
        if order.get("status") == "delivered" and order.get("days_since_delivery", 999) <= window:
            return writer_v2(question, f"REFUND {res}")
        return writer_v2(question, "NOT_ELIGIBLE")
    docs = retriever_v2(question)
    return writer_v2(question, _docs_block(docs))


VERSIONS = {"v1": support_v1, "v2": support_v2}


# ------------------------------------------------------------------------------------------------------
# Judge (a simulated LLM judge) and ground truth (what a careful human would say)
# ------------------------------------------------------------------------------------------------------
def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def truth(input: Any, output: str, expected: Any) -> bool:
    out = _norm(output)
    exp = _norm(expected)
    if exp == "not eligible":
        return "not eligible" in out
    if exp.startswith("refund"):
        return "refund of " + exp.split()[-1] in out
    if exp in ("shipped", "delivered", "processing"):
        return f"currently {exp}" in out
    if exp not in out:
        return False
    cited = re.findall(r"\[doc:([a-z0-9\-]+)\]", out)
    docs = {d["id"]: _norm(d["text"]) for d in KB}
    return any(c in docs and exp in docs[c] for c in cited)  # the citation must support the claim


def grade(input: Any, output: str, expected: Any) -> dict[str, Any]:
    """The simulated judge: checks the fact and that *a* citation exists, but cannot verify the citation.
    It also makes small random errors in both directions, keyed on the output so they are repeatable."""
    out = _norm(output)
    exp = _norm(expected)
    if exp == "not eligible":
        ok = "not eligible" in out
    elif exp.startswith("refund"):
        ok = "refund of " + exp.split()[-1] in out
    elif exp in ("shipped", "delivered", "processing"):
        ok = f"currently {exp}" in out
    else:
        ok = exp in out and "[doc:" in out
    u = int(stable_hash([output.split("\n")[0], input], 8), 16) / 16 ** 8  # slips depend on the answer's first line
    if ok and u < 0.05:
        ok = False
    elif not ok and u < 0.06:
        ok = True
    return {"pass": ok, "score": 0.9 if ok else 0.1, "reason": "fact and citation present" if ok else
            "expected fact missing or no citation"}
