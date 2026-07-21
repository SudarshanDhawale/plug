# AI Trip Planner Agent — Project Blueprint

## 0. Purpose of this document
This is the planning layer, not the code layer. Every implementation decision downstream should trace back to something written here. If you find yourself building something that isn't justified by a requirement below, that's a sign of scope creep — cut it or add the requirement explicitly.

---

## 1. Project Definition

**One-line pitch:** A multi-user, multi-turn conversational agent that plans trips end-to-end (destination research, budget-aware flight/hotel search, itinerary generation) with persistent per-user memory, running on self-hosted infrastructure with a swappable LLM backend.

**Explicitly NOT building:**
- Horizontal scalability, load balancing, multi-node deployment
- Real payment processing or actual booking (simulate/mock the final "book" action)
- A polished production UI (functional > pretty)
- Enterprise auth (SSO, OAuth providers) — simple JWT is enough

Keeping this "not building" list visible matters — it's what stops the project from ballooning into something you never finish.

---

## 2. Users & Personas (even for a 10-20 user system, define this)

| Persona | Need | Example |
|---|---|---|
| Repeat traveler | Wants system to remember preferences across sessions | "Plan another trip like last time but to Europe" |
| Budget-conscious planner | Hard constraints must be respected | "Under ₹40k, non-negotiable" |
| Exploratory planner | Wants suggestions, not a rigid plan | "I don't know where to go, surprise me" |
| Admin (you) | Needs to see logs, swap models, manage users | Ops/debug view |

Why this matters for your job search: interviewers ask "who is this for and how did that shape your design" — having answers ready is half the interview.

---

## 3. Functional Requirements (FR)

1. **FR1 — Auth & Isolation:** Each of the 10-20 users has an isolated account; user A can never see user B's conversation history, memory, or trip data.
2. **FR2 — Multi-turn planning:** System handles a conversation that spans multiple turns and multiple planning steps (not single-shot Q&A).
3. **FR3 — Tool use:** Agent can call external tools (flight search, weather, currency conversion, maps) and incorporate real-time results into its reasoning.
4. **FR4 — Personalization:** System recalls user preferences from prior sessions (budget style, past destinations, travel companions) without the user re-stating them.
5. **FR5 — Constraint enforcement:** Budget and date constraints stated by the user must be validated against actual retrieved data before being presented as a final itinerary (no hallucinated numbers).
6. **FR6 — Explainability:** User can ask "why did you suggest this?" and get a grounded answer referencing actual retrieved data, not fabricated reasoning.
7. **FR7 — Model portability:** Switching the underlying LLM (cloud API ↔ local Ollama model) requires a config change only, no code changes in business logic.
8. **FR8 — Session resumoption:** User can close the app and resume an in-progress trip plan later.

## 4. Non-Functional Requirements (NFR)

1. **NFR1 — Isolation is structural, not just filtered:** Don't just filter queries by `user_id` in application code — this is the #1 place demo projects fake it. Decide now: are you doing row-level scoping in SQLite, separate vector collections per user, or both? (Recommendation below.)
2. **NFR2 — Latency budget:** Local model responses will be slower than API — define an acceptable ceiling (e.g., <15s per turn for local, <5s for API) so you have a concrete target to test against.
3. **NFR3 — Observability:** Every agent decision (tool called, reasoning step, memory retrieved) should be loggable/traceable — this is what "explainability" and debugging both depend on.
4. **NFR4 — Cost control (API mode):** Token usage per session should be logged so you can reason about cost — a real enterprise concern, good to demonstrate awareness of even in a toy project.
5. **NFR5 — Reproducibility:** Someone should be able to clone your repo, set two env vars, and run it. This is what makes it a credible portfolio piece vs. "works on my machine."

---

## 5. Core Design Decisions (the ones worth defending in an interview)

### 5.1 Isolation model
**Decision:** Row-level scoping in SQLite (`user_id` foreign key on every table) **combined with** per-user Chroma collections (not just metadata filters).
**Why not metadata filtering alone:** it's a single point of failure — one missed `where` clause leaks data across users. Separate collections make leakage structurally harder, and it's a stronger interview answer ("I chose collection-level isolation over filter-level because filters are an application-logic guarantee, not a storage-layer guarantee").

### 5.2 Agent orchestration: hand-rolled loop vs. LangGraph
**Recommendation: build the loop by hand first** (a `while` loop with explicit state), *then* port to LangGraph once you understand what LangGraph is abstracting away.
**Why:** "I used LangGraph" is a weak interview answer if you can't explain what it's doing under the hood. "I built the agent loop myself, then adopted LangGraph for the checkpointing/state-persistence features" is a strong one — it shows you know the fundamentals and made a deliberate abstraction choice.

### 5.3 Model provider abstraction — the interface contract
This is your most important design artifact. Define it before writing any provider code. Minimum contract:

```
LLMProvider.chat(messages, tools, system_prompt) -> {
    content: str | None,
    tool_calls: list[{name, arguments}] | None,
    finish_reason: str,
    usage: {input_tokens, output_tokens}
}
```

Both Claude's API and Ollama's API need to be normalized into this shape — they don't return identical formats natively. This normalization layer is the actual engineering work; treat it as its own mini-project with its own tests.

**Open question for you to decide before building:** does your abstraction also need to normalize *tool-calling syntax*? (Claude's tool_use blocks vs. Ollama/OpenAI-style function calling differ.) Decide this now — it changes your interface design.

**RESOLVED (see section 9):** Phase one uses OpenAI's API only for chat, no local model yet. A minimal `EchoProvider` dummy is implemented alongside it — not as a real feature, but as a test harness to confirm the abstraction doesn't leak OpenAI-specific assumptions into orchestration code. This keeps the provider-swap architecture honest without over-engineering a local model integration before it's needed.

### 5.3.1 Embeddings are a separate abstraction from chat
`EmbeddingProvider` is its own interface, distinct from `LLMProvider` — not bolted onto the same class:

```python
class LLMProvider(ABC):
    @abstractmethod
    def chat(self, messages, tools=None, system_prompt=None) -> LLMResponse: ...

class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, text: str) -> list[float]: ...
```

Reasoning: chat and embeddings are fundamentally different jobs (generation vs. vectorization), and a provider like OpenAI happening to offer both doesn't mean your code should assume "one provider = one class handles everything." Config selects each independently:
```
CHAT_PROVIDER=openai
EMBEDDING_PROVIDER=openai   # can become "ollama" later without touching CHAT_PROVIDER
```
This means adopting a local embedding model later (cheap to run even on modest hardware, unlike a full local chat LLM) is a one-line config change, not a refactor.

**Phase one implementation:** both chat and embeddings use OpenAI (`gpt-4o-mini` or similar for chat, `text-embedding-3-small` for embeddings) — consistent with the "start with hosted APIs, defer local models" decision above.

### 5.4 Memory: what gets stored, and how it decays
Don't just store "everything" — define an explicit memory policy:
- **Facts** (stable): home city, typical budget range, preferred travel style → stored as structured key-value, not embeddings
- **Episodic** (per-trip): what was planned, when, outcome → stored as embedded summaries for semantic recall
- **Never store:** raw conversation transcripts as "memory" — summarize before storing, or your context window balloons and retrieval gets noisy

This distinction (structured facts vs. embedded episodic memory) is itself a talking point — many demo projects just dump everything into one vector store, which is a known anti-pattern.

**RESOLVED — personalization must be explicit, not silent (see section 9):** When retrieved memory shapes a response, the response must explicitly acknowledge it (e.g., "since you preferred budget stays last time..."), rather than silently baking it into the suggestion with no acknowledgment. Reasoning: a silent version makes it impossible to tell, during your own testing, whether a good-fitting answer came from the memory system actually working or from the model making a generically reasonable guess anyway. Explicit acknowledgment gives undeniable proof the retrieval step fired. This can be relaxed to a subtler, non-announced style later, once the system is trusted to actually work.

**Concrete test scenario to validate this (define before building, not after):**
- Session 1: user states a preference naturally, e.g. "Plan a 5-day trip to Goa, I like staying in budget hostels and eating street food."
- Session 2 (later, new session): user does NOT restate the preference, e.g. "Plan another trip, this time to Manali."
- Pass condition: response references the earlier preference explicitly (budget hostels suggested + memory acknowledged in text), not just a generic Manali itinerary that happens to be budget-friendly by coincidence.

### 5.5 Constraint enforcement (FR5) — where does validation live?
Decide: is budget validation done (a) by the LLM being told the constraint in the prompt (weak — it can still hallucinate), or (b) by a deterministic post-generation check in code that rejects/flags itinerary outputs exceeding budget (strong)?
**Recommendation:** (b), implemented as a Pydantic-validated output schema with a `total_cost` field checked against `user.budget` before the response is shown. This is the "guardrails" layer earning its keep, not just theoretical.

---

## 6. Data Model (draft — refine before coding)

```
users
  id, name, email, created_at, budget_default, home_city

sessions
  id, user_id, started_at, status (active/completed/abandoned)

messages
  id, session_id, role (user/assistant/tool), content, tool_name, timestamp

trips
  id, user_id, session_id, destination, start_date, end_date,
  budget, status (draft/finalized), itinerary_json

user_facts   (structured long-term memory)
  id, user_id, fact_key, fact_value, updated_at
  e.g. (user_id=3, "preferred_travel_style", "budget backpacking")

trip_memories  (episodic, embedded)
  id, user_id, trip_id, summary_text, embedding_ref, created_at

tool_call_log   (observability)
  id, session_id, tool_name, arguments_json, result_json, latency_ms, timestamp
```

Notice `tool_call_log` — this table alone gives you a debugging UI, a demo-able "show your work" feature, and NFR3 (observability) for free.

---

## 7. Agent Reasoning Flow (trip planning specifically)

```
User message
  │
  ▼
Load session + last N messages (short-term memory)
  │
  ▼
Retrieve user_facts (structured) + top-k trip_memories (semantic) for this user
  │
  ▼
Construct system prompt = persona + retrieved facts + retrieved memories
  │
  ▼
Agent loop:
  LLM reasons → needs destination info? weather? flights? hotels? budget check?
     → call tool → log to tool_call_log → append result to context
     → repeat until LLM signals "ready to respond" or max_iterations hit
  │
  ▼
Validate output against Pydantic schema + budget constraint (deterministic check)
  │
  ▼
If valid → present to user, store trip draft
If invalid → loop back with validation error fed to LLM ("this exceeds budget by X, revise")
  │
  ▼
On trip finalization → summarize session → store as trip_memory (embedded)
```

The **validation-failure retry loop** is worth building even though it's extra work — it's the difference between "an LLM wrapper" and "an agent system with guardrails," which is exactly the distinction hiring managers are trying to screen for right now.

---

## 8. Phased Milestones (with acceptance criteria, not just tasks)

**Milestone 0 — Provider abstraction skeleton**
Done when: you can run the same hardcoded prompt through both Ollama and Claude via one function call, get normalized output, and print token usage for both.

**Milestone 1 — Multi-user skeleton (no LLM yet)**
Done when: 3 test users can log in, each sees only their own empty session list. Isolation tested with an explicit test: user A cannot fetch user B's session by guessing/incrementing IDs.

**Milestone 2 — Single-turn Q&A with RAG**
Done when: a user can ask a static travel-FAQ question and get an answer grounded in a small knowledge base you've embedded, with retrieval citations visible in logs.

**Milestone 3 — Tool-calling agent (single tool)**
Done when: agent can call one real tool (e.g., Open-Meteo weather) mid-conversation and use the result in its answer, with the call visible in `tool_call_log`.

**Milestone 4 — Multi-tool agent loop**
Done when: full trip-planning flow works with 2-3 tools chained, with the retry-on-validation-failure loop functioning (test by deliberately setting an unreachable budget).

**Milestone 5 — Memory & personalization**
Done when: a second session from the same user references a preference from session 1 without the user restating it, and you can point to the retrieved memory in logs as proof it wasn't a coincidence.

**Milestone 6 — Provider swap validation**
Done when: you run the *entire* milestone-4 flow twice — once on Claude API, once on local Ollama — and can articulate the behavioral differences you observed (this comparison is itself a great interview story).

**Milestone 7 — Observability & polish**
Done when: you have a simple admin view showing tool calls, latencies, and token costs per session.

Each milestone should take you roughly 3-7 days depending on your pace. Don't move to the next milestone until the current one's acceptance criterion is genuinely met — this is what separates a project you can defend under questioning from one that just "sort of works."

---

## 9. Risks & Open Decisions to Resolve Before Coding

**Status: all four resolved for Phase One.** Local-model concerns are deferred, not solved — revisit when Ollama integration actually begins.

| Risk / Decision | Why it matters | RESOLVED — Phase One decision |
|---|---|---|
| Local model tool-calling reliability | Smaller open models are inconsistent at emitting well-formed tool calls | **Deferred, not solved.** Phase one uses OpenAI API only for chat — no local model yet. A minimal `EchoProvider` dummy (see 5.3) keeps the provider-swap abstraction honest without needing a real local model working today. Revisit this risk directly when Ollama integration begins later. |
| Free travel APIs may be rate-limited or require approval | Could block Milestone 3-4 | **No fallback/mocking built upfront.** Use Amadeus (or similar) directly, accept basic platform rate limits as-is. Failures are loud (API error), not silent, so this can be handled reactively rather than defensively. |
| Embedding model choice (local vs API) | Affects whether the system is *fully* self-hostable | **OpenAI for both chat and embeddings** (`text-embedding-3-small`), via a separate `EmbeddingProvider` interface (see 5.3.1) so a future switch to local embeddings is a one-line config change, not a refactor. |
| Scope of "personalization" demo | Easy to under-build this and have it be invisible, or untestable, even to yourself | **Explicit acknowledgment style locked in** (see 5.4): responses must reference retrieved memory in text, not silently bake it in — so you have undeniable proof the retrieval step fired during your own testing, not just a plausible-looking coincidence. Concrete 2-session test scenario defined in 5.4. |

---

## 10. How Each Piece Maps to a Resume Bullet / Interview Story

| Component | Interview talking point |
|---|---|
| Provider abstraction | "Normalized heterogeneous LLM APIs (cloud + self-hosted) behind a single interface, enabling zero-code-change model swaps" |
| Collection-level isolation | "Chose storage-layer isolation over filter-layer isolation to eliminate a class of data-leakage bugs" |
| Hand-rolled agent loop | "Implemented the agent reasoning loop from first principles before adopting LangGraph, to fully own the state machine" |
| Validation/retry loop | "Built deterministic guardrails with LLM-in-the-loop correction, rather than relying on prompt-only constraint enforcement" |
| Structured vs episodic memory split | "Designed a two-tier memory system separating stable user facts from embedded episodic trip history" |
| tool_call_log table | "Instrumented every tool invocation for full observability and auditability of agent decisions" |

---

## Next step
Pick one section above you want to interrogate further before we touch code — the isolation model, the provider abstraction contract, the memory policy, or the milestone plan itself. Which one feels least solid to you right now?
