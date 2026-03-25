# Architecture

## System Context

```mermaid
C4Context
    title System Context — Med-Agentic RAG

    Person(physician, "Physician", "Asks clinical questions in Arabic or English")

    System(rag, "Med-Agentic RAG", "Hybrid RAG agent that routes questions to SQL or vector search")

    System_Ext(openrouter, "OpenRouter", "LLM API proxy (GPT-4o-mini)")
    System_Ext(pinecone, "Pinecone", "Managed vector database")
    System_Ext(langsmith, "LangSmith", "LLM observability & tracing")

    Rel(physician, rag, "Asks questions via Streamlit UI")
    Rel(rag, openrouter, "LLM calls (SQL generation, synthesis)")
    Rel(rag, pinecone, "Semantic search over EEG research")
    Rel(rag, langsmith, "Sends execution traces")
```

## Component Diagram

```mermaid
graph LR
    subgraph Presentation
        FE[Streamlit Frontend<br/>RTL Arabic UI]
    end

    subgraph Application ["Application Layer"]
        APP[FastAPI<br/>app.py]
        CFG[Pydantic Settings<br/>config.py]
        LOG[Structured Logging<br/>logging_config.py]
    end

    subgraph Agent ["Agent Layer"]
        RT[LangGraph Router<br/>router.py]
        EEG[EEG Research Tool<br/>Pinecone retriever]
        SQL[SQL Toolkit<br/>LangChain auto-generated]
    end

    subgraph Data ["Data Layer"]
        PG[(PostgreSQL)]
        PC[(Pinecone)]
    end

    FE -->|HTTP| APP
    APP --> RT
    RT --> EEG
    RT --> SQL
    EEG --> PC
    SQL --> PG
    APP --> CFG
    APP --> LOG
```

## Data Flow

### Query Processing

```
1. User submits question via Streamlit UI
   └─→ HTTP POST /ask {"question": "..."}

2. FastAPI validates request (Pydantic)
   └─→ QueryRequest model checks field types

3. Agent receives HumanMessage
   └─→ LangGraph ReAct loop begins

4. Agent THINKS: reads the question, decides which tool(s) to call
   └─→ LLM call #1 (routing decision)

5a. If structured query → SQL toolkit
    ├─→ sql_db_list_tables (discover schema)
    ├─→ sql_db_query (generate + execute SELECT)
    └─→ sql_db_query_checker (validate SQL safety)

5b. If research query → EEG tool
    └─→ retriever.invoke() → Pinecone semantic search → top-3 chunks

5c. If hybrid → both 5a and 5b

6. Agent SYNTHESIZES: combines tool results into final answer
   └─→ LLM call #N (final synthesis)

7. FastAPI returns QueryResponse
   └─→ {"status": "success", "agent_response": "..."}
```

### Data Ingestion (One-time Setup)

```
CSV files → database/setup.py → PostgreSQL (5 tables)
PDF file  → database/vector_store.py → chunk (1000 chars, 200 overlap)
                                      → embed (text-embedding-3-small)
                                      → upsert to Pinecone (157+ vectors)
```

## Architecture Decision Records (ADRs)

### ADR-1: LangGraph over plain LangChain agents

**Context:** LangChain provides `AgentExecutor` for agent orchestration. LangGraph is newer and models agents as explicit state machines.

**Decision:** Use LangGraph's `create_react_agent`.

**Rationale:**
- LangGraph makes the agent an explicit graph (nodes = steps, edges = transitions). You can visualize, interrupt, and replay any step.
- For medical queries, auditability matters — you need to see exactly which tools were called and in what order.
- LangGraph supports streaming, human-in-the-loop, and checkpointing out of the box.
- `AgentExecutor` is being soft-deprecated in favor of LangGraph.

**Trade-off:** LangGraph has a steeper learning curve. For simple single-tool agents, `AgentExecutor` is simpler.

### ADR-2: Pinecone over Chroma/FAISS

**Context:** Vector storage options range from in-memory (FAISS), embedded (Chroma), to managed (Pinecone, Weaviate, Qdrant).

**Decision:** Use Pinecone (managed service).

**Rationale:**
- Managed infrastructure — no server to maintain, automatic scaling, backups handled by the provider.
- In a healthcare context, operational simplicity reduces risk. Self-hosting a vector DB adds an ops burden (backup schedules, disk monitoring, version upgrades).
- Free tier (100K vectors) is sufficient for this use case (157 vectors).
- Trade-off: vendor lock-in and network latency vs. FAISS's zero-latency in-process search. At 157 vectors the latency difference is negligible.

**When to reconsider:** If latency requirements are <10ms (FAISS), or if data sovereignty requires on-premises storage (Chroma/Qdrant self-hosted).

### ADR-3: OpenRouter as LLM proxy

**Context:** The system needs access to OpenAI models (GPT-4o-mini, text-embedding-3-small).

**Decision:** Use OpenRouter instead of direct OpenAI API.

**Rationale:**
- OpenRouter provides a unified API across multiple providers (OpenAI, Anthropic, Mistral, etc.). Switching models requires changing one config value, not refactoring API calls.
- Useful for cost optimization — can test cheaper models without code changes.
- Compatible with LangChain's `ChatOpenAI` class (just change `openai_api_base`).

**Trade-off:** Extra network hop (client → OpenRouter → OpenAI → back). Adds ~50-100ms latency per call. Acceptable for this use case.

### ADR-4: pydantic-settings for configuration

**Context:** The original codebase used scattered `os.getenv()` calls and a hardcoded database URL.

**Decision:** Centralize all configuration in a single `Settings` class using `pydantic-settings`.

**Rationale:**
- Type validation at startup — `openai_api_key: str` with no default means the app crashes immediately if the env var is missing, with a clear error message.
- One source of truth — every module imports `from config import settings` instead of calling `os.getenv()` with potentially inconsistent default values.
- Automatic `.env` file loading — no need for manual `load_dotenv()` calls.

### ADR-5: Multi-stage Docker build

**Context:** The Python application has compiled C dependencies (psycopg2, numpy).

**Decision:** Use a two-stage Dockerfile (builder + runtime).

**Rationale:**
- Builder stage: installs `gcc`, `libpq-dev`, compiles wheels → ~800MB
- Runtime stage: copies only compiled packages + app code → ~150MB
- 5x smaller image = faster CI builds, faster pulls in deployment, smaller attack surface for security scanners (Trivy).
- Non-root user (`appuser`) limits blast radius of container compromise.

## Scalability Considerations

### Current capacity
- Single FastAPI process with synchronous agent calls
- Each question blocks for 5-15 seconds (multiple LLM API calls)
- Suitable for ~10 concurrent users

### Scaling to 100x load

1. **Horizontal scaling:** Run multiple API containers behind a load balancer. The app is stateless (no in-memory sessions), so any instance can handle any request.

2. **Async agent execution:** Replace `agent_executor.invoke()` with `agent_executor.ainvoke()`. FastAPI is async-native — this unblocks the event loop during LLM calls.

3. **Response caching:** Add Redis caching for repeated questions. Cache key = hash of the question. TTL = 1 hour (clinical data changes infrequently). This eliminates redundant LLM calls for common queries like "how many patients?"

4. **Connection pooling:** Replace per-request DB connections with SQLAlchemy's connection pool (`pool_size=20, max_overflow=10`). Already partially handled by SQLAlchemy defaults.

5. **Rate limiting:** Add `slowapi` or API gateway rate limiting to prevent runaway costs from LLM API calls. Critical for any system billing per token.

6. **Retriever optimization:** For the vector search tool, precompute and cache embeddings for common query patterns. Pinecone supports namespaces for multi-tenant isolation if expanding to multiple hospitals.
