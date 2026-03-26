# glass-rag-shared

# RAG Engine

Glass implements a production Retrieval-Augmented Generation engine that spans three architectural tiers: classic RAG, Agentic RAG, and Multi-Agent RAG. Each tier builds on the one below it, and all three are active in the current codebase.

![RAG vs Agentic RAG reference](../assets/rag-vs-agentic-rag-reference.png)
*Reference: RAG vs Agentic RAG architecture patterns (Andreas Horn). Glass implements all three tiers.*

## Architecture Tiers

### Tier 1 -- Classic RAG (Chat Pipeline)

The foundational retrieval-augmented generation path used by every Glass Chat interaction when space memory is enabled.

```
User Message
    |
    v
+------------------+
| Space Memory     |  Is memory enabled for this space?
| Settings Check   |
+------------------+
    |
    v
+------------------+
| Hybrid Retrieval |  BM25 keyword + embedding similarity (768-d, text-embedding-004)
|  (searchMemory)  |  Reciprocal Rank Fusion (RRF, k=60)
|                  |  Scope filtering (spaceId, groupId)
|                  |  Recency boost (exp decay)
+------------------+
    |
    v
+------------------+
| Augmented Prompt |  System prompt + "## Your Memory" context block
| Construction     |  + optional Google Search grounding
+------------------+
    |
    v
+------------------+
| LLM Inference    |  Vertex AI / OpenAI / Anthropic / Ollama
| (streaming)      |
+------------------+
    |
    v
+------------------+
| Post-Response    |  extractMemoryFacts() -> deduplicate -> storeMemoryNode()
| Fact Extraction  |  Auto-stores new facts if space.memory.autoStore is enabled
+------------------+
    |
    v
Response streamed to user
```

**Key code path**: `ai:send-request` handler in `main.js`:
1. `retrieveMemoryContext(spaceId, groupId, userMessage)` calls `searchMemory()`
2. Retrieved nodes are formatted and appended to the system prompt under `## Your Memory`
3. LLM generates a response with full memory context
4. `storeConversationMemory()` extracts and persists new facts

### Tier 2 -- Agentic RAG (Agent Runner)

The Agent Runner adds autonomous reasoning on top of retrieval. Each agent has its own identity, instructions, memory scope, and tool access.

```
Incoming Message (Glass Chat, WhatsApp, Telegram)
    |
    v
+------------------+
| Router           |  Prefix routing ("agent-name: message"),
| (routeMessage)   |  group mapping, or default agent
+------------------+
    |
    v
+------------------+
| Memory Retrieval |  Agent-scoped searchMemory()
| + System Prompt  |  Agent instructions + retrieved memory + session history
+------------------+
    |
    v
+------------------+
| LLM + Tool Loop  |  Agent calls tools, receives results, reasons, iterates
| (callLLM)        |  Until final answer or max iterations
+------------------+
    |
    v
+------------------+
| Post-Run         |  extractMemoryFacts() on the full conversation
| Fact Extraction  |  New facts stored with agent attribution
+------------------+
    |
    v
Response returned to channel
```

**Key code path**: `agent-runner/runner.js`:
1. `executeAgentPipeline()` retrieves memory via `ctx.searchMemory()`
2. Memory appended to agent's system prompt
3. LLM called with tool definitions; tool loop runs until resolution
4. `postRunFactExtraction()` persists new knowledge asynchronously

### Tier 3 -- Multi-Agent RAG (Full System)

The complete Glass architecture operates as a multi-agent RAG system with shared memory, multiple channels, background maintenance, and an MCP server for external tool integration.

```
                    +-------------------+
                    | Shared Memory     |  Short-term: session/chat history
                    | Graph             |  Long-term: facts, summaries, preferences
                    | (BM25 + Embeddings|  Edges: follows, causes, similar_to, binds_to
                    |  + RRF)           |
                    +--------+----------+
                             |
              +--------------+--------------+
              |              |              |
        +-----v----+  +-----v----+  +------v-----+
        | GlassChat |  | WhatsApp |  | Telegram   |  Channels
        | Channel   |  | Channel  |  | Channel    |  (input/output)
        +-----------+  +----------+  +------------+
              |              |              |
              +--------------+--------------+
                             |
                    +--------v----------+
                    | Router            |  Routes to correct agent by prefix,
                    | (routeMessage)    |  group mapping, or default
                    +--------+----------+
                             |
              +--------------+--------------+
              |              |              |
        +-----v----+  +-----v----+  +------v-----+
        | Agent 1   |  | Agent 2  |  | Agent N    |  Named agents with
        | (general) |  | (custom) |  | (custom)   |  distinct instructions
        +-----------+  +----------+  +------------+
              |              |              |
              +--------------+--------------+
                             |
                    +--------v----------+
                    | LLM Inference     |  Provider-routed via AI profiles
                    | + Tool Execution  |  Budget-aware, health-checked
                    +--------+----------+
                             |
              +--------------+--------------+
              |              |              |
        +-----v----+  +-----v----+  +------v-----+
        | MCP       |  | Gardener |  | Revenue    |  Subsystems
        | Server    |  | (bg      |  | Engine     |
        | (HTTP     |  |  memory  |  | (signals,  |
        |  tools)   |  |  maint)  |  |  nudges)   |
        +-----------+  +----------+  +------------+
```

**Components mapped to Multi-Agent RAG concepts:**

| Multi-Agent RAG Concept | Glass Implementation |
|------------------------|---------------------|
| Short-Term Memory | Session/chat history per conversation |
| Long-Term Memory | Memory Graph nodes (facts, summaries, preferences, excerpts) |
| Planning (ReACT/CoT) | Agent tool loop with iterative reasoning |
| Aggregator Agent | Router + channel dispatch |
| MCP Servers | `@modelcontextprotocol/sdk` HTTP server on `127.0.0.1:3010` |
| Local Data Sources | Profile data, memory nodes, revenue data, document chunks |
| Search Servers | Google Search grounding (when enabled on AI profile) |
| Cloud Servers | Vertex AI, OpenAI, Anthropic provider adapters |
| Generative Model | Provider-routed LLM (model selected by Router based on tier/budget) |

## Hybrid Retrieval Engine (Detail)

The core retrieval engine powers all three tiers. It runs entirely local (no external vector database required).

### BM25 Keyword Search

- Inverted index built at startup and maintained incrementally
- Standard BM25 scoring with `k1=1.2`, `b=0.75`
- Tokenization: lowercase, split on whitespace and punctuation, stop-word filtered
- Returns top 50 candidates by default

### Embedding Similarity Search

- Model: `text-embedding-004` (768 dimensions) via Vertex AI
- Cosine similarity between query embedding and stored node embeddings
- Threshold: minimum 0.65 similarity to qualify
- Returns top 50 candidates by default

### Reciprocal Rank Fusion (RRF)

Merges BM25 and embedding results:

```
score(d) = Σ  1 / (k + rank_S(d))    for S in {BM25, Embedding}
```

Where `k = 60`. Documents appearing in both result sets receive a combined boost.

### Scope Filtering

Results are filtered by the requesting context:
- **Space-level**: only nodes bound to the active space
- **Group-level**: nodes bound to the active group (narrower scope)
- **Cross-space**: optional, controlled by `crossSpaceRetrieval` setting

### Recency Boost

```
effectiveScore = fusedScore * exp(-decayRate * daysSinceLastAccess)
```

Recently accessed memories rank higher. Access reinforcement bumps relevance on retrieval.

## Memory Lifecycle (Gardener)

The Gardener runs background maintenance on the memory graph:

| Task | Schedule | Action |
|------|----------|--------|
| Light tick | Every 5 min | Relevance decay, access stats |
| Deep tick | Every 60 min | Duplicate consolidation (embedding cosine >= 0.9), pruning candidates |
| Sleep tick | Every 24 hr | Archive stale nodes, compact storage |

### Consolidation

When two nodes have cosine similarity >= 0.9, the Gardener merges them into a single summary node, preserving provenance edges.

### Fact Extraction

After LLM responses, `extractMemoryFacts()` uses the LLM itself to extract structured facts from the conversation. Each fact is checked against existing nodes via embedding similarity (threshold 0.92) to prevent duplicates.

## Configuration

### Space-Level Memory Settings

Each space controls its own memory behavior:

| Setting | Default | Description |
|---------|---------|-------------|
| `memory.enabled` | `true` | Enable/disable RAG for this space |
| `memory.autoStore` | `true` | Auto-extract and store facts after responses |
| `memory.maxContextNodes` | `10` | Max memory nodes injected into prompt |
| `memory.retrievalScope` | `space` | Scope boundary: `space` or `group` |
| `memory.crossSpaceRetrieval` | `false` | Allow retrieval from sibling spaces |

### AI Profile RAG Toggle

Each AI profile has a `grounding.ragEnabled` flag that controls whether the RAG pipeline activates for chat completions using that profile.

## MCP Server

Glass exposes an MCP-compatible HTTP server for external tool integration:

- **Transport**: Streamable HTTP on `POST /mcp`
- **Default endpoint**: `http://127.0.0.1:3010/mcp`
- **Current tools**: `get-profile-summary` (returns workspace/space/layout overview)
- **Protocol**: `@modelcontextprotocol/sdk` with standard tool registration

The MCP server enables external agents and tools to query Glass state, forming the "MCP Servers" layer in the multi-agent architecture.

## How It All Connects

1. **User sends a message** in Glass Chat
2. **Router** resolves the target (direct LLM chat or agent pipeline)
3. **Memory retrieval** runs hybrid search scoped to the active space/group
4. **Augmented prompt** is constructed: system instructions + retrieved memory + user message
5. **LLM generates** a response, optionally calling tools in a loop (agent mode)
6. **Response streams** back to the user
7. **Fact extraction** runs asynchronously, storing new knowledge
8. **Gardener** maintains memory health in the background
9. **MCP server** allows external systems to participate

This architecture ensures that every interaction benefits from accumulated knowledge while keeping the system observable, budget-aware, and maintainable.

Copyright 2026 - Kimbodo LLC. All Rights Reserved.  
