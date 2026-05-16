# DEPLOY.md — Productive Surprise Feed: Real Data, API, and Infrastructure Gaps

This document maps every placeholder, stub, or synthetic fixture in the codebase to
the real data source, API call, or infrastructure resource that must be wired before
the system can run in production. It also allocates the available Cloudflare for
Startups credits (~$250K) and $250 in DigitalOcean credits against the deployment.

---

## Table of Contents

- [Data Sources](#data-sources)
- [Feature Store](#feature-store)
- [Atlas Model Training](#atlas-model-training)
- [Kafka Event Streams](#kafka-event-streams)
- [gRPC / Service Endpoints](#grpc--service-endpoints)
- [Infrastructure Allocation](#infrastructure-allocation)
  - [Cloudflare for Startups](#cloudflare-for-startups)
  - [DigitalOcean ($250 credits)](#digitalocean-250-credits)
- [Environment Variables and Secrets](#environment-variables-and-secrets)
- [Deployment Checklist](#deployment-checklist)

---

## Data Sources

### News Item Corpus (Atlas Retrieval index)

| Placeholder | File | Real data needed |
|---|---|---|
| `financial_corpus.npz` | `phoenix/run_pipeline.py` | Pre-computed Atlas retrieval embeddings for every item in the live corpus. Must be rebuilt incrementally as new items arrive. |
| `corpus["item_ids"]` | `phoenix/run_pipeline.py` | Integer IDs assigned by your internal item ID service at ingest time. |
| `corpus["instruments"]` | `phoenix/run_pipeline.py` | Primary instrument ticker linked to each news item (e.g., `"AAPL"`, `"SPY"`). Sourced from NLP entity-linking or vendor metadata. |
| `corpus["topics"]` | `phoenix/run_pipeline.py` | Content topic tag (e.g., `"earnings"`, `"macro"`, `"M&A"`). |

**Vendor options (choose ≥ 1):**

- **SEC EDGAR EDGAR Full-Text Search API** (free) — filings, 8-Ks, 10-Qs, 10-Ks
- **Refinitiv/LSEG Elektron** — wire services (Reuters), analyst reports, exchange announcements
- **Bloomberg B-PIPE / Open API** — real-time and historical financial news
- **Alpaca News API** — aggregated financial news, lower cost for early stage
- **Benzinga News API** — financial headlines with instrument tags pre-attached

> For early stage, start with SEC EDGAR (free) + Alpaca or Benzinga for wire coverage.

---

### Portfolio State (Π_u^t)

| Field | Where used | Real data needed |
|---|---|---|
| `portfolio_instrument_ids` | `phoenix/recsys_model.py`, `run_pipeline.py` | Array of integer instrument IDs for the user's current holdings. Must be fetched per-request from a holdings API or feature store. |
| `portfolio_weights` | same | Normalized position weights (fraction of NAV per instrument). |
| `portfolio_sector_exposures` | same | 11-element GICS sector exposure vector. Derivable from holdings if instrument→sector mapping is available. |

**Integration options:**

- **Internal brokerage API / custody data** — most accurate; direct from trade system of record
- **Plaid / Finicity** — aggregated holdings for multi-custodian terminal users
- **Alpaca / Interactive Brokers API** — if the terminal has a brokerage integration

The portfolio state must be available at inference time (< 10ms lookup target). Store
the most recent portfolio snapshot in a fast key-value store keyed by user ID.

---

### Query Trajectory (Q_u^{≤t})

| Field | Where used | Real data needed |
|---|---|---|
| `query_tokens` | `phoenix/recsys_model.py`, `run_pipeline.py` | BPE token IDs of the user's recent search queries within the terminal. Requires a tokenizer trained on financial vocabulary (see §Atlas Model Training). |

Queries must be logged from the terminal's search bar and stored in an ordered per-user
event log (Redis sorted set or Cloudflare Workers KV with timestamp keys). The
attribution window is the same 24h window used for training labels.

---

### Session Graph (S_u^t)

| Field | Where used | Real data needed |
|---|---|---|
| `session_item_hashes` | `phoenix/recsys_model.py` | Hash IDs of items consumed in the current session, in topological order. |
| `session_depths` | same | Depth of each node in the DAG (0 = session anchor). |

The session graph is constructed in real time by the Home Mixer side-effect stage
(`home-mixer/server.rs`, side effects). It must be persisted to a fast store (Cloudflare
Durable Objects or Workers KV) and retrieved at the start of each request.

---

### User Action History (A_u^{≤t})

| Field | Where used | Real data needed |
|---|---|---|
| `history_item_hashes`, `history_source_hashes` | model inputs | IDs of news items the user interacted with, most-recent-first, truncated to `history_seq_len`. |
| `history_actions` | model inputs | 4-vector of binary feedback per item: [action_taken, query_shifted, deep_read_anchor, redundant_skip]. These are the observable proxies for the 4 training heads. |

Action events must be logged from the terminal UI (trade execution, watchlist edit,
alert creation, dwell time, skip/dismiss) and streamed to a feature store via the
Kafka side-effect pipeline.

---

## Feature Store

All four user-state components (action history, portfolio state, query trajectory,
session graph) must be accessible at inference time via a low-latency feature store.

**Recommended setup (Cloudflare-native):**

| Component | Storage | TTL |
|---|---|---|
| Portfolio state Π_u^t | **Cloudflare Workers KV** (key: `portfolio:{user_id}`) | 5 min (refresh on trade events) |
| Query trajectory Q_u^{≤t} | **Cloudflare Workers KV** (key: `queries:{user_id}`) | 1 hour rolling window |
| Session graph S_u^t | **Cloudflare Durable Objects** (one DO per active session) | Session lifetime |
| Action history A_u^{≤t} | **Cloudflare D1** (SQLite, keyed by user_id + timestamp) | 30-day retention |

The Home Mixer query hydrators (`home-mixer/server.rs`, `QueryBuilder::build`) must
be updated to call these stores. See the `TODO(deploy)` comment in `home-mixer/server.rs`.

---

## Atlas Model Training

The model checkpoints in `phoenix/artifacts/` are stubs. Real training requires:

### Training Labels

| Head | Label source | Notes |
|---|---|---|
| `p_action` | Trade execution logs, watchlist edit events, alert creation | Must be attributed within 24h of item impression |
| `p_revise` | Query log diff: TV distance between Q_u before and after item | Requires storing pre- and post-impression query distributions |
| `p_deep_read` | Session graph analytics: sessions reaching depth ≥ d_min and returning to anchor | Computed offline from session logs |
| `p_redundant` | Transformer similarity between item and recent A_u^{≤t}, AND no action taken | Requires the model to self-label (bootstrapped from retrieval similarity) |

### Training Data Pipeline

1. **Log collection** — Kafka topics emit user action events (impressions, trades, queries, session transitions) to Cloudflare Queues
2. **Label computation** — offline Spark/Flink job joins impressions with attribution-window outcomes; produces `(user_state, candidate, label_vector)` records
3. **Training** — JAX/Haiku training loop on GPU/TPU; export model params as NPZ artifacts
4. **Corpus re-indexing** — after each training round, re-embed all corpus items with the updated retrieval model and push to the Cloudflare Vectorize index

### BPE Tokenizer

`query_tokens` requires a BPE tokenizer trained on financial text (earnings transcripts,
filings, analyst reports). Vocabulary size is `query_vocab_size = 65536` in `QueryConfig`.

- **Option A**: Fine-tune HuggingFace `tiktoken` or `sentencepiece` on a financial corpus
- **Option B**: Use `FinBERT`'s tokenizer (Prosus AI, Apache-2.0) as a starting point

---

## Kafka Event Streams

The Ledger service (`thunder/`) consumes Kafka topics for item create/update/expire events.

| Current stub | Real topic | Schema |
|---|---|---|
| Empty Kafka topic in `kafka_utils::start_kafka` | `financial.news.items.v1` | `{ item_id, source_id, instrument_ids[], title, body, publication_ts, expiry_ts, news_class }` |
| — | `financial.news.deletes.v1` | `{ item_id, reason }` |
| — | `user.actions.v1` | `{ user_id, item_id, action_type, ts }` |
| — | `portfolio.updates.v1` | `{ user_id, instrument_id, weight_delta, ts }` |

**Cloudflare Queues** can replace Kafka for the event fan-out layer between your news
ingest pipeline and the Ledger/feature-store consumers, within the Cloudflare for
Startups credit limit.

---

## gRPC / Service Endpoints

| Service | Current state | Real endpoint needed |
|---|---|---|
| `ProdGizmoduckClient` (`home-mixer/server.rs`) | Calls xAI internal Gizmoduck for user roles | Replace with your own user-profile service (user roles, subscription tier, preferences) |
| `StratoClient` (`thunder/`) | Calls xAI internal Strato for following lists | Replace with your instrument-watchlist service (instruments the user follows/watches) |
| Atlas scoring service | Python model called in-process | Wrap `phoenix/` in a gRPC server (e.g., `grpcio` + `ray serve`) and call from Rust home-mixer |
| Cloudflare Vectorize | Not yet wired | Used for ANN retrieval in production; replaces the `corpus_repr @ user_repr` dot product in `run_pipeline.py` |

---

## Infrastructure Allocation

### Cloudflare for Startups

Up to $250K in credits (one year). Recommended allocation:

| Service | Use case | Estimated monthly |
|---|---|---|
| **Workers** | Home Mixer API gateway, request routing, auth | ~$5–50 |
| **Workers KV** | Portfolio state, query trajectory feature store | ~$500–2,000 |
| **Durable Objects** | Per-session session graph storage | ~$500–2,000 |
| **D1** | User action history (30-day rolling window) | ~$100–500 |
| **Queues** | Kafka-replacement for action/news event fan-out | ~$200–1,000 |
| **Vectorize** | ANN index for Atlas retrieval (corpus embeddings) | ~$1,000–5,000 |
| **R2** | Model artifact storage (NPZ checkpoints), corpus NPZ files | ≤ $10,000 credit cap |
| **Workers AI** | Optional: LLM-assisted query expansion, item summarization | ≤ $50,000 credit cap |
| **Cache Reserve / Argo** | CDN for static assets, latency optimization | ~$100–500 |
| **WAF / DDoS / Rate Limiting** | API protection | Included in base plan |
| **Zero Trust** | Internal service mesh access control | Included in base plan |

**Key limits to note:**
- R2: capped at $10,000 of credits
- Workers AI: capped at $50,000 of credits

**Priority order for Cloudflare services:**
1. Workers + Workers KV + Durable Objects (core serving infrastructure)
2. D1 (action history)
3. Queues (event streaming)
4. Vectorize (production ANN retrieval — replaces corpus NPZ dot-product)
5. R2 (model artifact storage)
6. Workers AI (optional enrichment)

---

### DigitalOcean ($250 credits)

Recommended use for compute that doesn't fit Cloudflare Workers (CPU/memory-intensive):

| Resource | Use | Est. cost |
|---|---|---|
| **GPU Droplet** (1× H100 or 4× A100 via DO GPU) | Atlas model training (JAX) | $250 burns ~2–5h of A100 time; sufficient for proof-of-concept training run |
| **Managed Kubernetes (DOKS)** | Ledger gRPC service, Home Mixer gRPC service | ~$40–80/mo for small cluster |
| **Managed PostgreSQL** | Instrument→sector mapping, item metadata | ~$15–25/mo |

> At $250 total, the most impactful use is a single GPU training run for the initial
> Atlas model checkpoint. Ongoing training should migrate to a cloud GPU provider
> with longer-term pricing (Lambda Labs, CoreWeave, or DO GPU reserved instances).

---

## Environment Variables and Secrets

The following must be set before running any service:

```bash
# News data vendor API keys
REFINITIV_APP_KEY=...
ALPACA_NEWS_API_KEY=...
SEC_EDGAR_USER_AGENT="your-app your-email@example.com"   # required by SEC

# Portfolio data
PLAID_CLIENT_ID=...
PLAID_SECRET=...

# Cloudflare
CF_ACCOUNT_ID=...
CF_API_TOKEN=...                  # Workers, KV, D1, Queues, Vectorize, R2
CF_VECTORIZE_INDEX_NAME=atlas-corpus-v1

# Kafka / Cloudflare Queues
KAFKA_BROKERS=...                 # or CF_QUEUE_ID if using Cloudflare Queues
KAFKA_TOPIC_NEWS_ITEMS=financial.news.items.v1
KAFKA_TOPIC_USER_ACTIONS=user.actions.v1
KAFKA_TOPIC_PORTFOLIO_UPDATES=portfolio.updates.v1

# Atlas model artifacts (stored in R2)
ATLAS_ARTIFACTS_R2_BUCKET=atlas-artifacts
ATLAS_RANKER_VERSION=v1
ATLAS_RETRIEVAL_VERSION=v1

# Internal services
USER_PROFILE_SERVICE_ADDR=...    # replaces Gizmoduck
WATCHLIST_SERVICE_ADDR=...        # replaces Strato
```

---

## Deployment Checklist

- [ ] SEC EDGAR access configured (free; set `SEC_EDGAR_USER_AGENT`)
- [ ] At least one news vendor API key provisioned (Alpaca or Benzinga for early stage)
- [ ] Instrument→ticker ID mapping table populated in D1 or Postgres
- [ ] Portfolio state API integrated (or Plaid aggregation for multi-custodian)
- [ ] Cloudflare for Startups account activated with payment method on file
- [ ] Workers KV namespaces created: `portfolio`, `queries`
- [ ] Durable Objects namespace created: `sessions`
- [ ] D1 database created with `user_actions` table schema
- [ ] Cloudflare Queues created: `news-items`, `user-actions`, `portfolio-updates`
- [ ] R2 bucket created: `atlas-artifacts`
- [ ] Cloudflare Vectorize index created: `atlas-corpus-v1` (dimension = `emb_size` from config)
- [ ] Initial Atlas model training run completed on DO GPU ($250 credits)
- [ ] Model artifacts uploaded to R2
- [ ] Financial corpus embedded and loaded into Vectorize
- [ ] Kafka topics replaced with Cloudflare Queues (or external Kafka wired)
- [ ] `GizmoduckClient` replaced with user-profile service client
- [ ] `StratoClient` replaced with watchlist/instrument-watch service client
- [ ] `TODO(deploy)` comments in `home-mixer/server.rs` resolved
- [ ] `TODO(deploy)` comment in `thunder/thunder_service.rs` resolved
- [ ] BPE tokenizer trained and `query_vocab_size` updated in `AtlasModelConfig`
- [ ] Load test: Ledger ≥ 200 holdings-relevant items/request at p99 < 5ms
- [ ] Load test: Atlas retrieval ≥ 1300 items/request at p99 < 50ms (via Vectorize)
- [ ] Compliance filter (MNPI flags, jurisdiction, embargo) implemented in post-selection filter stage
- [ ] Session reranker model trained on full-session traces and wired into scoring pipeline
