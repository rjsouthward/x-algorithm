# Productive Surprise Feed Algorithm

This repository contains the core recommendation system powering the news feed of a financial terminal. It combines portfolio-relevant content (issuer filings, analyst coverage, sector news from holdings) with market-wide content (discovered through ML-based retrieval) and ranks everything using a transformer model trained to predict **productive surprise** — content that advances a user's model of their portfolio rather than merely capturing their attention.

> **Note:** The architecture is adapted from the xAI For You feed algorithm. The candidate-sourcing, hydration, filtering, and serving infrastructure are preserved; the scoring objective and training signal are replaced.

## Table of Contents

- [Overview](#overview)
- [Theoretical Foundation](#theoretical-foundation)
- [System Architecture](#system-architecture)
- [Components](#components)
  * [Home Mixer](#home-mixer)
  * [Ledger](#ledger)
  * [Atlas](#atlas)
  * [Candidate Pipeline](#candidate-pipeline)
- [How It Works](#how-it-works)
  * [Pipeline Stages](#pipeline-stages)
  * [Formal Model](#formal-model)
  * [Scoring and Ranking](#scoring-and-ranking)
  * [Session-Aware Reranking](#session-aware-reranking)
  * [Filtering](#filtering)
- [Training Signals](#training-signals)
- [Key Design Decisions](#key-design-decisions)
- [License](#license)

---

## Overview

The feed algorithm retrieves, ranks, and filters news items from two sources:

1. **Holdings-Relevant (Ledger)**: News items linked to the user's current holdings, watchlist, or recently traded instruments
2. **Market-Wide (Atlas Retrieval)**: News items discovered from a global corpus via ML-based semantic retrieval against the user's portfolio state

Both sources are combined and ranked together using **Atlas**, a transformer model that predicts four belief-state outcomes for each item. The final score is a weighted combination of these predicted outcomes, followed by a session-aware reranking pass that handles tangent dynamics.

The system optimizes for **productive surprise**: content that produces calibrated revisions to the user's belief state about their portfolio, where "belief state" is operationalized through observable behavioral proxies (portfolio actions, query shifts, session graph structure).

We have eliminated every single hand-engineered feature and most heuristics from the system. The transformer does all the heavy lifting by ingesting (a) the user's action history, (b) the user's current portfolio state, (c) the user's query/search trajectory, and (d) the current session graph — and learning the latent function that maps content onto productive belief revision.

---

## Theoretical Foundation

Let $\mathcal{M}_t^u$ denote user $u$'s belief state at time $t$, represented as a distribution over expected returns, factor exposures, and risk parameters across their holdings universe. Belief states are not directly observable; they are inferred from behavior.

A content item $c$ delivered at time $t$ is **productively surprising** if it induces a belief revision

$$\Delta_t(c, u) = D_{KL}\left(\mathcal{M}_{t+\delta}^u \;\|\; \mathcal{M}_t^u\right)$$

that is decision-relevant — i.e., correlates with subsequent portfolio actions, query distribution shifts, and structured exploration rather than redundant consumption.

Because $\mathcal{M}_t^u$ is latent, the system learns to predict observable proxies for $\Delta_t$ rather than $\Delta_t$ itself. The transformer is trained to predict four conditional probabilities — defined formally in [§ Formal Model](#formal-model) — which together approximate productive surprise.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                    NEWS FEED REQUEST                                        │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
                                               │
                                               ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                         HOME MIXER                                          │
│                                    (Orchestration Layer)                                    │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────────────────────┐   │
│   │                                   QUERY HYDRATION                                   │   │
│   │  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────────────────────┐   │   │
│   │  │ Action History   │  │ Portfolio State  │  │ Query / Session Trajectory       │   │   │
│   │  │ A_u^{≤t}         │  │ Π_u^t            │  │ Q_u^{≤t}, S_u^t                  │   │   │
│   │  └──────────────────┘  └──────────────────┘  └──────────────────────────────────┘   │   │
│   └─────────────────────────────────────────────────────────────────────────────────────┘   │
│                                              │                                              │
│                                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────────────────────────┐   │
│   │                                  CANDIDATE SOURCES                                  │   │
│   │         ┌─────────────────────────────┐    ┌────────────────────────────────┐       │   │
│   │         │          LEDGER             │    │      ATLAS RETRIEVAL           │       │   │
│   │         │   (Holdings-Relevant)       │    │      (Market-Wide)             │       │   │
│   │         │                             │    │                                │       │   │
│   │         │  News linked to instruments │    │  ML-based similarity retrieval │       │   │
│   │         │  in Π_u^t                   │    │  across global news corpus     │       │   │
│   │         └─────────────────────────────┘    └────────────────────────────────┘       │   │
│   └─────────────────────────────────────────────────────────────────────────────────────┘   │
│                                              │                                              │
│                                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────────────────────────┐   │
│   │                                      HYDRATION                                      │   │
│   │  Fetch: full text, issuer metadata, instrument linkage, publication time, source.   │   │
│   └─────────────────────────────────────────────────────────────────────────────────────┘   │
│                                              │                                              │
│                                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────────────────────────┐   │
│   │                                      FILTERING                                      │   │
│   │  Remove: duplicates, expired items, paywall-restricted, blocked sources, etc.       │   │
│   └─────────────────────────────────────────────────────────────────────────────────────┘   │
│                                              │                                              │
│                                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────────────────────────┐   │
│   │                                       SCORING                                       │   │
│   │  ┌──────────────────────────┐                                                       │   │
│   │  │  Atlas Scorer            │    Transformer predicts:                              │   │
│   │  │  (ML Predictions)        │    P(action), P(revise), P(deep_read), P(redundant)   │   │
│   │  └──────────────────────────┘                                                       │   │
│   │               │                                                                     │   │
│   │               ▼                                                                     │   │
│   │  ┌──────────────────────────┐                                                       │   │
│   │  │  Weighted Scorer         │    Item score = Σ wᵢ · P(outcomeᵢ) − w₄ · P(redundant) │   │
│   │  └──────────────────────────┘                                                       │   │
│   │               │                                                                     │   │
│   │               ▼                                                                     │   │
│   │  ┌──────────────────────────┐                                                       │   │
│   │  │  Session Reranker        │    Adjusts scores using session trajectory S_u^t      │   │
│   │  │  (tangent-aware)         │    to credit items that anchor productive exploration │   │
│   │  └──────────────────────────┘                                                       │   │
│   │               │                                                                     │   │
│   │               ▼                                                                     │   │
│   │  ┌──────────────────────────┐                                                       │   │
│   │  │  Source Diversity        │    Attenuate repeated source/issuer scores            │   │
│   │  │  Scorer                  │                                                       │   │
│   │  └──────────────────────────┘                                                       │   │
│   └─────────────────────────────────────────────────────────────────────────────────────┘   │
│                                              │                                              │
│                                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────────────────────────┐   │
│   │                                      SELECTION                                      │   │
│   │                    Sort by final score, select top K candidates                     │   │
│   └─────────────────────────────────────────────────────────────────────────────────────┘   │
│                                              │                                              │
│                                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────────────────────────┐   │
│   │                              FILTERING (Post-Selection)                             │   │
│   │              Compliance, jurisdiction, embargoed-content checks                     │   │
│   └─────────────────────────────────────────────────────────────────────────────────────┘   │
│                                                                                             │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
                                               │
                                               ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                     RANKED FEED RESPONSE                                    │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Components

### Home Mixer

**Location:** `home-mixer/`

The orchestration layer. Identical in structure to xAI's Home Mixer, with the following stage table:

| Stage | Description |
| --- | --- |
| Query Hydrators | Fetch user context: action history $A_u^{\leq t}$, portfolio state $\Pi_u^t$, query history $Q_u^{\leq t}$, current session graph $S_u^t$ |
| Sources | Retrieve candidates from Ledger and Atlas Retrieval |
| Hydrators | Enrich candidates with full text, issuer linkage, metadata |
| Filters | Remove ineligible candidates |
| Scorers | Atlas prediction → weighted score → session reranking → diversity attenuation |
| Selector | Sort by score and select top K |
| Post-Selection Filters | Compliance, jurisdiction, embargo |
| Side Effects | Cache request, append to session graph |

The server exposes a gRPC endpoint (`ScoredItemsService`) that returns ranked items for a given user.

---

### Ledger

**Location:** `ledger/`

An in-memory news store and realtime ingestion pipeline that tracks recent news items. It:

* Consumes item create/update/expire events from Kafka, including wire services, SEC filings, exchange announcements, and analyst reports
* Maintains per-instrument and per-issuer indexes
* Serves "holdings-relevant" candidates by joining incoming news against the user's $\Pi_u^t$
* Automatically expires items older than the retention horizon (configurable per news class)

Ledger enables sub-millisecond lookups for portfolio-relevant content without hitting an external database.

---

### Atlas

**Location:** `atlas/`

The ML component with two main functions:

**1. Retrieval.** Given user state $(\Pi_u^t, A_u^{\leq t}, Q_u^{\leq t})$, embed the state into a query vector and retrieve top-N semantically related items from the global corpus that are *not* already in Ledger's holdings-relevant set. This is the discovery path.

**2. Scoring.** Given a candidate item $c$ and full user context, predict four conditional probabilities. See [§ Formal Model](#formal-model).

Atlas is a decoder-only transformer with a multi-head output layer. The architecture is identical to the Grok-derived implementation in xAI's Phoenix; only the output heads and training signal differ.

---

### Candidate Pipeline

**Location:** `candidate-pipeline/`

The shared framework that defines the abstract stages (Source, Hydrator, Filter, Scorer, Selector) and wires them into a directed execution graph. Unchanged from the upstream xAI implementation.

---

## How It Works

### Pipeline Stages

A feed request flows through:

1. **Query hydration** — load all four user-state objects from feature stores
2. **Candidate sourcing** — Ledger returns ~200 holdings-relevant items, Atlas Retrieval returns ~1,300 market-wide items
3. **Hydration** — enrich with full text and metadata
4. **Pre-scoring filtering** — drop ineligible items
5. **Atlas scoring** — transformer produces four probability predictions per item
6. **Weighted scoring** — linear combination into a base score
7. **Session reranking** — adjust scores using session trajectory
8. **Diversity attenuation** — down-weight repeated sources
9. **Selection** — top-K by adjusted score
10. **Post-selection filtering** — compliance pass
11. **Side effects** — cache, append to session graph

---

### Formal Model

#### User State

At time $t$, user $u$ is represented by the tuple:

$$\mathbf{U}_u^t = \left( A_u^{\leq t}, \; \Pi_u^t, \; Q_u^{\leq t}, \; S_u^t \right)$$

- $A_u^{\leq t}$: ordered sequence of past content interactions (item ID, dwell, action type, timestamp)
- $\Pi_u^t$: portfolio state — holdings vector, watchlist, recent trades, sector exposures
- $Q_u^{\leq t}$: ordered sequence of search and query tokens
- $S_u^t$: current session graph — DAG of items consumed in the current session, with edges weighted by sequential transition

Each component is tokenized and concatenated into a single input sequence with type-embedding markers, in the spirit of how xAI's Phoenix concatenates engagement history. The total sequence is bounded at $L_{\max}$ tokens with most-recent-first truncation.

#### Candidate Representation

Each candidate item $c$ is tokenized as:

$$\mathbf{C} = (\text{title tokens}, \text{body tokens}, \text{instrument tags}, \text{issuer ID}, \text{publication time}, \text{source class})$$

#### The Four Prediction Heads

Atlas outputs four scalars per (user, candidate) pair:

**1. Portfolio action probability**

$$p_1(c, u, t) = P\left(\exists\, a \in \mathcal{A}_{\text{port}} : a \in A_u^{(t, t+\tau]} \;\middle|\; c \text{ shown at } t\right)$$

where $\mathcal{A}_{\text{port}} = \{\text{trade}, \text{watchlist edit}, \text{alert creation}, \text{position size change}\}$ and $\tau$ is the attribution window (default 24 hours).

**2. Belief revision probability**

$$p_2(c, u, t) = P\left(D_{TV}\!\left(Q_u^{(t, t+\tau]}, Q_u^{(t-\tau, t]}\right) > \theta \;\middle|\; c\right)$$

where $D_{TV}$ is total variation distance over the query token distribution and $\theta$ is a learned threshold. This operationalizes belief revision as a measurable shift in the user's query distribution.

**3. Deep read probability**

$$p_3(c, u, t) = P\left(\text{depth}(S_u^{t+\tau} \mid c \in S_u) \geq d_{\min} \;\wedge\; \text{returns\_to\_anchor}(S_u^{t+\tau}, c) \;\middle|\; c\right)$$

This head fires for items that anchor a deep, exploration-then-return session subgraph — the structural signature of a productive tangent rather than aimless drift.

**4. Redundancy probability**

$$p_4(c, u, t) = P\left(\text{sim}(c, A_u^{\leq t}) > \rho \;\wedge\; \neg \text{act}(c) \;\middle|\; c\right)$$

where $\text{sim}$ is the transformer's learned similarity between $c$ and the user's recent consumed content, and $\text{act}$ is any action on $c$. This is a penalty head: high $p_4$ means the item is informationally redundant given what $u$ has already consumed.

#### Base Score

The weighted scorer produces:

$$\text{Score}_{\text{base}}(c, u, t) = w_1 p_1 + w_2 p_2 + w_3 p_3 - w_4 p_4$$

Weights $w_1, \dots, w_4$ are tuned via offline replay and online A/B testing. Initial heuristic priors: $w_1 = 1.0$, $w_2 = 0.7$, $w_3 = 0.5$, $w_4 = 0.4$.

---

### Scoring and Ranking

The transformer's forward pass produces the four head outputs in a single inference call per candidate. The weighted scorer applies the linear combination. No per-feature engineering is performed — all signal comes from learned attention over the user state and candidate representation.

Candidate isolation is preserved: each $(u, c)$ score is independent of other candidates, enabling aggressive caching and parallel scoring across a candidate batch.

---

### Session-Aware Reranking

After base scoring, the candidate set $\mathcal{C}_t = \{c_1, \dots, c_K\}$ passes through a second transformer that takes as input the current session graph $S_u^t$, the candidate set, and their base scores, and outputs adjustments:

$$\text{Score}_{\text{final}}(c_i, u, t) = \text{Score}_{\text{base}}(c_i, u, t) + \Delta_{\text{sess}}(c_i, S_u^t, \mathcal{C}_t)$$

The session reranker is a small encoder over the session graph that learns to up-weight items likely to *close a loop* — i.e., items that semantically connect a recent tangent back to a portfolio-relevant decision context. Its training signal is historical sessions in which an early-in-session item preceded a productive late-in-session action; the reranker learns the structural patterns that anchor such sessions.

This is the architectural mechanism that handles the "tangent that eventually produces productive surprise" case: items that look weak in isolation but anchor productive exploration get credited at the session level.

---

### Filtering

Two filter stages:

- **Pre-scoring**: duplicate detection, expiry, paywall status, blocked sources, instrument scope.
- **Post-selection**: compliance (e.g., MNPI flags), jurisdictional restrictions, embargo windows.

Filtering is hand-coded — this is the one place where heuristics are appropriate, since the constraints are regulatory rather than preference-based.

---

## Training Signals

Atlas is trained on logged interactions with the following target labels:

| Head | Training Label | Window |
|------|---------------|--------|
| $p_1$ (action) | Did $u$ execute any $a \in \mathcal{A}_{\text{port}}$ within $\tau$ of viewing $c$? | 24h |
| $p_2$ (revise) | Did $u$'s query token distribution shift by more than $\theta$? | 24h |
| $p_3$ (deep_read) | Did $S_u$ following $c$ reach depth $d_{\min}$ and return to anchor? | session |
| $p_4$ (redundant) | Did $u$ skip or dismiss $c$ given high similarity to recent $A_u$? | immediate |

Labels are computed offline from session logs and fed into the standard cross-entropy training loop. No per-user model is maintained; personalization emerges entirely from the input sequence, as in xAI's Phoenix.

The session reranker is trained separately on full-session traces, with the objective of predicting which items in a session anchor sessions that end in a logged portfolio action.

**Note on outcome signals:** The current model trains entirely on behavioral proxies. Realized return signals are intentionally excluded from this iteration — see § Key Design Decisions.

---

## Key Design Decisions

**Why these four heads rather than engagement?** A pure engagement model (like, repost, click) optimizes for attention capture, which in financial content reliably promotes outrage, panic, and clickbait — all maximally surprising but rarely productively so. The four heads above are specifically designed so that no single head can be gamed without one of the others detecting it: high $p_1$ without $p_2$ suggests reactive trading, high $p_2$ without $p_1$ suggests speculation without commitment, $p_3$ requires structured exploration that cannot be faked by dwell time alone, and $p_4$ vetoes informationally stale content regardless of its surface salience.

**Why session-aware reranking instead of session-aware scoring?** Keeping per-item scoring isolated preserves caching and parallelism. Session adjustments are applied only over the top-K set, where the combinatorics are tractable.

**Why no returns in the loop?** Return attribution introduces multi-week latency and severe noise from market conditions independent of any single news item. This iteration commits to behavioral proxies; a later version may introduce a slow recalibration loop in which realized risk-adjusted returns audit the weights $w_1, \dots, w_4$ over long horizons. That is intentionally out of scope here.

**Why a transformer for both retrieval and scoring?** Same reason xAI gives: the transformer learns relevance from sequence structure better than any hand-engineered feature pipeline, and unifying both stages on one model architecture simplifies training and serving infrastructure.

**Why include $Q_u$ (query history) at all?** Query history is the closest observable proxy to the user's evolving belief state. Pure action history captures what the user did; query history captures what the user is *wondering about*. The difference is decisive for distinguishing genuine belief revision from confirmation-seeking.

---

## License

Apache-2.0
