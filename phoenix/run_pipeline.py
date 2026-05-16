# Copyright 2026 X.AI Corp.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end retrieval + ranking pipeline for the productive-surprise feed.

Loads exported Atlas checkpoints, a pre-computed financial news corpus, and a user
state snapshot, then runs:
  1. Retrieval: encode user history → dot product with corpus → top-K market-wide items
  2. Ranking: score top-K candidates with the four Atlas heads (action, revise,
     deep_read, redundant) and compute base score = w1·p1 + w2·p2 + w3·p3 − w4·p4

Usage:
    python run_pipeline.py \\
        --artifacts_dir ./artifacts \\
        --sequence_file ./artifacts/example_sequence.json \\
        --corpus_file ./artifacts/financial_corpus.npz \\
        --top_k_retrieval 1300 \\
        --top_k_display 30

Artifacts directory structure:
    artifacts/
        retrieval/
            model_params.npz
            embedding_tables.npz
            config.json
        ranker/
            model_params.npz
            embedding_tables.npz
            config.json
        financial_corpus.npz        (pre-computed item representations from Atlas indexer)
        example_sequence.json       (user state snapshot: history + portfolio + query)

example_sequence.json schema:
    {
        "user_id": 12345,
        "history": [
            {
                "item_id": <int>,           # news item ID
                "source_id": <int>,         # publisher / issuer ID
                "actions": {"0": 1.0, ...}, # 4-head feedback: 0=action,1=revise,2=deep_read,3=redundant
                "ts": <unix_seconds>
            }
        ],
        "portfolio": {
            "instrument_ids": [<int>, ...],    # up to 50 instruments
            "weights": [<float>, ...],          # normalized position weights
            "sector_exposures": [<float>, ...]  # 11 GICS sector exposure fractions
        },
        "query_tokens": [<int>, ...],           # recent search token IDs (BPE)
        "session": [
            {
                "item_id": <int>,
                "source_id": <int>,
                "depth": <int>
            }
        ]
    }

financial_corpus.npz keys:
    item_ids              [N] integer item IDs
    author_ids            [N] source/issuer integer IDs
    candidate_representations [N, D] L2-normalized Atlas retrieval embeddings
    instruments           [N] primary instrument ticker string (optional)
    topics                [N] content topic tag (optional)
    publication_ts        [N] unix timestamp (optional)
"""

import argparse
import json
import logging
import os

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from grok import TransformerConfig
from recsys_model import (
    HashConfig,
    AtlasModelConfig,
    AtlasBatch,
    RecsysEmbeddings,
    RecsysBatch,
)
from recsys_retrieval_model import AtlasRetrievalModelConfig
from runners import load_embedding_table, load_model_params

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logging.getLogger("jax").setLevel(logging.WARNING)
log = logging.getLogger(__name__)

# Indices into the 4-head output vector (matches training label order)
IDX_ACTION    = 0   # p_action   — portfolio action probability
IDX_REVISE    = 1   # p_revise   — belief revision probability
IDX_DEEP_READ = 2   # p_deep_read — deep structured exploration probability
IDX_REDUNDANT = 3   # p_redundant — redundancy penalty

# Default scoring weights (see README §Formal Model)
W_ACTION    = 1.0
W_REVISE    = 0.7
W_DEEP_READ = 0.5
W_REDUNDANT = 0.4


def _hash_ids(ids, scales, biases, modulus, num_buckets):
    """Hash IDs using the same linear congruential hash as training."""
    ids = np.asarray(ids, dtype=np.int64).ravel()
    scales = np.array(scales, dtype=np.int64)
    biases = np.array(biases, dtype=np.int64)
    n, m = len(ids), len(scales)
    out = np.empty((n, m), dtype=np.int32)
    for i in range(n):
        for j in range(m):
            raw = (ids[i] * scales[j] + biases[j]) % np.int64(modulus)
            out[i, j] = 0 if ids[i] == 0 else int((int(raw) % (num_buckets - 1)) + 1)
    return out


def build_hash_functions(config):
    """Build hash functions from published config."""
    hp = config["hash_params"]
    pad = 65
    uv = config["user_vocab_size"]
    iv = config["item_vocab_size"]
    av = config["author_vocab_size"]

    def hash_user(user_ids):
        h = _hash_ids(user_ids, hp["user_hash_scales"], hp["user_biases"], hp["user_modulus"], uv)
        return np.where(h == 0, 0, h + pad)

    def hash_item(item_ids):
        h = _hash_ids(item_ids, hp["item_hash_scales"], hp["item_biases"], hp["item_modulus"], iv)
        return np.where(h == 0, 0, h + pad + uv)

    def hash_source(source_ids):
        h = _hash_ids(
            source_ids, hp["author_hash_scales"], hp["author_biases"], hp["author_modulus"], av
        )
        return np.where(h == 0, 0, h + pad + uv + iv)

    return hash_user, hash_item, hash_source


def build_unified_emb_table(emb_dict, config):
    """Reconstruct monolithic embedding table from split tables."""
    emb_size = config["emb_size"]
    uv = config["user_vocab_size"]
    iv = config["item_vocab_size"]
    av = config["author_vocab_size"]
    pad = 65
    table = np.zeros((pad + uv + iv + av, emb_size), dtype=np.float32)
    table[pad : pad + uv] = emb_dict["user_embeddings"]
    table[pad + uv : pad + uv + iv] = emb_dict["item_embeddings"]
    table[pad + uv + iv : pad + uv + iv + av] = emb_dict["author_embeddings"]
    return table


def build_model_config(config, config_class):
    """Build a model config from the published JSON config."""
    kwargs = dict(
        emb_size=config["emb_size"],
        history_seq_len=config["history_seq_len"],
        candidate_seq_len=config["candidate_seq_len"],
        hash_config=HashConfig(
            num_user_hashes=config["num_user_hashes"],
            num_item_hashes=config["num_item_hashes"],
            num_author_hashes=config["num_author_hashes"],
        ),
        product_surface_vocab_size=config.get("product_surface_vocab_size", 16),
        model=TransformerConfig(
            emb_size=config["emb_size"],
            key_size=config["key_size"],
            num_q_heads=config["num_heads"],
            num_kv_heads=config["num_heads"],
            num_layers=config["num_layers"],
            widening_factor=2.0,
            attn_output_multiplier=0.125,
        ),
    )
    if config_class == AtlasModelConfig:
        kwargs["post_age_granularity_mins"] = config.get("post_age_granularity_mins", 60)
    elif config_class == AtlasRetrievalModelConfig:
        kwargs["enable_linear_proj"] = True

    mc = config_class(**kwargs)
    mc.initialize()
    return mc


def _load_portfolio(seq, portfolio_config_max=50, num_sectors=11):
    """Extract portfolio state arrays from the sequence JSON."""
    port = seq.get("portfolio", {})
    instrument_ids = np.zeros(portfolio_config_max, dtype=np.int64)
    weights = np.zeros(portfolio_config_max, dtype=np.float32)
    sector_exposures = np.zeros(num_sectors, dtype=np.float32)

    raw_ids = port.get("instrument_ids", [])[:portfolio_config_max]
    raw_wts = port.get("weights", [])[:portfolio_config_max]
    raw_sec = port.get("sector_exposures", [])[:num_sectors]

    instrument_ids[: len(raw_ids)] = raw_ids
    weights[: len(raw_wts)] = raw_wts
    sector_exposures[: len(raw_sec)] = raw_sec

    return instrument_ids, weights, sector_exposures


def main():
    parser = argparse.ArgumentParser(
        description="Atlas retrieval + ranking pipeline for productive-surprise feed"
    )
    parser.add_argument("--artifacts_dir", default="./artifacts")
    parser.add_argument(
        "--sequence_file",
        default=None,
        help="Path to user state JSON. Default: artifacts_dir/example_sequence.json",
    )
    parser.add_argument(
        "--corpus_file",
        default=None,
        help="Path to financial corpus NPZ. Default: artifacts_dir/financial_corpus.npz",
    )
    parser.add_argument("--top_k_retrieval", type=int, default=1300,
                        help="Market-wide candidates to retrieve (spec: ~1300)")
    parser.add_argument("--top_k_display", type=int, default=30)
    parser.add_argument("--w_action",    type=float, default=W_ACTION)
    parser.add_argument("--w_revise",    type=float, default=W_REVISE)
    parser.add_argument("--w_deep_read", type=float, default=W_DEEP_READ)
    parser.add_argument("--w_redundant", type=float, default=W_REDUNDANT)
    args = parser.parse_args()

    artifacts = args.artifacts_dir
    seq_file = args.sequence_file or os.path.join(artifacts, "example_sequence.json")
    corpus_file = args.corpus_file or os.path.join(artifacts, "financial_corpus.npz")

    with open(os.path.join(artifacts, "retrieval", "config.json")) as f:
        ret_cfg = json.load(f)
    with open(os.path.join(artifacts, "ranker", "config.json")) as f:
        rank_cfg = json.load(f)

    num_actions = ret_cfg.get("num_actions", 4)  # 4 productive-surprise heads
    hist_len = ret_cfg["history_seq_len"]
    cand_len = ret_cfg["candidate_seq_len"]
    emb_size = ret_cfg["emb_size"]

    log.info("Loading retrieval model...")
    ret_params = load_model_params(os.path.join(artifacts, "retrieval", "model_params.npz"))
    ret_emb = build_unified_emb_table(
        load_embedding_table(os.path.join(artifacts, "retrieval", "embedding_tables.npz")),
        ret_cfg,
    )

    log.info("Loading ranker model...")
    rank_params = load_model_params(os.path.join(artifacts, "ranker", "model_params.npz"))
    rank_emb = build_unified_emb_table(
        load_embedding_table(os.path.join(artifacts, "ranker", "embedding_tables.npz")),
        rank_cfg,
    )

    log.info("Loading financial news corpus from %s...", corpus_file)
    corpus = np.load(corpus_file, allow_pickle=True)
    corpus_item_ids   = corpus["item_ids"]
    corpus_repr       = corpus["candidate_representations"]
    corpus_source_ids = corpus["author_ids"]
    corpus_instruments = corpus.get("instruments", np.array([""] * len(corpus_item_ids)))
    corpus_topics      = corpus.get("topics",      np.array([""] * len(corpus_item_ids)))
    log.info("  %d items, repr shape %s", len(corpus_item_ids), corpus_repr.shape)

    log.info("Loading user state from %s", seq_file)
    with open(seq_file) as f:
        seq = json.load(f)

    user_id = seq["user_id"]
    history = seq["history"]
    log.info("  User %d, %d history items", user_id, len(history))

    # --- Build hash functions ---
    hash_user, hash_item, hash_source = build_hash_functions(ret_cfg)
    rank_hash_user, rank_hash_item, rank_hash_source = build_hash_functions(rank_cfg)

    # --- Encode history ---
    history_item_ids   = np.zeros(hist_len, dtype=np.uint64)
    history_source_ids = np.zeros(hist_len, dtype=np.uint64)
    history_actions    = np.zeros((hist_len, num_actions), dtype=np.float32)

    for i, item in enumerate(history[:hist_len]):
        history_item_ids[i]   = item["item_id"]
        history_source_ids[i] = item.get("source_id", 0)
        for act_idx_str, act_val in item.get("actions", {}).items():
            idx = int(act_idx_str)
            if idx < num_actions:
                history_actions[i, idx] = float(act_val)

    user_hashes     = hash_user(np.array([user_id], dtype=np.uint64))
    hist_item_h     = hash_item(history_item_ids).reshape(1, hist_len, -1)
    hist_source_h   = hash_source(history_source_ids).reshape(1, hist_len, -1)

    # --- Portfolio state ---
    portfolio_instrument_ids, portfolio_weights, portfolio_sector_exposures = _load_portfolio(seq)

    # --- Query tokens ---
    query_cfg_len = ret_cfg.get("query_seq_len", 32)
    raw_query_tokens = seq.get("query_tokens", [])[:query_cfg_len]
    query_tokens = np.zeros(query_cfg_len, dtype=np.int32)
    query_tokens[: len(raw_query_tokens)] = raw_query_tokens

    # --- Session graph ---
    session_cfg_len = ret_cfg.get("session_seq_len", 32)
    raw_session = seq.get("session", [])[:session_cfg_len]
    session_item_ids  = np.zeros(session_cfg_len, dtype=np.uint64)
    session_src_ids   = np.zeros(session_cfg_len, dtype=np.uint64)
    session_depths    = np.zeros(session_cfg_len, dtype=np.int32)
    for i, node in enumerate(raw_session):
        session_item_ids[i]  = node.get("item_id", 0)
        session_src_ids[i]   = node.get("source_id", 0)
        session_depths[i]    = min(node.get("depth", 0), 31)
    session_item_h   = hash_item(session_item_ids).reshape(1, session_cfg_len, -1)

    # ---------------------------------------------------------------
    # Step 1: Retrieval — user representation → top-K market-wide items
    # ---------------------------------------------------------------
    log.info("Running retrieval...")
    ret_model_config = build_model_config(ret_cfg, AtlasRetrievalModelConfig)

    N_neg = 64

    def ret_forward(batch, embeddings, gn_post, gn_auth):
        model = ret_model_config.make()
        user_repr, _ = model.build_user_representation(batch, embeddings)
        combined_post = jnp.concatenate([embeddings.candidate_post_embeddings, gn_post], axis=1)
        combined_auth = jnp.concatenate([embeddings.candidate_author_embeddings, gn_auth], axis=1)
        combined_emb = RecsysEmbeddings(
            user_embeddings=embeddings.user_embeddings,
            history_post_embeddings=embeddings.history_post_embeddings,
            candidate_post_embeddings=combined_post,
            history_author_embeddings=embeddings.history_author_embeddings,
            candidate_author_embeddings=combined_auth,
        )
        gn_ph = jnp.ones((1, N_neg, 2), dtype=jnp.int32)
        gn_ah = jnp.ones((1, N_neg, 2), dtype=jnp.int32)
        comb_ph = jnp.concatenate([batch.candidate_post_hashes, gn_ph], axis=1)
        comb_ah = jnp.concatenate([batch.candidate_author_hashes, gn_ah], axis=1)
        comb_ps = jnp.concatenate(
            [batch.candidate_product_surface, jnp.zeros((1, N_neg), dtype=jnp.int32)], axis=1
        )
        comb_batch = batch._replace(
            candidate_post_hashes=comb_ph,
            candidate_author_hashes=comb_ah,
            candidate_product_surface=comb_ps,
        )
        model.build_candidate_representation(comb_batch, combined_emb)
        _ = hk.get_parameter("log_temperature", [], init=hk.initializers.Constant(0.0))
        return user_repr

    ret_fn = hk.without_apply_rng(hk.transform(ret_forward))

    C = cand_len
    ret_batch = RecsysBatch(
        user_hashes=jnp.asarray(user_hashes),
        history_post_hashes=jnp.asarray(hist_item_h),
        history_author_hashes=jnp.asarray(hist_source_h),
        history_actions=jnp.asarray(history_actions.reshape(1, hist_len, num_actions)),
        history_product_surface=jnp.zeros((1, hist_len), dtype=jnp.int32),
        candidate_post_hashes=jnp.zeros((1, C, 2), dtype=jnp.int32),
        candidate_author_hashes=jnp.zeros((1, C, 2), dtype=jnp.int32),
        candidate_product_surface=jnp.zeros((1, C), dtype=jnp.int32),
    )
    ret_emb_batch = RecsysEmbeddings(
        user_embeddings=jnp.asarray(ret_emb[user_hashes]),
        history_post_embeddings=jnp.asarray(ret_emb[hist_item_h]),
        candidate_post_embeddings=jnp.zeros((1, C, 2, emb_size)),
        history_author_embeddings=jnp.asarray(ret_emb[hist_source_h]),
        candidate_author_embeddings=jnp.zeros((1, C, 2, emb_size)),
    )
    dummy_gn = jnp.zeros((1, N_neg, 2, emb_size))
    user_repr = ret_fn.apply(ret_params, ret_batch, ret_emb_batch, dummy_gn, dummy_gn)
    log.info("  User repr norm=%.4f", float(jnp.linalg.norm(user_repr)))

    TOP_K = min(args.top_k_retrieval, len(corpus_item_ids))
    scores = corpus_repr @ np.asarray(user_repr[0])
    top_idx = np.argpartition(scores, -TOP_K)[-TOP_K:]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    ret_item_ids   = corpus_item_ids[top_idx]
    ret_source_ids = corpus_source_ids[top_idx]
    ret_scores     = scores[top_idx]
    ret_instruments = [str(corpus_instruments[i]) for i in top_idx]
    ret_topics      = [str(corpus_topics[i]) for i in top_idx]
    log.info("  Retrieved %d (score range: %.4f - %.4f)", TOP_K, ret_scores[-1], ret_scores[0])

    # ---------------------------------------------------------------
    # Step 2: Ranking — Atlas 4-head scoring
    # ---------------------------------------------------------------
    log.info("Ranking %d candidates with Atlas 4-head model...", TOP_K)
    rank_model_config = build_model_config(rank_cfg, AtlasModelConfig)

    rank_hist_len   = rank_cfg["history_seq_len"]
    rank_user_h     = rank_hash_user(np.array([user_id], dtype=np.uint64))
    rank_hist_item_h   = rank_hash_item(history_item_ids).reshape(1, rank_hist_len, -1)
    rank_hist_source_h = rank_hash_source(history_source_ids).reshape(1, rank_hist_len, -1)

    # Portfolio arrays (shared across batches)
    port_ids_j  = jnp.asarray(portfolio_instrument_ids.reshape(1, -1))
    port_wts_j  = jnp.asarray(portfolio_weights.reshape(1, -1))
    port_sec_j  = jnp.asarray(portfolio_sector_exposures.reshape(1, -1))
    query_tok_j = jnp.asarray(query_tokens.reshape(1, -1))
    sess_item_j = jnp.asarray(session_item_h)
    sess_dep_j  = jnp.asarray(session_depths.reshape(1, -1))

    def rank_forward(b, e):
        return rank_model_config.make()(b, e)

    rank_fn = hk.without_apply_rng(hk.transform(rank_forward))

    all_probs = []
    for i in range(0, TOP_K, cand_len):
        j = min(i + cand_len, TOP_K)
        cs = j - i
        cih = rank_hash_item(ret_item_ids[i:j]).reshape(1, cs, -1)
        csh = rank_hash_source(ret_source_ids[i:j]).reshape(1, cs, -1)
        if cs < cand_len:
            cih = np.pad(cih, ((0, 0), (0, cand_len - cs), (0, 0)))
            csh = np.pad(csh, ((0, 0), (0, cand_len - cs), (0, 0)))

        rb = AtlasBatch(
            user_hashes=jnp.asarray(rank_user_h),
            history_item_hashes=jnp.asarray(rank_hist_item_h),
            history_source_hashes=jnp.asarray(rank_hist_source_h),
            history_actions=jnp.asarray(history_actions.reshape(1, rank_hist_len, num_actions)),
            history_product_surface=jnp.zeros((1, rank_hist_len), dtype=jnp.int32),
            candidate_item_hashes=jnp.asarray(cih),
            candidate_source_hashes=jnp.asarray(csh),
            candidate_product_surface=jnp.zeros((1, cand_len), dtype=jnp.int32),
            portfolio_instrument_ids=port_ids_j,
            portfolio_weights=port_wts_j,
            portfolio_sector_exposures=port_sec_j,
            query_tokens=query_tok_j,
            session_item_hashes=sess_item_j,
            session_depths=sess_dep_j,
        )
        re = RecsysEmbeddings(
            user_embeddings=jnp.asarray(rank_emb[rank_user_h]),
            history_post_embeddings=jnp.asarray(rank_emb[rank_hist_item_h]),
            candidate_post_embeddings=jnp.asarray(rank_emb[cih]),
            history_author_embeddings=jnp.asarray(rank_emb[rank_hist_source_h]),
            candidate_author_embeddings=jnp.asarray(rank_emb[csh]),
        )
        out = rank_fn.apply(rank_params, rb, re)

        # Stack [B, C, 4] from individual head probabilities
        probs = np.stack(
            [
                np.asarray(out.p_action[0, :cs]),
                np.asarray(out.p_revise[0, :cs]),
                np.asarray(out.p_deep_read[0, :cs]),
                np.asarray(out.p_redundant[0, :cs]),
            ],
            axis=-1,
        )
        all_probs.append(probs)

    all_probs = np.concatenate(all_probs, axis=0)  # [TOP_K, 4]

    # Base score: w1·p_action + w2·p_revise + w3·p_deep_read − w4·p_redundant
    weighted = (
        all_probs[:, IDX_ACTION]    * args.w_action
        + all_probs[:, IDX_REVISE]    * args.w_revise
        + all_probs[:, IDX_DEEP_READ] * args.w_deep_read
        - all_probs[:, IDX_REDUNDANT] * args.w_redundant
    )
    ranked = np.argsort(-weighted)

    DISPLAY = min(args.top_k_display, TOP_K)
    print("\n" + "=" * 130)
    print(f"PRODUCTIVE SURPRISE FEED — User {user_id}")
    print(f"History: {len(history)} items | Corpus: {len(corpus_item_ids)} items")
    print(f"Retrieved top {TOP_K} market-wide → Ranked by Atlas 4-head model")
    print(f"Weights: w_action={args.w_action}, w_revise={args.w_revise}, "
          f"w_deep_read={args.w_deep_read}, w_redundant={args.w_redundant}")
    print("=" * 130)
    print(
        f"{'Rank':<5} {'Score':<8} {'Ret':<7} {'p_act':<7} {'p_rev':<7} "
        f"{'p_dr':<7} {'p_red':<7} {'Instrument':<14} {'Topic':<28} ItemID"
    )
    print("-" * 130)

    for rank, idx in enumerate(ranked[:DISPLAY]):
        iid = int(ret_item_ids[idx])
        print(
            f"{rank+1:<5} {float(weighted[idx]):<8.4f} {float(ret_scores[idx]):<7.4f} "
            f"{float(all_probs[idx, IDX_ACTION]):<7.4f} "
            f"{float(all_probs[idx, IDX_REVISE]):<7.4f} "
            f"{float(all_probs[idx, IDX_DEEP_READ]):<7.4f} "
            f"{float(all_probs[idx, IDX_REDUNDANT]):<7.4f} "
            f"{ret_instruments[idx][:12]:<14} "
            f"{ret_topics[idx][:26]:<28} "
            f"{iid}"
        )

    print(
        f"\nBase score range: "
        f"[{float(weighted[ranked[-1]]):.4f}, {float(weighted[ranked[0]]):.4f}]"
    )
    print("=" * 130)


if __name__ == "__main__":
    main()
