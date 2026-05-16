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

import logging
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional, Tuple

import haiku as hk
import jax
import jax.numpy as jnp

from grok import (
    TransformerConfig,
    Transformer,
    layer_norm,
    right_anchored_rope_positions,
)

logger = logging.getLogger(__name__)


NEWS_ITEM_AGE_MAX_MINUTES = 4800
POST_AGE_MAX_MINUTES = NEWS_ITEM_AGE_MAX_MINUTES  # backward-compat alias


def compute_post_age_bucket(
    impr_ts_sec: jax.Array,
    post_creation_ts_sec: jax.Array,
    granularity_mins: int = 60,
) -> jax.Array:
    """Compute item age buckets from impression and creation timestamps."""
    num_normal_buckets = NEWS_ITEM_AGE_MAX_MINUTES // granularity_mins
    overflow_bucket = num_normal_buckets + 1

    post_age_minutes = (impr_ts_sec - post_creation_ts_sec) // 60

    bucket = (post_age_minutes // granularity_mins) + 1
    bucket = jnp.clip(bucket, 0, overflow_bucket)

    bucket = jnp.where(
        (post_age_minutes < 0) | (impr_ts_sec == 0) | (post_creation_ts_sec == 0),
        0,
        bucket,
    )
    return bucket.astype(jnp.int32)


@dataclass
class NormConfig:
    """Configuration for continuous value normalization."""

    norm_scale: float = 30.0
    use_log: bool = False


@dataclass
class ContinuousActionConfig:
    """Configuration for a single continuous action loss (e.g., dwell time)."""

    loss_weight: float = 0.0
    loss_type: str = "mae"
    tweedie_power: float = 1.5
    norm_config: NormConfig = None  # type: ignore

    def __post_init__(self):
        if self.norm_config is None:
            self.norm_config = NormConfig()


def normalize_continuous_value(
    values: jnp.ndarray,
    config: NormConfig,
) -> jnp.ndarray:
    """Normalize continuous values to 0-1 range."""
    values_clamped = jnp.clip(values, 0.0, config.norm_scale)

    if config.use_log:
        return jnp.log1p(values_clamped) / jnp.log1p(config.norm_scale)
    else:
        return values_clamped / config.norm_scale


@dataclass
class HashConfig:
    """Configuration for hash-based embeddings."""

    num_user_hashes: int = 2
    num_item_hashes: int = 2
    num_author_hashes: int = 2
    num_ip_hashes: int = 0


@dataclass
class PortfolioConfig:
    """Configuration for portfolio state encoding (Π_u^t)."""

    max_instruments: int = 50
    num_sectors: int = 11  # GICS: Energy, Materials, Industrials, Consumer Disc/Staples, Health, Financials, IT, Comm Svcs, Utilities, RE
    instrument_vocab_size: int = 100000
    num_instrument_hashes: int = 2


@dataclass
class QueryConfig:
    """Configuration for query trajectory encoding (Q_u^{≤t})."""

    max_query_len: int = 32
    query_vocab_size: int = 65536  # BPE token vocab over financial terms


@dataclass
class SessionConfig:
    """Configuration for session graph encoding (S_u^t)."""

    max_session_items: int = 32
    max_depth: int = 32


@dataclass
class RecsysEmbeddings:
    """Container for pre-looked-up embeddings from the embedding tables."""

    user_embeddings: jax.typing.ArrayLike
    history_post_embeddings: jax.typing.ArrayLike
    candidate_post_embeddings: jax.typing.ArrayLike
    history_author_embeddings: jax.typing.ArrayLike
    candidate_author_embeddings: jax.typing.ArrayLike
    user_ip_embeddings: Optional[jax.typing.ArrayLike] = None
    # Portfolio instrument embeddings (looked up from the same hash table)
    portfolio_instrument_embeddings: Optional[jax.typing.ArrayLike] = None
    # Session item embeddings [B, E, num_item_hashes, D]
    session_item_embeddings: Optional[jax.typing.ArrayLike] = None


class AtlasModelOutput(NamedTuple):
    """Output of the Atlas model: four productive-surprise head probabilities.

    Each head predicts a conditional probability for a (user, candidate) pair.
    """

    p_action: jax.Array     # P(portfolio action in τ | item shown)  [B, C]
    p_revise: jax.Array     # P(query distribution shift > θ | item) [B, C]
    p_deep_read: jax.Array  # P(deep exploration anchored by item)   [B, C]
    p_redundant: jax.Array  # P(item redundant given consumed history)[B, C]

    def weighted_score(
        self,
        w_action: float = 1.0,
        w_revise: float = 0.7,
        w_deep_read: float = 0.5,
        w_redundant: float = 0.4,
    ) -> jax.Array:
        """Base score = w1·p_action + w2·p_revise + w3·p_deep_read − w4·p_redundant."""
        return (
            w_action * self.p_action
            + w_revise * self.p_revise
            + w_deep_read * self.p_deep_read
            - w_redundant * self.p_redundant
        )


# Backward-compat alias for code that references the legacy engagement output.
class RecsysModelOutput(NamedTuple):
    logits: jax.Array
    continuous_preds: Optional[jax.Array] = None


class AtlasBatch(NamedTuple):
    """Input batch for the Atlas productive-surprise model.

    Encodes the full user state U_u^t = (A_u^{≤t}, Π_u^t, Q_u^{≤t}, S_u^t).
    """

    # --- User identity ---
    user_hashes: jax.typing.ArrayLike                    # [B, num_user_hashes]

    # --- Action history A_u^{≤t} ---
    history_item_hashes: jax.typing.ArrayLike            # [B, S, num_item_hashes]
    history_source_hashes: jax.typing.ArrayLike          # [B, S, num_author_hashes]
    history_actions: jax.typing.ArrayLike                # [B, S, 4] feedback on 4 heads
    history_product_surface: jax.typing.ArrayLike        # [B, S]

    # --- Candidate items C ---
    candidate_item_hashes: jax.typing.ArrayLike          # [B, C, num_item_hashes]
    candidate_source_hashes: jax.typing.ArrayLike        # [B, C, num_author_hashes]
    candidate_product_surface: jax.typing.ArrayLike      # [B, C]

    # --- Portfolio state Π_u^t ---
    portfolio_instrument_ids: jax.typing.ArrayLike       # [B, P] instrument integer IDs
    portfolio_weights: jax.typing.ArrayLike              # [B, P] normalized position weights (sum ≤ 1)
    portfolio_sector_exposures: jax.typing.ArrayLike     # [B, num_sectors] factor exposure vector

    # --- Query trajectory Q_u^{≤t} ---
    query_tokens: jax.typing.ArrayLike                   # [B, Q] recent search token sequence

    # --- Session graph S_u^t ---
    session_item_hashes: jax.typing.ArrayLike            # [B, E, num_item_hashes] nodes consumed this session
    session_depths: jax.typing.ArrayLike                 # [B, E] topological depth of each node

    # --- Optional timestamps and misc ---
    history_continuous_actions: Optional[jax.typing.ArrayLike] = None
    candidate_impr_ts: Optional[jax.typing.ArrayLike] = None
    candidate_item_creation_ts: Optional[jax.typing.ArrayLike] = None
    user_ip_hashes: Optional[jax.typing.ArrayLike] = None


# Backward-compat alias: retrieval model still uses the legacy field names.
class RecsysBatch(NamedTuple):
    user_hashes: jax.typing.ArrayLike
    history_post_hashes: jax.typing.ArrayLike
    history_author_hashes: jax.typing.ArrayLike
    history_actions: jax.typing.ArrayLike
    history_product_surface: jax.typing.ArrayLike
    candidate_post_hashes: jax.typing.ArrayLike
    candidate_author_hashes: jax.typing.ArrayLike
    candidate_product_surface: jax.typing.ArrayLike
    history_continuous_actions: Optional[jax.typing.ArrayLike] = None
    candidate_impr_ts: Optional[jax.typing.ArrayLike] = None
    candidate_post_creation_ts: Optional[jax.typing.ArrayLike] = None
    user_ip_hashes: Optional[jax.typing.ArrayLike] = None


def block_user_reduce(
    user_hashes: jnp.ndarray,
    user_embeddings: jnp.ndarray,
    num_user_hashes: int,
    emb_size: int,
    embed_init_scale: float = 1.0,
    *,
    user_ip_embeddings: Optional[jnp.ndarray] = None,
    num_ip_hashes: int = 0,
) -> Tuple[jax.Array, jax.Array]:
    """Combine multiple user hash embeddings into a single user representation.

    Returns:
        user_embedding: [B, 1, D]
        user_padding_mask: [B, 1]
    """
    B = user_embeddings.shape[0]
    D = emb_size

    user_embedding = user_embeddings.reshape((B, 1, num_user_hashes * D))

    embed_init = hk.initializers.VarianceScaling(embed_init_scale, mode="fan_out")
    proj_mat_1 = hk.get_parameter(
        "proj_mat_1",
        [num_user_hashes * D, D],
        dtype=jnp.float32,
        init=lambda shape, dtype: embed_init(list(reversed(shape)), dtype).T,
    )

    user_embedding = jnp.dot(user_embedding.astype(proj_mat_1.dtype), proj_mat_1).astype(
        user_embeddings.dtype
    )

    if user_ip_embeddings is not None and num_ip_hashes > 0:
        ip_emb = user_ip_embeddings.reshape((B, num_ip_hashes, D))
        ip_emb = jnp.sum(ip_emb, axis=1, keepdims=True)
        user_embedding = user_embedding + ip_emb

    # hash 0 is reserved for padding
    user_padding_mask = (user_hashes[:, 0] != 0).reshape(B, 1).astype(jnp.bool_)

    return user_embedding, user_padding_mask


def block_history_reduce(
    history_post_hashes: jnp.ndarray,
    history_post_embeddings: jnp.ndarray,
    history_author_embeddings: jnp.ndarray,
    history_product_surface_embeddings: jnp.ndarray,
    history_actions_embeddings: jnp.ndarray,
    num_item_hashes: int,
    num_author_hashes: int,
    embed_init_scale: float = 1.0,
    *,
    history_continuous_embeddings: Optional[jnp.ndarray] = None,
    history_post_age_embeddings: Optional[jnp.ndarray] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Combine history embeddings into sequence.

    Returns:
        history_embeddings: [B, S, D]
        history_padding_mask: [B, S]
    """
    B, S, _, D = history_post_embeddings.shape

    history_post_embeddings_reshaped = history_post_embeddings.reshape((B, S, num_item_hashes * D))
    history_author_embeddings_reshaped = history_author_embeddings.reshape(
        (B, S, num_author_hashes * D)
    )

    parts = [
        history_post_embeddings_reshaped,
        history_author_embeddings_reshaped,
        history_actions_embeddings,
        history_product_surface_embeddings,
    ]

    if history_continuous_embeddings is not None:
        parts.append(history_continuous_embeddings)
    if history_post_age_embeddings is not None:
        parts.append(history_post_age_embeddings)

    post_author_embedding = jnp.concatenate(parts, axis=-1)

    embed_init = hk.initializers.VarianceScaling(embed_init_scale, mode="fan_out")
    proj_mat_3 = hk.get_parameter(
        "proj_mat_3",
        [post_author_embedding.shape[-1], D],
        dtype=jnp.float32,
        init=lambda shape, dtype: embed_init(list(reversed(shape)), dtype).T,
    )

    history_embedding = jnp.dot(post_author_embedding.astype(proj_mat_3.dtype), proj_mat_3).astype(
        post_author_embedding.dtype
    )

    history_embedding = history_embedding.reshape(B, S, D)
    history_padding_mask = (history_post_hashes[:, :, 0] != 0).reshape(B, S)

    return history_embedding, history_padding_mask


def block_candidate_reduce(
    candidate_post_hashes: jnp.ndarray,
    candidate_post_embeddings: jnp.ndarray,
    candidate_author_embeddings: jnp.ndarray,
    candidate_product_surface_embeddings: jnp.ndarray,
    num_item_hashes: int,
    num_author_hashes: int,
    embed_init_scale: float = 1.0,
    *,
    candidate_post_age_embeddings: Optional[jnp.ndarray] = None,
) -> Tuple[jax.Array, jax.Array]:
    """Combine candidate embeddings into sequence.

    Returns:
        candidate_embeddings: [B, C, D]
        candidate_padding_mask: [B, C]
    """
    B, C, _, D = candidate_post_embeddings.shape

    candidate_post_embeddings_reshaped = candidate_post_embeddings.reshape(
        (B, C, num_item_hashes * D)
    )
    candidate_author_embeddings_reshaped = candidate_author_embeddings.reshape(
        (B, C, num_author_hashes * D)
    )

    parts = [
        candidate_post_embeddings_reshaped,
        candidate_author_embeddings_reshaped,
        candidate_product_surface_embeddings,
    ]

    if candidate_post_age_embeddings is not None:
        parts.append(candidate_post_age_embeddings)

    post_author_embedding = jnp.concatenate(parts, axis=-1)

    embed_init = hk.initializers.VarianceScaling(embed_init_scale, mode="fan_out")
    proj_mat_2 = hk.get_parameter(
        "proj_mat_2",
        [post_author_embedding.shape[-1], D],
        dtype=jnp.float32,
        init=lambda shape, dtype: embed_init(list(reversed(shape)), dtype).T,
    )

    candidate_embedding = jnp.dot(
        post_author_embedding.astype(proj_mat_2.dtype), proj_mat_2
    ).astype(post_author_embedding.dtype)

    candidate_padding_mask = (candidate_post_hashes[:, :, 0] != 0).reshape(B, C).astype(jnp.bool_)

    return candidate_embedding, candidate_padding_mask


@dataclass
class AtlasModelConfig:
    """Configuration for the Atlas productive-surprise recommendation model."""

    model: TransformerConfig
    emb_size: int
    history_seq_len: int = 128
    candidate_seq_len: int = 32

    name: Optional[str] = None
    fprop_dtype: Any = jnp.bfloat16

    hash_config: HashConfig = None  # type: ignore

    product_surface_vocab_size: int = 16
    post_age_granularity_mins: int = 60
    num_continuous_actions: int = 8
    continuous_action_hidden_dim: int = 64
    continuous_action_config: ContinuousActionConfig = None  # type: ignore

    portfolio_config: PortfolioConfig = None  # type: ignore
    query_config: QueryConfig = None  # type: ignore
    session_config: SessionConfig = None  # type: ignore

    # Productive-surprise scoring weights (tuned offline; see README §Formal Model)
    w_action: float = 1.0
    w_revise: float = 0.7
    w_deep_read: float = 0.5
    w_redundant: float = 0.4

    use_ip_address: bool = False
    right_anchored_rope: bool = False

    _initialized = False

    def __post_init__(self):
        if self.hash_config is None:
            self.hash_config = HashConfig()
        if self.continuous_action_config is None:
            self.continuous_action_config = ContinuousActionConfig()
        if self.portfolio_config is None:
            self.portfolio_config = PortfolioConfig()
        if self.query_config is None:
            self.query_config = QueryConfig()
        if self.session_config is None:
            self.session_config = SessionConfig()

    @property
    def post_age_vocab_size(self) -> int:
        return (NEWS_ITEM_AGE_MAX_MINUTES // self.post_age_granularity_mins) + 2

    def initialize(self):
        self._initialized = True
        return self

    def make(self):
        if not self._initialized:
            logger.warning(f"AtlasModel {self.name} is not initialized. Initializing.")
            self.initialize()

        return AtlasModel(
            model=self.model.make(),
            config=self,
            fprop_dtype=self.fprop_dtype,
        )


# Backward-compat alias for code that still references PhoenixModelConfig.
PhoenixModelConfig = AtlasModelConfig


@dataclass
class AtlasModel(hk.Module):
    """Transformer-based productive-surprise model for ranking financial news candidates.

    Inputs the full user state U_u^t = (A_u^{≤t}, Π_u^t, Q_u^{≤t}, S_u^t) alongside
    candidate news items and produces four per-candidate probabilities:
        p_action   — portfolio action signal
        p_revise   — belief revision signal
        p_deep_read — deep structured-exploration signal
        p_redundant — redundancy penalty

    The base score is w1·p_action + w2·p_revise + w3·p_deep_read − w4·p_redundant.
    """

    model: Transformer
    config: AtlasModelConfig
    fprop_dtype: Any = jnp.bfloat16
    name: Optional[str] = None

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------

    def _get_action_embeddings(self, actions: jax.Array) -> jax.Array:
        config = self.config
        _, _, num_actions = actions.shape
        D = config.emb_size

        embed_init = hk.initializers.VarianceScaling(1.0, mode="fan_out")
        action_projection = hk.get_parameter(
            "action_projection",
            [num_actions, D],
            dtype=jnp.float32,
            init=embed_init,
        )

        actions_signed = (2 * actions - 1).astype(jnp.float32)
        action_emb = jnp.dot(actions_signed.astype(action_projection.dtype), action_projection)

        valid_mask = jnp.any(actions, axis=-1, keepdims=True)
        action_emb = action_emb * valid_mask

        return action_emb.astype(self.fprop_dtype)

    def _single_hot_to_embeddings(
        self,
        input: jax.Array,
        vocab_size: int,
        emb_size: int,
        name: str,
    ) -> jax.Array:
        embed_init = hk.initializers.VarianceScaling(1.0, mode="fan_out")
        embedding_table = hk.get_parameter(
            name,
            [vocab_size, emb_size],
            dtype=jnp.float32,
            init=embed_init,
        )

        input_one_hot = jax.nn.one_hot(input, vocab_size)
        output = jnp.dot(input_one_hot, embedding_table)
        return output.astype(self.fprop_dtype)

    def _project_continuous_value_to_embedding(
        self,
        values: jnp.ndarray,
        D: int,
        param_name: str,
        norm_config: NormConfig,
        hidden_dim: int = 64,
    ) -> jax.Array:
        values_normalized = normalize_continuous_value(values, norm_config)
        values_expanded = values_normalized[..., None]

        embed_init = hk.initializers.VarianceScaling(1.0, mode="fan_out")

        proj1 = hk.get_parameter(
            f"{param_name}_proj1",
            [1, hidden_dim],
            dtype=jnp.float32,
            init=lambda shape, dtype: embed_init(list(reversed(shape)), dtype).T,
        )
        hidden = jnp.dot(values_expanded.astype(proj1.dtype), proj1)
        hidden = jax.nn.gelu(hidden)

        proj2 = hk.get_parameter(
            f"{param_name}_proj2",
            [hidden_dim, D],
            dtype=jnp.float32,
            init=lambda shape, dtype: embed_init(list(reversed(shape)), dtype).T,
        )
        return jnp.dot(hidden, proj2).astype(self.fprop_dtype)

    def _get_unembedding(self) -> jax.Array:
        config = self.config
        embed_init = hk.initializers.VarianceScaling(1.0, mode="fan_out")
        return hk.get_parameter(
            "unembeddings",
            [config.emb_size, config.num_actions] if hasattr(config, "num_actions") else [config.emb_size, 1],
            dtype=jnp.float32,
            init=embed_init,
        )

    # ------------------------------------------------------------------
    # Portfolio state encoder  Π_u^t → [B, 1, D]
    # ------------------------------------------------------------------

    def _encode_portfolio_state(
        self,
        portfolio_weights: jnp.ndarray,          # [B, P]
        portfolio_sector_exposures: jnp.ndarray,  # [B, num_sectors]
        instrument_embeddings: jnp.ndarray,        # [B, P, D] pre-looked-up
    ) -> jax.Array:
        """Weight-pool instrument embeddings and project sector exposures → [B, 1, D]."""
        D = self.config.emb_size
        B = portfolio_weights.shape[0]

        weights_expanded = portfolio_weights[..., None].astype(instrument_embeddings.dtype)
        weighted_instruments = instrument_embeddings * weights_expanded
        portfolio_repr = jnp.sum(weighted_instruments, axis=1)  # [B, D]

        embed_init = hk.initializers.VarianceScaling(1.0, mode="fan_out")
        sector_proj = hk.get_parameter(
            "sector_projection",
            [self.config.portfolio_config.num_sectors, D],
            dtype=jnp.float32,
            init=embed_init,
        )
        sector_repr = jnp.dot(
            portfolio_sector_exposures.astype(sector_proj.dtype), sector_proj
        ).astype(portfolio_repr.dtype)

        combined = (portfolio_repr + sector_repr)[:, None, :]  # [B, 1, D]
        return combined.astype(self.fprop_dtype)

    # ------------------------------------------------------------------
    # Query trajectory encoder  Q_u^{≤t} → [B, Q, D]
    # ------------------------------------------------------------------

    def _encode_query_trajectory(self, query_tokens: jnp.ndarray) -> jax.Array:
        """Embed the query token sequence via a learned lookup table."""
        return self._single_hot_to_embeddings(
            query_tokens,
            self.config.query_config.query_vocab_size,
            self.config.emb_size,
            "query_token_embedding_table",
        )

    # ------------------------------------------------------------------
    # Session graph encoder  S_u^t → [B, E, D], [B, E]
    # ------------------------------------------------------------------

    def _encode_session_graph(
        self,
        session_item_hashes: jnp.ndarray,       # [B, E, num_item_hashes]
        session_depths: jnp.ndarray,              # [B, E]
        session_item_embeddings: jnp.ndarray,     # [B, E, num_item_hashes, D]
    ) -> Tuple[jax.Array, jax.Array]:
        """Mean-pool item hashes then add depth encoding → [B, E, D], mask [B, E]."""
        session_repr = jnp.mean(session_item_embeddings, axis=2)  # [B, E, D]

        depth_emb = self._single_hot_to_embeddings(
            session_depths,
            self.config.session_config.max_depth,
            self.config.emb_size,
            "session_depth_embedding_table",
        )
        session_repr = (session_repr + depth_emb.astype(session_repr.dtype)).astype(self.fprop_dtype)

        session_mask = (session_item_hashes[:, :, 0] != 0)  # [B, E]
        return session_repr, session_mask

    # ------------------------------------------------------------------
    # Main forward pass
    # ------------------------------------------------------------------

    def build_inputs(
        self,
        batch: AtlasBatch,
        recsys_embeddings: RecsysEmbeddings,
    ) -> Tuple[jax.Array, jax.Array, int]:
        """Build the full input sequence: [user | portfolio | history | query | session | candidates].

        Returns:
            embeddings: [B, 1+1+S+Q+E+C, D]
            padding_mask: [B, 1+1+S+Q+E+C]
            candidate_start_offset: int
        """
        config = self.config
        hash_config = config.hash_config

        B_size = batch.history_product_surface.shape[0]
        S_size = batch.history_product_surface.shape[1]

        # --- User token ---
        user_embeddings, user_padding_mask = block_user_reduce(
            batch.user_hashes,
            recsys_embeddings.user_embeddings,
            hash_config.num_user_hashes,
            config.emb_size,
            1.0,
            user_ip_embeddings=recsys_embeddings.user_ip_embeddings,
            num_ip_hashes=hash_config.num_ip_hashes,
        )

        # --- Portfolio state Π_u^t ---
        if recsys_embeddings.portfolio_instrument_embeddings is not None:
            portfolio_embedding = self._encode_portfolio_state(
                batch.portfolio_weights,
                batch.portfolio_sector_exposures,
                recsys_embeddings.portfolio_instrument_embeddings,
            )
        else:
            portfolio_embedding = jnp.zeros(
                (B_size, 1, config.emb_size), dtype=self.fprop_dtype
            )
        portfolio_mask = jnp.ones((B_size, 1), dtype=jnp.bool_)

        # --- Action history A_u^{≤t} ---
        history_product_surface_embeddings = self._single_hot_to_embeddings(
            batch.history_product_surface,
            config.product_surface_vocab_size,
            config.emb_size,
            "product_surface_embedding_table",
        )
        history_actions_embeddings = self._get_action_embeddings(batch.history_actions)

        if batch.history_continuous_actions is not None:
            dwell_values = batch.history_continuous_actions[:, :, 1]
        else:
            dwell_values = jnp.zeros((B_size, S_size), dtype=jnp.float32)
        history_continuous_embeddings = self._project_continuous_value_to_embedding(
            dwell_values,
            config.emb_size,
            "history_dwell_time",
            config.continuous_action_config.norm_config,
            config.continuous_action_hidden_dim,
        )

        history_embeddings, history_padding_mask = block_history_reduce(
            batch.history_item_hashes,
            recsys_embeddings.history_post_embeddings,
            recsys_embeddings.history_author_embeddings,
            history_product_surface_embeddings,
            history_actions_embeddings,
            hash_config.num_item_hashes,
            hash_config.num_author_hashes,
            1.0,
            history_continuous_embeddings=history_continuous_embeddings,
        )

        # --- Query trajectory Q_u^{≤t} ---
        query_embeddings = self._encode_query_trajectory(batch.query_tokens)  # [B, Q, D]
        query_mask = (batch.query_tokens != 0)  # [B, Q]

        # --- Session graph S_u^t ---
        if recsys_embeddings.session_item_embeddings is not None:
            session_embeddings, session_mask = self._encode_session_graph(
                batch.session_item_hashes,
                batch.session_depths,
                recsys_embeddings.session_item_embeddings,
            )
        else:
            E = batch.session_item_hashes.shape[1]
            session_embeddings = jnp.zeros((B_size, E, config.emb_size), dtype=self.fprop_dtype)
            session_mask = jnp.zeros((B_size, E), dtype=jnp.bool_)

        # --- Candidate items C ---
        C_size = batch.candidate_product_surface.shape[1]
        candidate_product_surface_embeddings = self._single_hot_to_embeddings(
            batch.candidate_product_surface,
            config.product_surface_vocab_size,
            config.emb_size,
            "product_surface_embedding_table",
        )

        if batch.candidate_impr_ts is not None and batch.candidate_item_creation_ts is not None:
            post_age_buckets = compute_post_age_bucket(
                batch.candidate_impr_ts,
                batch.candidate_item_creation_ts,
                config.post_age_granularity_mins,
            )
        else:
            post_age_buckets = jnp.zeros((B_size, C_size), dtype=jnp.int32)
        candidate_post_age_embeddings = self._single_hot_to_embeddings(
            post_age_buckets,
            config.post_age_vocab_size,
            config.emb_size,
            "post_age_embedding_table",
        )

        candidate_embeddings, candidate_padding_mask = block_candidate_reduce(
            batch.candidate_item_hashes,
            recsys_embeddings.candidate_post_embeddings,
            recsys_embeddings.candidate_author_embeddings,
            candidate_product_surface_embeddings,
            hash_config.num_item_hashes,
            hash_config.num_author_hashes,
            1.0,
            candidate_post_age_embeddings=candidate_post_age_embeddings,
        )

        # --- Concatenate full input sequence ---
        # Order: [user, portfolio, history..., query..., session..., candidates...]
        embeddings = jnp.concatenate(
            [
                user_embeddings,
                portfolio_embedding,
                history_embeddings,
                query_embeddings,
                session_embeddings,
                candidate_embeddings,
            ],
            axis=1,
        )
        padding_mask = jnp.concatenate(
            [
                user_padding_mask,
                portfolio_mask,
                history_padding_mask,
                query_mask,
                session_mask,
                candidate_padding_mask,
            ],
            axis=1,
        )

        candidate_start_offset = (
            user_padding_mask.shape[1]
            + portfolio_mask.shape[1]
            + history_padding_mask.shape[1]
            + query_mask.shape[1]
            + session_mask.shape[1]
        )

        return embeddings.astype(self.fprop_dtype), padding_mask, candidate_start_offset

    def _head(self, candidate_embeddings: jax.Array, name: str) -> jax.Array:
        """Single scalar output head → sigmoid probability [B, C]."""
        embed_init = hk.initializers.VarianceScaling(1.0, mode="fan_out")
        head_mat = hk.get_parameter(
            f"head_{name}",
            [self.config.emb_size, 1],
            dtype=jnp.float32,
            init=embed_init,
        )
        logit = jnp.dot(candidate_embeddings.astype(head_mat.dtype), head_mat)  # [B, C, 1]
        return jax.nn.sigmoid(logit[..., 0]).astype(self.fprop_dtype)  # [B, C]

    def __call__(
        self,
        batch: AtlasBatch,
        recsys_embeddings: RecsysEmbeddings,
    ) -> AtlasModelOutput:
        """Forward pass: predict the four productive-surprise probabilities per candidate.

        Returns:
            AtlasModelOutput with p_action, p_revise, p_deep_read, p_redundant each [B, C].
        """
        embeddings, padding_mask, candidate_start_offset = self.build_inputs(
            batch, recsys_embeddings
        )

        positions = None
        if self.config.right_anchored_rope:
            positions = right_anchored_rope_positions(
                padding_mask,
                history_seq_len=self.config.history_seq_len,
                num_user_prefix_tokens=2,  # user token + portfolio token
            )

        model_output = self.model(
            embeddings,
            padding_mask,
            candidate_start_offset=candidate_start_offset,
            positions=positions,
        )

        out_embeddings = layer_norm(model_output.embeddings)
        C = batch.candidate_item_hashes.shape[1]
        candidate_out = out_embeddings[:, candidate_start_offset : candidate_start_offset + C, :]

        return AtlasModelOutput(
            p_action=self._head(candidate_out, "action"),
            p_revise=self._head(candidate_out, "revise"),
            p_deep_read=self._head(candidate_out, "deep_read"),
            p_redundant=self._head(candidate_out, "redundant"),
        )


# Backward-compat alias.
PhoenixModel = AtlasModel
