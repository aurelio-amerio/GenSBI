from dataclasses import dataclass


from typing import Union, Optional

import jax
import jax.numpy as jnp
from jax import Array
from flax import nnx
from jax.typing import DTypeLike

from gensbi.models.flux1.layers import (
    DoubleStreamBlock,
    EmbedND,
    LastLayer,
    MLPEmbedder,
    SingleStreamBlock,
    timestep_embedding,
    Identity,
)

from gensbi.models.core.cond_vec import check_guidance_embed, resolve_cond_vec
from gensbi.models.embedding import FeatureEmbedder
from gensbi.sharding import axes


@dataclass
class Flux1Params:
    """Parameters for the Flux1 model.

    GenSBI uses the tensor convention `(batch, dim, channels)`.

    - `dim_*` counts **tokens** (how many distinct observables/variables you have).
    - `channels` counts **features per token** (how many values each observable carries).

    For conditional SBI with Flux1:

    - Parameters to infer (often denoted $\theta$) have shape `(batch, dim_obs, in_channels)`.
        In most SBI problems `in_channels = 1` (one scalar per parameter token).
    - Conditioning data (often denoted $x$) has shape `(batch, dim_cond, context_in_dim)`.
        `context_in_dim` can be > 1 (e.g., multiple detectors or multiple features per measured token).

    **Data Stucture and ID Embeddings**:

    Flux1 supports unstructured, 1D, and 2D data (and can be extended to ND) through different ID embedding strategies.
    The model needs to know *what* each token represents distinct from its value. This is handled by `id_embedding_strategy`.

    - `absolute`: Learned embeddings. Use for **unstructured data** (order doesn't matter, e.g. physical parameters).
        Initialize IDs using `gensbi.recipes.utils.init_ids_1d` (the `semantic_id` will be ignored).
    - `pos1d` / `rope1d`: 1D positional embeddings. Use for **sequential data** (order matters, e.g. time series, spectra).
        Initialize IDs using `gensbi.recipes.utils.init_ids_1d`. The `semantic_id` is optional for `pos1d` but recommended for `rope1d`.
    - `pos2d` / `rope2d`: 2D positional embeddings. Use for **image data** or 2D grids.
        Initialize IDs using `gensbi.recipes.utils.init_ids_2d`. The `semantic_id` is optional for `pos2d` but recommended for `rope2d`.

    **Combining ID Embeddings**:

    Strategies for combining the value and ID embeddings (`id_merge_mode`):

    - `"sum"` (Default): The value and ID embeddings are summed. This is the standard approach for large transformers.
      Requires `axes_dim` to be specified.
      **Recommended for**: Large models, high-dimensional data, or when using RoPE.
    - `"concat"`: The value and ID embeddings are concatenated.
      Requires `val_emb_dim` (features for value) and `id_emb_dim` (features for ID) to be specified.
      **Recommended for**: Small models (low dimension per head, few heads) to reduce confusion between value and positional information.
      A good starting ratio for `val_emb_dim : id_emb_dim` is **1:1**.

    **Preprocessing for Images/2D Data**:

    - **Patchification**: 2D images must be patchified (flattened into a sequence of tokens) before passing them to the model.
      Use `gensbi.models.core.patching.patchify_2d` for this purpose.
    - **Normalization**: To speed up convergence, ensure data is normalized to 0 mean and unit variance.

    .. note::
        See the documentation and tutorials for more information on id embeddings and data preprocessing.

    Parameters
    ----------
        in_channels : int
            Number of channels per observation/parameter token.
        vec_in_dim : Union[int, None]
            Width of the global conditioning vector ``cond_vec``, or ``None``
            for a model without one. The vector is a global condition, the same
            for every token; it is embedded and added to the time embedding, so
            it modulates every block.
        context_in_dim : int
            Number of channels per conditioning token.
        mlp_ratio : float
            Ratio for the MLP layers.
        num_heads : int
            Number of attention heads.
        depth : int
            Number of double stream blocks.
        depth_single_blocks : int
            Number of single stream blocks.
        qkv_bias : bool
            Whether to use bias in QKV layers.
        rngs : nnx.Rngs
            Random number generators for initialization.
        dim_obs : int
            Number of observation/parameter tokens.
        dim_cond : int
            Number of conditioning tokens.
        axes_dim : Optional[list[int]]
            Dimensions of the axes for positional encoding (required for "sum" strategy).
        val_emb_dim : Optional[int]
            Features per head for value embedding (required for "concat" strategy).
        id_emb_dim : Optional[int]
            Features per head for ID embedding (required for "concat" strategy).
        id_merge_mode : str
            Strategy for combining embeddings ("sum" or "concat"). Default is "sum".
        theta : Optional[int]
            Scaling factor for positional encoding.
        id_embedding_strategy : tuple[str, str]
            Kind of ID embedding for obs and cond respectively. Options are "absolute", "pos1d", "pos2d", "rope1d", "rope2d".
        guidance_embed : bool
            Deprecated, will be removed in a future release. Setting
            `vec_in_dim` is enough to enable the conditioning vector.
        param_dtype : DTypeLike
            Data type for master-weight storage (parameters). Defaults to jnp.float32.
        dtype : DTypeLike
            Compute/matmul dtype used by the compute layers. Defaults to jnp.bfloat16.

    """

    in_channels: int
    vec_in_dim: Union[int, None]
    context_in_dim: int
    mlp_ratio: float
    num_heads: int
    depth: int
    depth_single_blocks: int
    qkv_bias: bool
    rngs: nnx.Rngs
    dim_obs: int  # observation dimension
    dim_cond: int  # condition dimension
    axes_dim: Optional[list[int]] = None
    val_emb_dim: Optional[int] = None  # Features per head for value
    id_emb_dim: Optional[int] = None  # Features per head for ID
    id_merge_mode: str = "sum"  # "sum" or "concat"
    theta: Optional[int] = None
    id_embedding_strategy: tuple[str, str] = (
        "absolute",
        "absolute",
    )  # "absolute", "pos1d", "pos2d" or "rope" - for obs and cond respectively
    guidance_embed: bool = False
    param_dtype: DTypeLike = jnp.float32
    dtype: DTypeLike = jnp.bfloat16

    # TODO we can maybe drop the generic "rope", and have only 1d and 2d variants explicitly. we shall also add the healpix rope as a valid embedding, probably 
    def __post_init__(self):
        available_embeddings = [
            "absolute",
            "pos1d",
            "pos2d",
            "rope",
            "rope1d",
            "rope2d",
        ]
        assert (
            self.id_embedding_strategy[0] in available_embeddings
        ), f"Unknown id embedding kind {self.id_embedding_strategy[0]} for obs."
        assert (
            self.id_embedding_strategy[1] in available_embeddings
        ), f"Unknown id embedding kind {self.id_embedding_strategy[1]} for cond."

        if self.id_merge_mode == "sum":
            if self.axes_dim is None:
                raise ValueError("axes_dim required for 'sum' strategy")

            # Legacy/Standard Flux1 calculation
            self.hidden_size = int(
                jnp.sum(jnp.asarray(self.axes_dim, dtype=jnp.int32)) * self.num_heads
            )

        elif self.id_merge_mode == "concat":
            assert (
                "rope" not in self.id_embedding_strategy[0]
                and "rope" not in self.id_embedding_strategy[1]
            ), f"rope embedding not supported for concat strategy, found {self.id_embedding_strategy}"

            if self.val_emb_dim is None or self.id_emb_dim is None:
                raise ValueError(
                    "val_emb_dim and id_emb_dim required for 'concat' strategy"
                )

            self.input_token_dim = int(self.val_emb_dim * self.num_heads)
            self.id_token_dim = int(self.id_emb_dim * self.num_heads)
            self.hidden_size = self.input_token_dim + self.id_token_dim

        else:
            raise ValueError(f"Unknown strategy: {self.id_merge_mode}")

        check_guidance_embed(self.guidance_embed, self.vec_in_dim, "Flux1")

        if self.theta is None:
            self.theta = 10 * (self.dim_obs + self.dim_cond)

        self.qkv_features = self.hidden_size


class Flux1(nnx.Module):
    """
    Transformer model for flow matching on sequences.
    """

    def __init__(self, params: Flux1Params):
        self.params = params
        self.in_channels = params.in_channels
        self.out_channels = params.in_channels
        self.hidden_size = params.hidden_size
        self.qkv_features = params.qkv_features

        self.id_merge_mode = params.id_merge_mode

        self.num_heads = params.num_heads

        self.id_embedding_strategy_obs, self.id_embedding_strategy_cond = (
            params.id_embedding_strategy
        )

        # rope1d and rope2d are all equivalent to rope
        if self.id_embedding_strategy_obs in ["rope", "rope1d", "rope2d"]:
            self.id_embedding_strategy_obs = "rope"
        if self.id_embedding_strategy_cond in ["rope", "rope1d", "rope2d"]:
            self.id_embedding_strategy_cond = "rope"

        if (
            self.id_embedding_strategy_obs == "rope"
            or self.id_embedding_strategy_cond == "rope"
        ):
            pe_dim = self.qkv_features // params.num_heads
            if sum(params.axes_dim) != pe_dim:
                raise ValueError(
                    f"Got {params.axes_dim} but expected positional dim {pe_dim}"
                )
            self.pe_embedder = EmbedND(
                dim=pe_dim, theta=params.theta, axes_dim=params.axes_dim
            )
        else:
            self.pe_embedder = None

        if self.id_embedding_strategy_obs == "rope":
            self.use_rope_obs = True
            self.obs_ids_embedder = None
        else:
            self.use_rope_obs = False
            self.obs_ids_embedder = FeatureEmbedder(
                num_embeddings=params.dim_obs,
                hidden_size=(
                    self.hidden_size
                    if self.id_merge_mode == "sum"
                    else params.id_token_dim
                ),
                kind=params.id_embedding_strategy[0],
                dtype=params.dtype,
                param_dtype=params.param_dtype,
                rngs=params.rngs,
            )

        if self.id_embedding_strategy_cond == "rope":
            self.use_rope_cond = True
            self.cond_ids_embedder = None
        else:
            self.use_rope_cond = False
            self.cond_ids_embedder = FeatureEmbedder(
                num_embeddings=params.dim_cond,
                hidden_size=(
                    self.hidden_size
                    if self.id_merge_mode == "sum"
                    else params.id_token_dim
                ),
                kind=params.id_embedding_strategy[1],
                dtype=params.dtype,
                param_dtype=params.param_dtype,
                rngs=params.rngs,
            )

        self.obs_in = nnx.Linear(
            in_features=self.in_channels,
            out_features=(
                self.hidden_size
                if self.id_merge_mode == "sum"
                else params.input_token_dim
            ),
            use_bias=True,
            rngs=params.rngs,
            dtype=params.dtype,
            param_dtype=params.param_dtype,
            kernel_metadata=axes("in", "embed"),
            bias_metadata=axes("embed"),
        )
        self.time_in = MLPEmbedder(
            in_dim=256,
            hidden_dim=self.hidden_size,
            rngs=params.rngs,
            dtype=params.dtype,
            param_dtype=params.param_dtype,
        )
        self.vector_in = (
            MLPEmbedder(
                params.vec_in_dim,
                self.hidden_size,
                rngs=params.rngs,
                dtype=params.dtype,
                param_dtype=params.param_dtype,
            )
            if params.vec_in_dim is not None
            else Identity()
        )

        self.cond_in = nnx.Linear(
            in_features=params.context_in_dim,
            out_features=(
                self.hidden_size
                if self.id_merge_mode == "sum"
                else params.input_token_dim
            ),
            use_bias=True,
            rngs=params.rngs,
            dtype=params.dtype,
            param_dtype=params.param_dtype,
            kernel_metadata=axes("in", "embed"),
            bias_metadata=axes("embed"),
        )

        # self.condition_embedding = nnx.Param(
        #     0.01 * jnp.ones((1, self.hidden_size), dtype=params.param_dtype)
        # )
        # self.condition_null = nnx.Param(
        #     jax.random.normal(
        #         params.rngs.cond(),
        #         (1, params.dim_cond, self.hidden_size),
        #         dtype=params.param_dtype,
        #     )
        # )

        self.double_blocks = nnx.Sequential(
            *[
                DoubleStreamBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=params.mlp_ratio,
                    qkv_features=self.qkv_features,
                    qkv_bias=params.qkv_bias,
                    rngs=params.rngs,
                    dtype=params.dtype,
                    param_dtype=params.param_dtype,
                )
                for _ in range(params.depth)
            ]
        )

        self.single_blocks = nnx.Sequential(
            *[
                SingleStreamBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=params.mlp_ratio,
                    qkv_features=self.qkv_features,
                    rngs=params.rngs,
                    dtype=params.dtype,
                    param_dtype=params.param_dtype,
                )
                for _ in range(params.depth_single_blocks)
            ]
        )

        self.final_layer = LastLayer(
            self.hidden_size,
            1,
            self.out_channels,
            rngs=params.rngs,
            dtype=params.dtype,
            param_dtype=params.param_dtype,
        )

    def __call__(
        self,
        t: Array,
        obs: Array,
        obs_ids: Array,
        cond: Array,
        cond_ids: Array,
        conditioned: bool | Array = True,  # does nothing
        cond_vec: Array | None = None,
        guidance: Array | None = None,
    ) -> Array:
        """
        Evaluate the model.

        Parameters
        ----------
        t : Array
            Time, shape ``(batch,)`` or ``(batch, 1)``.
        obs : Array
            Observations/parameters, shape ``(batch, dim_obs, in_channels)``.
        obs_ids : Array
            Token ids of `obs`; a batch of 1 broadcasts.
        cond : Array
            Conditioning tokens, shape ``(batch, dim_cond, context_in_dim)``;
            a batch of 1 broadcasts.
        cond_ids : Array
            Token ids of `cond`; a batch of 1 broadcasts.
        conditioned : bool or Array, optional
            Unused.
        cond_vec : Array or None, optional
            Global conditioning vector, shape ``(batch, vec_in_dim)``; a batch
            of 1 broadcasts, otherwise it must equal the batch of `obs`. A 1-D
            array ``(vec_in_dim,)`` is read as a batch of one. The vector is
            the same for every token and is added to the time embedding.
            Required if the model was built with `vec_in_dim`, not accepted
            otherwise.
        guidance : Array or None, optional
            Deprecated alias of `cond_vec`.

        Returns
        -------
        Array
            Float32 output of shape ``(batch, dim_obs, in_channels)``.
        """
        # assumes obs, cond, obs_ids, cond_ids have shape (B, F, C)
        # assumes t has shape (B,) or (B, 1)

        obs = jnp.asarray(obs, dtype=jnp.float32)
        cond = jnp.asarray(cond, dtype=jnp.float32)
        t = jnp.asarray(t, dtype=jnp.float32)

        # obs = _expand_dims(obs)
        # cond = _expand_dims(cond)

        if obs.ndim != 3 or cond.ndim != 3:
            raise ValueError(
                "Input obs and cond tensors must have 3 dimensions, got {} and {}".format(
                    obs.ndim, cond.ndim
                )
            )

        # running on sequences obs
        obs = self.obs_in(obs)
        cond = self.cond_in(cond)

        # broadcast cond if necessary
        if cond.shape[0] == 1 and obs.shape[0] > 1:
            cond = jnp.repeat(cond, obs.shape[0], axis=0)

        # broadcast ids if necessary
        if obs_ids.shape[0] == 1 and obs.shape[0] > 1:
            obs_ids = jnp.repeat(obs_ids, obs.shape[0], axis=0)

        if cond_ids.shape[0] == 1 and cond.shape[0] > 1:
            cond_ids = jnp.repeat(cond_ids, cond.shape[0], axis=0)

        vec = self.time_in(timestep_embedding(t, 256))

        cond_vec = resolve_cond_vec(
            cond_vec,
            guidance,
            vec_in_dim=self.params.vec_in_dim,
            batch_size=obs.shape[0],
            model_name="Flux1",
        )
        if cond_vec is not None:
            vec = vec + self.vector_in(cond_vec)

        # if not using rope for a dimension, perform id embedding and add it to the input
        # NOTE: the id embedders may be fp32 islands (pos1d/pos2d precomputed
        # sinusoidal tables ignore the dtype knob, see FeatureEmbedder), so their
        # output is explicitly cast to the stream's dtype at the merge point to
        # avoid silently promoting the whole token stream (and every downstream
        # block residual) back to fp32.
        if self.obs_ids_embedder is not None:
            if self.id_merge_mode == "sum":
                obs = obs * jnp.sqrt(self.hidden_size) + self.obs_ids_embedder(
                    obs_ids
                ).astype(obs.dtype)
            else:
                obs_ids_embed = self.obs_ids_embedder(obs_ids).astype(obs.dtype)
                obs = jnp.concatenate((obs, obs_ids_embed), axis=-1)

        if self.cond_ids_embedder is not None:
            if self.id_merge_mode == "sum":
                cond = cond * jnp.sqrt(self.hidden_size) + self.cond_ids_embedder(
                    cond_ids
                ).astype(cond.dtype)
            else:
                cond_ids_embed = self.cond_ids_embedder(cond_ids).astype(cond.dtype)
                cond = jnp.concatenate((cond, cond_ids_embed), axis=-1)

        # Prepare rope embeddings if needed
        pe = None
        if self.use_rope_obs or self.use_rope_cond:
            if self.obs_ids_embedder is not None:
                # obs uses absolute embedding, so we create dummy rope ids
                obs_ids_rope = jnp.zeros(
                    (obs_ids.shape[0], obs_ids.shape[1], cond_ids.shape[2]),
                    dtype=obs_ids.dtype,
                )
            else:
                # obs uses rope
                obs_ids_rope = obs_ids

            if self.cond_ids_embedder is not None:
                # cond uses absolute embedding, so we create dummy rope ids
                cond_ids_rope = jnp.zeros(
                    (cond_ids.shape[0], cond_ids.shape[1], obs_ids.shape[2]),
                    dtype=cond_ids.dtype,
                )
            else:
                # cond uses rope
                cond_ids_rope = cond_ids

            ids = jnp.concatenate((cond_ids_rope, obs_ids_rope), axis=1)
            pe = self.pe_embedder(ids)

        for block in self.double_blocks.layers:
            obs, cond = block(obs=obs, cond=cond, vec=vec, pe=pe)

        obs = jnp.concatenate((cond, obs), axis=1)
        for block in self.single_blocks.layers:
            obs = block(obs, vec=vec, pe=pe)
        obs = obs[:, cond.shape[1] :, ...]

        # TODO FIXME: right now, we fixed the patch size to 1, as the library does not support generation of images.
        # This is generally the case fo SBI, where we are interested in estimating 1D parameters,
        # but this should be changed if we plan to extend this library to work for emulation too.
        # Update 30/12/2026: we will likely not implement image generation in flux1, as training 2D latent diffusion from scratch is 
        # very expensive. Instead, we are experimenting with pixel space diffusion models, as they are easier/faster to train.
        obs = self.final_layer(obs, vec)  # (N, T, patch_size ** 2 * out_channels)
        return obs
