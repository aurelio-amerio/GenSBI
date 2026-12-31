import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import DTypeLike

from einops import rearrange
from flax import nnx

import numpy as np
from functools import partial
from typing import Optional

from dataclasses import dataclass

from gensbi.models.flux1.layers import (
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

import warnings

from typing import Union, Callable, Optional


@dataclass
class Flux1JointParams:
    """Parameters for the Flux1Joint model.

    GenSBI uses the tensor convention `(batch, dim, channels)`.

    For joint density estimation, the model consumes a *single* sequence `obs` that
    mixes all variables you want to model jointly. In this case:

    - `dim_joint` is the number of tokens in that joint sequence.
    - `in_channels` is the number of channels/features per token.

    In many SBI-style problems you will still use `in_channels = 1` (one scalar per token),
    but for some datasets a token may carry multiple features.

    Parameters
    ----------
        in_channels : int
            Number of channels/features per token.
        vec_in_dim : Union[int, None]
            Width of the global conditioning vector ``cond_vec``, or ``None``
            for a model without one. The vector is a global condition, the same
            for every token; it is embedded and added to the time embedding, so
            it modulates every block.
        mlp_ratio : float
            Ratio for the MLP layers.
        num_heads : int
            Number of attention heads.
        depth_single_blocks : int
            Number of single stream blocks.
        val_emb_dim : int
            Number of features per head used to embed the data.
        cond_emb_dim : int
            Number of features per head used to encode the condition mask, which determines the features on which we are conditioning.
        id_emb_dim : int
            Number of features per head used to encode the token ids.
        qkv_bias : bool
            Whether to use bias in QKV layers.
        rngs : nnx.Rngs
            Random number generators for initialization.
        dim_joint : int
            Number of tokens in the joint sequence.
        id_merge_mode : str
            Strategy for combining embeddings ("sum" or "concat").
        id_embedding_strategy : str
            Kind of ID embedding. Currently only "absolute" is supported for Flux1Joint.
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
    mlp_ratio: float
    num_heads: int
    depth_single_blocks: int
    val_emb_dim: int
    cond_emb_dim: int
    id_emb_dim: int
    qkv_bias: bool
    rngs: nnx.Rngs
    dim_joint: int  # joint dimension
    id_merge_mode: str = "sum"
    id_embedding_strategy: str = "absolute"
    guidance_embed: bool = False
    param_dtype: DTypeLike = jnp.float32
    dtype: DTypeLike = jnp.bfloat16

    def __post_init__(self):
        available_strategies = ["sum", "concat"]

        assert (
            self.id_merge_mode in available_strategies
        ), f"Unknown combining strategy {self.id_merge_mode}."

        assert (
            self.id_embedding_strategy == "absolute"
        ), f"Unknown id embedding strategy {self.id_embedding_strategy}."

        check_guidance_embed(self.guidance_embed, self.vec_in_dim, "Flux1Joint")

        # cond_emb_dim=0 is allowed: unconditional models never use the condition embedding.
        if self.id_merge_mode == "concat":
            assert (
                self.id_emb_dim > 0
            ), f"id_merge_mode='concat' needs id_emb_dim > 0, got {self.id_emb_dim}."

        self.input_token_dim = int(self.val_emb_dim * self.num_heads)
        # #enhancement: zeroing input fields makes dataclasses.replace unsafe; store derived dims separately.
        if self.id_merge_mode == "sum":
            self.cond_emb_dim = 0
            self.id_emb_dim = 0

        self.condition_token_dim = int(self.cond_emb_dim * self.num_heads)
        self.id_token_dim = int(self.id_emb_dim * self.num_heads)

        self.hidden_size = int(
            self.input_token_dim + self.condition_token_dim + self.id_token_dim
        )
        self.qkv_features = self.hidden_size


class Flux1Joint(nnx.Module):
    """
    Flux1Joint model for joint density estimation.

    Parameters
    ----------
        params : Flux1JointParams
            Parameters for the Flux1Joint model.
    """

    def __init__(self, params: Flux1JointParams):
        self.params = params
        self.in_channels = params.in_channels
        self.out_channels = params.in_channels
        self.hidden_size = params.hidden_size
        self.qkv_features = params.qkv_features

        self.num_heads = params.num_heads

        if params.id_merge_mode == "sum":
            self.ids_embedder = FeatureEmbedder(
                num_embeddings=params.dim_joint,
                hidden_size=self.hidden_size,
                kind=params.id_embedding_strategy,
                dtype=params.dtype,
                param_dtype=params.param_dtype,
                rngs=params.rngs,
            )
        elif params.id_merge_mode == "concat":
            self.ids_embedder = FeatureEmbedder(
                num_embeddings=params.dim_joint,
                hidden_size=self.params.id_token_dim,
                kind="absolute",
                dtype=params.dtype,
                param_dtype=params.param_dtype,
                rngs=params.rngs,
            )
        else:
            raise ValueError(f"Unknown combining strategy: {params.id_merge_mode}")

        self.obs_in = nnx.Linear(
            in_features=self.in_channels,
            out_features=self.params.input_token_dim,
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

        if params.id_merge_mode == "sum":
            self.condition_embedding = nnx.Param(
                0.01
                * jnp.ones((1, 1, self.params.hidden_size), dtype=params.param_dtype),
                **axes(None, None, "embed"),
            )
        elif params.id_merge_mode == "concat":
            self.condition_embedding = nnx.Param(
                0.01
                * jnp.ones(
                    (1, 1, self.params.condition_token_dim), dtype=params.param_dtype
                ),
                **axes(None, None, "embed"),
            )
        else:
            raise ValueError(f"Unknown combining strategy: {params.id_merge_mode}")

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
        node_ids: Array,
        condition_mask: Array,
        cond_vec: Array | None = None,
        edge_mask: Optional[Array] = None,
        guidance: Array | None = None,
    ) -> Array:
        """
        Evaluate the model.

        Parameters
        ----------
        t : Array
            Time, shape ``(batch,)`` or ``(batch, 1)``.
        obs : Array
            Joint sequence, shape ``(batch, dim_joint, in_channels)``.
        node_ids : Array
            Token ids of `obs`; a batch of 1 broadcasts.
        condition_mask : Array
            Boolean mask of the conditioned tokens, shape
            ``(batch, dim_joint, 1)``; a batch of 1 broadcasts.
        cond_vec : Array or None, optional
            Global conditioning vector, shape ``(batch, vec_in_dim)``; a batch
            of 1 broadcasts, otherwise it must equal the batch of `obs`. A 1-D
            array ``(vec_in_dim,)`` is read as a batch of one. The vector is
            the same for every token and is added to the time embedding.
            Required if the model was built with `vec_in_dim`, not accepted
            otherwise.
        edge_mask : Array or None, optional
            Unused.
        guidance : Array or None, optional
            Deprecated alias of `cond_vec`.

        Returns
        -------
        Array
            Float32 output of shape ``(batch, dim_joint, in_channels)``.
        """
        batch_size, seq_len, _ = obs.shape
        obs = jnp.asarray(obs, dtype=jnp.float32)
        t = jnp.asarray(t, dtype=jnp.float32)
        if obs.ndim != 3:
            raise ValueError(
                "Input obs tensor must have 3 dimensions, got {}".format(obs.ndim)
            )
        obs = self.obs_in(obs)
        condition_mask = condition_mask.astype(
            jnp.bool_
        )  # .reshape(batch_size, seq_len, -1)
        if condition_mask.shape[0] == 1:
            condition_mask = jnp.repeat(condition_mask, repeats=batch_size, axis=0)

        if node_ids.shape[0] == 1:
            node_ids = jnp.repeat(node_ids, repeats=batch_size, axis=0)

        # cast the fp32-stored master weight to the compute dtype before mixing it
        # into the (already compute-dtype) obs/ids_embedding streams, mirroring the
        # p_skip pattern in embedding.py's MLPEmbedder. Without this, JAX's bf16+fp32
        # promotion silently upgrades the merged stream (and every downstream
        # SingleStreamBlock residual) back to fp32, defeating the compute dtype knob.
        condition_embedding = (
            jnp.asarray(self.condition_embedding, dtype=self.params.dtype)
            * condition_mask
        )
        ids_embedding = self.ids_embedder(node_ids)

        if self.params.id_merge_mode == "sum":
            obs = obs * jnp.sqrt(self.hidden_size) + ids_embedding + condition_embedding
        elif self.params.id_merge_mode == "concat":
            obs = jnp.concatenate([obs, condition_embedding, ids_embedding], axis=-1)
        else:
            raise ValueError(f"Unknown combining strategy: {self.params.id_merge_mode}")

        vec = self.time_in(timestep_embedding(t, 256))
        cond_vec = resolve_cond_vec(
            cond_vec,
            guidance,
            vec_in_dim=self.params.vec_in_dim,
            batch_size=obs.shape[0],
            model_name="Flux1Joint",
        )
        if cond_vec is not None:
            vec = vec + self.vector_in(cond_vec)

        for block in self.single_blocks.layers:
            obs = block(obs, vec=vec, pe=None)

        obs = self.final_layer(obs, vec)
        return obs


# the wrapper is the same as the Simformer one, we reuse the class
# class JointWrapper(JointWrapper):
#     """
#     Module to handle conditioning in the Flux1Joint model.

#     Args:
#         model (Flux1Joint): Flux1Joint model instance.
#     """
#     def __init__(self, model):
#         super().__init__(model)
#     def __call__(
#         self,
#         t: Array,
#         obs: Array,
#         obs_ids: Array,
#         cond: Array,
#         cond_ids: Array,
#         conditioned: bool = True,
#     ) -> Array:
#         return super().__call__(t, obs, obs_ids, cond, cond_ids, conditioned)
