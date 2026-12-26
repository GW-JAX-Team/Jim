"""Jim's sampler abstraction.

Public API:

* [`Sampler`][jimgw.samplers.base.Sampler] — ABC every backend subclasses.
* `SamplerConfig` — discriminated-union annotation of concrete configs.
* [`build_sampler`][jimgw.samplers.build_sampler] — factory that dispatches to the right sampler builder.

The registry uses loaders to defer concrete sampler construction until the
caller requests a backend via `build_sampler`.
"""

from collections.abc import Callable
from typing import Any, Optional

from jimgw.samplers.base import Sampler as Sampler
from jimgw.samplers.config import BaseSamplerConfig as BaseSamplerConfig
from jimgw.samplers.config import BlackJAXNSAWConfig as BlackJAXNSAWConfig
from jimgw.samplers.config import BlackJAXNSSConfig as BlackJAXNSSConfig
from jimgw.samplers.config import BlackJAXSMCConfig as BlackJAXSMCConfig
from jimgw.samplers.config import BlackJAXSwiGConfig as BlackJAXSwiGConfig
from jimgw.samplers.config import FlowMCConfig as FlowMCConfig
from jimgw.samplers.config import LightningConfig as LightningConfig
from jimgw.samplers.config import SamplerConfig as SamplerConfig

# A builder is a `Sampler` subclass or a factory function (as for SMC); each
# entry is a zero-arg loader returning one.
SamplerBuilder = Callable[..., Sampler]
_REGISTRY: dict[str, Callable[[], SamplerBuilder]] = {}


def register_sampler(type_str: str, lazy_loader: Callable[[], SamplerBuilder]) -> None:
    """Register a sampler builder (a [`Sampler`][jimgw.samplers.base.Sampler] subclass or factory function) under ``type_str``.

    ``lazy_loader`` is called (with no args) only when `build_sampler`
    dispatches to this type.
    """
    if type_str in _REGISTRY:
        raise ValueError(
            f"Sampler type {type_str!r} is already registered. "
            "Use a unique type string or remove the existing registration."
        )
    _REGISTRY[type_str] = lazy_loader


def build_sampler(
    config: SamplerConfig,
    *,
    n_dims: int,
    log_prior_fn: Callable,
    log_likelihood_fn: Callable,
    log_posterior_fn: Callable,
    periodic: Optional[list[int] | dict[int, tuple[float, float]]] = None,
    **backend_kwargs: Any,
) -> Sampler:
    """Instantiate the concrete [`Sampler`][jimgw.samplers.base.Sampler] identified by ``config.type``.

    Args:
        config: Typed sampler config; its ``type`` field selects the backend.
        n_dims: Dimension of the sampling space.
        log_prior_fn: Log-prior callable ``(arr,) -> float`` in sampling space.
        log_likelihood_fn: Log-likelihood callable ``(arr,) -> float``.
        log_posterior_fn: Log-posterior callable ``(arr,) -> float``.
        periodic: Periodic-parameter spec already resolved to dimension
            indices by Jim.  For flowMC/NSS/SwiG/SMC this is a
            ``dict[int, (lo, hi)]``; for Lightning and NS AW it is a ``list[int]``.
        **backend_kwargs: Backend-specific construction arguments. They are
            passed directly to the selected sampler builder.

    Raises:
        KeyError: If no sampler is registered for ``config.type``.
    """
    type_str = config.type
    if type_str not in _REGISTRY:
        raise KeyError(
            f"No sampler registered for type {type_str!r}. "
            f"Registered types: {sorted(_REGISTRY)}"
        )
    builder = _REGISTRY[type_str]()
    return builder(
        n_dims=n_dims,
        log_prior_fn=log_prior_fn,
        log_likelihood_fn=log_likelihood_fn,
        log_posterior_fn=log_posterior_fn,
        config=config,
        periodic=periodic,
        **backend_kwargs,
    )


from jimgw.samplers.flowmc import FlowMCSampler

register_sampler("flowmc", lambda: FlowMCSampler)

from jimgw.samplers.blackjax.smc.sampler import build_blackjax_smc_sampler

register_sampler("blackjax-smc", lambda: build_blackjax_smc_sampler)

from jimgw.samplers.blackjax.ns.ns_aw import BlackJAXNSAWSampler

register_sampler("blackjax-ns-aw", lambda: BlackJAXNSAWSampler)

from jimgw.samplers.blackjax.ns.nss import BlackJAXNSSSampler

register_sampler("blackjax-nss", lambda: BlackJAXNSSSampler)

from jimgw.samplers.blackjax.ns.swig import BlackJAXSwiGSampler

register_sampler("blackjax-swig", lambda: BlackJAXSwiGSampler)

from jimgw.samplers.lightning import LightningSampler

register_sampler("lightning", lambda: LightningSampler)
