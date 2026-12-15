import warnings

import jax
import numpy as np
import pytest
from pydantic import ValidationError

from jimgw.samplers.config import (
    BaseSamplerConfig,
    BlackJAXNSAWConfig,
    BlackJAXNSSConfig,
    BlackJAXSMCConfig,
    BlackJAXSwiGConfig,
    FlowMCConfig,
    FlowMCGRWConfig,
    FlowMCHMCConfig,
    FlowMCMALAConfig,
    FlowMCParallelTemperingConfig,
    SamplerConfig,
    SMCFlowConfig,
    SMCGRWConfig,
    SMCTPCNConfig,
)

# ----------------------------------------------------------------------
# Integer count validation
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config_cls", "fields", "kwargs"),
    [
        (
            FlowMCConfig,
            (
                "n_chains",
                "n_local_steps",
                "n_global_steps",
                "n_training_loops",
                "n_production_loops",
                "n_epochs",
                "rq_spline_n_bins",
                "rq_spline_n_layers",
                "n_NFproposal_batch_size",
                "batch_size",
                "n_max_examples",
                "history_window",
                "chain_batch_size",
                "local_thinning",
                "global_thinning",
                "early_stopping_patience",
            ),
            {},
        ),
        (FlowMCParallelTemperingConfig, ("n_temperatures", "n_tempered_steps"), {}),
        (FlowMCHMCConfig, ("n_leapfrog_steps",), {}),
        (BlackJAXNSAWConfig, ("n_live", "n_target", "max_mcmc"), {}),
        (BlackJAXNSSConfig, ("n_live", "n_devices", "num_inner_steps_per_dim"), {}),
        (
            BlackJAXSwiGConfig,
            ("n_live", "n_devices", "num_gibbs_sweeps", "num_inner_steps_per_dim"),
            {"blocks": [["x"]]},
        ),
        (BlackJAXSMCConfig, ("n_particles", "target_ess", "batch_size"), {}),
        (SMCGRWConfig, ("n_mcmc_steps_per_dim",), {}),
        (SMCTPCNConfig, ("n_patience_per_dim", "n_max_per_dim"), {}),
        (SMCFlowConfig, ("n_layers", "n_bins", "n_epochs", "batch_size"), {}),
    ],
)
@pytest.mark.parametrize("value", [True, 2.0, "2", np.int64(2)])
def test_sampler_configuration_counts_require_python_integers(
    config_cls, fields, kwargs, value
):
    for field in fields:
        with pytest.raises(ValidationError) as exc:
            config_cls.model_validate({**kwargs, field: value})
        assert any(
            error["loc"] == (field,) and error["type"] == "int_type"
            for error in exc.value.errors()
        ), (field, exc.value.errors())


@pytest.mark.parametrize(
    ("config_cls", "field", "kwargs"),
    [
        (FlowMCParallelTemperingConfig, "max_temperature", {}),
        (FlowMCMALAConfig, "step_size", {}),
        (FlowMCHMCConfig, "step_size", {}),
        (FlowMCHMCConfig, "condition_matrix", {}),
        (FlowMCGRWConfig, "step_size", {}),
        (FlowMCConfig, "learning_rate", {}),
        (FlowMCConfig, "early_stopping_tolerance", {}),
        (BlackJAXNSAWConfig, "termination_dlogz", {}),
        (BlackJAXNSSConfig, "termination_dlogz", {}),
        (BlackJAXSwiGConfig, "termination_dlogz", {"blocks": [["x"]]}),
        (BlackJAXSMCConfig, "target_ess_fraction", {}),
        (SMCGRWConfig, "initial_cov_scale", {}),
        (SMCGRWConfig, "target_acceptance_rate", {}),
        (SMCGRWConfig, "scale_adaptation_gain", {}),
        (SMCTPCNConfig, "target_acceptance_rate", {}),
        (SMCFlowConfig, "learning_rate", {}),
    ],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_sampler_configuration_floats_must_be_finite(config_cls, field, kwargs, value):
    with pytest.raises(ValidationError, match=field):
        config_cls.model_validate({**kwargs, field: value})


@pytest.mark.parametrize(
    ("config_cls", "field", "value"),
    [
        (FlowMCParallelTemperingConfig, "n_temperatures", 1),
        (FlowMCParallelTemperingConfig, "max_temperature", 0.5),
        (FlowMCConfig, "n_max_examples", 1),
    ],
)
def test_flowmc_configuration_lower_bounds(config_cls, field, value):
    with pytest.raises(ValidationError, match=field):
        config_cls.model_validate({field: value})


@pytest.mark.parametrize("value", [True, 2.0, "2", 0, -1])
def test_flowmc_hidden_units_require_positive_integers(value):
    with pytest.raises(ValidationError, match="rq_spline_hidden_units"):
        FlowMCConfig.model_validate({"rq_spline_hidden_units": [128, value]})


@pytest.mark.parametrize("value", [True, 2.0, "2", 0, -1])
def test_smc_flow_hidden_size_requires_positive_integers(value):
    with pytest.raises(ValidationError, match="hidden_size"):
        SMCFlowConfig.model_validate({"hidden_size": [64, value]})


def test_discriminated_union_dispatch_flowmc():
    cfg = FlowMCConfig.model_validate({"type": "flowmc", "n_chains": 500})
    assert isinstance(cfg, FlowMCConfig)
    assert cfg.n_chains == 500


def test_discriminated_union_dispatch_ns_aw():
    cfg = BlackJAXNSAWConfig.model_validate({"type": "blackjax-ns-aw", "n_live": 2000})
    assert isinstance(cfg, BlackJAXNSAWConfig)
    assert cfg.n_live == 2000


def test_sampler_config_union_from_dict():
    from pydantic import TypeAdapter

    ta = TypeAdapter(SamplerConfig)
    cfg = ta.validate_python({"type": "flowmc"})
    assert isinstance(cfg, FlowMCConfig)

    cfg2 = ta.validate_python({"type": "blackjax-ns-aw"})
    assert isinstance(cfg2, BlackJAXNSAWConfig)

    cfg3 = ta.validate_python({"type": "blackjax-nss"})
    assert isinstance(cfg3, BlackJAXNSSConfig)

    cfg4 = ta.validate_python({"type": "blackjax-smc"})
    assert isinstance(cfg4, BlackJAXSMCConfig)

    cfg5 = ta.validate_python({"type": "blackjax-swig", "blocks": [["x"], ["y"]]})
    assert isinstance(cfg5, BlackJAXSwiGConfig)


def test_swig_blocks_must_be_nonempty_and_unique():
    with pytest.raises(ValidationError, match="at least one"):
        BlackJAXSwiGConfig(blocks=[])
    with pytest.raises(ValidationError, match="empty"):
        BlackJAXSwiGConfig(blocks=[["x"], []])
    with pytest.raises(ValidationError, match="multiple blocks"):
        BlackJAXSwiGConfig(blocks=[["x"], ["x"]])


def test_swig_sampling_defaults():
    config = BlackJAXSwiGConfig(blocks=[["x"]])
    assert config.num_gibbs_sweeps == 2
    assert config.termination_dlogz == pytest.approx(0.1)
    assert config.n_devices == 1


def test_sampler_configs_do_not_advertise_cache_capabilities():
    assert not hasattr(FlowMCConfig(), "cache_blocks")
    assert not hasattr(BlackJAXSwiGConfig(blocks=[["x"]]), "cache_blocks")


@pytest.mark.parametrize(
    ("config_cls", "config_kwargs"),
    [
        (BlackJAXNSAWConfig, {}),
        (BlackJAXNSSConfig, {}),
        (BlackJAXSwiGConfig, {"blocks": [["x"]]}),
    ],
)
@pytest.mark.parametrize("termination_dlogz", [0.0, -1.0])
def test_nested_sampling_termination_dlogz_must_be_positive(
    config_cls, config_kwargs, termination_dlogz
):
    with pytest.raises(ValidationError, match="greater than 0"):
        config_cls(**config_kwargs, termination_dlogz=termination_dlogz)


@pytest.mark.parametrize("config_cls", [BlackJAXNSSConfig, BlackJAXSwiGConfig])
def test_nested_sampler_sharding_requires_divisible_particle_counts(config_cls):
    kwargs = {"blocks": [["x"]]} if config_cls is BlackJAXSwiGConfig else {}
    with pytest.raises(ValidationError, match="n_live must be divisible by n_devices"):
        config_cls(n_live=10, n_delete_frac=0.4, n_devices=4, **kwargs)
    with pytest.raises(
        ValidationError, match="n_delete must be divisible by n_devices"
    ):
        config_cls(n_live=12, n_delete_frac=0.25, n_devices=2, **kwargs)


@pytest.mark.parametrize("config_cls", [BlackJAXNSSConfig, BlackJAXSwiGConfig])
def test_nested_sampler_sharding_requires_positive_device_count(config_cls):
    kwargs = {"blocks": [["x"]]} if config_cls is BlackJAXSwiGConfig else {}
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        config_cls(n_devices=0, **kwargs)


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        FlowMCConfig(unknown_field=42)


def test_n_delete_frac_validator():
    with pytest.raises(ValidationError):
        BlackJAXNSAWConfig(n_delete_frac=0.0)
    with pytest.raises(ValidationError):
        BlackJAXNSAWConfig(n_delete_frac=1.0)
    cfg = BlackJAXNSAWConfig(n_delete_frac=0.5)
    assert cfg.n_delete_frac == 0.5


def test_base_config_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        BaseSamplerConfig[str](type="test", unknown_field=True)


def test_base_config_requires_sampler_type():
    with pytest.raises(ValidationError, match="type"):
        BaseSamplerConfig[str]()


# ----------------------------------------------------------------------
# B1: FlowMC kernel/PT warning validator
# ----------------------------------------------------------------------


def test_flowmc_pt_off_by_default():
    cfg = FlowMCConfig()
    assert cfg.parallel_tempering is None


def test_flowmc_pt_on_with_config():
    cfg = FlowMCConfig(
        parallel_tempering=FlowMCParallelTemperingConfig(n_temperatures=3)
    )
    assert cfg.parallel_tempering is not None
    assert cfg.parallel_tempering.n_temperatures == 3


def test_flowmc_pt_on_with_true():
    cfg = FlowMCConfig(parallel_tempering=True)
    assert cfg.parallel_tempering is not None
    assert cfg.parallel_tempering.n_temperatures == 5  # default


def test_flowmc_pt_on_with_dict():
    cfg = FlowMCConfig(parallel_tempering={"n_temperatures": 8})
    assert cfg.parallel_tempering is not None
    assert cfg.parallel_tempering.n_temperatures == 8


def test_flowmc_pt_off_with_false():
    cfg = FlowMCConfig(parallel_tempering=False)
    assert cfg.parallel_tempering is None


def test_flowmc_pt_off_with_none():
    cfg = FlowMCConfig(parallel_tempering=None)
    assert cfg.parallel_tempering is None


def test_flowmc_irrelevant_parallel_tempering_warns():
    # No warning expected: passing PT config enables it, nothing is ignored.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        FlowMCConfig(
            parallel_tempering=FlowMCParallelTemperingConfig(n_temperatures=10)
        )
    pt_warnings = [x for x in w if "parallel_tempering" in str(x.message).lower()]
    assert len(pt_warnings) == 0


def test_flowmc_local_kernel_string_shorthand_selects_defaults():
    cfg = FlowMCConfig(local_kernel="HMC")
    assert isinstance(cfg.local_kernel, FlowMCHMCConfig)
    assert cfg.local_kernel.kernel == "HMC"


def test_flowmc_local_kernel_accepts_config_instance_directly():
    cfg = FlowMCConfig(local_kernel=FlowMCHMCConfig(step_size=0.5))
    assert isinstance(cfg.local_kernel, FlowMCHMCConfig)
    assert cfg.local_kernel.step_size == 0.5


def test_flowmc_local_kernel_settings_for_inactive_kernel_are_structurally_unreachable():
    # There is no longer a separate selector + parallel per-kernel sub-configs
    # to set inconsistently -- local_kernel is a single discriminated-union
    # field, so HMC-specific settings simply cannot be attached while some
    # other kernel is active. (No "inactive kernel sub-config" warning exists
    # anymore; this replaces the tests that used to check for it.)
    cfg = FlowMCConfig(local_kernel="MALA")
    assert isinstance(cfg.local_kernel, FlowMCMALAConfig)
    assert not hasattr(cfg, "hmc")
    assert not hasattr(cfg, "grw")
    assert not hasattr(cfg, "mala")


def test_flowmc_local_kernel_rejects_unknown_field():
    with pytest.raises(ValidationError):
        FlowMCConfig(local_kernel={"kernel": "HMC", "step_siz": 0.5})  # typo


# ----------------------------------------------------------------------
# B2: BlackJAXSMCConfig temperature ladder validator
# ----------------------------------------------------------------------


def test_smc_config_defaults():
    cfg = BlackJAXSMCConfig()
    assert cfg.persistent_sampling is True
    assert cfg.temperature_ladder is None
    assert cfg.mcmc_kernel == SMCTPCNConfig()
    assert cfg.flow == SMCFlowConfig()


def test_smc_mcmc_kernel_string_shorthand_selects_defaults():
    cfg = BlackJAXSMCConfig(mcmc_kernel="GRW")
    assert cfg.mcmc_kernel == SMCGRWConfig()
    assert BlackJAXSMCConfig(mcmc_kernel="tpCN").mcmc_kernel == SMCTPCNConfig()


def test_smc_mcmc_kernel_accepts_dicts_and_rejects_unknown_kernels():
    cfg = BlackJAXSMCConfig(mcmc_kernel={"kernel": "GRW", "n_mcmc_steps_per_dim": 5})
    assert cfg.mcmc_kernel == SMCGRWConfig(n_mcmc_steps_per_dim=5)
    with pytest.raises(ValidationError):
        BlackJAXSMCConfig(mcmc_kernel="HMC")
    with pytest.raises(ValidationError):
        # n_mcmc_steps_per_dim belongs to the GRW kernel only.
        BlackJAXSMCConfig(mcmc_kernel={"kernel": "tpCN", "n_mcmc_steps_per_dim": 5})


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, False),
        (False, False),
        (True, SMCFlowConfig()),
        ({"n_epochs": 10}, SMCFlowConfig(n_epochs=10)),
        (SMCFlowConfig(n_layers=2), SMCFlowConfig(n_layers=2)),
    ],
)
def test_smc_flow_resolver(value, expected):
    assert BlackJAXSMCConfig(flow=value).flow == expected


def test_smc_flow_off_survives_a_dump_that_drops_none():
    cfg = BlackJAXSMCConfig(flow=False, mcmc_kernel="GRW")
    dumped = cfg.model_dump(mode="json", exclude_none=True)
    assert dumped["flow"] is False
    assert BlackJAXSMCConfig.model_validate(dumped) == cfg


def test_smc_temperature_ladder_valid():
    cfg = BlackJAXSMCConfig(temperature_ladder=[0.0, 0.5, 1.0])
    assert cfg.temperature_ladder == [0.0, 0.5, 1.0]


def test_smc_temperature_ladder_must_start_at_zero():
    with pytest.raises(ValidationError, match=r"start at 0\.0"):
        BlackJAXSMCConfig(temperature_ladder=[0.1, 0.5, 1.0])


def test_smc_temperature_ladder_must_end_at_one():
    with pytest.raises(ValidationError, match=r"end at 1\.0"):
        BlackJAXSMCConfig(temperature_ladder=[0.0, 0.5, 0.9])


def test_smc_temperature_ladder_must_be_increasing():
    with pytest.raises(ValidationError, match="increasing"):
        BlackJAXSMCConfig(temperature_ladder=[0.0, 0.8, 0.5, 1.0])


def test_smc_temperature_ladder_warns_ess():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        BlackJAXSMCConfig(temperature_ladder=[0.0, 0.5, 1.0], target_ess=5000)
    assert any("ESS" in str(x.message) for x in w)


# ----------------------------------------------------------------------
# B2b: BlackJAXSMCConfig ESS XOR validator
# ----------------------------------------------------------------------


def test_smc_default_ess_fraction():
    cfg = BlackJAXSMCConfig()
    assert cfg.target_ess_fraction == 3.0
    assert cfg.target_ess is None
    assert BlackJAXSMCConfig(persistent_sampling=False).target_ess_fraction == 0.9


def test_smc_ess_fraction_set():
    cfg = BlackJAXSMCConfig(target_ess_fraction=0.3)
    assert cfg.target_ess_fraction == 0.3
    assert cfg.target_ess is None


def test_smc_absolute_ess_set():
    cfg = BlackJAXSMCConfig(target_ess=1000)
    assert cfg.target_ess == 1000
    assert cfg.target_ess_fraction is None


def test_smc_both_ess_raises():
    with pytest.raises(ValidationError, match="exactly one"):
        BlackJAXSMCConfig(target_ess_fraction=0.9, target_ess=1000)


def test_smc_fraction_zero_raises():
    with pytest.raises(ValidationError):
        BlackJAXSMCConfig(target_ess_fraction=0.0)


def test_smc_fraction_above_one_in_persistent_ok():
    cfg = BlackJAXSMCConfig(target_ess_fraction=1.5, persistent_sampling=True)
    assert cfg.target_ess_fraction == 1.5


def test_smc_fraction_above_one_in_tempered_raises():
    with pytest.raises(ValidationError, match=r"1\.0"):
        BlackJAXSMCConfig(target_ess_fraction=1.5, persistent_sampling=False)


def test_smc_absolute_ess_above_n_particles_in_tempered_raises():
    with pytest.raises(ValidationError):
        BlackJAXSMCConfig(target_ess=5000, n_particles=2000, persistent_sampling=False)


def test_smc_absolute_ess_above_n_particles_in_persistent_ok():
    cfg = BlackJAXSMCConfig(target_ess=5000, n_particles=2000, persistent_sampling=True)
    assert cfg.target_ess == 5000


def test_smc_fraction_warns_with_fixed_ladder():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        BlackJAXSMCConfig(temperature_ladder=[0.0, 0.5, 1.0], target_ess_fraction=0.3)
    assert any(
        "target_ess_fraction" in str(x.message) or "ESS" in str(x.message) for x in w
    )


# ----------------------------------------------------------------------
# C: New kernel sub-config features (array step sizes, condition_matrix)
# ----------------------------------------------------------------------


def test_mala_step_size_scalar():
    cfg = FlowMCMALAConfig(step_size=1e-2)
    assert cfg.step_size == 1e-2


def test_mala_step_size_array():
    arr = np.array([1e-2, 2e-2, 3e-2])
    cfg = FlowMCMALAConfig(step_size=arr)
    np.testing.assert_array_equal(cfg.step_size, arr)


def test_grw_step_size_array():
    arr = np.array([5e-3, 1e-2])
    cfg = FlowMCGRWConfig(step_size=arr)
    np.testing.assert_array_equal(cfg.step_size, arr)


def test_hmc_condition_matrix_scalar():
    cfg = FlowMCHMCConfig(condition_matrix=2.0)
    assert cfg.condition_matrix == 2.0


def test_hmc_condition_matrix_array():
    arr = np.array([1.0, 2.0, 0.5])
    cfg = FlowMCHMCConfig(condition_matrix=arr)
    np.testing.assert_array_equal(cfg.condition_matrix, arr)


def test_hmc_defaults():
    cfg = FlowMCHMCConfig()
    assert cfg.step_size == 2e-3
    assert cfg.condition_matrix == 1.0
    assert cfg.n_leapfrog_steps == 10


# ----------------------------------------------------------------------
# D: Config classes no longer have a periodic field
# ----------------------------------------------------------------------


def test_flowmc_config_has_no_periodic_field():
    assert not hasattr(FlowMCConfig(), "periodic")


def test_blackjax_ns_aw_config_has_no_periodic_field():
    assert not hasattr(BlackJAXNSAWConfig(), "periodic")


def test_blackjax_nss_config_has_no_periodic_field():
    assert not hasattr(BlackJAXNSSConfig(), "periodic")


def test_blackjax_smc_config_has_no_periodic_field():
    assert not hasattr(BlackJAXSMCConfig(), "periodic")


def test_blackjax_swig_config_has_no_periodic_field():
    assert not hasattr(BlackJAXSwiGConfig(blocks=[["x"]]), "periodic")


def test_flowmc_config_rejects_periodic_field():
    with pytest.raises(ValidationError):
        FlowMCConfig(periodic={"phase_c": (0.0, 6.28)})


def test_smc_resolve_target_ess_fraction():
    cfg = BlackJAXSMCConfig(target_ess_fraction=0.4)
    assert cfg._resolve_target_ess_fraction() == pytest.approx(0.4)

    cfg2 = BlackJAXSMCConfig(target_ess=1000, n_particles=2000)
    assert cfg2._resolve_target_ess_fraction() == pytest.approx(0.5)


# ----------------------------------------------------------------------
# E: checkpoint_dir / checkpoint_interval validators
# ----------------------------------------------------------------------


def test_checkpoint_dir_accepts_string(tmp_path):
    from pathlib import Path

    cfg = BlackJAXNSAWConfig(checkpoint_dir=str(tmp_path))
    assert cfg.checkpoint_dir == tmp_path
    assert isinstance(cfg.checkpoint_dir, Path)


def test_checkpoint_interval_negative_raises():
    with pytest.raises(ValidationError):
        FlowMCConfig(checkpoint_interval=-1.0)


def test_checkpoint_interval_without_dir_raises():
    with pytest.raises(ValidationError, match="checkpoint_dir must be set"):
        BlackJAXNSAWConfig(checkpoint_interval=600.0)


def test_write_checkpoint_requires_directory():
    cfg = BlackJAXNSAWConfig()
    with pytest.raises(ValueError, match="checkpoint_dir must be set"):
        cfg.write_checkpoint({}, "test")


def test_checkpoint_interval_with_dir_ok(tmp_path):
    cfg = BlackJAXNSAWConfig(checkpoint_dir=tmp_path, checkpoint_interval=600.0)
    assert cfg.checkpoint_dir == tmp_path
    assert cfg.checkpoint_interval == 600.0


# ----------------------------------------------------------------------
# F: configure_jax_cache
# ----------------------------------------------------------------------


def test_configure_jax_cache_sets_dir(tmp_path):
    original = getattr(jax.config, "jax_compilation_cache_dir", None)
    try:
        BlackJAXNSAWConfig(
            checkpoint_dir=tmp_path, checkpoint_interval=60.0
        ).configure_jax_cache()
        assert (tmp_path / "jax_cache").is_dir()
        assert getattr(jax.config, "jax_compilation_cache_dir", None) == str(
            tmp_path / "jax_cache"
        )
    finally:
        jax.config.update("jax_compilation_cache_dir", original)


def test_configure_jax_cache_noop_when_no_dir():
    original = getattr(jax.config, "jax_compilation_cache_dir", None)
    try:
        BlackJAXNSAWConfig().configure_jax_cache()
        assert getattr(jax.config, "jax_compilation_cache_dir", None) == original
    finally:
        jax.config.update("jax_compilation_cache_dir", original)
