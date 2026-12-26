from dataclasses import dataclass
from enum import Enum
from importlib.resources import files
from importlib.resources.abc import Traversable

import pytest
from dataclass_initializer import DataclassInitializer
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from hypothesis_test import (
    Alternative,
    CountMethod,
    CountMethodConfig,
    CountTest,
    MannWhitneyU,
    MultiSampleMethod,
    MultiSampleMethodConfig,
    MultiSampleTest,
    OneSampleMethod,
    OneSampleMethodConfig,
    OneSampleTest,
    TwoSampleMethod,
    TwoSampleMethodConfig,
    TwoSampleT,
    TwoSampleTest,
)

_CONFIG: Traversable = files("hypothesis_test") / "config"


@dataclass(frozen=True)
class _Shape:
    name: str
    method_type: type[Enum]
    config_type: type[
        OneSampleMethodConfig | TwoSampleMethodConfig | MultiSampleMethodConfig | CountMethodConfig
    ]
    test_type: type[OneSampleTest | TwoSampleTest | MultiSampleTest | CountTest]


_SHAPES: list[_Shape] = [
    _Shape("one_sample", OneSampleMethod, OneSampleMethodConfig, OneSampleTest),
    _Shape("two_sample", TwoSampleMethod, TwoSampleMethodConfig, TwoSampleTest),
    _Shape("multi_sample", MultiSampleMethod, MultiSampleMethodConfig, MultiSampleTest),
    _Shape("count", CountMethod, CountMethodConfig, CountTest),
]


def _presets(shape: _Shape) -> list[Traversable]:
    return [
        preset
        for family in (_CONFIG / shape.name).iterdir()
        if family.is_dir()
        for preset in family.iterdir()
        if preset.name.endswith(".yaml")
    ]


def _load(preset: Traversable) -> DictConfig:
    cfg = OmegaConf.create(preset.read_text())
    assert isinstance(cfg, DictConfig)
    return cfg


@pytest.mark.parametrize("shape", _SHAPES, ids=[shape.name for shape in _SHAPES])
def test_presets_cover_every_method_once(shape: _Shape) -> None:
    methods = [_load(preset)["method"] for preset in _presets(shape)]
    assert sorted(methods) == sorted(str(method.value) for method in shape.method_type)


@pytest.mark.parametrize("shape", _SHAPES, ids=[shape.name for shape in _SHAPES])
def test_presets_hold_the_defaults(shape: _Shape) -> None:
    for preset in _presets(shape):
        config = DataclassInitializer.build(shape.config_type, _load(preset))
        test = config.build_test()
        assert isinstance(test, shape.test_type)
        assert test == type(test)()


def test_preset_folders_hold_the_test_modules() -> None:
    # Presets mirror data_shapes/<shape>/methods/<family>/<test>/test.py.
    for shape in _SHAPES:
        for preset in _presets(shape):
            config = DataclassInitializer.build(shape.config_type, _load(preset))
            module: str = type(config.build_test()).__module__
            family, name = module.split(".")[-3:-1]
            assert preset.name == f"{name}.yaml"
            assert f"/{shape.name}/{family}/" in str(preset)


def test_section_inside_an_application_config() -> None:
    cfg = OmegaConf.create(
        {"comparison": {"method": "MannWhitneyU", "parameters": {"alternative": "greater"}}}
    )
    config = DictConfigHandler(cfg).build_dataclass(TwoSampleMethodConfig, "comparison")
    assert config.method is TwoSampleMethod.MANN_WHITNEY_U
    assert config.build_test() == MannWhitneyU(alternative=Alternative.GREATER)


def test_missing_parameters_take_the_defaults() -> None:
    config = DataclassInitializer.build(TwoSampleMethodConfig, {"method": "T"})
    assert config.build_test() == TwoSampleT()


def test_configs_are_equal_when_they_build_equal_tests() -> None:
    explicit = TwoSampleMethodConfig(TwoSampleMethod.T, {"is_variance_equal": False})
    assert explicit == TwoSampleMethodConfig(TwoSampleMethod.T)
    assert hash(explicit) == hash(TwoSampleMethodConfig(TwoSampleMethod.T))
    assert explicit != TwoSampleMethodConfig(TwoSampleMethod.T, {"is_variance_equal": True})


def test_invalid_configs_are_rejected() -> None:
    with pytest.raises(ValueError):
        DataclassInitializer.build(TwoSampleMethodConfig, {"method": "Unknown"})
    with pytest.raises(ValueError):
        TwoSampleMethodConfig(TwoSampleMethod.T, {"unknown": 1.0})
    with pytest.raises(ValueError):
        TwoSampleMethodConfig(TwoSampleMethod.T, {"confidence_level": 1.5})
    with pytest.raises(TypeError):
        TwoSampleMethodConfig(TwoSampleMethod.T, {"alternative": 1.0})


def test_a_method_registers_one_test() -> None:
    with pytest.raises(TypeError, match="already has a test"):

        class _Duplicate(TwoSampleTest, method=TwoSampleMethod.T):
            pass

        _ = _Duplicate
    assert TwoSampleTest.type_of(TwoSampleMethod.T) is TwoSampleT
