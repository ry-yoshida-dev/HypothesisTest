# two_sample

## Overview

Tests of two independent samples.

## Components

| Component | Description |
|-----------|-------------|
| [test.py](./test.py) | `TwoSampleTest`, the abstract test, which validates the data and handles undefined cases. |
| [method.py](./method.py) | `TwoSampleMethod`, the names of the concrete tests in config sections. |
| [method_config.py](./method_config.py) | `TwoSampleMethodConfig`, a method and its options as written in a config section. |
| [methods/](./methods/README.md) | Concrete `TwoSampleTest`s. |
