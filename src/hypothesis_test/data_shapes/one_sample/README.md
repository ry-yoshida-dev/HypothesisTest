# one_sample

## Overview

Tests of one sample, or of the differences of paired samples.

## Components

| Component | Description |
|-----------|-------------|
| [test.py](./test.py) | `OneSampleTest`, the abstract test, which validates the data and handles undefined cases. |
| [method.py](./method.py) | `OneSampleMethod`, the names of the concrete tests in config sections. |
| [method_config.py](./method_config.py) | `OneSampleMethodConfig`, a method and its options as written in a config section. |
| [methods/](./methods/README.md) | Concrete `OneSampleTest`s. |
