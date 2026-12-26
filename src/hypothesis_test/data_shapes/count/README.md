# count

## Overview

Tests of categorical data summarized as frequencies.

## Components

| Component | Description |
|-----------|-------------|
| [test.py](./test.py) | `CountTest`, the abstract test, which validates the data and handles undefined cases. |
| [method.py](./method.py) | `CountMethod`, the names of the concrete tests in config sections. |
| [method_config.py](./method_config.py) | `CountMethodConfig`, a method and its options as written in a config section. |
| [methods/](./methods/README.md) | Concrete `CountTest`s. |
