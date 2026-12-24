# zchem

Cheminformatics toolkit written in Zig: a library, a command line tool, and
bindings for C, Python, WebAssembly and PostgreSQL. It covers what RDKit is
commonly used for, with RDKit as the reference and test oracle; where the two
differ on purpose, the difference is [documented](docs/rdkit-differences.md).

> Status: 0.3.0. Interfaces may still change.

Tested on macOS (arm64) and Linux (aarch64, x86_64), where the same input
gives the same bytes of output. Windows builds but has not been run, apart
from the Python wheel.

## Quick start

Python (PyPI):

```bash
pip install zchem
```

CLI from source (requires Zig 0.17 and nothing else):

```bash
zig build -Doptimize=ReleaseFast
echo 'OC(=O)[C@H](C)N alanine' | zig-out/bin/zchem canon
# C[C@H](N)C(=O)O alanine
```

`zchem --help` lists every command.

## Documentation

- [Getting started](docs/guide/getting-started.md): build options, first commands, use from a Zig project
- [User guide](docs/guide/README.md): task-oriented pages with tested examples
- [Features](docs/features.md): what zchem covers
- [Validation](docs/validation.md) and [performance](docs/performance.md)
- Bindings: [C and Python](docs/guide/bindings.md), [WebAssembly](web/README.md), [PostgreSQL](pg/README.md)
- [All documentation](docs/README.md)

## License

MIT. Parts are derived from RDKit (BSD-3-Clause) and other projects; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
