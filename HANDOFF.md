# Offline Windows demo

The full evaluation is complete. The 13.66 GB Windows x64 demo is in `IR-Demo-Windows.zip` (Git-ignored). Extract it and double-click `Start Demo.cmd`. Python, CPU models, indexes and photos are bundled.

**Keep the ZIP.** The standalone Windows builder is missing. `scripts/makezip.py` creates project archives and excludes packaging scripts. It cannot recreate the portable runtime.

## Verification

- `python -m pytest tests/test_makezip.py -q --basetemp=dist/ziptests719 -p no:cacheprovider` passed all 4 tests.
- The original extraction passed offline inference for all three models and returned 10 results per search mode. After the launcher change, only the archive layout and compiled module imports were verified.

**Next step** — Test the revised ZIP on a disconnected Windows PC. Launch it and try both search modes.
