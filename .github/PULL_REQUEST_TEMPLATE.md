## Summary

## Test plan
- [ ] `uv run pytest`
- [ ] `uv run --with ruff ruff check src tests` and `ruff format --check src tests`
- [ ] Changes to `image/score.py` bump `MACHINE_VERSION` if they change what it accepts or how it counts
