# Maintaining the public repository

Run the test suite from the repository root before publishing changes:

```sh
python -m pip install -e ".[test]"
python -m pytest -q tests
```

The repository ships synthetic packaging examples and attributed public car-parts data. Keep private datasets, pilot reviews and generated runs in local storage. The `outputs/` and `data/private/` directories are ignored by Git. Inspect staged filenames and changes before publishing.

When changing model behavior, rerun the affected demos, including any README numbers, notebook charts or animations derived from them. The [full public replay](docs/car-parts-replay/README.md) documents its input checksum and reproduction command. The two planning animations come from `python scripts/render_planning_stories.py`.

Public data retains its [source attribution](docs/public-data.md). Include the methods, target dates and denominator alongside any new performance claim.
