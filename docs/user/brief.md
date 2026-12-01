# Start a generated map with a brief

A brief is a small YAML file. It tells the generator what map to make.

## Make one

```
mapgen brief new --seed 7 --out brief.yaml
```

Without `--out`, the command prints the brief. The same seed always gives the same file. Seeds go from 1 to 2147483647.

The seed sets the stage count, the size and whether the map has a cache. Any 12 seeds in a row give every combination of 3, 4 or 5 stages, small or medium size, and with or without a cache. The seed also picks the cache positions and the theme. The last stage is always a capture.

## The format

```
brief: {version: 1}
name: harbor_run
seed: 7
stages: 4
objectives: [capture, cache, capture, capture]
size: medium
theme: harbor
```

- `brief`: must be `{version: 1}`.
- `name`: optional. Use only `a-z`, `0-9` and `_`. The default is `gen` and the seed with four digits, for example `gen0007`. The map file is `mg_<name>_coop`.
- `seed`: a whole number from 1 to 2147483647.
- `stages`: 3, 4 or 5.
- `objectives`: one entry for each stage, `capture` or `cache`. The last entry must be `capture`.
- `size`: `small` (up to 3072 by 3072 units) or `medium` (up to 6144 by 6144 units).
- `theme`: optional. One word from the list in `src/mapgen/generate/brief.py`.

Any other key, or a value outside these rules, is an error with a message that names the field.
