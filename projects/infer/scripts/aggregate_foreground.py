# ruff: noqa: F821
"""Merge groups' foregrounds into one foreground: a population's groups', or
for R&P every group's.

Executed via the snakemake `script:` directive.
The `snakemake` object is injected by snakemake.
"""

import json
import sys

from ledger.events import EventSet
from ledger.families import FAMILIES, read_waveform_type

sys.stdout = sys.stderr = open(snakemake.log[0], "w", buffering=1)

# R&P foregrounds are plain EventSets, not recovered injection sets.
# Otherwise the waveform family stored in the first group's foreground
# file decides the class. Every group of a population has the same family.
foreground_cls = (
    EventSet
    if snakemake.params.analysis_type == "rnp"
    else FAMILIES[read_waveform_type(snakemake.input.foreground[0])].recovered
)

# The groups' row counts from their metadata, which saves opening every
# group file an extra time to count them.
length = 0
for fname in snakemake.input.metadata:
    with open(fname) as f:
        length += json.load(f)["foreground"]

# Keep the group files, which are aggregate_foreground's declared inputs.
foreground_cls.aggregate(
    snakemake.input.foreground,
    snakemake.output.foreground,
    clean=False,
    length=length,
)
