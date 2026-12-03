"""Inspect the aligned rule labels and state which stages may be analyzed."""
from .preprocessing import stage_counts


def summarize(ctx):
    return stage_counts(ctx)
