"""Same development training and architecture as the registered search policy family."""

from .search import audit, build, names, task

__all__ = ["audit", "build", "fixed", "names", "task"]


def fixed(development):
    from .search import fixed as prior

    base = prior(development)
    base["methods"].extend(("bag", "beam_bag"))
    base["bag"] = "unmatched ordered subtrees (with multiplicity), then ordered distance"
    return base
