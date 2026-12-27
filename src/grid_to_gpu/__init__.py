"""Grid to GPU: where should a hyperscaler build its next AI training campus?"""

from importlib import import_module

STEPS = ("loaders.eia", "loaders.lbnl", "loaders.fema", "loaders.aqueduct", "loaders.reference", "scorecard", "costs",
         "cashflow", "montecarlo", "recommend", "memo", "deck", "readme")


def main() -> None:
    """Run everything in order: download the data, run the models, write the documents."""
    for step in STEPS:
        print(f"\n=== {step}")
        import_module(f"grid_to_gpu.{step}").main()
