"""Rebuild every table, figure and text number of the paper from the result files.

    python -m analysis.make_paper

Reads results/ and results_stress/ (override with $RESULTS and $RESULTS_STRESS) and writes into figures/
(override with $FIGOUT). The text numbers are printed by analysis.paper_numbers.
"""
import os
from analysis import tables, fig_bars, fig_time

os.makedirs(tables.OUT, exist_ok=True)
tables.table()
tables.table_pickplace()
tables.table_stress()
fig_bars.fig_main()
fig_bars.fig_sensitivity()
fig_time.fig_tracking_all("inertia")
main_results = tables.RESULTS
tables.RESULTS = tables.RESULTS_STRESS          # fig_supervisor shows the stress test
fig_time.fig_supervisor("friction")
tables.RESULTS = main_results
from analysis import fig_plant                   # noqa: E402,F401  (draws on import)
