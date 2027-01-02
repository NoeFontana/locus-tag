# Boards

Board definitions, estimators, and result types for AprilGrid and ChArUco calibration targets. Board constructors validate marker counts against the chosen `TagFamily` and raise `ValueError` if the dictionary is too small.

For the underlying solver, see [Board-level pose estimation](../explanation/algorithms.md#6-board-level-pose-estimation).

::: locus.AprilGrid
    options:
        filters: ["!^_", "^__new__$"]

::: locus.CharucoBoard
    options:
        filters: ["!^_", "^__new__$"]

::: locus.BoardEstimator

::: locus.BoardEstimateResult

::: locus.CharucoRefiner

::: locus.CharucoEstimateResult

::: locus.CharucoTelemetryResult
