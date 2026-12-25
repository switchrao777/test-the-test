-- How often does a plain correlation test "find" a link between one individual's signal and another's outcome?
-- Every signal is joined with everybody's outcomes at the same time into the recording. A correlation counts as
-- a finding when it passes the textbook 5% level for independent samples. For two different people every finding
-- is a false alarm.
WITH pairs AS (
  SELECT
    a.recording, a.outcome_name, a.session AS signal_from, b.session AS outcome_from, a.feature,
    a.person = b.person AS same_person,
    COUNT(*) AS n,
    CORR(a.signal, b.outcome) AS r
  FROM impossible_pairs.events AS a
  JOIN impossible_pairs.events AS b
    ON a.recording = b.recording AND a.outcome_name = b.outcome_name AND a.slot = b.slot AND a.feature = b.feature
  WHERE a.person != b.person OR a.session = b.session
  GROUP BY 1, 2, 3, 4, 5, 6
  HAVING COUNT(*) >= 50
)
SELECT
  recording, outcome_name, same_person,
  COUNT(*) AS correlations,
  ROUND(100 * AVG(CASE WHEN ABS(r) > 1.96 / SQRT(n) THEN 1 ELSE 0 END), 1) AS percent_called_significant
FROM pairs
WHERE r IS NOT NULL
GROUP BY 1, 2, 3
ORDER BY 1, 2, 3;
