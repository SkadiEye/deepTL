# deepTL 1.0.0.9002 (local development build)

* Survival ensembles now rank smaller OOB negative partial log-likelihoods ahead
  of larger losses, including proportion-based overrides.
* Automatic ensemble-size selection evaluates all fitting observations and
  supports a single candidate/model while preserving the minimum retained count.
* Both survival filtering scores use per-event Breslow loss with inclusive tied
  risk sets and stable log-scale accumulation. Event-free evaluation sets fail
  explicitly instead of receiving zero loss.
* Equal OOB-loss cutoffs retain all tied networks; equal candidate training losses
  favor larger ensembles. Existing proportion-threshold rounding is preserved.
* Added deterministic filtering/loss regression tests. Individual network training,
  bootstrap sampling, RNG calls, non-survival filtering and risk-score centering
  are unchanged.
