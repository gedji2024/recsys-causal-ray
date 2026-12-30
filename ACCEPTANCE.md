# Acceptance criteria

Written and committed before any test-period, on-policy reference, or held-out number was
computed. Changes after that point must be listed under "Amendments".

## A1. Recommender (MovieLens 1M, global time split 80/10/10)
- Positive = rating >= 4. History and targets are both positives. Full ranking over items
  known at training time, items already in the history are masked.
- Hyper-parameters, including number of epochs, are chosen on validation NDCG@10 only, with
  the same number of trials for matrix factorisation and for the sequential model.
- The test period is scored once, after refitting on train + validation.
- The sequential model is called better only if the lower bound of the 95% paired user-level
  bootstrap interval of the NDCG@10 difference against the best baseline (best on
  validation) is above 0. The model score is the mean over 3 seeds.

## A2. Off-policy evaluation (Open Bandit Dataset, men and women campaigns)
- Reference = mean click rate of the evaluation policy in its own randomised arm.
- An estimator passes a setting if (a) absolute relative error <= 10% and (b) the 95%
  interval of (estimate - reference), including the noise of both logs, contains 0.
- Directions: Random -> BTS (good overlap) and BTS -> Random (poor overlap). Both reported.

## A3. Ray
- Ray "helps" on a step if its median wall time over at least 3 repeats is <= 0.8 times that
  of the best simple single-process version on the same 4 cores. Start-up is reported apart.

## A4. Serving
- All servers run the same ONNX file with the same thread budget and the same requests.
  Top-10 lists must be identical and scores within 1e-4 before latency is compared.
- Reported: p50/p95/p99, throughput, error count, at fixed closed-loop concurrency, 3 repeats.

## B. PPO on a very small language model
- Loss, gradient and GAE must match TorchRL on fixed float64 tensors within 1e-8, and a
  hand-computed example.
- 5 seeds. Metric = strict exact-match accuracy on held-out prompts, greedy decoding.
- PPO "learns" if the 95% t-interval over seeds of (after - before) is above 0 and the mean
  gain is at least 5 points.
- PPO "beats" a supervised baseline given the same CPU wall time only if the paired 95%
  t-interval over seeds of the difference is above 0.
- Reward gaming is declared if (mean training reward definition applied to held-out outputs)
  minus (strict accuracy) exceeds 5 points.

## Amendments
1. Off-policy evaluation, after the first run had shown the reference values (first output kept in
   `results/ope_first_run.json`):
   - the logistic outcome model had stopped at scikit-learn's default tolerance, before converging,
     because click rates are tiny; the tolerance was lowered to 1e-9. This changes the two
     "logistic" rows;
   - a row called "wrong propensity" used item frequencies, which turned out to be a good
     propensity; it was renamed, and a really wrong one (uniform logging assumed) was added;
   - the policy reconstruction table was added to look for the cause of the failures. It is
     exploratory and does not change any pass or fail.
2. PPO, before any held-out test number: "same CPU wall time" is implemented as the same process
   CPU time on one thread, so that several runs can share the machine.
3. Serving, after a first full run: Triton gzips its replies when the client accepts it and the other
   servers do not. The client now asks for uncompressed replies and the whole benchmark was run
   again. The first run is kept in `evidence/serving_first_run_gzip_allowed.json`.
4. Ray: the benchmark also compares Ray Tune with a standard-library process pool. The written
   criterion (single process) is kept; the harder comparison is reported next to it.
5. PPO: the machine was suspended for more than nine hours while four seed-0 test runs (`sft_gold`,
   `sft_warm`, `best_of`, `ppo_lax`) were in progress. The CPU clock counted the pause, so they stopped
   early (about 34,800 "CPU seconds" recorded for a budget of 600). They are excluded for that reason,
   kept in `evidence/ppo_interrupted_runs/`, and were run again with the same seed and settings.
   `run_ppo.py` now rejects such runs. The five `ppo_strict` runs had finished before the pause.
6. PPO, stopped at 13 of 25 runs for lack of time. Only `ppo_strict` has 5 seeds. "PPO beats" and the
   gaming check of `ppo_lax` are therefore not evaluated, whatever the two finished seeds suggest.
