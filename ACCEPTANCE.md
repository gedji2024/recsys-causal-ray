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
None at the time of writing.
