# Decisive NFE=1 experiment

Question: does EB2-FM beat (1) SeqGuide and (2) simply refitting the output layer, on one identical frozen backbone?

Design: 6 arms (`euler`, `seqguide`, `readout`, `readout_guide`, `eb2`, `eb2_guide`) x 3 LIBERO suites x 10 tasks x 50 init states = 9000 episodes.

- One checksum-verified backbone per suite. Only 5,047-parameter heads are trained, with 3 seeds.
- `readout` matches EB2 in parameters, batches, noise, optimizer, clipping and sampler. Only the regression target differs (flow-matching residual vs midpoint shift).
- All arms share the init state and flow noise for each episode. Head seeds rotate over init states.
- Success is fixed in `protocol.py`: `eb2_guide` must beat **both** `seqguide` and `readout_guide` (two-sided exact McNemar p < 0.05 and bootstrap CI above 0).
- `analyze.py` shows no comparisons until all 9000 episodes exist. Editing the protocol, `run.py`, `eb2_fm.py` or `chunk_guide.py` changes the hash, and old results are then refused.

Run from the repository root with the `vtvfm` environment:

    python decisive/run.py train
    python decisive/run.py eval --suite libero_spatial     # one process per suite can run in parallel
    python decisive/run.py eval --suite libero_goal
    python decisive/run.py eval --suite libero_object
    python decisive/analyze.py

Re-running a command resumes it. Do not run the same suite and shard twice at once. To split a suite, use `--n-shards K --shard i`.

Checks: `python -m pytest decisive` and `python -m decisive.smoke_equivalence`.

Limits: each suite has one backbone checkpoint, so results do not cover backbone training variance. Head-seed variation is reported per seed, not modelled in the p-values.
