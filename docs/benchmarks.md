# Benchmark methodology

The application displays the saved fast report, live smoke report, and structured-data report from `benchmarks/results`. CSV and JSON export serve the same source files used by the dashboard.

The Phase 4 corpus contains 60 reproducible synthetic cases. The 22 development cases include the live smoke set. The 38 held-out cases are reported separately. Fast variants compare raw evidence, text optimization, text-image optimization, fixed multimodal optimization, and adaptive multimodal optimization. Five ablations disable individual adaptive components. The evaluator rotates variants using a seeded case order after warm-up. JSON checkpoints support resuming a run, and CSV mirrors the saved rows.

Evidence precision and recall compare retained identifiers with known relevant identifiers. Answer scoring uses expected answer groups and numerical mentions. Estimated context counts use the reference tokenizer. Actual prompt and output token counts are provider measurements and appear only in live results. The optimizer and model latencies are separate from total time. Median and p95 summaries are available as permitted by the sample count.

These results describe synthetic workflows. Arbitrary application uploads have no validated ground truth, so the analytics page displays evidence flow, costs, and budget compliance without assigning an accuracy score.

```powershell
python -m benchmarks.adaptive_benchmark --mode full --split evaluation --output benchmarks/results/adaptive_full
```

Use `--case-id`, `--case-count`, or repeated `--variant` to limit scope. Repeat the same command with `--resume` after interruption. The full held-out run can take hours on a CPU.
