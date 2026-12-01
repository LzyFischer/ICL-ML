## labels

| task          | model_short   | cond      |   mean |     std |   min |   max |   count |
|:--------------|:--------------|:----------|-------:|--------:|------:|------:|--------:|
| hotpotqa      | Qwen3.5-2B    | gold      |  0.463 |   0.016 | 0.442 | 0.482 |       5 |
| hotpotqa      | Qwen3.5-2B    | random    |  0.442 |   0.007 | 0.434 | 0.454 |       5 |
| hotpotqa      | Qwen3.5-2B    | zero-shot |  0.446 | nan     | 0.446 | 0.446 |       1 |
| hotpotqa_gold | Qwen3.5-2B    | gold      |  0.565 |   0.019 | 0.542 | 0.592 |       5 |
| hotpotqa_gold | Qwen3.5-2B    | random    |  0.534 |   0.011 | 0.522 | 0.548 |       5 |
| hotpotqa_gold | Qwen3.5-2B    | zero-shot |  0.564 | nan     | 0.564 | 0.564 |       1 |

## order

| task          | model_short   |   demo_seed |   mean |   std |   min |   max |   count |
|:--------------|:--------------|------------:|-------:|------:|------:|------:|--------:|
| hotpotqa      | Qwen3.5-2B    |           0 |  0.479 | 0.007 | 0.470 | 0.494 |      10 |
| hotpotqa      | Qwen3.5-2B    |           1 |  0.457 | 0.005 | 0.450 | 0.464 |      10 |
| hotpotqa      | Qwen3.5-2B    |           2 |  0.471 | 0.004 | 0.466 | 0.476 |      10 |
| hotpotqa_gold | Qwen3.5-2B    |           0 |  0.588 | 0.008 | 0.572 | 0.600 |      10 |
| hotpotqa_gold | Qwen3.5-2B    |           1 |  0.551 | 0.005 | 0.546 | 0.560 |      10 |
| hotpotqa_gold | Qwen3.5-2B    |           2 |  0.562 | 0.007 | 0.550 | 0.570 |      10 |

## shots

| task          | model_short   |   k |   mean |     std |   min |   max |   count |
|:--------------|:--------------|----:|-------:|--------:|------:|------:|--------:|
| hotpotqa      | Qwen3.5-2B    |   0 |  0.446 | nan     | 0.446 | 0.446 |       1 |
| hotpotqa      | Qwen3.5-2B    |   1 |  0.458 |   0.017 | 0.444 | 0.480 |       5 |
| hotpotqa      | Qwen3.5-2B    |   2 |  0.465 |   0.021 | 0.438 | 0.494 |       5 |
| hotpotqa      | Qwen3.5-2B    |   4 |  0.471 |   0.017 | 0.448 | 0.494 |       5 |
| hotpotqa      | Qwen3.5-2B    |   8 |  0.463 |   0.016 | 0.442 | 0.482 |       5 |
| hotpotqa      | Qwen3.5-2B    |  16 |  0.467 |   0.008 | 0.460 | 0.480 |       5 |
| hotpotqa      | Qwen3.5-2B    |  32 |  0.464 |   0.012 | 0.450 | 0.482 |       5 |
| hotpotqa_gold | Qwen3.5-2B    |   0 |  0.564 | nan     | 0.564 | 0.564 |       1 |
| hotpotqa_gold | Qwen3.5-2B    |   1 |  0.553 |   0.012 | 0.538 | 0.566 |       5 |
| hotpotqa_gold | Qwen3.5-2B    |   2 |  0.568 |   0.030 | 0.532 | 0.602 |       5 |
| hotpotqa_gold | Qwen3.5-2B    |   4 |  0.567 |   0.017 | 0.544 | 0.586 |       5 |
| hotpotqa_gold | Qwen3.5-2B    |   8 |  0.566 |   0.019 | 0.544 | 0.592 |       5 |
| hotpotqa_gold | Qwen3.5-2B    |  16 |  0.570 |   0.010 | 0.562 | 0.588 |       5 |
| hotpotqa_gold | Qwen3.5-2B    |  32 |  0.580 |   0.010 | 0.570 | 0.596 |       5 |
