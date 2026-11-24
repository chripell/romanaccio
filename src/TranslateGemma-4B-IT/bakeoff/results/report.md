# Translation bake-off

- samples: 120
- pairs: en-cs, en-de, en-fr, en-zh
- sacrebleu 2.6.0, python 3.14.10

| system | pair | BLEU | chrF | n | s/sentence | tokenize |
|---|---|---:|---:|---:|---:|---|
| translategemma-4b | en-cs | 21.50 | 50.85 | 30 | 0.30 | 13a |
| translategemma-4b | en-de | 28.84 | 59.97 | 30 | 0.30 | 13a |
| translategemma-4b | en-fr | 36.00 | 63.45 | 30 | 0.30 | 13a |
| translategemma-4b | en-zh | 34.24 | 30.41 | 30 | 0.30 | zh |
| nllb-200-600m | en-cs | 21.66 | 51.63 | 30 | 0.05 | 13a |
| nllb-200-600m | en-de | 33.01 | 60.87 | 30 | 0.05 | 13a |
| nllb-200-600m | en-fr | 38.45 | 62.48 | 30 | 0.05 | 13a |
| nllb-200-600m | en-zh | 20.57 | 20.06 | 30 | 0.05 | zh |
| lfm3-1.7b-roma | en-cs | 4.82 | 36.21 | 30 | 5.43 | 13a |
| lfm3-1.7b-roma | en-de | 34.39 | 63.29 | 30 | 5.43 | 13a |
| lfm3-1.7b-roma | en-fr | 30.04 | 61.88 | 30 | 5.43 | 13a |
| lfm3-1.7b-roma | en-zh | 26.74 | 24.86 | 30 | 5.43 | zh |
| lfm2.5-8b-a1b-roma | en-cs | 2.92 | 30.32 | 30 | 6.14 | 13a |
| lfm2.5-8b-a1b-roma | en-de | 32.28 | 62.12 | 30 | 6.14 | 13a |
| lfm2.5-8b-a1b-roma | en-fr | 34.40 | 61.66 | 30 | 6.14 | 13a |
| lfm2.5-8b-a1b-roma | en-zh | 17.32 | 22.16 | 30 | 6.14 | zh |

## Caveats recorded by the harness

- translategemma-4b: multimodal checkpoint; vision tower loaded but unused for text

Small samples are noisy: with n≈30 per pair, a BLEU gap under ~2 points is not
evidence of a quality difference. Read chrF alongside BLEU, and read the timings.
