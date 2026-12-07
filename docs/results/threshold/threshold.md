Refuse (return `no_answer`) when the best retrieval score is below the threshold.

Caveat: thresholds are calibrated and reported on the same questions, so the numbers are optimistic; re-check on held-out questions before trusting them.

## bm25 (50 answerable, 10 unanswerable)

| threshold | unanswerable refused | answerable wrongly refused |
|---|---|---|
| 7.2024 **<- recommended** | 0% | 0% |
| 8.9520 | 0% | 2% |
| 10.7016 | 10% | 2% |
| 10.8634 *(relaxed)* | 20% | 2% |
| 12.4513 | 30% | 4% |
| 14.2009 | 60% | 10% |
| 15.9505 | 60% | 10% |
| 17.7001 | 80% | 14% |
| 19.4497 | 80% | 24% |
| 21.1993 | 100% | 34% |
| 22.9490 | 100% | 38% |
| 24.6986 | 100% | 42% |
| 26.4482 | 100% | 54% |
| 28.1978 | 100% | 54% |
| 29.9474 | 100% | 58% |
| 31.6970 | 100% | 70% |
| 33.4467 | 100% | 78% |
| 35.1963 | 100% | 80% |
| 36.9459 | 100% | 88% |
| 38.6955 | 100% | 90% |
| 40.4451 | 100% | 92% |
| 42.1947 | 100% | 94% |
| 43.9443 | 100% | 98% |
| 45.6940 | 100% | 98% |
| 47.4436 | 100% | 98% |
| 49.1932 | 100% | 98% |

Recommended (zero false refusals): `7.2024` -> refuses 0% of unanswerable. Relaxed (<=2% false refusals): `10.8634` -> refuses 20% of unanswerable, wrongly refuses 2%.

## vector (50 answerable, 10 unanswerable)

| threshold | unanswerable refused | answerable wrongly refused |
|---|---|---|
| 0.6485 **<- recommended** | 0% | 0% |
| 0.6583 | 0% | 2% |
| 0.6681 | 10% | 2% |
| 0.6712 *(relaxed)* | 10% | 2% |
| 0.6779 | 10% | 4% |
| 0.6877 | 10% | 4% |
| 0.6975 | 20% | 14% |
| 0.7073 | 20% | 20% |
| 0.7171 | 30% | 20% |
| 0.7268 | 40% | 28% |
| 0.7366 | 40% | 32% |
| 0.7464 | 80% | 44% |
| 0.7562 | 90% | 46% |
| 0.7660 | 90% | 48% |
| 0.7758 | 100% | 58% |
| 0.7856 | 100% | 64% |
| 0.7954 | 100% | 66% |
| 0.8052 | 100% | 72% |
| 0.8150 | 100% | 74% |
| 0.8247 | 100% | 76% |
| 0.8345 | 100% | 78% |
| 0.8443 | 100% | 84% |
| 0.8541 | 100% | 88% |
| 0.8639 | 100% | 94% |
| 0.8737 | 100% | 94% |
| 0.8835 | 100% | 98% |

Recommended (zero false refusals): `0.6485` -> refuses 0% of unanswerable. Relaxed (<=2% false refusals): `0.6712` -> refuses 10% of unanswerable, wrongly refuses 2%.

## hybrid (50 answerable, 10 unanswerable)

| threshold | unanswerable refused | answerable wrongly refused |
|---|---|---|
| 0.0261 | 0% | 0% |
| 0.0264 | 10% | 0% |
| 0.0267 | 10% | 0% |
| 0.0269 | 10% | 0% |
| 0.0272 | 10% | 0% |
| 0.0275 | 20% | 0% |
| 0.0278 | 20% | 0% |
| 0.0281 | 30% | 0% |
| 0.0283 | 40% | 0% |
| 0.0286 | 40% | 0% |
| 0.0287 **<- recommended** | 40% | 0% |
| 0.0289 | 40% | 2% |
| 0.0292 | 40% | 2% |
| 0.0292 *(relaxed)* | 40% | 2% |
| 0.0294 | 50% | 4% |
| 0.0297 | 50% | 4% |
| 0.0300 | 60% | 4% |
| 0.0303 | 60% | 6% |
| 0.0306 | 60% | 10% |
| 0.0308 | 60% | 10% |
| 0.0311 | 60% | 12% |
| 0.0314 | 60% | 12% |
| 0.0317 | 70% | 18% |
| 0.0320 | 80% | 26% |
| 0.0322 | 90% | 28% |
| 0.0325 | 90% | 34% |
| 0.0328 | 100% | 58% |

Recommended (zero false refusals): `0.0287` -> refuses 40% of unanswerable. Relaxed (<=2% false refusals): `0.0292` -> refuses 40% of unanswerable, wrongly refuses 2%.

## hybrid_rerank (50 answerable, 10 unanswerable)

| threshold | unanswerable refused | answerable wrongly refused |
|---|---|---|
| -11.1410 | 0% | 0% |
| -10.2971 | 10% | 0% |
| -9.4531 | 10% | 0% |
| -8.6092 | 10% | 0% |
| -7.7652 | 10% | 0% |
| -6.9213 | 10% | 0% |
| -6.9166 **<- recommended** | 10% | 0% |
| -6.7523 *(relaxed)* | 10% | 2% |
| -6.0773 | 10% | 6% |
| -5.2334 | 10% | 10% |
| -4.3894 | 10% | 10% |
| -3.5454 | 20% | 16% |
| -2.7015 | 30% | 18% |
| -1.8575 | 40% | 20% |
| -1.0136 | 60% | 24% |
| -0.1696 | 60% | 26% |
| 0.6743 | 80% | 26% |
| 1.5183 | 90% | 32% |
| 2.3623 | 90% | 36% |
| 3.2062 | 90% | 44% |
| 4.0502 | 100% | 52% |
| 4.8941 | 100% | 56% |
| 5.7381 | 100% | 66% |
| 6.5820 | 100% | 76% |
| 7.4260 | 100% | 92% |
| 8.2700 | 100% | 94% |
| 9.1139 | 100% | 98% |

Recommended (zero false refusals): `-6.9166` -> refuses 10% of unanswerable. Relaxed (<=2% false refusals): `-6.7523` -> refuses 10% of unanswerable, wrongly refuses 2%.
