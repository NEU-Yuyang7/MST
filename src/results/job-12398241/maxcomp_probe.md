# Is `t` large enough to contract the giant component?

Generated: 2026-12-04 11:12:11

`t` is the per-super-step Boruvka round count, `ceil((log2 n)^(2/3))`. A super-step is counted as having contracted the giant component when the largest component holds at least 99% of n; the rest is always stragglers.

Timings are from the uninstrumented binary, 10 in-process repeats with the first discarded. `min` is quoted alongside the mean because it is the estimate least contaminated by interference — noise only ever adds.


## logn_300k — n = 300,000, m = 3,783,461, default t = 7

Super-step 1 left the giant component incomplete in **8 of 20** instances.

| seed | C after 1 | largest after 1 | % of n | M entering 2 | carry | contracted | t needed |
|---|---:|---:|---:|---:|---:|---|---:|
| 42 | 76 | 299,925 | 99.97% | 672 | 0 | yes | — |
| 43 | 63 | 235,994 | 78.66% | 422,098 | 1 | **no** | 8 |
| 44 | 72 | 274,561 | 91.52% | 195,625 | 1 | **no** | 8 |
| 45 | 64 | 299,937 | 99.98% | 522 | 0 | yes | — |
| 46 | 64 | 299,937 | 99.98% | 510 | 0 | yes | — |
| 47 | 71 | 299,930 | 99.98% | 584 | 0 | yes | — |
| 48 | 66 | 299,935 | 99.98% | 542 | 0 | yes | — |
| 49 | 83 | 299,918 | 99.97% | 686 | 0 | yes | — |
| 50 | 76 | 189,389 | 63.13% | 586,897 | 1 | **no** | 8 |
| 51 | 77 | 177,999 | 59.33% | 610,041 | 1 | **no** | 8 |
| 52 | 82 | 299,919 | 99.97% | 717 | 0 | yes | — |
| 53 | 60 | 299,941 | 99.98% | 507 | 0 | yes | — |
| 54 | 66 | 299,935 | 99.98% | 593 | 0 | yes | — |
| 55 | 69 | 196,014 | 65.34% | 572,066 | 1 | **no** | 8 |
| 56 | 68 | 299,932 | 99.98% | 554 | 0 | yes | — |
| 57 | 85 | 160,716 | 53.57% | 627,255 | 1 | **no** | 8 |
| 58 | 69 | 299,932 | 99.98% | 547 | 0 | yes | — |
| 59 | 80 | 173,072 | 57.69% | 616,870 | 1 | **no** | 8 |
| 60 | 73 | 299,927 | 99.98% | 647 | 0 | yes | — |
| 61 | 74 | 257,369 | 85.79% | 307,747 | 1 | **no** | 8 |

Raising t for the 8 incomplete instances:

| seed | t | largest after 1 | % of n | M entering 2 |
|---|---:|---:|---:|---:|
| 43 | 8 | 299,939 | 99.98% | 507 |
| 44 | 8 | 299,930 | 99.98% | 567 |
| 50 | 8 | 299,926 | 99.98% | 625 |
| 51 | 8 | 299,925 | 99.97% | 591 |
| 55 | 8 | 299,933 | 99.98% | 552 |
| 57 | 8 | 299,917 | 99.97% | 678 |
| 59 | 8 | 299,922 | 99.97% | 653 |
| 61 | 8 | 299,928 | 99.98% | 586 |

### Cost of the extra round (t = 7 vs 8)

| group | instances | t min (ms) | t+1 min (ms) | change | t mean (ms) | t+1 mean (ms) | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| incomplete at default t | 8 | 412.1 | 396.4 | -3.8% | 415.7 | 403.8 | -2.9% |
| contracted at default t | 12 | 389.8 | 390.4 | +0.2% | 399.7 | 399.4 | -0.1% |
| all | 20 | 398.7 | 392.8 | -1.5% | 406.1 | 401.1 | -1.2% |

## logn_1m — n = 1,000,000, m = 13,815,510, default t = 8

Super-step 1 left the giant component incomplete in **1 of 20** instances.

| seed | C after 1 | largest after 1 | % of n | M entering 2 | carry | contracted | t needed |
|---|---:|---:|---:|---:|---:|---|---:|
| 42 | 97 | 999,904 | 99.99% | 842 | 0 | yes | — |
| 43 | 103 | 999,898 | 99.99% | 944 | 0 | yes | — |
| 44 | 97 | 829,904 | 82.99% | 1,300,114 | 1 | **no** | 9 |
| 45 | 84 | 999,917 | 99.99% | 773 | 0 | yes | — |
| 46 | 88 | 999,913 | 99.99% | 770 | 0 | yes | — |
| 47 | 112 | 999,889 | 99.99% | 1,001 | 0 | yes | — |
| 48 | 97 | 999,903 | 99.99% | 837 | 0 | yes | — |
| 49 | 93 | 999,908 | 99.99% | 849 | 0 | yes | — |
| 50 | 98 | 999,903 | 99.99% | 882 | 0 | yes | — |
| 51 | 93 | 999,908 | 99.99% | 802 | 0 | yes | — |
| 52 | 77 | 999,923 | 99.99% | 690 | 0 | yes | — |
| 53 | 76 | 999,925 | 99.99% | 725 | 0 | yes | — |
| 54 | 94 | 999,907 | 99.99% | 852 | 0 | yes | — |
| 55 | 101 | 999,900 | 99.99% | 859 | 0 | yes | — |
| 56 | 110 | 999,891 | 99.99% | 1,037 | 0 | yes | — |
| 57 | 96 | 999,905 | 99.99% | 875 | 0 | yes | — |
| 58 | 104 | 999,897 | 99.99% | 934 | 0 | yes | — |
| 59 | 96 | 999,904 | 99.99% | 958 | 0 | yes | — |
| 60 | 104 | 999,897 | 99.99% | 977 | 0 | yes | — |
| 61 | 122 | 999,879 | 99.99% | 1,093 | 0 | yes | — |

Raising t for the 1 incomplete instances:

| seed | t | largest after 1 | % of n | M entering 2 |
|---|---:|---:|---:|---:|
| 44 | 9 | 999,905 | 99.99% | 836 |

### Cost of the extra round (t = 8 vs 9)

| group | instances | t min (ms) | t+1 min (ms) | change | t mean (ms) | t+1 mean (ms) | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| incomplete at default t | 1 | 1537.8 | 1518.4 | -1.3% | 1547.1 | 1558.3 | +0.7% |
| contracted at default t | 19 | 1554.4 | 1562.9 | +0.5% | 1561.5 | 1577.7 | +1.0% |
| all | 20 | 1553.5 | 1560.7 | +0.5% | 1560.8 | 1576.7 | +1.0% |
