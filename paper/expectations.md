# What we expected, and what came

Before a measurement was read we wrote down what we expected of it: limits for the numbers, and what we would say if they were not met.
The tables compare these expectations with the results, for the quantities reported in the paper. Some were written after small trials or related results had been seen, none after the numbers
themselves. Predictions that follow from theorems and tables (Sec. S10 of the Supplemental Material) are not counted here. `paper/guesses.py` makes this page from the stored results.

Of 268 single statements 196 held and 71 did not, 21 of them because the result was better than we had thought; 1 is undecided.
Several values stand in the order of the first column. **Bold**: outside of what was written; (+): outside on the favorable side.

Six of the failures changed what we did or what we say.

1. We thought that a better second decoder would win back a part of the loss on the path. At every distance examined it wins nothing. So the loss is in the first step, and we turned to what the first step can keep and hand on.
2. We thought that a network that fails on fewer pairs of faults than matching also makes fewer errors from pairs. Weighted by probability it makes more. Since then we do not compare counts of failing sets without their probabilities.
3. We thought that the advice of a released network would also help, by up to 30 % at low noise, a matching that uses both kinds of detectors. It helped in no setting, and with more trust it did harm. Hence the use of the network for the work and not for advice.
4. We thought that the share of the events in the rounds around a doubt would hardly change with the length of the computation. From 13 to 50 cycles it grows by a third to a half. After 50 cycles it stays.
5. We thought that a threshold of 35 % of D with four rounds on each side would do at every distance. From d = 17 on it does not.
6. We thought that the rule would also save time with a single matching as the strong decoder. With our first program, which calculated one matching for every round, it did not. So we looked for a way without these matchings; with it the rule needs less time than the matching alone.


## One path, twins and pairs of faults (the supplemental material to

| quantity | expected | found |
|---|---|---|
| $\rho$ of the second copy of Fast (the Supplemental Material) | 13/7 | 13/7 |
| Network of Ref. [gao2026quantispect]: smallest failing number between those of three others at $d=9$ to 17; wrong together with the released networks, relative to chance, $d=13$, 15, 17; share of the sets that defeat all three on which it is wrong, $d=15$, 17 | all five; each $\ge1.5$; each $\ge0.5$ | all five; 3.6; 3.3; 3.3; 0.93; 0.93 |
| Only ties changed, in the best way: $\rho$ of Fast; of Accurate | 5/3; above 7/4 | 5/3; **7/4** (+) |
| View of Fast, best rule of level 2 on the path: faults lost against matching at $d=11$ to 25; at 31; at 41. The same for level 1 up to 41 | $\le2$; $\le2$; $\le4$; $\le1$ | 2; *2 or 3, open*; 4; **$\ge2$** |
| Best second decoder behind Fast on the path: fewest faults at $d=9$; 11; 21; 41; and $\rho$ | 4; 4; 8; 14–16; 7/5–8/5 | 4; 4; **7**; **12**; **13/7** |
| Fast with the threshold 2; 5: $\rho$. With 5 every set of one and two faults on a long path is still corrected | $\le5/3$; $\le3/2$; yes | **15/8**; **12/7**; yes |
| Halves of random shortest paths, Fast (%): first fault corrected; twins from $d=9$ on; halves that defeat matching with the weights of the noise | $\ge99$; $\ge90$; $<15$ | 100; 100; **32** |
| Part of the loss of the released pipeline that no second decoder avoids, events of up to two faults at $d=5$: Fast; Accurate | 0.250–0.600; 0.250–0.600 | **0.602**; 0.541 |
| Pairs of faults at $d=5$, Fast, weighted by probability, relative to matching: $\tau=\frac14$; $\tau=\frac1{10}$; released use | $>1.2$; $>1.2$; 0.60–0.90 | 4.0; 2.8; **1.46** |
| The same: $\tau=\frac14$ better than without the probabilities (2.23); trust with the fewest errors | yes; 1 or $\frac23$ | **no, 4.04**; **0** |
| The same with the threshold 2: $\tau=\frac14$; released use. With 5: all levels of trust | $<2.00$; 1.00–1.30; 0.90–1.10 | 1.95; **0.85** (+); **0.85–1.00** (+) |
| With the threshold $-2$: every trust from $\frac14$ to 2 worse than with 0. At $\tau=\frac14$ better with every step from $-2$ to 5 | yes; yes | **no, not $\tau=1$ (ties)**; yes |

## Rounds around a doubt on the processor (the supplemental material). $^a$here the leftovers count in every run

| quantity | expected | found |
|---|---|---|
| Rounds around a doubt ($G=10$, four rounds), Fast, five groups together, against the strong decoder: upper end of the interval; ratio | $<1.050$; 0.970–1.020 | 0.970; **0.963** (+) |
| The same with Accurate, three groups | $<1.050$; 0.960–1.010 | 0.927; **0.914** (+) |
| Its share of the events$^a$ below that of Fast in each of these groups | yes | yes |
| The rule with the least share that is as good as the strong decoder (within 2 %) on one third of the runs: is a rule by rounds; its share; upper end of its interval on the other runs | yes; $\le0.15$; $<1.050$ | yes; 0.10; 1.018 |
| Share of the events$^a$ at $G=10$ in each group: Fast; Accurate | 0.10–0.20; 0.07–0.16 | 0.14–0.20; 0.10–0.12 |
| The share$^a$ after 30 and after 50 cycles, over that after 13 ($d=7$) | $\le1.15$; $\le1.15$ | **1.29**; **1.32** |
| Leftovers handed on, Fast, against the strong decoder: $d=7$, each length; $d=5$ | 1.4–2.2; 1.10–1.40 | 1.48–1.65; 1.20 |
| The least zone around the leftovers that is as good (within 2 %), in steps; its share at $d=7$, 13 cycles | 3 or 4; $\ge0.40$ | 3; 0.46 |
| Runs whose final correction has a proof, $d=7$: 13 cycles; 50 cycles | $\ge0.970$; $\ge0.900$ | 0.983; 0.930 |
| Errors with both signs and with $\delta_t$ alone differ by less than 1 %, Fast | yes | yes |
| $d=3$, Fast: ratio; share$^a$ | 0.990–1.010; 0.08–0.16 | **0.974** (+); 0.13 |
| Runs with a round in doubt ($G=10$) handed as a whole to Harmony, against Harmony on all runs, Fast: upper end of the interval; ratio | $<1.050$; 1.000–1.050 | 1.037; 1.031 |
| The same with Accurate | $<1.050$; 0.950–1.010 | 1.011; 1.005 |
| In the runs without a doubt, released pipeline against Harmony: Fast; Accurate | 1.00–1.12; 0.90–1.02 | 1.07; 1.01 |
| Harmony with $G=15$, Fast; Libra with $G=10$, Fast, $d=7$ with 10, 30 and 50 cycles | 0.980–1.030; 1.000–1.070 | 0.998; 1.060 |

## Rounds around a doubt in simulated noise (the supplemental material). $^a$here the leftovers count in every run

| quantity | expected | found |
|---|---|---|
| Whole runs in which the least $\delta_t$ is below 20, $d=9$ to 21 together, against the strong decoder: upper end of the interval; in each setting | $<1.050$; $\le1.10$ | 0.988; **1.27** |
| Share of the events that these runs hold (a run that is decoded twice counts twice), settings up to 0.5 % | 0.04–0.20 | **0.040–0.179** (+) |
| Leftovers handed on, against the strong decoder: $d=9$, 0.3 %; each other setting | 1.8–3.5; 1.3–4 | 3.3; **2.1–11.9** |
| By rounds, $G=0.35D$, $d=9$ and 13 together: upper end of the interval; the same with $\delta_t$ alone | $<1.050$; $<1.100$ | 1.008; 1.053 |
| The same in each of these four settings | 0.95–1.08 | **0.929–0.993** (+) |
| Its share of the events$^a$: $d=9$, 0.3; 0.4; 0.5 %; $d=13$, 0.5 % | 0.030–0.080; 0.040–0.100; 0.050–0.120; 0.040–0.100 | **0.029** (+); 0.057; 0.097; 0.093 |
| Runs whose final correction has a proof, the same settings | $\ge0.980$; $\ge0.980$; $\ge0.950$; $\ge0.950$ | 0.998; 0.995; 0.986; 0.986 |
| $G=0.35D$, $d=13$ to 21 together: upper end of the interval | $<1.050$ | **1.188** |
| Its share$^a$ at 0.5 % falls from $d=9$ to 13, 17 and 21 | yes | yes |
| The rule with the least share that is as good (within 2 %) on one third of the runs, $d=9$ and 13: upper end of the interval on the others | $<1.050$ | **1.098** |
| Time behind the network, one matching as the strong decoder, $\delta_t$ alone, over the time of that matching on all events: $d=9$; 13; 17 and 21 | 0.5–1.5; $<1.0$; $<0.8$ | **2.5–3.1**; **2.8**; **3.7–7.1** |
| The same with 15 matchings that vote as the strong decoder, $d=9$ and 13 | 0.10–0.35 | **0.36–0.49** |
| Errors with this decoder: behind the network, over those on all events; its own, over those of one correlated matching | 0.95–1.10; 0.95–1.02 | **1.13**; **0.91** (+) |

## Larger codes, longer computations and another processor (the supplemental material), written down before these runs were made. $^a$here the leftovers count in every run

| quantity | expected | found |
|---|---|---|
| Fresh runs, $G=D/2$, $d=13$ (0.4 %), 17 and 21 (0.5 %) together: upper end of the interval; ratio | $<1.050$; 0.930–1.020 | **1.072**; **1.027** |
| The same at $d=13$; 17; 21 | $\le1.10$; $\le1.10$; $\le1.10$ | 1.00; 1.08; 0.94 |
| Share of the events at 0.2 % noise falls from $d=9$ to 13, 17 and 21 | yes | yes |
| Share of the events at 0.3 % noise falls from $d=9$ to 13, 17 and 21 | yes | yes |
| Whole runs with a round in doubt instead, the same settings together: upper end of the interval; ratio | $<1.020$; 0.920–0.990 | 0.994; 0.962 |
| Processor of 2024, $G=10$, $d=7$ with 110 and 250 cycles and $d=5$ with 30, 50 and 110 together: upper end of the interval; ratio | $<1.050$; 0.950–1.000 | 0.970; 0.965 |
| The same with the last check: upper end of the interval | $<1.050$ | 0.970 |
| Share of the events$^a$ at $d=7$ after 110 and 250 cycles | 0.190–0.220; 0.190–0.220 | **0.179** (+); **0.173** (+) |
| Every run that has leftovers handed on: share after 110 and 250 cycles | $>0.9950$; $>0.9950$ | 1.0000; 1.0000 |
| Processor of 2022, $d=5$, 5 to 25 rounds, $G=10$: upper end of the interval; ratio; share$^a$ | $<1.050$; 0.970–1.010; 0.35–0.70 | 0.985; 0.983; 0.64 |
| the Supplemental Material with $\delta_t$ exactly as in Eq.: errors change by less than 1 % | yes | yes |
| Runs without a round in doubt in which the strong decoder, given the leftovers, changes the answer | 0 | 0 |
| Processor of 2024, $d=5$ with 30, 50, 110 and $d=7$ with 110, 250 cycles together, whole runs with a round in doubt handed on. To Harmony, $G=15$: upper end; ratio. To Libra, $G=15$: upper end; ratio. To Harmony, $G=10$: ratio | $<1.020$; 0.985–1.010; $<1.030$; 0.990–1.020; 1.000–1.050 | 1.001; 0.999; 1.005; 1.003; 1.011 |
| Processor of 2022, $d=5$, 5 to 25 rounds, runs with a round in doubt ($G=10$) handed to the deposited tensor network: upper end; ratio | $<1.030$; 0.995–1.020 | 1.002; 1.001 |
| Computations of $3d$ rounds, noise 0.5 %, $G=D/2$, zones of $(d-1)/2$ rounds: $d=13$, upper end; ratio; $d=17$, upper end; ratio | $<1.030$; 0.930–1.000; $<1.100$; 0.920–1.040 | 1.008; 0.986; 1.020; 0.981 |
| The same with $G=0.35D$: upper end at $d=13$; at $d=17$; fewer errors than with a zone of four rounds at $d=17$ (level 0.05) | $<1.100$; $<1.100$; yes | 1.047; 1.037; yes |
| Its share of the events with $G=D/2$: $d=13$; $d=17$; below 0.75 of that of whole runs with a doubt | 0.17–0.26; 0.22–0.32; yes | 0.22; 0.26; yes |
| Leftovers handed on: $d=13$; $d=17$ | 3.0–3.8; 5.0–7.0 | 3.4; 6.5 |

## The network's own confidence in place of the signs, the last check round by round, the larger network on runs that it had not seen, the time of the rule, and a first stage written by hand (the supplemental material), written down before the final runs

| quantity | expected | found |
|---|---|---|
| Processor of 2024, Fast; as many whole runs as with the doubts, but those of which the network itself is least sure: more errors than with the doubts (level 0.01); ratio to the strong decoder; the best of eight numbers read from its outputs is worse than the doubts, too; most runs kept and wrong have a doubt | yes; 1.050–1.250; yes; yes | yes; 1.154; yes; yes |
| The same with Accurate | yes; 1.050–1.250; yes; yes | yes; **1.021**; yes; **no** |
| Last check round by round, zones of at most eight rounds, all groups of the Supplemental Material for Fast together: upper end of the interval; ratio | $<1.000$; 0.950–0.980 | 0.966; 0.960 |
| Events that it adds at $d=7$ after 30 and 50 cycles, divided by those that the check of the whole run adds | $\le0.60$ | 0.36 |
| Runs per thousand that it leaves without room although the whole run would give room | $\le1.00$ | 0.00 |
| Events that it adds at $d=7$ after 110 cycles, divided by those after 30; in % of all events; the same for the check of the whole run | $\le1.30$; 1.5–3.5; 12.0–25.0 | 1.00; 1.6; 12.2 |
| Of the runs that fail the check, the part in which no room is left even if the strong decoder sees all events | $\ge0.50$ | 0.61 |
| Accurate on 500 000 runs that it had not seen, the rule of the Supplemental Material without the last check: fewer errors than correlated matching (level 0.01); ratio; share of the events | yes; 0.900–0.940; 0.070–0.120 | yes; 0.918; 0.086 |
| Accurate on 500 000 runs that it had not seen, whole runs with a doubt at $G=15$ to Harmony: fewer errors than Harmony alone (level 0.01); ratio; runs handed on | yes; 0.980–1.000; 0.15–0.27 | yes; 0.988; 0.22 |
| The same with Libra, where its answers are deposited: upper end of the interval; ratio. Leftovers of Accurate to correlated matching after 50 cycles, ratio | $<1.020$; 0.985–1.015; 1.15–1.30 | 1.008; 1.001; 1.21 |
| Time on another machine, first version of the program, eight settings: rounds in doubt that are missed; all that follows the network, and the signs alone, in units of one correlated matching, lowest and highest value | 0; 0.35–0.75; 0.35–0.75; 0.05–0.35; 0.05–0.35 | 0; **0.30** (+); **0.86**; 0.12; **0.43** |
| The same with the final program, more runs, ten settings: rounds in doubt that are missed; all that follows the network, and the signs alone, in units of one correlated matching, lowest and highest value | 0; 0.280–0.650; 0.280–0.650; 0.090–0.300; 0.090–0.300 | **1**; **0.278** (+); 0.626; 0.108; 0.245 |
| First stage by hand, noise 0.4 %, leftovers handed on: more errors than the strong decoder at $d=5$, 7, 9 and 11 (level 0.01); lowest and highest ratio; growing from $d=5$ to 9 | yes; 1.30–1.70; 1.30–1.70; yes | yes; 1.51; **1.71**; yes |
| The same with the doubts handed on, five settings: upper end of the interval, together; lowest and highest ratio; runs per thousand with another answer than the strong decoder | $<1.050$; 0.990–1.010; 0.990–1.010; $<1.000$ | 1.003; 1.000; 1.003; 0.004 |
| Its share of the events at 0.4 %, lowest and highest; smaller at 0.2 % | 0.35–0.65; 0.35–0.65; yes | **0.32** (+); **0.71**; yes |

## The list as advice at low noise (the supplemental material)

| quantity | expected | found |
|---|---|---|
| Released use of Fast against matching, errors: $d=9$, $p=0.15$; 0.1 %; $d=11$, 0.15 % | $>1$; $>1$; $>1$ | 1.68; 2.24; 2.22 |
| Trust 1 against matching: $d=9$, $p=0.3$; 0.2; 0.15; 0.1 %; $d=11$, 0.15 % | 0.80–1.00; 0.85–1.20; 1.00–1.45; 1.30–2.00; 1.00–1.60 | **0.78** (+); **0.82** (+); 1.14; 1.33; 1.16 |
| Trust $\frac12$ against matching, the same five settings | 0.60–0.85; 0.55–0.85; 0.60–1.00; 0.75–1.30; 0.55–1.00 | 0.70; 0.70; 0.79; 0.82; 0.68 |
| Errors grow with the trust ($\frac12$, $\frac23$, 1, released use) at $d=9$, 0.1 %; at $d=11$ | yes; yes | yes; yes |

## Low noise with both kinds of detectors (the supplemental material)

| quantity | expected | found |
|---|---|---|
| Correlated matching against matching of one kind: $d=9$, 0.3; 0.2; 0.15; 0.1; $d=11$, 0.15 % | 0.380–0.620; 0.330–0.600; 0.300–0.580; 0.220–0.550; 0.220–0.550 | **0.310**; **0.257**; **0.298**; **0.212**; **0.159** |
| Weights of the shot against correlated matching, $d=9$, 0.3 and 0.2 % together | 0.850–1.020 | 0.921 |
| Advice of Fast with trust $1/4$ to matching of one kind makes more errors than correlated matching: $d=9$, 0.3; 0.2; 0.15; 0.1; $d=11$, 0.15 % | each yes | yes; yes; yes; yes; yes |
| The same advice to matching with weights of the shot against that matching alone: $d=9$, 0.3; 0.2; 0.15; 0.1; $d=11$, 0.15 % | 0.820–0.980; 0.800–1.000; 0.780–1.050; 0.750–1.100; 0.700–1.150 | **1.055**; **1.123**; **1.073**; **1.268**; **1.200** |
| The same with trust 1: $d=9$, 0.15; 0.1; $d=11$, 0.15 % | each 1.050–2.500 | **3.085**; **4.780**; **4.300** |

## The accurate network on the processor, and a network as a second opinion (the supplemental material)

| quantity | expected | found |
|---|---|---|
| Released Accurate against matching of one kind, errors, 13 cycles: $d=3$; 5; 7 | 0.800–0.900; 0.720–0.830; 0.700–0.880 | 0.855; **0.701** (+); 0.710 |
| Its error per cycle falls from $d=3$ to 5 to 7 | yes | yes |
| Accurate errs less than Fast on the same shots, $d=5$; 7 | yes; yes | yes; yes |
| Matching with weights of the shot errs less than Accurate at $d=7$ | yes | yes |
| Second opinion against matching alone: processor 2024, $d=7$, 10, 30, 50 cycles, Fast; significant at the level 0.01 | 0.930–0.985; yes | 0.948; yes |
| Second opinion against matching alone: processor 2022, $d=5$, Fast; significant at the level 0.01 | 0.940–0.990; yes | 0.975; yes |
| Second opinion against matching alone: simulated, 0.6 %, $d=9$ to 21, Fast; significant at the level 0.01 | 0.860–0.970; yes | 0.947; yes |
| Second opinion against matching alone: processor 2024, $d=7$, 13 cycles, Accurate; significant at the level 0.01 | 0.860–0.960; yes | 0.917; yes |
| Second opinion against matching alone: processor 2024, $d=5$, 13 cycles, Accurate; significant at the level 0.01 | 0.920–0.980; yes | 0.941; yes |
| The same if the second opinion is matching of one kind (test 1, test 2, test 3, test 4, test 5) | each 0.985–1.040 | 1.002; 1.005; 1.025; 1.004; 0.997 |
| The same if it is correlated matching | each 1.010–1.080 | 1.014; **1.001**; 1.045; 1.027; 1.033 |
| Fast and the ensemble of matchings published with the data [google2025belowdata], $d=7$, 10, 30 and 50 cycles: ensemble with the network as second opinion, over the ensemble; majority of ensemble, matching and network, over the ensemble; share of the way from matching to the ensemble covered by the second opinion of the network | 1.010–1.080; 0.980–1.020; 0.15–0.45 | 1.019; 1.001; **0.53** (+) |

## An experiment of $c$ cycles given to the network with $c$ and with $c+1$ layers (the supplemental material)

| quantity | expected | found |
|---|---|---|
| With $c$ layers, the published outcome in each experiment (least share): $d=3$, 13 cycles; $d=5$; $d=7$, 10, 13, 30 cycles | each $\ge0.9990$ | **0.9988**; 0.9995; 0.9991; **0.9988**; **0.9986** |
| Matching with $c$ layers against the network with $c$ layers, 13 cycles: $d=3$; 5; 7 | $\le0.350$; $\le0.350$; $\le0.100$ | 0.198; 0.075; 0.013 |
| Network with $c+1$ layers against the published errors, 13 cycles: $d=5$; 7 | $\le0.600$; $\le0.200$ | 0.497; **0.340** |
| With $c+1$ layers the error per shot falls from $d=3$ to 5 to 7; with $c$ layers it does not fall from 5 to 7 | yes; yes | yes; yes |
| Network with $c+1$ layers against matching with the same weights, 13 cycles: $d=3$; 5; 7 | each 0.600–0.950 | 0.760; 0.814; 0.855 |

## The released network on the processor of 2022, and in front of other decoders (the supplemental material)

| quantity | expected | found |
|---|---|---|
| Processor 2022, 1 to 25 rounds pooled. Fast against matching of one kind with the same weights: $d=3$; 5 | 0.850–0.970; 0.920–1.060 | 0.926; **0.918** (+) |
| Its error per round, $d=5$ over $d=3$ | 1.000–1.150 | 1.047 |
| Fast in front of matching with weights of the shot, against this matching alone, $d=5$; a significant loss | 0.985–1.005; no | 0.991; no |
| Fast in front of the published tensor network, $d=5$; upper end of the 95 % interval | 0.995–1.015; $\le1.030$ | 1.000; 1.001 |
| Fast in front of matching with weights of the shot, $d=3$ | 0.995–1.015 | **0.978** (+) |
| Shots in which the network decides (%): $d=5$, 3 rounds; 25 rounds; all together; $d=3$, all together | $\ge60.0$; $\le15.0$; 15.0–40.0; 45.0–75.0 | 79.7; 4.9; 34.2; 68.2 |
| Minus the logarithm of this share, over the number of events, $d=5$, 5 to 25 rounds: largest over smallest value | $\le1.25$ | 1.12 |
| Fast in front of matching of one kind, against this matching alone: $d=3$; 5; both significant | $\le0.990$; $\le0.990$; yes | 0.960; 0.981; yes |
