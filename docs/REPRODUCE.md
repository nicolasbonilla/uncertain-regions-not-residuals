# Reproduce the numbers

Every number of the paper and of its Supplemental Material comes from a stored result of this folder:

```bash
pip install -r requirements-all.txt
python results/values.py                             # all numbers, from the stored results
python results/values.py --check paper/main.tex      # every number of the text against them
python results/values.py --check paper/supplement.tex
python paper/make_tables.py                          # the tables
```

`paper/figures/` holds one program for every figure, and `sh build.sh main && sh build.sh supplement` in `paper/` makes the two PDFs.

## Runs of processors and simulations

The programs that read the runs, and what they found.

| program | what it does | results |
|---|---|---|
| [`processors/acc_read.py`](../processors/acc_read.py) | the larger network in front of the best deposited decoder, on runs new to it | [`acc_read.json`](../processors/acc_read.json) |
| [`processors/behind_leftovers.py`](../processors/behind_leftovers.py) | plain and correlated matching, once on all events and once on what a released network leaves: does it matter how good the second decoder is? | [`behind_leftovers.json`](../processors/behind_leftovers.json) |
| [`processors/blend_read.py`](../processors/blend_read.py) | constant trust against the network's graded confidence ('prior blending') and its bounded form | [`blend_read_shots.json`](../processors/blend_read_shots.json) |
| [`processors/blind_ledger.py`](../processors/blind_ledger.py) | one ledger of every answer that was compared with a prediction fixed beforehand | [`blind_ledger_results.json`](../processors/blind_ledger_results.json) |
| [`processors/by_hand.py`](../processors/by_hand.py) | a first stage written by hand, no network: leftovers or doubts passed on | [`by_hand.json`](../processors/by_hand.json) |
| [`processors/called_read.py`](../processors/called_read.py) | the strong decoder is called only in runs with a round in doubt | [`called_read.json`](../processors/called_read.json) |
| [`processors/certlow_read.py`](../processors/certlow_read.py) | the proof between neighbors at low noise | [`certlow_read.json`](../processors/certlow_read.json) |
| [`processors/check_alone.py`](../processors/check_alone.py) | three numbers that the last critical reading of the paper on pre-decoders asked for (descriptions of stored runs, no test) | [`check_alone.json`](../processors/check_alone.json) |
| [`processors/colour_read.py`](../processors/colour_read.py) | the color code on a superconducting processor | [`colour_read.json`](../processors/colour_read.json) |
| [`processors/conditional_read.py`](../processors/conditional_read.py) | matching with weights that depend on the shot, and proofs with them | [`conditional_read.json`](../processors/conditional_read.json) |
| [`processors/cross_read.py`](../processors/cross_read.py) | who errs less, the released pipeline or the strong decoder, if the runs are sorted by their doubt? | [`cross_read.json`](../processors/cross_read.json) |
| [`processors/device_acc_read.py`](../processors/device_acc_read.py) | the second released network on the processor | [`device_acc_read.json`](../processors/device_acc_read.json) |
| [`processors/device_read.py`](../processors/device_read.py) | the released networks and the deposited decoders on recorded runs of a processor | [`device_read_abc.json`](../processors/device_read_abc.json), [`device_read_acc.json`](../processors/device_read_acc.json) |
| [`processors/dist_read.py`](../processors/dist_read.py) | circuit noise of 0.6 %, larger distances | [`dist_read.json`](../processors/dist_read.json) |
| [`processors/ensemble_read.py`](../processors/ensemble_read.py) | one pass of a released network next to an ensemble of matchings | [`ensemble_read.json`](../processors/ensemble_read.json) |
| [`processors/envelope_read.py`](../processors/envelope_read.py) | what a check allows, without naming a decoder | [`envelope_read.json`](../processors/envelope_read.json) |
| [`processors/frame_read.py`](../processors/frame_read.py) | the evaluation of arXiv:2609.04557 with c and with c + 1 layers of events | [`frame_read.json`](../processors/frame_read.json) |
| [`processors/front.py`](../processors/front.py) | the network decides where it is sure, another decoder elsewhere | [`front_syc.json`](../processors/front_syc.json), [`front_willow.json`](../processors/front_willow.json) |
| [`processors/front_doubt.py`](../processors/front_doubt.py) | the doubts in front of the best deposited decoders | [`front_doubt.json`](../processors/front_doubt.json) |
| [`processors/gen_read.py`](../processors/gen_read.py) | the networks of arXiv:2610.03869 in their own simulated setting | [`gen_read.json`](../processors/gen_read.json) |
| [`processors/halves_read.py`](../processors/halves_read.py) | the two halves of random shortest logical paths, anywhere in the circuit | [`halves_read_fast.json`](../processors/halves_read_fast.json) |
| [`processors/info_price.py`](../processors/info_price.py) | how much of the failure probability from at most two faults the network has caused | [`info_price_accurate.json`](../processors/info_price_accurate.json), [`info_price_fast.json`](../processors/info_price_fast.json) |
| [`processors/joins_read.py`](../processors/joins_read.py) | the guard with weights that know both kinds of checks, put on answers made elsewhere for the same shots of the processor | [`joins_read.json`](../processors/joins_read.json) |
| [`processors/label_length_check.py`](../processors/label_length_check.py) | brute force for the proposition on the number of bits of a proof | [`label_length_check.json`](../processors/label_length_check.json) |
| [`processors/last_read.py`](../processors/last_read.py) | the last check made round by round | [`last_read.json`](../processors/last_read.json) |
| [`processors/long_read.py`](../processors/long_read.py) | computations of 3d rounds | [`long_read.json`](../processors/long_read.json) |
| [`processors/low_best_read.py`](../processors/low_best_read.py) | reads the runs of low_best.py (the best use of a released network at low noise) | [`low_best_read.json`](../processors/low_best_read.json) |
| [`processors/margin_read.py`](../processors/margin_read.py) | the check with weights of the shot, with a margin, on records that had not been looked at | [`margin_read.json`](../processors/margin_read.json) |
| [`processors/mend_read.py`](../processors/mend_read.py) | corrections mended along the path on which the check fails | [`mend_read.json`](../processors/mend_read.json) |
| [`processors/one_definition.py`](../processors/one_definition.py) | the main table with one definition of the place of a doubt | [`one_definition.json`](../processors/one_definition.json) |
| [`processors/one_run.py`](../processors/one_run.py) | one recorded run of the processor, for the first figure | [`one_run.json`](../processors/one_run.json) |
| [`processors/others_table.py`](../processors/others_table.py) | everything that was measured on networks of other groups, collected from the stored results into one file for the paper | [`others_table.json`](../processors/others_table.json) |
| [`processors/own_read.py`](../processors/own_read.py) | the network's own confidence in place of the two signs | [`own_read.json`](../processors/own_read.json), [`own_read_accurate.json`](../processors/own_read_accurate.json) |
| [`processors/pairs_read.py`](../processors/pairs_read.py) | reads the census of all pairs of fault mechanisms at a small distance at every trust level | [`pairs_read_accurate_d5.json`](../processors/pairs_read_accurate_d5.json), [`pairs_read_fast_d5.json`](../processors/pairs_read_fast_d5.json), [`pairs_read_fast_d5_thr1.json`](../processors/pairs_read_fast_d5_thr1.json), [`pairs_read_fast_d5_thr2.json`](../processors/pairs_read_fast_d5_thr2.json), [`pairs_read_fast_d5_thr5.json`](../processors/pairs_read_fast_d5_thr5.json), [`pairs_read_fast_d5_thrm1.json`](../processors/pairs_read_fast_d5_thrm1.json) and 1 more |
| [`processors/pairs_weighted.py`](../processors/pairs_weighted.py) | the census of all pairs (runs/pairs_census.py), read again with every pair weighted by its probability | [`pairs_weighted_accurate_d5.json`](../processors/pairs_weighted_accurate_d5.json), [`pairs_weighted_fast_d5.json`](../processors/pairs_weighted_fast_d5.json), [`pairs_weighted_fast_d5_thr1.json`](../processors/pairs_weighted_fast_d5_thr1.json), [`pairs_weighted_fast_d5_thr2.json`](../processors/pairs_weighted_fast_d5_thr2.json), [`pairs_weighted_fast_d5_thr5.json`](../processors/pairs_weighted_fast_d5_thr5.json), [`pairs_weighted_fast_d5_thrm1.json`](../processors/pairs_weighted_fast_d5_thrm1.json) and 1 more |
| [`processors/places_read.py`](../processors/places_read.py) | one doubt for the whole run, and round by round | [`places_read.json`](../processors/places_read.json) |
| [`processors/qadb_read.py`](../processors/qadb_read.py) | a third separate training of the architecture of Fast, by another group | [`qadb_read_results.json`](../processors/qadb_read_results.json) |
| [`processors/qs_lists_read.py`](../processors/qs_lists_read.py) | the network of a third group on straight paths | [`qs_lists_results.json`](../processors/qs_lists_results.json) |
| [`processors/qs_path.py`](../processors/qs_path.py) | the path test on the network of a third group | [`quantispect_control_results.json`](../processors/quantispect_control_results.json) |
| [`processors/reopen_device_read.py`](../processors/reopen_device_read.py) | leftovers, zones and doubts on the processor, all rules | [`reopen_device_read.json`](../processors/reopen_device_read.json), [`reopen_device_read_all.json`](../processors/reopen_device_read_all.json) |
| [`processors/reopen_read.py`](../processors/reopen_read.py) | leftovers with a zone around them | [`reopen_read.json`](../processors/reopen_read.json) |
| [`processors/reopen_win_read.py`](../processors/reopen_win_read.py) | leftovers, zones and doubts in simulated noise | [`reopen_win_read.json`](../processors/reopen_win_read.json), [`reopen_win_read_all.json`](../processors/reopen_win_read_all.json) |
| [`processors/second_opinion.py`](../processors/second_opinion.py) | a released network as a second opinion of matching | [`second_opinion.json`](../processors/second_opinion.json) |
| [`processors/second_opinion_controls.py`](../processors/second_opinion_controls.py) | is it the network that helps as a second opinion? Controls with other sources | [`second_opinion_controls_gen.json`](../processors/second_opinion_controls_gen.json), [`second_opinion_controls_known.json`](../processors/second_opinion_controls_known.json), [`second_opinion_controls_new.json`](../processors/second_opinion_controls_new.json) |
| [`processors/second_opinion_ensemble.py`](../processors/second_opinion_ensemble.py) | a released network as a second opinion of the best deposited ensemble | [`second_opinion_ensemble.json`](../processors/second_opinion_ensemble.json), [`second_opinion_ensemble_cycles.json`](../processors/second_opinion_ensemble_cycles.json) |
| [`processors/signs_read.py`](../processors/signs_read.py) | each of the two signs of doubt alone, on the processor | [`signs_read.json`](../processors/signs_read.json) |
| [`processors/soft_commit.py`](../processors/soft_commit.py) | what the network's own confidence can give, on the line | [`soft_commit_results.json`](../processors/soft_commit_results.json) |
| [`processors/syc_read.py`](../processors/syc_read.py) | a released network on the processor of 2022 | [`syc_read.json`](../processors/syc_read.json) |
| [`processors/time_signs.py`](../processors/time_signs.py) | what the two signs of doubt cost | [`time_signs.json`](../processors/time_signs.json) |
| [`processors/trained_read.py`](../processors/trained_read.py) | networks that another group trained on data of the processors | [`trained_read.json`](../processors/trained_read.json) |
| [`processors/trust_low_read.py`](../processors/trust_low_read.py) | reads the runs of 'the trust levels at low noise' | [`read_d11.txt`](../processors/low_noise/read_d11.txt), [`read_d9_pooled.txt`](../processors/low_noise/read_d9_pooled.txt) |
| [`processors/twins_read.py`](../processors/twins_read.py) | twins in the records that already exist | [`twins_read_results.json`](../processors/twins_read_results.json) |
| [`processors/twins_run_read.py`](../processors/twins_run_read.py) | the announced pairs of fault sets on the real circuit | [`twins_run_read_results_accurate.json`](../processors/twins_run_read_results_accurate.json), [`twins_run_read_results_fast.json`](../processors/twins_run_read_results_fast.json) |
| [`processors/two_programs.py`](../processors/two_programs.py) | the rule written twice, compared run by run | [`two_programs.json`](../processors/two_programs.json) |
| [`processors/what_networks_know.py`](../processors/what_networks_know.py) | how often matching (weights of the shot) is wrong, by the gap between its two lightest explanations and by the vote of the two released networks (Fast and Accurate), on the 13-cycle shots of the processor on which both ... | [`what_networks_know.json`](../processors/what_networks_know.json) |
| [`processors/windows_read.py`](../processors/windows_read.py) | the main tables: leftovers, doubts and the last check, on the processor and in simulations | [`windows_read.json`](../processors/windows_read.json) |

## Theorems and laws

Checks of the theorems by brute force, and the laws of the released networks with the predictions made from them.

| program | what it does | results |
|---|---|---|
| [`theory/any_code_check.py`](../theory/any_code_check.py) | brute force for the statements on codes whose detectors form no graph | [`check_11.json`](../theory/any_code_check_out/check_11.json), [`check_12.json`](../theory/any_code_check_out/check_12.json), [`check_13.json`](../theory/any_code_check_out/check_13.json), [`check_14.json`](../theory/any_code_check_out/check_14.json), [`check_15.json`](../theory/any_code_check_out/check_15.json), [`check_16.json`](../theory/any_code_check_out/check_16.json) and 2 more |
| [`theory/best_second.py`](../theory/best_second.py) | what no second decoder can recover once a released network has committed its corrections | [`best_second_results.json`](../theory/best_second_results.json) |
| [`theory/confirm_accurate.py`](../theory/confirm_accurate.py) | predictions for Accurate at distances from which its tables were not built, written before the runs | [`predictions_accz.json`](../theory/predictions_accz.json), [`predictions_fastz.json`](../theory/predictions_fastz.json) |
| [`theory/doubt_place_check.py`](../theory/doubt_place_check.py) | brute force for the theorem that a doubt has a place | [`doubt_place_check_1.json`](../theory/doubt_place_check_1.json), [`doubt_place_check_2.json`](../theory/doubt_place_check_2.json), [`doubt_place_check_3.json`](../theory/doubt_place_check_3.json), [`doubt_place_check_4.json`](../theory/doubt_place_check_4.json), [`doubt_place_check_5.json`](../theory/doubt_place_check_5.json), [`doubt_place_check_6.json`](../theory/doubt_place_check_6.json) |
| [`theory/finite_optimum.py`](../theory/finite_optimum.py) | how much of the loss at practical distances is forced by the field of view (line model) | [`explicit_4_5_k1.json`](../theory/finite_optimum_out/explicit_4_5_k1.json), [`explicit_4_5_k2.json`](../theory/finite_optimum_out/explicit_4_5_k2.json), [`explicit_4_5_k3.json`](../theory/finite_optimum_out/explicit_4_5_k3.json) |
| [`theory/pilot/b_confirm.py`](../theory/pilot/b_confirm.py) | the law for Fast against new runs, predictions written before | [`b_result.json`](../theory/pilot/b_result.json), [`predictions_B.json`](../theory/pilot/predictions_B.json) |
| [`theory/places_check.py`](../theory/places_check.py) | brute force for the theorem on proofs round by round | [`places_check_1.json`](../theory/places_check_1.json), [`places_check_2.json`](../theory/places_check_2.json), [`places_check_3.json`](../theory/places_check_3.json), [`places_check_4.json`](../theory/places_check_4.json), [`places_check_5.json`](../theory/places_check_5.json), [`places_check_6.json`](../theory/places_check_6.json) and 2 more |
| [`theory/threshold_law.py`](../theory/threshold_law.py) | the law of a released network for other decision thresholds | [`threshold_law_fast.json`](../theory/threshold_law_fast.json) |
| [`theory/tie_test.py`](../theory/tie_test.py) | the price of clearing isolated faults, window by window, and the best rule of every reach | [`best_accurate.json`](../theory/tie_test_out/best_accurate.json), [`best_fast.json`](../theory/tie_test_out/best_fast.json), [`tables_accurate.json`](../theory/tie_test_out/tables_accurate.json), [`tables_fast.json`](../theory/tie_test_out/tables_fast.json) |
| [`theory/trust_law.py`](../theory/trust_law.py) | the law in d if matching takes the corrections of a network as advice of strength tau | [`predictions_accurate.json`](../theory/predictions_accurate.json) |
| [`theory/trust_law_weights.py`](../theory/trust_law_weights.py) | the same with the weights of the edges | [`trust_law_weights_results.json`](../theory/trust_law_weights_results.json) |
| [`theory/trust_read.py`](../theory/trust_read.py) | the predictions for such advice at large distances against the runs | [`trust_read_accurate.json`](../theory/trust_read_accurate.json), [`trust_read_fast.json`](../theory/trust_read_fast.json) |
| [`theory/twin_flip.py`](../theory/twin_flip.py) | twins for a second decoder that is also told the flip of the first stage | [`twin_flip_accurate_27_to_101.json`](../theory/twin_flip_accurate_27_to_101.json), [`twin_flip_fast_19_to_101.json`](../theory/twin_flip_fast_19_to_101.json) |
| [`theory/twin_sets.py`](../theory/twin_sets.py) | twins of the released networks at further distances, and the predictions for the runs | [`twin_bounds.json`](../theory/twin_bounds.json) |
| [`theory/twin_sets_corner.py`](../theory/twin_sets_corner.py) | the same with one more place on the path | [`twin_corner_accurate_d101.json`](../theory/twin_corner_accurate_d101.json), [`twin_corner_accurate_d27.json`](../theory/twin_corner_accurate_d27.json), [`twin_corner_accurate_d29.json`](../theory/twin_corner_accurate_d29.json), [`twin_corner_accurate_d31.json`](../theory/twin_corner_accurate_d31.json), [`twin_corner_accurate_d33.json`](../theory/twin_corner_accurate_d33.json), [`twin_corner_accurate_d35.json`](../theory/twin_corner_accurate_d35.json) and 6 more |

## Repeat a run

```bash
python runs/run.py                                   # the names of the 189 runs
python runs/run.py law-redev-a --small               # one of them with few samples: minutes
python runs/run.py law-redev-a                       # the same in full: hours
```

`runs/jobs.json` holds the seeds and the numbers of samples of every run. The weights of the released networks and the recorded runs of the processor are not part of this folder; `runs/run.py` says where to put them, and `runs/device_pack.py` fetches the recorded runs. Files with one line for every sample are too large for this folder; `runs/output/` holds the summaries.

| program | what it does |
|---|---|
| [`runs/_util.py`](../runs/_util.py) | small helpers |
| [`runs/certified.py`](../runs/certified.py) | the list of a network's corrections and the proof that this list makes possible |
| [`runs/certify_interval.py`](../runs/certify_interval.py) | decisions that do not depend on rounding |
| [`runs/circuit.py`](../runs/circuit.py) | the memory circuits on which the released networks were trained, built from scratch with Stim |
| [`runs/colour_run.py`](../runs/colour_run.py) | check and margin on the recorded runs of a color code (public record 10.5281/zenodo.14238944) |
| [`runs/common.py`](../runs/common.py) | names that the programs share |
| [`runs/conditional.py`](../runs/conditional.py) | matching and proofs with weights that depend on the run through the other kind of checks |
| [`runs/device_pack.py`](../runs/device_pack.py) | packs the experiments of the public record 10.5281/zenodo.13273331 (CC BY 4.0) one per file, data only |
| [`runs/device_proof.py`](../runs/device_proof.py) | proofs between neighbors, and a released network, on recorded runs of a processor |
| [`runs/doubts.py`](../runs/doubts.py) | the two signs of doubt for many runs, by compiled searches on tables of distances |
| [`runs/encode.py`](../runs/encode.py) | detection events into the input of the networks, their output into corrections |
| [`runs/ensemble.py`](../runs/ensemble.py) | an ensemble of matchings of our own, and one pass of a network next to it |
| [`runs/exact_matching.py`](../runs/exact_matching.py) | outcomes that do not depend on how ties are broken |
| [`runs/ext_control.py`](../runs/ext_control.py) | a checkpoint of another group against its published table |
| [`runs/fastgap.py`](../runs/fastgap.py) | the least weights of both answers, exactly, for weights that differ from run to run |
| [`runs/frame.py`](../runs/frame.py) | the same recorded runs with one layer of events more or less |
| [`runs/frontier.py`](../runs/frontier.py) | the check and the margin for a code without a decoding graph |
| [`runs/generated.py`](../runs/generated.py) | memory experiments on the circuits that Stim generates |
| [`runs/gnn_path.py`](../runs/gnn_path.py) | the path test on the network of another group |
| [`runs/gnnrnn_run.py`](../runs/gnnrnn_run.py) | networks that another group trained on data of processors (arXiv:2610.03869), run with their program |
| [`runs/halves.py`](../runs/halves.py) | the two halves of a shortest logical path, anywhere in the circuit |
| [`runs/law_r.py`](../runs/law_r.py) | the law for a network of any reach, from tables of its decisions |
| [`runs/local_check.py`](../runs/local_check.py) | the last check made round by round |
| [`runs/localproof.py`](../runs/localproof.py) | the proof between neighbors for one decoding |
| [`runs/low_best.py`](../runs/low_best.py) | the best use of a released network at low noise |
| [`runs/margin_sample.py`](../runs/margin_sample.py) | the worst decoder behind a check with a margin, sampled |
| [`runs/mend.py`](../runs/mend.py) | a correction that fails the check, mended by the check itself |
| [`runs/model.py`](../runs/model.py) | the forward pass of the released networks in numpy |
| [`runs/other_path.py`](../runs/other_path.py) | the path test on the decoder of another group |
| [`runs/own_doubt.py`](../runs/own_doubt.py) | how sure a released network says it is |
| [`runs/pairs_census.py`](../runs/pairs_census.py) | every pair of faults of a small memory experiment, through plain matching, the released pipeline and advice of every strength |
| [`runs/pairs_info.py`](../runs/pairs_info.py) | every pair of faults of a small memory experiment: what the network passes on |
| [`runs/pipeline.py`](../runs/pipeline.py) | threshold, corrections, leftovers, matching and answer |
| [`runs/places.py`](../runs/places.py) | proofs round by round behind a network |
| [`runs/pm_control.py`](../runs/pm_control.py) | plain matching alone, sampled as in a published fit of its effective distance |
| [`runs/probe.py`](../runs/probe.py) | sets of faults on the diagonal logical path |
| [`runs/proofgraph.py`](../runs/proofgraph.py) | the proof between neighbors on any decoding graph with two sides |
| [`runs/qs_path.py`](../runs/qs_path.py) | the path test on the network of a third group |
| [`runs/records.py`](../runs/records.py) | readers for other public records of memory experiments |
| [`runs/reopen.py`](../runs/reopen.py) | leftovers with a zone around them, simulated noise |
| [`runs/reopen_device.py`](../runs/reopen_device.py) | leftovers, zones and doubts on recorded runs of a processor: the rule of the main tables |
| [`runs/reopen_win.py`](../runs/reopen_win.py) | leftovers, zones and doubts in simulated noise, larger codes |
| [`runs/s5a_radius.py`](../runs/s5a_radius.py) | how many faults matching always corrects |
| [`runs/scaling.py`](../runs/scaling.py) | how the proof between neighbors behaves with distance and noise |
| [`runs/scan.py`](../runs/scan.py) | lists of sets of faults on the diagonal path, one result for each |
| [`runs/soft_path.py`](../runs/soft_path.py) | a released network as advice to matching |
| [`runs/soft_sets.py`](../runs/soft_sets.py) | sets of faults given by their events, through every decoder |
| [`runs/st_reader.py`](../runs/st_reader.py) | reader for .safetensors files |
| [`runs/time_signs.py`](../runs/time_signs.py) | what the two signs of doubt cost |
| [`runs/timing.py`](../runs/timing.py) | does it take time to hand over the list of corrections? |
| [`runs/trust_sampled.py`](../runs/trust_sampled.py) | many simulated runs at low noise, every decoder on the same runs |
| [`runs/weighted_guard.py`](../runs/weighted_guard.py) | the proof between neighbors with any weights |
| [`runs/weights_compare.py`](../runs/weights_compare.py) | are two checkpoints of one architecture related? |
