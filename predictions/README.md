# Written before the runs

What the tables of the decisions of a network say about a set of faults can be calculated without running the network on it. These files hold such answers. Each was written, and its SHA-256 digest
noted in the work journal, before the network was run on the sets in question. The files are the originals, byte for byte. The digests were not deposited with a third party.

| file | what it announces | digest noted (UTC) | outcome, in the Supplemental Material |
|---|---|---|---|
| [`path_fast_x.json`](path_fast_x.json) | Fast, basis *X*, distances 25 and 41: which sets of faults on the path defeat the released pipeline, and which do not | 2026-12-21 14:54 | Table S3 |
| [`path_accurate_x.json`](path_accurate_x.json) | the same for Accurate, basis *X*, distances 33 and 41 | 2026-12-22 04:17 | Table S3 |
| [`path_fast_z.json`](path_fast_z.json) | the same for Fast, basis *Z*, distances 25 and 33 | 2026-12-22 06:16 | Table S3 |
| [`path_accurate_z.json`](path_accurate_z.json) | the same for Accurate, basis *Z*, distances 33 and 41 | 2026-12-22 16:57 | Table S3 |
| [`other_network.json`](other_network.json) | three statements about the network of arXiv:2605.24531, made before any answer of it on the path existed | 2026-12-23 08:20 | Sec. S11 |
| [`all_sets.json`](all_sets.json) | both networks, all sets of up to (*d* - 1)/2 faults on the path, distances 9 to 17: the answer for five levels of trust | 2026-12-23 08:33 | Table S5 |
| [`trust_accurate.json`](trust_accurate.json) | the same for Accurate at distances 33 and 41 | 2026-12-23 08:52 | Table S5 |
| [`trust_fast.json`](trust_fast.json) | Fast, chosen sets at distances 25 and 41: the answer for five levels of trust | 2026-12-23 08:52 | Table S5 |
| [`both_pipelines.json`](both_pipelines.json) | 118 constructed sets at distance 41 that should defeat both released pipelines at once, or should not | 2026-12-23 10:52 | Table S5 |
| [`low_trust.json`](low_trust.json) | the lists of `all_sets.json` for the levels of trust 1/4 and 1/10 | 2026-12-23 11:18 | Table S5 |
| [`certified_sets.json`](certified_sets.json) | failing sets of an earlier study (doi:10.5281/zenodo.25459425), both networks and both bases, distances 9 to 21: the answer for seven levels of trust | 2026-12-23 12:16 | Table S5 |
| [`twins.json`](twins.json) | 260 pairs of twins at distances 19 to 41, chosen from the tables alone | 2026-12-23 18:46 | Table S6 |

```text
a6b432ee8fd6ad91209adb5d4ce63ad08f87fdda252d5f3931ed98d2ce4c882d  path_fast_x.json
ec200db4dd83f0b83ab2d43f208b20d24b6227e707fc60f50e26da00106c3cca  path_accurate_x.json
f2d471ed162957f3a2e16d725bc436861dfefad5f85bcf47f0fcc29379c97cc4  path_fast_z.json
128f90575da8a3805e25856156e327eaf1bf5c845eb748d85ccd0b481be94238  path_accurate_z.json
5a489d7ba16a594f32a2950605c65a91f78b62895c835a378622e7f044239c41  other_network.json
a5f75bba59b5ed7e151d04a6b31784b7045b25f4747f49791ecdde3c424af3d7  all_sets.json
c9a53b140437161e25d2784c0c9cf7d4cf85021335ccf8844dd63e80ba617b16  trust_accurate.json
37f4f218359913893fd0f069bf11754ce393fd3a7f89a1d56226ad0855c3674b  trust_fast.json
f6d9512df86702e6e30f1866cb7ebe3a203f4cbab2e8f30e2dbdf4385fb9b67c  both_pipelines.json
c421690a0907b53aee6fc4eca74bc610ac2bd87067bd8a7476b446c4ccae0543  low_trust.json
831cae6ba72b099d84d1cfb113fa901e5c217ea676f99417c48347ce17cab92a  certified_sets.json
c8f5d68e753d32a7c0dbbee61a84d50dbb1db0f4faeb3b027e55cb6ab17b6f73  twins.json
```

`sha256sum *.json` in this folder gives the same list. What we expected of the other measurements, and what came, is in [`paper/expectations.md`](../paper/expectations.md).
