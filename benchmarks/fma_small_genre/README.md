![FMA Small](assets/header.png)

[Paper](https://arxiv.org/abs/1612.01840) · [Homepage](https://github.com/mdeff/fma) · [Dataset](https://os.unil.cloud.switch.ch/fma/fma_small.zip) · [Licence](https://creativecommons.org/licenses/by/4.0/) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance fma_small_genre --write) -->
| At a glance | FMA Small |
|---|---|
| **Task** | Sound classification · audio |
| **Modality** | Audio |
| **Size** | 6 397 training / 800 validation / 800 test · 8 classes |
| **Headline** | Accuracy (`acc`) · chance 12 % |
| **Data** | Public download; fetched unattended · 8 GB of media · how: [setup.md](setup.md) |
| **Licence** | Metadata CC BY 4.0 (mdeff/fma README); the audio is distributed under the licence each artist chose, per track in tracks.csv ('track', 'license'), mostly Creative Commons BY / BY-NC / BY-NC-SA / BY-NC-ND; code MIT |
| **Protocol** | Version 1 · scorer `clf` · needs yavih >=1.2,<2 · `yavih bench fetch fma_small_genre` |
<!-- yavih:glance end -->

## The task

Listen to a thirty-second excerpt of a song and name its genre, one of eight: Electronic, Experimental, Folk,
Hip-Hop, Instrumental, International, Pop or Rock. Every track has exactly one top-level genre, the root of the
genres its artist tagged it with on the Free Music Archive, and the eight genres are equally frequent.

![Five seconds of two FMA test tracks, waveform over mel spectrogram, each with its genre](assets/preview.png)

## The data

FMA, the Free Music Archive dataset (Defferrard et al., ISMIR 2017), is built from the free-music site of the same
name: 106 574 Creative Commons tracks with their artist, album and genre metadata. Its `small` subset is 8 000
thirty-second MP3 excerpts, 1 000 per genre, cut from the middle of each track; most are 44.1 kHz stereo, a few are
48 or 22.05 kHz or mono. The authors split the subset 80/10/10 into training (6 400), validation (800) and test (800)
so that no artist appears in two splits, which keeps an artist's sound from leaking from training into test.

Six files of the archive are broken, as the authors' errata note: three hold no audio and are left out here, and
three decode only for their first 0.5 to 1.6 seconds and are kept. The metadata is CC BY 4.0; each track keeps the
licence its artist chose, mostly Creative Commons with a non-commercial clause. It is a public 7.7 GB download.

## How it is scored

A probe trained on the frozen features of the training tracks names the genre of each of the 800 test tracks, and
the score is accuracy on the official test split. The FMA paper proposes this task and measures its genre baselines
the same way, by accuracy on the test split, but reports them for the larger medium subset only. With 100 test tracks
per genre, chance is 12.5 %, and so is the floor, a model that always answers the most frequent training genre. The
probe trains on every training track and stops at the epoch that does best on the official validation split, whose
artists appear in neither training nor test; validation tracks are never scored.

Not this benchmark: the X-ARES and ICME 2025 audio-encoder suites also run FMA small, but they score 10-second
crops of each excerpt as separate samples, and both their validation and their test archive hold the 800 official
validation tracks, so they never score the official test tracks used here and their accuracies are not comparable.
FMA medium, large and full are larger subsets with more genres, and the top-level genre task here is not the
multi-label all-genres task of the paper.

## Citation

```bibtex
@inproceedings{fma_dataset,
  title = {{FMA}: A Dataset for Music Analysis},
  author = {Defferrard, Micha\"el and Benzi, Kirell and Vandergheynst, Pierre and Bresson, Xavier},
  booktitle = {18th International Society for Music Information Retrieval Conference (ISMIR)},
  year = {2017},
  archiveprefix = {arXiv},
  eprint = {1612.01840},
  url = {https://arxiv.org/abs/1612.01840},
}
```
