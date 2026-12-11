![LibriCount](assets/header.png)

[Paper](https://arxiv.org/abs/1712.04555) · [Dataset](https://doi.org/10.5281/zenodo.1216072) · [CountNet](https://github.com/faroit/CountNet) · [HEAR](https://hearbenchmark.com) · [Licence](https://creativecommons.org/licenses/by/4.0/) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance libricount --write) -->
| At a glance | LibriCount |
|---|---|
| **Task** | Sound classification · audio |
| **Modality** | Audio |
| **Size** | 5 720 in folds fold00–fold04 (1 144 each) · 11 classes |
| **Headline** | `top1_acc_mean` · chance 9.1 % |
| **Data** | Public download; fetched unattended · 0.92 GB of media · how: [setup.md](setup.md) |
| **Licence** | CC BY 4.0 (Zenodo record 1216072) |
| **Protocol** | Version 1 · scorer `clf` · needs yavih >=1.2,<2 · `yavih bench fetch libricount` |
<!-- yavih:glance end -->

## The task

Listen to five seconds of overlapping speech and say how many people are talking: any number from 0 to 10. The
clips are synthetic cocktail parties: each mixes utterances of different speakers at the same level, all talking
for most of the five seconds, so a model cannot count turns; it has to tell voices apart inside a dense mixture.
A clip of three overlapping voices expects the answer `3`; a clip with nobody speaking expects `0`. The answer is
one of eleven classes, and only the exact count is right.

![One speaker and eight overlapping speakers in five seconds: waveform over mel spectrogram](assets/preview.png)

## The data

LibriCount (Stöter, Chakrabarty, Edler and Habets, ICASSP 2018 and IEEE/ACM TASLP 2019) is the public evaluation
set of CountNet, the authors' speaker-counting network. Each of its 5 720 clips is a 5-second, 16 kHz mono mixture
of 0 to 10 utterances from LibriSpeech's test-clean read audiobooks, mixed at 0 dB so no voice dominates, with 520
clips for every count. The mixtures draw on 40 speakers, about as many women as men, and each clip comes with an
annotation of who speaks and when, found by voice activity detection.

The authors released no split of it (their training mixtures, built from other LibriSpeech speakers, are not
public), so the splits are HEAR 2021's: the 5 720 clips shuffled into five folds of 1 144. HEAR draws the folds over
files, so every speaker's voice appears in every fold. The archive is public on Zenodo under CC BY 4.0, 0.83 GB,
fetched unattended.

## How it is scored

Each fold is held out once: a probe trained on frozen features of the other four folds names the count of the
held-out clips, and the score is HEAR's top-1 accuracy, averaged over the five folds. The scoring code is HEAR's own
([hear-eval-kit](https://github.com/hearbenchmark/hear-eval-kit)), and the folds are re-derived from the archive's
file names exactly as [hear-preprocess](https://github.com/hearbenchmark/hear-preprocess) built them; HEAR's own
build of the task, public on [Zenodo](https://doi.org/10.5281/zenodo.6332517), has the same folds clip by clip. With
eleven balanced counts, chance is one in eleven (9.1 %); the floor, always answering the most frequent training
count, is 7.8 %.

Exact-match accuracy counts a near miss (7 for 8) as wrong. The dataset's authors score counts by their mean
absolute error instead, and that error is reported alongside, computed with their own code from the
[CountNet](https://github.com/faroit/CountNet) repository on the probe's predicted count, overall and per true count.

Not this benchmark: the CountNet papers' numbers, from networks trained on mixtures of other speakers and tested
once on these clips, which a five-fold probe does not reproduce; and HEAR's own leaderboard, which trains an MLP on
three folds with a grid search where this probe trains on four, so its numbers are close relatives, not the same
numbers.

## Citation

```bibtex
@inproceedings{stoter2018classification,
  title = {Classification vs. Regression in Supervised Learning for Single Channel Speaker Count Estimation},
  author = {St{\"o}ter, Fabian-Robert and Chakrabarty, Soumitro and Edler, Bernd and Habets, Emanu{\"e}l A. P.},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year = {2018},
  url = {https://ieeexplore.ieee.org/document/8462159}
}

@article{stoter2019countnet,
  title = {{CountNet}: Estimating the Number of Concurrent Speakers Using Supervised Learning},
  author = {St{\"o}ter, Fabian-Robert and Chakrabarty, Soumitro and Edler, Bernd and Habets, Emanu{\"e}l A. P.},
  journal = {IEEE/ACM Transactions on Audio, Speech, and Language Processing},
  year = {2019},
  url = {https://ieeexplore.ieee.org/document/8506601}
}

@dataset{stoter2018libricount,
  title = {{LibriCount}, a dataset for speaker count estimation},
  author = {St{\"o}ter, Fabian-Robert and Chakrabarty, Soumitro and Habets, Emanu{\"e}l and Edler, Bernd},
  publisher = {Zenodo},
  year = {2018},
  doi = {10.5281/zenodo.1216072}
}

@inproceedings{turian2022hear,
  title = {{HEAR}: Holistic Evaluation of Audio Representations},
  author = {Turian, Joseph and Shier, Jordie and Khan, Humair Raj and Raj, Bhiksha and Schuller, Bj{\"o}rn W. and Steinmetz, Christian J. and Malloy, Colin and Tzanetakis, George and Velarde, Gissel and McNally, Kirk and Henry, Max and Pinto, Nicolas and Noufi, Camille and Clough, Christian and Herremans, Dorien and Fonseca, Eduardo and Engel, Jesse and Salamon, Justin and Esling, Philippe and Manocha, Pranay and Watanabe, Shinji and Jin, Zeyu and Bisk, Yonatan},
  booktitle = {Proceedings of the NeurIPS 2021 Competitions and Demonstrations Track},
  series = {Proceedings of Machine Learning Research},
  volume = {176},
  pages = {125--145},
  year = {2022}
}
```
