![FSDKaggle2018](assets/header.png)

[Paper](https://arxiv.org/abs/1807.09902) · [Homepage](https://dcase.community/challenge2018/task-general-purpose-audio-tagging) · [Dataset](https://zenodo.org/records/2552860) · [Licence](https://creativecommons.org/licenses/by/4.0/) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance fsd18_kaggle --write) -->
| At a glance | FSDKaggle2018 |
|---|---|
| **Task** | Sound classification · audio |
| **Modality** | Audio |
| **Size** | 9 473 train / 1 600 test · 41 classes |
| **Headline** | `map_at_3` · chance 4.5 % |
| **Data** | Public download; fetched unattended · 6.4 GB of media · how: [setup.md](setup.md) |
| **Licence** | Dataset CC BY 4.0 (FSDKaggle2018.doc/LICENSE-DATASET); per clip CC0, CC BY or CC BY-NC (3 train clips), as listed in the license column of the two metadata CSVs |
| **Protocol** | Version 1 · scorer `clf` · needs yavih >=1.2,<2 · `yavih bench fetch fsd18_kaggle` |
<!-- yavih:glance end -->

## The task

Hear a Freesound clip and name the one sound in it: a saxophone, a cough, a barking dog, keys jangling, a microwave
oven. There are 41 classes from Google's AudioSet Ontology, most of them musical instruments, human sounds and
domestic sounds, and every clip belongs to exactly one. Clips run from 0.3 to 30 seconds, half of them shorter than
four.

![Two FSDKaggle2018 clips, waveform over mel spectrogram, each with its class](assets/preview.png)

## The data

FSDKaggle2018 (Fonseca et al., DCASE 2018 Workshop) is 11 073 clips of 44.1 kHz mono audio uploaded by Freesound
users, about 20 hours in all, made for Task 2 of the DCASE 2018 Challenge, which ran on Kaggle as the "Freesound
General-Purpose Audio Tagging Challenge". The labels started from a mapping of Freesound tags to AudioSet classes,
and people then checked part of them. The train set is 9 473 clips, 94 to 300 per class; the labels of 3 710 of
them were verified by a person, the other 5 763 were not (the organisers estimate at least 65 to 70 % of those are
correct). The test set is 1 600 clips, 25 to 110 per class, all verified; during the competition 301 of them fed
the public leaderboard and 1 299 the private one. A test clip never comes from a Freesound sound that is also in
train.

The dataset is licensed CC BY 4.0 as a whole; each clip keeps its uploader's licence (CC0, CC BY, or CC BY-NC for
three train clips). It is a public download of 4.6 GB from Zenodo.

## How it is scored

A probe trained on all 9 473 train clips, the unverified ones included, names the class of each of the 1 600 test
clips. The headline is the metric the competition was ranked by, mean average precision at 3 (MAP@3): a clip earns 1
when its class is the top guess, 1/2 when it is second, 1/3 when third and nothing otherwise, computed by
[the official DCASE 2018 baseline's evaluation code](https://github.com/DCASE-REPO/dcase2018_baseline/tree/master/task2). Next to it, yavih reports accuracy, the metric
[the X-ARES benchmark](https://github.com/jimbozhang/xares) and the ICME 2025 audio encoder challenge score this task with (as "FSD18-Kaggle"). Chance is
4.5 % MAP@3 and 2.4 % accuracy; the floor, a model that always answers the most frequent training class, earns
6.0 % MAP@3 and 2.8 % accuracy.

Not this benchmark: a model trained only on the 3 710 verified train clips (MTEB's `FSDKaggle2018Classification`),
a score on the private or public leaderboard part alone, and FSDKaggle2019, the 80-class multi-label sequel.
yavih scores frozen features with a fixed probe whose training clips never include the test set; X-ARES picks its
probe's checkpoint on the test set, so its numbers are not comparable with these.

## Reference numbers

The official baseline, a three-layer CNN on log-mel features trained end to end, reaches 0.70 MAP@3 on the test set
(Fonseca et al. 2018). Models trained end to end are not comparable with a frozen-feature probe.

## Citation

```bibtex
@inproceedings{fonseca2018general,
  title = {General-purpose Tagging of Freesound Audio with {AudioSet} Labels: Task Description, Dataset, and Baseline},
  author = {Fonseca, Eduardo and Plakal, Manoj and Font, Frederic and Ellis, Daniel P. W. and Favory, Xavier and Pons, Jordi and Serra, Xavier},
  booktitle = {Proceedings of the Detection and Classification of Acoustic Scenes and Events 2018 Workshop (DCASE2018)},
  year = {2018}
}

@inproceedings{zhang2025xares,
  title = {{X-ARES}: A Comprehensive Framework for Assessing Audio Encoder Performance},
  author = {Zhang, Junbo and Dinkel, Heinrich and Niu, Yadong and Liu, Chenyu and Cheng, Si and Zhao, Anbei and Luan, Jian},
  booktitle = {Interspeech 2025},
  year = {2025}
}
```
