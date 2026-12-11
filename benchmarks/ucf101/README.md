![UCF101](assets/header.png)

[Paper](https://arxiv.org/abs/1212.0402) · [Homepage](https://www.crcv.ucf.edu/data/UCF101.php) · [Splits](https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance ucf101 --write) -->
| At a glance | UCF101 |
|---|---|
| **Task** | Video classification · visual |
| **Modality** | Video |
| **Size** | 3 783 fold g01_07 / 3 734 fold g08_14 / 3 696 fold g15_21 / 2 107 fold g22_25 · 101 classes |
| **Headline** | Mean accuracy over the folds (`acc_mean`) · chance 0.99 % |
| **Data** | Public download; fetched unattended · 7.2 GB of media · how: [setup.md](setup.md) |
| **Licence** | None stated on the official page (checked 2026-12-08; "© Copyright 2011 CRCV"); YouTube clips distributed by UCF CRCV for research; cite the technical report. |
| **Protocol** | Version 1 · scorer `ucf101` (the folder's own) · needs yavih >=1.2,<2 · `yavih bench fetch ucf101` |
<!-- yavih:glance end -->

## The task

Watch a short clip of a person doing something and name the action, out of 101: `ApplyEyeMakeup`, `Basketball`,
`PlayingCello`, `PommelHorse`, `Rowing`, `YoYo`, … The actions fall into five broad types: sports, playing a
musical instrument, body motion alone (push-ups, lunges), interaction with an object (knitting, mixing batter) and
interaction with another person (haircut, head massage). Every clip shows one action and has exactly one label.

Most clips are recognisable from a single frame, because the scene and the objects in it go with the action: a
pool, a horse, a cello. UCF101 measures how well a model's features separate everyday and sports actions, more than
how well it follows motion.

![Six frames of one clip of split 1's test block, a cricket shot: the bowler delivers, the batsman plays it](assets/preview.png)

![The same shot in motion](assets/clip.gif) · [mp4](assets/clip.mp4)

## The data

UCF101 (Khurram Soomro, Amir Roshan Zamir and Mubarak Shah, UCF CRCV, 2012) is 13 320 clips cut from YouTube
videos. Each class has 25 groups of 4 to 7 clips, and the clips of one group come from one longer video, so they
share the person, the place and the camera. The clips are low-resolution Xvid AVI files, 320 x 240 at 25 or 29.97
fps, between 1 and 71 seconds long (median 6.5 s); about half of them, in 51 classes, keep their soundtrack.

The authors fix three train/test splits by group: split 1 tests groups 1 to 7, split 2 groups 8 to 14 and split 3
groups 15 to 21, each training on the other 18 groups, so groups 22 to 25 are always in training. Keeping a group
on one side matters: clips of one video in both training and test inflate the score. Each split tests about 3 700
clips and trains on about 9 600. The data is a public 6.9 GB download from the authors' page with no account or
agreement; the page states no licence, so treat it as research data and cite the report.

## How it is scored

For each split, a probe trained on frozen video features of the training clips names the action of each test clip,
and the split's score is top-1 accuracy over its test clips. The headline is the mean of the three, the number the
authors' page asks for; the three per-split accuracies are reported next to it. The features are extracted once and
the probe is trained three times; each time it sets aside about a tenth of the split's training clips, as whole
source videos, and stops at the epoch that does best on them. Top-1 accuracy is the quantity
[SEVERE](https://github.com/fmthoker/SEVERE-BENCHMARK)'s linear evaluation reports on split 1; the probe and its
training recipe are yavih's own, and the average over the three splits is the dataset authors' protocol. Chance is
1 in 101 (about 1 %), and the floor, a model that always answers the most frequent training action of each split,
also scores about 1 %: the classes are nearly balanced.

Not this benchmark: split 1 alone, which SEVERE and many frozen-feature papers report (it is the first per-split
number here); the 25-fold leave-one-group-out protocol of the authors' 2012 report; the 51-class audio-visual subset
used by AV-SUPERB and MVEB; and UCF101-24, the 24-class detection subset with boxes.

## Reference numbers

The authors' page lists their bag-of-words baseline at 43.90 % over the three splits. Published models are mostly
fine-tuned end to end, or scored with several clips per test video, so their numbers place a model but are not
comparable with a single-view frozen probe.

## Citation

```bibtex
@techreport{soomro2012ucf101,
  title       = {{UCF101}: A Dataset of 101 Human Actions Classes From Videos in The Wild},
  author      = {Soomro, Khurram and Zamir, Amir Roshan and Shah, Mubarak},
  institution = {Center for Research in Computer Vision, University of Central Florida},
  number      = {CRCV-TR-12-01},
  year        = {2012},
  eprint      = {1212.0402},
  archivePrefix = {arXiv}
}

@inproceedings{thoker2022severe,
  title     = {How Severe Is Benchmark-Sensitivity in Video Self-supervised Learning?},
  author    = {Thoker, Fida Mohammad and Doughty, Hazel and Bagad, Piyush and Snoek, Cees G. M.},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2022}
}
```
