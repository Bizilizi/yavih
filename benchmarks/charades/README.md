![Charades](assets/header.png)

[Paper](https://arxiv.org/abs/1604.01753) · [Homepage](https://prior.allenai.org/projects/charades) · [Dataset](https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance charades --write) -->
| At a glance | Charades |
|---|---|
| **Task** | Video classification, multi-label · visual, temporal |
| **Modality** | Video |
| **Size** | 7 811 train / 1 814 test · 157 classes |
| **Headline** | Mean average precision (`map`) · chance 5.7 % |
| **Data** | Public download; fetched unattended · 16 GB of media · how: [setup.md](setup.md) |
| **Licence** | Charades licence for non-commercial use (license.txt in Charades.zip, The Allen Institute for Artificial Intelligence 2016): use by academic, non-profit or government-sponsored researchers, and for evaluation elsewhere; no use in a … |
| **Protocol** | Version 1 · scorer `clf` · needs yavih >=1.2,<2 · `yavih bench fetch charades` |
<!-- yavih:glance end -->

## The task

Watch a home video, typically half a minute long, and say which everyday activities happen in it. In one test
video a person tidies a bed, then picks up a pillow and throws it on the bed; its labels are `Tidying up a
blanket/s`, `Taking a pillow from somewhere`, `Holding a pillow`, `Throwing a pillow somewhere` and `Putting a
pillow somewhere`. The answer is every one of the 157 Charades actions that occurs anywhere in the video: a labelled
video has about six of them in training and nine in test, and they overlap in time.

Many classes differ only in the object (`Holding a book`, `Holding a pillow`, `Holding a phone/camera`) or in what
is done with it (`Opening a book`, `Closing a book`, `Throwing a book somewhere`), and the actions are ordinary,
often brief and filmed in cluttered rooms. Telling them apart takes fine object-verb distinctions and keeping
several co-occurring actions at once, which is why yavih tags the benchmark temporal as well as visual.

![Sampled Charades classes with their number of test videos](assets/preview.png)

## The data

Charades (Sigurdsson et al., ECCV 2016) was made by crowdsourcing at the Allen Institute for AI: workers wrote short
scripts of household activities, other workers acted them out at home and filmed themselves, and a third group
annotated which actions occur and when. The release has 9 848 videos of 267 people in 15 kinds of rooms, typically
about 30 seconds long; yavih reads the authors' 480p copy of the videos. The official split assigns each person to
either training or test, so no actor appears in both: 7 985 training and 1 863 test videos, of which 174 and 49 have
no annotated action and are left out, as the official evaluation leaves them out.

The data is a public download from AI2 (16.3 GB of video and a 3.5 MB annotation archive, no account). Its licence
allows academic, non-profit and government research use and evaluation; it forbids commercial use, publishing
modified data and passing the data on to anyone else, and asks that the people filmed be treated with respect. For
that reason this page shows class names and no footage.

## How it is scored

A probe trained on frozen video features of the 7 811 labelled training videos scores every class for each of the
1 814 labelled test videos. For each class the test videos are ranked by that score and the average precision is
computed; the headline is the mean over the 157 classes (mAP). This is the measure of the authors' own evaluation
script, `Charades_v1_classify.m`, which ships with the annotations, and yavih computes the same quantity. A model
that gives every video the same score per class (the floor) earns each class's share of positives, 5.7 % on
average; random scores earn slightly more, about 6.1 %, because a random ranking lifts the average precision
of rare classes.

Not this benchmark: Charades temporal localisation (per-frame mAP), Charades-STA moment retrieval, Charades-Ego,
the hidden 2017 challenge test set, and numbers from models fine-tuned end to end or averaged over many clips and
crops per video (as SEVERE and most video papers report), or VideoGLUE's PR-AUC on its own 6-fps clips.

## Citation

```bibtex
@inproceedings{sigurdsson2016hollywood,
  title     = {Hollywood in Homes: Crowdsourcing Data Collection for Activity Understanding},
  author    = {Sigurdsson, Gunnar A. and Varol, G{\"u}l and Wang, Xiaolong and Farhadi, Ali and Laptev, Ivan and
               Gupta, Abhinav},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2016}
}
```
