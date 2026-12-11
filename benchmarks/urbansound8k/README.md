![UrbanSound8K](assets/header.png)

[Paper](https://dl.acm.org/doi/10.1145/2647868.2655045) · [Homepage](https://urbansounddataset.weebly.com/urbansound8k.html) · [Dataset](https://zenodo.org/records/1203745) · [Licence](https://creativecommons.org/licenses/by-nc/4.0/) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance urbansound8k --write) -->
| At a glance | UrbanSound8K |
|---|---|
| **Task** | Sound classification · audio |
| **Modality** | Audio |
| **Size** | 873 fold 1 / 888 fold 2 / 925 fold 3 / 990 fold 4 / 936 fold 5 / 823 fold 6 / 838 fold 7 / 806 fold 8 / 816 fold 9 / 837 fold 10 · 10 classes |
| **Headline** | Mean accuracy over the folds (`acc_mean`) · chance 10 % |
| **Data** | Public download; fetched unattended · 7.1 GB of media · how: [setup.md](setup.md) |
| **Licence** | CC BY-NC 4.0 as the Zenodo record states (the archive's README says CC BY-NC 3.0); per-clip Freesound attributions in FREESOUNDCREDITS.txt |
| **Protocol** | Version 1 · scorer `clf` · needs yavih >=1.2,<2 · `yavih bench fetch urbansound8k` |
<!-- yavih:glance end -->

## The task

Hear a short excerpt of city sound and name its one source: an air conditioner, a car horn, children playing, a
dog barking, a drill, an idling engine, a gunshot, a jackhammer, a siren or street music. The excerpts last at most
four seconds, some only a fraction of a second (a single bark or shot), and every one belongs to exactly one of the
ten classes. Many are noisy street recordings in which the labelled sound sits in the background.

![Two UrbanSound8K clips, waveform over mel spectrogram, each with its class](assets/preview.png)

## The data

UrbanSound8K (Justin Salamon, Christopher Jacoby and Juan Pablo Bello, NYU, ACM Multimedia 2014) is 8 732 excerpts
cut from 1 297 field recordings that people uploaded to Freesound. The authors marked each occurrence of a sound in
a recording, cut it into slices of at most 4 s, and rated whether it was in the foreground or the background. Every
clip keeps the format of its original upload, so sample rates run from 8 kHz to 192 kHz and most clips are stereo.
Seven classes have 1 000 clips; siren has 929, car horn 429 and gun shot 374.

The clips come in ten predefined folds of 806 to 990 clips, with the slices of one recording kept in one fold, so
that a model never hears the test recording in training (five recordings that hold two different sounds straddle two
folds). The dataset is licensed CC BY-NC (non-commercial use only) and is a public download of 6 GB.

## How it is scored

Each fold is held out once: a probe trained on the other nine folds names the classes of the held-out clips, and the
score is the accuracy averaged over the ten folds, as the dataset's authors ask and as the X-ARES and ICME 2025 audio
encoder benchmarks ([X-ARES](https://github.com/jimbozhang/xares)) report it. Accuracy fits a single-label task
whose classes are roughly balanced; chance is 10 %, and the floor, a model that always answers the most frequent
training class, scores about 10 %. Each probe picks the epoch it stops at on whole recordings set aside from its
nine training folds (about a tenth of the clips), never on slices of a recording it was fitted on.

Not this benchmark: a random train/test split or a 5-fold cross-validation over the pooled clips (the dataset page
warns that both inflate the score and are not comparable), the accuracy of one fold alone, the shuffled 5-fold
variant of the MTEB toolkit, and MAEB's UrbanSound8K entry, which is text-to-audio retrieval.

## Reference numbers

The paper's best baseline, an SVM on MFCC statistics, reaches just under 70 % mean accuracy (Salamon et al. 2014,
Figure 3a; the paper gives it as a plot); a convolutional network with data augmentation reaches 79 % (Salamon and
Bello, IEEE SPL 2017). These models are trained on the task; a probe on frozen features from a general audio encoder
is a different measurement.

## Citation

```bibtex
@inproceedings{salamon2014dataset,
  title = {A Dataset and Taxonomy for Urban Sound Research},
  author = {Salamon, Justin and Jacoby, Christopher and Bello, Juan Pablo},
  booktitle = {Proceedings of the 22nd {ACM} International Conference on Multimedia},
  year = {2014},
  pages = {1041--1044},
  doi = {10.1145/2647868.2655045}
}

@inproceedings{zhang2025xares,
  title={X-ARES: A Comprehensive Framework for Assessing Audio Encoder Performance},
  author={Zhang, Junbo and Dinkel, Heinrich and Niu, Yadong and Liu, Chenyu and Cheng, Si and Zhao, Anbei and Luan, Jian},
  booktitle={Interspeech 2025},
  year={2025}
}
```
