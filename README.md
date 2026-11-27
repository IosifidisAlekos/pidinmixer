# PiDIn-Mixer

Pipeline-distributed inference of Mixer models (MLP-Mixer and Tiny Time Mixers) that transmits one short integer
code per token between devices.

A trained Mixer model is split over P devices. The last layer of every sending device is split between its
token-mixing and channel-mixing sublayers: the sending device computes the token mixing and encodes every row of its
output with a learned linear projection and fixed per-dimension thresholds, and sends one code of
b = d log2(L) bits per token. For codes of up to b_max bits, the receiving device reads the output of the
channel-mixing sublayer from a table indexed by the code; for longer codes, it decodes every row and computes the
channel-mixing sublayer as an ordinary layer. A trained model is converted in two steps: the code is first trained
with the original network frozen, and then all parameters are trained with distillation from the original model.

## Contents

train_mlp_mixer.py   fine-tune the pretrained MLP-Mixer-B/16 on CIFAR-10 / CIFAR-100 and convert it to PiDIn-MLP-Mixer
train_ttm.py         fine-tune the pretrained TTM r2 on ETTm1 / ETTm2 / Weather and convert it to PiDIn-TTM
test_mlp_mixer.py    evaluate a PiDIn-MLP-Mixer model file (downloads the dataset if it is not there)
test_ttm.py          evaluate a PiDIn-TTM model file (downloads the dataset if it is not there)
code/pidinmixer/     the library: quant (row codes), layer (split layer, tables, encode / decode),
                     mixer (MLP-Mixer and its device-by-device pipeline), data (CIFAR), train (training loops),
                     ttm (Tiny Time Mixers), checkpoint (model files), settings (settings blocks of the scripts)
code/tests/          test_exactness.py: the split model run from the codes gives the converted model's outputs

## Installation

Python 3.10 or newer and a GPU (the scripts also run on a CPU, much more slowly).

pip install -r requirements.txt

## Use

Every script starts with a block of settings, which can be changed in the file or on the command line with the
same names:

python train_mlp_mixer.py                          # CIFAR-10, 2 devices, 120 bits per token
python train_mlp_mixer.py --dataset cifar100 --d 6 # CIFAR-100, 12 bits per token (table on the receiving device)
python test_mlp_mixer.py --model_file models/pidin_mlp_mixer_cifar10_P2_b120_s0.pt

python train_ttm.py                                # ETTm1, 2 devices, 120 bits per patch row
python train_ttm.py --dataset weather --devices 3
python test_ttm.py --model_file models/pidin_ttm_ettm1_P2_b120_s0.pt

- The training scripts download the pretrained model and the dataset, fine-tune the original model, convert it,
  evaluate the split model and save `models/pidin_<model>_<dataset>_P<devices>_b<bits>_s<seed>.pt` (and a `.json`
  file with the settings and results). The fine-tuned original model is saved too.
- An already fine-tuned original model can be given with `--original_checkpoint <file>`; the fine-tuning is then
  skipped.
- The bits per token are b = d log2(L) (`--d`, `--levels`). Codes of up to `--b_max` bits (default 16) use a table
  on the receiving device.
- `--quick_test true` runs every step on a small random model and random data in a few minutes on a CPU, to check
  the installation; its results are meaningless.
- Check of the implementation: `python code/tests/test_exactness.py`.

## Settings and results of our experiments

The default settings are those of our experiments: original MLP-Mixer-B/16 fine-tuned for 40 epochs (SGD, learning
rate 0.01), original TTM with decoder and head fine-tuned for 20 epochs (AdamW, learning rate 1e-3); conversion with
L = 4 levels, a linear encoder, a decoder MLP of hidden width 768, step 1 for 40 epochs (learning rate 1e-3) and
step 2 for 40 epochs (learning rates 5e-5 for MLP-Mixer and 1e-4 for TTM for the original weights, 1e-4 for the
code), learned temperatures (learning rate 1e-2), AdamW without weight decay, cosine schedule, best validation
epoch kept. The default number of devices and code length (P = 2, 120 bits) are those of our best results.

Results of our experiments (mean ± standard deviation over three seeds, each with its own original model;
a single run can differ):

| model and dataset | devices | bits per token | original | PiDIn-Mixer |
|---|---|---|---|---|
| MLP-Mixer-B/16, CIFAR-10 (accuracy, %) | 2 | 120 | 97.36 ± 0.07 | 96.40 ± 0.10 |
| MLP-Mixer-B/16, CIFAR-10 (accuracy, %) | 2 | 12 | 97.36 ± 0.07 | 94.17 ± 0.47 |
| TTM, ETTm1 (test MSE) | 2 | 120 | 0.2819 ± 0.0013 | 0.2834 ± 0.0006 |
| TTM, ETTm1 (test MSE) | 2 | 12 | 0.2819 ± 0.0013 | 0.2927 ± 0.0012 |

## Notes

- MLP-Mixer: the test script runs the split model device by device; the sending device's message holds only the
  codes (one integer per token, or the d levels of every token for codes longer than b_max bits).
- TTM reshapes its activations between backbone levels and has an adapter between backbone and decoder, so it is
  not cut into separate programs: every split layer encodes its input as the sending device does and decodes the
  message as the receiving device does, inside TTM's forward pass. TTM also needs the mean and the standard deviation
  of every series (64 bits per channel), which are counted in all message sizes.
- Datasets: CIFAR through torchvision; ETTm1 and ETTm2 from the ETDataset GitHub repository; Weather from the
  Hugging Face dataset `thuml/Time-Series-Library`. Standard splits (CIFAR: a fixed 10% of the training images for
  validation; ETT: 12/4/4 months; Weather: 70/10/20%).
