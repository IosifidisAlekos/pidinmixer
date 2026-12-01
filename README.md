# PiDIn-Mixer

Pipeline-distributed inference of Mixer models (MLP-Mixer and Tiny Time Mixers) that transmits one short integer
code per token between devices.

In pipeline-parallel inference, every split point transmits the complete intermediate activation, i.e., N x D
values for N tokens and D channels. PiDIn-Mixer places every split point between the token-mixing and the
channel-mixing sublayers of a Mixer layer:

- The sending device computes the token mixing and encodes every row of its output with a learned linear
  projection and fixed per-dimension thresholds. It sends one code of b = d log2(L) bits per token, independently
  of the model width D.
- For codes of up to b_max bits, the receiving device reads the output of the channel-mixing sublayer from a table
  indexed by the code. The table also absorbs the computations of a nonlinear decoder.
- For longer codes, the receiving device decodes every row and computes the channel-mixing sublayer as an
  ordinary layer.

A trained model is converted in two steps: the code is first trained with the original network frozen, and then
all parameters are trained with distillation from the original model. The split model computes the same output
as the converted model.

## Results

Change against the original model, with the model split over two devices, as mean over three seeds. Accuracy
changes are in percentage points, and MSE changes are relative to the original MSE.

| Model, dataset | Original | 12 bits per token | 48 bits per token | 120 bits per token |
|---|---|---|---|---|
| MLP-Mixer-B/16, CIFAR-10 (accuracy, %) | 97.36 | -3.19 | -1.18 | -0.96 |
| MLP-Mixer-B/16, CIFAR-100 (accuracy, %) | 85.12 | -6.61 | -1.55 | -0.53 |
| TTM, ETTm1 (test MSE) | 0.2819 | +3.8% | +1.1% | +0.5% |
| TTM, ETTm2 (test MSE) | 0.1624 | +1.7% | +2.1% | +1.3% |
| TTM, Weather (test MSE) | 0.1424 | +0.4% | +0.5% | +0.2% |
| Data transmitted, MLP-Mixer (vs. FP32 activations) | | 2,048x less | 512x less | 205x less |
| Data transmitted, TTM, per channel (vs. FP32 activations) | | 192x less | 59x less | 25x less |

## Repository contents

```
train_mlp_mixer.py   fine-tune the pretrained MLP-Mixer-B/16 on CIFAR-10 / CIFAR-100 and convert it to PiDIn-MLP-Mixer
train_ttm.py         fine-tune the pretrained TTM r2 on ETTm1 / ETTm2 / Weather and convert it to PiDIn-TTM
test_mlp_mixer.py    evaluate a PiDIn-MLP-Mixer model file (downloads the dataset if it is not there)
test_ttm.py          evaluate a PiDIn-TTM model file (downloads the dataset if it is not there)
code/pidinmixer/     the library (row codes, split layer, tables, pipeline, training loops, TTM support)
code/tests/          test_exactness.py: the split model run from the codes gives the converted model's outputs
```

## Installation

Python 3.10 or newer, and a GPU (the scripts also run on a CPU, much more slowly).

```
git clone https://github.com/IosifidisAlekos/pidinmixer.git
cd pidinmixer
pip install -r requirements.txt
```

## Usage

Every script starts with a block of settings. A setting can be changed in the file, or on the command line with
the same name:

```
python train_mlp_mixer.py                          # CIFAR-10, 2 devices, 120 bits per token
python train_mlp_mixer.py --dataset cifar100 --d 6 # CIFAR-100, 12 bits per token (table on the receiving device)
python test_mlp_mixer.py --model_file models/pidin_mlp_mixer_cifar10_P2_b120_s0.pt

python train_ttm.py                                # ETTm1, 2 devices, 120 bits per patch row
python train_ttm.py --dataset weather --devices 3
python test_ttm.py --model_file models/pidin_ttm_ettm1_P2_b120_s0.pt
```

- The training scripts download the pretrained model and the dataset, fine-tune the original model, convert it,
  evaluate the split model, and save it in `models/` (with a `.json` file of its settings and results).
- `--original_checkpoint <file>` starts from an already fine-tuned original model and skips the fine-tuning.
- The bits per token are b = d log2(L) (`--d`, `--levels`). Codes of up to `--b_max` bits (default 16) use a
  table on the receiving device.
- `--quick_test true` runs every step on a small random model and random data, to check the installation.
- `python code/tests/test_exactness.py` checks that the split model, run from the codes, computes the same output
  as the converted model.

## Model files

The trained models are on the Hugging Face hub: https://huggingface.co/alekjo/pidinmixer

| File | Model | Result |
|---|---|---|
| `pidin_mlp_mixer_cifar10_P2_b120_s1.pt` | PiDIn-MLP-Mixer, CIFAR-10, 2 devices, 120 bits per token | test accuracy 96.35% (its original model: 97.44%) |
| `pidin_ttm_ettm1_P2_b120_s2.pt` | PiDIn-TTM, ETTm1, 2 devices, 120 bits per patch row | test MSE 0.2836 (its original model: 0.2836) |

These are the results of the two released models, each compared with the original model it was converted from.
The table in Results gives the means over three seeds of the runs in the paper, each with its own original model.

Each model was selected among three training runs (seeds 0, 1 and 2) by its validation result (accuracy or MSE),
without using the test set. The `.json` file next to each model holds its settings and results. To download and
evaluate the models:

```
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('alekjo/pidinmixer', 'pidin_mlp_mixer_cifar10_P2_b120_s1.pt', local_dir='models')"
python test_mlp_mixer.py --model_file models/pidin_mlp_mixer_cifar10_P2_b120_s1.pt

python -c "from huggingface_hub import hf_hub_download; hf_hub_download('alekjo/pidinmixer', 'pidin_ttm_ettm1_P2_b120_s2.pt', local_dir='models')"
python test_ttm.py --model_file models/pidin_ttm_ettm1_P2_b120_s2.pt
```

## Notes

- MLP-Mixer: `test_mlp_mixer.py` runs the split model device by device. The message of a sending device holds only
  the codes: one integer per token, or the d levels of every token for codes longer than b_max bits.
- TTM reshapes its activations between backbone levels and has an adapter between backbone and decoder, so it is
  not cut into separate programs. Instead, every split layer encodes its input as the sending device does and
  decodes the message as the receiving device does, inside TTM's forward pass. TTM also needs the mean and the
  standard deviation of every series (64 bits per channel), which are counted in all message sizes.
- Datasets: CIFAR-10 and CIFAR-100 through torchvision, ETTm1 and ETTm2 from the ETDataset GitHub repository, and
  Weather from the Hugging Face dataset `thuml/Time-Series-Library`. Standard splits are used (CIFAR: a fixed 10%
  of the training images for validation; ETT: 12/4/4 months; Weather: 70/10/20%).

## Citation

If you use this code, please cite:

```
@article{iosifidis2026pidinmixer,
  title   = {Distributed Inference of Mixers via Pipelined Lookup-table Encoding},
  author  = {Iosifidis, Alexandros},
  year    = {2026},
  journal = {arXiv:2611.39396}
}
```

## Acknowledgment

We acknowledge funding from the European Union's Horizon Europe research and innovation actions under grant
agreement No 101298393. The work only reflects the authors' views. The EU Agency is not responsible for any use
that may be made of the information it contains.

## License

MIT License. See [LICENSE](LICENSE).
