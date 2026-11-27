"""PiDIn-Mixer: pipeline-distributed inference of Mixer models (MLP-Mixer, Tiny Time Mixers) that transmits one
short integer code per token between devices.

Modules: quant (row codes), layer (split layer, tables, encode/decode), mixer (MLP-Mixer and its device-by-device
pipeline), data (CIFAR), train (MLP-Mixer training loops), ttm (Tiny Time Mixers), checkpoint (model files),
settings (settings blocks of the scripts).
"""
__version__ = "1.0.0"
