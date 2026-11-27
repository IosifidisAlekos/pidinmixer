"""CIFAR-10 / CIFAR-100 for PiDIn-MLP-Mixer: 32 x 32 images resized to the model's input size, a fixed 10% of the
training images held out for validation, and a quick-test mode with small random tensors."""
import torch

NUM_CLASSES = dict(cifar10=10, cifar100=100)


def _cls(dataset):
    import torchvision.datasets as D
    if dataset not in NUM_CLASSES:
        raise ValueError(f"dataset must be one of {sorted(NUM_CLASSES)}, not {dataset!r}")
    return D.CIFAR10 if dataset == "cifar10" else D.CIFAR100


def cifar_available(root, dataset):
    """True if the training and test files of the dataset are already below root (no download)."""
    cls = _cls(dataset)
    try:
        cls(root, train=True, download=False)
        cls(root, train=False, download=False)
        return True
    except RuntimeError:                        # torchvision: "Dataset not found or corrupted"
        return False


def ensure_cifar(root, dataset, log=print):
    """Download the dataset below root unless it is already there."""
    if cifar_available(root, dataset):
        log(f"{dataset}: found below {root}")
        return
    log(f"{dataset}: not found below {root}, downloading")
    cls = _cls(dataset)
    cls(root, train=True, download=True)
    cls(root, train=False, download=True)


def datasets(s, mean, std):
    """(training set with augmentation, the same images without augmentation, test set).
    s: settings with dataset, data_root, img, quick_test."""
    if s.quick_test:
        g = torch.Generator().manual_seed(0)
        mk = lambda n: torch.utils.data.TensorDataset(torch.randn(n, 3, s.img, s.img, generator=g),
                                                      torch.randint(0, NUM_CLASSES[s.dataset], (n,), generator=g))
        tr = mk(64)
        return tr, tr, mk(32)
    import torchvision.transforms as T
    cls = _cls(s.dataset)
    ttr = T.Compose([T.RandomResizedCrop(s.img, scale=(0.5, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(),
                     T.Normalize(mean, std)])
    tte = T.Compose([T.Resize(int(s.img * 256 / 224)), T.CenterCrop(s.img), T.ToTensor(), T.Normalize(mean, std)])
    r = s.data_root
    return cls(r, True, ttr, download=False), cls(r, True, tte, download=False), cls(r, False, tte, download=False)


def loaders(s, mean, std, batch, eval_batch, val_frac=0.0):
    """Training loader (augmented) and test loader. With val_frac > 0, a fixed held-out part of the training set
    (the same for every run) becomes a validation loader without augmentation and is removed from training."""
    tr, tr_eval, te = datasets(s, mean, std)
    kw = dict(num_workers=s.workers, pin_memory=torch.cuda.is_available())
    va = None
    if val_frac > 0:
        perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(12345)).tolist()
        nv = max(1, int(val_frac * len(tr)))
        va = torch.utils.data.Subset(tr_eval, perm[:nv])
        tr = torch.utils.data.Subset(tr, perm[nv:])
    out = (torch.utils.data.DataLoader(tr, batch, shuffle=True, drop_last=True, **kw),
           torch.utils.data.DataLoader(te, eval_batch, shuffle=False, **kw))
    if va is not None:
        return out + (torch.utils.data.DataLoader(va, eval_batch, shuffle=False, **kw),)
    return out


def test_loader(s, mean, std, eval_batch):
    """Test loader only (no training images needed). s: settings with dataset, data_root, img, quick_test, workers."""
    if s.quick_test:
        te = datasets(s, mean, std)[2]
    else:
        import torchvision.transforms as T
        tte = T.Compose([T.Resize(int(s.img * 256 / 224)), T.CenterCrop(s.img), T.ToTensor(), T.Normalize(mean, std)])
        te = _cls(s.dataset)(s.data_root, False, tte, download=False)
    return torch.utils.data.DataLoader(te, eval_batch, shuffle=False, num_workers=s.workers,
                                       pin_memory=torch.cuda.is_available())
