"""CIFAR-100 data loading and transforms."""
import torch
import torchvision
import torchvision.transforms as transforms
from pathlib import Path

# CIFAR-100 normalization stats
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def get_cifar100_transforms(train=True):
    """Get transforms for CIFAR-100."""
    if train:
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
            ]
        )


def get_cifar100_loaders(data_dir="./data", batch_size=64, num_workers=2):
    """Create CIFAR-100 train and test DataLoaders."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    train_transform = get_cifar100_transforms(train=True)
    test_transform = get_cifar100_transforms(train=False)

    train_set = torchvision.datasets.CIFAR100(
        root=str(data_dir), train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR100(
        root=str(data_dir), train=False, download=True, transform=test_transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, test_loader
