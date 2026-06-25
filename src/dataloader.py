import numpy as np
import torch, torchvision
import torchvision.transforms as transforms

class Cutout:
    def __init__(self, n_holes, length):
        self.n_holes, self.length = n_holes, length
    def __call__(self, img):
        h, w = img.size(1), img.size(2)
        mask = np.ones((h, w), np.float32)
        for _ in range(self.n_holes):
            cy, cx = np.random.randint(h), np.random.randint(w)
            y1 = np.clip(cy - self.length // 2, 0, h)
            y2 = np.clip(cy + self.length // 2, 0, h)
            x1 = np.clip(cx - self.length // 2, 0, w)
            x2 = np.clip(cx + self.length // 2, 0, w)
            mask[y1:y2, x1:x2] = 0.
        return img * torch.from_numpy(mask).expand_as(img)

def get_dataloaders(dataset_name, batch_size=256, tiny_batch_size=256,
                    num_workers=4, n_holes=1, cutout_len=16):
    if dataset_name == 'TINYIMAGENET':
        mean, std, num_classes = (0.485,0.456,0.406), (0.229,0.224,0.225), 200
        train_tf = transforms.Compose([
            transforms.RandomCrop(64, padding=8),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            Cutout(n_holes, cutout_len)])
        test_tf = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize(mean, std)])
        train_set = torchvision.datasets.ImageFolder(
            './data/tiny-imagenet-200/train', transform=train_tf)
        test_set  = torchvision.datasets.ImageFolder(
            './data/tiny-imagenet-200/val', transform=test_tf)
        bs = tiny_batch_size
    else:
        if dataset_name == 'CIFAR10':
            mean, std = (0.4914,0.4822,0.4465), (0.2023,0.1994,0.2010)
            DataClass, num_classes = torchvision.datasets.CIFAR10, 10
        else:
            mean, std = (0.5071,0.4867,0.4408), (0.2675,0.2565,0.2761)
            DataClass, num_classes = torchvision.datasets.CIFAR100, 100
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            Cutout(n_holes, cutout_len)])
        test_tf = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize(mean, std)])
        train_set = DataClass('./data', train=True,  download=True, transform=train_tf)
        test_set  = DataClass('./data', train=False, download=True, transform=test_tf)
        bs = batch_size
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=bs, shuffle=True,
        num_workers=num_workers, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=256, shuffle=False,
        num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader, num_classes
