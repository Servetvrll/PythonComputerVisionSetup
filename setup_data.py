import os
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets , transforms

NUM_WORKERS = os.cpu_count()

def create_dataloaders(
    train_dir: str,
    test_dir: str,
    transforms: transforms.Compose,
    batch_size: int,
    num_workers: int = NUM_WORKERS,
):
    train_data = datasets.ImageFolder(root=train_dir,
                                      transform=transforms,
                                      target_transform=None
                                      )

    test_data = datasets.ImageFolder(root=test_dir,
                                     transform=transforms,
                                     )
    class_names = train_data.classes

    train_dataloader = DataLoader(dataset=train_data,
                                  batch_size=NUM_WORKERS,
                                  shuffle=True)
    test_dataloader = DataLoader(dataset=test_data,
                                 batch_size=NUM_WORKERS,
                                 shuffle=False)

    return train_dataloader, test_dataloader,class_names



