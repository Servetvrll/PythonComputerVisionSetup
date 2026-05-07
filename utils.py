import torch
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from setup_data import create_dataloaders

def save_model(
        model: torch.nn.Module,
        target_dir : str,
        model_name : str
):
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True,
                          exist_ok=True)
    model_save_path = target_dir_path / model_name
    torch.save(obj = model.state_dict(),
               f = model_save_path)

if __name__ == "__main__":
    NUM_EPOCHS = 10
    BATCH_SIZE = 32
    HIDDEN_UNITS = 32
    LEARNING_RATE = 0.001

    train_dir = "./data/desert101/train"
    test_dir = "./data/desert101/test"

    data_transforms = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ]
    )

    train_dataloader, test_dataloader, class_names = create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        transforms=data_transforms,
        batch_size=BATCH_SIZE,
    )

    mean = 0.0
    std = 0.0
    total_images = 0

    for images, _ in train_dataloader:
        batch_size = images.size(0)
        # Görüntüyü [B, C, H*W] formuna getiriyoruz
        images = images.view(batch_size, images.size(1), -1)

        # Her kanal için ortalama ve std
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_images += batch_size

    mean /= total_images
    std /= total_images

    print(f"results for train_dataloader :")
    print(f"Mean: {mean}")
    print(f"Std:  {std}")