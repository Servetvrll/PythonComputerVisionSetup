from model_creation import DesertClassifier
import torch
import torchvision
from torchvision import transforms
import setup_data
from pathlib import Path

MODEL_SAVE_PATH = 'models/desert_classifier.pth'
NUM_EPOCHS = 10
BATCH_SIZE = 32
HIDDEN_UNITS = 32
LEARNING_RATE = 0.001

train_dir = "./data/desert101/train"
test_dir = "./data/desert101/test"

data_transforms = transforms.Compose(
    [
        transforms.Resize((64,64)),
        transforms.ToTensor(),
        transforms.Normalize(mean = [0.5483, 0.4638, 0.3865],
                             std = [0.2173, 0.2279, 0.2263])
    ]
)

train_dataloader, test_dataloader, class_names = setup_data.create_dataloaders(
    train_dir = train_dir,
    test_dir = test_dir,
    transforms=data_transforms,
    batch_size = BATCH_SIZE,
)

load_model = DesertClassifier(
    input_shape=3,
    hidden_units=32,
    output_shape=4,
)

load_model.load_state_dict(torch.load(MODEL_SAVE_PATH))
data_path = Path("data/")
online_image_path = data_path / "baklava.jpg"
print(online_image_path)
single_image = torchvision.io.read_image(str(online_image_path)).type(torch.float32)
single_image = single_image / 255
single_image_transforms = transforms.Compose(
    [
        transforms.Resize(size = (64,64))
    ]
)
single_image = single_image_transforms(single_image)
single_image = single_image.unsqueeze(dim = 0)

load_model.eval()
with torch.inference_mode():
  logits = load_model(single_image)
  probs = torch.softmax(logits, dim = 1)
  pred_ix = probs.argmax(dim = 1).item()

print(class_names)
print(pred_ix)
print("Predicted class: ", class_names[pred_ix])