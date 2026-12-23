# ===== CELL 1: run these in Colab, remove the # first =====
# !pip install -q "mlflow[databricks]" optuna onnx
# !git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git
# !git -C PlantVillage-Dataset sparse-checkout set raw/color

# ===== CELL 2: connect to Databricks (slide 22) =====
import os, glob, json, random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import optuna
import mlflow
import mlflow.pytorch

os.environ["DATABRICKS_HOST"] = "https://<workspace>.cloud.databricks.com"
from getpass import getpass
os.environ["DATABRICKS_TOKEN"] = getpass("Paste Databricks token: ")
mlflow.set_tracking_uri("databricks")
mlflow.set_experiment("/Users/<your-email>/plant-leaf")

# ===== CELL 3: choose device (notes) =====
random.seed(0)
torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# ===== CELL 4: dataset and split (slide 3) =====
ROOT = "PlantVillage-Dataset/raw/color"
classes = sorted(c for c in os.listdir(ROOT) if c.startswith("Tomato"))

data = []
for label, name in enumerate(classes):
    paths = sorted(glob.glob(f"{ROOT}/{name}/*"))
    for path in random.sample(paths, min(500, len(paths))):
        data.append((path, label))

labels = [y for _, y in data]
train_data, rest = train_test_split(
    data, test_size=0.3, random_state=0, stratify=labels)
val_data, test_data = train_test_split(
    rest, test_size=0.5, random_state=0, stratify=[y for _, y in rest])
print(len(train_data), len(val_data), len(test_data))

# ===== CELL 5: image to tensor, permute (notes) =====
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def to_tensor(path):
    img = Image.open(path).convert("RGB").resize((224, 224))
    x = torch.from_numpy(np.array(img))       # (height, width, channel)
    x = x.permute(2, 0, 1).float() / 255      # (channel, height, width)
    return (x - MEAN) / STD

class LeafData(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        path, label = self.items[i]
        return to_tensor(path), label

def make_loader(items, batch_size, shuffle=False):   # batches (notes)
    return DataLoader(LeafData(items), batch_size=batch_size,
                      shuffle=shuffle, num_workers=2)

# ===== CELL 6: model (notes: weights, bias, activation) =====
def build_model(hidden):
    model = models.mobilenet_v3_small(weights="DEFAULT")
    for p in model.features.parameters():
        p.requires_grad = False               # pretrained layers stay fixed
    model.classifier = nn.Sequential(
        nn.Linear(576, hidden),               # h = w1x1 + w2x2 + ... + b
        nn.Tanh(),                            # non-linearity
        nn.Linear(hidden, len(classes))       # output neurons = classes
    )
    return model.to(device)

# ===== CELL 7: tensor demo for viva =====
x, y = next(iter(make_loader(train_data, 8)))
demo = build_model(128)
x, y = x.to(device), y.to(device)             # CPU to GPU transfer
loss = nn.CrossEntropyLoss()(demo(x), y)
loss.backward()                               # derivatives
layer = demo.classifier[0]
print("Input batch:", x.shape)
print("Weights:", layer.weight.shape)
print("Bias:", layer.bias.shape)
print("Gradient:", layer.weight.grad.shape)
print("First weights:", layer.weight[0, :5].detach().cpu().numpy())

# ===== CELL 8: train and evaluate =====
def predict(model, loader):
    model.eval()
    true, pred = [], []
    with torch.no_grad():                     # no gradients in testing
        for x, y in loader:
            out = model(x.to(device))
            pred += out.argmax(1).cpu().numpy().tolist()
            true += y.numpy().tolist()
    return np.array(true), np.array(pred)

def train_model(params, epochs=3):
    model = build_model(params["hidden"])
    train_loader = make_loader(train_data, params["batch_size"], True)
    val_loader = make_loader(val_data, 64)
    loss_fn = nn.CrossEntropyLoss()           # loss function
    optimizer = torch.optim.Adam(model.classifier.parameters(),
                                 lr=params["lr"])
    for epoch in range(epochs):
        model.train()                         # training mode
        model.features.eval()
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()             # clear old gradients
            loss = loss_fn(model(x), y)       # forward pass
            loss.backward()                   # calculate gradients
            optimizer.step()                  # update weights and bias
            total += loss.item()
        true, pred = predict(model, val_loader)
        val_acc = float((true == pred).mean())
        mlflow.log_metric("train_loss", total / len(train_loader), step=epoch)
        mlflow.log_metric("val_accuracy", val_acc, step=epoch)
        print(f"epoch {epoch + 1}: val_accuracy = {val_acc:.3f}")
    return model, val_acc

def test_and_save(model):                     # call inside an MLflow run
    true, pred = predict(model, make_loader(test_data, 64))
    test_acc = float((true == pred).mean())
    mlflow.log_metric("test_accuracy", test_acc)
    mlflow.log_text(classification_report(true, pred, target_names=classes),
                    "report.txt")
    mlflow.pytorch.log_model(
        model.cpu(), name="model",
        input_example=np.zeros((1, 3, 224, 224), dtype=np.float32))
    print("Test accuracy:", round(test_acc, 3))

# ===== CELL 9: baseline (slide 4) =====
base_params = {"lr": 0.001, "batch_size": 32, "hidden": 128}
with mlflow.start_run(run_name="baseline"):
    mlflow.log_params(base_params)
    base_model, _ = train_model(base_params)
    test_and_save(base_model)

# ===== CELL 10: Optuna objective (slides 12 and 23) =====
def objective(trial):
    trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    trial.suggest_categorical("batch_size", [16, 32, 64])
    trial.suggest_int("hidden", 64, 256)
    with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
        mlflow.log_params(trial.params)
        _, val_acc = train_model(trial.params)
    return val_acc

# ===== CELL 11: run the study (slide 13) =====
optuna.logging.set_verbosity(optuna.logging.WARNING)
sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=4)
study = optuna.create_study(direction="maximize", sampler=sampler)
with mlflow.start_run(run_name="tuning"):
    study.optimize(objective, n_trials=10)
print(study.best_value)
print(study.best_params)

# ===== CELL 12: best model (slide 15) =====
with mlflow.start_run(run_name="best-model"):
    mlflow.log_params(study.best_params)
    best_model, _ = train_model(study.best_params)
    test_and_save(best_model)

# ===== CELL 13: export for Streamlit =====
best_model.cpu().eval()
torch.onnx.export(best_model, torch.zeros(1, 3, 224, 224), "model.onnx",
                  input_names=["image"], output_names=["scores"],
                  dynamo=False)
with open("classes.json", "w") as f:
    json.dump(classes, f)

from google.colab import files
files.download("model.onnx")
files.download("classes.json")