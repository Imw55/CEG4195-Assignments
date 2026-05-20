import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader
from Dataset import SegDataset

ds_path = r"C:\Github\CEG4195\L2\Dataset"
model_path = r"C:\Github\CEG4195\L2\Model"

def dice_score(pred, target, threshold=0.5):

    pred = (torch.sigmoid(pred) > threshold).float()
    intersection = (pred * target).sum()
    return (2. * intersection) / (pred.sum() + target.sum() + 1e-8)

def iou_score(pred, target, threshold=0.5, eps=1e-6):

    pred = torch.sigmoid(pred)
    pred = (pred > threshold).float()

    pred = pred.view(-1)
    target = target.view(-1)

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection

    return (intersection + eps) / (union + eps)

def validate(loader, model, device):

    model.eval()

    val_loss = 0
    iou = 0
    dice = 0

    dice_loss = smp.losses.DiceLoss(mode='binary')
    bce_loss = nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device).float()

            outputs = model(images)
            loss = dice_loss(outputs, masks) + bce_loss(outputs, masks)

            val_loss += loss.item()
            iou += iou_score(outputs, masks).item()
            dice += dice_score(outputs, masks).item()

    val_loss /= len(loader)
    iou /= len(loader)
    dice /= len(loader)

    print(f"Val loss: {val_loss:.4f} | IoU: {iou:.4f} | Dice: {dice:.4f}")

    return val_loss, iou, dice

def train(ds_train, ds_valid, epochs=10):

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    dice_loss = smp.losses.DiceLoss(mode='binary')
    bce_loss = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    train_loader = DataLoader(ds_train, batch_size=8, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(ds_valid, batch_size=8, shuffle=False)

    train_loss = []
    val_loss = []
    val_iou50 = []
    val_dice = []

    best_iou = 0

    for epoch in range(epochs):

        print(f"Running epoch {epoch+1}/{epochs}")

        model.train()

        epoch_loss = 0
        for images, masks in train_loader:

            images = images.to(device)
            masks = masks.to(device).float()

            outputs = model(images)
            loss = dice_loss(outputs, masks) + bce_loss(outputs, masks)
            epoch_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        epoch_loss /= len(train_loader)
        print(f"Epoch {epoch+1}: loss = {epoch_loss:.4f}")
        train_loss.append(epoch_loss)

        v_loss, v_iou, v_dice = validate(val_loader, model, device)
        val_loss.append(v_loss)
        val_iou50.append(v_iou)
        val_dice.append(v_dice)

        if v_iou > best_iou:
            best_iou = v_iou
            torch.save(model.state_dict(), os.path.join(model_path, "best_model.pth"))

    plt.figure()
    plt.plot(train_loss, label="Train Loss")
    plt.plot(val_loss, label="Val Loss")
    plt.legend()
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(os.path.join(r"C:\Github\CEG4195\L2\Metrics", "loss.png"))
    plt.close()

    plt.figure()
    plt.plot(val_iou50, label="Val IoU")
    plt.legend()
    plt.title("IoU")
    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.savefig(os.path.join(r"C:\Github\CEG4195\L2\Metrics", "iou.png"))
    plt.close()

    plt.figure()
    plt.plot(val_dice, label="Val Dice")
    plt.legend()
    plt.title("Dice Score")
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.savefig(os.path.join(r"C:\Github\CEG4195\L2\Metrics", "dice.png"))
    plt.close()

    #torch.save(model.state_dict(), os.path.join(model_path,"best_model.pth"))
    return model

def test(model, ds_test):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    test_loader = DataLoader(ds_test, batch_size=8, shuffle=False)

    iou = 0
    dice = 0
    
    with torch.no_grad():

        for images, masks in test_loader:

            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            iou += iou_score(outputs, masks).item()
            dice += dice_score(outputs, masks).item()

    iou /= len(test_loader)
    dice /= len(test_loader)

    print("------------ Test Metrics ------------")
    print(f"IoU: {iou:.4f} | Dice: {dice:.4f}")

if __name__ == "__main__":
    ds_train = SegDataset(os.path.join(os.path.join(ds_path,"train"), "images"), os.path.join(os.path.join(ds_path,"train"), "masks"))
    ds_valid = SegDataset(os.path.join(os.path.join(ds_path,"validation"), "images"), os.path.join(os.path.join(ds_path,"validation"), "masks"))
    ds_test = SegDataset(os.path.join(os.path.join(ds_path,"test"), "images"), os.path.join(os.path.join(ds_path,"test"), "masks"))

    model = train(ds_train, ds_valid, epochs=8)

    model.load_state_dict(torch.load(os.path.join(model_path, "best_model.pth")))
    test(model, ds_test)