import torch
import torch.nn as nn
import numpy as np
import torch.optim as optim
import math
import os
import copy
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from ParseArgs import parse_args
from utils.setSeed import set_seed
from data.PreprocessData import load_data, load_data_5f
from utils.SuperviseContrastLoss import SupConLoss
from utils.RecordResult import calculate_classification_metrics
from data.GetFiles import get_files
from models.FASTBiMamba import FASTBiMamba

# Per-dataset configuration
DATASET_CONFIG = {
    "MotorImagery3F": {
        "num_chan": 128, "sample_num": 1400, "n_classes": 3,
        "fs": 1024, "lowcut": 0.5, "highcut": 40, "order": 4,
        "depth": 5, "num_kernel": 64, "temperature": 0.2, "dropout": 0.5,
    },
    "MotorMovement3F": {
        "num_chan": 128, "sample_num": 1400, "n_classes": 3,
        "fs": 1024, "lowcut": 0.5, "highcut": 40, "order": 4,
        "depth": 5, "num_kernel": 64, "temperature": 0.2, "dropout": 0.5,
    },
    "5F": {
        "num_chan": 21, "sample_num": 400, "n_classes": 5,
        "fs": 1000, "lowcut": 0.5, "highcut": 40, "order": 4,
        "depth": 4, "num_kernel": 64, "temperature": 0.15, "dropout": 0.25,
    },
}


def main(args, train_files, test_files, idx, ds_config):
    set_seed(args.seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Select preprocessing function by dataset
    if args.dataset == "5F":
        load_fn = load_data_5f
    else:
        load_fn = load_data
    load_kwargs = dict(fs=ds_config["fs"], lowcut=ds_config["lowcut"],
                       highcut=ds_config["highcut"], order=ds_config["order"],
                       sample_num=ds_config["sample_num"])

    if test_files is None:
        # 5F
        datas, labels = [], []
        for file in train_files:
            data, label = load_fn(file, **load_kwargs)
            datas.append(data)
            labels.append(label)
        all_x = np.concatenate(datas, axis=0)
        all_y = np.concatenate(labels, axis=0).reshape(-1)

        train_x, valid_x, train_y, valid_y = train_test_split(
            all_x, all_y, test_size=0.1, random_state=args.seed,
            shuffle=True, stratify=all_y
        )
        train_x, test_x, train_y, test_y = train_test_split(
            train_x, train_y, test_size=0.23, random_state=args.seed,
            shuffle=True, stratify=train_y
        )
    else:
        # MotorImagery3F / MotorMovement3F
        datas, labels = [], []
        for file in train_files:
            data, label = load_fn(file, **load_kwargs)
            datas.append(data)
            labels.append(label)
        train_x = np.concatenate(datas, axis=0)
        train_y = np.concatenate(labels, axis=0).reshape(-1)

        train_x, valid_x, train_y, valid_y = train_test_split(
            train_x, train_y, test_size=args.valid_size, random_state=args.seed,
            shuffle=True, stratify=train_y
        )

        datas, labels = [], []
        for file in test_files:
            data, label = load_fn(file, **load_kwargs)
            datas.append(data)
            labels.append(label)
        test_x = np.concatenate(datas, axis=0)
        test_y = np.concatenate(labels, axis=0).reshape(-1)

    # Build model
    model = FASTBiMamba(
        num_chan=ds_config["num_chan"],
        num_time=ds_config["sample_num"],
        num_classes=ds_config["n_classes"],
        depth=ds_config["depth"],
        num_kernel=ds_config["num_kernel"],
        dropout=ds_config["dropout"],
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay
    )
    optimizer_scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=args.step_size, gamma=args.gamma
    )
    criterion_ce = nn.CrossEntropyLoss().to(device)
    criterion_supcon = SupConLoss(temperature=ds_config["temperature"]).to(device)

    train_dataset = TensorDataset(torch.from_numpy(train_x).float(), torch.from_numpy(train_y).long())
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    valid_dataset = TensorDataset(torch.from_numpy(valid_x).float(), torch.from_numpy(valid_y).long())
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False)

    test_dataset = TensorDataset(torch.from_numpy(test_x).float(), torch.from_numpy(test_y).long())
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)


    best_valid_acc = 0.0
    best_train_acc = 0.0
    best_epoch = -1
    best_state_dict = None

    os.makedirs(args.save_dir, exist_ok=True)
    result_file = open(f"{args.save_dir}/S{idx}", mode="w", encoding="utf-8")

    stop_num = 0

    for epoch in range(args.epochs):
        # Cosine annealing for SupCon weight
        current_weight = args.max_weight * (1 - math.cos(math.pi * epoch / args.epochs)) / 2
        model.train()
        train_correct = 0
        train_total = 0
        train_loss = 0.0

        for data, label in train_loader:
            data, label = data.to(device), label.to(device)
            optimizer.zero_grad()

            output, feat_proj = model(data)
            loss_ce = criterion_ce(output, label)
            loss_supcon = criterion_supcon(feat_proj, label)

            loss = loss_ce + current_weight * loss_supcon

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * label.size(0)
            train_correct += (torch.argmax(output, dim=1) == label).sum().item()
            train_total += label.size(0)

        train_acc = train_correct / train_total
        if train_acc > best_train_acc:
            best_train_acc = train_acc
        avg_train_loss = train_loss / train_total

        optimizer_scheduler.step()

        # Validation
        model.eval()
        valid_correct = 0
        valid_total = 0
        valid_loss = 0.0

        with torch.no_grad():
            for data, label in valid_loader:
                data, label = data.to(device), label.to(device)
                output, _ = model(data)
                loss = criterion_ce(output, label)

                valid_loss += loss.item() * label.size(0)
                valid_correct += (torch.argmax(output, dim=1) == label).sum().item()
                valid_total += label.size(0)

        valid_acc = valid_correct / valid_total
        avg_valid_loss = valid_loss / valid_total

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1:3d}/{args.epochs}] | "
                  f"Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.4f} | "
                  f"Valid Loss: {avg_valid_loss:.4f}, Acc: {valid_acc:.4f}")

        result_file.write(
            f"epoch {epoch}: train_acc={train_acc:.4f}, valid_loss={avg_valid_loss:.4f}, valid_acc={valid_acc:.4f}\n")
        result_file.flush()

        # Save best model
        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            stop_num = 0
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
        else:
            stop_num += 1

        # Early stopping
        if stop_num == args.patience:
            print("Early stopping triggered by Valid Acc!")
            break

    print(f"\nTraining complete! The best model is from Epoch {best_epoch}:")
    print(f"  best_train_acc: {best_train_acc:.4f}")
    print(f"  best_valid_acc: {best_valid_acc:.4f}")

    # Test evaluation with best checkpoint
    evaluate_model = FASTBiMamba(
        num_chan=ds_config["num_chan"],
        num_time=ds_config["sample_num"],
        num_classes=ds_config["n_classes"],
        depth=ds_config["depth"],
        num_kernel=ds_config["num_kernel"],
        dropout=ds_config["dropout"],
    ).to(device)

    evaluate_model.load_state_dict(best_state_dict)
    evaluate_model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for data, label in test_loader:
            data, label = data.to(device), label.to(device)
            output, _ = evaluate_model(data)
            predictions = torch.argmax(output, dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(label.cpu().numpy())

    calculate_classification_metrics(all_predictions, all_labels, result_file, ds_config["n_classes"])
    result_file.close()


if __name__ == '__main__':
    args = parse_args()

    if args.dataset not in DATASET_CONFIG:
        raise ValueError(f"Unknown dataset: {args.dataset}. Choose from {list(DATASET_CONFIG.keys())}")

    ds_config = DATASET_CONFIG[args.dataset]

    if args.dataset == "5F":
        # 5F: each .mat file is an independent experiment
        all_files, _ = get_files(args, subject_id=0)
        for idx, file in enumerate(all_files, 1):
            print(f"===== 5F | File {idx}/{len(all_files)}: {file} =====")
            main(args, [file], None, idx, ds_config)
    else:
        # MotorImagery3F / MotorMovement3F
        for subject_id in range(1, 22):
            train_files, test_files = get_files(args, subject_id)
            if len(train_files) == 0 or len(test_files) == 0:
                continue
            print(f"===== {args.dataset} | S{subject_id} =====")

            main(args, train_files, test_files, subject_id, ds_config)
