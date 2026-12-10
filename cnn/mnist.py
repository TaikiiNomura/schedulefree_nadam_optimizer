from pathlib import Path
import sys

# sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import csv

from schedule_free.wrap_schedulefree import ScheduleFreeWrapper

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output


def set_seed(seed):
    torch.manual_seed(seed)


def make_dataloader(
    train_data, 
    eval_data, 
    bs, 
    eval_bs
):
    train_loader = torch.utils.data.DataLoader(
        train_data, 
        batch_size=bs, 
        num_workers=1, 
        pin_memory=True, 
        shuffle=True
    )
    eval_loader = torch.utils.data.DataLoader(
        eval_data, 
        batch_size=eval_bs, 
        num_workers=1, 
        pin_memory=True, 
        shuffle=True
    )
    return train_loader, eval_loader


def train_iter(
        model,
        X,
        T,
        device, 
        optimizer, 
        criterion, 
        ):
    """
        1 iteration の処理
    """
    
    X, T = X.to(device), T.to(device) # データ、教師信号をデバイスに移動
    
    optimizer.zero_grad()   # 勾配のリセット
    Y = model(X)            # 順伝番
    loss = criterion(Y, T)  # 損失関数
    loss.backward()         # 逆伝番
    optimizer.step()
    
    """
        loss.item: イテレーションの平均損失(torch MSEの戻り値はmean reduction)
    """
    iter_loss = loss.item()                                        # イテレーションの合計損失
    iter_pred = Y.argmax(dim=1, keepdim=True)
    iter_correct = iter_pred.eq(T.view_as(iter_pred)).sum().item() # 正解率の計算
    iter_total = T.size(0)                                         # バッチサイズ
    
    return iter_loss, iter_correct, iter_total

def train_epoch(
        model, 
        device, 
        train_loader, 
        optimizer,
        criterion,
        ):
    """
        1 epoch の処理
    """
    model.train()

    if hasattr(optimizer, 'train'):
        optimizer.train()

    epoch_loss = 0
    epoch_correct = 0
    epoch_total = 0

    for idx, (X, T) in enumerate(train_loader):
        iter_loss, iter_correct, iter_total = train_iter(
            model,
            X,
            T,
            device, 
            optimizer, 
            criterion,
            )
        
        epoch_loss += iter_loss
        epoch_correct += iter_correct
        epoch_total += iter_total

    avg_epoch_loss = epoch_loss / len(train_loader)
    epoch_accuracy = 100. * epoch_correct / epoch_total

    return avg_epoch_loss, epoch_accuracy


def eval_iter(
        model, 
        X, 
        T, 
        device, 
        criterion,
        ):
    """
    1イテレーションごとの評価処理
    """
    X, T = X.to(device), T.to(device)
    with torch.no_grad():
        Y = model(X)
        loss = criterion(Y, T)

        iter_loss = loss.item()
        iter_pred = Y.argmax(dim=1, keepdim=True)
        iter_correct = iter_pred.eq(T.view_as(iter_pred)).sum().item()
        iter_total = T.size(0)   # ←バッチサイズだけカウント

    return iter_loss, iter_correct, iter_total


def eval_epoch(
        model, 
        optimizer, 
        eval_loader, 
        device, 
        criterion
        ):
    """
    エポック単位の評価処理
    """
    model.eval()

    if hasattr(optimizer, 'eval'):
        optimizer.eval()

    epoch_loss = 0
    epoch_correct = 0
    epoch_total = 0

    for X, T in eval_loader:
        iter_loss, iter_correct, iter_total, = eval_iter(
            model,
            X, 
            T, 
            device, 
            criterion,
        )
        epoch_loss += iter_loss
        epoch_correct += iter_correct
        epoch_total += iter_total

    avg_epoch_loss = epoch_loss / len(eval_loader)
    epoch_accuracy = 100.0 * epoch_correct / epoch_total

    return avg_epoch_loss, epoch_accuracy


def main():
    parser = argparse.ArgumentParser()

    # parser.add_argument()
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=1000)
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--save_dir", type=Path, default=None)
    parser.add_argument("--base_learning_rate", type=float, default=0.001)
    parser.add_argument("--sf_learning_rate", type=float, default=0.01)
    parser.add_argument("--beta_1", type=float, default=0.9)
    parser.add_argument("--beta_2", type=float, default=0.95)
    parser.add_argument("--beta_sf", type=float, default=0.9)
    parser.add_argument("--base_weight_decay", type=float, default=0.0)
    parser.add_argument("--sf_weight_decay", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--warmup_steps", type=int, default=0)

    args = parser.parse_args()

    # model
    seed = args.seed
    
    # data
    batch_size = args.batch_size
    eval_batch_size = args.eval_batch_size
    data_dir = args.data_dir

    # optim
    base_learning_rate = args.base_learning_rate
    sf_learning_rate = args.sf_learning_rate
    beta_1 = args.beta_1
    beta_2 = args.beta_2
    beta_sf = args.beta_sf
    base_weight_decay = args.base_weight_decay
    sf_weight_decay = args.sf_weight_decay

    # train-loop
    epochs = args.epochs
    warmup_steps = args.warmup_steps
    save_dir = args.save_dir # ../results/model/data までのpath

    device = "cuda" if torch.cuda.is_available() else "cpu"

    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_data = datasets.MNIST(
        data_dir, 
        train=True, 
        download=True, 
        transform=transform
    )
    eval_data = datasets.MNIST(
        data_dir, 
        train=False, 
        transform=transform
    )

    optimizers = {
      f"NAdamW-ScheduleFree-Reference({sf_settings})": {
            "opt_class": lambda params, sf_lr, sf_wd: ScheduleFreeWrapper(
                base=torch.optim.NAdam(
                    _make_param_groups(params, sf_wd), lr=sf_lr, betas=betas, decoupled_weight_decay=True,
                ),
                momentum=beta_sf,
            ),
            "sched": "schedule_free",
        },
    }

    criterion = torch.nn.NLLLoss()

    # 最初にモデルインスタンスを作り同じ重みを共有する
    init_model = CNN().to(device)
    weight_path = f"initial_weights_cnn_seed{seed}.pth"
    torch.save(init_model.state_dict(), weight_path)

    for name, opt_class in optimizers.items():
        print(name)

        set_seed(seed)

        # 同じ重みから始める
        model = CNN().to(device)
        state_dict = torch.load(
            weight_path, 
            map_location=device, 
            weights_only=True
        )
        model.load_state_dict(state_dict)

        train_loader, eval_loader = make_dataloader(
            train_data=train_data,
            eval_data=eval_data,
            bs=batch_size,
            eval_bs=eval_batch_size,
        )

        optimizer = opt_class(model.parameters())

        rows = []
        for epoch in range(1, epochs+1):
            train_loss, train_acc = train_epoch(
                model,
                device,
                train_loader,
                optimizer,
                criterion,
            )
            eval_loss, eval_acc = eval_epoch(
                model,
                optimizer,
                eval_loader,
                device,
                criterion,
            )

            if epoch % 10:
                print(
                    f"epoch={epoch}"
                    f" | train loss={train_loss:.6f}"
                    f" | eval loss={eval_loss:.6f}"
                    f" | eval acc={eval_acc:.6f}"
                )

            rows.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "eval_loss": eval_loss,
                "eval_acc": eval_acc,
            })

        # csvに保存
        CSV_FIELDS = ("epoch", "train_loss", "train_acc", "eval_loss", "eval_acc")
        save_path = f"{save_dir}/bs={batch_size}/seed={seed}/{name}_warmup={warmup_steps}_steps={epochs}.csv"
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

if __name__ == "__main__":
    main()
