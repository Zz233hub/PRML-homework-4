import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt
plt.rcParams['axes.unicode_minus'] = False
import warnings
warnings.filterwarnings('ignore')

#实验配置
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 32
EPOCHS = 10
VOCAB_SIZE = 2000
D_MODEL = 128
N_HEADS = 8
N_LAYERS = 4
D_FF = 256
NUM_CLASSES = 2
DROPOUT = 0.1
SEQ_LEN = 50

#生成随机模拟数据集
def generate_data(num_samples):
    data = []
    for _ in range(num_samples):
        seq = torch.randint(0, VOCAB_SIZE, (SEQ_LEN,)).long()
        label = torch.randint(0, NUM_CLASSES, ()).long()
        data.append((seq, label))
    return data

train_data = generate_data(5000)
test_data = generate_data(1000)

train_loader = torch.utils.data.DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

#Transformer核心模块
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)

def scaled_dot_product_attention(q, k, v, mask=None):
    d_k = q.size(-1)
    attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
    attn_weights = F.softmax(attn_scores, dim=-1)
    output = torch.matmul(attn_weights, v)
    return output, attn_weights

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(1)
        q = self.w_q(q).view(-1, batch_size, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(k).view(-1, batch_size, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(v).view(-1, batch_size, self.n_heads, self.d_k).transpose(1, 2)
        attn_output, _ = scaled_dot_product_attention(q, k, v, mask)
        attn_output = attn_output.transpose(1, 2).contiguous().view(-1, batch_size, self.d_model)
        return self.w_o(attn_output)

#带残差与无残差Encoder
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_out = self.attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_out))
        return x

class EncoderLayerNoRes(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_out = self.attn(x, x, x, mask)
        x = self.norm1(self.dropout1(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(self.dropout2(ffn_out))
        return x

#完整模型
class TransformerModel(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff, num_classes, dropout=0.1, no_res=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout)
        self.layers = nn.ModuleList([
            EncoderLayerNoRes(d_model, n_heads, d_ff, dropout) if no_res
            else EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.embedding(x) * math.sqrt(D_MODEL)
        x = x.transpose(0, 1)
        x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x)
        x = x.mean(dim=0)
        return self.fc(x)

#训练、测试
def run_epoch(model, loader, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0, 0, 0
    criterion = nn.CrossEntropyLoss()

    with torch.set_grad_enabled(is_train):
        for seq, label in loader:
            seq, label = seq.to(DEVICE), label.to(DEVICE)
            if is_train: optimizer.zero_grad()
            out = model(seq)
            loss = criterion(out, label)
            if is_train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(1) == label).sum().item()
            total += label.size(0)
    return total_loss / len(loader), correct / total

#运行实验
print("  训练：标准 Transformer (带残差)")
model_res = TransformerModel(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, D_FF, NUM_CLASSES, DROPOUT, no_res=False).to(DEVICE)
opt_res = torch.optim.Adam(model_res.parameters(), lr=1e-3)
res_loss, res_acc = [], []

for ep in range(EPOCHS):
    loss, acc = run_epoch(model_res, train_loader, opt_res)
    res_loss.append(loss)
    res_acc.append(acc)
    print(f"带残差 Epoch {ep+1:2d} | Loss: {loss:.4f} | Acc: {acc:.4f}")

print("\n")
print("  训练：无残差 Transformer (移除ResNet)")
model_nores = TransformerModel(VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS, D_FF, NUM_CLASSES, DROPOUT, no_res=True).to(DEVICE)
opt_nores = torch.optim.Adam(model_nores.parameters(), lr=1e-3)
nores_loss, nores_acc = [], []

for ep in range(EPOCHS):
    loss, acc = run_epoch(model_nores, train_loader, opt_nores)
    nores_loss.append(loss)
    nores_acc.append(acc)
    print(f"无残差 Epoch {ep+1:2d} | Loss: {loss:.4f} | Acc: {acc:.4f}")

#测试集结果
print("\n")
_, test_acc_res = run_epoch(model_res, test_loader)
_, test_acc_nores = run_epoch(model_nores, test_loader)
print(f"【带残差】测试集精度: {test_acc_res:.4f}")
print(f"【无残差】测试集精度: {test_acc_nores:.4f}")

#绘图
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(res_loss, label="with residual", linewidth=2)
plt.plot(nores_loss, label="without residual", linewidth=2)
plt.title("Training Loss Comparison")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(res_acc, label="with residual", linewidth=2)
plt.plot(nores_acc, label="without residual", linewidth=2)
plt.title("Training Accuracy Comparison")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()