from collections import Counter
import torch
import torch.nn as nn
from torch.nn import attention
from torch.onnx.symbolic_opset11 import unsqueeze
from torch.utils.data import DataLoader, Dataset
from torch.nn.functional import embedding
from faker import Faker
import random
from babel.dates import format_date
import re
import numpy as np
from torch.nn.utils.rnn import pad_sequence
import pickle
import math
import torch.nn.functional as F


fake = Faker()
fake.seed_instance(42)
FORMATS = [
    'short',
    'medium',
    'long',
    'full',
    'd MMM YYYY',
    'd MMMM YYYY',
    'd/MM/YY',
    'MMMM, d, YYYY'
]
PAD_TOKEN = '<PAD>'
SOS_TOKEN = '<SOS>'
EOS_TOKEN = '<EOS>'
UNK_TOKEN = '<UNK>'
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3

def creat_dataset(num_samples):
    dataset = []
    human_set = []
    machine_set = []
    for i in range(num_samples):
        dt = fake.date_object()
        human_readable = format_date(dt,format=random.choice(FORMATS),locale='en_US')
        human_readable = human_readable.lower().replace(',', '')
        machine_readable = dt.isoformat()
        dataset.append((human_readable,machine_readable))
        human_set.append(human_readable)
        machine_set.append(machine_readable)
    return dataset,human_set,machine_set

def incidents_generator(datasets):
    dataset = []
    for i in range(len(datasets)):
        data_process = re.split(r'[-\s/]+',datasets[i])
        dataset.extend(data_process)
    return dataset

def unique_word_index(datasets):
    word_process = [PAD_TOKEN]+[SOS_TOKEN] + [EOS_TOKEN] + [UNK_TOKEN] + list(set(datasets))
    word2idx = {w : i for i,w in enumerate(word_process)}
    idx2word = {i : w for i,w in enumerate(word_process)}
    return word2idx,idx2word


dataset,human_dates,machine_dates = creat_dataset(10000)
human_dataset = incidents_generator(human_dates)
machine_dataset = incidents_generator(machine_dates)
hum2idx, idx2hum = unique_word_index(human_dataset)
mac2idx, idx2mac = unique_word_index(machine_dataset)
max_len = 500
d_model = 128
num_heads = 4
d_ff = 256
num_layers = 6


class DatesDateset(Dataset):
    def __init__(self, dataset, hum2idx, mac2idx):
        super().__init__()
        self.dataset = dataset
        self.hum2idx = hum2idx
        self.mac2idx = mac2idx
        self.length = len(dataset)

    def __len__(self):
        return self.length

    def __getitem__(self, item):
        if item < self.length:
            # 训练数据只加[EOS_IDX]，标签数据要同时加[SOS_IDX]和[EOS_IDX]，[SOS_IDX]是专门给解码器用的启动信号
            hum_data = [hum2idx[i] for i in re.split(r'[-\s/]+',dataset[item][0])] + [EOS_IDX]
            mac_data = [SOS_IDX] + [mac2idx[i] for i in re.split(r'[-\s/]+',dataset[item][1])] + [EOS_IDX]
        else:
            raise IndexError
        # 这里不要写成torch.tensor([hum_data]),torch.tensor([mac_data])，因为这样会在外面多一层括号，导致维度不对
        # 如果一个函数的 return 语句写成 return a, b，Python 会自动将这两个元素打包成一个元组返回
        return torch.tensor(hum_data), torch.tensor(mac_data)

def collate_fn(batch):
    # 这里的collate_fn的输入batch是getitem的输出，也就是一个列表，列表中的每个元素是一个元组，元组的第一个元素是hum_data，第二个元素是mac_data
    hum_data = [item[0] for item in batch]
    mac_data = [item[1] for item in batch]
    hum_data_pad = pad_sequence(hum_data, batch_first=True, padding_value= PAD_IDX)
    mac_data_pad = pad_sequence(mac_data, batch_first=True, padding_value= PAD_IDX)
    # if hum_data_pad.size(1) > mac_data_pad.size(1):
    #     mac_data_pad = F.pad(mac_data_pad,(0,hum_data_pad.size(1) - mac_data_pad.size(1)))
    # elif mac_data_pad.size(1)> hum_data_pad.size(1):
    #     hum_data_pad = F.pad(hum_data_pad,(0,mac_data_pad.size(1) - hum_data_pad.size(1)))
    return hum_data_pad, mac_data_pad


class PositionCode(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype = torch.float).unsqueeze(1)
        i = torch.arange(0, d_model, 2).float()
        div = torch.exp(-math.log(10000.0) * i  / d_model).unsqueeze(0)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self,x):
        return x + self.pe[:, :x.size(1),:]

class MutiheadAttention(nn.Module):
    def __init__(self, d_model,num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.dk = d_model // num_heads
        # nn.Linear() 线性层，核心任务是特征融合，一个是输入维度，另一个是输出维度。因为在pytorch框架中，张量的维度最后一维几乎都代表“特征维度”，前面的维度是表示一些形状、批次等
        # 线性层的作用就是，保留前面的批量维度，负责把最后一个维度从in_features 映射到 out_features。
        # 比如：(3, 3, 3) ，可以看作是一张有9个像素点的小图，每个像素点有3个颜色通道（特征）。当使用 nn.Linear(3, 12)时，把这9个位置上每一个位置的3维特征，都独立地升级成12维的新特征。
        # 当使用 nn.Linear(3, 1) 时，把这9个位置上每一个位置的3维特征，都独立地浓缩成1维的新特征
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)

    def forward(self, x, masked = None):
        # if masked is not None:
        #     mask = torch.triu(x)
        #     x = x.masked_fill(mask == 0, float('-inf'))

        Q = self.Wq(x).reshape(BATCH_SIZE,-1,self.num_heads,self.dk).transpose(1, 2)
        K = self.Wk(x).reshape(BATCH_SIZE,-1,self.num_heads,self.dk).transpose(1, 2)
        V = self.Wv(x).reshape(BATCH_SIZE,-1,self.num_heads,self.dk).transpose(1, 2)

        attn_score = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.dk)
        attn_probs = torch.softmax(attn_score, dim=-1)
        output = torch.matmul(attn_probs, V)
        attn_output = output.transpose(2,3).contiguous().reshape(BATCH_SIZE,-1,self.d_model)
        final_output = self.Wo(attn_output)
        return final_output

class CrossAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.dk = d_model // num_heads
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)

    def forward(self,q,k,v, masked=None):
        # if q.size(1) > k.size(1):
        #     k = F.pad(k,(0,0,0,q.size(1)-k.size(1)))
        #     v = F.pad(v,(0,0,0,q.size(1)-k.size(1)))
        # elif q.size(1) < k.size(1):
        #     q = F.pad(q, (0, 0, 0, k.size(1) - q.size(1)))

        Q = self.Wq(q).reshape(BATCH_SIZE, -1, self.num_heads, self.dk).transpose(1, 2)
        K = self.Wk(k).reshape(BATCH_SIZE, -1, self.num_heads, self.dk).transpose(1, 2)
        V = self.Wv(v).reshape(BATCH_SIZE, -1, self.num_heads, self.dk).transpose(1, 2)

        if masked is not None:
            mask_q = torch.triu(Q)
            mask_k = torch.triu(K)
            mask_v = torch.triu(V)
            q = q.masked_fill(mask_q == 0, float('-inf'))
            k = k.masked_fill(mask_k == 0, float('-inf'))
            v = v.masked_fill(mask_v == 0, float('-inf'))

        attn_score = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.dk)
        attn_probs = torch.softmax(attn_score, dim=-1)
        output = torch.matmul(attn_probs, V)
        attn_output = output.transpose(2, 3).contiguous().reshape(BATCH_SIZE, -1, self.d_model)
        final_output = self.Wo(attn_output)
        return final_output

class FeedForward(nn.Module):
    def __init__(self, d_model,d_ff):
        super().__init__()
        self.f1 = nn.Linear(d_model, d_ff)
        self.f2 = nn.Linear(d_ff,d_model)
        self.relu = nn.ReLU()

    def forward(self,x):
        return self.f2(self.relu(self.f1(x)))

class AttenEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads,d_ff,dropout = 0.1):
        super().__init__()
        self.self_attn = MutiheadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model,d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self,x):
        # x = self.embedding(x)
        # x = self.pos(x)
        output_1 = self.self_attn(x)
        output_2 = self.drop1(self.norm1(x + output_1))
        output_3 = self.ffn(output_2)
        output = self.drop2(self.norm2(output_2+output_3))
        return output

class AttenDecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads,d_ff,dropout = 0.1):
        super().__init__()
        self.self_attn = MutiheadAttention(d_model, num_heads)
        self.cross_attn = CrossAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)


    def forward(self,x, memory):
        # x = self.embedding(x)
        # x = self.pos(x)
        output_1 = self.self_attn(x, masked = 1)
        output_2 = self.drop1(self.norm1(x + output_1))
        output_3 = self.cross_attn(output_2, memory, memory)
        output_4 = self.ffn(output_3)
        final_output = self.drop2(self.norm2(output_4 + output_2))
        return final_output

class Transformer(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.embedding_src = nn.Embedding(len(hum2idx),d_model,padding_idx= PAD_IDX)
        self.pos_src = PositionCode(max_len,d_model)
        self.encoder_layers = nn.ModuleList([AttenEncoderLayer(d_model,num_heads,d_ff) for _ in range(num_layers)])
        self.embedding_trg = nn.Embedding(len(mac2idx),d_model)
        self.pos_trg = PositionCode(max_len,d_model)
        self.decoder_layers = nn.ModuleList([AttenDecoderLayer(d_model,num_heads,d_ff) for _ in range(num_layers)])
        self.fc = nn.Linear(d_model,len(mac2idx))

    def forward(self,src,trg):

        src_emb_pos = self.pos_src(self.embedding_src(src))
        encoder_output = src_emb_pos
        for layer in self.encoder_layers:
            encoder_output = layer(encoder_output)
        trg_emb_pos = self.pos_trg(self.embedding_trg(trg))
        decoder_output = trg_emb_pos
        for layer in self.decoder_layers:
            decoder_output = layer(decoder_output,encoder_output)
        out_put = self.fc(decoder_output)
        return out_put


EMBED_DIM = 128
BATCH_SIZE = 20
train_data = DatesDateset(dataset, hum2idx, mac2idx)
dataloader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
# positon = PositionCode(500,128)
# src_embedding = nn.Embedding(len(hum2idx), EMBED_DIM, padding_idx= PAD_IDX)
model = Transformer()
criterion = nn.CrossEntropyLoss(ignore_index= PAD_IDX)
optimizer = torch.optim.Adam(model.parameters(),lr = 0.0001)

model.train()
for epoch in range(10):
    for i, (src, trg) in enumerate(dataloader):
        optimizer.zero_grad()
        loss = 0
        out_put = model(src,trg[:, :-1])  ## 这里为什么src不需要截取？
        loss = criterion(out_put.reshape(-1,out_put.size(2)),trg[:,1:].reshape(-1))
        loss.backward()
        optimizer.step()



