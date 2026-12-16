import json
import os
import random
import sys
import re
from zipfile import ZipFile

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

random.seed(42)
torch.manual_seed(42)
torch.use_deterministic_algorithms(True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

bf16 = device == 'cuda' and torch.cuda.is_bf16_supported()
model_name = 'DeepPavlov/rubert-base-cased-conversational'
# Версия с весами в формате safetensors
revision = 'adcef1f96fcd01a251690eb44bfd11d8e2a093dc'
tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
model = AutoModelForQuestionAnswering.from_pretrained(model_name, revision=revision).to(device)
model.bert.embeddings.word_embeddings.requires_grad_(False)

categories = {'Goods': 'Товары', 'Transport': 'Транспорт', 'Realty': 'Недвижимость', 'Services': 'Услуги'}


def get_chat(row):
    text = categories[row.vertical] + '\n'
    # У каждого символа храним номер реплики покупателя. Для остальных ставим 0.
    messages = [0] * len(text)
    target = getattr(row, 'target', 'NONE')
    pos = None

    for i, msg in enumerate(json.loads(row.payload), 1):
        s = re.sub(r'<[^>]+>|(?:\\u[\da-fA-F]{4})+', ' ', msg['text']).strip()
        if not s:
            continue
        role = 'Продавец: ' if msg['side'] else 'Покупатель: '
        text += role
        messages.extend([0] * len(role))

        if not msg['side'] and target != 'NONE':
            for m in re.finditer(r'(?<!\d)' + re.escape(target) + r'(?!\d)', s):
                pos = len(text) + m.start(), len(text) + m.end() - 1

        text += s + '\n'
        messages.extend([0 if msg['side'] else i] * len(s))
        messages.append(0)
    return text, np.array(messages), pos


def get_data(df):
    data = []
    for row in df.itertuples():
        text, messages, pos = get_chat(row)
        if getattr(row, 'target', 'NONE') != 'NONE' and pos is None:
            continue
        # Замены для токенизатора не сдвигают границы в исходном тексте.
        s = re.sub(r'[^\w\s.,:;!?/()\-+%]', ' ', text.replace('₽', 'р'))
        tokens = tokenizer(s, max_length=320, truncation=True, stride=80, return_overflowing_tokens=True)
        for part in tokens.encodings:
            offsets = np.array(part.offsets)
            msg = messages[offsets[:, 0]]
            l, r = 0, 0
            if pos:
                a, b = map(part.char_to_token, pos)
                if a is not None and b is not None:
                    l, r = a, b
            data.append((torch.tensor(part.ids), torch.tensor(msg), l, r, row.Index, text, offsets))

    return data


def prepare(df):
    data = get_data(df)
    # Собираем тексты похожей длины, чтобы меньше дополнять их нулями.
    data.sort(key=lambda x: len(x[0]))
    batches = []
    for i in range(0, len(data), 24):
        batch = data[i:i + 24]
        ids, msg, l, r, ind, text, offsets = zip(*batch)
        ids = pad_sequence(ids, batch_first=True)
        msg = pad_sequence(msg, batch_first=True)
        batches.append((ids, msg, torch.tensor(l), torch.tensor(r), ind, text, offsets))
    return batches


def forward(ids, msg):
    ids = ids.to(device)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
        out = model(ids, attention_mask=ids.ne(0))

    # Позиция [CLS] соответствует ответу NONE
    mask = msg.eq(0).to(device)
    mask[:, 0] = False
    start = out.start_logits.float().masked_fill(mask, -1e4)
    end = out.end_logits.float().masked_fill(mask, -1e4)
    return start, end


@torch.no_grad()
def predict(batches, n):
    model.eval()
    ans = ['NONE'] * n
    best = np.zeros(n)
    for ids, msg, _, _, ind, text, offsets in batches:
        start, end = forward(ids, msg)
        start, end = start.cpu().numpy(), end.cpu().numpy()
        for i, j in enumerate(ind):
            # Обе границы цены должны лежать в одном сообщении покупателя
            m = msg[i].numpy()
            scores = start[i, :, None] + end[i]
            same_msg = m[:, None] == m
            # Рассматриваем фрагменты длиной от 1 до 12 токенов.
            valid = np.tril(np.triu(same_msg), k=11)
            scores[~valid] = -np.inf
            l, r = np.unravel_index(scores.argmax(), scores.shape)
            diff = scores[l, r] - scores[0, 0]
            if diff > best[j]:
                best[j] = diff
                left, right = offsets[i][l, 0], offsets[i][r, 1]
                price = text[i][left:right]
                # Если модель выделила весь диапазон, берём верхнюю границу.
                ans[j] = re.sub(r'^\d+(?:[., ]\d+)*\s*[-–—]\s*(?=\d)', '', price)
    return np.array(ans)


def score(df, pred):
    scores = []
    for v, group in df.groupby('vertical'):
        y = group.target.to_numpy()
        p = pred[group.index]
        c = ((p == y) & (y != 'NONE')).sum()
        f1 = 2 * c / ((p != 'NONE').sum() + (y != 'NONE').sum())
        scores.append(f1)
        print(v, round(f1, 4))
    return np.mean(scores)


with ZipFile('Данные_для_кандидатов.zip') as archive:
    train = pd.read_csv(archive.open('train.csv'), dtype=str)
    val = pd.read_csv(archive.open('val.csv'), dtype=str)
    test = pd.read_csv(archive.open('test.csv'), dtype=str)


def save_answer(df, pred, name):
    ans = df[['chat_id']].copy()
    ans['target_price'] = pred
    ans.to_csv(name, index=False)


def fit(train_data, val_data):
    epochs = 4
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, fused=True)
    steps = epochs * len(train_data)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_f1 = -1

    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_data)
        for ids, msg, l, r, *_ in train_data:
            optimizer.zero_grad()
            start, end = forward(ids, msg)
            loss = (loss_fn(start, l.to(device)) + loss_fn(end, r.to(device))) / 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            scheduler.step()

        print('Эпоха', epoch)
        pred = predict(val_data, len(val))
        f1 = score(val, pred)
        print('Macro F1', round(f1, 6))
        save_answer(val, pred, f'val_{epoch}.csv')
        if f1 > best_f1:
            best_f1 = f1
            torch.save({'epoch': epoch, 'model': model.state_dict()}, 'best.pt')


val_data = prepare(val.drop(columns='target'))
if '--predict' not in sys.argv:
    train = train.drop_duplicates('payload', keep=False)
    train = train[~train.payload.isin(val.payload)]
    fit(prepare(train), val_data)

checkpoint = torch.load('best.pt', map_location='cpu', weights_only=True)
model.load_state_dict(checkpoint['model'])
print('Выбранная эпоха', checkpoint['epoch'])
pred = predict(val_data, len(val))
print('Macro F1', round(score(val, pred), 6))
save_answer(val, pred, 'validation.csv')
save_answer(test, predict(prepare(test), len(test)), 'answer.csv')
