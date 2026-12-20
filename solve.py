import re
import sys
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
import lightgbm as lgb
from sklearn.feature_extraction.text import CountVectorizer

# папка с train.csv, val.csv, test.csv (можно передать аргументом)
DATA = sys.argv[1] if len(sys.argv) > 1 else '.'

# --- 1. ищем кандидатов в цены в сообщениях покупателя ---
NUM = r'\d{1,3}(?:[ \u00a0.,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?'
WORDS = (r'(?:один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|пятнадцать|'
         r'двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|'
         r'двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтора|полторы|пол)')
SCALE = r'(?:тысяч\w*|тыс\w*|т\.?\s?р\.?|т\b\.?|к\b|k\b|млн\w*|мил\w*|миллион\w*|лям\w*|лимон\w*|тр\b\.?)'
CUR = r'(?:рублей|рубля|руб\.?|р\.?|₽|rub)'
PAT = re.compile(
    rf'(?<![\w.,])(?:{NUM})(?:\s?{SCALE})?(?:\s?{CUR})?(?!\w)'
    rf'|(?<!\w)(?:{WORDS}\s)*(?:{WORDS}|тысячу|сотку|пятёрку|десятку|лям|лимон|миллион)'
    rf'(?:\s(?:тысяч\w*|тыс\w*|миллион\w*|млн|рублей|руб\w*))?(?!\w)', re.I)
HAS_PRICE_WORD = re.compile(r'\d|лям|лимон|миллион|тыс|сотку|пятёрку|десятку|один|два|три|пять|сто|полтора', re.I)
WORD = re.compile(r'[а-яёa-z]+|\d+|[?!₽]', re.I)


def clean(s):
    # убираем точку в конце ("25тр." -> "25тр"), но не у "млн. руб."
    s = s.strip()
    if re.search(r'(млн|руб|р|т)\.\s*(руб|р)\.$', s, re.I):
        return s
    return re.sub(r'(?<=\S)\.$', '', s)


def to_value(s):
    # примерное числовое значение цены, нужно только как признак
    t = s.lower().replace('\u00a0', ' ')
    m = re.match(r'(\d{1,3}(?:[ .,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)', t)
    if not m:
        if re.match(r'(лям|лимон|миллион)', t):
            return 1e6, 'm'
        if re.match(r'(тыс|сотку)', t):
            return 1e3, 'k'
        return np.nan, ''
    num = m.group(1)
    if re.fullmatch(r'\d{1,3}(?:[ .,]\d{3})+', num):
        v = float(re.sub(r'[ .,]', '', num))
    else:
        v = float(num.replace(' ', '').replace(',', '.'))
    rest = t[m.end():]
    if re.search(r'^\s?(млн|мил|м\b|мл)', rest):
        return v * 1e6, 'm'
    if re.search(r'^\s?(тыс|т\b|тр|т\.|к\b|k\b)', rest):
        return v * 1e3, 'k'
    return v, ''


VERTS = ['Goods', 'Transport', 'Realty', 'Services']


def make_candidates(df):
    rows = []
    for di, (vert, payload) in enumerate(zip(df.vertical, df.payload)):
        msgs = json.loads(payload)
        found = []
        for mi, m in enumerate(msgs):
            if m['side']:  # сообщения продавца пропускаем
                continue
            for x in PAT.finditer(m['text']):
                c = clean(x.group(0))
                if HAS_PRICE_WORD.search(c):
                    v, u = to_value(c)
                    found.append((mi, x.start(), x.end(), c, v, u))
        for mi, st, en, c, v, u in found:
            txt = msgs[mi]['text']
            left = WORD.findall(txt[:st].lower())[-5:]
            right = WORD.findall(txt[en:].lower())[:5]
            toks = ['L_' + w for w in left] + ['R_' + w for w in right]
            if left:
                toks.append('L1_' + left[-1])
            if len(left) > 1:
                toks.append('L2_' + left[-2] + '_' + left[-1])
            if right:
                toks.append('R1_' + right[0])
            if len(right) > 1:
                toks.append('R2_' + right[0] + '_' + right[1])
            toks += ['M_' + w for w in WORD.findall(txt.lower())[:40]]
            if mi > 0:
                toks += ['P_' + w for w in WORD.findall(msgs[mi - 1]['text'].lower())[:30]]
            rows.append(dict(
                di=di, cand=c, val=v, unit=u, toks=' '.join(toks), n=len(msgs), nc=len(found),
                txtlen=len(txt), relpos=st / max(len(txt), 1),
                prevside=msgs[mi - 1]['side'] if mi > 0 else -1,
                midx=mi, mrev=len(msgs) - 1 - mi,
                ncm=sum(1 for f in found if f[0] == mi), vert=VERTS.index(vert)))
    return pd.DataFrame(rows)


# --- 2. признаки ---
NUM_COLS = ['val', 'n', 'nc', 'txtlen', 'relpos', 'prevside', 'midx', 'mrev', 'ncm', 'vert']


def dense_features(c):
    d = c[NUM_COLS].copy()
    d['logv'] = np.log1p(c.val.fillna(0))
    d['unit'] = c.unit.map({'': 0, 'k': 1, 'm': 2})
    g = c.groupby('di')
    d['rank_val'] = g.val.rank(ascending=False)
    d['pos'] = g.cumcount()
    d['pos_rev'] = g.cumcount(ascending=False)
    d['has_digit'] = c.cand.str.contains(r'\d').astype(int)
    d['clen'] = c.cand.str.len()
    d['is_max'] = (c.val == g.val.transform('max')).astype(int)
    return d.values.astype(float)


def fit_model(cands, df):
    y = (cands.cand.values == df.target.values[cands.di.values]).astype(int)
    vec = CountVectorizer(token_pattern=r'\S+', min_df=5, binary=True, lowercase=False)
    X = sp.hstack([sp.csr_matrix(dense_features(cands)), vec.fit_transform(cands.toks)]).tocsr()
    model = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                               min_child_samples=10, colsample_bytree=0.3, subsample=0.8,
                               subsample_freq=1, verbose=-1, n_jobs=2)
    model.fit(X, y)
    return vec, model


def predict(cands, n_dialogs, vec, model, th=0.5):
    X = sp.hstack([sp.csr_matrix(dense_features(cands)), vec.transform(cands.toks)]).tocsr()
    cands = cands.assign(p=model.predict_proba(X)[:, 1])
    res = ['NONE'] * n_dialogs
    for di, g in cands.groupby('di'):
        g = g[g.p > th]
        if len(g):
            res[di] = g.loc[g.p.idxmax(), 'cand']
    return np.array(res)


def macro_f1(df, pred):
    scores = []
    for v in VERTS:
        m = (df.vertical == v).values
        p, t = pred[m], df.target.values[m]
        P, T = (p != 'NONE').sum(), (t != 'NONE').sum()
        C = ((p == t) & (p != 'NONE')).sum()
        scores.append(2 * C / (P + T))
    return np.mean(scores), scores


if __name__ == '__main__':
    train = pd.read_csv(f'{DATA}/train.csv', dtype=str)
    val = pd.read_csv(f'{DATA}/val.csv', dtype=str)
    test = pd.read_csv(f'{DATA}/test.csv', dtype=str)

    # сначала учимся на train и смотрим качество на val
    vec, model = fit_model(make_candidates(train), train)
    val_pred = predict(make_candidates(val), len(val), vec, model)
    score, per_vert = macro_f1(val, val_pred)
    print('val macro F1:', round(score, 4), [round(s, 3) for s in per_vert])

    # финальная модель на train + val
    full = pd.concat([train, val], ignore_index=True)
    vec, model = fit_model(make_candidates(full), full)
    test_pred = predict(make_candidates(test), len(test), vec, model)

    out = pd.DataFrame({'chat_id': test.chat_id, 'target_price': test_pred})
    out.to_csv('answer.csv', index=False, encoding='utf-8')
    print('saved answer.csv', out.shape, 'NONE share:', round((test_pred == 'NONE').mean(), 3))
