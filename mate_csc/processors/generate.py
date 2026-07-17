import random
import json
import os

def load_chaizi(path="D:\\workspace\\res_input_output\\resource\\zh_jiegou.json"):
    with open(path, 'r', encoding='utf-8') as f:
        js = json.load(f)
        chaizi = {}
        for k, v in js.items():
            #print(k, v)
            comp = v['components']
            vals = []
            for c in comp:
                if type(c) == dict:
                    for d in c['components']:
                        if type(d) == str:
                            if len(d) > 1:
                                d = d[-1]
                            vals.append(d)
                        else:
                            pass
                elif type(c) == str:
                    if len(c) > 1:
                        c = c[-1]
                    vals.append(c)
            chaizi[k] = vals
    return chaizi

def load_simyin(path="D:\\workspace\\res_input_output\\resource\\chinese_homophone_word.txt"):
    key_values = {}
    homos = {}
    for line in open(path, 'r', encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        
        key = parts[0]
        values = parts
        key_values[key] = values
        for v in values:
            homos[v] = key.replace('_', '')
    return key_values, homos

def load_font_sim(path="D:\\workspace\\res_input_output\\resource\\feat1_sim.txt"):
    topn = 21 #top 20
    font_sims = {}
    for line in open(path, 'r', encoding='utf-8'):
        tups = line.strip().split('\t')
        t0 = tups[0]
        t_sims = []
        for t in tups[1:topn]:
            t_sims.append(t.split()[0])
        font_sims[t0] = t_sims
    return font_sims

def load_chaizi(path="D:\\workspace\\res_input_output\\resource\\zh_jiegou.json"):
    with open(path, 'r', encoding='utf-8') as f:
        js = json.load(f)
        chaizi = {}
        for k, v in js.items():
            #print(k, v)
            comp = v['components']
            vals = []
            for c in comp:
                if type(c) == dict:
                    for d in c['components']:
                        if type(d) == str:
                            if len(d) > 1:
                                d = d[-1]
                            vals.append(d)
                        else:
                            pass
                elif type(c) == str:
                    if len(c) > 1:
                        c = c[-1]
                    vals.append(c)
            chaizi[k] = vals
    return chaizi

def load_chars_often(path="D:\\workspace\\res_input_output\\resource\\char_freq.txt"):
    chars = []
    for line in open(path, 'r', encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        char = line.split()[0]
        chars.append(char)
    return chars[0:1000]

def get_fuses(fpath="D:\\workspace\\res_input_output\\resource\\noise0.txt"):
    noise = {}
    if not os.path.exists(fpath):
        return noise
    
    for line in open(fpath, 'r', encoding='utf-8'):
        chars = line.strip().split()
        if len(chars) == 1:
            continue
        noise[chars[0]] = chars[1:]
    
    return noise

def noise_generate(text, chaizi, simyin, simfont, homos, rules, chars_often):
    if len(text) == 0:
        return text
    text = list(text)
    sz = len(text)
    cnt = min(int(len(text)*0.2), 5)
    idx = [_ for _ in range(sz)]
    random.shuffle(idx)
    pos = idx[0:cnt]
    
    p1 = random.random()
    p2 = random.random()
    
    if p1 < 0.8:
        #替换
        for i in pos:
            text[i] = random.choice(rules.get(text[i], [text[i]]))
    elif p1 < 0.9:
        # 插入
        for i in pos:
            text[i] = text[i] + random.choice(chars_often)
    elif p1 <= 1.0:
        # 删除
        for i in pos:
            text[i] = ''
    
    return ''.join(text)