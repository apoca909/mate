dir = 'D:\\workspace\\MateRepos\\mate_prj\\mate_datas\\datasets\\csc'

datas = ['test13', 'test14', 'test15', 'test_law', 'test_med','test_odw', 'test_c2k']

import os
from processors.utils_ner import transfor_english_symbol_to_chinese

def extract_text():
    for data in datas:
        tpath = os.path.join(dir, 'text', f'{data}.txt')
    fw = open(tpath, mode='w', encoding='utf-8')
    for line in open(os.path.join(dir, f'{data}.txt'), 'r', encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        source, target = line.split('\t')
        line_ = transfor_english_symbol_to_chinese(source)
        print(line_, file=fw)

    fw.flush()
    fw.close()


def pinjie():
    for data in datas:
        ds_result = os.path.join(dir, 'text', 'ds1', f'{data}.txt')
        
        if not os.path.exists(ds_result):
            print(f"{ds_result} not exists")
            continue
        ds_lines = open(ds_result, 'r', encoding='utf-8').readlines()
        
        gold_result = os.path.join(dir, f'{data}.txt')
        gold_result_lines = open(gold_result, 'r', encoding='utf-8').readlines()
        if len(ds_lines) != len(gold_result_lines):
            print(f"{ds_result} and {gold_result} line count not match")
            continue
        
        
        fw = open(os.path.join(dir, 'text', 'ds1', '3tups',f'{data}_prediction.txt'), mode='w', encoding='utf-8')
        
        for i, line in enumerate(ds_lines):
            gold_line = gold_result_lines[i].strip().split('\t')
            lline = transfor_english_symbol_to_chinese(gold_line[0] + '\t' + line.strip() + '\t' + gold_line[1])
            print(lline, file=fw)
        fw.flush()
        fw.close()
pinjie()
        