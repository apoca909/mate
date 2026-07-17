from pycorrector import T5Corrector
import os
from processors.utils_ner import transfor_english_symbol_to_chinese

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
###use pycorrector train and test.
m = T5Corrector(model_name_or_path='D:\\workspace\\MateRepos\\mate_prj\\pycorrector\\outputs-mengzi-t5-base-chinese-correction-v1')


def file_infer(filetag):
    path= f"../mate_datas/datasets/csc/{filetag}.txt"
    fw = open(f'../mate_datas/outputs/t5_v2/{filetag}_prediction.txt', mode='w', encoding='utf-8')

    for line in open(path, 'r', encoding='utf-8'):
        line = line.strip()
        if not line:
            continue
        source, target = line.split('\t')   
        pred = m.correct_batch([source])[0]
        
        pred = pred['target']
        line_ = transfor_english_symbol_to_chinese(source+ '\t' + pred + '\t' + target)
        print(line_, file=fw)

    fw.flush()
    fw.close()

for tag in ['test13', 'test14', 'test15', 'test_law', 'test_med','test_odw', 'test_c2k']:
    file_infer(tag)