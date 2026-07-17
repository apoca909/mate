""" Named entity recognition fine-tuning: utilities to work with CLUENER task. """
import torch
import logging
import os
import copy
import json
from torch.utils.data import IterableDataset
from .utils_ner import  full_to_half, proc_diff, transfor_english_symbol_to_chinese
import random

from .generate import *
try:
    from text_diff import diff_match_patch
except Exception as e:
    pass

try:
    from .text_diff import diff_match_patch
except Exception as e:
    pass

logger = logging.getLogger(__name__)

class InputExample(object):
    """A single training/test example for token classification."""
    def __init__(self, guid, text_a, labels, text_b, pointing, cor):
        """Constructs a InputExample.
        Args:
            guid: Unique id for the example.
            text_a: list. The words of the sequence.
            labels: (Optional) list. The labels for each word of the sequence. This should be
            specified for train and dev examples, but not for test examples.
        """
        self.guid = guid
        self.text_a = text_a   #
        self.labels = labels
        self.text_b = text_b   #
        self.pointing = pointing
        self.cor = cor

    def __repr__(self):
        return str(self.to_json_string())
    def to_dict(self):
        """Serializes this instance to a Python dictionary."""
        output = copy.deepcopy(self.__dict__)
        return output
    def to_json_string(self):
        """Serializes this instance to a JSON string."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

class InputFeatures(object):
    """A single set of features of data."""
    def __init__(self, input_ids, input_mask, input_len, segment_ids, label_ids, mlm_ids):
        self.input_ids = input_ids
        self.input_mask = input_mask
        self.segment_ids = segment_ids
        self.label_ids = label_ids
        self.mlm_ids   = mlm_ids
        self.input_len = input_len

    def __repr__(self):
        return str(self.to_json_string())

    def to_dict(self):
        """Serializes this instance to a Python dictionary."""
        output = copy.deepcopy(self.__dict__)
        return output

    def to_json_string(self):
        """Serializes this instance to a JSON string."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def text_to_fixed_tensor(text, max_length=512):
    # 填充或截断文本到固定长度
    padded_text = text.ljust(max_length)[:max_length]
    # 转换为ASCII值
    ascii_values = [ord(c) for c in padded_text]
    # 创建张量
    tensor = torch.tensor(ascii_values, dtype=torch.float32)
    return tensor

def fixed_tensor_to_text(tensor):
    # 将ASCII值转换回字符
    text = ''.join([chr(int(i.item())) for i in tensor])
    # 去除填充的空格
    return text.rstrip()


def collate_fn(features):
    def merge(datas):
        bs = len(datas)
        lens = [d['input_len'] for d in datas]
        maxlen = max(lens)
        all_input_ids = torch.zeros(bs, maxlen).long()
        all_attention_mask = torch.zeros(bs, maxlen).long()
        all_token_type_ids = torch.zeros(bs, maxlen).long()
        all_label_ids = torch.zeros(bs, maxlen).long()
        all_mlm_ids = torch.zeros(bs, maxlen).long()
        all_lens = torch.tensor(lens, dtype=torch.long)
        all_pointing = torch.zeros(bs, maxlen).long()
        all_tokens_ori  = torch.zeros(bs, maxlen+512).long()
        all_tokens_cor  = torch.zeros(bs, maxlen+512).long()

        for i, data in enumerate(datas):
            input_ids = data['input_ids']
            input_mask = data['input_mask']
            segment_ids = data['segment_ids']
            mlm_ids = data['mlm_ids']
            label_ids = data['label_ids']
            edit_pointing = data['pointing']
            tokens_ori = data['tokens_ori'] 
            tokens_cor = data['tokens_cor']
            tokens_ori_ids =  text_to_fixed_tensor(' '.join(tokens_ori), max_length=(maxlen+512))
            tokens_cor_ids = text_to_fixed_tensor(' '.join(tokens_cor), max_length=(maxlen+512))  # le.inverse_transform(tokens_cor_ids)
            #
            end = lens[i]
            try:
                all_input_ids[i, : end] = torch.tensor(input_ids, dtype=torch.long)
                all_attention_mask[i, : end] = torch.tensor(input_mask, dtype=torch.float)
                all_token_type_ids[i, :end] = torch.tensor(segment_ids, dtype=torch.float)
                all_mlm_ids[i, :end] = torch.tensor(mlm_ids, dtype=torch.long)
                all_label_ids[i, : end] = torch.tensor(label_ids, dtype=torch.long)
                all_pointing[i, : end] = torch.tensor(edit_pointing, dtype=torch.long)

                all_tokens_ori[i] = tokens_ori_ids
                all_tokens_cor[i] = tokens_cor_ids
            except Exception as e:
                raise
        return all_input_ids, all_attention_mask, all_token_type_ids, all_label_ids, all_mlm_ids, all_pointing, all_lens, all_tokens_ori, all_tokens_cor
    exa = merge(features)
    return exa


def convert_example_to_feature(example, label_list, tokenizer):
    label_map = {label: i for  label, i in label_list.items()}
    tokens_a = example.text_a   # default example.text_a is chinese str  list
    tokens_b = example.text_b
    tokens_cor = example.cor
    pointing = example.pointing
    label_ids = [label_map[x] for x in example.labels]
    segment_ids = [0] * len(tokens_a)
    
    input_ids = tokenizer.convert_tokens_to_ids(tokens_a)
    mlm_ids   = tokenizer.convert_tokens_to_ids(tokens_b)
    input_mask = [1] * len(input_ids) #1 if mask_padding_with_zero else 0
    input_len = len(label_ids)
    assert len(label_ids) == len(input_mask) == len(segment_ids), f"{len(label_ids)} == {len(input_mask)} == {len(segment_ids)}"
    
    feature = {
        'input_ids':input_ids, 'input_mask':input_mask, 'input_len':input_len, 
        'segment_ids':segment_ids, 'label_ids':label_ids, 'mlm_ids':mlm_ids, 'pointing':pointing, 'tokens_cor':list(tokens_cor), 'tokens_ori':list(example.text_a)
        }
    return feature

def seq_pad(seq, max_seq_length, pad_token):
    pad_seq = [_ for _ in seq]
    while len(pad_seq) < max_seq_length:
        pad_seq.append(pad_token)
    return pad_seq

def add_noise(ori, cor, noise, b2=0.1):
    if len(ori) != len(cor) or random.random() < b2:
        return ori
    
    noise_c = None
    ori_noised = [c for c in ori]
    index = [i for i, _ in enumerate(ori)]
    random.shuffle(index)

    cnt = min(int(len(index)*0.2), 4)
    choosed_index = index[0:cnt]
    for i in choosed_index:
        noise_chars = noise.get(ori[i], [])
        if len(noise_chars) == 0:
            continue
        else:
            if random.random() < 0.1:
                noise_chars = noise_chars + ['']
        noise_c = random.choice(noise_chars)
        ori_noised[i] = noise_c
    #logger.info(f'add noise: {ori} -> {"".join(ori_noised)}')
    return ''.join(ori_noised)



class CSCIterableDataset(IterableDataset):
    def __init__(self, fpath,  mode, tokenizer, args=None):
        
        self.fpath = fpath
        self.mode = mode
        self.tokenizer = tokenizer
        self.args  = args
        self.tdiff = diff_match_patch()
        self.mask_tok = '[MASK]'
        self.rep_tok1 = '[unused97]'  #<HINT>
        self.rep_tok2 = '[unused98]'  #</HINT>
        self.del_tok  = '[unused99]'
        self.max_samples = args.max_samples if hasattr(args, 'max_samples') else -1
        self.label_ids = self.get_labels(os.path.join(args.data_dir, args.label_file))
        self.noise_sims   = get_fuses(os.path.join(args.data_dir, 'rules/noise0.txt'))  #噪声字、近似字
        self.lines = self.load_data(fpath, mode, self.args.train_max_seq_length)
        #self.info = {'start':0, 'end':len(self.lines)  if mode == 'train' else len(self.lines), }
        self.info = {'start':0, 'end':self.max_samples  if mode in ['train'] and self.max_samples > 0 else len(self.lines), }
        self.edit_cnt = {}
        
        self.chaizi = load_chaizi(path=os.path.join(args.data_dir, 'rules/jiegou.json'))
        self.simyin, self.homos = load_simyin(path=os.path.join(args.data_dir, 'rules/homo.txt'))
        self.simfont = load_font_sim(path=os.path.join(args.data_dir, 'rules/font.txt'))
        self.chars_often = load_chars_often(path=os.path.join(args.data_dir, 'rules/freq.txt'))
        
    @classmethod
    def load_data(self, fpath, mode, train_max_seq_length):
        if not os.path.exists(fpath):
            return []
        
        with open(fpath, 'r', encoding='utf8') as f:
            assert os.path.exists(fpath)
            if fpath.endswith('.json'):
                lines =  json.load(f)
            elif fpath.endswith('.txt'):
                lines = []
                cnt = 0
                diff_cnt = [0, 0]   #统计 相同句、纠错句 占比
                for _line in f:
                    _line = full_to_half(_line).lower()
                    _line = transfor_english_symbol_to_chinese(_line)
                    try:
                        if len(_line.strip().split('\t')) == 2:
                            original_text, corrected_text = _line.strip().split('\t')
                        elif len(_line.strip().split('\t')) == 1:
                            original_text = _line.strip()
                            corrected_text = original_text
                        else:
                            raise
                    except Exception as e:
                        print(_line)
                        cnt += 1
                        continue
                    ori_len = len(original_text)
                    if mode == 'train' and (ori_len > train_max_seq_length or ori_len <= 3) : 
                        continue
                    
                    if original_text == corrected_text:
                        diff_cnt[0] += 1
                    else:
                        diff_cnt[1] += 1
                    line_dict = {'original_text':original_text, 'corrected_text':corrected_text}
                    lines.append(line_dict)
                logger.info(f'{fpath} err cnt {cnt} {diff_cnt}')
        
        return lines

    @classmethod
    def get_labels(self, fpath):
        """See base class."""
        label_file_path = os.path.join(fpath)
        label_ids = {}
        with open(label_file_path, 'r', encoding='utf-8') as f:
            if label_file_path.endswith(".json"):
                label_ids = json.load(f)
            else:
                raise ValueError(f"invalid label map format: {label_file_path}")
        return label_ids
    

    def __len__(self):
        return self.info['end']

    def __iter__(self):
        lines = [ _ for _ in self.lines]
        mode  = self.mode
        if mode == 'train':
            lines = window_shuffle(lines)
            logger.info(f'shuffle done!')
        _cnt = 0
        _drop = 0
        for i, line in enumerate(lines):
            if _cnt > self.info['end']:
                break
            noised = line['original_text']   #加噪后的
            cor = line['corrected_text']       #纠错后的
            if mode == 'train' :
                if noised == cor:
                    noised = add_noise(noised, cor, self.noise_sims, 1.0)
                else:
                    if random.random() <= self.args.noise_rate :
                        noised = noise_generate(noised, self.chaizi, self.simyin, self.simfont, self.homos, self.noise_sims, self.chars_often)
            diffs = [(0, "C") ] + self.tdiff.diff_main(noised, cor) + [(0, "S")] + [(0, "")]
            #
            t = proc_diff(diffs, self.del_tok, self.mask_tok, self.rep_tok1, self.rep_tok2, self.args.b1, using_swap=True, mode=mode, use_hint_mlm=self.args.use_hint_mlm)
            #[ori_chs, edit_tag, cor_chs, pointing]
            if len(t) != 5: 
                _drop  = _drop +  1
                continue
            text_a  = t[0]
            labels  = t[1]
            text_b  = t[2]
            pointing = t[3]
            edit_cnt_ = t[4]
            #check labels invlid drop
            label_invalid = False
            for label in labels:
                if label not in self.label_ids:
                    label_invalid = True
                    break
            
            if len(labels) > self.args.train_max_seq_length or label_invalid is True:
                _drop  = _drop +  1
                continue
            
            example = InputExample(guid=f'{mode}_{i}', text_a=text_a, labels=labels, text_b=text_b, pointing=pointing, cor=cor)
            feature = convert_example_to_feature(example, self.label_ids, self.tokenizer)
            
            if i < 1:
                logger.info("*** Example ***")
                logger.info(f"guid: {example.guid}")
                input_tags = example.labels
                logger.info(f"tokens_ori: {noised}")
                logger.info(f"tokens_cor: {cor}")
                logger.info(f"tokens mlm in: {text_a}")
                logger.info(f'input_tags:{input_tags}')
                logger.info(f"tokens mlm out: {text_b}")
                logger.info(f"pointing: {feature['pointing']}")
            _cnt += 1
            yield feature
        logger.info(f"{mode} dataset edit cnt: {self.edit_cnt} drop {_drop}")

def window_shuffle(lines, step=128):
    lines = sorted(lines, key= lambda x:len(x['original_text']))
    tmp = []
    for i in range(0, len(lines), step):
        window = lines[i:i+step]
        tmp.append(window)
    random.shuffle(tmp)
    new_lines = []
    for w in tmp:
        new_lines.extend(w)
    return new_lines

def merge_csc_files(srcs, tar):
    ftar = open(tar, 'w', encoding='utf-8')
    for fpath in srcs:
        with open(fpath, 'r', encoding='utf8') as f:
            assert os.path.exists(fpath)
            if fpath.endswith('.json'):
                lines =  json.load(f)
            elif fpath.endswith('.txt'):
                lines = []
                cnt = 0
                for _line in f:
                    _line = full_to_half(_line).lower()
                    _line = transfor_english_symbol_to_chinese(_line)
                    try:
                        original_text, corrected_text = _line.strip().split('\t')
                    except Exception as e:
                        print(_line)
                        cnt += 1
                        continue
                    line_dict = {'original_text':original_text, 'corrected_text':corrected_text}
                    lines.append(line_dict)
            for i, line in enumerate(lines):
                if 'original_text' in line.keys():
                    ori = line['original_text']
                    cor = line['corrected_text']
                elif 'source' in line.keys():
                    ori = line['source']
                    cor = line['target']
                print(f'{ori}\t{cor}', file=ftar)
    ftar.flush()
    ftar.close()

def proc_rmrb(fpath):
    ftar = open(fpath + '.txt', 'w', encoding='utf-8')
    for line in open(fpath, 'r', encoding='utf-8'):
        slots = line.strip().split()
        line_text = []
        for s in slots:
            pos = s.find('/')
            line_text.append(s[0:pos])
        print(''.join(line_text)+'\t'+''.join(line_text), file=ftar)
    ftar.flush()
    ftar.close()


def get_fuses(fpath):
    noise = {}
    if not os.path.exists(fpath):
        return noise
    
    for line in open(fpath, 'r', encoding='utf-8'):
        chars = line.strip().split()
        if len(chars) == 1:
            continue
        noise[chars[0]] = chars[1:]
    logger.info(f'load noise chars from {fpath} with {len(noise)} entries')
    return noise


def proc_fuses(fpath1, fpath2, fpath3):
    noise1 = get_fuses(fpath1)
    noise2 = get_fuses(fpath2)
    fw = open(fpath3, 'w', encoding='utf-8')
    for k, v in noise1.items():
        if k in noise2.keys():
            v.extend(noise1[k])
            v = list(set(v))
        else:
            pass
        vv = ' '.join(v)
        print(f'{k} {vv}', file=fw)
    fw.flush()
    fw.close()
