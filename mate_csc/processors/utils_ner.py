
import json
import os
import re
import random
try:
    from text_diff import diff_match_patch
except Exception as e:
    pass

try:
    from .text_diff import diff_match_patch
except Exception as e:
    pass

def full_to_half(text):
    result = []
    for char in text:
        code = ord(char)
        # 全角字母A-Z (0xFF21-0xFF3A) → 半角 (0x41-0x5A)
        if 0xFF21 <= code <= 0xFF3A:
            result.append(chr(code - 0xFEE0))
        # 全角字母a-z (0xFF41-0xFF5A) → 半角 (0x61-0x7A)
        elif 0xFF41 <= code <= 0xFF5A:
            result.append(chr(code - 0xFEE0))
        # 全角数字0-9 (0xFF10-0xFF19) → 半角 (0x30-0x39)
        elif 0xFF10 <= code <= 0xFF19:
            result.append(chr(code - 0xFEE0))
        else:
            if code == 0x3000 or code == 32:
                #跳过空格
                pass
            else:
                result.append(char)
    return ''.join(result)



PUN_ZH2EN_DICT = {'，': ',', '；': ';', '！': '!', '？': '?', '：': ':', '（': '(', '）': ')',
                      '—': '-', '～': '~', '＜': '<', '＞': '>',
                      "‘": "'", "’": "'", '”': '"', '“': '"',
                      }
def transfor_chinese_symbol_to_english(text, kv_dict=PUN_ZH2EN_DICT):
    """   将英文标点符号转化为中文标点符号, 位数不能变防止pos_id变化   """
    for k, v in kv_dict.items():  # 英文替换
        text = text.replace(k, v)
    return text

PUN_EN2ZH_DICT = {",": "，", ";": "；", "!": "！", "?": "？", ":": "：",
                  "(": "（", ")": "）", "_": "—"}
def transfor_english_symbol_to_chinese(text, kv_dict=PUN_EN2ZH_DICT):
    """   将英文标点符号转化为中文标点符号, 位数不能变防止pos_id变化   """
    for k, v in kv_dict.items():  # 英文替换
        text = text.replace(k, v)
    if text and text[-1] == ".":  # 最后一个字符是英文.
        text = text[:-1] + "。"

    if text and "\"" in text:  # 双引号
        index_list = [i.start() for i in re.finditer("\"", text)]
        if index_list:
            for idx, index in enumerate(index_list):
                symbol = "“" if idx % 2 == 0 else "”"
                text = text[:index] + symbol + text[index + 1:]

    if text and "'" in text:  # 单引号
        index_list = [i.start() for i in re.finditer("'", text)]
        if index_list:
            for idx, index in enumerate(index_list):
                symbol = "‘" if idx % 2 == 0 else "’"
                text = text[:index] + symbol + text[index + 1:]
    return text

def get_sequence_gold_pred_tag(toks, golds, preds, step):
    assert len(toks) == len(golds) == len(preds), f"step:{step} {len(toks)} {len(golds)} {len(preds)}"
    
    for i, x in enumerate(golds):
        if len(golds[i]) == 3:
            golds[i] = golds[i][2]
    
    for i, x in enumerate(preds):
        if len(preds[i]) == 3:
            preds[i] = preds[i][2]
    
    token_gold_pred = [('', 'O', 'O')] + [i for i in zip(toks, golds, preds)] + [('', 'O', 'O')]
    size = len(token_gold_pred)
    raw_str = ''
    
    for k in range(1, size):
        cur = token_gold_pred[k]
        prev = token_gold_pred[k - 1]
        if prev[1:3] == cur[1:3]:
            raw_str += cur[0]
        elif prev[1:3] != cur[1:3]:
            if prev[1:3] == ('O', 'O'):
                raw_str += '' + cur[0]      #' ' + cur[0]
            elif prev[1:3] != ('O', 'O'):
                    raw_str += '/' + prev[1] + '/' + prev[2] + '' + cur[0]  #'/' + prev[1] + '/' + prev[2] + ' ' + cur[0]
    
    return raw_str.strip()

def only_mask_recheck(ori, cor):
    check_ok = True
    #检查 mlm 只有mask
    for i, o in enumerate(ori):
        if o == "[MASK]" or o == 103:
            #cor[i] any
            pass
        else:
            if o != cor[i]:
                check_ok = False
    if check_ok is False: 
        print(f"check error: \n{ori}\n{cor}")
        raise

def find_match_pos(cur_tag, cur_txt, i, diffs):
    #查找最近交换位，找不到返回-1
    idx = -1
    for _idx, _d in enumerate(diffs[i+1:]):
        tag, tok = _d
        if cur_tag + tag == 0 and tok == cur_txt:
            idx = _idx
            break
    return idx + i + 1


def proc_diff(diffs, tok_del, tok_mask, rep_tok1, rep_tok2, b1=0.5, using_swap=True, mode='train', use_hint_mlm=1):
    ori_chs = []
    cor_chs = []
    edit_tag = []
    pointing = []
    shift = 1
    use_tok_del = False  # if True  del token  pointing 0
    edit_cnt = {}
    j = 0
    while j < len(diffs) - 1:
        cur_tag, cur_txt = diffs[j]
        nxt_tag, nxt_txt = diffs[j + 1]

        if j + 2 <= len(diffs) - 1:
            nnxt_tag, nnxt_txt = diffs[j + 2]
        else:
            nnxt_tag, nnxt_txt = 0, ''
        
        _sz = len(cur_txt)
        _sz_nxt = len(nxt_txt)
        
        
        if cur_tag == 0:   #same text just copy
            edit_tag.extend(["S-INS|0"] * _sz)
            ori_chs.extend(cur_txt)
            cor_chs.extend(cur_txt)
            pointing.extend([shift + _ for _ in range(_sz)] )
            shift = shift + _sz
        elif cur_tag == -1 :
            if nxt_tag == 1:                            #替换操作，长度可能不匹配
                if mode == 'train':
                    p = random.random()
                else:
                    p = 0   #测试一阶段
                if p <= b1:
                    #predict edit tag  or test step 1
                    edit_tag[-1] = f"S-INS|{len(nxt_txt)}"    #插入目标字符个数
                    edit_tag.extend(["S-DEL|1"] * _sz)        #当前字符预测为删除标签，目标词为tok_del
                    edit_cnt[f'ins|{len(nxt_txt)}_del|{_sz}'] = edit_cnt.get(f'ins|{len(nxt_txt)}_del|{_sz}', 0) + 1
                    
                    ori_chs.extend(cur_txt)
                    if use_tok_del:
                        cor_chs.extend([tok_del] * _sz)         #目标词为tok_del，同时 预测edit_tag标签|INS|n，待纠模式
                        pointing[-1] = pointing[-1] + _sz
                        pointing.extend([0] * _sz)
                    else:
                        cor_chs.extend(cur_txt)
                        pointing.extend([shift + _ for _ in range(_sz)])
                    shift = shift + _sz
                else:
                    #FELIX MODE   test step 2
                    if use_hint_mlm == 1:
                        new_ori_part = [tok_mask] * _sz_nxt + [rep_tok1] + list(cur_txt) + [rep_tok2]
                        new_cor_part = list(nxt_txt)        + [rep_tok1] + list(cur_txt) + [rep_tok2]
                        _psz = _sz + _sz_nxt + 2
                    else:
                        new_ori_part = [tok_mask] * _sz_nxt
                        new_cor_part = list(nxt_txt)
                        _psz = _sz_nxt
                    
                    #edit_tag[-1] = f"S-INS|0"       #len(nxt_txt)             #插入目标字符个数
                    edit_tag.extend(["S-INS|0"] * len(new_ori_part))           #忽略
                    ori_chs.extend(new_ori_part)
                    cor_chs.extend(new_cor_part)                                #构造 [MASK] <HINT> </HINT>   FELIX MODE
                    
                    part_pointing = [shift + _ for _ in range(_psz)]
                    pointing.extend(part_pointing)

                    #pointing[-1] = pointing[-1] +  _sz + _sz_nxt + 2
                    #pointing.extend([0] * (_sz + _sz_nxt + 2))    # pointing jump the hints
                    shift = shift + _psz
                    
                j += 1
                
            elif nxt_tag == 0:      #删除操作
                if nnxt_tag == 1 and nnxt_txt == cur_txt and using_swap is True:
                    #处理相邻的交换操作 -1 0 1；较远的暂时不处理了。
                    edit_tag.extend(["S-INS|0"] * (_sz + _sz_nxt))
                    ori_chs.extend(cur_txt  + nxt_txt )
                    cor_chs.extend(cur_txt  + nxt_txt )     #被删除词，补充删除词占位标记
                    
                    pointing[-1] = pointing[-1] + _sz
                    p_nnxt = pointing[-1] - _sz
                    
                    edit_cnt[f'swap|{len(cur_txt)}'] = edit_cnt.get(f'swap|{len(cur_txt)}', 0) + 1

                    p_cur = [ shift +  _ for _ in range(_sz - 1) ] + [ shift + _sz_nxt + _sz - 1]
                    
                    pointing.extend(p_cur) 
                    shift = shift + _sz   
                    
                    p_nxt = [shift + _ for _ in range(_sz_nxt )]
                    pointing.extend( p_nxt)
                    
                    pointing[-1] = p_nnxt  # swap pos
                    
                    shift = shift + _sz_nxt 
                    
                    j = j + 2
                else:
                    edit_tag.extend(["S-DEL|1"] * _sz)
                    ori_chs.extend(cur_txt)
                    edit_cnt[f'del|{_sz}'] = edit_cnt.get(f'del|{_sz}', 0) + 1
                    if use_tok_del:
                        cor_chs.extend([tok_del] * _sz)         #目标词为tok_del，同时 预测edit_tag标签|INS|n，待纠模式
                        pointing[-1] = pointing[-1] + _sz
                        pointing.extend([0] * _sz)
                    else:
                        cor_chs.extend(cur_txt)
                        pointing.extend([shift + _ for _ in range(_sz)])
                        
                    shift = shift + _sz
            
        elif cur_tag == 1:
            if nxt_tag == 0:  #插入操作
                if nnxt_tag == -1 and nnxt_txt == cur_txt and using_swap is True:
                    #交换操作2
                    #研究员算法 -> 算法研究员    C 研 究 员 算 法 S  -> 4 2 3 6 5 1 0
                    #[(0, 'C'), (1, '算法'), (0, '研究员'), (-1, '算法'), (0, 'S'), (0, '')]
                    
                    edit_tag.extend(["S-INS|0"] * (_sz + _sz_nxt))
                    ori_chs.extend(   nxt_txt + cur_txt)
                    cor_chs.extend(   nxt_txt + cur_txt)     
                    edit_cnt[f'swap|{len(cur_txt)}'] = edit_cnt.get(f'swap|{len(cur_txt)}', 0) + 1

                    p_nnxt = pointing[-1]
                    pointing[-1] = pointing[-1] + _sz_nxt
                    
                    p_cur = [ shift  +   _ for _ in range(_sz_nxt - 1) ]  + [shift - 1 + _sz + _sz_nxt]  #
                    
                    pointing.extend(p_cur) 
                    
                    p_nxt = [shift  + _sz_nxt +  _ for _ in range(_sz- 1 )]
                    shift = shift + + _sz +  _sz_nxt 
                    
                    pointing.extend(p_nxt)
                    pointing.append(p_nnxt)
                    
                    j = j + 2
                else:
                    if mode == 'train':
                        p = random.random()
                    else:
                        p = 1
                    if p <= 0.5 :
                        #CLOZE 完形填空 test step 2  MASK -> correct token
                        edit_tag.extend(["S-INS|0"] * len(cur_txt))
                        ori_chs.extend([tok_mask] * len(cur_txt))
                        cor_chs.extend(cur_txt)
                        
                        pointing[-1] = pointing[-1] + _sz
                        pointing.extend([0] * _sz)
                        shift = shift + _sz
                        edit_cnt[f'ins|{_sz}'] = edit_cnt.get(f'ins|{_sz}', 0) + 1
                    else:
                        #test step 1
                        #跳过插入字符,不带[MASK], edit_tag标签提示 INS|n
                        edit_tag[-1] = f"S-INS|{_sz}"
                        edit_cnt[f'ins|{_sz}'] = edit_cnt.get(f'ins|{_sz}', 0) + 1
                        
        j = j + 1
    
    ori_chs[0]  = '[CLS]'
    ori_chs[-1] = '[SEP]'
    cor_chs[0]  = '[CLS]'
    cor_chs[-1] = '[SEP]'
    pointing[-1] = 0
    only_mask_recheck(ori_chs, cor_chs)
    # for i, _edit_tag in enumerate(edit_tag[:-1]):
    #     if _edit_tag == 'S-INS|1' and edit_tag[i+1] == 'S-INS|1':
    #         print('tag err.')
    

    assert len(ori_chs) == len(edit_tag) == len(cor_chs) == len(pointing) , f'{len(ori_chs)} {len(edit_tag) } {len(cor_chs)} {len(pointing)}'
    return   [ori_chs, edit_tag, cor_chs, pointing, edit_cnt]


def pred_step2_proc(token_ids, labels, ori_sent, use_hint_mlm=1):
    
    mask_id = 103  # [MASK]
    rep_tok1_id = 97 #'[unused97]'  #<REP>
    rep_tok2_id = 98 #'[unused98]'  #</REP>

    rep_tok1 = '[unused97]'
    rep_tok2 = '[unused98]'

    ori_sent_tokens = [ _ for _ in list(ori_sent)]
    
    i = 0
    seqlen = len(labels)
    while i < seqlen:
        label = labels[i]
        ins_cnt = 0
        if label[0:6] == 'S-INS|':
            #替换操作，插入+删除
            ins_cnt = int(label[-1])
            
            if ins_cnt > 0:
                if i == seqlen-1 or labels[i+1] == labels[i]:
                    i = i+1
                    continue
                del_len = 0
                while labels[i+1+del_len] == 'S-DEL|1':
                    del_len += 1
                
                if ins_cnt == del_len == 1 and ori_sent_tokens[i+1] in []:  #剔除ta '他', '她',
                    token_ids[i] = [token_ids[i]] + [token_ids[i+1]]
                    ori_sent_tokens[i] =  [ori_sent_tokens[i]] + [ori_sent_tokens[i+1]]
                    i += 1
                    continue
                token_ids[i] = [token_ids[i]] + [mask_id] * ins_cnt  #
                ori_sent_tokens[i] =  [ori_sent_tokens[i]] + ['[MASK]'] * ins_cnt
                
                if del_len > 0 and use_hint_mlm == 1:
                    if del_len == 1:
                        token_ids[i + 1] = [rep_tok1_id ]  + [token_ids[i+1]] +[rep_tok2_id]
                        ori_sent_tokens[i+1] =  [rep_tok1 ]  + [ori_sent_tokens[i+1]] +[rep_tok2]
                    else:
                        
                        token_ids[i + 1] = [rep_tok1_id ]  + token_ids[i+1:i+1+del_len] + [rep_tok2_id]
                        ori_sent_tokens[i+1] =  [rep_tok1]  + ori_sent_tokens[i+1:i+1+del_len] + [rep_tok2]
                        
                        for j in range(i+2, i+1+del_len):
                            ori_sent_tokens[j] = []
                            token_ids[j] = []

                    i += del_len
            elif ins_cnt == 0:
                pass
        elif label == 'S-DEL|1':
            #非替换 直接删除 token_ids[i] == 99
            token_ids[i] = []
            ori_sent_tokens[i] = []
        i += 1
        
    token_ids_t = []
    token_t = []
    
    for i, t in enumerate(token_ids):
        if type(t) == list:
            token_ids_t.extend(t)
            token_t.extend(ori_sent_tokens[i])
        else:
            token_ids_t.append(t)
            token_t.append(ori_sent_tokens[i])
    
    return token_ids_t, token_t

def pred_step2_drop_proc(token_preds, token_or_idx='idx'):
    #剔除标记 [unused97] [unused98]
    if token_or_idx == 'idx':
        rep_tok1_id = 97 #'[unused97]'  #<REP>
        rep_tok2_id = 98 #'[unused98]'  #</REP>
    else:
        rep_tok1_id = '[unused97]' #'[unused97]'  #<REP>
        rep_tok2_id = '[unused98]' #'[unused98]'  #</REP>
    sz  = len(token_preds)
    i   = 0
    begin = False
    while i < sz:
        if token_preds[i] == rep_tok1_id :
            token_preds[i] = []
            begin = True
        elif  token_preds[i] == rep_tok2_id:
            token_preds[i] = []
            begin = False
        elif begin is True:
            token_preds[i] = []
        else:
            pass
        i += 1 
    
    token_ids_t = []
    for t in token_preds:
        if type(t) == list:
            token_ids_t.extend(t)
        else:
            token_ids_t.append(t)
    
    return token_ids_t



def pointing_tokens(pointing, tokens, token_or_idx='token'):
    #reorder tokens according to pointing
    CLS = '[CLS]'
    if token_or_idx == 'token':
        pass
    elif token_or_idx == 'idx':
        CLS = 101
    tokens_n = [CLS] * len(tokens)
    i = 0
    p = pointing[i]
    mark = [False] * len(tokens)
    while i < len(pointing):
        if p != 0 and mark[p] is False:
            mark[p] = True
            tokens_n[i] = tokens[p]
            p = pointing[p]
        else: #p == 0
            tokens_n[i] = ''  #delete
            if i+1 < len(pointing):
                p = pointing[i+1]
        i += 1
    return tokens_n


def get_sequence_pred(tokens, labels):
    
    txt = ''
    for t, l in zip(tokens, labels):
        if l != 'S-INS|0':
            txt = txt + ' '+t + '/' + l + ' '
        else:
            txt = txt + t
    return txt

def point_psd(text, ngram=4):
    #n = random.randint(1, ngram)
    text_n = ['C'] + text + ['S']
    idx_0 = [ i+1 for i, v in enumerate(text_n[1:-1])]
    
    random.shuffle(idx_0)
    
    idx_1 = [0] + idx_0 + [len(text_n)-1]
    text_r = ['C'] + [text_n[i] for i in idx_0] + ['S']
    
    
    idx_m = { v:i for i, v in enumerate(idx_1)}  #position reverse map
    idx_x = [0] * len(text_n)
    #print(idx_m)
    idx_x[0] = idx_m[1]
    pos0 = idx_m[1]
    for i in range(1, len(text_n)):
        idx_x[pos0] = idx_m[i]
        pos0 = idx_m[i]
    
    return text_r , idx_x 
    


if __name__ == "__main__":
    tdiff = diff_match_patch()
    ori = '我觉得你们会好好的完。'
    cor = '我觉得你们会好好的玩。'
    diffs = [(0, "C") ] +tdiff.diff_main(ori, cor) + [(0, "S")] + [(0, "")]
                # 判断是否为乱序TODO
    print(diffs)
    mask_tok = '[MASK]'
    rep_tok1 = '[unused97]'  #<HINT>
    rep_tok2 = '[unused98]'  #</HINT>
    del_tok  = '[unused99]'
    t = proc_diff(diffs, del_tok, mask_tok, rep_tok1, rep_tok2,  using_swap=True, mode='train')
    for _ in t:
        print(_)
    #print(pointing_tokens(t[3], t[0]))
    # x =  list('天气晴朗')
    # random.seed(1)
    # text_, idx_ = point_psd(x)
    # print(text_, pointing_tokens(idx_, text_))
    
    