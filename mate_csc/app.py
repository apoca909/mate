import gradio
from models.modeling_mate import MateModel
from transformers import BertConfig, BertTokenizer
from argparse import get_argparse
import torch
from processors.utils_ner import pred_step2_proc, pred_step2_drop_proc, pointing_tokens, get_sequence_pred

#pip install gradio

def init_model():
    
    args = get_argparse().parse_args()
    args.model_name_or_path = 'pathtomate'
    
    label_ids = { "S-PAD": 0, "S-DEL|1": 1, "S-INS|0": 2, "S-INS|1": 3, "S-INS|2": 4, "S-INS|3": 5, "S-INS|4": 6, "S-INS|5": 7, "S-INS|6": 8 }
    ids_label = { v:k for k,v in label_ids.items()}
    
    config = BertConfig.from_pretrained(args.model_name_or_path, num_labels=len(label_ids))
    model = MateModel.from_pretrained(args.model_name_or_path, config=config)
    
    tokenizer = BertTokenizer.from_pretrained(args.model_name_or_path, do_lower_case=args.do_lower_case)
    
    return model, tokenizer, ids_label

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model, tokenizer, ids_label = init_model()
model.to(device)

def csc(txt):
    tokens = ['[CLS]'] +  list(txt.lower()) + ['[SEP]']
    ids = [ tokenizer._convert_token_to_id(t) for t in tokens]
    
    model.eval()
    ids_t = torch.tensor([ids], dtype=torch.long).to(device)
    mask_t  = torch.ones_like(ids_t, dtype=torch.long).to(device)
    token_type_ids = torch.zeros_like(ids_t, dtype=torch.long).to(device)
    with torch.no_grad():
        inputs = {"input_ids": ids_t, "attention_mask": mask_t, "token_type_ids":token_type_ids, "label_ids": None, 'mlm_ids': None, 'pointing':None}
        
        outputs = model(**inputs)
    tmp_eval_loss, label_act_idx, token_tag_loss, token_tag_acc, mlm_act_idx, token_mlm_loss, token_mlm_acc, \
    token_pointing_act_idx, token_pointing_loss, token_pointing_acc = outputs
    
    
    preds = [ids_label[_] for _ in label_act_idx.detach().cpu().numpy().tolist()[0]]
    
    
    # remove tag del tag tokens
    toks2_ids, toks2 = pred_step2_proc(ids_t.detach().cpu().numpy().tolist()[0], preds, tokens)
    toks1  = [ tokenizer._convert_id_to_token(x) for x in ids_t.detach().cpu().numpy().tolist()[0] ]

    toks2_bak = [ _ for _ in toks2]
    with torch.no_grad():
        ids = torch.tensor([toks2_ids], dtype=torch.long).to(device)
        mask = torch.ones_like(ids, dtype=torch.long).to(device)
        inputs = {"input_ids": ids, "attention_mask": mask, "label_ids": None, 'mlm_ids': None, 'pointing':None}
        inputs["token_type_ids"] = torch.zeros_like(ids, dtype=torch.long).to(device)
        outputs = model(**inputs)
        tmp_eval_loss, label_act_idx, token_tag_loss, token_tag_acc, mlm_act_idx, token_mlm_loss, token_mlm_acc, \
    token_pointing_act_idx, token_pointing_loss, token_pointing_acc = outputs
    
    mlm_act_idx = mlm_act_idx.detach().cpu().numpy().tolist()[0] 
    for _, v in enumerate(toks2_ids):
            if v == 103:  #只把MASK TOKEN 位置置换
                toks2[_] = tokenizer._convert_id_to_token(mlm_act_idx[_])

   
    use_pointing = False  #only work in pred
    if use_pointing :
        mlm_act_tok = pointing_tokens(token_pointing_act_idx.detach().cpu().numpy().tolist()[0], toks2, token_or_idx='token')
        #去除 hint tag and del 
        mlm_act_tok = pred_step2_drop_proc(mlm_act_tok, token_or_idx='token')
        toks3  = mlm_act_tok[:-2]
    else:
        #去除 hint tag and del 
        mlm_act_tok = pred_step2_drop_proc(toks2, token_or_idx='token')
        toks3  = mlm_act_tok[1:-1]
        
    for _, t in enumerate(toks3):
        if toks3[_] in ['[SEP]']:
            toks3[_] = ''
    
    pp = token_pointing_act_idx.detach().cpu().numpy().tolist()[0]
    txt1 = get_sequence_pred(toks1[1:-1], preds[1:-1])
    txt2 = ''.join(toks2_bak) 
    txt3 = ''.join(''.join(toks3))
    return txt1 , txt2 ,  txt3

def run():
    # input
    inputs = [
        gradio.Textbox(lines=5, label='Input Text'),
    ]

    output = [gradio.Textbox(label="Detection Output"), gradio.Textbox(label="Correction Input"), gradio.Textbox(label="Correction Output")]

    interface = gradio.Interface(
        fn=csc,
        inputs=inputs,
        outputs=output,
        title="Chinese Spell Detection and Correction Based on MATE",
        description="",
        article="",
        theme='huggingface',
    )
    interface.launch(share=True)


if __name__ == '__main__':
    run()