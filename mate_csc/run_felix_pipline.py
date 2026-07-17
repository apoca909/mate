
import glob
import logging
import os
import time
import torch
from torch.utils.data import DataLoader
from callback.lr_scheduler import get_linear_schedule_with_warmup
from callback.progressbar import ProgressBar
from callback.adversarial import FGM

from tools.common import seed_everything
from tools.common import init_logger, logger

from transformers import WEIGHTS_NAME, BertConfig, get_linear_schedule_with_warmup, BertTokenizer
from models.felix import InsertionModel, TaggingModel

from processors.utils_ner import  pred_step2_proc, pred_step2_drop_proc, pointing_tokens
from processors.ner_seq import CSCIterableDataset, collate_fn, fixed_tensor_to_text, transfor_english_symbol_to_chinese
from mate_agrparse import get_argparse
from seqeval.metrics import classification_report

from tensorboardX import SummaryWriter

MODEL_CLASSES = {
    'felix_insertion': (BertConfig, InsertionModel, BertTokenizer),
    'felix_tagging': (BertConfig, TaggingModel, BertTokenizer),
}

#conda install pytorch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 pytorch-cuda=12.4 -c pytorch -c nvidia
#pip install transformers==4.33.0  seqeval  tensorboardX  pillow==6.2.1

def predict(args, model_tagging, model_insertion, tokenizer, prefix=""):
    pred_output_dir = args.output_insertion
    if not os.path.exists(pred_output_dir) and args.local_rank in [-1, 0]:
        os.makedirs(pred_output_dir)
    
    test_dataset =  CSCIterableDataset(os.path.join(args.data_dir, args.test_file), mode='test', tokenizer=tokenizer, args=args)
    # Note that DistributedSampler samples randomly
    #test_sampler = SequentialSampler(test_dataset) if args.local_rank == -1 else DistributedSampler(test_dataset)
    test_dataloader = DataLoader(test_dataset,  batch_size=1, collate_fn=collate_fn)
    # Eval!
    logger.info("***** Running prediction %s *****", prefix)
    logger.info("  Num examples = %d", len(test_dataset))
    logger.info("  Batch size = %d", 1)

    results = []
    output_submit_file = os.path.join(pred_output_dir, prefix, f"{args.test_file[0:-4]}_prediction.txt")
    output_sl_file = os.path.join(pred_output_dir, prefix, f"{args.test_file[0:-4]}_sl.txt")
    output_ana_file = os.path.join(pred_output_dir, prefix, f"{args.test_file[0:-4]}_ana.txt")
    pbar = ProgressBar(n_total=len(test_dataloader), desc="Predicting")

    output_sl_file_fw = open(output_sl_file, 'w', encoding='utf-8')
    CorrectCnt = [0, 0, 0, 0, 0]
    analysis_chs = {}
    #default bs 1
    for step, batch in enumerate(test_dataloader):
        model_tagging.eval()
        model_insertion.eval()
        batch = tuple(t.to(args.device) for t in batch)
        with torch.no_grad():
            inputs = {"input_ids": batch[0], "attention_mask": batch[1], "label_ids": None, 'pointing':None}
            if args.model_type != "distilbert":
                # XLM and RoBERTa don"t use segment_ids
                inputs["token_type_ids"] = (batch[2] if args.model_type in ["bert", "xlnet"] else None)
            outputs = model_tagging(**inputs)
        tmp_eval_loss, label_act_idx, token_tag_loss, token_tag_acc, \
        token_pointing_act_idx, token_pointing_loss, token_pointing_acc = outputs
        
        golds =  [args.id2label[_] for _ in batch[3].detach().cpu().numpy().tolist()[0]]
        preds = [args.id2label[_] for _ in label_act_idx.detach().cpu().numpy().tolist()[0]]
       
        # remove tag del tag tokens
        
        tokens_ori = fixed_tensor_to_text(batch[7].detach().cpu()[0]).split()
        
        # print the pred label to file
        sent_with_label = []
        for _, v in enumerate(tokens_ori):
            g_tag = golds[_]
            p_tag = preds[_]
            if g_tag == p_tag :
                sent_with_label.append(v)
            else:
                sent_with_label.append(f" {v}/{p_tag}/{g_tag} ")
        print(''.join(sent_with_label), file=output_sl_file_fw)

        try:
            toks2_ids, toks2_ori = pred_step2_proc(batch[0].detach().cpu().numpy().tolist()[0], preds, tokens_ori, args.use_hint_mlm)
        except Exception as e:
            print(f'\n\ndrop:{tokens_ori} {e}\n\n')
            continue
        
        toks1  = [ tokenizer._convert_id_to_token(x) for x in batch[0].detach().cpu().numpy().tolist()[0] ]
        
        with torch.no_grad():
            ids = torch.tensor([toks2_ids], dtype=torch.long).to(args.device)
            mask = torch.ones_like(ids, dtype=torch.long).to(args.device)
            inputs = {"input_ids": ids, "attention_mask": mask, }
            if args.model_type != "distilbert":
                # XLM and RoBERTa don"t use segment_ids
                inputs["token_type_ids"] = (torch.zeros_like(ids, dtype=torch.long).to(args.device) if args.model_type in ["bert", "xlnet"] else None)
            outputs = model_insertion(**inputs)
            tmp_eval_loss, mlm_act_idx,  token_mlm_acc = outputs
        
        mlm_act_idx = mlm_act_idx.detach().cpu().numpy().tolist()[0]

        for _, v in enumerate(toks2_ids):
            if v == 103:  #只把MASK TOKEN 置换
                toks2_ori[_] = tokenizer._convert_id_to_token(mlm_act_idx[_])
        
        use_pointing = False  #only work in pred
        if use_pointing :
            mlm_act_tok = pointing_tokens(token_pointing_act_idx.detach().cpu().numpy().tolist()[0], toks2_ori, token_or_idx='token')
            #去除 hint tag and del 
            mlm_act_tok = pred_step2_drop_proc(mlm_act_tok, token_or_idx='token')
            toks2_rs  = mlm_act_tok[:-2]
        else:
            #去除 hint tag and del 
            mlm_act_tok = pred_step2_drop_proc(toks2_ori, token_or_idx='token')
            toks2_rs  = mlm_act_tok[1:-1]
        
        for _, t in enumerate(toks2_rs):
            if toks2_rs[_] in ['[SEP]']:
                toks2_rs[_] = ''
        
        toks_golden  =  fixed_tensor_to_text(batch[8].detach().cpu()[0]).split()
        ##  mlm 评测
        #rs = get_sequence_gold_pred_tag(toks,  gtags, ptags, step)
        txt1 = ''.join(tokens_ori[1:-1])
        txt2 = ''.join(toks2_rs)
        txt3 = ''.join(toks_golden)
        
        tag = 1 if txt2==txt3 else 0
        line_ = transfor_english_symbol_to_chinese(f'{tag}{txt1}\t{txt2}\t{txt3}')
        results.append(line_)

        CorrectCnt[0] += 1
        if txt1 == txt3:
            # 不需要纠错的case
            CorrectCnt[1] += 1
            if txt2 == txt2:
                CorrectCnt[2] += 1  #不需要纠错且未纠错
        else:
            CorrectCnt[3] += 1
            #print('\t',txt2+'\t\t'+txt3)
            if txt2 == txt3:
                CorrectCnt[4] += 1  #需要纠错且纠错正确
        pbar(step)

        ana = analysis(txt2, txt3)
        for k, v in ana.items():
            if k not in analysis_chs.keys():
                vv = []
            else:
                vv = analysis_chs.get(k)
            vv.extend(v)
            analysis_chs[k] = vv
    
    output_sl_file_fw.flush()
    output_sl_file_fw.close()
    logger.info(f"不需要纠错且未纠错的sacc: {CorrectCnt[2]}/{CorrectCnt[1]}= {CorrectCnt[2]/(CorrectCnt[1]+1e-9)}")
    logger.info(f"需要纠错且纠正的sacc: {CorrectCnt[4]}/{CorrectCnt[3]}= {CorrectCnt[4]/(CorrectCnt[3]+1e-9)}")
    logger.info("\n")
    with open(output_submit_file, "w", encoding='utf-8') as fw:
        for record in results:
            print(record, file=fw)
    
    with open(output_ana_file, 'w', encoding='utf-8') as fw:
        for k,v in analysis_chs.items():
            v = list(set(v))
            sv = ' '.join(v)
            print(f'{k} {sv}', file=fw)

def analysis(txt2, txt3):
    replace_op = {}
    if txt2 != txt3 and len(txt2) == len(txt3):
        for _, ch in enumerate(txt2):
            if ch != txt3[_]:
                k = ch
                if k in replace_op.keys():
                    v = replace_op[k]
                    v.append(txt3[_])
                    replace_op[k] = v
                else:
                    replace_op[k] = [txt3[_]]
    return replace_op


def main():
    args = get_argparse().parse_args()
    if not os.path.exists(args.output_dir):
        os.mkdir(args.output_dir)
    time_ = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    
    args.task = 'csc pipeline'
    args.do_predict = True
    args.b1 = 1.0
    
    
    init_logger(log_file=os.path.join(os.path.join(args.output_dir, args.output_insertion), f'{args.model_type}-{args.task_name}-{time_}.log'))
    logger.info(args.note)
    
    
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.warning(
            f" Process rank: {args.local_rank}, device: {args.device}, " \
            f"  distributed training: {args.local_rank != -1}, " \
            f" 16-bits training: {args.fp16} ")
    # Set seed
    seed_everything(args.seed)
    # Prepare NER task
    args.task_name = args.task_name.lower()
    
    label_ids = CSCIterableDataset.get_labels(os.path.join(args.data_dir, args.label_file))
    args.id2label = {id:label for  label, id in label_ids.items()}
    args.label2id = {label: id for  label, id in label_ids.items()}
    num_labels = len(label_ids)

    # Load pretrained model and tokenizer
    if args.local_rank not in [-1, 0]:
        torch.distributed.barrier()  # Make sure only the first process in distributed training will download model & vocab
    #args.output_tagging   = 'tagging_20260504-205658'
    #args.output_insertion = 'insertion_20260505-081435'
    args.output_insertion= os.path.join(os.path.join(args.output_dir, args.output_insertion))
    args.output_tagging = os.path.join(os.path.join(args.output_dir, args.output_tagging))
    tagging_config_class, tagging_model_class, tokenizer_class = MODEL_CLASSES['felix_tagging']
    tagging_config = tagging_config_class.from_pretrained(args.output_tagging, num_labels=num_labels)
    
    insertion_config_class, insertion_model_class, tokenizer_class = MODEL_CLASSES['felix_insertion']
    insertion_config = insertion_config_class.from_pretrained(args.output_insertion)

    if args.local_rank == 0:
        torch.distributed.barrier()  # Make sure only the first process in distributed training will download model & vocab

    logger.info(f"Training/evaluation parameters {args} ")
    
    # Training
    
    if args.do_predict and args.local_rank in [-1, 0]:
        tokenizer = tokenizer_class.from_pretrained(args.output_tagging, do_lower_case=args.do_lower_case)
        
        use_safetensors = False
        if os.path.exists(os.path.join(args.output_tagging, 'model.safetensors')):
            use_safetensors = True
            tagging_model = tagging_model_class.from_pretrained(args.output_tagging, config=tagging_config, use_safetensors=use_safetensors)
            tagging_model.to(args.device)
        elif os.path.exists(os.path.join(args.output_tagging, 'pytorch_model.bin')):
            use_safetensors = False
            tagging_model = tagging_model_class.from_pretrained(args.output_tagging, config=tagging_config, use_safetensors=use_safetensors)
            tagging_model.to(args.device)
        else:
            raise
        
        if os.path.exists(os.path.join(args.output_insertion, 'model.safetensors')):
            use_safetensors = True
            insertion_model = insertion_model_class.from_pretrained(args.output_insertion, config=insertion_config, use_safetensors=use_safetensors)
            insertion_model.to(args.device)
        elif os.path.exists(os.path.join(args.output_insertion, 'pytorch_model.bin')):
            use_safetensors = False
            insertion_model = insertion_model_class.from_pretrained(args.output_insertion, config=insertion_config, use_safetensors=use_safetensors)
            insertion_model.to(args.device)
        else:
            raise

        predict(args, tagging_model, insertion_model, tokenizer,prefix='')

if __name__ == "__main__":
    main()
