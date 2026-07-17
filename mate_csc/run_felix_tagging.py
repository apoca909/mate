
import glob
import logging
import os
import time
import torch
from shutil import copyfile
from torch.utils.data import DataLoader
from callback.lr_scheduler import get_linear_schedule_with_warmup
from callback.progressbar import ProgressBar
from callback.adversarial import FGM

from tools.common import seed_everything
from tools.common import init_logger, logger

from torch.optim import AdamW
from transformers import WEIGHTS_NAME, BertConfig, get_linear_schedule_with_warmup, BertTokenizer
from models.felix import TaggingModel
from processors.utils_ner import  pred_step2_proc, pred_step2_drop_proc, pointing_tokens
from processors.ner_seq import CSCIterableDataset, collate_fn, fixed_tensor_to_text, transfor_english_symbol_to_chinese
from mate_agrparse import get_argparse
from seqeval.metrics import classification_report

from tensorboardX import SummaryWriter

MODEL_CLASSES = {
    'felix_tagging': (BertConfig, TaggingModel, BertTokenizer),
}

#conda install pytorch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 pytorch-cuda=12.4 -c pytorch -c nvidia
#pip install transformers==4.33.0  seqeval  tensorboardX  pillow==6.2.1

def train(args, train_dataset, model, tokenizer):
    """ Train the model """
    args.train_batch_size = args.per_gpu_train_batch_size * max(1, args.n_gpu)
    train_dataloader = DataLoader(train_dataset, batch_size=args.train_batch_size, collate_fn=collate_fn)
    #
    if args.max_steps > 0:
        t_total = args.max_steps
        args.num_train_epochs = args.max_steps // (len(train_dataloader) // args.gradient_accumulation_steps) + 1
    else:
        t_total = len(train_dataloader) // args.gradient_accumulation_steps * args.num_train_epochs

    summary_dir = os.path.join(args.output_dir, "summary")
    if not os.path.exists(summary_dir):
        os.makedirs(summary_dir)          
    writer = SummaryWriter(summary_dir)
    # Prepare optimizer and schedule (linear warmup and decay)
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
        "weight_decay": args.weight_decay,},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    args.warmup_steps = int(t_total * args.warmup_proportion)
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps,
                                                num_training_steps=t_total)
    #metabalence = MetaBalance(optimizer_grouped_parameters)
    
    # Check if saved optimizer or scheduler states exist
    if os.path.isfile(os.path.join(args.model_name_or_path, "optimizer.pt")) and os.path.isfile(
        os.path.join(args.model_name_or_path, "scheduler.pt")):
        # Load in optimizer and scheduler states
        optimizer.load_state_dict(torch.load(os.path.join(args.model_name_or_path, "optimizer.pt")))
        scheduler.load_state_dict(torch.load(os.path.join(args.model_name_or_path, "scheduler.pt")))
    if args.fp16:
        try:
            from apex import amp
        except ImportError:
            raise ImportError("Please install apex from https://www.github.com/nvidia/apex to use fp16 training.")
        model, optimizer = amp.initialize(model, optimizer, opt_level=args.fp16_opt_level)
    # multi-gpu training (should be after apex fp16 initialization)
    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)
    # Distributed training (should be after apex fp16 initialization)
    if args.local_rank != -1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank],
                                                          output_device=args.local_rank,
                                                          find_unused_parameters=True)
    # Train!
    logger.info("***** Running training *****")
    logger.info("  Num examples = %d", len(train_dataset))
    logger.info("  Num Epochs = %d", args.num_train_epochs)
    logger.info("  Instantaneous batch size per GPU = %d", args.per_gpu_train_batch_size)
    logger.info("  Total train batch size (w. parallel, distributed & accumulation) = %d",
        args.train_batch_size
        * args.gradient_accumulation_steps
        * (torch.distributed.get_world_size() if args.local_rank != -1 else 1),
    )
    logger.info("  Gradient Accumulation steps = %d", args.gradient_accumulation_steps)
    logger.info("  Total optimization steps = %d", t_total)
    global_step = 0
    steps_trained_in_current_epoch = 0
    # Check if continuing training from a checkpoint
    if os.path.exists(args.model_name_or_path) and "checkpoint" in args.model_name_or_path:
        # set global_step to gobal_step of last saved checkpoint from model path
        global_step = int(args.model_name_or_path.split("-")[-1].split("/")[0])
        epochs_trained = global_step // (len(train_dataloader) // args.gradient_accumulation_steps)
        steps_trained_in_current_epoch = global_step % (len(train_dataloader) // args.gradient_accumulation_steps)
        logger.info("  Continuing training from checkpoint, will skip to saved global_step")
        logger.info("  Continuing training from epoch %d", epochs_trained)
        logger.info("  Continuing training from global step %d", global_step)
        logger.info("  Will skip the first %d steps in the first epoch", steps_trained_in_current_epoch)

    tr_loss = 0.0
    
    model.zero_grad()
    seed_everything(args.seed)  # Added here for reproductibility (even between python 2 and 3)
    pbar = ProgressBar(n_total=len(train_dataloader), desc='Training', num_epochs=int(args.num_train_epochs))
    if args.save_steps==-1 and args.logging_steps==-1:
        args.logging_steps = len(train_dataloader)
        args.save_steps = len(train_dataloader)
        logger.info(f'reset args.logging_steps and args.save_steps -1 to {args.logging_steps} eg. one epoch steps')
    for epoch in range(int(args.num_train_epochs)):
        pbar.reset()
        pbar.epoch_start(current_epoch=epoch)
        for step, batch in enumerate(train_dataloader):
            # Skip past any already trained steps if resuming training
            if steps_trained_in_current_epoch > 0:
                steps_trained_in_current_epoch -= 1
                continue
            model.train()
            batch = tuple(t.to(args.device) for t in batch)
            inputs = {"input_ids": batch[0], "attention_mask": batch[1], "label_ids": batch[3], 'pointing': batch[5]}
            
            if args.model_type != "distilbert":
                # XLM and RoBERTa don"t use segment_ids
                inputs["token_type_ids"] = batch[2]
            outputs = model(**inputs)
            #loss, label_preds, token_tag_loss, token_tag_acc, token_pointing_act_idx, token_pointing_loss, token_pointing_acc
            loss = outputs[0]  # model outputs are always tuple in pytorch-transformers (see doc)
            loss1 = outputs[2]
            loss2 = outputs[5]
            if args.n_gpu > 1:
                loss = loss.mean()  # mean() to average on multi-gpu parallel training
            if args.gradient_accumulation_steps > 1:
                loss = loss / args.gradient_accumulation_steps
            if args.fp16:
                with amp.scale_loss(loss, optimizer) as scaled_loss:
                    scaled_loss.backward()
            else:
                loss.backward()
            if args.do_adv:
                fgm.attack()
                loss_adv = model(**inputs)[0]
                if args.n_gpu>1:
                    loss_adv = loss_adv.mean()
                loss_adv.backward()
                fgm.restore()
            pbar(step, {'loss': loss.item()})
            if (step + 1) % 500 == 0:
                writer.add_scalar('step/tr_loss', loss.item(), global_step)
                writer.add_scalar('step/tr_loss_tagging', loss1.item(), global_step)
                writer.add_scalar('step/tr_loss_mlm', loss2.item(), global_step)
            tr_loss += loss.item()
            if (step + 1) % args.gradient_accumulation_steps == 0:
                if args.fp16:
                    torch.nn.utils.clip_grad_norm_(amp.master_params(optimizer), args.max_grad_norm)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()  # Update learning rate schedule
                model.zero_grad()
                
                
                global_step += 1
                
                if args.local_rank in [-1, 0] and args.logging_steps > 0 and global_step % args.logging_steps == 0:
                    if args.local_rank == -1:
                        result = evaluate(args, model, tokenizer, prefix=f'epoch {epoch}  step {global_step}') # Only evaluate when single GPU otherwise metrics may not average well
                        writer.add_scalar('epoch/val_loss', result['loss'], epoch)
                        
        if args.local_rank in [-1, 0] and epoch % 10 == 9:
            # Save model checkpoint
            logger.info(f"model loss weight: {model._loss_weight} @{epoch}")
            output_dir = os.path.join(args.output_dir, f"epoch-{epoch}-ckpt")
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            # Take care of distributed/parallel training
            model_to_save = (model.module if hasattr(model, "module") else model)
            model_to_save.save_pretrained(output_dir)
            torch.save(args, os.path.join(output_dir, "training_args.bin"))
            tokenizer.save_vocabulary(output_dir)
            logger.info("Saving model checkpoint to %s", output_dir)
            # torch.save(optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
            torch.save(scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))
            logger.info("Saving optimizer and scheduler states to %s", output_dir)
        logger.info("\n")
        if 'cuda' in str(args.device):
            torch.cuda.empty_cache()
    return global_step, tr_loss / global_step

def evaluate(args, model, tokenizer, prefix=""):
    eval_output_dir = args.output_dir
    if not os.path.exists(eval_output_dir) and args.local_rank in [-1, 0]:
        os.makedirs(eval_output_dir)
    eval_dataset = CSCIterableDataset(os.path.join(args.data_dir, args.dev_file), mode='eval', tokenizer=tokenizer, args=args)
    args.eval_batch_size = args.per_gpu_eval_batch_size * max(1, args.n_gpu)
    
    eval_dataloader = DataLoader(eval_dataset, batch_size=args.eval_batch_size, collate_fn=collate_fn)
    
    # Eval!
    logger.info("***** Running evaluation %s *****", prefix)
    logger.info("  Num examples = %d", len(eval_dataset))
    logger.info("  Batch size = %d", args.eval_batch_size)
    eval_loss = 0.0
    nb_eval_steps = 0
    input_labels = []
    pred_labels  = []
    pbar = ProgressBar(n_total=len(eval_dataloader), desc="Evaluating")
    for step, batch in enumerate(eval_dataloader):
        model.eval()
        batch = tuple(t.to(args.device) for t in batch)
        with torch.no_grad():
            
            inputs = {"input_ids": batch[0], "attention_mask": batch[1], "label_ids": batch[3], 'pointing': batch[5]}
            if args.model_type != "distilbert":
                # XLM and RoBERTa don"t use segment_ids
                inputs["token_type_ids"] = batch[2]
            outputs = model(**inputs)
        
        tmp_eval_loss, label_preds, token_tag_loss, token_tag_acc, \
        token_pointing_act_idx, token_pointing_loss, token_pointing_acc = outputs
        if args.n_gpu > 1:
            tmp_eval_loss = tmp_eval_loss.mean()  # mean() to average on multi-gpu parallel evaluating
        eval_loss += tmp_eval_loss.item()
        nb_eval_steps += 1
        preds = label_preds.cpu().numpy().tolist()
        out_label_ids = inputs['label_ids'].cpu().numpy().tolist()
        input_lens = batch[6].cpu().numpy().tolist()
        for i, label in enumerate(out_label_ids):
            temp_1 = []
            temp_2 = []
            for j, m in enumerate(label):
                if j == 0:
                    continue
                elif j == input_lens[i]-1:
                    input_labels.append(temp_1)
                    pred_labels.append(temp_2)
                    #metric.update(pred_paths=[temp_2], label_paths=[temp_1])
                    break
                else:
                    temp_1.append(args.id2label[out_label_ids[i][j]])
                    temp_2.append(args.id2label[preds[i][j]])
        pbar(step)
    eval_loss = eval_loss / nb_eval_steps
    sl_report= classification_report(input_labels, pred_labels, digits=4, output_dict=True)
    sl_report['loss'] = eval_loss
    sl_report_s= classification_report(input_labels, pred_labels, digits=4, output_dict=False)
    
    logger.info(f'\n{sl_report_s}\n')
    
    return sl_report

def predict(args, model, tokenizer, prefix=""):
    pred_output_dir = args.output_dir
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
        model.eval()
        batch = tuple(t.to(args.device) for t in batch)
        with torch.no_grad():
            inputs = {"input_ids": batch[0], "attention_mask": batch[1], "label_ids": None, 'mlm_ids': None, 'pointing':None}
            if args.model_type != "distilbert":
                # XLM and RoBERTa don"t use segment_ids
                inputs["token_type_ids"] = batch[2]
            outputs = model(**inputs)
        tmp_eval_loss, label_act_idx, token_tag_loss, token_tag_acc, mlm_act_idx, token_mlm_loss, token_mlm_acc, \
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
            toks2_ids, toks2_ori = pred_step2_proc(batch[0].detach().cpu().numpy().tolist()[0], preds, tokens_ori)
        except Exception as e:
            print(f'\n\ndrop:{tokens_ori} {e}\n\n')
            continue
        
        toks1  = [ tokenizer._convert_id_to_token(x) for x in batch[0].detach().cpu().numpy().tolist()[0] ]
        
        with torch.no_grad():
            ids = torch.tensor([toks2_ids], dtype=torch.long).to(args.device)
            mask = torch.ones_like(ids, dtype=torch.long).to(args.device)
            inputs = {"input_ids": ids, "attention_mask": mask, "label_ids": None, 'mlm_ids': None, 'pointing':None}
            if args.model_type != "distilbert":
                # XLM and RoBERTa don"t use segment_ids
                inputs["token_type_ids"] = torch.zeros_like(ids, dtype=torch.long).to(args.device)
            outputs = model(**inputs)
            tmp_eval_loss, label_act_idx, token_tag_loss, token_tag_acc, mlm_act_idx, token_mlm_loss, token_mlm_acc, \
        token_pointing_act_idx, token_pointing_loss, token_pointing_acc = outputs
        
        mlm_act_idx = mlm_act_idx.detach().cpu().numpy().tolist()[0]

        for _, v in enumerate(toks2_ids):
            if v == 103:  #只把MASK TOKEN 置换
                toks2_ori[_] = tokenizer._convert_id_to_token(mlm_act_idx[_])
        
        
        use_pointing = True  #only work in pred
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
    args.task = 'tagging'
    args.note = "det_output = seq_output"
    if args.do_train:
        args.output_dir = args.output_dir + f'{args.task}_{time_}'
    
    args.b1 = 1.0
    if not os.path.exists(args.output_dir):
        os.mkdir(args.output_dir)
    
    init_logger(log_file=os.path.join(args.output_dir, f'{args.model_type}-{args.task_name}-{time_}.log'))
    logger.info(args.note)
    
    # Setup distant debugging if needed
    if args.server_ip and args.server_port:
        # Distant debugging - see https://code.visualstudio.com/docs/python/debugging#_attach-to-a-local-script
        import ptvsd
        print("Waiting for debugger attach")
        ptvsd.enable_attach(address=(args.server_ip, args.server_port), redirect_output=True)
        ptvsd.wait_for_attach()
    # Setup CUDA, GPU & distributed training
    if args.local_rank == -1 or args.no_cuda:
        device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
        args.n_gpu = torch.cuda.device_count()
    else:  # Initializes the distributed backend which will take care of sychronizing nodes/GPUs
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        torch.distributed.init_process_group(backend="nccl")
        args.n_gpu = 1
    args.device = device
    logger.warning(
            f" Process rank: {args.local_rank}, device: {device}, " \
            f" n_gpu: {args.n_gpu}, distributed training: {args.local_rank != -1}, " \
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
    args.model_type = 'felix_tagging'
    config_class, model_class, tokenizer_class = MODEL_CLASSES[args.model_type]
    config = config_class.from_pretrained(args.model_name_or_path, num_labels=num_labels)
    config.loss_type = args.loss_type
    tokenizer = tokenizer_class.from_pretrained(args.model_name_or_path)
    
    #model._loss_weight[1] = args.b3  # 设置 pointing weight
    #model.save_pretrained('./prev_trained_model/mate_1300k', safe_serialization=False)
    if args.local_rank == 0:
        torch.distributed.barrier()  # Make sure only the first process in distributed training will download model & vocab

    
    logger.info(f"Training/evaluation parameters {args} ")
    
    # Training
    if args.do_train:
        model = model_class.from_pretrained(args.model_name_or_path, config=config, ignore_mismatched_sizes=True)
        model.to(args.device)
        logger.info(f"model loss weight: {model._loss_weight}")
        logger.info(f"model info {model.m_note}")
        train_dataset = CSCIterableDataset(os.path.join(args.data_dir, args.train_file), mode='train', tokenizer=tokenizer, args=args)
        
        global_step, tr_loss = train(args, train_dataset, model, tokenizer)
        logger.info(" global_step = %s, average loss = %s", global_step, tr_loss)
    # Saving best-practices: if you use defaults names for the model, you can reload it using from_pretrained()
    
        logger.info("Saving model checkpoint to %s", args.output_dir)
        # Save a trained model, configuration and tokenizer using `save_pretrained()`.
        # They can then be reloaded using `from_pretrained()`
        model_to_save = (
            model.module if hasattr(model, "module") else model
        )  # Take care of distributed/parallel training
        try:
            model_to_save.save_pretrained(args.output_dir)
        except RuntimeError:
            torch.save(model_to_save.state_dict(), os.path.join(args.output_dir, "pytorch_model.bin"))
        copyfile(os.path.join(args.model_name_or_path, 'vocab.txt'), os.path.join(args.output_dir, 'vocab.txt'))
        #tokenizer.save_vocabulary(args.output_dir)
        # Good practice: save your training arguments together with the trained model
        torch.save(args, os.path.join(args.output_dir, "training_args.bin"))
    # Evaluation
    if args.do_eval and args.local_rank in [-1, 0]:
        tokenizer = tokenizer_class.from_pretrained(args.output_dir, do_lower_case=args.do_lower_case)
        model = model_class.from_pretrained(args.output_dir)
        model.to(args.device)
        logger.info(f"Evaluate the following checkpoints: {args.output_dir}")
        evaluate(args, model, tokenizer, prefix=args.output_dir)
    
    if args.do_predict and args.local_rank in [-1, 0]:
        tokenizer = tokenizer_class.from_pretrained(args.output_dir, do_lower_case=args.do_lower_case)
        use_safetensors = False
        if os.path.exists(os.path.join(args.output_dir, 'model.safetensors')):
            use_safetensors = True
        model = model_class.from_pretrained(args.output_dir, config=config, use_safetensors=use_safetensors)
        #model.token_cls.randomize_output_weights()
        #model.token_mlm.randomize_output_weights()
        model.to(args.device)
        predict(args, model, tokenizer,prefix=args.output_dir)

if __name__ == "__main__":
    main()
