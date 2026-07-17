
import glob
import logging
import os
from shutil import copyfile
import time
import torch
from torch.utils.data import DataLoader
from callback.lr_scheduler import get_linear_schedule_with_warmup
from callback.progressbar import ProgressBar

from tools.common import seed_everything
from tools.common import init_logger, logger

from torch.optim import AdamW
from transformers import WEIGHTS_NAME, BertConfig, get_linear_schedule_with_warmup, BertTokenizer
from models.felix import InsertionModel

from processors.utils_ner import  pred_step2_proc, pred_step2_drop_proc, pointing_tokens
from processors.ner_seq import CSCIterableDataset, collate_fn, fixed_tensor_to_text, transfor_english_symbol_to_chinese
from mate_agrparse import get_argparse

from tensorboardX import SummaryWriter

MODEL_CLASSES = {
    'felix_insertion': (BertConfig, InsertionModel, BertTokenizer),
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
            inputs = {"input_ids": batch[0], "attention_mask": batch[1],  'mlm_ids': batch[4]}
            
            if args.model_type != "distilbert":
                # XLM and RoBERTa don"t use segment_ids
                inputs["token_type_ids"] = batch[2]
            outputs = model(**inputs)
            #token_mlm_loss, mlm_act_idx, token_mlm_acc
            loss = outputs[0]  # model outputs are always tuple in pytorch-transformers (see doc)
           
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
            #logger.info(f"model loss weight: {model._loss_weight} @{epoch}")
            output_dir = os.path.join(args.output_dir, f"epoch-{epoch}-ckpt")
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            # Take care of distributed/parallel training
            model_to_save = (model.module if hasattr(model, "module") else model)
            model_to_save.save_pretrained(output_dir)
            torch.save(args, os.path.join(output_dir, "training_args.bin"))
            #tokenizer.save_vocabulary(output_dir)
            copyfile(os.path.join(args.model_name_or_path, 'vocab.txt'), os.path.join(output_dir, 'vocab.txt'))
            logger.info(f"Saving model checkpoint to {output_dir} @{epoch}", )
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
    mlm_cnt = [0, 0]
    for step, batch in enumerate(eval_dataloader):
        model.eval()
        batch = tuple(t.to(args.device) for t in batch)
        with torch.no_grad():
            
            inputs = {"input_ids": batch[0], "attention_mask": batch[1],  'mlm_ids': batch[4]}
            if args.model_type != "distilbert":
                # XLM and RoBERTa don"t use segment_ids
                inputs["token_type_ids"] = batch[2]
            outputs = model(**inputs)
        
        tmp_eval_loss, mlm_act_idx, token_mlm_acc = outputs
        if args.n_gpu > 1:
            tmp_eval_loss = tmp_eval_loss.mean()  # mean() to average on multi-gpu parallel evaluating
        eval_loss += tmp_eval_loss.item()
        nb_eval_steps += 1
        mlm_preds = mlm_act_idx.cpu().numpy().tolist()
        input_ids = inputs['input_ids'].cpu().numpy().tolist()
        mlm_ids = inputs['mlm_ids'].cpu().numpy().tolist()
        
        for i, line_ids_line in enumerate(input_ids):
            for j, m in enumerate(line_ids_line):
                if m == 103: #MASK TOKEN
                    if mlm_ids[i][j] == mlm_preds[i][j]:
                        mlm_cnt[0] += 1
                    mlm_cnt[1] += 1
        pbar(step)

    eval_loss = eval_loss / nb_eval_steps
    
    sl_report = {'loss': eval_loss, 'mlm_acc': mlm_cnt[0]/(mlm_cnt[1]+1e-9)}
    logger.info(f'\n{sl_report}\n')
    
    return sl_report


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
    args.task = 'insertion'
    #args.use_hint_mlm = 1
    #args.use_hint_mlm = 0
    if args.do_train:
        args.output_dir = args.output_dir + f'{args.task}_{time_}'
    
    args.b1 = -1.0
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
    args.model_type = 'felix_insertion'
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
        train_dataset = CSCIterableDataset(os.path.join(args.data_dir, args.train_file), mode='train', tokenizer=tokenizer, args=args)
        
        global_step, tr_loss = train(args, train_dataset, model, tokenizer)
        logger.info(" global_step = %s, average loss = %s", global_step, tr_loss)
    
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
    

if __name__ == "__main__":
    main()
