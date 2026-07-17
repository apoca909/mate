import os
import random
import sys
import time

import numpy as np
import torch


import logging
from logging import handlers


from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from tqdm import tqdm, trange
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW

from felix.mate_data_loader import MateIterableDataset, collate_fn
from models.modeling_mate import MateModel
from transformers import BertConfig
from datetime import datetime
from felix.felix_flags import config_opts

import json


MODEL_CLASSES = {
    'mate': (BertConfig, MateModel)
}

today = datetime.now().strftime(f'%Y%m%d_%H%M%S')
logger = logging.getLogger('__log__')


def get_labels(fpath):
    """See base class."""
    label_file_path = os.path.join(fpath)
    label_ids = {}
    with open(label_file_path, 'r', encoding='utf-8') as f:
        if label_file_path.endswith(".json"):
            label_ids = json.load(f)
        else:
            raise ValueError(f"invalid label map format: {label_file_path}")
    return label_ids


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)

def save_checkpoint(args, model, output_dir):
    logger.info("Before Saving model checkpoint to %s", output_dir)
    model_to_save = model.module if hasattr(model, 'module') else model  # Take care of distributed/parallel training
    model_to_save.save_pretrained(output_dir)
    torch.save(args, os.path.join(output_dir, 'training_args.bin'))
    args_writer = open(os.path.join(output_dir, 'training_args.txt'), 'w', encoding='utf-8')
    print(f'{args}', file=args_writer)

    logger.info("Saving model checkpoint to %s", output_dir)





def train(args, model, taskdir):
    if args.local_rank in [-1, 0]:
        tb_writer = SummaryWriter(args.output_dir)

    message = f'*****running training*****\n' \
              f'ngpu = {args.n_gpu}\n  local rank = {args.local_rank} save_steps= {args.save_steps}\n' \
              f'init = {args.model_name_or_path}\n' \
              f'num epoch {args.num_train_epochs}\n' \
              f'batch size per gpu {args.per_gpu_train_batch_size}\n' \
              f'gradient accumulation steps {args.gradient_accumulation_steps}\n' \
              f'lr {args.learning_rate}\n' \
              f'train_file {args.train_file}\n' \
              f'Note {args.note}\n'

    train_dataset = MateIterableDataset(datadir=args.train_file, args=args)
    args.train_batch_size = args.per_gpu_train_batch_size * max(1, args.n_gpu)
    train_dataloader = DataLoader(train_dataset,  batch_size=args.train_batch_size, collate_fn=collate_fn, num_workers=args.worker,  drop_last=True)

    t_total = len(train_dataset) // args.gradient_accumulation_steps * args.num_train_epochs // args.train_batch_size

    total_bs = args.train_batch_size * args.gradient_accumulation_steps * (
        torch.distributed.get_world_size() if args.local_rank != -1 else 1)
    message += f'num examples {len(train_dataset)}\n' \
              f'total train batch size(w. parallel, distributed & accumulation) {total_bs}\n' \
              f'total optimization steps {t_total}\n'
    logger.info(message)

    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         'weight_decay': args.weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    # optimizer = torch.optim.Adam(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon, amsgrad=True)
    # scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=1, epsilon=1e-4, cooldown=0, min_lr=0, eps=1e-8)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps,
                                                num_training_steps=t_total)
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

    global_step = 0
    tr_loss, logging_loss = 0.0, 0.0
    best_fuse_f1 = 0
    best_ep = 0
    model.zero_grad()
    train_iter = trange(args.num_train_epochs, desc='Epoch', disable=args.local_rank not in [-1, 0])
    for epoch_idx in train_iter:
        epoch_iterator = tqdm(train_dataloader, desc="Iteration", disable=args.local_rank not in [-1, 0])
        for step, batch in enumerate(epoch_iterator):
            model.train()
            batch = tuple(t.to(args.device) for t in batch)
            inputs = {  'input_ids': batch[0],
                        'attention_mask': batch[1],
                        'token_type_ids': batch[2],
                        'mlm_ids':batch[3],
                        'label_ids': batch[4],
                        'pointing': batch[5],
                      }
            
            outputs = model(**inputs)
            
            #loss, label_preds, token_tag_loss, token_tag_acc, mlm_act_idx, token_mlm_loss, token_mlm_acc, \
            # token_pointing_act_idx, token_pointing_loss, token_pointing_acc
            if len(outputs) == 10:
                loss = outputs[0]
                mlm_loss = outputs[5]
                mlm_acc = outputs[6]
                edit_tag_loss = outputs[2]
                edit_tag_acc = outputs[3]
                edit_point_loss = outputs[8]
                edit_point_acc = outputs[9]

                if args.n_gpu > 1:
                    loss = loss.mean()
                    edit_tag_loss = edit_tag_loss.mean()
                    edit_tag_acc = edit_tag_acc.mean()
                    edit_point_loss = edit_point_loss.mean()
                    edit_point_acc = edit_point_acc.mean()
                    mlm_loss = mlm_loss.mean()
                    mlm_acc = mlm_acc.mean()

                log_str = f'loss {loss:.5}, tag_loss {edit_tag_loss:.5}, tag_acc {edit_tag_acc:.5}, ' \
                          f'point_loss {edit_point_loss:.5}, point_acc {edit_point_acc:.5}, ' \
                          f'mlm_loss {mlm_loss:.5}, mlm_acc {mlm_acc:.5}'

            elif len(outputs) == 3:
                # n_gpu == 1
                loss = outputs[0]
                logits = outputs[1]
                acc = outputs[2]
                log_str = f'loss {loss:.5},  acc {acc:.5}, '

            if args.n_gpu > 1:
                loss = loss.mean()  # mean() to average on multi-gpu parallel training
                # loss = torch.abs((loss - b)) + b
            else:
                pass

            if args.gradient_accumulation_steps > 1:
                loss = loss / args.gradient_accumulation_steps

            if args.fp16:
                with amp.scale_loss(loss, optimizer) as scaled_loss:
                    scaled_loss.backward()
                torch.nn.utils.clip_grad_norm_(amp.master_params(optimizer), args.max_grad_norm)
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

            tr_loss += loss.item()
            if (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                scheduler.step()  # Update learning rate schedule
                model.zero_grad()
                global_step += 1

                if args.local_rank in [-1, 0] and args.logging_steps > 0 and global_step % args.logging_steps == 0:
                    # Log metrics
                    tb_writer.add_scalar('lr', scheduler.get_lr()[0], global_step)
                    tb_writer.add_scalar('loss', (tr_loss - logging_loss) / args.logging_steps, global_step)
                    logging_loss = tr_loss
                    logger.info(f'{log_str} lr {scheduler.get_lr()[0]:.5}')
                    torch.cuda.empty_cache()

                #logger.info(f'save checkpoint at {global_step} every {args.save_steps}')
                if args.local_rank in [-1, 0] and args.save_steps > 0 and global_step % args.save_steps == 0:
                    # Save model checkpoint every save steps
                    output_dir = os.path.join(taskdir, f'ckpt-epoch-{epoch_idx}-steps-{global_step}')
                    if not os.path.exists(output_dir):
                        os.makedirs(output_dir)
                    logger.info(f'save checkpoint to {output_dir}')
                    save_checkpoint(args, model, output_dir)

                if args.max_steps > 0 and global_step > args.max_steps:
                    epoch_iterator.close()
                    break
        if args.local_rank in [-1, 0]:
            output_dir = os.path.join(taskdir, f'ckpt-epoch-{epoch_idx}-end')
            if args.evaluate_during_training:  # Only evaluate when single GPU otherwise metrics may not average well
                fuse_f1 = 0
                tb_writer.add_scalar('eval_f1', fuse_f1, global_step)
                if fuse_f1 > best_fuse_f1:
                    logger.info(f'f1 update epoch {epoch_idx} fuse_f1: {best_fuse_f1} -> {fuse_f1}')
                    best_fuse_f1 = fuse_f1
                    best_ep = epoch_idx
                    save_checkpoint(args, model, output_dir)
                else:
                    logger.info(f'f1 not updated {epoch_idx} fuse_f1: {fuse_f1}; best: {best_fuse_f1} epoch: {best_ep}')
            else:
                save_checkpoint(args, model, output_dir)

        if args.max_steps > 0 and global_step > args.max_steps:
            train_iter.close()
            break

    if args.local_rank in [-1, 0]:
        tb_writer.close()

    return global_step, tr_loss / global_step


def model_predict(model, inputs):
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs


def main():
    args = config_opts()
    taskdir = os.path.join(args.output_dir, args.model_type + '_' + today)
    if not os.path.exists(taskdir):
        os.makedirs(taskdir)
    format_str = logging.Formatter('%(asctime)s - %(levelname)s - %(name)s: %(message)s')
    logger.setLevel(logging.INFO)
    sh = logging.StreamHandler()
    th = handlers.TimedRotatingFileHandler(filename=os.path.join(taskdir, '_log_.log'),
                                           when='D',
                                           backupCount=0,
                                           encoding='utf-8')
    sh.setFormatter(format_str)
    th.setFormatter(format_str)
    logger.addHandler(sh)
    logger.addHandler(th)
    logger.info(f'taskdir {taskdir}')
    
    if args.local_rank == -1 or args.no_cuda:
        device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
        args.n_gpu = torch.cuda.device_count()
    else:  # Initializes the distributed backend which will take care of sychronizing nodes/GPUs
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        torch.distributed.init_process_group(backend='nccl')
        args.n_gpu = 1
    args.device = device
    logger.info(
        f'Process rank:{args.local_rank}, device:{device}, n_gpu:{args.n_gpu}, dist training:{bool(args.local_rank != -1)}, 16-bits:{args.fp16}')
    set_seed(args)
    logger.info("Training/evaluation parameters %s", args)

    if args.local_rank not in [-1, 0]:
        torch.distributed.barrier()
    label_map = get_labels(args.label_map_file)

    args.model_type = args.model_type.lower()
    config_class, model_class = MODEL_CLASSES[args.model_type]
    config = config_class.from_pretrained(args.model_name_or_path, num_labels=len(label_map))

    model = model_class.from_pretrained(args.model_name_or_path, config=config, ignore_mismatched_sizes=True)
    
    if args.local_rank == 0:
        torch.distributed.barrier()

    if args.do_train:
        model.to(args.device)
        train(args, model, taskdir)

        if not os.path.exists(args.output_dir) and args.local_rank in [-1, 0] and \
                (args.local_rank == -1 or torch.distributed.get_rank() == 0):
            os.makedirs(args.output_dir)

        logger.info("Saving model checkpoint to %s", args.output_dir)
        # Save a trained model, configuration and tokenizer using `save_pretrained()`.
        # They can then be reloaded using `from_pretrained()`
        model_to_save = model.module if hasattr(model,
                                                'module') else model  # Take care of distributed/parallel training
        model_to_save.save_pretrained(args.output_dir, safe_serialization=False)
        # Good practice: save your training arguments together with the trained model
        torch.save(args, os.path.join(args.output_dir, 'training_args.bin'))

    # repeat
    logger.info("Training/evaluation parameters %s", args)

#pip install jieba  transformers==4.39.1 torch==2.3.0+cu121 numpy six tensorboard seqeval ltp
if __name__ == "__main__":
    main()
    #python  run_mate_pretrain.py