import argparse

def get_argparse():
    parser = argparse.ArgumentParser()
    # Required parameters
    parser.add_argument("--task_name", default="csc", type=str, required=False,
                        help="The name of the task to train selected in the list: ")
    parser.add_argument("--data_dir", default='../mate_datas/datasets/csc/', type=str, required=False,
                        help="", )
    parser.add_argument("--train_file", default='train3.txt', type=str, required=False,
                        help="", )
    parser.add_argument("--dev_file", default="test_merge.txt", type=str, required=False,
                        help="", )
    parser.add_argument("--test_file", default="test_merge.txt", type=str, required=False,
                        help="", )
    parser.add_argument("--label_file", default="label.json", type=str, required=False,
                        help="", )
    parser.add_argument("--noise_file", default="noise0.txt", type=str, required=False,
                        help="", )
    parser.add_argument("--note", default="", type=str, required=False,
                        help="note. ")
    parser.add_argument("--model_type", default="mate", type=str, required=False,
                        help="Model type selected in the list: ")
    #./prev_trained_model/chinese-bert-wwm-ext
    parser.add_argument("--model_name_or_path", default="../mate_datas/pretrained/chinese-bert-wwm-ext", type=str, required=False,
                        help="Path to pre-trained model or shortcut name selected in the list: " )
    parser.add_argument("--output_dir", default="../mate_datas/outputs/", type=str, required=False,
                        help="The output directory where the model predictions and checkpoints will be written.", )
    parser.add_argument("--output_tagging", default="", type=str, required=False,
                        help="Model type selected in the list: ")
    parser.add_argument("--output_insertion", default="", type=str, required=False,
                        help="Model type selected in the list: ")
    # Other parameters
    parser.add_argument('--markup', default='bies', type=str,
                        choices=['bios', 'bio', 'bies'])
    parser.add_argument('--loss_type', default='ce', type=str,
                        choices=['lsr', 'focal', 'ce'])
    parser.add_argument("--config_name", default="", type=str,
                        help="Pretrained config name or path if not the same as model_name")
    parser.add_argument("--tokenizer_name", default="", type=str,
                        help="Pretrained tokenizer name or path if not the same as model_name", )
    parser.add_argument("--cache_dir", default="", type=str,
                        help="Where do you want to store the pre-trained models downloaded from s3", )
    parser.add_argument("--train_max_seq_length", default=256, type=int,
                        help="The maximum total input sequence length after tokenization. Sequences longer "
                             "than this will be truncated, sequences shorter will be padded.", )
    parser.add_argument("--eval_max_seq_length", default=256, type=int,
                        help="The maximum total input sequence length after tokenization. Sequences longer "
                             "than this will be truncated, sequences shorter will be padded.", )
    parser.add_argument("--do_train", action="store_true",
                        help="Whether to run training.")
    parser.add_argument("--do_eval", action="store_true",
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--do_predict", action="store_true",
                        help="Whether to run predictions on the test set.")
    parser.add_argument("--evaluate_during_training", action="store_true",
                        help="Whether to run evaluation during training at each logging step.", )
    parser.add_argument("--do_lower_case", type=bool, default=True,
                        help="Set this flag if you are using an uncased model.")
    # adversarial training
    parser.add_argument("--do_adv", action="store_true",
                        help="Whether to adversarial training.")
    parser.add_argument('--adv_epsilon', default=1.0, type=float,
                        help="Epsilon for adversarial.")
    parser.add_argument('--adv_name', default='word_embeddings', type=str,
                        help="name for adversarial layer.")
    parser.add_argument("--b1", default=0.5, type=float,
                        help="")
    parser.add_argument("--asst", default=False, type=bool,
                        help="")
    parser.add_argument("--noise_rate", default=0.0, type=float,
                        help="")
    parser.add_argument("--lossw8", default="1,1,1", type=str,
                        help="")
    parser.add_argument("--use_hint_mlm", default=1, type=int)
    
    parser.add_argument("--per_gpu_train_batch_size", default=8, type=int,
                        help="Batch size per GPU/CPU for training.")
    parser.add_argument("--per_gpu_eval_batch_size", default=8, type=int,
                        help="Batch size per GPU/CPU for evaluation.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.", )
    parser.add_argument("--learning_rate", default=3e-5, type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--weight_decay", default=0.01, type=float,
                        help="Weight decay if we apply some.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float,
                        help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")
    parser.add_argument("--num_train_epochs", default=2.0, type=float,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--max_steps", default=-1, type=int,
                        help="If > 0: set total number of training steps to perform. Override num_train_epochs.", )

    parser.add_argument("--warmup_proportion", default=0.1, type=float,
                        help="Proportion of training to perform linear learning rate warmup for,E.g., 0.1 = 10% of training.")
    parser.add_argument("--logging_steps", type=int, default=-1,
                        help="Log every X updates steps.")
    parser.add_argument("--save_steps", type=int, default=-1, help="Save checkpoint every X updates steps.")
    parser.add_argument("--eval_all_checkpoints", action="store_true",
                        help="Evaluate all checkpoints starting with the same prefix as model_name ending and ending with step number", )
    parser.add_argument("--predict_checkpoints",type=int, default=0,
                        help="predict checkpoints starting with the same prefix as model_name ending and ending with step number")
    parser.add_argument("--no_cuda", action="store_true", help="Avoid using CUDA when available")
    
    parser.add_argument("--seed", type=int, default=42, help="random seed for initialization") #3407
    parser.add_argument("--fp16", type=bool, default=False,
                        help="Whether to use 16-bit (mixed) precision (through NVIDIA apex) instead of 32-bit", )
    parser.add_argument("--fp16_opt_level", type=str, default="O1",
                        help="For fp16: Apex AMP optimization level selected in ['O0', 'O1', 'O2', and 'O3']."
                             "See details at https://nvidia.github.io/apex/amp.html", )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument("--server_ip", type=str, default="", help="For distant debugging.")
    parser.add_argument("--server_port", type=str, default="", help="For distant debugging.")
    parser.add_argument("--max_samples", type=int, default=-1, help="training samples. ")
    return parser