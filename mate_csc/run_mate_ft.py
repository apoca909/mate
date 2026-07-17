import os
import sys


mm = ['../mate_datas/pretrained/chinese-bert-wwm-ext', '../mate_datas/pretrained/epoch-1-steps-10000000','hfl/chinese-bert-wwm-ext']

def do_test():
    #do test
    for test_file in ['test13', 'test14', 'test15', 'test_law', 'test_odw', 'test_med', 'test_c1k']:
        cmd = f'python run_ner_softmax.py  --do_predict --per_gpu_eval_batch_size=1  --test_file {test_file}.txt  --dev_file {test_file}.txt'
        os.system(cmd)
    os.system(f'python m2scorer/scripts/m2scorer.py ')

def do_train():
    
    if sys.platform == 'win32':
        bs = 8
    else:
        bs = 20

    for p in []:
        #b1 = 0.5, noise_rate = 0.0, lossw8 = 1,1,1
        cmd = f'python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size={bs} --num_train_epochs=30 --b1=0.5 \
        --model_name_or_path={p}  --train_file=train.txt --dev_file=test_merge.txt '
        os.system(cmd)
        do_test()
    #using asst or not
    for asst in [ 1]:
        cmd = f'python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size={bs} --num_train_epochs=30 --b1=0.5 \
            --model_name_or_path={mm[0]}  --train_file=train.txt --dev_file=test_merge.txt --asst={asst} '
        os.system(cmd)
        do_test()
    #data routing
    for p in [0.25, 0.75]:
        cmd = f'python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size={bs} --num_train_epochs=20 --b1={p} \
        --model_name_or_path={mm[0]}  --train_file=train.txt --dev_file=test_merge.txt '
        os.system(cmd)
        do_test()

    # noise rate on training data
    for p in [0.15, 0.3]:
        cmd = f'python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size={bs} --num_train_epochs=20  --noise_rate={p} \
            --model_name_or_path={mm[0]}  --train_file=train.txt --dev_file=test_merge.txt '
        os.system(cmd)
        
        do_test()
    #loss weight for different loss components
    for w in ["1,1,0", "1,5,1", "5,1,1"]:
        cmd = f'python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size={bs} --num_train_epochs=20 --lossw8={w} \
            --model_name_or_path={mm[0]}  --train_file=train.txt --dev_file=test_merge.txt '
        os.system(cmd)
        do_test()
        
    
    
def do_train_felix():
    bs = 20
    
    # train felix
    felix_cmds= [f"python  run_felix_tagging.py --do_train --do_eval --per_gpu_train_batch_size={bs}  \
                                 --num_train_epochs=10 --model_name_or_path={mm[0]} \
                 --data_dir=../mate_datas/datasets/csc  --train_file=train.txt --dev_file test_merge.txt",
                 
                 f"python  run_felix_insertion.py --do_train --do_eval --per_gpu_train_batch_size={bs}   \
                 --use_hint_mlm=1 --num_train_epochs=10 --model_name_or_path={mm[0]} \
                 --data_dir=../mate_datas/datasets/csc  --train_file train.txt --dev_file test_merge.txt", 
                 
                 f"python  run_felix_insertion.py --do_train --do_eval --per_gpu_train_batch_size={bs}  \
                 --use_hint_mlm=0 --num_train_epochs=10 --model_name_or_path={mm[0]} \
                 --data_dir=../mate_datas/datasets/csc  --train_file train.txt --dev_file test_merge.txt" ]
    
    for cmd in felix_cmds:
        os.system(cmd)
    
    #test felix
    tagging_ckpt = ''
    insertion_ckpt=''
    use_hint_mlm= 1
    if tagging_ckpt != '' and insertion_ckpt != '':
        
        for test_file in ['test13', 'test14', 'test15', 'test_law', 'test_odw', 'test_med', 'test_c1k']:
            test_cmd = f'python run_felix_pipline.py --do_predict  --use_hint_mlm={use_hint_mlm} \
                    --output_tagging={tagging_ckpt} \
                    --output_insertion={insertion_ckpt} \
                    --data_dir=../mate_datas/datasets/csc  --test_file={test_file}.txt'
            os.system(test_cmd)
    
def do_mini_test():
    cmd = f'python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=2 --num_train_epochs=10  \
            --model_name_or_path={mm[0]}  --train_file=train.txt --dev_file=test_merge.txt --max_samples=10 '
    os.system(cmd)
    do_test()

do_train()

