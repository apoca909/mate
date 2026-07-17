#train felix tagging and insertion model, and then run the pipline for prediction

python  run_felix_tagging.py --do_train --do_eval --per_gpu_train_batch_size=8  --num_train_epochs=10 --model_name_or_path=./prev_trained_model/chinese-bert-wwm-ext --data_dir ./datasets/csc/sighan2015  --train_file train3.txt --dev_file test_merge.txt

python  run_felix_insertion.py --do_train --do_eval --per_gpu_train_batch_size=8   --use_hint_mlm=1 --num_train_epochs=10 --model_name_or_path=./prev_trained_model/chinese-bert-wwm-ext --data_dir ./datasets/csc/sighan2015  --train_file train3.txt --dev_file test_merge.txt

python  run_felix_insertion.py --do_train --do_eval --per_gpu_train_batch_size=8  --use_hint_mlm=0 --num_train_epochs=10 --model_name_or_path=./prev_trained_model/chinese-bert-wwm-ext --data_dir ./datasets/csc/sighan2015  --train_file train3.txt --dev_file test_merge.txt


