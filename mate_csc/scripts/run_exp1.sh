
ckpt=./prev_trained_model/epoch-1-steps-13000000
bkpt=./prev_trained_model/chinese-bert-wwm-ext

#default
epochs=10

#python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=8  --num_train_epochs=20 --model_name_or_path=./prev_trained_model/chinese-bert-wwm-ext   --data_dir ./datasets/csc/sighan2015 --note "bert:train3.txt"   --train_file train3.txt --dev_file test_merge.txt
python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=8  --num_train_epochs=30 --model_name_or_path=./prev_trained_model/epoch-0-steps-300w --data_dir ./datasets/csc/sighan2015 --note "mate:train3.txt"   --train_file train3.txt --dev_file test_merge.txt
python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=8  --num_train_epochs=20 --model_name_or_path=$ckpt --data_dir ./datasets/csc/sighan2015 --note "mate:train4.txt"   --train_file train3.txt --dev_file test_merge.txt

python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=8  --num_train_epochs=30 --model_name_or_path=./prev_trained_model/epoch-1-steps-13000000 --data_dir ./datasets/csc/sighan2015    --train_file train4.txt --dev_file test_c12k.txt

#test c12k
python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20260423-193439 --data_dir ./datasets/csc/sighan2015 --test_file test_c12k.txt  --dev_file test_c12k.txt


#测试
ckpt=mate_20260430-194930

python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20260430-194930 --data_dir ./datasets/csc/sighan2015 --test_file test15.txt  --dev_file test15.txt
python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20260430-194930 --data_dir ./datasets/csc/sighan2015 --test_file test14.txt  --dev_file test14.txt
python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20260430-194930 --data_dir ./datasets/csc/sighan2015 --test_file test13.txt  --dev_file test13.txt
python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20260430-194930  --data_dir ./datasets/csc/sighan2015 --test_file test_law.txt  --dev_file test_law.txt
python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20260430-194930 --data_dir ./datasets/csc/sighan2015 --test_file test_med.txt  --dev_file test_med.txt
python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20260430-194930 --data_dir ./datasets/csc/sighan2015 --test_file test_odw.txt  --dev_file test_odw.txt
python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20260430-194930 --data_dir ./datasets/csc/sighan2015 --test_file test_c2k.txt  --dev_file test_c2k.txt

python m2scorer/scripts/m2scorer.py --ckpt=mate_20260430-194930

#训练：数据分流b1=0.5 0.2 0.8,  1 1 0 /  1 5 0 / 5 1 0， no hint mlm
python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=8 --num_train_epochs=50 --b1 0.5 --model_name_or_path=./prev_trained_model/epoch-1-steps-13000000 --data_dir ./datasets/csc/sighan2015 --note "mate:train3.txt" --train_file train3.txt --dev_file test_merge.txt
python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=8 --num_train_epochs=10 --b1 0.2 --model_name_or_path=./prev_trained_model/mate_m --data_dir ./datasets/csc/sighan2015 --note "mate:train3.txt" --train_file train3.txt --dev_file test_merge.txt
python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=8 --num_train_epochs=10 --b1 0.8 --model_name_or_path=./prev_trained_model/mate_m --data_dir ./datasets/csc/sighan2015 --note "mate:train3.txt" --train_file train3.txt --dev_file test_merge.txt
