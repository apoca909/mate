
# rm -rf ./prev_trained_model ./outputs/* ./msra/cached*

python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=8  --num_train_epochs=40 --model_name_or_path=./prev_trained_model/epoch-1-steps-13000000 --data_dir ./datasets/csc/sighan2015 --note "@40" --train_file train3.txt --dev_file test_merge.txt


python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=24  --num_train_epochs=20 --model_name_or_path=./prev_trained_model/epoch-1-steps-13000000 --data_dir ./datasets/csc/sighan2015 --note "b1=0.25" --b1 0.25 --train_file train3.txt --dev_file test_merge.txt
python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=24  --num_train_epochs=20 --model_name_or_path=./prev_trained_model/epoch-1-steps-13000000 --data_dir ./datasets/csc/sighan2015 --note "b1=0.5" ---b1 0.5 --train_file train3.txt --dev_file test_merge.txt
python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=24  --num_train_epochs=20 --model_name_or_path=./prev_trained_model/epoch-1-steps-13000000 --data_dir ./datasets/csc/sighan2015 --note "b1=0.75" --b1 0.75 --train_file train3.txt --dev_file test_merge.txt

python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=24  --num_train_epochs=20 --model_name_or_path=./prev_trained_model/epoch-1-steps-13000000 --data_dir ./datasets/csc/sighan2015 --note "b2=0.25" ---b2 0.25 --train_file train3.txt --dev_file test_merge.txt
python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=24  --num_train_epochs=20 --model_name_or_path=./prev_trained_model/epoch-1-steps-13000000 --data_dir ./datasets/csc/sighan2015 --note "b2=0.5" ---b2 0.5 --train_file train3.txt --dev_file test_merge.txt
python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=24  --num_train_epochs=20 --model_name_or_path=./prev_trained_model/epoch-1-steps-13000000 --data_dir ./datasets/csc/sighan2015 --note "b2=0.75" ---b2 0.75 --train_file train3.txt --dev_file test_merge.txt

python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=24  --num_train_epochs=20 --model_name_or_path=./prev_trained_model/epoch-1-steps-13000000 --data_dir ./datasets/csc/sighan2015 --note "train_file train4.txt"  --train_file train4.txt --dev_file test_merge.txt

python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=24  --num_train_epochs=20 --model_name_or_path=./prev_trained_model/chinese-bert-wwm-ext --data_dir ./datasets/csc/sighan2015 --note "chinese-bert-wwm-ext:train3.txt"  --train_file train3.txt --dev_file test_merge.txt
python run_ner_softmax.py --do_train --do_eval --per_gpu_train_batch_size=24  --num_train_epochs=20 --model_name_or_path=./prev_trained_model/chinese-bert-wwm-ext --data_dir ./datasets/csc/sighan2015 --note "chinese-bert-wwm-ext:train4.txt"  --train_file train4.txt --dev_file test_merge.txt


python run_ner_softmax.py  --do_predict --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20251219-191615 --data_dir ./datasets/csc/sighan2015 --test_file test15.txt
python run_ner_softmax.py  --do_predict --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20251219-191615 --data_dir ./datasets/csc/sighan2015 --test_file test14.txt
python run_ner_softmax.py  --do_predict --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20251219-191615 --data_dir ./datasets/csc/sighan2015 --test_file test13.txt
python run_ner_softmax.py  --do_predict --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20251219-191615  --data_dir ./datasets/csc/sighan2015 --test_file test_law.txt
python run_ner_softmax.py  --do_predict --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20251219-191615 --data_dir ./datasets/csc/sighan2015 --test_file test_med.txt
python run_ner_softmax.py  --do_predict --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20251219-191615 --data_dir ./datasets/csc/sighan2015 --test_file test_odw.txt



python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20251219-191615 --data_dir ./datasets/csc/sighan2015 --test_file test15.txt  --dev_file test15.txt
python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20251219-191615 --data_dir ./datasets/csc/sighan2015 --test_file test14.txt  --dev_file test14.txt
python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20251219-191615 --data_dir ./datasets/csc/sighan2015 --test_file test13.txt  --dev_file test13.txt
python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20251219-191615  --data_dir ./datasets/csc/sighan2015 --test_file test_law.txt  --dev_file test_law.txt
python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20251219-191615 --data_dir ./datasets/csc/sighan2015 --test_file test_med.txt  --dev_file test_med.txt
python run_ner_softmax.py  --do_predict --do_eval --per_gpu_eval_batch_size=1 --output_dir=./outputs/msra_output/mate_20251219-191615 --data_dir ./datasets/csc/sighan2015 --test_file test_odw.txt  --dev_file test_odw.txt



# 在容器内下载Linux AMD64版本的Ngrok（请以root用户执行，或使用sudo）
wget -q https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz
tar xzf ngrok-v3-stable-linux-amd64.tgz
chmod +x ngrok


# 将Authtoken配置进去
./ngrok config add-authtoken 35gprhOgXS23LLJFhzOpKsViAxd_6tT5U6HJLP7XPmjzB4VAx
# 启动一条隧道，将容器内的8888端口暴露到公网
./ngrok http 8888