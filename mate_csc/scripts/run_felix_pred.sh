tagging_ckpt=tagging_20260507-122644
insertion_ckpt=insertion_20260508-025537
use_hint_mlm=0

python run_felix_pipline.py --do_predict  --use_hint_mlm=$use_hint_mlm --output_tagging=./outputs/msra_output/$tagging_ckpt --output_insertion=./outputs/msra_output/$insertion_ckpt --data_dir=./datasets/csc/sighan2015 --test_file test13.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=$use_hint_mlm --output_tagging=./outputs/msra_output/$tagging_ckpt --output_insertion=./outputs/msra_output/$insertion_ckpt --data_dir=./datasets/csc/sighan2015 --test_file test14.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=$use_hint_mlm --output_tagging=./outputs/msra_output/$tagging_ckpt --output_insertion=./outputs/msra_output/$insertion_ckpt --data_dir=./datasets/csc/sighan2015 --test_file test15.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=$use_hint_mlm --output_tagging=./outputs/msra_output/$tagging_ckpt --output_insertion=./outputs/msra_output/$insertion_ckpt --data_dir=./datasets/csc/sighan2015 --test_file test_med.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=$use_hint_mlm --output_tagging=./outputs/msra_output/$tagging_ckpt --output_insertion=./outputs/msra_output/$insertion_ckpt --data_dir=./datasets/csc/sighan2015 --test_file test_law.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=$use_hint_mlm --output_tagging=./outputs/msra_output/$tagging_ckpt --output_insertion=./outputs/msra_output/$insertion_ckpt --data_dir=./datasets/csc/sighan2015 --test_file test_odw.txt

python m2scorer/scripts/m2scorer.py --ckpt=$insertion_ckpt


tagging_ckpt=tagging_20260507-122644
insertion_ckpt=insertion_20260508-185631
use_hint_mlm=1
python run_felix_pipline.py --do_predict  --use_hint_mlm=$use_hint_mlm --output_tagging=./outputs/msra_output/$tagging_ckpt --output_insertion=./outputs/msra_output/$insertion_ckpt --data_dir=./datasets/csc/sighan2015 --test_file test13.txt

python run_felix_pipline.py --do_predict  --use_hint_mlm=$use_hint_mlm --output_tagging=./outputs/msra_output/$tagging_ckpt --output_insertion=./outputs/msra_output/$insertion_ckpt --data_dir=./datasets/csc/sighan2015 --test_file test14.txt

python run_felix_pipline.py --do_predict  --use_hint_mlm=$use_hint_mlm --output_tagging=./outputs/msra_output/$tagging_ckpt --output_insertion=./outputs/msra_output/$insertion_ckpt --data_dir=./datasets/csc/sighan2015 --test_file test15.txt

python run_felix_pipline.py --do_predict  --use_hint_mlm=$use_hint_mlm --output_tagging=./outputs/msra_output/$tagging_ckpt --output_insertion=./outputs/msra_output/$insertion_ckpt --data_dir=./datasets/csc/sighan2015 --test_file test_med.txt

python run_felix_pipline.py --do_predict  --use_hint_mlm=$use_hint_mlm --output_tagging=./outputs/msra_output/$tagging_ckpt --output_insertion=./outputs/msra_output/$insertion_ckpt --data_dir=./datasets/csc/sighan2015 --test_file test_law.txt

python run_felix_pipline.py --do_predict  --use_hint_mlm=$use_hint_mlm --output_tagging=./outputs/msra_output/$tagging_ckpt --output_insertion=./outputs/msra_output/$insertion_ckpt --data_dir=./datasets/csc/sighan2015 --test_file test_odw.txt

python m2scorer/scripts/m2scorer.py --ckpt=$insertion_ckpt




python run_felix_pipline.py --do_predict  --use_hint_mlm=1 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-025537 --data_dir=./datasets/csc/sighan2015 --test_file test13.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=1 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-025537 --data_dir=./datasets/csc/sighan2015 --test_file test14.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=1 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-025537 --data_dir=./datasets/csc/sighan2015 --test_file test15.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=1 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-025537 --data_dir=./datasets/csc/sighan2015 --test_file test_med.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=1 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-025537 --data_dir=./datasets/csc/sighan2015 --test_file test_law.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=1 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-025537 --data_dir=./datasets/csc/sighan2015 --test_file test_odw.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=1 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-025537 --data_dir=./datasets/csc/sighan2015 --test_file test_c2k.txt
python m2scorer/scripts/m2scorer.py --ckpt=./outputs/msra_output/insertion_20260508-025537


python run_felix_pipline.py --do_predict  --use_hint_mlm=0 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-185631 --data_dir=./datasets/csc/sighan2015 --test_file test13.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=0 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-185631 --data_dir=./datasets/csc/sighan2015 --test_file test14.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=0 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-185631 --data_dir=./datasets/csc/sighan2015 --test_file test15.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=0 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-185631 --data_dir=./datasets/csc/sighan2015 --test_file test_med.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=0 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-185631 --data_dir=./datasets/csc/sighan2015 --test_file test_law.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=0 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-185631 --data_dir=./datasets/csc/sighan2015 --test_file test_odw.txt
python run_felix_pipline.py --do_predict  --use_hint_mlm=0 --output_tagging=./outputs/msra_output/tagging_20260507-122644 --output_insertion=./outputs/msra_output/insertion_20260508-185631 --data_dir=./datasets/csc/sighan2015 --test_file test_c2k.txt
python m2scorer/scripts/m2scorer.py --ckpt=./outputs/msra_output/insertion_20260508-185631