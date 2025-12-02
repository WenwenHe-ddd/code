python main.py --aggregation aggA_fig --local_method single-lora --round_warmup 5 --global_rounds 25 --lr 1e-3 --device 0 --task_nums 6 &

python main.py --aggregation aggB_fig --local_method single-lora --round_warmup 5 --global_rounds 25 --lr 1e-3 --device 1 --task_nums 6 &
