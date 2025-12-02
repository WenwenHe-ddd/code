python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 0 --diff_lambda 0.1 --subspace_rank 7 --task_nums 6 &

python main.py --aggregation only_B_avg --local_method single-lora --round_warmup 5 --lr 1e-3 --device 1 --diff_lambda 0.1 --subspace_rank 7 --task_nums 6 &

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 5e-4 --device 2 --diff_lambda 0.1 --subspace_rank 7 --task_nums 6 &

python main.py --aggregation only_B_avg --local_method single-lora --round_warmup 5 --lr 5e-4 --device 3 --diff_lambda 0.1 --subspace_rank 7 --task_nums 6 &

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 5e-3 --device 4 --diff_lambda 0.1 --subspace_rank 7 --task_nums 6 &

python main.py --aggregation only_B_avg --local_method single-lora --round_warmup 5 --lr 5e-3 --device 5 --diff_lambda 0.1 --subspace_rank 7 --task_nums 6 &

python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 7 --diff_lambda 0.1 --subspace_rank 7 --task_nums 6 &

