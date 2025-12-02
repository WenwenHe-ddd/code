python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 5 --subspace_rank 4 --task_nums 6 &

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 6 --subspace_rank 5 --task_nums 6 &

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 7 --subspace_rank 6 --task_nums 6 &

wait

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 5 --subspace_rank 6 --diff_lambda 0.1 --task_nums 6 &

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 6 --subspace_rank 6 --diff_lambda 0.05 --task_nums 6 &

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 7 --subspace_rank 6 --diff_lambda 0.5 --task_nums 6 &

wait

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 5 --subspace_rank 4 --task_nums 12 &

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 6 --subspace_rank 5 --task_nums 12 &

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 7 --subspace_rank 6 --task_nums 12 &

wait

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 5 --subspace_rank 6 --diff_lambda 0.1 --task_nums 12 &

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 6 --subspace_rank 6 --diff_lambda 0.05 --task_nums 12 &

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 7 --subspace_rank 6 --diff_lambda 0.5 --task_nums 12 &


# wait

# python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 5 --subspace_rank 7 --diff_lambda 0.1 --task_nums 12 &

# python main.py --aggregation cluster_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 6 --subspace_rank 7 --diff_lambda 0.1 --task_nums 12 &
