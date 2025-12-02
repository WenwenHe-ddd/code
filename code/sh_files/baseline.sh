# python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 6 --diff_lambda 0.05 --subspace_rank 7 --task_nums 16 &

# python main.py --aggregation only_B_avg --local_method ffa --round_warmup 5 --lr 1e-3 --device 0 &

# python main.py --aggregation only_B_avg --local_method single-lora --round_warmup 5 --lr 1e-3 --device 1 &

# python main.py --aggregation fedsa --local_method single-lora --round_warmup 5 --lr 1e-3 --device 4 &

# python main.py --aggregation router_avg --local_method single-lora --round_warmup 5 --lr 3e-3 --device 4 &

# python main.py --aggregation router_avg --local_method fedlease --round_warmup 5 --lr 1e-3 --device 0 &

# python main.py --aggregation global_avg --local_method feddpa --round_warmup 10 --lr 3e-3 --device 1 &

# deep heterogenous

# python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 1 --diff_lambda 0.1 --subspace_rank 7 --task_nums 4 &

# python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 5 --diff_lambda 0.1 --subspace_rank 7 --task_nums 4 &

# python main.py --aggregation only_important --local_method single-lora --round_warmup 5 --lr 1e-3 --device 5 --diff_lambda 0.1 --subspace_rank 7 --task_nums 4 &

# python main.py --aggregation only_B_avg --local_method ffa --round_warmup 5 --lr 1e-3 --device 0 --task_nums 4 &

# python main.py --aggregation only_B_avg --local_method single-lora --round_warmup 5 --lr 1e-3 --device 6 --task_nums 4 &

# python main.py --aggregation fedsa --local_method single-lora --round_warmup 5 --lr 1e-3 --device 2 --task_nums 4 &

# python main.py --aggregation router_avg --local_method single-lora --round_warmup 5 --lr 1e-3 --device 2 --task_nums 4 &

# python main.py --aggregation router_avg --local_method fedlease --round_warmup 5 --lr 1e-3 --device 3 --task_nums 4 &

# python main.py --aggregation global_avg --local_method feddpa --round_warmup 10 --lr 1e-3 --device 4 --task_nums 4 &

# 6 tasks

# python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 2 --diff_lambda 0.1 --subspace_rank 7 --task_nums 6 &

# python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --global_rounds 50 --lr 1e-3 --device 4 --diff_lambda 0.1 --subspace_rank 5 --task_nums 12 &

# # python main.py --aggregation only_important --local_method single-lora --round_warmup 5 --lr 1e-3 --device 4 --diff_lambda 0.1 --subspace_rank 7 --task_nums 6 &

# wait

# python main.py --aggregation only_B_avg --local_method ffa --round_warmup 5 --global_rounds 50 --lr 1e-3 --device 4 --task_nums 12 &

# wait

# python main.py --aggregation only_B_avg --local_method single-lora --round_warmup 5 --global_rounds 50 --lr 1e-3 --device 4 --task_nums 12 &

# wait

# python main.py --aggregation fedsa --local_method single-lora --round_warmup 5 --global_rounds 50 --lr 1e-3 --device 4 --task_nums 12 &

# wait

# python main.py --aggregation router_avg --local_method single-lora --round_warmup 50 --global_rounds 50 --lr 1e-3 --device 4 --task_nums 12 &

# wait

# python main.py --aggregation router_avg --local_method single-lora --round_warmup 5 --global_rounds 50 --lr 1e-3 --device 4 --task_nums 12 &

# wait

# python main.py --aggregation router_avg --local_method fedlease --round_warmup 5 --global_rounds 50 --lr 1e-3 --device 4 --task_nums 12 &

# wait

# python main.py --aggregation global_avg --local_method feddpa --round_warmup 10 --global_rounds 50 --lr 1e-3 --device 4 --task_nums 12 &

# wait

# python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 2 --diff_lambda 0.05 --subspace_rank 7 --task_nums 6 &

# python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 3 --diff_lambda 0.5 --subspace_rank 7 --task_nums 6 &

# python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 4 --diff_lambda 0.1 --subspace_rank 6 --task_nums 6 &

# wait

# python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 2 --diff_lambda 0.1 --subspace_rank 5 --task_nums 6 &

# python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 3 --diff_lambda 0.1 --subspace_rank 4 --task_nums 6 &

# mild heterogenous

# python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 0 --diff_lambda 0.1 --subspace_rank 7 --task_nums 12 &

# python main.py --aggregation cluster_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 2 --diff_lambda 0.1 --subspace_rank 7 --task_nums 12 &

python main.py --aggregation only_B_avg --local_method single-lora --round_warmup 5 --global_rounds 25 --lr 1e-3 --beta 0.5 --device 6 --task_nums 6 &

python main.py --aggregation fedsa --local_method single-lora --round_warmup 5 --global_rounds 25 --lr 1e-3 --beta 0.5 --device 7 --task_nums 6 &

wait

python main.py --aggregation router_avg --local_method single-lora --round_warmup 5 --global_rounds 25 --lr 1e-3 --beta 0.1 --device 2 --task_nums 12 &

python main.py --aggregation router_avg --local_method fedlease --round_warmup 5 --global_rounds 25 --lr 1e-3 --beta 0.1 --device 3 --task_nums 12 &

wait

python main.py --aggregation global_avg --local_method feddpa --round_warmup 10 --global_rounds 50 --lr 1e-3 --beta 0.1 --device 2 --task_nums 12 &

python main.py --aggregation only_B_avg --local_method ffa --round_warmup 5 --global_rounds 25 --lr 1e-3 --beta 0.1 --device 3 --task_nums 12 &

wait

python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --global_rounds 25 --lr 1e-3 --beta 0.1 --device 2 --diff_lambda 0.1 --subspace_rank 5 --task_nums 12 &

# wait

# python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --global_rounds 25 --lr 1e-3 --device 4 --diff_lambda 0.5 --subspace_rank 5 --task_nums 6 &

# # python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --global_rounds 25 --lr 1e-3 --device 5 --diff_lambda 0.1 --subspace_rank 5 --task_nums 6 &

# wait

# python main.py --aggregation only_rank --local_method single-lora --round_warmup 5 --global_rounds 25 --lr 1e-3 --device 4 --diff_lambda 0.05 --subspace_rank 5 --task_nums 6 &
