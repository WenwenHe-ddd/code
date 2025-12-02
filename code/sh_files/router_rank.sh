# python main.py --aggregation router_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 0 --subspace_rank 7 --task_nums 6 --topk 3 &

# python main.py --aggregation router_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 1 --subspace_rank 7 --task_nums 6 --topk 4 &

python main.py --aggregation router_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 2 --subspace_rank 7 --task_nums 6 --topk 1 &
