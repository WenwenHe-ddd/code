# python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 0 --diff_lambda 0.5 --subspace_rank 1 & 

# python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 2 --diff_lambda 1.5 --subspace_rank 1 & 

python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 0 --diff_lambda 0.1 --subspace_rank 1 & 

python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 1 --diff_lambda 0.05 --subspace_rank 1 & 

python main.py --aggregation diff_rank --local_method single-lora --round_warmup 5 --lr 1e-3 --device 2 --diff_lambda 0.01 --subspace_rank 1 & 