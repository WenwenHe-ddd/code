import os, json

def compute_fedalt_lora_map(clients, round_idx, personal_dir):
    """
    为每个客户端生成个性化的 LoRA client mapping：
    每个客户端 i 的组0 = 除自己以外的客户端；组1 = 自己
    """
    log_file = os.path.join(personal_dir, "training_log.txt")
    client_ids = [client.client_id for client in clients]
    n_clients = len(client_ids)

    # 每个客户端都有一份独立的 mapping
    client_specific_maps = {}

    for i in range(n_clients):
        # 除自己以外的所有客户端
        others = [j for j in range(n_clients) if j != i]
        # 每个客户端的 map
        lora_client_map_i = {0: others, 1: [i]}
        client_specific_maps[i] = lora_client_map_i

    # 写日志
    with open(log_file, "a") as f:
        f.write(f"\n[Round {round_idx}] Starting individualized FedAlt LoRA mapping...\n")
        for i, mapping in client_specific_maps.items():
            f.write(f"  Client {i} LoRA map: {mapping}\n")

    # 保存每个客户端自己的 map
    save_dir = os.path.join(personal_dir, f"round_{round_idx}_individual_maps")
    os.makedirs(save_dir, exist_ok=True)
    for i, mapping in client_specific_maps.items():
        with open(os.path.join(save_dir, f"lora_client_map_client_{i}.json"), "w") as f:
            json.dump(mapping, f, indent=2)

    print(f"Generated individualized LoRA maps for {n_clients} clients at {save_dir}")
    return client_specific_maps, 2
