import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os
import pandas as pd
from typing import List, Dict, Any, Optional

def plot_similarity_matrix(epoch: int, A_matrices: List[torch.Tensor], B_matrices: List[torch.Tensor]):
    """
    Plot and save similarity matrices (A & B) between clients at a given epoch.

    Args:
        epoch: The current epoch (used to filter specific epochs).
        A_matrices: List of A matrices (each client has an A matrix).
        B_matrices: List of B matrices (each client has a B matrix).
    """

    # Convert matrices to numpy
    A_matrices = [A.cpu().detach().numpy().reshape(-1) if isinstance(A, torch.Tensor) else A.reshape(-1) for A in A_matrices]
    B_matrices = [B.cpu().detach().numpy().reshape(-1) if isinstance(B, torch.Tensor) else B.reshape(-1) for B in B_matrices]

    # Calculate cosine similarity matrix between clients (for A and B matrices)
    similarity_matrix_A = cosine_similarity(A_matrices)
    similarity_matrix_B = cosine_similarity(B_matrices)

    # === Save to Excel ===
    save_dir = os.path.join("output_AggA", "similarity")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"similarity_epoch_{epoch}.xlsx")

    # Create dataframes for A and B similarity matrices
    df_A = pd.DataFrame(similarity_matrix_A)
    df_B = pd.DataFrame(similarity_matrix_B)

    # Save both similarity matrices into Excel file
    with pd.ExcelWriter(save_path) as writer:
        df_A.to_excel(writer, sheet_name="A_similarity", index=False)
        df_B.to_excel(writer, sheet_name="B_similarity", index=False)

    print(f"✅ Similarity matrices saved to: {save_path}")

    # === Plot Heatmap ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    # Plot heatmap for A matrices similarity
    sns.heatmap(similarity_matrix_A, annot=True, cmap='coolwarm', ax=ax1, cbar=True)
    ax1.set_title(f"A Matrices Similarity (Epoch {epoch})")

    # Plot heatmap for B matrices similarity
    sns.heatmap(similarity_matrix_B, annot=True, cmap='coolwarm', ax=ax2, cbar=True)
    ax2.set_title(f"B Matrices Similarity (Epoch {epoch})")

    plt.tight_layout()

    # Save the heatmap as PNG image
    img_path = os.path.join(save_dir, f"similarity_heatmap_epoch_{epoch}.png")
    plt.savefig(img_path, dpi=300)
    plt.close(fig)

    print(f"✅ Heatmap saved to: {img_path}")

def Agg_A_Avg(self, route_aggregation: bool, params: List[Dict[str, torch.Tensor]], lora_client_map: Optional[Dict[Any, List[int]]] = None) -> List[Dict[str, torch.Tensor]]:
    """
    Router-style aggregation extracted from main.py.

    Args:
        self: Server instance (expects self.device and self.lora_client_map attributes).
        route_aggregation: whether to aggregate routing weights across groups.
        params: list of per-client param dicts (name -> tensor).
        lora_client_map: mapping from group_id -> list of client indices (optional).

    Returns:
        aggregated_results: list (len == num_clients) of dicts mapping param_name -> aggregated tensor.
    """
    if lora_client_map is not None:
        self.lora_client_map = lora_client_map

    if self.lora_client_map is None:
        raise ValueError("lora_client_map must be provided for aggregation after warmup phase")

    # build a mapping client -> group for quick lookup
    client_to_group = {}
    for group_idx, clients in self.lora_client_map.items():
        for client in clients:
            client_to_group[client] = group_idx

    # move incoming params to server device
    gpu_params = [
        {k: v.to(self.device) for k, v in client_params.items()}
        for client_params in params
    ]
    num_clients = len(gpu_params)
    aggregated_results = [{} for _ in range(num_clients)]
    param_names = list(gpu_params[0].keys()) if num_clients > 0 else []

    A_matrices = []
    B_matrices = []

    for client_idx in range(num_clients):
        client_A_list=[]
        client_B_list=[]
        for param_name in param_names:

            if 'lora_route' in param_name:
                if route_aggregation:
                    client_group = client_to_group.get(client_idx)
                    if client_group is not None:
                        group_indices = self.lora_client_map[client_group]
                        stacked_params = torch.stack([
                            gpu_params[i][param_name]
                            for i in group_indices
                        ]).to(self.device)
                        aggregated_results[client_idx][param_name] = stacked_params.mean(dim=0)
                    else:
                        aggregated_results[client_idx][param_name] = gpu_params[client_idx][param_name]
                else:
                    aggregated_results[client_idx][param_name] = gpu_params[client_idx][param_name]

            elif 'lora_A' in param_name:
                # extract lora index (first digit after 'lora_A')
                try:
                    lora_idx = int(param_name.split('lora_A')[1][0])
                except Exception:
                    # fallback: try to parse consecutive digits
                    tail = param_name.split('lora_A')[1]
                    digits = ''.join(c for c in tail if c.isdigit())
                    lora_idx = int(digits) if digits else 0

                group_indices = self.lora_client_map.get(str(lora_idx), [])
                if not group_indices:
                    group_indices = self.lora_client_map.get(lora_idx, [])

                if group_indices:
                    stacked_params = torch.stack([
                        gpu_params[i][param_name]
                        for i in group_indices if i < len(gpu_params) and param_name in gpu_params[i]
                    ]).to(self.device)
                    if stacked_params.size(0) > 0:
                        aggregated_results[client_idx][param_name] = stacked_params.mean(dim=0)
                    else:
                        aggregated_results[client_idx][param_name] = gpu_params[client_idx][param_name]
                else:
                    aggregated_results[client_idx][param_name] = gpu_params[client_idx][param_name]

                # 收集当前客户端的A矩阵
                client_A_list.append(gpu_params[client_idx][param_name].cpu().detach())

            elif 'lora_B' in param_name:
                # Append the B matrix for similarity computation
                client_B_list.append(gpu_params[client_idx][param_name].cpu().detach())

            else:
                aggregated_results[client_idx][param_name] = gpu_params[client_idx][param_name]
        if client_A_list:
            A_matrices.append(torch.cat([A.flatten() for A in client_A_list]))
        if client_B_list:
            B_matrices.append(torch.cat([B.flatten() for B in client_B_list]))

    if self.current_epoch==0 or self.current_epoch==6 or self.current_epoch==16 or self.current_epoch==24:
        plot_similarity_matrix(self.current_epoch, A_matrices, B_matrices)

    return aggregated_results