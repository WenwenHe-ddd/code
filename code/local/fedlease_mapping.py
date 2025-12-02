import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.manifold import MDS
from sklearn.metrics import silhouette_score, davies_bouldin_score
from tqdm import tqdm
import gc
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

def load_B_only(proj_type, client_id, round_id, base_dir="./"):
    file_path = os.path.join(base_dir, f"{proj_type}_lora_B_client_{client_id}_{round_id}.npy")
    B = np.load(file_path).astype(np.float32)
    gc.collect()
    return B


def calculate_B_similarity_matrix(client_ids, proj_type, round_id, base_dir="./"):

    n_clients = len(client_ids)
    distance_matrix_B = np.zeros((n_clients, n_clients))
    
    client_pairs = [(i, j) for i in range(n_clients) for j in range(i+1, n_clients)]
    
    for (i, j) in tqdm(client_pairs, desc=f"Computing {proj_type} B matrix similarities"):
        client_i = client_ids[i]
        client_j = client_ids[j]
        
        try:
            B1 = load_B_only(proj_type, client_i, round_id, base_dir)
            B2 = load_B_only(proj_type, client_j, round_id, base_dir)
        except FileNotFoundError as e:
            print(f"Error loading matrices: {e}")
            print(f"Skipping client pair ({client_i}, {client_j})")
            continue
        
        B_similarities = []
        start_layer = min(0, B1.shape[0]-1) 
        
        for layer in range(start_layer, B1.shape[0]):
            b1_flat = B1[layer].flatten()
            b2_flat = B2[layer].flatten()
            
            dot_product_B = np.dot(b1_flat, b2_flat)
            norm_B1 = np.linalg.norm(b1_flat)
            norm_B2 = np.linalg.norm(b2_flat)
            cos_sim_B = dot_product_B / (norm_B1 * norm_B2 + 1e-8)
            
            B_similarities.append(1 - cos_sim_B)
            
            del b1_flat, b2_flat
        
        avg_distance_B = np.mean(B_similarities)
        
        distance_matrix_B[i, j] = distance_matrix_B[j, i] = avg_distance_B
        
        del B1, B2
        gc.collect()
    
    return distance_matrix_B

def visualize_clustering(combined_matrix, client_ids, labels, output_dir, round_idx):
    os.makedirs(output_dir, exist_ok=True)
    
    condensed_dist = squareform(combined_matrix)
    Z = linkage(condensed_dist, method='average')
    plt.figure(figsize=(12, 8))
    dendrogram(Z, labels=[str(cid) for cid in client_ids], leaf_rotation=90)
    plt.title('Client Clustering for LoRA Groups')
    plt.xlabel('Client')
    plt.ylabel('Distance (1 - Cosine Similarity)')
    plt.savefig(os.path.join(output_dir, f"lora_clustering_round_{round_idx}.png"))
    plt.close()
    
    plt.figure(figsize=(10, 8))
    plt.imshow(combined_matrix, cmap='viridis')
    plt.colorbar(label='Distance (1 - Cosine Similarity)')
    plt.xticks(range(len(client_ids)), [str(cid) for cid in client_ids], rotation=45)
    plt.yticks(range(len(client_ids)), [str(cid) for cid in client_ids])
    plt.title('B Matrix Distance Between Clients')
    plt.savefig(os.path.join(output_dir, f"lora_distance_matrix_round_{round_idx}.png"))
    plt.close()
    
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(range(len(client_ids)), [0] * len(client_ids), c=labels, cmap='viridis', 
                         s=100, marker='o')
    plt.colorbar(scatter, label='Cluster ID')
    plt.xticks(range(len(client_ids)), [str(cid) for cid in client_ids])
    plt.yticks([])
    plt.title('Client Cluster Assignments')
    plt.savefig(os.path.join(output_dir, f"lora_clusters_round_{round_idx}.png"))
    plt.close()

def compute_fedlease_lora_map(clients, round_idx, personal_dir, max_clusters=10, proj_types=['query', 'value']):
    """
    基于 LoRA-B 矩阵相似性计算客户端聚类（FedLease模式）
    """
    client_ids = [client.client_id for client in clients]
    n_clients = len(client_ids)
    
    log_file = os.path.join(personal_dir, "training_log.txt")
    with open(log_file, "a") as f:
        f.write("\nStarting LoRA client mapping calculation...\n")
    
    all_distance_matrices = {}
    
    param_dir = os.path.join(personal_dir, "lora_params")
    
    for proj_type in proj_types:
        with open(log_file, "a") as f:
            f.write(f"Calculating {proj_type} B matrix similarities...\n")
        
        print(param_dir)
        dist_matrix_B = calculate_B_similarity_matrix(client_ids, proj_type, round_idx, base_dir=param_dir)
        all_distance_matrices[proj_type] = dist_matrix_B
        
        np.save(os.path.join(personal_dir, f"{proj_type}_distance_matrix_round_{round_idx}.npy"), dist_matrix_B)
    
    with open(log_file, "a") as f:
        f.write("Combining distance matrices...\n")
    
    combined_matrix = np.zeros_like(all_distance_matrices[proj_types[0]])
    for proj_type in proj_types:
        combined_matrix += all_distance_matrices[proj_type]
    combined_matrix /= len(proj_types)
    
    np.save(os.path.join(personal_dir, f"combined_distance_matrix_round_{round_idx}.npy"), combined_matrix)
    
    with open(log_file, "a") as f:
        f.write(f"Evaluating optimal cluster number from 1 to {max_clusters}...\n")
    
    silhouette_scores = []
    davies_bouldin_scores = []
    cluster_labels_list = []
    
    from sklearn.manifold import MDS
    embedding = MDS(n_components=2, dissimilarity='precomputed', random_state=42)
    embedded_coords = embedding.fit_transform(combined_matrix)
    
    plt.figure(figsize=(12, 6))
    
    for n_clusters in range(2, max_clusters + 1):
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric='precomputed',
            linkage='average'
        )
        
        labels = model.fit_predict(combined_matrix)
        cluster_labels_list.append(labels)
        
        try:
            sil_score = silhouette_score(
                combined_matrix, 
                labels, 
                metric='precomputed'
            )
            silhouette_scores.append(sil_score)
            
            db_score = davies_bouldin_score(embedded_coords, labels)
            davies_bouldin_scores.append(db_score)
            
            with open(log_file, "a") as f:
                f.write(f"  Clusters={n_clusters}, Silhouette Score={sil_score:.4f}, Davies-Bouldin Score={db_score:.4f}\n")
                
            print(f"Clusters={n_clusters}, Silhouette Score={sil_score:.4f}, Davies-Bouldin Score={db_score:.4f}")
        except Exception as e:
            with open(log_file, "a") as f:
                f.write(f"  Error with n_clusters={n_clusters}: {str(e)}\n")
            silhouette_scores.append(-1) 
            davies_bouldin_scores.append(float('inf'))
    
    plt.plot(range(2, max_clusters + 1), silhouette_scores, 'b-o')
    plt.xlabel('Number of Clusters')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score vs. Number of Clusters')
    plt.grid(True)
    plt.savefig(os.path.join(personal_dir, f"silhouette_scores_round_{round_idx}.png"))
    plt.close()
    
    plt.figure(figsize=(12, 6))
    plt.plot(range(2, max_clusters + 1), davies_bouldin_scores, 'r-o')
    plt.xlabel('Number of Clusters')
    plt.ylabel('Davies-Bouldin Score (lower is better)')
    plt.title('Davies-Bouldin Score vs. Number of Clusters')
    plt.grid(True)
    plt.savefig(os.path.join(personal_dir, f"davies_bouldin_scores_round_{round_idx}.png"))
    plt.close()
    
    if max(silhouette_scores) - min(silhouette_scores) > 0:
        norm_silhouette = [(s - min(silhouette_scores)) / (max(silhouette_scores) - min(silhouette_scores)) 
                          for s in silhouette_scores]
    else:
        norm_silhouette = [1.0 for _ in silhouette_scores]
    
    if max(davies_bouldin_scores) - min(davies_bouldin_scores) > 0:
        norm_davies = [1 - ((s - min(davies_bouldin_scores)) / (max(davies_bouldin_scores) - min(davies_bouldin_scores)))
                      for s in davies_bouldin_scores]
    else:
        norm_davies = [1.0 for _ in davies_bouldin_scores]
    
    combined_scores = [s for s, d in zip(norm_silhouette, norm_davies)]
    
    best_idx = combined_scores.index(max(combined_scores))
    optimal_n_clusters = best_idx + 2  
    
    optimal_labels = cluster_labels_list[best_idx]
    
    with open(log_file, "a") as f:
        f.write(f"Optimal number of clusters determined: {optimal_n_clusters}\n")
    print(f"Optimal number of clusters: {optimal_n_clusters}")
    
    lora_client_map = {}
    for cluster_id in range(optimal_n_clusters):
        client_indices = [i for i, label in enumerate(optimal_labels) if label == cluster_id]
        lora_client_map[cluster_id] = client_indices
    
    print("\nClustering Results:")
    with open(log_file, "a") as f:
        f.write("\nClustering Results:\n")
        for cluster_id, cluster_clients in lora_client_map.items():
            client_names = [client_ids[i] for i in cluster_clients]
            cluster_info = f"Cluster {cluster_id} (LoRA {cluster_id}): {', '.join(map(str, client_names))}"
            print(cluster_info)
            f.write(cluster_info + "\n")
    
    cluster_file = os.path.join(personal_dir, f"lora_client_map_round_{round_idx}.json")
    with open(cluster_file, 'w') as f:
        json.dump(lora_client_map, f, indent=2)
    
    with open(os.path.join(personal_dir, f"optimal_n_clusters_round_{round_idx}.json"), 'w') as f:
        json.dump({"optimal_n_clusters": optimal_n_clusters}, f, indent=2)
    
    with open(log_file, "a") as f:
        f.write("Generating visualization plots...\n")
    
    visualize_clustering(combined_matrix, client_ids, optimal_labels, personal_dir, round_idx)
    
    plt.figure(figsize=(10, 8))
    for cluster_id in range(optimal_n_clusters):
        cluster_points = [i for i, label in enumerate(optimal_labels) if label == cluster_id]
        plt.scatter(
            embedded_coords[cluster_points, 0],
            embedded_coords[cluster_points, 1],
            label=f'Cluster {cluster_id}',
            s=100
        )
    
    for i, (x, y) in enumerate(embedded_coords):
        plt.annotate(str(client_ids[i]), (x, y), textcoords="offset points", xytext=(0,10), ha='center')
    
    plt.title(f'Client Clusters in 2D Space (n_clusters={optimal_n_clusters})')
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.legend()
    plt.savefig(os.path.join(personal_dir, f"cluster_embedding_round_{round_idx}.png"))
    plt.close()
    
    with open(log_file, "a") as f:
        f.write("LoRA client mapping calculation completed.\n")
    
    return lora_client_map, optimal_n_clusters