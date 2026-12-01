from src.retrievers.base_retriever import Retriever
from src.data_utils.query import Query
import torch
import matplotlib.pyplot as plt
import numpy as np
from transformers import BertTokenizerFast


def retrieveQueryAndGetRelevancies(model: Retriever, queries: list[Query], k: int):
    """
    @param model: Retrieval model
    @param queries: A list of queries.
    @param k: Top-k relevant documents to consider.

    Returns a list of lists of booleans that are True when the retrieved document matches the ground truth of that query.
    """
    N = len(queries)
    retrieved_documents = model.Lookup(queries=[query.getQuery() for query in queries], k=k)
    relevancies = []
    for i in range(N):
        query_relevancies = []
        for document in retrieved_documents[i]:
            if queries[i].isDocumentRelevant(document):
                query_relevancies.append(True)
            else:
                query_relevancies.append(False)
        relevancies.append(query_relevancies)
    return relevancies




def attention_entropy(attn_matrix):
    """Compute mean entropy across all query positions for one attention head."""
    # Clip to avoid log(0)
    attn_clipped = torch.clip(attn_matrix, 1e-9, 1.0)
    entropy_per_row = -torch.sum(attn_clipped * torch.log(attn_clipped), axis=1)
    return float(torch.mean(entropy_per_row))


def compute_entropy(attention_weights, num_layers, num_heads, cfg, name):
    entropy_matrix = torch.zeros((num_layers, num_heads))
    for layer in range(num_layers):
        for head in range(num_heads):
            attn = attention_weights[layer][0, head]
            entropy_matrix[layer, head] = attention_entropy(attn)

    entropy_matrix = entropy_matrix.cpu().detach().numpy()

    plt.matshow(entropy_matrix)

    plt.xlabel("Head index")
    plt.ylabel("Layer index")
    plt.colorbar()

    plt.yticks(range(num_layers), range(1, num_layers + 1))
    plt.xticks(range(num_heads), range(1, num_heads + 1))

    save_path = getAttentionMapPath(cfg, name) + '_attention_entropy.png'

    plt.savefig(save_path)
    plt.close()

    return entropy_matrix


def getAttentionMapPath(cfg, name):
    if name == 'query':
        return cfg.query_encoder_attention_map_path
    elif name == 'doc':
        return cfg.document_encoder_attention_map_path


def plot_lowest_entropy_heads(attention_weights, input_ids, attention_mask, entropy_matrix, cfg, name, n_plots = 4, max_tokens = 50):
    tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')

    n_tokens = min(int(attention_mask[0].sum()), max_tokens)
    token_ids = input_ids[0, :n_tokens].tolist()
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    labels = [f'{token} ({token_id})' for token, token_id in zip(tokens, token_ids)]

    lowest_entropy_indices = np.argsort(entropy_matrix, axis=None)[:n_plots]

    for index in lowest_entropy_indices:
        layer, head = np.unravel_index(index, entropy_matrix.shape)
        attn = attention_weights[layer][0, head, :n_tokens, :n_tokens].float().cpu().detach().numpy()

        figure_size = max(6, n_tokens * 0.25)
        plt.figure(figsize=(figure_size, figure_size))
        plt.imshow(attn, cmap='viridis')
        plt.colorbar(fraction=0.046, pad=0.04)

        plt.xticks(range(n_tokens), labels, rotation=90, fontsize=7)
        plt.yticks(range(n_tokens), labels, fontsize=7)
        plt.xlabel("Attended token")
        plt.ylabel("Attending token")
        plt.title(f"Layer {layer + 1}, head {head + 1} (entropy {entropy_matrix[layer, head]:.2f})")

        save_path = getAttentionMapPath(cfg, name) + f'_layer{layer + 1}_head{head + 1}.png'

        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
