import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import hydra
import transformers
from src.data_utils.corpus import Corpus
from src.retrievers.models.encoder import build_encoder



def get_attention_maps(model, input_ids):
    model.eval()

    with torch.no_grad():

        device = next(model.parameters()).device
        input_ids = input_ids.to(device)

        x = model.encoder_embedding(input_ids)
        x = model.positional_encoding(x)

        attention_maps = []

        # Run through each Transformer encoder layer
        for layer in model.model:

            x = layer(x)

            # Retrieve attention weights from this layer
            attention_map = layer.self_attn.attn

            attention_maps.append(attention_map.detach().cpu())

    return attention_maps

def load_BERT_encoder(model_type, weight_path):
    config = transformers.AutoConfig.from_pretrained(model_type)
    encoder = torch.nn.Module()
    encoder.model = transformers.AutoModel.from_pretrained(config, attn_implementation="eager")
    encoder.load_state_dict(torch.load(weight_path, map_location="cpu"))
    return encoder.model



def get_attention_maps_BERT(model, input_ids):
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids=input_ids, output_attentions=True)
    
    attention_maps = []
    for layer_attention in outputs.attentions:
        attention_maps.append(layer_attention.detach().cpu())
    
    return attention_maps


def plot_attention_map(
    attention_map,
    queries_labels,
    keys_labels,
    print_values: bool = False,
    color_bar: bool = True
):
    """
    Plot attention weights as a heatmap.
    """

    if isinstance(attention_map, torch.Tensor):
        attention_map = attention_map.detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    im = ax.imshow(
        attention_map,
        cmap=sns.color_palette("viridis", as_cmap=True)
    )

    ax.grid(False)

    ax.set_ylabel("Query tokens")
    ax.set_xlabel("Key tokens")

    ax.set_yticks(np.arange(len(queries_labels)))
    ax.set_yticklabels(queries_labels)

    ax.set_xticks(np.arange(len(keys_labels)))
    ax.set_xticklabels(keys_labels)

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor"
    )

    # Add attention values inside each cell
    if print_values:
        for i in range(len(queries_labels)):
            for j in range(len(keys_labels)):

                ax.text(
                    j,
                    i,
                    f"{attention_map[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="w"
                )

    if color_bar:
        fig.colorbar(
            im,
            ax=ax,
            fraction=0.02,
            pad=0.04
        )

    fig.tight_layout()

    return fig, ax


def visualize_attention(
    attention_maps,
    tokens,
    layer_idx=0,
    head_idx=0,
    print_values=False
):
    """
    Visualize one attention head from one encoder layer.
    """

    # Select attention head from specified layer
    attention_map = attention_maps[layer_idx][0, head_idx]

    print(
        f"Visualizing layer {layer_idx + 1}, "
        f"head {head_idx + 1}"
    )

    fig, ax = plot_attention_map(
        attention_map,
        queries_labels=tokens,
        keys_labels=tokens,
        print_values=print_values
    )

    ax.set_title(
        f"Attention map - Layer {layer_idx + 1}, "
        f"Head {head_idx + 1}"
    )

    plt.show()

    return fig, ax



@hydra.main(config_path = "../../../config", config_name = "fiqa_experiment.yaml", version_base = None)

def main(cfg):
    tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-uncased")
    corpus = Corpus(dataset_name = cfg.dataset.name, base_dir = f"{cfg.base_path}/retrieval_data")

    shortest_length = None
    for row in corpus.test:
        passage = row["text"][0]
        passage_length = len(tokenizer(passage)["input_ids"])
        if shortest_length is None or passage_length < shortest_length:
            shortest_length = passage_length
            example = {"query": row["question"], "document": passage}

    output_dir = f"outputs/attention/{cfg.dataset.name}"
    os.makedirs(output_dir, exist_ok = True)
    with open(os.path.join(output_dir, "example.json"), "w") as f:
        json.dump(example, f, indent = 2)

    weight_paths = {"query": cfg.model.query_encoder_weights_path, "document": cfg.model.document_encoder_weights_path}

    BERT = cfg.model.get("model_type", None) is not None
    if BERT:
        output_dir = os.path.join(output_dir, "bert")
        os.makedirs(output_dir, exist_ok = True)
    
    for encoder_name, weight_path in weight_paths.items():
        input_ids = tokenizer(example[encoder_name], return_tensors = "pt")["input_ids"]
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0])

        if BERT:
            encoder = load_BERT_encoder(cfg.model.model_type, weight_path)
            attention_maps = get_attention_maps_BERT(encoder, input_ids)
        else:
            encoder = build_encoder(cfg)
            encoder.load_state_dict(torch.load(weight_path, map_location = "cpu"))
            attention_maps = get_attention_maps(encoder, input_ids)

        layers = [0, len(attention_maps) - 1]
        n_heads = attention_maps[0].shape[1]
        for layer_idx in layers:
            for head_idx in range(n_heads):
                attention_map = attention_maps[layer_idx][0, head_idx]
                fig, ax = plot_attention_map(attention_map, queries_labels = tokens, keys_labels = tokens)
                title = f"{encoder_name} Encoder - Layer {layer_idx + 1}, Head {head_idx + 1}"
                if BERT:
                    title = "BERT " + title
                ax.set_title(title)
                fig.savefig(os.path.join(output_dir, f"{encoder_name}_layer{layer_idx + 1}_head{head_idx + 1}.png"), bbox_inches = "tight")
                plt.close(fig)



if __name__ == "__main__":
    main()
