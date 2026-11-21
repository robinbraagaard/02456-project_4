import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def get_attention_maps(model, input_ids):
    """
    Extract attention maps from all Transformer encoder layers.
    """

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