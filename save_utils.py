"""
Módulo com funções utilitárias para salvar imagens e gráficos.
"""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def save_mean_face(mean_face, img_size, output_path="mean_face.png"):
    """Salva a face média como imagem."""
    # Reconstruindo a imagem a partir do vetor médio
    reconstructed_image = mean_face.reshape(img_size)

    # Normalizar para o intervalo [0, 255]
    normalized = (
        (reconstructed_image - reconstructed_image.min())
        / (reconstructed_image.max() - reconstructed_image.min())
        * 255
    )
    image_array = normalized.astype(np.uint8)
    pil_image = Image.fromarray(image_array, mode="L")
    pil_image.save(output_path)
    print(f"Face média salva em: {output_path}")


def save_eigenfaces(eigenfaces_matrix, img_size, output_path="eigenfaces.png"):
    """Salva as primeiras 15 eigenfaces em uma única imagem."""
    # Mostrando as primeiras 15 eigenfaces
    limit = min(15, eigenfaces_matrix.shape[1])
    eigenfaces = []

    for i in range(limit):
        eigenvector = eigenfaces_matrix[:, i]

        # Reconstruindo a imagem a partir do autovetor obtido
        eigenface = eigenvector.reshape(img_size)
        eigenfaces.append(eigenface)

    num_eigenfaces = len(eigenfaces)
    fig, axes = plt.subplots(3, 5, figsize=(21, 15))

    for i, ax in enumerate(axes.flat):
        if i < num_eigenfaces:
            ax.imshow(eigenfaces[i], cmap="gray")
            ax.set_title(f"Eigenface {i+1}")
            ax.axis("off")
        else:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Eigenfaces salvas em: {output_path}")


def save_approximate_image(
    new_image,
    reconstructed_images,
    num_eigenfaces,
    output_path="approximate_image.png",
):
    """Salva a imagem original junto com suas aproximações."""
    # Layout: 2 grandes no topo, 8 menores embaixo (2 linhas de 4)
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(3, 4, hspace=0.15, wspace=0.15)

    # Imagem original (topo esquerdo - ocupa 2 colunas)
    ax_original = fig.add_subplot(gs[0, :2])
    ax_original.imshow(new_image, cmap="gray")
    ax_original.set_title("imagem original", fontsize=12)
    ax_original.axis("off")

    # Última aproximação (topo direito - ocupa 2 colunas)
    ax_final = fig.add_subplot(gs[0, 2:])
    ax_final.imshow(reconstructed_images[-1], cmap="gray")
    ax_final.set_title(f"{num_eigenfaces[-1]} eigenfaces", fontsize=12)
    ax_final.axis("off")

    # 8 aproximações intermediárias (2 linhas de 4)
    for i in range(8):
        row = 1 + (i // 4)
        col = i % 4
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(reconstructed_images[i], cmap="gray")
        ax.set_title(f"{num_eigenfaces[i]} eigenfaces", fontsize=10)
        ax.axis("off")

    plt.savefig(output_path, bbox_inches="tight", pad_inches=0.1)
    plt.close()
    print(f"Aproximação de imagem salva em: {output_path}")


def save_images_classification(x1, y1, x2, y2, output_path="images_classification.png"):
    """Salva o gráfico de classificação de imagens de duas pessoas."""
    # Plotando o gráfico
    plt.figure(figsize=(10, 8))
    plt.scatter(x1, y1, color="blue", marker="o", label="Pessoa 1")
    plt.scatter(x2, y2, color="red", marker="x", label="Pessoa 2")
    plt.title("Gráfico dos Pontos Representados por Duas Pessoas")
    plt.xlabel("Eigenface 5")
    plt.ylabel("Eigenface 6")
    plt.grid(True)
    plt.axhline(0, color="black", linewidth=0.5)
    plt.axvline(0, color="black", linewidth=0.5)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.legend()
    plt.savefig(output_path, bbox_inches="tight", pad_inches=0.1)
    plt.close()
    print(f"Classificação de imagens salva em: {output_path}")


def save_person_recognition(image, best_image, output_path="person_recognition.png"):
    """Salva a comparação entre imagem original e melhor aproximação."""
    # Exibindo a imagem original e a melhor aproximação
    fig, axes = plt.subplots(1, 2, figsize=(10, 7))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Pessoa")
    axes[0].axis("off")

    axes[1].imshow(best_image, cmap="gray")
    axes[1].set_title("Melhor aproximação")
    axes[1].axis("off")

    plt.savefig(output_path, bbox_inches="tight", pad_inches=0.1)
    plt.close()
    print(f"Reconhecimento facial salvo em: {output_path}")
